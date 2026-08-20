#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compact publication-table generator for the GPT-2 KV-cache experiments.

This script reads:

    results_gpt2_laptop_complete/all_results_merged.csv
    results_gpt2_medium_laptop_complete/all_results_merged.csv

and produces EXACTLY FOUR compact publication CSV tables:

    Table1_GPT2_Small_Main_M8_M32.csv
    Table2_GPT2_Medium_Main_M8_M32.csv
    Table3_Friedman_Rank_Statistics.csv
    Table4_Adaptive_Epsilon_Tradeoff.csv

The main tables report:
    - relative perplexity degradation vs Full, Delta PPL (%)
    - KL(full || method)
    - effective KV-memory saving (%)

for representative budgets M = 8 and M = 32.

Aggregation protocol
--------------------
1. Comparisons are first paired within the same dataset and seed.
2. The three seeds are averaged within each dataset.
3. The final table reports mean +/- SD across the five datasets.

Thus, the five datasets are the independent blocks for the Friedman test.
The three seeds reduce Monte-Carlo variability but are NOT treated as
15 independent datasets.

Table 3 performs a Friedman test on relative PPL degradation for each
model and M in {5,8,16,32}, excluding Full because Full is the reference.
It also reports Kendall's W and mean ranks.

For Adaptive AW-HQDEIM, "effective KV saving" uses the empirical logical
memory saving when available; otherwise it falls back to the allocated
M_max-cap memory saving.

Optional:
    --write-latex

writes matching .tex files in addition to the four CSVs.

Dependencies:
    pip install pandas numpy scipy
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare


# =============================================================================
# 1. Publication-friendly method names
# =============================================================================

METHOD_NAME_MAP = {
    "full": "Full",
    "random": "Random",
    "streamingllm": "StreamingLLM",
    "h2o": "H2O",
    "snapkv": "SnapKV",
    "qdeim_kv_headwise": "HQ-DEIM",
    "aw_qdeim_kv_headwise": "AW-HQDEIM",
    "adaptive_aw_hqdeim": "Adaptive AW-HQDEIM",
}

METHOD_ORDER = [
    "Full",
    "Random",
    "StreamingLLM",
    "H2O",
    "SnapKV",
    "HQ-DEIM",
    "AW-HQDEIM",
    "Adaptive AW-HQDEIM",
]

COMPRESSED_METHODS = [m for m in METHOD_ORDER if m != "Full"]

DATASET_ORDER = ["novel", "scientific", "wikipedia", "news", "code"]


# =============================================================================
# 2. Small helpers
# =============================================================================

def parse_seed(x):
    m = re.search(r"seed_(\d+)", str(x))
    return int(m.group(1)) if m else np.nan


def parse_epsilon(x):
    m = re.search(r"eps_([0-9]+(?:p[0-9]+)?)", str(x))
    return float(m.group(1).replace("p", ".")) if m else np.nan


def parse_float_list(spec: str) -> list[float]:
    out = []
    for item in str(spec).split(","):
        item = item.strip()
        if item:
            out.append(float(item))
    return out


def finite_values(values: Iterable[float]) -> np.ndarray:
    x = np.asarray(list(values), dtype=float)
    return x[np.isfinite(x)]


def mean_sd(values: Iterable[float]) -> tuple[float, float, int]:
    x = finite_values(values)
    if len(x) == 0:
        return np.nan, np.nan, 0
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if len(x) >= 2 else np.nan
    return mean, sd, len(x)


def fmt_pm(mean: float, sd: float, digits: int = 3, sci: bool = False) -> str:
    if not np.isfinite(mean):
        return ""
    if sci:
        mean_s = f"{mean:.3e}"
        sd_s = f"{sd:.3e}" if np.isfinite(sd) else "NA"
    else:
        mean_s = f"{mean:.{digits}f}"
        sd_s = f"{sd:.{digits}f}" if np.isfinite(sd) else "NA"
    return f"{mean_s} ± {sd_s}"


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


# =============================================================================
# 3. Load and normalize benchmark outputs
# =============================================================================

NUMERIC_COLUMNS = [
    "W",
    "M",
    "cross_entropy",
    "perplexity",
    "kl_full_to_method",
    "logit_mse",
    "active_kv_mb_at_report_length",
    "full_kv_mb_at_report_length",
    "memory_saving_percent",
    "compression_ratio_active_over_full",
    "deployable_storage_kv_mb",
    "deployable_storage_saving_percent",
    "tokens_per_second",
    "adaptive_order_mean",
    "adaptive_order_std",
    "adaptive_order_min",
    "adaptive_order_max",
    "adaptive_residual_energy_mean",
    "empirical_active_kv_tokens_mean",
    "dense_allocated_active_kv_tokens_mean",
    "empirical_logical_active_kv_tokens_at_report_length",
    "empirical_logical_active_kv_mb_at_report_length",
    "empirical_logical_memory_saving_percent",
]


def load_results(root: Path, model_name: str) -> pd.DataFrame:
    root = root.expanduser().resolve()
    csv_path = root / "all_results_merged.csv"

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Cannot find:\n  {csv_path}\n\n"
            "Run the benchmark shell script first."
        )

    print(f"[load] {model_name}: {csv_path}")
    df = pd.read_csv(csv_path)
    df["model"] = model_name

    required = [
        "experiment_type",
        "seed_dir",
        "dataset_dir",
        "epsilon_dir",
        "method",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {missing}")

    # Normalize experiment labels.
    raw_exp = df["experiment_type"].astype(str)
    df["experiment"] = raw_exp
    df.loc[
        raw_exp.str.contains("main", case=False, na=False),
        "experiment",
    ] = "main_M_sweep"
    df.loc[
        raw_exp.str.contains("epsilon", case=False, na=False),
        "experiment",
    ] = "epsilon_sweep_M32"

    df["seed"] = df["seed_dir"].map(parse_seed)
    df["dataset"] = df["dataset_dir"].astype(str)
    df["epsilon"] = df["epsilon_dir"].map(parse_epsilon)

    df["method_raw"] = df["method"].astype(str).str.strip()
    df["method"] = df["method_raw"].map(METHOD_NAME_MAP)

    unknown = sorted(df.loc[df["method"].isna(), "method_raw"].dropna().unique())
    if unknown:
        print("[warning] dropping methods not in METHOD_NAME_MAP:", unknown)
        df = df[df["method"].notna()].copy()

    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["seed"] = pd.to_numeric(df["seed"], errors="coerce").astype("Int64")

    # Full has no historical budget. Keep it at M=0.
    if "M" in df.columns:
        df.loc[df["method"] == "Full", "M"] = 0.0

    # Effective memory saving:
    # Adaptive -> empirical logical memory saving if available.
    # Others   -> ordinary active-cache memory saving.
    df["effective_kv_saving_percent"] = np.nan

    if "memory_saving_percent" in df.columns:
        df["effective_kv_saving_percent"] = df["memory_saving_percent"]

    if "empirical_logical_memory_saving_percent" in df.columns:
        mask = (
            (df["method"] == "Adaptive AW-HQDEIM")
            & df["empirical_logical_memory_saving_percent"].notna()
        )
        df.loc[mask, "effective_kv_saving_percent"] = (
            df.loc[mask, "empirical_logical_memory_saving_percent"]
        )

    # Full is the zero-saving reference.
    df.loc[df["method"] == "Full", "effective_kv_saving_percent"] = 0.0

    dedup = [
        "model",
        "experiment",
        "seed",
        "dataset",
        "method",
        "W",
        "M",
        "epsilon",
    ]
    dedup = [c for c in dedup if c in df.columns]
    df = df.drop_duplicates(subset=dedup, keep="last").reset_index(drop=True)

    return df


def print_design(df: pd.DataFrame) -> None:
    model = df["model"].iloc[0]
    print(f"\n[{model}]")
    print("datasets:", sorted(df["dataset"].dropna().unique()))
    print("seeds   :", sorted(int(x) for x in df["seed"].dropna().unique()))
    print("methods :", [m for m in METHOD_ORDER if m in set(df["method"])])

    main = df[df["experiment"] == "main_M_sweep"]
    m_values = sorted(
        float(x)
        for x in main.loc[main["method"] != "Full", "M"].dropna().unique()
    )
    print("M values:", m_values)

    eps = df[df["experiment"] == "epsilon_sweep_M32"]
    eps_values = sorted(float(x) for x in eps["epsilon"].dropna().unique())
    print("eps     :", eps_values)


# =============================================================================
# 4. Relative perplexity degradation vs Full
# =============================================================================

def add_delta_ppl_percent(df: pd.DataFrame, experiment: str) -> pd.DataFrame:
    """
    Add

        delta_ppl_percent = 100 * (PPL_method / PPL_full - 1)

    paired within the same dataset and seed.

    Main M sweep:
        Full is shared across M values, so pairing keys are dataset + seed.

    Epsilon sweep:
        Full is rerun in each epsilon directory, so epsilon is included in
        the pairing keys.
    """
    x = df[df["experiment"] == experiment].copy()

    if "perplexity" not in x.columns:
        raise ValueError("Input CSV does not contain a 'perplexity' column.")

    if experiment == "main_M_sweep":
        ref_keys = ["model", "dataset", "seed"]
    elif experiment == "epsilon_sweep_M32":
        ref_keys = ["model", "dataset", "seed", "epsilon"]
    else:
        raise ValueError(f"Unknown experiment: {experiment}")

    full = x[x["method"] == "Full"][ref_keys + ["perplexity"]].copy()
    full = (
        full.groupby(ref_keys, as_index=False, dropna=False)["perplexity"]
        .mean()
        .rename(columns={"perplexity": "full_perplexity"})
    )

    x = x.merge(full, on=ref_keys, how="left", validate="many_to_one")

    x["delta_ppl_percent"] = 100.0 * (
        x["perplexity"] / x["full_perplexity"] - 1.0
    )

    # By definition the Full reference is exactly zero relative degradation.
    x.loc[x["method"] == "Full", "delta_ppl_percent"] = 0.0

    return x


# =============================================================================
# 5. Hierarchical aggregation:
#    first seeds within dataset, then mean +/- SD across datasets
# =============================================================================

def dataset_seed_mean(
    g: pd.DataFrame,
    metric: str,
) -> pd.DataFrame:
    z = g[["dataset", "seed", metric]].copy()
    z[metric] = pd.to_numeric(z[metric], errors="coerce")
    z = z.dropna(subset=["dataset", "seed", metric])

    if z.empty:
        return pd.DataFrame(columns=["dataset", metric])

    # Remove any accidental within-seed duplicates.
    z = (
        z.groupby(["dataset", "seed"], as_index=False, dropna=False)[metric]
        .mean()
    )

    # Average the three seeds within each dataset.
    z = (
        z.groupby("dataset", as_index=False, dropna=False)[metric]
        .mean()
    )
    return z


def domain_summary(
    g: pd.DataFrame,
    metric: str,
) -> tuple[float, float, int]:
    z = dataset_seed_mean(g, metric)
    return mean_sd(z[metric].to_numpy(dtype=float))


# =============================================================================
# 6. Tables 1 and 2:
#    compact main comparison for M=8 and M=32
# =============================================================================

def build_main_publication_table(
    df: pd.DataFrame,
    report_m: list[float],
) -> pd.DataFrame:
    main = add_delta_ppl_percent(df, "main_M_sweep")

    available_methods = [m for m in METHOD_ORDER if m in set(main["method"])]
    rows = []

    full_rows = main[main["method"] == "Full"].copy()

    for method in available_methods:
        row = {"Method": method}

        for M in report_m:
            if method == "Full":
                g = full_rows
            else:
                g = main[
                    (main["method"] == method)
                    & np.isclose(main["M"].astype(float), float(M))
                ]

            if g.empty:
                row[f"M={M:g} ΔPPL (%)"] = ""
                row[f"M={M:g} KL"] = ""
                row[f"M={M:g} KV saving (%)"] = ""
                continue

            d_mean, d_sd, _ = domain_summary(g, "delta_ppl_percent")
            k_mean, k_sd, _ = domain_summary(g, "kl_full_to_method")
            s_mean, s_sd, _ = domain_summary(g, "effective_kv_saving_percent")

            row[f"M={M:g} ΔPPL (%)"] = fmt_pm(d_mean, d_sd, digits=3)
            row[f"M={M:g} KL"] = fmt_pm(k_mean, k_sd, sci=True)
            row[f"M={M:g} KV saving (%)"] = fmt_pm(s_mean, s_sd, digits=2)

        rows.append(row)

    out = pd.DataFrame(rows)

    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    out["_order"] = out["Method"].map(order).fillna(999)
    out = out.sort_values("_order").drop(columns="_order").reset_index(drop=True)

    return out


# =============================================================================
# 7. Table 3:
#    Friedman + Kendall W + mean ranks for Delta PPL
# =============================================================================

def safe_friedman(frame: pd.DataFrame) -> tuple[float, float]:
    values = frame.to_numpy(dtype=float)

    if values.size == 0:
        return np.nan, np.nan

    # All methods tied for every dataset.
    if np.all(np.ptp(values, axis=1) == 0):
        return 0.0, 1.0

    stat, p = friedmanchisquare(
        *[values[:, j] for j in range(values.shape[1])]
    )
    return float(stat), float(p)


def build_statistical_table(
    small: pd.DataFrame,
    medium: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for df in [small, medium]:
        model = df["model"].iloc[0]
        main = add_delta_ppl_percent(df, "main_M_sweep")
        main = main[main["method"].isin(COMPRESSED_METHODS)].copy()

        m_values = sorted(float(x) for x in main["M"].dropna().unique())

        for M in m_values:
            q = main[np.isclose(main["M"].astype(float), float(M))].copy()

            # Seed average inside each dataset/method.
            q = (
                q.groupby(
                    ["dataset", "seed", "method"],
                    as_index=False,
                    dropna=False,
                )["delta_ppl_percent"]
                .mean()
            )
            q = (
                q.groupby(
                    ["dataset", "method"],
                    as_index=False,
                    dropna=False,
                )["delta_ppl_percent"]
                .mean()
            )

            pivot = q.pivot(
                index="dataset",
                columns="method",
                values="delta_ppl_percent",
            )

            methods = [m for m in COMPRESSED_METHODS if m in pivot.columns]
            if len(methods) < 3:
                continue

            complete = pivot[methods].dropna()
            if len(complete) < 3:
                continue

            chi2, p = safe_friedman(complete[methods])

            # Smaller Delta PPL is better -> rank 1 is best.
            ranks = complete[methods].rank(
                axis=1,
                ascending=True,
                method="average",
            )
            mean_ranks = ranks.mean(axis=0).sort_values()

            n = len(complete)
            k = len(methods)

            kendall_w = (
                float(chi2) / (n * (k - 1))
                if np.isfinite(chi2) and n > 0 and k > 1
                else np.nan
            )

            rank_order = " < ".join(
                f"{method} ({mean_ranks[method]:.2f})"
                for method in mean_ranks.index
            )

            rows.append({
                "Model": model,
                "M": int(round(M)),
                "N datasets": n,
                "N methods": k,
                "Friedman χ²": round(chi2, 4) if np.isfinite(chi2) else np.nan,
                "p-value": fmt_p(p),
                "Kendall W": round(kendall_w, 4) if np.isfinite(kendall_w) else np.nan,
                "Best mean-rank method": mean_ranks.index[0],
                "Best mean rank": round(float(mean_ranks.iloc[0]), 3),
                "AW-HQDEIM mean rank": (
                    round(float(mean_ranks["AW-HQDEIM"]), 3)
                    if "AW-HQDEIM" in mean_ranks.index else np.nan
                ),
                "Adaptive AW-HQDEIM mean rank": (
                    round(float(mean_ranks["Adaptive AW-HQDEIM"]), 3)
                    if "Adaptive AW-HQDEIM" in mean_ranks.index else np.nan
                ),
                "Complete rank order": rank_order,
            })

    return pd.DataFrame(rows)


# =============================================================================
# 8. Table 4:
#    adaptive epsilon tradeoff
# =============================================================================

def build_adaptive_epsilon_table(
    small: pd.DataFrame,
    medium: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for df in [small, medium]:
        model = df["model"].iloc[0]
        eps = add_delta_ppl_percent(df, "epsilon_sweep_M32")
        eps = eps[eps["method"] == "Adaptive AW-HQDEIM"].copy()

        epsilon_values = sorted(float(x) for x in eps["epsilon"].dropna().unique())

        for epsilon in epsilon_values:
            g = eps[np.isclose(eps["epsilon"].astype(float), epsilon)]

            d_mean, d_sd, _ = domain_summary(g, "delta_ppl_percent")
            k_mean, k_sd, _ = domain_summary(g, "kl_full_to_method")
            r_mean, r_sd, _ = domain_summary(g, "adaptive_order_mean")
            s_mean, s_sd, _ = domain_summary(
                g,
                "effective_kv_saving_percent",
            )

            rows.append({
                "Model": model,
                "ε": f"{epsilon:g}",
                "ΔPPL (%)": fmt_pm(d_mean, d_sd, digits=3),
                "KL": fmt_pm(k_mean, k_sd, sci=True),
                "Adaptive order r̄": fmt_pm(r_mean, r_sd, digits=2),
                "Logical KV saving (%)": fmt_pm(s_mean, s_sd, digits=2),
            })

    out = pd.DataFrame(rows)

    model_order = {"GPT-2 Small": 0, "GPT-2 Medium": 1}
    out["_model_order"] = out["Model"].map(model_order).fillna(999)
    out["_eps_order"] = pd.to_numeric(out["ε"], errors="coerce")
    out = (
        out.sort_values(["_model_order", "_eps_order"])
        .drop(columns=["_model_order", "_eps_order"])
        .reset_index(drop=True)
    )

    return out


# =============================================================================
# 9. Optional LaTeX output
# =============================================================================

def save_latex(df: pd.DataFrame, path: Path, caption: str, label: str) -> None:
    """
    Write a simple LaTeX table. The CSV remains the primary output.
    """
    latex = df.to_latex(
        index=False,
        escape=False,
        caption=caption,
        label=label,
    )
    path.write_text(latex, encoding="utf-8")


# =============================================================================
# 10. CLI
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Create four compact publication tables for GPT-2 KV-cache results."
    )

    parser.add_argument(
        "--gpt2-small",
        type=Path,
        default=Path("results_gpt2_laptop_complete"),
        help="GPT-2 Small results root",
    )

    parser.add_argument(
        "--gpt2-medium",
        type=Path,
        default=Path("results_gpt2_medium_laptop_complete"),
        help="GPT-2 Medium results root",
    )

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("kv_cache_publication_tables"),
        help="Output directory",
    )

    parser.add_argument(
        "--report-m",
        type=str,
        default="8,32",
        help="Representative M values for Tables 1 and 2; default: 8,32",
    )

    parser.add_argument(
        "--write-latex",
        action="store_true",
        help="Also write four matching LaTeX .tex tables",
    )

    return parser.parse_args()


# =============================================================================
# 11. Main
# =============================================================================

def main():
    args = parse_args()

    report_m = parse_float_list(args.report_m)
    if len(report_m) == 0:
        raise ValueError("--report-m must contain at least one M value.")

    small = load_results(args.gpt2_small, "GPT-2 Small")
    medium = load_results(args.gpt2_medium, "GPT-2 Medium")

    print_design(small)
    print_design(medium)

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    table1 = build_main_publication_table(small, report_m)
    table2 = build_main_publication_table(medium, report_m)
    table3 = build_statistical_table(small, medium)
    table4 = build_adaptive_epsilon_table(small, medium)

    p1 = out_dir / "Table1_GPT2_Small_Main_M8_M32.csv"
    p2 = out_dir / "Table2_GPT2_Medium_Main_M8_M32.csv"
    p3 = out_dir / "Table3_Friedman_Rank_Statistics.csv"
    p4 = out_dir / "Table4_Adaptive_Epsilon_Tradeoff.csv"

    table1.to_csv(p1, index=False)
    table2.to_csv(p2, index=False)
    table3.to_csv(p3, index=False)
    table4.to_csv(p4, index=False)

    if args.write_latex:
        save_latex(
            table1,
            out_dir / "Table1_GPT2_Small_Main_M8_M32.tex",
            caption=(
                "GPT-2 Small KV-cache comparison. Values are mean "
                "$\\pm$ SD across datasets after averaging over seeds."
            ),
            label="tab:gpt2_small_kv",
        )
        save_latex(
            table2,
            out_dir / "Table2_GPT2_Medium_Main_M8_M32.tex",
            caption=(
                "GPT-2 Medium KV-cache comparison. Values are mean "
                "$\\pm$ SD across datasets after averaging over seeds."
            ),
            label="tab:gpt2_medium_kv",
        )
        save_latex(
            table3,
            out_dir / "Table3_Friedman_Rank_Statistics.tex",
            caption=(
                "Friedman tests and mean ranks based on relative perplexity "
                "degradation across datasets."
            ),
            label="tab:kv_friedman",
        )
        save_latex(
            table4,
            out_dir / "Table4_Adaptive_Epsilon_Tradeoff.tex",
            caption=(
                "Adaptive AW-HQDEIM epsilon tradeoff. Values are mean "
                "$\\pm$ SD across datasets after averaging over seeds."
            ),
            label="tab:adaptive_epsilon",
        )

    print("\n" + "=" * 78)
    print("FOUR COMPACT PUBLICATION TABLES CREATED")
    print("=" * 78)
    print(f"1. {p1}")
    print(f"2. {p2}")
    print(f"3. {p3}")
    print(f"4. {p4}")

    print("\nAggregation used:")
    print("  run -> seed pairing -> mean across 3 seeds inside each dataset")
    print("      -> mean ± SD across the 5 datasets")
    print("  ΔPPL (%) = 100 * (PPL_method / PPL_Full - 1)")
    print("  Table 3 uses the 5 datasets as Friedman blocks.")
    print("  Full is excluded from Friedman ranking because it is the reference.")
    print("  Adaptive KV saving uses empirical logical saving when available.")

    print("\nTABLE 1 PREVIEW")
    print(table1.to_string(index=False))

    print("\nTABLE 2 PREVIEW")
    print(table2.to_string(index=False))

    print("\nTABLE 3 PREVIEW")
    print(table3.to_string(index=False))

    print("\nTABLE 4 PREVIEW")
    print(table4.to_string(index=False))


if __name__ == "__main__":
    main()
