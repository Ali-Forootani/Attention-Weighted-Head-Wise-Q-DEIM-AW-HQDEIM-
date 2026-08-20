#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Publication-table and statistical-analysis generator for the Pythia-2.8B
KV-cache benchmark.

Expected experiment layout produced by the shell runner:

    results_pythia28b_complete/
        novel/
            seed12/
                M8/kv_cache_comparison.csv
                M16/kv_cache_comparison.csv
                M32/kv_cache_comparison.csv
            seed122/
            seed1254/
        scientific/
        wikipedia/
        news/
        code/

The Pythia benchmark writes one ``kv_cache_comparison.csv`` per run.  This
script recursively discovers those files, reconstructs dataset/seed/budget
metadata from the directory structure (and run_metadata.json when present),
merges all runs, and performs the same hierarchical aggregation used for the
GPT-2 analysis:

    1. Pair each compressed method with Full inside the SAME
       dataset / seed / historical-budget run.
    2. Compute relative perplexity degradation

           Delta PPL (%) = 100 * (PPL_method / PPL_full - 1).

    3. Average the three seeds inside each dataset.
    4. Report mean +/- sample SD across the five datasets.

The five datasets, not the 15 dataset-seed combinations, are treated as the
independent blocks for the Friedman test.

Important Pythia-specific point
-------------------------------
Pythia-2.8B is pretrained and frozen.  The seeds do not correspond to three
independently trained models; they mainly affect stochastic cache policies
(e.g. Random).  We nevertheless average seeds within each dataset so that the
final cross-domain comparison follows the same reporting hierarchy as the
GPT-2 experiments.

Outputs
-------
By default the script writes:

    all_results_merged_pythia28b.csv
    Table1_Pythia28B_Main_M8_M32.csv
    Table2_Pythia28B_Friedman_Rank_Statistics.csv
    Table3_Pythia28B_Adaptive_Budget_Tradeoff.csv

Optional:

    --write-latex

also writes matching LaTeX tables.

Dependencies
------------
    pip install pandas numpy scipy

Typical usage
-------------
    python analyze_pythia28b_kv_results.py

or

    python analyze_pythia28b_kv_results.py \
        --results-root results_pythia28b_complete \
        --out-dir kv_cache_publication_tables_pythia28b \
        --report-m 8,32 \
        --write-latex
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare


# =============================================================================
# 1. Experiment constants and publication-friendly names
# =============================================================================

MODEL_LABEL = "Pythia-2.8B"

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
EXPECTED_SEEDS = [12, 122, 1254]
EXPECTED_M_VALUES = [8, 16, 32]


# =============================================================================
# 2. Numeric columns produced by qdeim_kv_cache_comparison_pythia28b.py
# =============================================================================

NUMERIC_COLUMNS = [
    "W",
    "M",
    "cross_entropy",
    "perplexity",
    "kl_full_to_method",
    "logit_mse",
    "evaluated_tokens",
    "elapsed_seconds",
    "tokens_per_second",
    "qdeim_rank_energy_mean",
    "qdeim_condition_mean",
    "oracle_history_tokens_mean",
    "oracle_history_tokens_max",
    "adaptive_rom_eps",
    "adaptive_target_energy",
    "adaptive_min_rank",
    "adaptive_order_mean",
    "adaptive_order_std",
    "adaptive_order_min",
    "adaptive_order_max",
    "adaptive_residual_energy_mean",
    "empirical_active_kv_tokens_mean",
    "dense_allocated_active_kv_tokens_mean",
    "active_kv_mb_at_report_length",
    "full_kv_mb_at_report_length",
    "memory_saving_percent",
    "compression_ratio_active_over_full",
    "active_kv_tokens_per_layer",
    "deployable_storage_kv_tokens_per_layer",
    "deployable_storage_kv_mb",
    "deployable_storage_saving_percent",
    "empirical_logical_active_kv_tokens_at_report_length",
    "empirical_logical_active_kv_mb_at_report_length",
    "empirical_logical_memory_saving_percent",
    "M_max_cap",
]


# =============================================================================
# 3. Small helpers
# =============================================================================


def parse_float_list(spec: str) -> list[float]:
    values: list[float] = []
    for item in str(spec).split(","):
        item = item.strip()
        if item:
            values.append(float(item))
    return values


def parse_int_list(spec: str) -> list[int]:
    values: list[int] = []
    for item in str(spec).split(","):
        item = item.strip()
        if item:
            values.append(int(item))
    return values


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


def read_json_if_exists(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        return obj if isinstance(obj, dict) else {}
    except Exception as exc:
        print(f"[warning] could not read {path}: {exc}")
        return {}


def infer_run_identity(csv_path: Path, root: Path) -> tuple[str, int, int]:
    """Infer dataset, seed, and shell-level historical budget from the path.

    Expected relative path:

        <dataset>/seed<seed>/M<M>/kv_cache_comparison.csv

    The parser is intentionally a little permissive and accepts seed_12,
    seed-12, M_8, and M-8 as well.
    """
    try:
        rel = csv_path.resolve().relative_to(root.resolve())
    except ValueError:
        rel = csv_path

    parts = list(rel.parts)

    seed_idx: Optional[int] = None
    seed_value: Optional[int] = None
    budget_value: Optional[int] = None

    for i, part in enumerate(parts):
        m_seed = re.fullmatch(r"seed[_-]?(\d+)", part, flags=re.IGNORECASE)
        if m_seed:
            seed_idx = i
            seed_value = int(m_seed.group(1))

        m_budget = re.fullmatch(r"M[_-]?(\d+)", part, flags=re.IGNORECASE)
        if m_budget:
            budget_value = int(m_budget.group(1))

    if seed_idx is None or seed_value is None:
        raise ValueError(
            f"Cannot infer seed from path: {csv_path}\n"
            "Expected a directory such as seed12."
        )

    if budget_value is None:
        raise ValueError(
            f"Cannot infer historical budget from path: {csv_path}\n"
            "Expected a directory such as M8."
        )

    if seed_idx < 1:
        raise ValueError(
            f"Cannot infer dataset from path: {csv_path}\n"
            "Expected <dataset>/seed<seed>/M<M>/kv_cache_comparison.csv."
        )

    dataset = str(parts[seed_idx - 1])
    return dataset, seed_value, budget_value


# =============================================================================
# 4. Discover and merge the Pythia run CSV files
# =============================================================================


def load_pythia_results(root: Path, strict_design: bool = False) -> pd.DataFrame:
    root = root.expanduser().resolve()

    if not root.exists():
        raise FileNotFoundError(f"Results root does not exist:\n  {root}")

    csv_files = sorted(root.rglob("kv_cache_comparison.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No kv_cache_comparison.csv files found recursively under:\n  {root}\n\n"
            "Run the Pythia benchmark shell script first."
        )

    print(f"[discover] found {len(csv_files)} run CSV files under {root}")

    frames: list[pd.DataFrame] = []

    for csv_path in csv_files:
        dataset, seed, run_budget_m = infer_run_identity(csv_path, root)

        df = pd.read_csv(csv_path)
        if df.empty:
            print(f"[warning] skipping empty CSV: {csv_path}")
            continue

        required = [
            "method",
            "W",
            "M",
            "perplexity",
            "kl_full_to_method",
        ]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"{csv_path} is missing required columns: {missing}")

        metadata = read_json_if_exists(csv_path.parent / "run_metadata.json")

        # Shell/path metadata are authoritative for the experimental design.
        df["model"] = MODEL_LABEL
        df["dataset"] = dataset
        df["seed"] = int(seed)
        df["run_budget_M"] = int(run_budget_m)
        df["source_csv"] = str(csv_path)

        # Preserve run-level settings for every row, including Full.
        df["run_model_name"] = metadata.get("model_name", "EleutherAI/pythia-2.8b")
        df["run_W"] = metadata.get("W", np.nan)
        df["run_M_metadata"] = metadata.get("M", run_budget_m)
        df["run_adaptive_rom_eps"] = metadata.get("adaptive_rom_eps", np.nan)
        df["run_adaptive_min_rank"] = metadata.get("adaptive_min_rank", np.nan)

        frames.append(df)

    if not frames:
        raise ValueError("No non-empty Pythia comparison CSV files were loaded.")

    df = pd.concat(frames, ignore_index=True, sort=False)

    # Normalize method names.
    df["method_raw"] = df["method"].astype(str).str.strip()
    df["method"] = df["method_raw"].map(METHOD_NAME_MAP)

    unknown = sorted(
        df.loc[df["method"].isna(), "method_raw"].dropna().astype(str).unique()
    )
    if unknown:
        print("[warning] dropping methods not in METHOD_NAME_MAP:", unknown)
        df = df[df["method"].notna()].copy()

    # Numeric conversion.
    for col in NUMERIC_COLUMNS + [
        "seed",
        "run_budget_M",
        "run_W",
        "run_M_metadata",
        "run_adaptive_rom_eps",
        "run_adaptive_min_rank",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["seed"] = pd.to_numeric(df["seed"], errors="coerce").astype("Int64")
    df["run_budget_M"] = (
        pd.to_numeric(df["run_budget_M"], errors="coerce").astype("Int64")
    )

    # The row-level Pythia output already records Full with M=0.  Keep that,
    # but use run_budget_M whenever we need to identify the shell experiment.
    df.loc[df["method"] == "Full", "M"] = 0.0

    # Effective KV saving:
    #   Adaptive -> empirical logical saving if available.
    #   Others   -> ordinary active-cache memory saving.
    df["effective_kv_saving_percent"] = np.nan

    if "memory_saving_percent" in df.columns:
        df["effective_kv_saving_percent"] = pd.to_numeric(
            df["memory_saving_percent"], errors="coerce"
        )

    if "empirical_logical_memory_saving_percent" in df.columns:
        logical = pd.to_numeric(
            df["empirical_logical_memory_saving_percent"], errors="coerce"
        )
        mask = (df["method"] == "Adaptive AW-HQDEIM") & logical.notna()
        df.loc[mask, "effective_kv_saving_percent"] = logical[mask]

    # Full is the zero-saving reference.
    df.loc[df["method"] == "Full", "effective_kv_saving_percent"] = 0.0

    # If adaptive_rom_eps is present only on the adaptive row, keep a convenient
    # effective epsilon column that falls back to the run-level metadata.
    df["effective_adaptive_rom_eps"] = np.nan
    if "adaptive_rom_eps" in df.columns:
        df["effective_adaptive_rom_eps"] = pd.to_numeric(
            df["adaptive_rom_eps"], errors="coerce"
        )
    fallback_mask = df["effective_adaptive_rom_eps"].isna()
    df.loc[fallback_mask, "effective_adaptive_rom_eps"] = df.loc[
        fallback_mask, "run_adaptive_rom_eps"
    ]

    # Remove accidental duplicated rows from reruns/copies.
    dedup_cols = [
        "model",
        "dataset",
        "seed",
        "run_budget_M",
        "method",
        "W",
        "M",
    ]
    dedup_cols = [c for c in dedup_cols if c in df.columns]
    before = len(df)
    df = df.drop_duplicates(subset=dedup_cols, keep="last").reset_index(drop=True)
    dropped = before - len(df)
    if dropped:
        print(f"[warning] removed {dropped} duplicate method rows")

    validate_design(df, strict=strict_design)
    return df


# =============================================================================
# 5. Design checks and console summary
# =============================================================================


def validate_design(df: pd.DataFrame, strict: bool = False) -> None:
    datasets = set(df["dataset"].dropna().astype(str).unique())
    seeds = set(int(x) for x in df["seed"].dropna().unique())
    budgets = set(int(x) for x in df["run_budget_M"].dropna().unique())

    expected_datasets = set(DATASET_ORDER)
    expected_seeds = set(EXPECTED_SEEDS)
    expected_budgets = set(EXPECTED_M_VALUES)

    problems: list[str] = []

    if datasets != expected_datasets:
        problems.append(
            f"datasets: found={sorted(datasets)}, expected={sorted(expected_datasets)}"
        )
    if seeds != expected_seeds:
        problems.append(
            f"seeds: found={sorted(seeds)}, expected={sorted(expected_seeds)}"
        )
    if budgets != expected_budgets:
        problems.append(
            f"M values: found={sorted(budgets)}, expected={sorted(expected_budgets)}"
        )

    # Check each dataset/seed/M run contains every requested method.
    expected_methods = set(METHOD_ORDER)
    incomplete_runs: list[str] = []

    for (dataset, seed, budget), g in df.groupby(
        ["dataset", "seed", "run_budget_M"], dropna=False
    ):
        methods = set(g["method"].dropna().astype(str))
        missing = sorted(expected_methods - methods)
        if missing:
            incomplete_runs.append(
                f"{dataset}/seed{int(seed)}/M{int(budget)} missing {missing}"
            )

    if incomplete_runs:
        problems.append(
            "incomplete runs (first 10 shown): " + "; ".join(incomplete_runs[:10])
        )

    expected_run_count = (
        len(DATASET_ORDER) * len(EXPECTED_SEEDS) * len(EXPECTED_M_VALUES)
    )
    actual_run_count = df[
        ["dataset", "seed", "run_budget_M"]
    ].drop_duplicates().shape[0]

    if actual_run_count != expected_run_count:
        problems.append(
            f"run count: found={actual_run_count}, expected={expected_run_count}"
        )

    if problems:
        message = "\n".join(f"  - {p}" for p in problems)
        if strict:
            raise ValueError("Pythia experiment design validation failed:\n" + message)
        print("[warning] Pythia experiment design is incomplete or different:")
        print(message)


def print_design(df: pd.DataFrame) -> None:
    print(f"\n[{MODEL_LABEL}]")
    print("datasets:", sorted(df["dataset"].dropna().astype(str).unique()))
    print("seeds   :", sorted(int(x) for x in df["seed"].dropna().unique()))
    print("M values:", sorted(int(x) for x in df["run_budget_M"].dropna().unique()))
    print("methods :", [m for m in METHOD_ORDER if m in set(df["method"])])

    run_count = df[["dataset", "seed", "run_budget_M"]].drop_duplicates().shape[0]
    print("runs    :", run_count)

    adaptive = df[df["method"] == "Adaptive AW-HQDEIM"].copy()
    if not adaptive.empty:
        eps = sorted(
            float(x)
            for x in adaptive["effective_adaptive_rom_eps"].dropna().unique()
        )
        print("adaptive eps:", eps)


# =============================================================================
# 6. Relative perplexity degradation vs Full
# =============================================================================


def add_delta_ppl_percent(df: pd.DataFrame) -> pd.DataFrame:
    """Add relative PPL degradation paired within the exact shell run.

    Pairing keys are:

        model + dataset + seed + run_budget_M

    This is deliberately stricter than pairing only by dataset/seed because the
    shell script reruns the Full reference inside every M directory.
    """
    x = df.copy()

    if "perplexity" not in x.columns:
        raise ValueError("Input data do not contain a 'perplexity' column.")

    ref_keys = ["model", "dataset", "seed", "run_budget_M"]

    full = x[x["method"] == "Full"][ref_keys + ["perplexity"]].copy()
    if full.empty:
        raise ValueError("No Full rows found; cannot compute relative PPL degradation.")

    full = (
        full.groupby(ref_keys, as_index=False, dropna=False)["perplexity"]
        .mean()
        .rename(columns={"perplexity": "full_perplexity"})
    )

    x = x.merge(full, on=ref_keys, how="left", validate="many_to_one")

    missing_ref = x["full_perplexity"].isna()
    if missing_ref.any():
        missing_runs = (
            x.loc[missing_ref, ["dataset", "seed", "run_budget_M"]]
            .drop_duplicates()
            .to_dict("records")
        )
        raise ValueError(
            "Some rows do not have a matching Full reference in the same run: "
            f"{missing_runs[:10]}"
        )

    x["delta_ppl_percent"] = 100.0 * (
        pd.to_numeric(x["perplexity"], errors="coerce")
        / pd.to_numeric(x["full_perplexity"], errors="coerce")
        - 1.0
    )

    x.loc[x["method"] == "Full", "delta_ppl_percent"] = 0.0
    return x


# =============================================================================
# 7. Hierarchical aggregation:
#    seed mean inside each dataset, then mean +/- SD across datasets
# =============================================================================


def dataset_seed_mean(g: pd.DataFrame, metric: str) -> pd.DataFrame:
    if metric not in g.columns:
        return pd.DataFrame(columns=["dataset", metric])

    z = g[["dataset", "seed", metric]].copy()
    z[metric] = pd.to_numeric(z[metric], errors="coerce")
    z = z.dropna(subset=["dataset", "seed", metric])

    if z.empty:
        return pd.DataFrame(columns=["dataset", metric])

    # Remove any accidental duplicates inside a seed.
    z = (
        z.groupby(["dataset", "seed"], as_index=False, dropna=False)[metric]
        .mean()
    )

    # Average seeds within each dataset.
    z = z.groupby("dataset", as_index=False, dropna=False)[metric].mean()
    return z


def domain_summary(g: pd.DataFrame, metric: str) -> tuple[float, float, int]:
    z = dataset_seed_mean(g, metric)
    if z.empty:
        return np.nan, np.nan, 0
    return mean_sd(z[metric].to_numpy(dtype=float))


# =============================================================================
# 8. Table 1: compact main Pythia comparison for representative M values
# =============================================================================


def build_main_publication_table(
    df: pd.DataFrame,
    report_m: list[float],
) -> pd.DataFrame:
    main = add_delta_ppl_percent(df)
    available_methods = [m for m in METHOD_ORDER if m in set(main["method"])]

    rows: list[dict] = []

    for method in available_methods:
        row: dict[str, object] = {"Method": method}

        for budget in report_m:
            g = main[
                (main["method"] == method)
                & np.isclose(
                    pd.to_numeric(main["run_budget_M"], errors="coerce").astype(float),
                    float(budget),
                )
            ].copy()

            if g.empty:
                row[f"M={budget:g} ΔPPL (%)"] = ""
                row[f"M={budget:g} KL"] = ""
                row[f"M={budget:g} KV saving (%)"] = ""
                continue

            d_mean, d_sd, _ = domain_summary(g, "delta_ppl_percent")
            k_mean, k_sd, _ = domain_summary(g, "kl_full_to_method")
            s_mean, s_sd, _ = domain_summary(g, "effective_kv_saving_percent")

            row[f"M={budget:g} ΔPPL (%)"] = fmt_pm(d_mean, d_sd, digits=3)
            row[f"M={budget:g} KL"] = fmt_pm(k_mean, k_sd, sci=True)
            row[f"M={budget:g} KV saving (%)"] = fmt_pm(s_mean, s_sd, digits=2)

        rows.append(row)

    out = pd.DataFrame(rows)
    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    out["_order"] = out["Method"].map(order).fillna(999)
    out = out.sort_values("_order").drop(columns="_order").reset_index(drop=True)
    return out


# =============================================================================
# 9. Table 2: Friedman + Kendall W + mean ranks for Delta PPL
# =============================================================================


def safe_friedman(frame: pd.DataFrame) -> tuple[float, float]:
    values = frame.to_numpy(dtype=float)

    if values.size == 0:
        return np.nan, np.nan

    if values.shape[0] < 2 or values.shape[1] < 3:
        return np.nan, np.nan

    # All methods tied for every dataset.
    if np.all(np.ptp(values, axis=1) == 0):
        return 0.0, 1.0

    stat, p = friedmanchisquare(
        *[values[:, j] for j in range(values.shape[1])]
    )
    return float(stat), float(p)


def build_statistical_table(df: pd.DataFrame) -> pd.DataFrame:
    main = add_delta_ppl_percent(df)
    main = main[main["method"].isin(COMPRESSED_METHODS)].copy()

    rows: list[dict] = []
    m_values = sorted(int(x) for x in main["run_budget_M"].dropna().unique())

    for budget in m_values:
        q = main[
            pd.to_numeric(main["run_budget_M"], errors="coerce").astype(float)
            == float(budget)
        ].copy()

        # Average accidental duplicates within dataset/seed/method.
        q = (
            q.groupby(
                ["dataset", "seed", "method"],
                as_index=False,
                dropna=False,
            )["delta_ppl_percent"]
            .mean()
        )

        # Average seeds inside each dataset/method.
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
            print(
                f"[warning] M={budget}: fewer than 3 compressed methods; "
                "Friedman test skipped"
            )
            continue

        complete = pivot[methods].dropna()
        if len(complete) < 3:
            print(
                f"[warning] M={budget}: fewer than 3 complete dataset blocks; "
                "Friedman test skipped"
            )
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

        rows.append(
            {
                "Model": MODEL_LABEL,
                "M": int(budget),
                "N datasets": n,
                "N methods": k,
                "Friedman χ²": (
                    round(float(chi2), 4) if np.isfinite(chi2) else np.nan
                ),
                "p-value": fmt_p(p),
                "Kendall W": (
                    round(float(kendall_w), 4)
                    if np.isfinite(kendall_w)
                    else np.nan
                ),
                "Best mean-rank method": mean_ranks.index[0],
                "Best mean rank": round(float(mean_ranks.iloc[0]), 3),
                "HQ-DEIM mean rank": (
                    round(float(mean_ranks["HQ-DEIM"]), 3)
                    if "HQ-DEIM" in mean_ranks.index
                    else np.nan
                ),
                "AW-HQDEIM mean rank": (
                    round(float(mean_ranks["AW-HQDEIM"]), 3)
                    if "AW-HQDEIM" in mean_ranks.index
                    else np.nan
                ),
                "Adaptive AW-HQDEIM mean rank": (
                    round(float(mean_ranks["Adaptive AW-HQDEIM"]), 3)
                    if "Adaptive AW-HQDEIM" in mean_ranks.index
                    else np.nan
                ),
                "Complete rank order": rank_order,
            }
        )

    return pd.DataFrame(rows)


# =============================================================================
# 10. Table 3: Adaptive AW-HQDEIM tradeoff across M = 8,16,32
# =============================================================================


def build_adaptive_budget_table(df: pd.DataFrame) -> pd.DataFrame:
    main = add_delta_ppl_percent(df)
    adaptive = main[main["method"] == "Adaptive AW-HQDEIM"].copy()

    if adaptive.empty:
        return pd.DataFrame(
            columns=[
                "Model",
                "M_max",
                "ε",
                "ΔPPL (%)",
                "KL",
                "Adaptive order r̄",
                "Logical KV saving (%)",
                "Residual energy",
            ]
        )

    rows: list[dict] = []

    budgets = sorted(int(x) for x in adaptive["run_budget_M"].dropna().unique())

    for budget in budgets:
        g_budget = adaptive[
            pd.to_numeric(adaptive["run_budget_M"], errors="coerce").astype(float)
            == float(budget)
        ].copy()

        eps_values = sorted(
            float(x)
            for x in g_budget["effective_adaptive_rom_eps"].dropna().unique()
        )
        if not eps_values:
            eps_values = [np.nan]

        for epsilon in eps_values:
            if np.isfinite(epsilon):
                g = g_budget[
                    np.isclose(
                        pd.to_numeric(
                            g_budget["effective_adaptive_rom_eps"],
                            errors="coerce",
                        ).astype(float),
                        float(epsilon),
                    )
                ].copy()
            else:
                g = g_budget.copy()

            d_mean, d_sd, _ = domain_summary(g, "delta_ppl_percent")
            k_mean, k_sd, _ = domain_summary(g, "kl_full_to_method")
            r_mean, r_sd, _ = domain_summary(g, "adaptive_order_mean")
            s_mean, s_sd, _ = domain_summary(g, "effective_kv_saving_percent")
            e_mean, e_sd, _ = domain_summary(g, "adaptive_residual_energy_mean")

            rows.append(
                {
                    "Model": MODEL_LABEL,
                    "M_max": int(budget),
                    "ε": f"{epsilon:g}" if np.isfinite(epsilon) else "",
                    "ΔPPL (%)": fmt_pm(d_mean, d_sd, digits=3),
                    "KL": fmt_pm(k_mean, k_sd, sci=True),
                    "Adaptive order r̄": fmt_pm(r_mean, r_sd, digits=2),
                    "Logical KV saving (%)": fmt_pm(s_mean, s_sd, digits=2),
                    "Residual energy": fmt_pm(e_mean, e_sd, sci=True),
                }
            )

    out = pd.DataFrame(rows)
    if not out.empty:
        out["_M"] = pd.to_numeric(out["M_max"], errors="coerce")
        out["_eps"] = pd.to_numeric(out["ε"], errors="coerce")
        out = (
            out.sort_values(["_M", "_eps"], na_position="last")
            .drop(columns=["_M", "_eps"])
            .reset_index(drop=True)
        )
    return out


# =============================================================================
# 11. Optional LaTeX output
# =============================================================================


def save_latex(df: pd.DataFrame, path: Path, caption: str, label: str) -> None:
    latex = df.to_latex(
        index=False,
        escape=False,
        caption=caption,
        label=label,
    )
    path.write_text(latex, encoding="utf-8")


# =============================================================================
# 12. CLI
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create publication tables and Friedman statistics for the "
            "Pythia-2.8B KV-cache benchmark."
        )
    )

    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("results_pythia28b_complete"),
        help=(
            "Root directory containing <dataset>/seed<seed>/M<M>/"
            "kv_cache_comparison.csv"
        ),
    )

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("kv_cache_publication_tables_pythia28b"),
        help="Output directory",
    )

    parser.add_argument(
        "--report-m",
        type=str,
        default="8,32",
        help="Representative M values for Table 1; default: 8,32",
    )

    parser.add_argument(
        "--write-latex",
        action="store_true",
        help="Also write matching LaTeX .tex tables",
    )

    parser.add_argument(
        "--strict-design",
        action="store_true",
        help=(
            "Fail if the discovered experiment is not exactly "
            "5 datasets x 3 seeds x M={8,16,32} with all 8 methods"
        ),
    )

    return parser.parse_args()


# =============================================================================
# 13. Main
# =============================================================================


def main() -> None:
    args = parse_args()

    report_m = parse_float_list(args.report_m)
    if not report_m:
        raise ValueError("--report-m must contain at least one M value.")

    df = load_pythia_results(
        root=args.results_root,
        strict_design=args.strict_design,
    )
    print_design(df)

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save the reconstructed long-form dataset first.  This is useful for
    # reproducibility and for later plots/tables without rescanning 45 folders.
    merged_path = out_dir / "all_results_merged_pythia28b.csv"
    df.to_csv(merged_path, index=False)

    table1 = build_main_publication_table(df, report_m)
    table2 = build_statistical_table(df)
    table3 = build_adaptive_budget_table(df)

    # Keep the default publication filenames explicit and stable.
    report_tag = "_".join(f"M{int(m)}" if float(m).is_integer() else f"M{m:g}" for m in report_m)
    p1 = out_dir / f"Table1_Pythia28B_Main_{report_tag}.csv"
    p2 = out_dir / "Table2_Pythia28B_Friedman_Rank_Statistics.csv"
    p3 = out_dir / "Table3_Pythia28B_Adaptive_Budget_Tradeoff.csv"

    table1.to_csv(p1, index=False)
    table2.to_csv(p2, index=False)
    table3.to_csv(p3, index=False)

    if args.write_latex:
        save_latex(
            table1,
            out_dir / f"Table1_Pythia28B_Main_{report_tag}.tex",
            caption=(
                "Pythia-2.8B KV-cache comparison. Values are mean "
                "$\\pm$ SD across the five datasets after averaging the "
                "three seeds within each dataset."
            ),
            label="tab:pythia28b_kv_main",
        )

        save_latex(
            table2,
            out_dir / "Table2_Pythia28B_Friedman_Rank_Statistics.tex",
            caption=(
                "Friedman tests and mean ranks for Pythia-2.8B based on relative "
                "perplexity degradation. The five datasets are the blocks; "
                "Full is excluded because it is the reference."
            ),
            label="tab:pythia28b_friedman",
        )

        save_latex(
            table3,
            out_dir / "Table3_Pythia28B_Adaptive_Budget_Tradeoff.tex",
            caption=(
                "Adaptive AW-HQDEIM tradeoff across the Pythia-2.8B historical "
                "budget cap. Values are mean $\\pm$ SD across datasets after "
                "averaging seeds within each dataset."
            ),
            label="tab:pythia28b_adaptive_budget",
        )

    print("\n" + "=" * 84)
    print("PYTHIA-2.8B PUBLICATION TABLES CREATED")
    print("=" * 84)
    print(f"Merged raw results : {merged_path}")
    print(f"1. Main table       : {p1}")
    print(f"2. Friedman table   : {p2}")
    print(f"3. Adaptive table   : {p3}")

    print("\nAggregation used:")
    print("  run pairing: dataset + seed + M")
    print("  -> pair each method with Full from the same run")
    print("  -> average the 3 seeds inside each dataset")
    print("  -> mean ± sample SD across the 5 datasets")
    print("  ΔPPL (%) = 100 * (PPL_method / PPL_Full - 1)")
    print("  Friedman blocks = 5 datasets")
    print("  Full excluded from Friedman ranks because it is the reference")
    print("  Adaptive KV saving = empirical logical saving when available")

    print("\nPYTHIA-SPECIFIC SEED NOTE:")
    print("  The pretrained Pythia-2.8B weights are fixed across seeds.")
    print("  Seeds mainly affect stochastic cache policies such as Random.")
    print("  Seeds are averaged within each dataset, not treated as independent blocks.")

    print("\nTABLE 1 PREVIEW")
    print(table1.to_string(index=False))

    print("\nTABLE 2 PREVIEW")
    if table2.empty:
        print("<empty: insufficient complete blocks/methods for Friedman test>")
    else:
        print(table2.to_string(index=False))

    print("\nTABLE 3 PREVIEW")
    if table3.empty:
        print("<empty: no Adaptive AW-HQDEIM rows found>")
    else:
        print(table3.to_string(index=False))


if __name__ == "__main__":
    main()
