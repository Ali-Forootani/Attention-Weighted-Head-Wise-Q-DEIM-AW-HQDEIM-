#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Publication-table and statistical-analysis generator for the Pythia-1B
KV-cache SEQUENCE-LENGTH (T) sweep.

Expected experiment layout
--------------------------

    results_pythia1b_T_sweep/
        T384/
            novel/
                seed12/
                    M32/kv_cache_comparison.csv
                seed122/
                seed1254/
            scientific/
            wikipedia/
            news/
            code/
        T768/
        T1024/

The analysis hierarchy is

    1. Pair every compressed method with Full inside the same
       T / dataset / seed / M run.

    2. Compute

           Delta PPL (%) = 100 * (PPL_method / PPL_full - 1).

    3. Average the three seeds inside each dataset for each T.

    4. Report mean +/- sample SD across the five datasets.

The five datasets, not the 15 dataset-seed combinations, are treated as the
independent blocks for the Friedman test. A separate Friedman test is run for
each sequence length T.

Default experiment
------------------

    Model : EleutherAI/pythia-1b
    T     : 384, 768, 1024
    W     : 64
    M     : 32
    Seeds : 12, 122, 1254
    Data  : novel, scientific, wikipedia, news, code

Outputs
-------

    all_results_merged_pythia1b_T_sweep.csv
    Table1_Pythia1B_T_Sweep_Main.csv
    Table2_Pythia1B_T_Sweep_Friedman_Rank_Statistics.csv
    Table3_Pythia1B_T_Sweep_Adaptive_Tradeoff.csv
    Pythia1B_T_Sweep_Long_Summary.csv

Optional:

    --write-latex

Dependencies
------------

    pip install pandas numpy scipy

Typical usage
-------------

    python analyze_pythia1b_T_sweep.py

or

    python analyze_pythia1b_T_sweep.py \
        --results-root results_pythia1b_T_sweep \
        --out-dir kv_cache_publication_tables_pythia1b_T_sweep \
        --report-t 384,768,1024 \
        --write-latex
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare


# =============================================================================
# 1. Experiment constants
# =============================================================================

MODEL_LABEL = "Pythia-1B"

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
EXPECTED_T_VALUES = [384, 768, 1024]
EXPECTED_W = 64
EXPECTED_M = 32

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
# 2. Helpers
# =============================================================================

def parse_int_list(spec: str) -> list[int]:
    out: list[int] = []
    for item in str(spec).split(","):
        item = item.strip()
        if item:
            out.append(int(item))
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


# =============================================================================
# 3. Run identity from the new T-sweep directory layout
# =============================================================================

def infer_run_identity(csv_path: Path, root: Path) -> tuple[int, str, int, int]:
    """Infer T, dataset, seed, and shell-level M from the path."""
    try:
        rel = csv_path.resolve().relative_to(root.resolve())
    except ValueError:
        rel = csv_path

    parts = list(rel.parts)

    t_value: Optional[int] = None
    seed_idx: Optional[int] = None
    seed_value: Optional[int] = None
    budget_value: Optional[int] = None

    for i, part in enumerate(parts):
        mt = re.fullmatch(r"T[_-]?(\d+)", part, flags=re.IGNORECASE)
        if mt:
            t_value = int(mt.group(1))

        ms = re.fullmatch(r"seed[_-]?(\d+)", part, flags=re.IGNORECASE)
        if ms:
            seed_idx = i
            seed_value = int(ms.group(1))

        mm = re.fullmatch(r"M[_-]?(\d+)", part, flags=re.IGNORECASE)
        if mm:
            budget_value = int(mm.group(1))

    if t_value is None:
        raise ValueError(
            f"Cannot infer T from path: {csv_path}\n"
            "Expected a directory such as T384."
        )

    if seed_idx is None or seed_value is None:
        raise ValueError(
            f"Cannot infer seed from path: {csv_path}\n"
            "Expected a directory such as seed12."
        )

    if budget_value is None:
        raise ValueError(
            f"Cannot infer M from path: {csv_path}\n"
            "Expected a directory such as M32."
        )

    if seed_idx < 1:
        raise ValueError(
            f"Cannot infer dataset from path: {csv_path}\n"
            "Expected T<T>/<dataset>/seed<seed>/M<M>/kv_cache_comparison.csv."
        )

    dataset = str(parts[seed_idx - 1])
    return t_value, dataset, seed_value, budget_value


# =============================================================================
# 4. Discover and merge run CSV files
# =============================================================================

def load_pythia_t_sweep_results(root: Path, strict_design: bool = False) -> pd.DataFrame:
    root = root.expanduser().resolve()

    if not root.exists():
        raise FileNotFoundError(f"Results root does not exist:\n  {root}")

    csv_files = sorted(root.rglob("kv_cache_comparison.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No kv_cache_comparison.csv files found recursively under:\n  {root}\n\n"
            "Run the Pythia T-sweep shell script first."
        )

    print(f"[discover] found {len(csv_files)} run CSV files under {root}")

    frames: list[pd.DataFrame] = []

    for csv_path in csv_files:
        T, dataset, seed, run_budget_m = infer_run_identity(csv_path, root)

        df = pd.read_csv(csv_path)
        if df.empty:
            print(f"[warning] skipping empty CSV: {csv_path}")
            continue

        required = ["method", "W", "M", "perplexity", "kl_full_to_method"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"{csv_path} is missing required columns: {missing}")

        metadata = read_json_if_exists(csv_path.parent / "run_metadata.json")

        # Path/shell metadata are authoritative for the experimental design.
        df["model"] = MODEL_LABEL
        df["T"] = int(T)
        df["dataset"] = dataset
        df["seed"] = int(seed)
        df["run_budget_M"] = int(run_budget_m)
        df["source_csv"] = str(csv_path)

        # Preserve useful run-level settings on every row, including Full.
        df["run_model_name"] = metadata.get("model_name", "EleutherAI/pythia-1b")
        df["run_T_metadata"] = metadata.get(
            "block_size", metadata.get("T", metadata.get("report_length", T))
        )
        df["run_report_length"] = metadata.get("report_length", T)
        df["run_W"] = metadata.get("W", metadata.get("local_window", np.nan))
        df["run_M_metadata"] = metadata.get(
            "M", metadata.get("historical_budget", run_budget_m)
        )
        df["run_adaptive_rom_eps"] = metadata.get("adaptive_rom_eps", np.nan)
        df["run_adaptive_min_rank"] = metadata.get("adaptive_min_rank", np.nan)

        frames.append(df)

    if not frames:
        raise ValueError("No non-empty Pythia T-sweep CSV files were loaded.")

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

    for col in NUMERIC_COLUMNS + [
        "T",
        "seed",
        "run_budget_M",
        "run_T_metadata",
        "run_report_length",
        "run_W",
        "run_M_metadata",
        "run_adaptive_rom_eps",
        "run_adaptive_min_rank",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["T"] = pd.to_numeric(df["T"], errors="coerce").astype("Int64")
    df["seed"] = pd.to_numeric(df["seed"], errors="coerce").astype("Int64")
    df["run_budget_M"] = pd.to_numeric(
        df["run_budget_M"], errors="coerce"
    ).astype("Int64")

    # Full is the reference and row-level M should remain zero.
    df.loc[df["method"] == "Full", "M"] = 0.0

    # Effective KV saving.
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

    df.loc[df["method"] == "Full", "effective_kv_saving_percent"] = 0.0

    # Adaptive epsilon: row value first, run metadata second.
    df["effective_adaptive_rom_eps"] = np.nan
    if "adaptive_rom_eps" in df.columns:
        df["effective_adaptive_rom_eps"] = pd.to_numeric(
            df["adaptive_rom_eps"], errors="coerce"
        )

    fallback = df["effective_adaptive_rom_eps"].isna()
    df.loc[fallback, "effective_adaptive_rom_eps"] = df.loc[
        fallback, "run_adaptive_rom_eps"
    ]

    # Remove accidental duplicate rows from copied/rerun results.
    dedup_cols = [
        "model",
        "T",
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
# 5. Design validation
# =============================================================================

def validate_design(df: pd.DataFrame, strict: bool = False) -> None:
    datasets = set(df["dataset"].dropna().astype(str).unique())
    seeds = set(int(x) for x in df["seed"].dropna().unique())
    t_values = set(int(x) for x in df["T"].dropna().unique())
    budgets = set(int(x) for x in df["run_budget_M"].dropna().unique())

    problems: list[str] = []

    if datasets != set(DATASET_ORDER):
        problems.append(
            f"datasets: found={sorted(datasets)}, expected={sorted(DATASET_ORDER)}"
        )

    if seeds != set(EXPECTED_SEEDS):
        problems.append(
            f"seeds: found={sorted(seeds)}, expected={sorted(EXPECTED_SEEDS)}"
        )

    if t_values != set(EXPECTED_T_VALUES):
        problems.append(
            f"T values: found={sorted(t_values)}, expected={sorted(EXPECTED_T_VALUES)}"
        )

    if budgets != {EXPECTED_M}:
        problems.append(
            f"M values: found={sorted(budgets)}, expected={[EXPECTED_M]}"
        )

    compressed = df[df["method"] != "Full"].copy()
    if "W" in compressed.columns:
        found_w = sorted(
            int(x)
            for x in pd.to_numeric(compressed["W"], errors="coerce")
            .dropna()
            .unique()
        )
        if found_w and found_w != [EXPECTED_W]:
            problems.append(
                f"W values: found={found_w}, expected={[EXPECTED_W]}"
            )

    expected_methods = set(METHOD_ORDER)
    incomplete_runs: list[str] = []

    for (T, dataset, seed, budget), g in df.groupby(
        ["T", "dataset", "seed", "run_budget_M"], dropna=False
    ):
        methods = set(g["method"].dropna().astype(str))
        missing = sorted(expected_methods - methods)
        if missing:
            incomplete_runs.append(
                f"T{int(T)}/{dataset}/seed{int(seed)}/M{int(budget)} missing {missing}"
            )

    if incomplete_runs:
        problems.append(
            "incomplete runs (first 10 shown): " + "; ".join(incomplete_runs[:10])
        )

    expected_runs = len(EXPECTED_T_VALUES) * len(DATASET_ORDER) * len(EXPECTED_SEEDS)
    actual_runs = df[["T", "dataset", "seed", "run_budget_M"]].drop_duplicates().shape[0]

    if actual_runs != expected_runs:
        problems.append(f"run count: found={actual_runs}, expected={expected_runs}")

    if problems:
        message = "\n".join(f"  - {p}" for p in problems)
        if strict:
            raise ValueError(
                "Pythia T-sweep experiment design validation failed:\n" + message
            )
        print("[warning] Pythia T-sweep design is incomplete or different:")
        print(message)


def print_design(df: pd.DataFrame) -> None:
    print(f"\n[{MODEL_LABEL} T sweep]")
    print("T values:", sorted(int(x) for x in df["T"].dropna().unique()))
    print("datasets:", sorted(df["dataset"].dropna().astype(str).unique()))
    print("seeds   :", sorted(int(x) for x in df["seed"].dropna().unique()))
    print("M values:", sorted(int(x) for x in df["run_budget_M"].dropna().unique()))
    print("methods :", [m for m in METHOD_ORDER if m in set(df["method"])])

    run_count = df[["T", "dataset", "seed", "run_budget_M"]].drop_duplicates().shape[0]
    print("runs    :", run_count)

    adaptive = df[df["method"] == "Adaptive AW-HQDEIM"].copy()
    if not adaptive.empty:
        eps = sorted(
            float(x)
            for x in adaptive["effective_adaptive_rom_eps"].dropna().unique()
        )
        print("adaptive eps:", eps)


# =============================================================================
# 6. Delta PPL paired with Full at the same T/dataset/seed/M
# =============================================================================

def add_delta_ppl_percent(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()

    if "perplexity" not in x.columns:
        raise ValueError("Input data do not contain a 'perplexity' column.")

    ref_keys = ["model", "T", "dataset", "seed", "run_budget_M"]

    full = x[x["method"] == "Full"][ref_keys + ["perplexity"]].copy()
    if full.empty:
        raise ValueError("No Full rows found; cannot compute Delta PPL.")

    full = (
        full.groupby(ref_keys, as_index=False, dropna=False)["perplexity"]
        .mean()
        .rename(columns={"perplexity": "full_perplexity"})
    )

    x = x.merge(full, on=ref_keys, how="left", validate="many_to_one")

    missing_ref = x["full_perplexity"].isna()
    if missing_ref.any():
        missing_runs = (
            x.loc[missing_ref, ["T", "dataset", "seed", "run_budget_M"]]
            .drop_duplicates()
            .to_dict("records")
        )
        raise ValueError(
            "Rows without matching Full reference in the same run: "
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
# 7. Hierarchical aggregation
# =============================================================================

def dataset_seed_mean(g: pd.DataFrame, metric: str) -> pd.DataFrame:
    if metric not in g.columns:
        return pd.DataFrame(columns=["dataset", metric])

    z = g[["dataset", "seed", metric]].copy()
    z[metric] = pd.to_numeric(z[metric], errors="coerce")
    z = z.dropna(subset=["dataset", "seed", metric])

    if z.empty:
        return pd.DataFrame(columns=["dataset", metric])

    # Remove accidental duplicates inside a seed.
    z = z.groupby(["dataset", "seed"], as_index=False, dropna=False)[metric].mean()

    # Average seeds within each dataset.
    z = z.groupby("dataset", as_index=False, dropna=False)[metric].mean()
    return z


def domain_summary(g: pd.DataFrame, metric: str) -> tuple[float, float, int]:
    z = dataset_seed_mean(g, metric)
    if z.empty:
        return np.nan, np.nan, 0
    return mean_sd(z[metric].to_numpy(dtype=float))


# =============================================================================
# 8. Table 1: main comparison across T
# =============================================================================

def build_main_publication_table(df: pd.DataFrame, report_t: list[int]) -> pd.DataFrame:
    main = add_delta_ppl_percent(df)
    available_methods = [m for m in METHOD_ORDER if m in set(main["method"])]

    rows: list[dict] = []

    for method in available_methods:
        row: dict[str, object] = {"Method": method}

        for T in report_t:
            g = main[
                (main["method"] == method)
                & (pd.to_numeric(main["T"], errors="coerce").astype(float) == float(T))
            ].copy()

            if g.empty:
                row[f"T={T} ΔPPL (%)"] = ""
                row[f"T={T} KL"] = ""
                row[f"T={T} KV saving (%)"] = ""
                continue

            d_mean, d_sd, _ = domain_summary(g, "delta_ppl_percent")
            k_mean, k_sd, _ = domain_summary(g, "kl_full_to_method")
            s_mean, s_sd, _ = domain_summary(g, "effective_kv_saving_percent")

            row[f"T={T} ΔPPL (%)"] = fmt_pm(d_mean, d_sd, digits=3)
            row[f"T={T} KL"] = fmt_pm(k_mean, k_sd, sci=True)
            row[f"T={T} KV saving (%)"] = fmt_pm(s_mean, s_sd, digits=2)

        rows.append(row)

    out = pd.DataFrame(rows)
    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    out["_order"] = out["Method"].map(order).fillna(999)
    return out.sort_values("_order").drop(columns="_order").reset_index(drop=True)


# =============================================================================
# 9. Table 2: Friedman test separately for each T
# =============================================================================

def safe_friedman(frame: pd.DataFrame) -> tuple[float, float]:
    values = frame.to_numpy(dtype=float)

    if values.size == 0:
        return np.nan, np.nan
    if values.shape[0] < 2 or values.shape[1] < 3:
        return np.nan, np.nan
    if np.all(np.ptp(values, axis=1) == 0):
        return 0.0, 1.0

    stat, p = friedmanchisquare(*[values[:, j] for j in range(values.shape[1])])
    return float(stat), float(p)


def build_statistical_table(df: pd.DataFrame) -> pd.DataFrame:
    main = add_delta_ppl_percent(df)
    main = main[main["method"].isin(COMPRESSED_METHODS)].copy()

    rows: list[dict] = []
    t_values = sorted(int(x) for x in main["T"].dropna().unique())

    for T in t_values:
        q = main[
            pd.to_numeric(main["T"], errors="coerce").astype(float) == float(T)
        ].copy()

        q = q.groupby(
            ["dataset", "seed", "method"], as_index=False, dropna=False
        )["delta_ppl_percent"].mean()

        q = q.groupby(
            ["dataset", "method"], as_index=False, dropna=False
        )["delta_ppl_percent"].mean()

        pivot = q.pivot(index="dataset", columns="method", values="delta_ppl_percent")

        methods = [m for m in COMPRESSED_METHODS if m in pivot.columns]
        if len(methods) < 3:
            print(f"[warning] T={T}: fewer than 3 compressed methods; Friedman skipped")
            continue

        complete = pivot[methods].dropna()
        if len(complete) < 3:
            print(f"[warning] T={T}: fewer than 3 complete dataset blocks; Friedman skipped")
            continue

        chi2, p = safe_friedman(complete[methods])

        # Smaller Delta PPL is better -> rank 1 is best.
        ranks = complete[methods].rank(axis=1, ascending=True, method="average")
        mean_ranks = ranks.mean(axis=0).sort_values()

        n = len(complete)
        k = len(methods)
        kendall_w = (
            float(chi2) / (n * (k - 1))
            if np.isfinite(chi2) and n > 0 and k > 1
            else np.nan
        )

        rank_order = " < ".join(
            f"{method} ({mean_ranks[method]:.2f})" for method in mean_ranks.index
        )

        theoretical_saving = 100.0 * (
            1.0 - min(EXPECTED_W + EXPECTED_M, T) / float(T)
        )

        rows.append(
            {
                "Model": MODEL_LABEL,
                "T": int(T),
                "W": EXPECTED_W,
                "M": EXPECTED_M,
                "KV saving fixed methods (%)": round(theoretical_saving, 4),
                "N datasets": n,
                "N methods": k,
                "Friedman χ²": round(float(chi2), 4) if np.isfinite(chi2) else np.nan,
                "p-value": fmt_p(p),
                "Kendall W": round(float(kendall_w), 4) if np.isfinite(kendall_w) else np.nan,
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
# 10. Table 3: adaptive AW-HQDEIM as T changes
# =============================================================================

def build_adaptive_t_table(df: pd.DataFrame) -> pd.DataFrame:
    main = add_delta_ppl_percent(df)
    adaptive = main[main["method"] == "Adaptive AW-HQDEIM"].copy()

    if adaptive.empty:
        return pd.DataFrame(
            columns=[
                "Model",
                "T",
                "W",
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
    t_values = sorted(int(x) for x in adaptive["T"].dropna().unique())

    for T in t_values:
        g_t = adaptive[
            pd.to_numeric(adaptive["T"], errors="coerce").astype(float) == float(T)
        ].copy()

        eps_values = sorted(
            float(x)
            for x in g_t["effective_adaptive_rom_eps"].dropna().unique()
        )
        if not eps_values:
            eps_values = [np.nan]

        for epsilon in eps_values:
            if np.isfinite(epsilon):
                g = g_t[
                    np.isclose(
                        pd.to_numeric(
                            g_t["effective_adaptive_rom_eps"], errors="coerce"
                        ).astype(float),
                        float(epsilon),
                    )
                ].copy()
            else:
                g = g_t.copy()

            d_mean, d_sd, _ = domain_summary(g, "delta_ppl_percent")
            k_mean, k_sd, _ = domain_summary(g, "kl_full_to_method")
            r_mean, r_sd, _ = domain_summary(g, "adaptive_order_mean")
            s_mean, s_sd, _ = domain_summary(g, "effective_kv_saving_percent")
            e_mean, e_sd, _ = domain_summary(g, "adaptive_residual_energy_mean")

            rows.append(
                {
                    "Model": MODEL_LABEL,
                    "T": int(T),
                    "W": EXPECTED_W,
                    "M_max": EXPECTED_M,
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
        out["_T"] = pd.to_numeric(out["T"], errors="coerce")
        out["_eps"] = pd.to_numeric(out["ε"], errors="coerce")
        out = (
            out.sort_values(["_T", "_eps"], na_position="last")
            .drop(columns=["_T", "_eps"])
            .reset_index(drop=True)
        )
    return out


# =============================================================================
# 11. Plot-friendly long summary: one row per T/method
# =============================================================================

def build_long_t_summary(df: pd.DataFrame) -> pd.DataFrame:
    main = add_delta_ppl_percent(df)
    rows: list[dict] = []

    t_values = sorted(int(x) for x in main["T"].dropna().unique())

    for T in t_values:
        for method in METHOD_ORDER:
            g = main[
                (pd.to_numeric(main["T"], errors="coerce").astype(float) == float(T))
                & (main["method"] == method)
            ].copy()

            if g.empty:
                continue

            d_mean, d_sd, n_d = domain_summary(g, "delta_ppl_percent")
            k_mean, k_sd, n_k = domain_summary(g, "kl_full_to_method")
            s_mean, s_sd, n_s = domain_summary(g, "effective_kv_saving_percent")
            ce_mean, ce_sd, _ = domain_summary(g, "cross_entropy")
            ppl_mean, ppl_sd, _ = domain_summary(g, "perplexity")
            tps_mean, tps_sd, _ = domain_summary(g, "tokens_per_second")

            rows.append(
                {
                    "Model": MODEL_LABEL,
                    "T": int(T),
                    "W": EXPECTED_W,
                    "M": 0 if method == "Full" else EXPECTED_M,
                    "Method": method,
                    "ΔPPL mean (%)": d_mean,
                    "ΔPPL SD (%)": d_sd,
                    "KL mean": k_mean,
                    "KL SD": k_sd,
                    "KV saving mean (%)": s_mean,
                    "KV saving SD (%)": s_sd,
                    "CE mean": ce_mean,
                    "CE SD": ce_sd,
                    "PPL mean": ppl_mean,
                    "PPL SD": ppl_sd,
                    "tokens/s mean": tps_mean,
                    "tokens/s SD": tps_sd,
                    "N domains ΔPPL": n_d,
                    "N domains KL": n_k,
                    "N domains saving": n_s,
                }
            )

    out = pd.DataFrame(rows)
    if not out.empty:
        order = {m: i for i, m in enumerate(METHOD_ORDER)}
        out["_method_order"] = out["Method"].map(order).fillna(999)
        out = (
            out.sort_values(["T", "_method_order"])
            .drop(columns="_method_order")
            .reset_index(drop=True)
        )
    return out


# =============================================================================
# 12. Optional LaTeX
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
# 13. CLI
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create publication tables and Friedman statistics for the "
            "Pythia-1B KV-cache sequence-length T sweep."
        )
    )

    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("results_pythia1b_T_sweep"),
        help=(
            "Root containing T<T>/<dataset>/seed<seed>/M32/"
            "kv_cache_comparison.csv"
        ),
    )

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("kv_cache_publication_tables_pythia1b_T_sweep"),
        help="Output directory",
    )

    parser.add_argument(
        "--report-t",
        type=str,
        default="384,768,1024",
        help="T values included in Table 1; default: 384,768,1024",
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
            "Fail unless the experiment is exactly 5 datasets x 3 seeds x "
            "T={384,768,1024}, W=64, M=32, with all 8 methods."
        ),
    )

    return parser.parse_args()


# =============================================================================
# 14. Main
# =============================================================================

def main() -> None:
    args = parse_args()

    report_t = parse_int_list(args.report_t)
    if not report_t:
        raise ValueError("--report-t must contain at least one T value.")

    df = load_pythia_t_sweep_results(
        root=args.results_root,
        strict_design=args.strict_design,
    )
    print_design(df)

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    merged_path = out_dir / "all_results_merged_pythia1b_T_sweep.csv"
    df.to_csv(merged_path, index=False)

    table1 = build_main_publication_table(df, report_t)
    table2 = build_statistical_table(df)
    table3 = build_adaptive_t_table(df)
    long_summary = build_long_t_summary(df)

    p1 = out_dir / "Table1_Pythia1B_T_Sweep_Main.csv"
    p2 = out_dir / "Table2_Pythia1B_T_Sweep_Friedman_Rank_Statistics.csv"
    p3 = out_dir / "Table3_Pythia1B_T_Sweep_Adaptive_Tradeoff.csv"
    p4 = out_dir / "Pythia1B_T_Sweep_Long_Summary.csv"

    table1.to_csv(p1, index=False)
    table2.to_csv(p2, index=False)
    table3.to_csv(p3, index=False)
    long_summary.to_csv(p4, index=False)

    if args.write_latex:
        save_latex(
            table1,
            out_dir / "Table1_Pythia1B_T_Sweep_Main.tex",
            caption=(
                "Pythia-1B KV-cache sequence-length sweep at fixed "
                "$W=64$ and $M=32$. Values are mean $\\pm$ SD across "
                "the five datasets after averaging the three seeds within "
                "each dataset."
            ),
            label="tab:pythia1b_t_sweep_main",
        )

        save_latex(
            table2,
            out_dir / "Table2_Pythia1B_T_Sweep_Friedman_Rank_Statistics.tex",
            caption=(
                "Friedman tests and mean ranks for the Pythia-1B "
                "sequence-length sweep. Tests are performed separately for "
                "each $T$ using relative perplexity degradation. The five "
                "datasets are the blocks; Full is excluded because it is the "
                "reference."
            ),
            label="tab:pythia1b_t_sweep_friedman",
        )

        save_latex(
            table3,
            out_dir / "Table3_Pythia1B_T_Sweep_Adaptive_Tradeoff.tex",
            caption=(
                "Adaptive AW-HQDEIM behavior as Pythia-1B sequence length "
                "increases at fixed $W=64$ and $M_{\\max}=32$. Values are "
                "mean $\\pm$ SD across datasets after averaging seeds within "
                "each dataset."
            ),
            label="tab:pythia1b_t_sweep_adaptive",
        )

    print("\n" + "=" * 88)
    print("PYTHIA-1B T-SWEEP PUBLICATION TABLES CREATED")
    print("=" * 88)
    print(f"Merged raw results : {merged_path}")
    print(f"1. Main T table     : {p1}")
    print(f"2. Friedman table   : {p2}")
    print(f"3. Adaptive T table : {p3}")
    print(f"4. Long T summary   : {p4}")

    print("\nAggregation used:")
    print("  run pairing: T + dataset + seed + M")
    print("  -> pair each method with Full from the same T-sweep run")
    print("  -> average the 3 seeds inside each dataset")
    print("  -> mean ± sample SD across the 5 datasets")
    print("  ΔPPL (%) = 100 * (PPL_method / PPL_Full - 1)")
    print("  Friedman test is run separately for each T")
    print("  Friedman blocks = 5 datasets")
    print("  Full excluded from Friedman ranks because it is the reference")
    print("  Adaptive KV saving = empirical logical saving when available")

    print("\nPYTHIA-SPECIFIC SEED NOTE:")
    print("  The pretrained Pythia-1B weights are fixed across seeds.")
    print("  Seeds mainly affect stochastic cache policies such as Random.")
    print("  Seeds are averaged within each dataset, not independent blocks.")

    print("\nT-SWEEP DESIGN:")
    for T in sorted(int(x) for x in df["T"].dropna().unique()):
        saving = 100.0 * (
            1.0 - min(EXPECTED_W + EXPECTED_M, T) / float(T)
        )
        print(
            f"  T={T:4d}: W={EXPECTED_W}, M={EXPECTED_M}, "
            f"fixed-method KV saving={saving:.3f}%"
        )

    print("\nTABLE 1 PREVIEW")
    print(table1.to_string(index=False) if not table1.empty else "<empty>")

    print("\nTABLE 2 PREVIEW")
    print(
        table2.to_string(index=False)
        if not table2.empty
        else "<empty: insufficient complete blocks/methods for Friedman test>"
    )

    print("\nTABLE 3 PREVIEW")
    print(
        table3.to_string(index=False)
        if not table3.empty
        else "<empty: no Adaptive AW-HQDEIM rows found>"
    )


if __name__ == "__main__":
    main()
