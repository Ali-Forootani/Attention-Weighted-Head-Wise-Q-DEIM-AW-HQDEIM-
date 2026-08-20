#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Analyze GPT-2 Small and GPT-2 Medium KV-cache experiments.

Inputs
------
Each results root must contain the shell-generated:
    all_results_merged.csv

Default roots:
    results_gpt2_laptop_complete
    results_gpt2_medium_laptop_complete

Primary outputs
---------------
    gpt2_small_results_seed_summary.csv
    gpt2_medium_results_seed_summary.csv

Additional statistical outputs
------------------------------
    *_main_friedman.csv
    *_main_method_ranks.csv
    *_main_pairwise_wilcoxon.csv
    *_epsilon_friedman.csv
    *_epsilon_pairwise_wilcoxon.csv

Dependencies
------------
    pip install pandas numpy scipy
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, t, wilcoxon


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

PROPOSED_METHODS = [
    "AW-HQDEIM",
    "Adaptive AW-HQDEIM",
]

BASELINE_METHODS = [
    "Random",
    "StreamingLLM",
    "H2O",
    "SnapKV",
    "HQ-DEIM",
]

DATASET_ORDER = ["novel", "scientific", "wikipedia", "news", "code"]


# =============================================================================
# 2. Metrics
# =============================================================================

# Metrics retained in the two primary final CSV files.
REPORT_METRICS = [
    "cross_entropy",
    "perplexity",
    "kl_full_to_method",
    "logit_mse",
    "active_kv_mb_at_report_length",
    "memory_saving_percent",
    "compression_ratio_active_over_full",
    "deployable_storage_kv_mb",
    "deployable_storage_saving_percent",
    "tokens_per_second",
    "qdeim_rank_energy_mean",
    "qdeim_condition_mean",
    "adaptive_order_mean",
    "adaptive_order_min",
    "adaptive_order_max",
    "adaptive_residual_energy_mean",
    "empirical_active_kv_tokens_mean",
    "dense_allocated_active_kv_tokens_mean",
    "empirical_logical_active_kv_tokens_at_report_length",
    "empirical_logical_active_kv_mb_at_report_length",
    "empirical_logical_memory_saving_percent",
]

# Metrics used for the main statistical comparison.
# Perplexity is omitted because it is just exp(cross_entropy).
MAIN_TEST_METRICS = [
    "cross_entropy",
    "kl_full_to_method",
    "logit_mse",
    "memory_saving_percent",
    "tokens_per_second",
]

# Metrics used to study adaptive epsilon.
EPSILON_TEST_METRICS = [
    "cross_entropy",
    "kl_full_to_method",
    "logit_mse",
    "adaptive_order_mean",
    "empirical_logical_memory_saving_percent",
]

# "lower" means smaller is better; "higher" means larger is better.
DIRECTION = {
    "cross_entropy": "lower",
    "perplexity": "lower",
    "kl_full_to_method": "lower",
    "logit_mse": "lower",
    "active_kv_mb_at_report_length": "lower",
    "memory_saving_percent": "higher",
    "compression_ratio_active_over_full": "lower",
    "deployable_storage_kv_mb": "lower",
    "deployable_storage_saving_percent": "higher",
    "tokens_per_second": "higher",
    "qdeim_rank_energy_mean": "higher",
    "qdeim_condition_mean": "lower",
    "adaptive_order_mean": "lower",
    "adaptive_order_min": "lower",
    "adaptive_order_max": "lower",
    "adaptive_residual_energy_mean": "lower",
    "empirical_active_kv_tokens_mean": "lower",
    "dense_allocated_active_kv_tokens_mean": "lower",
    "empirical_logical_active_kv_tokens_at_report_length": "lower",
    "empirical_logical_active_kv_mb_at_report_length": "lower",
    "empirical_logical_memory_saving_percent": "higher",
}


# =============================================================================
# 3. Loading and normalization
# =============================================================================

def parse_seed(x):
    m = re.search(r"seed_(\d+)", str(x))
    return int(m.group(1)) if m else np.nan


def parse_epsilon(x):
    m = re.search(r"eps_([0-9]+(?:p[0-9]+)?)", str(x))
    return float(m.group(1).replace("p", ".")) if m else np.nan


def load_results(root: Path, model_name: str) -> pd.DataFrame:
    root = root.expanduser().resolve()
    csv_path = root / "all_results_merged.csv"

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Cannot find {csv_path}\n"
            "Run the benchmark .sh first so all_results_merged.csv is created."
        )

    print(f"[load] {model_name}: {csv_path}")
    df = pd.read_csv(csv_path)
    df["model"] = model_name

    required = ["experiment_type", "seed_dir", "dataset_dir", "epsilon_dir", "method"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {missing}")

    df["experiment"] = df["experiment_type"].astype(str)
    df.loc[
        df["experiment"].str.contains("main", case=False, na=False),
        "experiment"
    ] = "main_M_sweep"
    df.loc[
        df["experiment"].str.contains("epsilon", case=False, na=False),
        "experiment"
    ] = "epsilon_sweep_M32"

    df["seed"] = df["seed_dir"].map(parse_seed).astype("Int64")
    df["dataset"] = df["dataset_dir"].astype(str)
    df["epsilon"] = df["epsilon_dir"].map(parse_epsilon)

    df["method_raw"] = df["method"].astype(str).str.strip()
    df["method"] = df["method_raw"].map(METHOD_NAME_MAP)

    unknown = sorted(df.loc[df["method"].isna(), "method_raw"].dropna().unique())
    if unknown:
        print("[warning] dropping methods not in METHOD_NAME_MAP:", unknown)
        df = df[df["method"].notna()].copy()

    numeric_cols = ["W", "M", "evaluated_tokens", "elapsed_seconds"] + REPORT_METRICS
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # The benchmark reports Full with M=0.
    if "M" in df.columns:
        df.loc[df["method"] == "Full", "M"] = 0.0

    # Remove accidental duplicate rows.
    dedup = ["model", "experiment", "seed", "dataset", "method", "W", "M", "epsilon"]
    dedup = [c for c in dedup if c in df.columns]
    df = df.drop_duplicates(subset=dedup, keep="last").reset_index(drop=True)

    return df


def print_design(df: pd.DataFrame):
    print(f"\n[{df['model'].iloc[0]}]")
    print("datasets:", sorted(df["dataset"].dropna().unique()))
    print("seeds   :", sorted(df["seed"].dropna().astype(int).unique()))
    print("methods :", [m for m in METHOD_ORDER if m in set(df["method"])])

    main = df[df["experiment"] == "main_M_sweep"]
    print(
        "M values:",
        sorted(main.loc[main["method"] != "Full", "M"].dropna().unique())
    )

    eps = df[df["experiment"] == "epsilon_sweep_M32"]
    print("eps     :", sorted(eps["epsilon"].dropna().unique()))


# =============================================================================
# 4. Seed-averaged publication CSV
# =============================================================================

def seed_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Average over seeds for every:
        experiment x dataset x method x W x M x epsilon

    For each metric save:
        mean, sample SD, SEM, and 95% Student-t CI.
    """
    group_cols = ["model", "experiment", "dataset", "method", "W", "M", "epsilon"]
    metrics = [m for m in REPORT_METRICS if m in df.columns]

    rows = []

    for keys, g in df.groupby(group_cols, dropna=False, sort=False):
        row = dict(zip(group_cols, keys))
        seeds = sorted(g["seed"].dropna().astype(int).unique())
        row["n_seeds_present"] = len(seeds)
        row["seeds"] = ",".join(map(str, seeds))

        for metric in metrics:
            # One value per seed first.
            z = g[["seed", metric]].dropna()
            if z.empty:
                continue

            z = z.groupby("seed", as_index=False)[metric].mean()
            vals = z[metric].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]

            n = len(vals)
            if n == 0:
                continue

            mean = float(np.mean(vals))
            row[f"{metric}_mean"] = mean
            row[f"{metric}_n"] = n

            if n >= 2:
                sd = float(np.std(vals, ddof=1))
                sem = sd / math.sqrt(n)
                crit = float(t.ppf(0.975, df=n - 1))
                half = crit * sem

                row[f"{metric}_std"] = sd
                row[f"{metric}_sem"] = sem
                row[f"{metric}_ci95_low"] = mean - half
                row[f"{metric}_ci95_high"] = mean + half
            else:
                row[f"{metric}_std"] = np.nan
                row[f"{metric}_sem"] = np.nan
                row[f"{metric}_ci95_low"] = np.nan
                row[f"{metric}_ci95_high"] = np.nan

        rows.append(row)

    out = pd.DataFrame(rows)

    method_rank = {m: i for i, m in enumerate(METHOD_ORDER)}
    dataset_rank = {d: i for i, d in enumerate(DATASET_ORDER)}

    out["_method_rank"] = out["method"].map(method_rank).fillna(999)
    out["_dataset_rank"] = out["dataset"].map(dataset_rank).fillna(999)

    out = out.sort_values(
        ["experiment", "_dataset_rank", "dataset", "M", "epsilon", "_method_rank"],
        kind="stable",
    ).drop(columns=["_method_rank", "_dataset_rank"])

    return out


# =============================================================================
# 5. Statistical helpers
# =============================================================================

def dataset_means(df, experiment, metric, methods=None):
    """
    Inferential statistical unit = dataset.

    First average any repetitions within seed, then average the 3 seeds.
    This prevents treating dataset x seed as 15 independent datasets.
    """
    x = df[df["experiment"] == experiment].copy()

    if metric not in x.columns:
        return pd.DataFrame()

    if methods is not None:
        x = x[x["method"].isin(methods)]

    x[metric] = pd.to_numeric(x[metric], errors="coerce")
    x = x.dropna(subset=["dataset", "seed", "method", metric])

    condition = ["M"] if experiment == "main_M_sweep" else ["epsilon"]

    seed_cols = ["dataset", "seed", "method"] + condition
    x = x.groupby(seed_cols, as_index=False, dropna=False)[metric].mean()

    dataset_cols = ["dataset", "method"] + condition
    x = x.groupby(dataset_cols, as_index=False, dropna=False)[metric].mean()

    return x


def holm_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float)
    answer = np.full_like(p, np.nan, dtype=float)

    valid = np.where(np.isfinite(p))[0]
    if len(valid) == 0:
        return answer

    pv = p[valid]
    order = np.argsort(pv)
    sorted_p = pv[order]
    m = len(sorted_p)

    adjusted_sorted = []
    running = 0.0
    for i, value in enumerate(sorted_p):
        running = max(running, (m - i) * value)
        adjusted_sorted.append(min(running, 1.0))

    adjusted_sorted = np.asarray(adjusted_sorted)
    adjusted = np.empty(m)
    adjusted[order] = adjusted_sorted
    answer[valid] = adjusted
    return answer


def wilcoxon_with_effect(improvement):
    """
    improvement > 0 means the first/proposed method is better.
    """
    d = np.asarray(improvement, dtype=float)
    d = d[np.isfinite(d)]

    if len(d) == 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan

    win_rate = float(np.mean(d > 0))
    tie_rate = float(np.mean(d == 0))

    nz = d[d != 0]
    if len(nz) == 0:
        return 0.0, 1.0, 0.0, win_rate, tie_rate

    test = wilcoxon(nz, alternative="two-sided", zero_method="wilcox", method="auto")

    ranks = rankdata(np.abs(nz), method="average")
    w_pos = ranks[nz > 0].sum()
    w_neg = ranks[nz < 0].sum()
    rbc = (w_pos - w_neg) / (w_pos + w_neg)

    return (
        float(test.statistic),
        float(test.pvalue),
        float(rbc),
        win_rate,
        tie_rate,
    )


# =============================================================================
# 6. Main M-sweep: Friedman + ranks
# =============================================================================

def safe_friedman_from_frame(frame):
    """
    Friedman test with a clean all-tied fallback.
    """
    values = frame.to_numpy(dtype=float)
    if values.size == 0:
        return np.nan, np.nan
    # If every dataset gives exactly the same value to every method/condition,
    # the Friedman tie correction is undefined; statistically there is no
    # evidence of a difference, so report chi2=0, p=1.
    if np.all(np.ptp(values, axis=1) == 0):
        return 0.0, 1.0
    stat, p = friedmanchisquare(*[values[:, j] for j in range(values.shape[1])])
    return float(stat), float(p)


def main_friedman(df):
    omnibus = []
    ranks_out = []

    main = df[df["experiment"] == "main_M_sweep"]
    m_values = sorted(
        main.loc[main["method"] != "Full", "M"].dropna().unique()
    )

    for metric in MAIN_TEST_METRICS:
        d = dataset_means(
            df,
            experiment="main_M_sweep",
            metric=metric,
            methods=COMPRESSED_METHODS,
        )
        if d.empty:
            continue

        for M in m_values:
            q = d[np.isclose(d["M"].astype(float), float(M))]
            pivot = q.pivot(index="dataset", columns="method", values=metric)

            methods = [m for m in COMPRESSED_METHODS if m in pivot.columns]
            if len(methods) < 3:
                continue

            complete = pivot[methods].dropna()
            if len(complete) < 3:
                continue

            stat, p = safe_friedman_from_frame(complete[methods])

            omnibus.append({
                "metric": metric,
                "direction": DIRECTION[metric],
                "M": float(M),
                "n_datasets": len(complete),
                "n_methods": len(methods),
                "methods": " | ".join(methods),
                "friedman_chi2": float(stat),
                "friedman_pvalue": float(p),
            })

            ascending = DIRECTION[metric] == "lower"
            ranks = complete.rank(axis=1, ascending=ascending, method="average")

            for method in methods:
                ranks_out.append({
                    "metric": metric,
                    "direction": DIRECTION[metric],
                    "M": float(M),
                    "method": method,
                    "n_datasets": len(complete),
                    "mean_rank": float(ranks[method].mean()),
                    "std_rank": float(ranks[method].std(ddof=1)),
                })

    return pd.DataFrame(omnibus), pd.DataFrame(ranks_out)


# =============================================================================
# 7. Main M-sweep: proposed methods vs baselines
# =============================================================================

def main_pairwise(df):
    rows = []

    main = df[df["experiment"] == "main_M_sweep"]
    m_values = sorted(
        main.loc[main["method"] != "Full", "M"].dropna().unique()
    )

    for metric in MAIN_TEST_METRICS:
        d = dataset_means(
            df,
            experiment="main_M_sweep",
            metric=metric,
            methods=COMPRESSED_METHODS,
        )
        if d.empty:
            continue

        for M in m_values:
            q = d[np.isclose(d["M"].astype(float), float(M))]
            pivot = q.pivot(index="dataset", columns="method", values=metric)

            family_start = len(rows)

            for proposed in PROPOSED_METHODS:
                if proposed not in pivot.columns:
                    continue

                for baseline in BASELINE_METHODS:
                    if baseline not in pivot.columns:
                        continue

                    pair = pivot[[proposed, baseline]].dropna()
                    if pair.empty:
                        continue

                    a = pair[proposed].to_numpy(dtype=float)
                    b = pair[baseline].to_numpy(dtype=float)

                    if DIRECTION[metric] == "lower":
                        improvement = b - a
                    else:
                        improvement = a - b

                    stat, p, rbc, win_rate, tie_rate = wilcoxon_with_effect(improvement)

                    rows.append({
                        "metric": metric,
                        "direction": DIRECTION[metric],
                        "M": float(M),
                        "proposed_method": proposed,
                        "baseline_method": baseline,
                        "n_datasets": len(pair),
                        "mean_proposed": float(np.mean(a)),
                        "mean_baseline": float(np.mean(b)),
                        "mean_improvement_positive_favors_proposed": float(np.mean(improvement)),
                        "median_improvement_positive_favors_proposed": float(np.median(improvement)),
                        "win_rate_proposed": win_rate,
                        "tie_rate": tie_rate,
                        "rank_biserial_positive_favors_proposed": rbc,
                        "wilcoxon_statistic": stat,
                        "pvalue_raw": p,
                    })

            family_end = len(rows)
            if family_end > family_start:
                raw = [rows[i]["pvalue_raw"] for i in range(family_start, family_end)]
                adj = holm_adjust(raw)
                for j, i in enumerate(range(family_start, family_end)):
                    rows[i]["pvalue_holm"] = float(adj[j])
                    rows[i]["significant_holm_0p05"] = bool(adj[j] < 0.05)

    return pd.DataFrame(rows)


# =============================================================================
# 8. Epsilon-sweep statistics
# =============================================================================

def epsilon_friedman(df):
    rows = []

    for metric in EPSILON_TEST_METRICS:
        d = dataset_means(
            df,
            experiment="epsilon_sweep_M32",
            metric=metric,
            methods=["Adaptive AW-HQDEIM"],
        )
        if d.empty:
            continue

        pivot = d.pivot(index="dataset", columns="epsilon", values=metric)
        eps = sorted(float(x) for x in pivot.columns if pd.notna(x))

        if len(eps) < 3:
            continue

        complete = pivot[eps].dropna()
        if len(complete) < 3:
            continue

        stat, p = safe_friedman_from_frame(complete[eps])

        rows.append({
            "metric": metric,
            "direction": DIRECTION[metric],
            "method": "Adaptive AW-HQDEIM",
            "n_datasets": len(complete),
            "n_epsilon_values": len(eps),
            "epsilon_values": " | ".join(f"{e:g}" for e in eps),
            "friedman_chi2": float(stat),
            "friedman_pvalue": float(p),
        })

    return pd.DataFrame(rows)


def epsilon_pairwise(df):
    rows = []

    for metric in EPSILON_TEST_METRICS:
        d = dataset_means(
            df,
            experiment="epsilon_sweep_M32",
            metric=metric,
            methods=["Adaptive AW-HQDEIM"],
        )
        if d.empty:
            continue

        pivot = d.pivot(index="dataset", columns="epsilon", values=metric)
        eps = sorted(float(x) for x in pivot.columns if pd.notna(x))

        family_start = len(rows)

        for i in range(len(eps)):
            for j in range(i + 1, len(eps)):
                ea, eb = eps[i], eps[j]
                pair = pivot[[ea, eb]].dropna()
                if pair.empty:
                    continue

                a = pair[ea].to_numpy(dtype=float)
                b = pair[eb].to_numpy(dtype=float)

                if DIRECTION[metric] == "lower":
                    improvement = b - a
                else:
                    improvement = a - b

                stat, p, rbc, win_rate, tie_rate = wilcoxon_with_effect(improvement)

                rows.append({
                    "metric": metric,
                    "direction": DIRECTION[metric],
                    "method": "Adaptive AW-HQDEIM",
                    "epsilon_A": ea,
                    "epsilon_B": eb,
                    "positive_improvement_means": "epsilon_A better than epsilon_B",
                    "n_datasets": len(pair),
                    "mean_A": float(np.mean(a)),
                    "mean_B": float(np.mean(b)),
                    "mean_improvement_A_over_B": float(np.mean(improvement)),
                    "median_improvement_A_over_B": float(np.median(improvement)),
                    "win_rate_A": win_rate,
                    "tie_rate": tie_rate,
                    "rank_biserial_positive_favors_A": rbc,
                    "wilcoxon_statistic": stat,
                    "pvalue_raw": p,
                })

        family_end = len(rows)
        if family_end > family_start:
            raw = [rows[i]["pvalue_raw"] for i in range(family_start, family_end)]
            adj = holm_adjust(raw)
            for j, i in enumerate(range(family_start, family_end)):
                rows[i]["pvalue_holm"] = float(adj[j])
                rows[i]["significant_holm_0p05"] = bool(adj[j] < 0.05)

    return pd.DataFrame(rows)


# =============================================================================
# 9. Save outputs
# =============================================================================

def save_one_model(df, slug, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = seed_summary(df)
    summary.to_csv(out_dir / f"{slug}_results_seed_summary.csv", index=False)

    friedman, ranks = main_friedman(df)
    pairwise = main_pairwise(df)
    eps_friedman = epsilon_friedman(df)
    eps_pairwise = epsilon_pairwise(df)

    friedman.to_csv(out_dir / f"{slug}_main_friedman.csv", index=False)
    ranks.to_csv(out_dir / f"{slug}_main_method_ranks.csv", index=False)
    pairwise.to_csv(out_dir / f"{slug}_main_pairwise_wilcoxon.csv", index=False)
    eps_friedman.to_csv(out_dir / f"{slug}_epsilon_friedman.csv", index=False)
    eps_pairwise.to_csv(out_dir / f"{slug}_epsilon_pairwise_wilcoxon.csv", index=False)

    # Normalized run-level file is useful for traceability.
    df.to_csv(out_dir / f"{slug}_normalized_all_runs.csv", index=False)

    print(f"\nSaved {slug} outputs in: {out_dir}")
    return summary


# =============================================================================
# 10. CLI
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser()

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
        default=Path("kv_cache_statistical_report"),
        help="Output directory",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    small = load_results(args.gpt2_small, "GPT-2 Small")
    medium = load_results(args.gpt2_medium, "GPT-2 Medium")

    print_design(small)
    print_design(medium)

    out_dir = args.out_dir.expanduser().resolve()

    small_summary = save_one_model(
        small,
        slug="gpt2_small",
        out_dir=out_dir,
    )

    medium_summary = save_one_model(
        medium,
        slug="gpt2_medium",
        out_dir=out_dir,
    )

    combined = pd.concat(
        [small_summary, medium_summary],
        ignore_index=True,
        sort=False,
    )
    combined.to_csv(
        out_dir / "gpt2_small_and_medium_results_seed_summary.csv",
        index=False,
    )

    print("\nPrimary final CSVs:")
    print(out_dir / "gpt2_small_results_seed_summary.csv")
    print(out_dir / "gpt2_medium_results_seed_summary.csv")

    print("\nRecommended paper reporting:")
    print("  mean ± SD across seeds")
    print("  95% t confidence intervals")
    print("  Friedman omnibus test at each M")
    print("  paired Wilcoxon post-hoc tests with Holm correction")
    print("  dataset-level seed means are used for inferential tests")


if __name__ == "__main__":
    main()
