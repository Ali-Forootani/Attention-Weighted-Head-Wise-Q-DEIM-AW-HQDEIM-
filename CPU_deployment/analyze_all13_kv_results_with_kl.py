#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Publication-oriented analysis for the 13-method KV-cache benchmark.

Expected folders in --root:
  results_all13_<dataset>_seed<seed>_tau070
  results_all13_<dataset>_seed<seed>_tau080
  results_all13_<dataset>_seed<seed>_tau085
  results_all13_<dataset>_seed<seed>_tau090

Each folder contains kv_cache_comparison.csv and normally
attention_window_report.json.

Main outputs
------------
Table A
  Table_A_Window_Memory_by_Tau.csv

Tables B1-B4: BOTH predictive-quality and full-model-fidelity metrics
  Table_B1_Method_Comparison_tau070.csv
  Table_B2_Method_Comparison_tau080.csv
  Table_B3_Method_Comparison_tau085.csv
  Table_B4_Method_Comparison_tau090.csv

  Each B table now contains, for every M:
      - Delta PPL (%) relative to Full
      - KL(Full || method)
  and two independent mean-rank columns:
      - Mean Delta-PPL rank across M
      - Mean KL rank across M

Friedman statistics: PPL and KL are analyzed SEPARATELY
  Table_C_Friedman_Statistics_by_Tau_M.csv          # combined, with Metric column
  Table_C1_Friedman_PPL_by_Tau_M.csv
  Table_C2_Friedman_KL_by_Tau_M.csv

Overall deployable mean ranks: PPL and KL separately
  Table_D_Overall_Deployable_Mean_Ranks.csv         # combined, with Metric column
  Table_D1_Overall_Deployable_Mean_Ranks_PPL.csv
  Table_D2_Overall_Deployable_Mean_Ranks_KL.csv

Post-hoc AW-HQDEIM comparisons: PPL and KL separately
  supplementary/AW_HQDEIM_Wilcoxon_Holm_PostHoc.csv       # combined
  supplementary/AW_HQDEIM_Wilcoxon_Holm_PostHoc_PPL.csv
  supplementary/AW_HQDEIM_Wilcoxon_Holm_PostHoc_KL.csv

Other supplementary outputs are retained, including Logit MSE and per-dataset
means.

Aggregation
-----------
  1) pair each method with Full within dataset/seed/tau;
  2) average the 3 seeds inside each dataset;
  3) report mean +/- SD across the 5 datasets;
  4) use the 5 datasets as Friedman/Wilcoxon blocks.

Metric interpretation
---------------------
  Delta PPL (%): lower is better. It measures target-token predictive quality
                 relative to Full.
  KL:            lower is better. The benchmark computes
                 D_KL(p_Full || p_method), averaged per evaluated token, so it
                 measures full-output-distribution fidelity.

IMPORTANT
---------
PPL and KL are NEVER mixed into one score or one ranking. They are reported and
statistically analyzed independently.

Because the shell script uses --auto_select_window and does not pass --sweep_w,
selected_W becomes the common W for ALL methods in that run. Thus tau changes
the common recent-window budget for every method.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon


METHOD_NAME_MAP = {
    "full": "Full",
    "sliding": "Sliding Window",
    "random": "Random",
    "uniform": "Uniform",
    "streamingllm": "StreamingLLM",
    "h2o": "H2O",
    "snapkv": "SnapKV",
    "qdeim_k": "Q-DEIM-K",
    "qdeim_kv": "Q-DEIM-KV",
    "acl_qdeim_kv": "ACL-QDEIM-KV",
    "global_qdeim_kv": "Global Q-DEIM-KV (Oracle)",
    "qdeim_kv_headwise": "HQ-DEIM",
    "aw_qdeim_kv_headwise": "AW-HQDEIM",
}

METHOD_ORDER = [
    "Full", "Sliding Window", "Random", "Uniform", "StreamingLLM", "H2O",
    "SnapKV", "Q-DEIM-K", "Q-DEIM-KV", "ACL-QDEIM-KV",
    "Global Q-DEIM-KV (Oracle)", "HQ-DEIM", "AW-HQDEIM",
]

# Full is the reference; Global Q-DEIM-KV retains the complete evicted history
# and is therefore diagnostic/non-deployable.
DEPLOYABLE_METHODS = [
    "Sliding Window", "Random", "Uniform", "StreamingLLM", "H2O", "SnapKV",
    "Q-DEIM-K", "Q-DEIM-KV", "ACL-QDEIM-KV", "HQ-DEIM", "AW-HQDEIM",
]

DATASET_ORDER = ["novel", "scientific", "wikipedia", "news", "code"]
FOLDER_RE = re.compile(
    r"^results_all13_(?P<dataset>.+)_seed(?P<seed>\d+)_tau(?P<tau>\d+)$"
)

# Metrics used in the MAIN statistical analysis. Lower is better for both.
MAIN_METRICS = {
    "PPL": {
        "column": "delta_ppl_percent",
        "table_label": "ΔPPL (%)",
        "rank_label": "Mean ΔPPL rank across M",
        "sci": False,
        "digits": 3,
    },
    "KL": {
        "column": "kl_full_to_method",
        "table_label": "KL",
        "rank_label": "Mean KL rank across M",
        "sci": True,
        "digits": 3,
    },
}


# =============================================================================
# Basic utilities
# =============================================================================


def finite(v: Iterable[float]) -> np.ndarray:
    x = np.asarray(list(v), dtype=float)
    return x[np.isfinite(x)]


def mean_sd(v: Iterable[float]):
    x = finite(v)
    if len(x) == 0:
        return np.nan, np.nan, 0
    sd = float(x.std(ddof=1)) if len(x) > 1 else np.nan
    return float(x.mean()), sd, len(x)


def fmt_pm(mu, sd, digits=3, sci=False):
    if not np.isfinite(mu):
        return ""
    if sci:
        a = f"{mu:.3e}"
        b = f"{sd:.3e}" if np.isfinite(sd) else "NA"
    else:
        a = f"{mu:.{digits}f}"
        b = f"{sd:.{digits}f}" if np.isfinite(sd) else "NA"
    return f"{a} ± {b}"


def fmt_p(p):
    if not np.isfinite(p):
        return ""
    return f"{p:.2e}" if p < 1e-4 else f"{p:.4f}"


def parse_ints(spec):
    return sorted({int(x.strip()) for x in str(spec).split(",") if x.strip()})


def tau_from_tag(tag):
    return int(tag) / 100.0


def read_selected_w(folder: Path, df: pd.DataFrame):
    p = folder / "attention_window_report.json"
    if p.exists():
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            if "selected_W" in obj:
                return float(obj["selected_W"])
        except Exception:
            pass

    if "W" in df.columns:
        w = pd.to_numeric(df["W"], errors="coerce").dropna()
        if len(w):
            return float(w.iloc[0])
    return np.nan


# =============================================================================
# Load and prepare benchmark outputs
# =============================================================================


def load_all(root: Path):
    frames, runs = [], []

    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue

        m = FOLDER_RE.match(folder.name)
        if not m:
            continue

        csvp = folder / "kv_cache_comparison.csv"
        if not csvp.exists():
            print(f"[warning] missing {csvp}")
            continue

        dataset = m.group("dataset")
        seed = int(m.group("seed"))
        tag = m.group("tau")
        tau = tau_from_tag(tag)

        df = pd.read_csv(csvp)
        Wstar = read_selected_w(folder, df)

        runs.append({
            "dataset": dataset,
            "seed": seed,
            "tau_tag": tag,
            "tau": tau,
            "selected_W": Wstar,
            "folder": folder.name,
        })

        df["dataset"] = dataset
        df["seed"] = seed
        df["tau_tag"] = tag
        df["tau"] = tau
        df["selected_W"] = Wstar
        df["source_folder"] = folder.name

        df["method_raw"] = df["method"].astype(str).str.strip().str.lower()
        df["method"] = df["method_raw"].map(METHOD_NAME_MAP)

        unknown = sorted(
            df.loc[df["method"].isna(), "method_raw"].dropna().unique()
        )
        if unknown:
            print(f"[warning] {folder.name}: dropping unknown methods {unknown}")
            df = df[df["method"].notna()].copy()

        for c in [
            "W", "M", "cross_entropy", "perplexity", "kl_full_to_method",
            "logit_mse", "evaluated_tokens", "elapsed_seconds",
            "tokens_per_second", "memory_saving_percent",
            "compression_ratio_active_over_full",
            "active_kv_mb_at_report_length", "full_kv_mb_at_report_length",
            "deployable_storage_saving_percent", "deployable_storage_kv_mb",
            "qdeim_rank_energy_mean", "qdeim_condition_mean",
        ]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

        frames.append(df)

    if not frames:
        raise FileNotFoundError(
            f"No usable results_all13_* folders found in {root.resolve()}"
        )

    all_df = pd.concat(frames, ignore_index=True, sort=False)
    run_df = pd.DataFrame(runs).drop_duplicates(
        ["dataset", "seed", "tau_tag"]
    )

    # KL is now a required MAIN metric, not merely supplementary.
    if "kl_full_to_method" not in all_df.columns:
        raise KeyError(
            "The loaded benchmark CSV files do not contain "
            "'kl_full_to_method'. The benchmark must report "
            "KL(full || method) before this analysis can run."
        )

    return all_df, run_df


def add_relative_metrics(df):
    keys = ["dataset", "seed", "tau_tag"]

    full = (
        df[df["method"] == "Full"]
        .groupby(keys, as_index=False)
        .agg(
            full_perplexity=("perplexity", "mean"),
            full_cross_entropy=("cross_entropy", "mean"),
        )
    )

    x = df.merge(full, on=keys, how="left", validate="many_to_one")
    x["delta_ppl_percent"] = 100.0 * (
        x["perplexity"] / x["full_perplexity"] - 1.0
    )
    x["delta_ce"] = x["cross_entropy"] - x["full_cross_entropy"]

    x.loc[
        x["method"] == "Full",
        ["delta_ppl_percent", "delta_ce"],
    ] = 0.0

    # KL is already measured directly against the Full model by the benchmark.
    # Force Full to exactly zero to remove any irrelevant floating-point residue.
    if "kl_full_to_method" in x.columns:
        x.loc[x["method"] == "Full", "kl_full_to_method"] = 0.0

    return x


def rows_for_tau_m(df, tag, M):
    q = df[df["tau_tag"] == tag]

    # Full and Sliding do not use historical M, so repeat them for each matched
    # M comparison exactly as in the original analysis.
    fixed = q[q["method"].isin(["Full", "Sliding Window"])]

    dep = q[
        (~q["method"].isin(["Full", "Sliding Window"]))
        & np.isclose(q["M"].astype(float), float(M))
    ]

    out = pd.concat([fixed, dep], ignore_index=True, sort=False)
    out["comparison_M"] = M
    return out


def dataset_seed_mean(g, metric):
    z = g[["dataset", "seed", metric]].copy()
    z[metric] = pd.to_numeric(z[metric], errors="coerce")
    z = z.dropna()

    if z.empty:
        return pd.DataFrame(columns=["dataset", metric])

    # First average repeated rows within dataset/seed (normally one row).
    z = z.groupby(["dataset", "seed"], as_index=False)[metric].mean()

    # Then average the three seeds to form ONE value per dataset.
    z = z.groupby("dataset", as_index=False)[metric].mean()
    return z


def cross_domain(g, metric):
    z = dataset_seed_mean(g, metric)
    return mean_sd(z[metric])


def dataset_method_matrix(df, tag, M, metric):
    """
    Return a [dataset x deployable-method] matrix after:
      seed averaging -> one value per dataset/method.

    Lower is better for both Delta PPL and KL.
    """
    q = rows_for_tau_m(df, tag, M)
    q = q[q["method"].isin(DEPLOYABLE_METHODS)]

    z = q.groupby(
        ["dataset", "seed", "method"], as_index=False
    )[metric].mean()
    z = z.groupby(
        ["dataset", "method"], as_index=False
    )[metric].mean()

    p = z.pivot(index="dataset", columns="method", values=metric)
    methods = [m for m in DEPLOYABLE_METHODS if m in p.columns]

    if not methods:
        return pd.DataFrame()

    return p[methods].dropna()


# =============================================================================
# Table A: W* and memory saving
# =============================================================================


def build_table_A(df, runs, tags, Ms):
    rows = []

    for tag in tags:
        r = runs[runs["tau_tag"] == tag]
        wm, ws, _ = mean_sd(r["selected_W"])
        wmin = r["selected_W"].min() if len(r) else np.nan
        wmax = r["selected_W"].max() if len(r) else np.nan

        row = {
            "τ": f"{tau_from_tag(tag):.2f}",
            "W* mean ± SD": fmt_pm(wm, ws, 2),
            "W* range": (
                f"{int(wmin)}–{int(wmax)}"
                if np.isfinite(wmin) and np.isfinite(wmax)
                else ""
            ),
        }

        s = rows_for_tau_m(df, tag, Ms[0])
        s = s[s["method"] == "Sliding Window"]
        mu, sd, _ = cross_domain(s, "memory_saving_percent")
        row["Sliding KV saving (%)"] = fmt_pm(mu, sd, 2)

        for M in Ms:
            q = rows_for_tau_m(df, tag, M)
            q = q[q["method"] == "AW-HQDEIM"]
            mu, sd, _ = cross_domain(q, "memory_saving_percent")
            row[f"M={M} KV saving (%)"] = fmt_pm(mu, sd, 2)

        rows.append(row)

    return pd.DataFrame(rows)


# =============================================================================
# Tables B1-B4: Delta PPL + KL together
# =============================================================================


def tau_mean_ranks(df, tag, Ms, metric):
    """Mean dataset ranks pooled across the requested M values for one metric."""
    pieces = []

    for M in Ms:
        p = dataset_method_matrix(df, tag, M, metric)
        if not p.empty:
            pieces.append(
                p.rank(axis=1, ascending=True, method="average")
            )

    if not pieces:
        return {}

    rr = pd.concat(pieces, axis=0)
    return {c: float(rr[c].mean()) for c in rr.columns}


def build_tau_table(df, tag, Ms):
    """
    Main B table containing BOTH Delta PPL and KL for every M.

    Column order is paired by M:
      M=8 DeltaPPL | M=8 KL | M=16 DeltaPPL | M=16 KL | ...
    followed by independent mean-rank columns for Delta PPL and KL.
    """
    present = set(df.loc[df["tau_tag"] == tag, "method"])

    ppl_ranks = tau_mean_ranks(
        df, tag, Ms, MAIN_METRICS["PPL"]["column"]
    )
    kl_ranks = tau_mean_ranks(
        df, tag, Ms, MAIN_METRICS["KL"]["column"]
    )

    rows = []

    for method in METHOD_ORDER:
        if method not in present:
            continue

        row = {"Method": method}

        for M in Ms:
            q = rows_for_tau_m(df, tag, M)
            g = q[q["method"] == method]

            # Delta PPL
            mu, sd, _ = cross_domain(g, "delta_ppl_percent")
            row[f"M={M} ΔPPL (%)"] = fmt_pm(mu, sd, digits=3, sci=False)

            # KL(full || method)
            mu, sd, _ = cross_domain(g, "kl_full_to_method")
            row[f"M={M} KL"] = fmt_pm(mu, sd, sci=True)

        # Full and non-deployable Global Q-DEIM are intentionally unranked.
        row["Mean ΔPPL rank across M"] = (
            f"{ppl_ranks[method]:.3f}" if method in ppl_ranks else ""
        )
        row["Mean KL rank across M"] = (
            f"{kl_ranks[method]:.3f}" if method in kl_ranks else ""
        )

        rows.append(row)

    return pd.DataFrame(rows)


def build_secondary(df, tag, Ms, metric, label):
    """Retained for supplementary metrics such as Logit MSE."""
    present = set(df.loc[df["tau_tag"] == tag, "method"])
    rows = []

    for method in METHOD_ORDER:
        if method not in present:
            continue

        row = {"Method": method}
        for M in Ms:
            q = rows_for_tau_m(df, tag, M)
            g = q[q["method"] == method]
            mu, sd, _ = cross_domain(g, metric)
            row[f"M={M} {label}"] = fmt_pm(mu, sd, sci=True)
        rows.append(row)

    return pd.DataFrame(rows)


# =============================================================================
# Friedman tests and Kendall W, generic over PPL or KL
# =============================================================================


def safe_friedman(p):
    a = p.to_numpy(dtype=float)
    if a.size == 0:
        return np.nan, np.nan
    if np.all(np.ptp(a, axis=1) == 0):
        return 0.0, 1.0

    s, pv = friedmanchisquare(*[a[:, j] for j in range(a.shape[1])])
    return float(s), float(pv)


def build_friedman(df, tags, Ms, metric, metric_label):
    """Build Friedman statistics for ONE metric only."""
    rows = []

    for tag in tags:
        for M in Ms:
            p = dataset_method_matrix(df, tag, M, metric)

            if p.shape[1] < 3 or len(p) < 3:
                continue

            chi2, pv = safe_friedman(p)
            ranks = (
                p.rank(axis=1, ascending=True, method="average")
                .mean()
                .sort_values()
            )

            n, k = len(p), p.shape[1]
            W = (
                chi2 / (n * (k - 1))
                if np.isfinite(chi2) and k > 1
                else np.nan
            )

            def rk(name):
                return (
                    round(float(ranks[name]), 3)
                    if name in ranks.index
                    else np.nan
                )

            rows.append({
                "Metric": metric_label,
                "τ": f"{tau_from_tag(tag):.2f}",
                "M": M,
                "N datasets": n,
                "N deployable methods": k,
                "Friedman χ²": round(chi2, 4),
                "p-value raw": float(pv),
                "Kendall W": round(W, 4),
                "Best method": ranks.index[0],
                "Best mean rank": round(float(ranks.iloc[0]), 3),
                "Q-DEIM-KV rank": rk("Q-DEIM-KV"),
                "ACL-QDEIM-KV rank": rk("ACL-QDEIM-KV"),
                "HQ-DEIM rank": rk("HQ-DEIM"),
                "AW-HQDEIM rank": rk("AW-HQDEIM"),
                "Complete rank order": " < ".join(
                    f"{m} ({ranks[m]:.2f})" for m in ranks.index
                ),
            })

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    # Because there are multiple (tau,M) omnibus tests for the same metric,
    # report Holm adjustment across all configurations as an additional column.
    out["Holm-adjusted p across τ,M"] = holm(
        out["p-value raw"].to_numpy(float)
    )

    out["p-value"] = out["p-value raw"].map(fmt_p)
    out["Holm-adjusted p"] = out["Holm-adjusted p across τ,M"].map(fmt_p)

    # Keep raw numeric p-values as well because they are useful for downstream
    # analysis, but place formatted publication columns near the front.
    ordered = [
        "Metric", "τ", "M", "N datasets", "N deployable methods",
        "Friedman χ²", "p-value", "Holm-adjusted p", "Kendall W",
        "Best method", "Best mean rank", "Q-DEIM-KV rank",
        "ACL-QDEIM-KV rank", "HQ-DEIM rank", "AW-HQDEIM rank",
        "Complete rank order", "p-value raw",
        "Holm-adjusted p across τ,M",
    ]
    return out[ordered]


# =============================================================================
# Overall ranks, generic over PPL or KL
# =============================================================================


def build_overall_ranks(df, tags, Ms, metric, metric_label):
    rec = []

    for tag in tags:
        for M in Ms:
            p = dataset_method_matrix(df, tag, M, metric)
            if p.empty:
                continue

            r = p.rank(axis=1, ascending=True, method="average")

            for d in r.index:
                for m in r.columns:
                    rec.append({
                        "metric": metric_label,
                        "method": m,
                        "rank": float(r.loc[d, m]),
                    })

    rr = pd.DataFrame(rec)
    if rr.empty:
        return pd.DataFrame()

    out = (
        rr.groupby(["metric", "method"], as_index=False)
        .agg(
            mean_rank=("rank", "mean"),
            rank_sd=("rank", lambda x: np.std(x, ddof=1)),
            N_blocks=("rank", "size"),
        )
        .sort_values("mean_rank")
        .reset_index(drop=True)
    )

    out.insert(1, "Overall position", np.arange(1, len(out) + 1))
    out["mean_rank"] = out["mean_rank"].round(3)
    out["rank_sd"] = out["rank_sd"].round(3)

    return out.rename(
        columns={"metric": "Metric", "method": "Method"}
    )


# =============================================================================
# Holm correction, rank-biserial effect, and AW-HQDEIM post-hoc tests
# =============================================================================


def holm(pvals):
    """Holm step-down adjusted p-values in original input order."""
    p = np.asarray(pvals, float)
    if p.size == 0:
        return p

    order = np.argsort(p)
    s = p[order]
    adj = np.empty_like(s)
    run = 0.0
    m = len(s)

    for i, v in enumerate(s):
        run = max(run, (m - i) * v)
        adj[i] = min(run, 1.0)

    back = np.empty_like(adj)
    back[order] = adj
    return back


def rank_biserial(aw, comp):
    """
    Paired rank-biserial effect for d = AW - comparator.

    Because lower is better for BOTH Delta PPL and KL:
      negative effect -> AW-HQDEIM tends to be better
      positive effect -> comparator tends to be better
    """
    d = np.asarray(aw) - np.asarray(comp)
    d = d[np.isfinite(d)]
    d = d[d != 0]

    if len(d) == 0:
        return 0.0

    ranks = pd.Series(np.abs(d)).rank(method="average").to_numpy()
    wp = ranks[d > 0].sum()
    wn = ranks[d < 0].sum()
    return float((wp - wn) / (wp + wn))


def build_pairwise(df, tags, Ms, metric, metric_label):
    """AW-HQDEIM versus every other deployable method for ONE metric."""
    rows = []

    for tag in tags:
        for M in Ms:
            p = dataset_method_matrix(df, tag, M, metric)
            temp, pvals = [], []

            for comp in [m for m in DEPLOYABLE_METHODS if m != "AW-HQDEIM"]:
                if "AW-HQDEIM" not in p.columns or comp not in p.columns:
                    continue

                pair = p[["AW-HQDEIM", comp]].dropna()
                if len(pair) < 3:
                    continue

                aw = pair["AW-HQDEIM"].to_numpy(float)
                other = pair[comp].to_numpy(float)
                diff = aw - other

                if np.allclose(diff, 0):
                    stat, pv = 0.0, 1.0
                else:
                    try:
                        stat, pv = wilcoxon(
                            aw,
                            other,
                            alternative="two-sided",
                            method="auto",
                        )
                    except ValueError:
                        stat, pv = np.nan, 1.0

                wins = int(np.sum(aw < other))
                ties = int(np.sum(np.isclose(aw, other)))
                losses = int(np.sum(aw > other))

                temp.append({
                    "Metric": metric_label,
                    "τ": f"{tau_from_tag(tag):.2f}",
                    "M": M,
                    "Comparator": comp,
                    "N datasets": len(pair),
                    f"AW minus comparator {metric_label} mean": float(diff.mean()),
                    "AW wins/ties/losses": f"{wins}/{ties}/{losses}",
                    "Wilcoxon statistic": (
                        float(stat) if np.isfinite(stat) else np.nan
                    ),
                    "raw p": float(pv),
                    "rank-biserial effect": rank_biserial(aw, other),
                })
                pvals.append(float(pv))

            if temp:
                adj = holm(pvals)
                for row, ap in zip(temp, adj):
                    row["Holm-adjusted p"] = float(ap)
                    rows.append(row)

    return pd.DataFrame(rows)


# =============================================================================
# Per-dataset means and LaTeX helper
# =============================================================================


def build_dataset_means(df, tags, Ms):
    frames = []

    metrics = [
        c for c in [
            "delta_ppl_percent",
            "perplexity",
            "cross_entropy",
            "kl_full_to_method",
            "logit_mse",
            "memory_saving_percent",
            "tokens_per_second",
        ]
        if c in df.columns
    ]

    for tag in tags:
        for M in Ms:
            q = rows_for_tau_m(df, tag, M)
            g = q.groupby(
                ["dataset", "method"], as_index=False
            )[metrics].mean(numeric_only=True)
            g["tau"] = tau_from_tag(tag)
            g["M_comparison"] = M
            frames.append(g)

    return (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame()
    )


def save_latex(df, path, caption, label):
    path.write_text(
        df.to_latex(
            index=False,
            escape=False,
            caption=caption,
            label=label,
        ),
        encoding="utf-8",
    )


# =============================================================================
# CLI and main
# =============================================================================


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("all13_publication_report"),
    )
    p.add_argument("--tau-tags", default="070,080,085,090")
    p.add_argument("--m-values", default="8,16,32,64")
    p.add_argument("--write-latex", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    tags = [x.strip() for x in args.tau_tags.split(",") if x.strip()]
    Ms = parse_ints(args.m_values)

    df, runs = load_all(args.root)
    df = add_relative_metrics(df)

    print("\n[loaded design]")
    print("datasets:", sorted(df["dataset"].unique()))
    print("seeds   :", sorted(df["seed"].unique()))
    print("tau     :", sorted(df["tau"].unique()))
    print("methods :", [m for m in METHOD_ORDER if m in set(df["method"])])
    print("M values:", Ms)
    print("main metrics: ΔPPL (%) and KL(Full || method)")

    print("\n[completeness]")
    for tag in tags:
        q = runs[runs["tau_tag"] == tag]
        print(
            f"tau={tau_from_tag(tag):.2f}: "
            f"{len(q)}/15 dataset-seed runs"
        )

    out = args.out_dir.resolve()
    supp = out / "supplementary"
    out.mkdir(parents=True, exist_ok=True)
    supp.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # Raw/supplementary merged outputs
    # -------------------------------------------------------------------------
    df.to_csv(
        supp / "all_results_merged_with_metadata.csv",
        index=False,
    )
    runs.to_csv(
        supp / "run_level_Wstar.csv",
        index=False,
    )
    build_dataset_means(df, tags, Ms).to_csv(
        supp / "per_dataset_seed_mean_results.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Table A
    # -------------------------------------------------------------------------
    A = build_table_A(df, runs, tags, Ms)
    A.to_csv(
        out / "Table_A_Window_Memory_by_Tau.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Tables B1-B4: Delta PPL + KL in the SAME main tables
    # -------------------------------------------------------------------------
    tau_tables = []

    for i, tag in enumerate(tags, 1):
        B = build_tau_table(df, tag, Ms)
        B.to_csv(
            out / f"Table_B{i}_Method_Comparison_tau{tag}.csv",
            index=False,
        )
        tau_tables.append((i, tag, B))

        # Keep the old standalone KL supplementary table for convenience,
        # although KL is now also in the main B table.
        build_secondary(
            df,
            tag,
            Ms,
            "kl_full_to_method",
            "KL",
        ).to_csv(
            supp / f"Supplementary_KL_tau{tag}.csv",
            index=False,
        )

        build_secondary(
            df,
            tag,
            Ms,
            "logit_mse",
            "Logit MSE",
        ).to_csv(
            supp / f"Supplementary_LogitMSE_tau{tag}.csv",
            index=False,
        )

    # -------------------------------------------------------------------------
    # Table C: Friedman analyses SEPARATELY for Delta PPL and KL
    # -------------------------------------------------------------------------
    C_ppl = build_friedman(
        df,
        tags,
        Ms,
        metric="delta_ppl_percent",
        metric_label="ΔPPL (%)",
    )
    C_kl = build_friedman(
        df,
        tags,
        Ms,
        metric="kl_full_to_method",
        metric_label="KL(Full||method)",
    )

    C_ppl.to_csv(
        out / "Table_C1_Friedman_PPL_by_Tau_M.csv",
        index=False,
    )
    C_kl.to_csv(
        out / "Table_C2_Friedman_KL_by_Tau_M.csv",
        index=False,
    )

    C = pd.concat([C_ppl, C_kl], ignore_index=True, sort=False)
    C.to_csv(
        out / "Table_C_Friedman_Statistics_by_Tau_M.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Table D: overall ranks SEPARATELY for Delta PPL and KL
    # -------------------------------------------------------------------------
    D_ppl = build_overall_ranks(
        df,
        tags,
        Ms,
        metric="delta_ppl_percent",
        metric_label="ΔPPL (%)",
    )
    D_kl = build_overall_ranks(
        df,
        tags,
        Ms,
        metric="kl_full_to_method",
        metric_label="KL(Full||method)",
    )

    D_ppl.to_csv(
        out / "Table_D1_Overall_Deployable_Mean_Ranks_PPL.csv",
        index=False,
    )
    D_kl.to_csv(
        out / "Table_D2_Overall_Deployable_Mean_Ranks_KL.csv",
        index=False,
    )

    D = pd.concat([D_ppl, D_kl], ignore_index=True, sort=False)
    D.to_csv(
        out / "Table_D_Overall_Deployable_Mean_Ranks.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # AW-HQDEIM post-hoc: Delta PPL and KL SEPARATELY
    # -------------------------------------------------------------------------
    P_ppl = build_pairwise(
        df,
        tags,
        Ms,
        metric="delta_ppl_percent",
        metric_label="ΔPPL (%)",
    )
    P_kl = build_pairwise(
        df,
        tags,
        Ms,
        metric="kl_full_to_method",
        metric_label="KL(Full||method)",
    )

    P_ppl.to_csv(
        supp / "AW_HQDEIM_Wilcoxon_Holm_PostHoc_PPL.csv",
        index=False,
    )
    P_kl.to_csv(
        supp / "AW_HQDEIM_Wilcoxon_Holm_PostHoc_KL.csv",
        index=False,
    )

    P = pd.concat([P_ppl, P_kl], ignore_index=True, sort=False)
    P.to_csv(
        supp / "AW_HQDEIM_Wilcoxon_Holm_PostHoc.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Optional LaTeX
    # -------------------------------------------------------------------------
    if args.write_latex:
        save_latex(
            A,
            out / "Table_A_Window_Memory_by_Tau.tex",
            "Attention-calibrated local-window size and KV-memory saving versus $\\tau$.",
            "tab:tau_window_memory",
        )

        for i, tag, B in tau_tables:
            save_latex(
                B,
                out / f"Table_B{i}_Method_Comparison_tau{tag}.tex",
                (
                    f"Cross-domain KV-cache comparison for "
                    f"$\\tau={tau_from_tag(tag):.2f}$. Entries report both "
                    "relative perplexity degradation and "
                    "$D_{\\mathrm{KL}}(p_{\\mathrm{Full}}\\Vert "
                    "p_{\\mathrm{method}})$; lower is better for both metrics."
                ),
                f"tab:all13_tau{tag}",
            )

        save_latex(
            C_ppl,
            out / "Table_C1_Friedman_PPL_by_Tau_M.tex",
            "Friedman tests and mean ranks across text domains using relative perplexity degradation.",
            "tab:tau_friedman_ppl",
        )
        save_latex(
            C_kl,
            out / "Table_C2_Friedman_KL_by_Tau_M.tex",
            "Friedman tests and mean ranks across text domains using $D_{\\mathrm{KL}}(p_{\\mathrm{Full}}\\Vert p_{\\mathrm{method}})$.",
            "tab:tau_friedman_kl",
        )
        save_latex(
            D_ppl,
            out / "Table_D1_Overall_Deployable_Mean_Ranks_PPL.tex",
            "Overall mean ranks of deployable KV-cache methods using relative perplexity degradation.",
            "tab:overall_cache_ranks_ppl",
        )
        save_latex(
            D_kl,
            out / "Table_D2_Overall_Deployable_Mean_Ranks_KL.tex",
            "Overall mean ranks of deployable KV-cache methods using full-model KL divergence.",
            "tab:overall_cache_ranks_kl",
        )

    # -------------------------------------------------------------------------
    # Console summary
    # -------------------------------------------------------------------------
    print("\n" + "=" * 88)
    print("PUBLICATION TABLES CREATED: ΔPPL + KL")
    print("=" * 88)
    print(out)

    print(
        "\nAggregation: 3 seeds -> dataset mean -> mean ± SD across 5 datasets"
    )
    print("Friedman/Wilcoxon blocks: the 5 datasets")
    print(
        "Full and Global Q-DEIM-KV (Oracle) are excluded from deployable rankings."
    )
    print(
        "PPL and KL are ranked/tested independently; they are never combined into one score."
    )

    print("\nImportant: tau changes W for ALL methods in your shell protocol.")
    print(
        "Therefore tau=0.70, 0.80, 0.85, 0.90 should still be analyzed separately."
    )

    print("\nTABLE A PREVIEW")
    print(A.to_string(index=False))

    print("\nOVERALL ΔPPL RANK PREVIEW")
    print(D_ppl.to_string(index=False))

    print("\nOVERALL KL RANK PREVIEW")
    print(D_kl.to_string(index=False))


if __name__ == "__main__":
    main()
