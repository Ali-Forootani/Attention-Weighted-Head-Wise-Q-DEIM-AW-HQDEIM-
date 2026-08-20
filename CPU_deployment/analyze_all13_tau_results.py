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

Main outputs:
  Table_A_Window_Memory_by_Tau.csv
  Table_B1_Method_Comparison_tau070.csv
  Table_B2_Method_Comparison_tau080.csv
  Table_B3_Method_Comparison_tau085.csv
  Table_B4_Method_Comparison_tau090.csv
  Table_C_Friedman_Statistics_by_Tau_M.csv
  Table_D_Overall_Deployable_Mean_Ranks.csv

Aggregation:
  1) pair each method with Full within dataset/seed/tau;
  2) average the 3 seeds inside each dataset;
  3) report mean ± SD across the 5 datasets;
  4) use the 5 datasets as Friedman blocks.

Important: because the shell script uses --auto_select_window and does not
pass --sweep_w, selected_W becomes the common W for ALL methods in that run.
Thus tau changes the common recent-window budget for every method.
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
FOLDER_RE = re.compile(r"^results_all13_(?P<dataset>.+)_seed(?P<seed>\d+)_tau(?P<tau>\d+)$")


def finite(v: Iterable[float]) -> np.ndarray:
    x = np.asarray(list(v), dtype=float)
    return x[np.isfinite(x)]


def mean_sd(v: Iterable[float]):
    x = finite(v)
    if len(x) == 0:
        return np.nan, np.nan, 0
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else np.nan, len(x)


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
            "dataset": dataset, "seed": seed, "tau_tag": tag,
            "tau": tau, "selected_W": Wstar, "folder": folder.name,
        })

        df["dataset"] = dataset
        df["seed"] = seed
        df["tau_tag"] = tag
        df["tau"] = tau
        df["selected_W"] = Wstar
        df["source_folder"] = folder.name
        df["method_raw"] = df["method"].astype(str).str.strip().str.lower()
        df["method"] = df["method_raw"].map(METHOD_NAME_MAP)
        unknown = sorted(df.loc[df["method"].isna(), "method_raw"].dropna().unique())
        if unknown:
            print(f"[warning] {folder.name}: dropping unknown methods {unknown}")
            df = df[df["method"].notna()].copy()

        for c in [
            "W", "M", "cross_entropy", "perplexity", "kl_full_to_method",
            "logit_mse", "evaluated_tokens", "elapsed_seconds", "tokens_per_second",
            "memory_saving_percent", "compression_ratio_active_over_full",
            "active_kv_mb_at_report_length", "full_kv_mb_at_report_length",
            "deployable_storage_saving_percent", "deployable_storage_kv_mb",
            "qdeim_rank_energy_mean", "qdeim_condition_mean",
        ]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        frames.append(df)

    if not frames:
        raise FileNotFoundError(f"No usable results_all13_* folders found in {root.resolve()}")

    all_df = pd.concat(frames, ignore_index=True, sort=False)
    run_df = pd.DataFrame(runs).drop_duplicates(["dataset", "seed", "tau_tag"])
    return all_df, run_df


def add_relative_metrics(df):
    keys = ["dataset", "seed", "tau_tag"]
    full = (df[df["method"] == "Full"]
            .groupby(keys, as_index=False)
            .agg(full_perplexity=("perplexity", "mean"),
                 full_cross_entropy=("cross_entropy", "mean")))
    x = df.merge(full, on=keys, how="left", validate="many_to_one")
    x["delta_ppl_percent"] = 100.0 * (x["perplexity"] / x["full_perplexity"] - 1.0)
    x["delta_ce"] = x["cross_entropy"] - x["full_cross_entropy"]
    x.loc[x["method"] == "Full", ["delta_ppl_percent", "delta_ce"]] = 0.0
    return x


def rows_for_tau_m(df, tag, M):
    q = df[df["tau_tag"] == tag]
    fixed = q[q["method"].isin(["Full", "Sliding Window"])]
    dep = q[(~q["method"].isin(["Full", "Sliding Window"])) &
            np.isclose(q["M"].astype(float), float(M))]
    out = pd.concat([fixed, dep], ignore_index=True, sort=False)
    out["comparison_M"] = M
    return out


def dataset_seed_mean(g, metric):
    z = g[["dataset", "seed", metric]].copy()
    z[metric] = pd.to_numeric(z[metric], errors="coerce")
    z = z.dropna()
    if z.empty:
        return pd.DataFrame(columns=["dataset", metric])
    z = z.groupby(["dataset", "seed"], as_index=False)[metric].mean()
    z = z.groupby("dataset", as_index=False)[metric].mean()
    return z


def cross_domain(g, metric):
    z = dataset_seed_mean(g, metric)
    return mean_sd(z[metric])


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
            "W* range": f"{int(wmin)}–{int(wmax)}" if np.isfinite(wmin) and np.isfinite(wmax) else "",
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


def tau_mean_ranks(df, tag, Ms):
    pieces = []
    for M in Ms:
        q = rows_for_tau_m(df, tag, M)
        q = q[q["method"].isin(DEPLOYABLE_METHODS)]
        z = q.groupby(["dataset", "seed", "method"], as_index=False)["delta_ppl_percent"].mean()
        z = z.groupby(["dataset", "method"], as_index=False)["delta_ppl_percent"].mean()
        p = z.pivot(index="dataset", columns="method", values="delta_ppl_percent")
        methods = [m for m in DEPLOYABLE_METHODS if m in p.columns]
        p = p[methods].dropna()
        if not p.empty:
            pieces.append(p.rank(axis=1, ascending=True, method="average"))
    if not pieces:
        return {}
    rr = pd.concat(pieces, axis=0)
    return {c: float(rr[c].mean()) for c in rr.columns}


def build_tau_table(df, tag, Ms):
    present = set(df.loc[df["tau_tag"] == tag, "method"])
    ranks = tau_mean_ranks(df, tag, Ms)
    rows = []
    for method in METHOD_ORDER:
        if method not in present:
            continue
        row = {"Method": method}
        for M in Ms:
            q = rows_for_tau_m(df, tag, M)
            g = q[q["method"] == method]
            mu, sd, _ = cross_domain(g, "delta_ppl_percent")
            row[f"M={M} ΔPPL (%)"] = fmt_pm(mu, sd, 3)
        row["Mean rank across M"] = f"{ranks[method]:.3f}" if method in ranks else ""
        rows.append(row)
    return pd.DataFrame(rows)


def build_secondary(df, tag, Ms, metric, label):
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


def safe_friedman(p):
    a = p.to_numpy(dtype=float)
    if a.size == 0:
        return np.nan, np.nan
    if np.all(np.ptp(a, axis=1) == 0):
        return 0.0, 1.0
    s, pv = friedmanchisquare(*[a[:, j] for j in range(a.shape[1])])
    return float(s), float(pv)


def build_friedman(df, tags, Ms):
    rows = []
    for tag in tags:
        for M in Ms:
            q = rows_for_tau_m(df, tag, M)
            q = q[q["method"].isin(DEPLOYABLE_METHODS)]
            z = q.groupby(["dataset", "seed", "method"], as_index=False)["delta_ppl_percent"].mean()
            z = z.groupby(["dataset", "method"], as_index=False)["delta_ppl_percent"].mean()
            p = z.pivot(index="dataset", columns="method", values="delta_ppl_percent")
            methods = [m for m in DEPLOYABLE_METHODS if m in p.columns]
            if len(methods) < 3:
                continue
            p = p[methods].dropna()
            if len(p) < 3:
                continue
            chi2, pv = safe_friedman(p)
            ranks = p.rank(axis=1, ascending=True, method="average").mean().sort_values()
            n, k = len(p), len(methods)
            W = chi2 / (n * (k - 1)) if np.isfinite(chi2) and k > 1 else np.nan
            def rk(name):
                return round(float(ranks[name]), 3) if name in ranks.index else np.nan
            rows.append({
                "τ": f"{tau_from_tag(tag):.2f}", "M": M,
                "N datasets": n, "N deployable methods": k,
                "Friedman χ²": round(chi2, 4), "p-value": fmt_p(pv),
                "Kendall W": round(W, 4),
                "Best method": ranks.index[0], "Best mean rank": round(float(ranks.iloc[0]), 3),
                "Q-DEIM-KV rank": rk("Q-DEIM-KV"),
                "ACL-QDEIM-KV rank": rk("ACL-QDEIM-KV"),
                "HQ-DEIM rank": rk("HQ-DEIM"),
                "AW-HQDEIM rank": rk("AW-HQDEIM"),
                "Complete rank order": " < ".join(f"{m} ({ranks[m]:.2f})" for m in ranks.index),
            })
    return pd.DataFrame(rows)


def build_overall_ranks(df, tags, Ms):
    rec = []
    for tag in tags:
        for M in Ms:
            q = rows_for_tau_m(df, tag, M)
            q = q[q["method"].isin(DEPLOYABLE_METHODS)]
            z = q.groupby(["dataset", "seed", "method"], as_index=False)["delta_ppl_percent"].mean()
            z = z.groupby(["dataset", "method"], as_index=False)["delta_ppl_percent"].mean()
            p = z.pivot(index="dataset", columns="method", values="delta_ppl_percent")
            methods = [m for m in DEPLOYABLE_METHODS if m in p.columns]
            p = p[methods].dropna()
            if p.empty:
                continue
            r = p.rank(axis=1, ascending=True, method="average")
            for d in r.index:
                for m in methods:
                    rec.append({"method": m, "rank": float(r.loc[d, m])})
    rr = pd.DataFrame(rec)
    if rr.empty:
        return pd.DataFrame()
    out = (rr.groupby("method", as_index=False)
           .agg(mean_rank=("rank", "mean"), rank_sd=("rank", lambda x: np.std(x, ddof=1)), N_blocks=("rank", "size"))
           .sort_values("mean_rank").reset_index(drop=True))
    out.insert(0, "Overall position", np.arange(1, len(out) + 1))
    out["mean_rank"] = out["mean_rank"].round(3)
    out["rank_sd"] = out["rank_sd"].round(3)
    return out.rename(columns={"method": "Method"})


def holm(pvals):
    p = np.asarray(pvals, float)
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
    d = np.asarray(aw) - np.asarray(comp)
    d = d[np.isfinite(d)]
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    ranks = pd.Series(np.abs(d)).rank(method="average").to_numpy()
    wp = ranks[d > 0].sum()
    wn = ranks[d < 0].sum()
    return float((wp - wn) / (wp + wn))


def build_pairwise(df, tags, Ms):
    rows = []
    for tag in tags:
        for M in Ms:
            q = rows_for_tau_m(df, tag, M)
            q = q[q["method"].isin(DEPLOYABLE_METHODS)]
            z = q.groupby(["dataset", "seed", "method"], as_index=False)["delta_ppl_percent"].mean()
            z = z.groupby(["dataset", "method"], as_index=False)["delta_ppl_percent"].mean()
            p = z.pivot(index="dataset", columns="method", values="delta_ppl_percent")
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
                        stat, pv = wilcoxon(aw, other, alternative="two-sided", method="auto")
                    except ValueError:
                        stat, pv = np.nan, 1.0
                temp.append({
                    "τ": f"{tau_from_tag(tag):.2f}", "M": M, "Comparator": comp,
                    "N datasets": len(pair), "AW minus comparator ΔPPL mean": float(diff.mean()),
                    "AW wins/ties/losses": f"{np.sum(aw < other)}/{np.sum(np.isclose(aw, other))}/{np.sum(aw > other)}",
                    "Wilcoxon statistic": float(stat) if np.isfinite(stat) else np.nan,
                    "raw p": float(pv), "rank-biserial effect": rank_biserial(aw, other),
                })
                pvals.append(float(pv))
            if temp:
                adj = holm(pvals)
                for row, ap in zip(temp, adj):
                    row["Holm-adjusted p"] = float(ap)
                    rows.append(row)
    return pd.DataFrame(rows)


def build_dataset_means(df, tags, Ms):
    frames = []
    metrics = [c for c in ["delta_ppl_percent", "perplexity", "cross_entropy", "kl_full_to_method", "logit_mse", "memory_saving_percent", "tokens_per_second"] if c in df.columns]
    for tag in tags:
        for M in Ms:
            q = rows_for_tau_m(df, tag, M)
            g = q.groupby(["dataset", "method"], as_index=False)[metrics].mean(numeric_only=True)
            g["tau"] = tau_from_tag(tag)
            g["M_comparison"] = M
            frames.append(g)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def save_latex(df, path, caption, label):
    path.write_text(df.to_latex(index=False, escape=False, caption=caption, label=label), encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out-dir", type=Path, default=Path("all13_publication_report"))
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

    print("\n[completeness]")
    for tag in tags:
        q = runs[runs["tau_tag"] == tag]
        print(f"tau={tau_from_tag(tag):.2f}: {len(q)}/15 dataset-seed runs")

    out = args.out_dir.resolve()
    supp = out / "supplementary"
    out.mkdir(parents=True, exist_ok=True)
    supp.mkdir(parents=True, exist_ok=True)

    df.to_csv(supp / "all_results_merged_with_metadata.csv", index=False)
    runs.to_csv(supp / "run_level_Wstar.csv", index=False)
    build_dataset_means(df, tags, Ms).to_csv(supp / "per_dataset_seed_mean_results.csv", index=False)

    A = build_table_A(df, runs, tags, Ms)
    A.to_csv(out / "Table_A_Window_Memory_by_Tau.csv", index=False)

    tau_tables = []
    for i, tag in enumerate(tags, 1):
        B = build_tau_table(df, tag, Ms)
        B.to_csv(out / f"Table_B{i}_Method_Comparison_tau{tag}.csv", index=False)
        tau_tables.append((i, tag, B))
        build_secondary(df, tag, Ms, "kl_full_to_method", "KL").to_csv(supp / f"Supplementary_KL_tau{tag}.csv", index=False)
        build_secondary(df, tag, Ms, "logit_mse", "Logit MSE").to_csv(supp / f"Supplementary_LogitMSE_tau{tag}.csv", index=False)

    C = build_friedman(df, tags, Ms)
    C.to_csv(out / "Table_C_Friedman_Statistics_by_Tau_M.csv", index=False)

    D = build_overall_ranks(df, tags, Ms)
    D.to_csv(out / "Table_D_Overall_Deployable_Mean_Ranks.csv", index=False)

    build_pairwise(df, tags, Ms).to_csv(supp / "AW_HQDEIM_Wilcoxon_Holm_PostHoc.csv", index=False)

    if args.write_latex:
        save_latex(A, out / "Table_A_Window_Memory_by_Tau.tex",
                   "Attention-calibrated local-window size and KV-memory saving versus $\\tau$.",
                   "tab:tau_window_memory")
        for i, tag, B in tau_tables:
            save_latex(B, out / f"Table_B{i}_Method_Comparison_tau{tag}.tex",
                       f"Cross-domain KV-cache comparison for $\\tau={tau_from_tag(tag):.2f}$. Entries are relative perplexity degradation (\\%).",
                       f"tab:all13_tau{tag}")
        save_latex(C, out / "Table_C_Friedman_Statistics_by_Tau_M.tex",
                   "Friedman tests and mean ranks across text domains.",
                   "tab:tau_friedman")
        save_latex(D, out / "Table_D_Overall_Deployable_Mean_Ranks.tex",
                   "Overall mean ranks of deployable KV-cache methods.",
                   "tab:overall_cache_ranks")

    print("\n" + "=" * 80)
    print("PUBLICATION TABLES CREATED")
    print("=" * 80)
    print(out)
    print("\nAggregation: 3 seeds -> dataset mean -> mean ± SD across 5 datasets")
    print("Friedman blocks: the 5 datasets")
    print("Full and Global Q-DEIM-KV (Oracle) are excluded from deployable rankings.")
    print("\nImportant: tau changes W for ALL methods in your shell protocol.")
    print("Therefore tau=0.70, 0.80, 0.85, 0.90 should be analyzed separately.")
    print("\nTABLE A PREVIEW")
    print(A.to_string(index=False))
    print("\nOVERALL RANK PREVIEW")
    print(D.to_string(index=False))


if __name__ == "__main__":
    main()
