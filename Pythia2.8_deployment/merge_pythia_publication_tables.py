#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Merge the publication CSV tables produced by the separate
Pythia-1B and Pythia-2.8B analysis scripts.

This script DOES NOT recompute any statistics.  It only combines the
already aggregated publication tables so that each final table reports
both model sizes.

Expected input folders
----------------------
kv_cache_publication_tables_pythia1b/
    Table1_Pythia1B_Main_M8_M32.csv
    Table2_Pythia1B_Friedman_Rank_Statistics.csv
    Table3_Pythia1B_Adaptive_Budget_Tradeoff.csv
    all_results_merged_pythia1b.csv                 [optional]

kv_cache_publication_tables_pythia28b/
    Table1_Pythia28B_Main_M8_M32.csv
    Table2_Pythia28B_Friedman_Rank_Statistics.csv
    Table3_Pythia28B_Adaptive_Budget_Tradeoff.csv
    all_results_merged_pythia28b.csv                [optional]

Outputs
-------
kv_cache_publication_tables_pythia_combined/
    Table1_Pythia_Combined_Main_M8_M32.csv
    Table2_Pythia_Combined_Friedman_Rank_Statistics.csv
    Table3_Pythia_Combined_Adaptive_Budget_Tradeoff.csv
    all_results_merged_pythia_combined.csv          [if both raw files exist]

Typical usage
-------------
python merge_pythia_publication_tables.py

or

python merge_pythia_publication_tables.py \
    --pythia1b-dir kv_cache_publication_tables_pythia1b \
    --pythia28b-dir kv_cache_publication_tables_pythia28b \
    --out-dir kv_cache_publication_tables_pythia_combined \
    --report-m 8,32
"""

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


MODEL_ORDER = ["Pythia-1B", "Pythia-2.8B"]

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


def parse_report_m(spec: str) -> list[float]:
    values = []
    for x in str(spec).split(","):
        x = x.strip()
        if x:
            values.append(float(x))
    if not values:
        raise ValueError("--report-m must contain at least one value.")
    return values


def report_tag(report_m: list[float]) -> str:
    return "_".join(
        f"M{int(m)}" if float(m).is_integer() else f"M{m:g}"
        for m in report_m
    )


def require_file(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"Required input file not found:\n  {path}\n\n"
            "Run the corresponding Pythia analysis script first."
        )
    return path


def read_csv_required(path: Path) -> pd.DataFrame:
    require_file(path)
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Input table is empty: {path}")
    return df


def add_or_fix_model_column(df: pd.DataFrame, model: str) -> pd.DataFrame:
    """
    Table 1 from the original scripts does not contain Model.
    Tables 2 and 3 already do.  This function handles both cases safely.
    """
    out = df.copy()

    if "Model" in out.columns:
        out["Model"] = model
    else:
        out.insert(0, "Model", model)

    return out


def sort_main_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    model_order = {m: i for i, m in enumerate(MODEL_ORDER)}
    method_order = {m: i for i, m in enumerate(METHOD_ORDER)}

    out["_model_order"] = out["Model"].map(model_order).fillna(999)

    if "Method" in out.columns:
        out["_method_order"] = out["Method"].map(method_order).fillna(999)
        out = out.sort_values(
            ["_model_order", "_method_order"],
            kind="stable",
        )
        out = out.drop(columns=["_model_order", "_method_order"])
    else:
        out = out.sort_values(["_model_order"], kind="stable")
        out = out.drop(columns=["_model_order"])

    return out.reset_index(drop=True)


def sort_statistical_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    model_order = {m: i for i, m in enumerate(MODEL_ORDER)}

    out["_model_order"] = out["Model"].map(model_order).fillna(999)
    sort_cols = ["_model_order"]

    if "M" in out.columns:
        out["_M_order"] = pd.to_numeric(out["M"], errors="coerce")
        sort_cols.append("_M_order")

    out = out.sort_values(sort_cols, kind="stable")

    drop_cols = [c for c in ["_model_order", "_M_order"] if c in out.columns]
    return out.drop(columns=drop_cols).reset_index(drop=True)


def sort_adaptive_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    model_order = {m: i for i, m in enumerate(MODEL_ORDER)}

    out["_model_order"] = out["Model"].map(model_order).fillna(999)
    sort_cols = ["_model_order"]

    if "M_max" in out.columns:
        out["_M_order"] = pd.to_numeric(out["M_max"], errors="coerce")
        sort_cols.append("_M_order")

    if "ε" in out.columns:
        out["_eps_order"] = pd.to_numeric(out["ε"], errors="coerce")
        sort_cols.append("_eps_order")

    out = out.sort_values(sort_cols, kind="stable", na_position="last")

    drop_cols = [
        c for c in ["_model_order", "_M_order", "_eps_order"]
        if c in out.columns
    ]
    return out.drop(columns=drop_cols).reset_index(drop=True)


def save_latex(df: pd.DataFrame, path: Path, caption: str, label: str) -> None:
    latex = df.to_latex(
        index=False,
        escape=False,
        caption=caption,
        label=label,
    )
    path.write_text(latex, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge Pythia-1B and Pythia-2.8B publication tables."
    )

    parser.add_argument(
        "--pythia1b-dir",
        type=Path,
        default=Path("kv_cache_publication_tables_pythia1b"),
        help="Directory containing Pythia-1B publication tables.",
    )

    parser.add_argument(
        "--pythia28b-dir",
        type=Path,
        default=Path("kv_cache_publication_tables_pythia28b"),
        help="Directory containing Pythia-2.8B publication tables.",
    )

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("kv_cache_publication_tables_pythia_combined"),
        help="Output directory for combined tables.",
    )

    parser.add_argument(
        "--report-m",
        type=str,
        default="8,32",
        help="Representative M values used in Table 1; default: 8,32.",
    )

    parser.add_argument(
        "--write-latex",
        action="store_true",
        help="Also write combined LaTeX tables.",
    )

    parser.add_argument(
        "--merge-long-results",
        action="store_true",
        help=(
            "Also concatenate all_results_merged_pythia1b.csv and "
            "all_results_merged_pythia28b.csv."
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    d1 = args.pythia1b_dir.expanduser().resolve()
    d28 = args.pythia28b_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    report_m = parse_report_m(args.report_m)
    tag = report_tag(report_m)

    # -------------------------------------------------------------------------
    # Input paths
    # -------------------------------------------------------------------------
    t1_1b_path = d1 / f"Table1_Pythia1B_Main_{tag}.csv"
    t1_28b_path = d28 / f"Table1_Pythia28B_Main_{tag}.csv"

    t2_1b_path = d1 / "Table2_Pythia1B_Friedman_Rank_Statistics.csv"
    t2_28b_path = d28 / "Table2_Pythia28B_Friedman_Rank_Statistics.csv"

    t3_1b_path = d1 / "Table3_Pythia1B_Adaptive_Budget_Tradeoff.csv"
    t3_28b_path = d28 / "Table3_Pythia28B_Adaptive_Budget_Tradeoff.csv"

    # -------------------------------------------------------------------------
    # Table 1
    # -------------------------------------------------------------------------
    t1_1b = add_or_fix_model_column(
        read_csv_required(t1_1b_path),
        "Pythia-1B",
    )
    t1_28b = add_or_fix_model_column(
        read_csv_required(t1_28b_path),
        "Pythia-2.8B",
    )

    if list(t1_1b.columns) != list(t1_28b.columns):
        raise ValueError(
            "Table 1 schemas do not match.\n"
            f"Pythia-1B columns:   {list(t1_1b.columns)}\n"
            f"Pythia-2.8B columns: {list(t1_28b.columns)}"
        )

    table1 = pd.concat([t1_1b, t1_28b], ignore_index=True)
    table1 = sort_main_table(table1)

    # -------------------------------------------------------------------------
    # Table 2
    # -------------------------------------------------------------------------
    t2_1b = add_or_fix_model_column(
        read_csv_required(t2_1b_path),
        "Pythia-1B",
    )
    t2_28b = add_or_fix_model_column(
        read_csv_required(t2_28b_path),
        "Pythia-2.8B",
    )

    if list(t2_1b.columns) != list(t2_28b.columns):
        raise ValueError(
            "Table 2 schemas do not match.\n"
            f"Pythia-1B columns:   {list(t2_1b.columns)}\n"
            f"Pythia-2.8B columns: {list(t2_28b.columns)}"
        )

    table2 = pd.concat([t2_1b, t2_28b], ignore_index=True)
    table2 = sort_statistical_table(table2)

    # -------------------------------------------------------------------------
    # Table 3
    # -------------------------------------------------------------------------
    t3_1b = add_or_fix_model_column(
        read_csv_required(t3_1b_path),
        "Pythia-1B",
    )
    t3_28b = add_or_fix_model_column(
        read_csv_required(t3_28b_path),
        "Pythia-2.8B",
    )

    if list(t3_1b.columns) != list(t3_28b.columns):
        raise ValueError(
            "Table 3 schemas do not match.\n"
            f"Pythia-1B columns:   {list(t3_1b.columns)}\n"
            f"Pythia-2.8B columns: {list(t3_28b.columns)}"
        )

    table3 = pd.concat([t3_1b, t3_28b], ignore_index=True)
    table3 = sort_adaptive_table(table3)

    # -------------------------------------------------------------------------
    # Save combined publication CSVs
    # -------------------------------------------------------------------------
    p1 = out_dir / f"Table1_Pythia_Combined_Main_{tag}.csv"
    p2 = out_dir / "Table2_Pythia_Combined_Friedman_Rank_Statistics.csv"
    p3 = out_dir / "Table3_Pythia_Combined_Adaptive_Budget_Tradeoff.csv"

    table1.to_csv(p1, index=False)
    table2.to_csv(p2, index=False)
    table3.to_csv(p3, index=False)

    # -------------------------------------------------------------------------
    # Optionally merge reconstructed long-form data too.
    # -------------------------------------------------------------------------
    merged_long_path = None

    if args.merge_long_results:
        raw1 = d1 / "all_results_merged_pythia1b.csv"
        raw28 = d28 / "all_results_merged_pythia28b.csv"

        raw1_df = read_csv_required(raw1)
        raw28_df = read_csv_required(raw28)

        if "model" not in raw1_df.columns:
            raw1_df.insert(0, "model", "Pythia-1B")
        else:
            raw1_df["model"] = "Pythia-1B"

        if "model" not in raw28_df.columns:
            raw28_df.insert(0, "model", "Pythia-2.8B")
        else:
            raw28_df["model"] = "Pythia-2.8B"

        merged_long = pd.concat(
            [raw1_df, raw28_df],
            ignore_index=True,
            sort=False,
        )

        merged_long_path = (
            out_dir / "all_results_merged_pythia_combined.csv"
        )
        merged_long.to_csv(merged_long_path, index=False)

    # -------------------------------------------------------------------------
    # Optional LaTeX
    # -------------------------------------------------------------------------
    if args.write_latex:
        save_latex(
            table1,
            out_dir / f"Table1_Pythia_Combined_Main_{tag}.tex",
            caption=(
                "KV-cache compression results for Pythia-1B and Pythia-2.8B. "
                "Values are mean $\\pm$ SD across the five datasets after "
                "averaging the three seeds within each dataset."
            ),
            label="tab:pythia_combined_main",
        )

        save_latex(
            table2,
            out_dir / "Table2_Pythia_Combined_Friedman_Rank_Statistics.tex",
            caption=(
                "Friedman tests and mean ranks for Pythia-1B and Pythia-2.8B "
                "based on relative perplexity degradation. The five datasets "
                "are the blocks for each model independently; Full is excluded "
                "because it is the reference."
            ),
            label="tab:pythia_combined_friedman",
        )

        save_latex(
            table3,
            out_dir / "Table3_Pythia_Combined_Adaptive_Budget_Tradeoff.tex",
            caption=(
                "Adaptive AW-HQDEIM tradeoff for Pythia-1B and Pythia-2.8B "
                "across the historical budget cap. Values are mean $\\pm$ SD "
                "across datasets after averaging seeds within each dataset."
            ),
            label="tab:pythia_combined_adaptive",
        )

    # -------------------------------------------------------------------------
    # Console summary
    # -------------------------------------------------------------------------
    print("\n" + "=" * 88)
    print("COMBINED PYTHIA PUBLICATION TABLES CREATED")
    print("=" * 88)
    print(f"Table 1 : {p1}")
    print(f"Table 2 : {p2}")
    print(f"Table 3 : {p3}")

    if merged_long_path is not None:
        print(f"Long data: {merged_long_path}")

    print("\nTABLE 1")
    print(table1.to_string(index=False))

    print("\nTABLE 2")
    print(table2.to_string(index=False))

    print("\nTABLE 3")
    print(table3.to_string(index=False))


if __name__ == "__main__":
    main()
