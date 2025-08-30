# A compact CLI tool that extracts quick insights from a CSV file.

import argparse
import json
import os
from collections import defaultdict
from typing import List, Tuple

import numpy as np
import pandas as pd


def load_csv(path: str, nrows: int = None) -> pd.DataFrame:
    # Try to parse dates heuristically for common date columns
    try:
        df = pd.read_csv(path, nrows=nrows, low_memory=False)
    except Exception as e:
        # fallback with engine python for weird CSVs
        df = pd.read_csv(path, nrows=nrows, engine="python")
    # attempt convert object columns with datetime-like content
    for col in df.select_dtypes(include="object").columns:
        try:
            parsed = pd.to_datetime(df[col], errors="coerce", infer_datetime_format=True)
            non_null = parsed.notna().sum()
            if non_null > 0 and non_null / max(1, len(df)) > 0.5:
                df[col] = parsed
        except Exception:
            pass
    return df


def top_correlations(df: pd.DataFrame, n: int = 10) -> List[Tuple[str, str, float]]:
    num = df.select_dtypes(include=[np.number])
    if num.shape[1] < 2:
        return []
    corr = num.corr().abs()
    corr_vals = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            corr_vals.append((cols[i], cols[j], float(corr.iloc[i, j])))
    corr_vals.sort(key=lambda x: x[2], reverse=True)
    return corr_vals[:n]


def detect_outliers_iqr(series: pd.Series) -> int:
    if series.dropna().size == 0:
        return 0
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return 0
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return int(((series < lower) | (series > upper)).sum())


def summarize(df: pd.DataFrame) -> dict:
    out = {}
    out["rows"], out["columns"] = df.shape
    out["dtypes"] = df.dtypes.astype(str).to_dict()
    out["head"] = df.head(5).to_dict(orient="list")
    # numeric summary
    num = df.select_dtypes(include=[np.number])
    if not num.empty:
        out["numeric_describe"] = num.describe().to_dict()
        out["numeric_skew"] = num.skew().to_dict()
        out["numeric_kurtosis"] = num.kurtosis().to_dict()
    else:
        out["numeric_describe"] = {}
    # categorical / object summary
    obj = df.select_dtypes(include=["object", "category", "datetime", "bool"])
    cols_summary = {}
    for col in df.columns:
        s = df[col]
        miss = float(s.isna().sum()) / max(1, len(s))
        uniq = int(s.nunique(dropna=True))
        top_val = None
        top_freq = None
        try:
            top_series = s.dropna().value_counts().head(3)
            top = top_series.to_dict()
            if top:
                top_val = list(top.items())
                top_freq = top_series.iloc[0] if not top_series.empty else None
        except Exception:
            top_val = None
        cols_summary[col] = {
            "dtype": str(s.dtype),
            "missing_ratio": round(miss, 4),
            "unique_values": uniq,
            "top_values_sample": top_val,
        }
        if np.issubdtype(s.dtype, np.number):
            cols_summary[col]["outliers_iqr_count"] = detect_outliers_iqr(s)
    out["columns_summary"] = cols_summary
    # correlations
    out["top_correlations"] = [
        {"col1": a, "col2": b, "abs_corr": c} for a, b, c in top_correlations(df, n=20)
    ]
    # potential date columns
    potential_dates = [c for c in df.columns if np.issubdtype(df[c].dtype, np.datetime64)]
    out["detected_datetime_columns"] = potential_dates
    return out


def save_report(report: dict, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "insights_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    # also produce a lightweight CSV with basic column summary
    rows = []
    for col, meta in report["columns_summary"].items():
        rows.append(
            {
                "column": col,
                "dtype": meta.get("dtype"),
                "missing_ratio": meta.get("missing_ratio"),
                "unique_values": meta.get("unique_values"),
                "outliers_iqr_count": meta.get("outliers_iqr_count", ""),
            }
        )
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "columns_summary.csv"), index=False)
    return json_path


def print_short(report: dict):
    print(f"Rows: {report['rows']}, Columns: {report['columns']}")
    print("Detected dtypes (sample):")
    for col, dt in list(report["dtypes"].items())[:10]:
        print(f"  {col}: {dt}")
    print("\nTop 10 columns by missing ratio:")
    missing = sorted(
        report["columns_summary"].items(),
        key=lambda kv: kv[1]["missing_ratio"],
        reverse=True,
    )
    for col, meta in missing[:10]:
        print(f"  {col}: missing={meta['missing_ratio']:.2%}, unique={meta['unique_values']}")
    if report["top_correlations"]:
        print("\nTop correlations (abs):")
        for item in report["top_correlations"][:10]:
            print(f"  {item['col1']} - {item['col2']}: {item['abs_corr']:.3f}")
    if report.get("detected_datetime_columns"):
        print("\nDetected datetime columns:")
        for c in report["detected_datetime_columns"]:
            print(f"  {c}")


def main():
    parser = argparse.ArgumentParser(description="Quick CSV insights")
    parser.add_argument("csv", help="Path to CSV file")
    parser.add_argument("--sample", type=int, default=None, help="Read only first N rows (for speed)")
    parser.add_argument("--out", default="insights_out", help="Output directory for JSON/CSV summaries")
    parser.add_argument("--no-save", action="store_true", help="Don't save reports to disk")
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        print("File not found:", args.csv)
        return

    print("Loading CSV (this may take a bit)...")
    df = load_csv(args.csv, nrows=args.sample)
    print("Computing summary...")
    report = summarize(df)
    print_short(report)
    if not args.no_save:
        path = save_report(report, args.out)
        print(f"\nSaved summary JSON to {path} and column CSV to {args.out}/columns_summary.csv")
    else:
        print("\nRun without --no-save to save JSON/CSV reports.")


if __name__ == "__main__":
    main()