"""Phase 1 - Script 01: Data Ingestion & Comprehensive Audit.

Downloads the UCI Appliances Energy Prediction dataset if not cached locally,
verifies schema integrity, temporal continuity, missing values, and computes
distribution diagnostics for both raw and log-transformed target 'Appliances'.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00374/"
    "energydata_complete.csv"
)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "energydata_complete.csv"
REPORT_PATH = PROJECT_ROOT / "outputs" / "summaries" / "audit_summary.json"


def download_dataset(url: str, destination: Path) -> None:
    """Download the dataset to destination if not already present."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        size_mb = destination.stat().st_size / (1024 * 1024)
        print(f"[INFO] Dataset already present at {destination} ({size_mb:.2f} MiB).")
        return

    print(f"[INFO] Downloading dataset from {url} ...")
    urllib.request.urlretrieve(url, destination)
    if not destination.exists() or destination.stat().st_size == 0:
        raise RuntimeError(f"Download failed or produced empty file at {destination}.")
    size_mb = destination.stat().st_size / (1024 * 1024)
    print(f"[INFO] Download complete: {destination} ({size_mb:.2f} MiB).")


def compute_series_stats(series: pd.Series) -> dict[str, float]:
    """Compute descriptive and shape statistics for a numeric series."""
    desc = series.describe(percentiles=[0.25, 0.5, 0.75])
    return {
        "count": int(desc["count"]),
        "mean": float(desc["mean"]),
        "std": float(desc["std"]),
        "min": float(desc["min"]),
        "q25": float(desc["25%"]),
        "median": float(desc["50%"]),
        "q75": float(desc["75%"]),
        "max": float(desc["max"]),
        "iqr": float(desc["75%"] - desc["25%"]),
        "skewness": float(series.skew()),
        "kurtosis": float(series.kurt()),
    }


def lf_normalized_size(path: Path) -> int:
    """Return the file size in bytes after normalizing CRLF line endings to LF."""
    return len(path.read_bytes().replace(b"\r\n", b"\n"))


def run_audit(df: pd.DataFrame) -> dict[str, Any]:
    """Perform dataset integrity checks and return structured audit metrics."""
    rows, cols = df.shape
    date_min = df["date"].min()
    date_max = df["date"].max()
    duration = date_max - date_min
    is_monotonic = bool(df["date"].is_monotonic_increasing)
    duplicate_timestamps = int(df["date"].duplicated().sum())
    duplicate_rows = int(df.duplicated().sum())

    time_diffs = df["date"].diff().dropna().value_counts()
    time_step_counts = {str(k): int(v) for k, v in time_diffs.items()}

    missing_per_col = {col: int(cnt) for col, cnt in df.isnull().sum().items()}
    total_missing = int(sum(missing_per_col.values()))
    dtypes_map = {col: str(dtype) for col, dtype in df.dtypes.items()}

    raw_stats = compute_series_stats(df["Appliances"])
    log1p_stats = compute_series_stats(np.log1p(df["Appliances"]))
    log_stats = compute_series_stats(np.log(df["Appliances"]))

    return {
        "dataset_path": DATA_PATH.relative_to(PROJECT_ROOT).as_posix(),
        # Size of the file with LF line endings (as committed to Git), so the value
        # does not depend on whether the checkout converted line endings to CRLF.
        "file_size_bytes": lf_normalized_size(DATA_PATH),
        "file_size_bytes_on_disk": int(DATA_PATH.stat().st_size),
        "shape": {"rows": int(rows), "columns": int(cols)},
        "columns": list(df.columns),
        "dtypes": dtypes_map,
        "temporal_audit": {
            "start_timestamp": str(date_min),
            "end_timestamp": str(date_max),
            "duration_days": float(duration.total_seconds() / 86400.0),
            "duration_str": str(duration),
            "is_monotonic_increasing": is_monotonic,
            "duplicate_timestamps": duplicate_timestamps,
            "duplicate_rows": duplicate_rows,
            "time_step_value_counts": time_step_counts,
        },
        "missing_values": {
            "total_missing": total_missing,
            "per_column": missing_per_col,
        },
        "target_statistics": {
            "Appliances_raw_Wh": raw_stats,
            "Appliances_log1p": log1p_stats,
            "Appliances_log": log_stats,
        },
    }


def print_audit_report(audit: dict[str, Any]) -> None:
    """Pretty-print the dataset audit findings to stdout."""
    shape = audit["shape"]
    temporal = audit["temporal_audit"]
    missing = audit["missing_values"]
    raw = audit["target_statistics"]["Appliances_raw_Wh"]
    log1p = audit["target_statistics"]["Appliances_log1p"]
    log_plain = audit["target_statistics"]["Appliances_log"]

    print("=" * 72)
    print("PHASE 1 - DATA AUDIT SUMMARY")
    print("=" * 72)
    print(f"Dimensions       : {shape['rows']:,} rows x {shape['columns']} columns")
    print(f"File Size        : {audit['file_size_bytes']:,} bytes")
    print(
        f"Date Range       : {temporal['start_timestamp']} -> "
        f"{temporal['end_timestamp']} ({temporal['duration_days']:.2f} days)"
    )
    print(f"Monotonic Time   : {temporal['is_monotonic_increasing']}")
    print(f"Duplicate Rows   : {temporal['duplicate_rows']} | Dup Timestamps: {temporal['duplicate_timestamps']}")
    print(f"Time Step Counts : {temporal['time_step_value_counts']}")
    print(f"Total Missing    : {missing['total_missing']} across all {shape['columns']} columns")

    print("\nMissing Values per Column:")
    for col, cnt in missing["per_column"].items():
        print(f"  - {col:<14}: {cnt}")

    print("\nTarget Variable 'Appliances' Statistics:")
    header = f"{'Metric':<12} | {'Raw (Wh)':>14} | {'log1p(Wh)':>14} | {'log(Wh)':>14}"
    print(header)
    print("-" * len(header))
    for metric in ["mean", "std", "min", "q25", "median", "q75", "max", "skewness", "kurtosis"]:
        print(f"{metric:<12} | {raw[metric]:>14.4f} | {log1p[metric]:>14.4f} | {log_plain[metric]:>14.4f}")
    print("=" * 72)


def main() -> None:
    """Execute data ingestion and audit pipeline."""
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    download_dataset(DATA_URL, DATA_PATH)
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    audit = run_audit(df)
    print_audit_report(audit)

    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print(f"[INFO] Saved audit summary to {REPORT_PATH}")


if __name__ == "__main__":
    main()
