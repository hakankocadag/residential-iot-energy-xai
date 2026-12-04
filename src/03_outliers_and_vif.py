"""Phase 1 - Script 03: Outlier Detection, Feature Engineering & VIF Diagnostics.

Performs:
1. Target surge detection via DBSCAN (raw eps=35, min_samples=5 and standardized
   thresholds) plus Z-score/IQR benchmarks, retaining all rows as physical surges.
2. Multivariate input-space density anomaly detection via LocalOutlierFactor.
3. Temporal & thermodynamic feature preparation (weekday dummies, cyclical hour
   sin/cos, and indoor-outdoor thermal gradient T2 - T_out).
4. Variance Inflation Factor (VIF) diagnostics proving severe multicollinearity,
   saved to outputs/tables/vif_table.csv and outputs/summaries/outliers_vif_summary.json.
"""

from __future__ import annotations

import inspect
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

# statsmodels >= 0.15 standardizes columns inside variance_inflation_factor by default, which turns
# the "uncentered" VIF into a centered one, and caps R^2 at 1 - 1e-15 so exact collinearity yields
# ~1e15 instead of inf. Pass standardize=False where supported and map huge values to inf so the
# outputs are identical on statsmodels 0.14 and 0.15+.
_VIF_KWARGS = (
    {"standardize": False}
    if "standardize" in inspect.signature(variance_inflation_factor).parameters
    else {}
)
VIF_INF_THRESHOLD = 1e10

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "energydata_complete.csv"
VIF_CSV_PATH = PROJECT_ROOT / "outputs" / "tables" / "vif_table.csv"
SUMMARY_JSON_PATH = PROJECT_ROOT / "outputs" / "summaries" / "outliers_vif_summary.json"

DAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


def summarize_surge_mask(df: pd.DataFrame, mask: np.ndarray, label: str) -> dict[str, Any]:
    """Summarize flagged surge observations and their timestamp distribution."""
    total_rows = len(df)
    count = int(mask.sum())
    pct = float(100.0 * count / total_rows)
    if count == 0:
        return {
            "method": label,
            "flagged_count": 0,
            "flagged_pct": 0.0,
            "min_wh": None,
            "max_wh": None,
            "mean_wh": None,
            "hourly_distribution": {},
            "day_of_week_distribution": {},
            "month_distribution": {},
            "top_extreme_surges": [],
        }

    subset = df.loc[mask, ["date", "Appliances"]].copy()
    subset["hour"] = subset["date"].dt.hour
    subset["day_name"] = subset["date"].dt.day_name()
    subset["month"] = subset["date"].dt.strftime("%Y-%m")

    hour_dist = {
        f"{int(k):02d}": int(v)
        for k, v in subset["hour"].value_counts().sort_index().items()
    }
    day_dist = {
        day: int((subset["day_name"] == day).sum())
        for day in DAY_ORDER
        if (subset["day_name"] == day).sum() > 0
    }
    month_dist = {
        str(k): int(v)
        for k, v in subset["month"].value_counts().sort_index().items()
    }
    top_extremes = [
        {"timestamp": str(row["date"]), "Appliances_Wh": float(row["Appliances"])}
        for _, row in subset.sort_values("Appliances", ascending=False).head(10).iterrows()
    ]

    return {
        "method": label,
        "flagged_count": count,
        "flagged_pct": pct,
        "min_wh": float(subset["Appliances"].min()),
        "max_wh": float(subset["Appliances"].max()),
        "mean_wh": float(subset["Appliances"].mean()),
        "hourly_distribution": hour_dist,
        "day_of_week_distribution": day_dist,
        "month_distribution": month_dist,
        "top_extreme_surges": top_extremes,
    }


def detect_target_surges(df: pd.DataFrame) -> dict[str, Any]:
    """Run DBSCAN (raw & standardized) plus Z-score/IQR benchmarks on Appliances."""
    raw_target = df[["Appliances"]].to_numpy(dtype=float)
    scaled_target = StandardScaler().fit_transform(raw_target)

    db_raw = DBSCAN(eps=35, min_samples=5).fit_predict(raw_target)
    raw_result = summarize_surge_mask(df, db_raw == -1, "DBSCAN_raw(eps=35, min_samples=5)")

    std_results = {}
    for eps_val in (0.5, 0.3, 0.2):
        labels = DBSCAN(eps=eps_val, min_samples=5).fit_predict(scaled_target)
        key = f"DBSCAN_std(eps={eps_val}, min_samples=5)"
        std_results[key] = summarize_surge_mask(df, labels == -1, key)

    z_scores = (df["Appliances"] - df["Appliances"].mean()) / df["Appliances"].std(ddof=0)
    z3_result = summarize_surge_mask(df, (z_scores > 3.0).to_numpy(), "Z_score > 3.0")

    q1 = df["Appliances"].quantile(0.25)
    q3 = df["Appliances"].quantile(0.75)
    iqr = q3 - q1
    iqr_upper = float(q3 + 1.5 * iqr)
    iqr_result = summarize_surge_mask(df, (df["Appliances"] > iqr_upper).to_numpy(), f"IQR_fence(>{iqr_upper:.1f} Wh)")

    return {
        "raw_dbscan": raw_result,
        "standardized_dbscan": std_results,
        "statistical_benchmarks": {
            "z_score_gt_3": z3_result,
            "iqr_upper_fence_wh": iqr_upper,
            "iqr_outliers": iqr_result,
        },
        "retained_rows": int(len(df)),
        "retention_rationale": (
            "All DBSCAN and statistical high-consumption surge points are retained in the "
            "dataset because they correspond to genuine residential electrical appliance "
            "cycles (e.g., HVAC, ovens, washing/drying loads) rather than sensor corruption."
        ),
    }


def detect_input_lof_outliers(df: pd.DataFrame) -> dict[str, Any]:
    """Run LocalOutlierFactor(n_neighbors=20) on standardized continuous input features."""
    input_cols = [c for c in df.columns if c not in ("date", "Appliances")]
    x_scaled = StandardScaler().fit_transform(df[input_cols].to_numpy(dtype=float))

    lof = LocalOutlierFactor(n_neighbors=20)
    labels = lof.fit_predict(x_scaled)
    scores = lof.negative_outlier_factor_

    outlier_mask = labels == -1
    outlier_count = int(outlier_mask.sum())
    outlier_pct = float(100.0 * outlier_count / len(df))

    overlap_with_appliances_iqr = int(
        (outlier_mask & (df["Appliances"] > (df["Appliances"].quantile(0.75) + 1.5 * (df["Appliances"].quantile(0.75) - df["Appliances"].quantile(0.25))))).sum()
    )

    return {
        "n_neighbors": 20,
        "num_input_features": len(input_cols),
        "input_features": input_cols,
        "outlier_count": outlier_count,
        "inlier_count": int((~outlier_mask).sum()),
        "outlier_pct": outlier_pct,
        "negative_outlier_factor_summary": {
            "min": float(np.min(scores)),
            "p01": float(np.percentile(scores, 1)),
            "median": float(np.median(scores)),
            "max": float(np.max(scores)),
        },
        "overlap_with_appliances_iqr_surges": overlap_with_appliances_iqr,
    }


def engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build weekday dummies, cyclical hour sin/cos, and thermal gradient T2 - T_out."""
    feat_df = df.copy()

    weekday_dummies = pd.get_dummies(feat_df["date"].dt.day_name(), dtype=int)
    weekday_dummies = weekday_dummies.reindex(columns=DAY_ORDER, fill_value=0)
    for col in DAY_ORDER:
        feat_df[col] = weekday_dummies[col]

    # Continuous time of day (hours + minutes), consistent with NSM / 86400 in src/04 and src/05
    hour = feat_df["date"].dt.hour.astype(float) + feat_df["date"].dt.minute.astype(float) / 60.0
    feat_df["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    feat_df["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    feat_df["thermal_gradient_T2_Tout"] = feat_df["T2"] - feat_df["T_out"]

    weekday_counts = {day: int(feat_df[day].sum()) for day in DAY_ORDER}
    grad = feat_df["thermal_gradient_T2_Tout"]

    summary = {
        "engineered_columns": DAY_ORDER + ["hour_sin", "hour_cos", "thermal_gradient_T2_Tout"],
        "resulting_shape": {"rows": int(feat_df.shape[0]), "columns": int(feat_df.shape[1])},
        "weekday_row_counts": weekday_counts,
        "hour_cyclical_norm_check_max_error": float(
            np.max(np.abs(feat_df["hour_sin"] ** 2 + feat_df["hour_cos"] ** 2 - 1.0))
        ),
        "thermal_gradient_T2_Tout_stats": {
            "mean": float(grad.mean()),
            "std": float(grad.std()),
            "min": float(grad.min()),
            "median": float(grad.median()),
            "max": float(grad.max()),
        },
    }
    return feat_df, summary


def _compute_vif_series(df_features: pd.DataFrame, with_constant: bool) -> dict[str, float]:
    """Compute VIF per feature column, optionally prepending a constant intercept."""
    x_df = df_features.astype(float)
    if with_constant:
        x_mat = add_constant(x_df, has_constant="add")
        col_names = list(x_mat.columns)
        start_idx = 1  # skip const column at index 0
    else:
        x_mat = x_df
        col_names = list(x_mat.columns)
        start_idx = 0

    x_arr = x_mat.to_numpy(dtype=float)
    results: dict[str, float] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.simplefilter("ignore", UserWarning)  # statsmodels >= 0.15 condition-number warning
        for idx in range(start_idx, len(col_names)):
            feat_name = col_names[idx]
            vif_val = float(variance_inflation_factor(x_arr, idx, **_VIF_KWARGS))
            results[feat_name] = float("inf") if vif_val >= VIF_INF_THRESHOLD else vif_val
    return results


def compute_vif_diagnostics(feat_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute centered, uncentered, and collinear-inclusive VIF diagnostics."""
    rv_max_abs_diff = float(np.max(np.abs(feat_df["rv1"] - feat_df["rv2"])))

    distinct_continuous_cols = [
        c for c in feat_df.columns
        if c not in ("date", "Appliances", "rv2", "thermal_gradient_T2_Tout", *DAY_ORDER, "hour_sin", "hour_cos")
    ]
    collinear_inclusive_cols = distinct_continuous_cols + ["rv2", "thermal_gradient_T2_Tout"]

    vif_centered = _compute_vif_series(feat_df[distinct_continuous_cols], with_constant=True)
    vif_uncentered = _compute_vif_series(feat_df[distinct_continuous_cols], with_constant=False)
    vif_with_duplicates = _compute_vif_series(feat_df[collinear_inclusive_cols], with_constant=True)

    rows = []
    for feat in collinear_inclusive_cols:
        rows.append(
            {
                "Feature": feat,
                "VIF_Centered": vif_centered.get(feat, np.nan),
                "VIF_Uncentered": vif_uncentered.get(feat, np.nan),
                "VIF_With_Collinear_Duplicates": vif_with_duplicates.get(feat, np.nan),
            }
        )

    vif_df = (
        pd.DataFrame(rows)
        .sort_values(by="VIF_Centered", ascending=False, na_position="last")
        .reset_index(drop=True)
    )

    top10_centered = [
        {
            "Feature": str(r["Feature"]),
            "VIF_Centered": float(r["VIF_Centered"]),
            "VIF_Uncentered": float(r["VIF_Uncentered"]),
        }
        for _, r in vif_df.dropna(subset=["VIF_Centered"]).head(10).iterrows()
    ]

    exact_inf_features = [
        str(r["Feature"])
        for _, r in vif_df.iterrows()
        if np.isinf(r["VIF_With_Collinear_Duplicates"])
    ]

    centered_vals = vif_df["VIF_Centered"].dropna()
    summary = {
        "distinct_continuous_feature_count": len(distinct_continuous_cols),
        "rv1_rv2_max_abs_diff": rv_max_abs_diff,
        "count_vif_centered_gt_10": int((centered_vals > 10.0).sum()),
        "count_vif_centered_gt_5": int((centered_vals > 5.0).sum()),
        "exact_inf_features_when_duplicates_included": exact_inf_features,
        "top_10_highest_vif_centered": top10_centered,
    }
    return vif_df, summary


def main() -> None:
    """Execute outlier detection, feature prep, and VIF diagnostics."""
    VIF_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])

    surge_summary = detect_target_surges(df)
    lof_summary = detect_input_lof_outliers(df)
    feat_df, feat_summary = engineer_features(df)
    vif_df, vif_summary = compute_vif_diagnostics(feat_df)

    vif_df.to_csv(VIF_CSV_PATH, index=False)
    print(f"[INFO] Saved VIF table to {VIF_CSV_PATH}")

    full_summary = {
        "target_surge_detection": surge_summary,
        "input_space_lof": lof_summary,
        "feature_engineering_prep": feat_summary,
        "multicollinearity_vif": vif_summary,
    }
    with SUMMARY_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2)
    print(f"[INFO] Saved summary JSON to {SUMMARY_JSON_PATH}")

    print("\n" + "=" * 72)
    print("PHASE 1 - OUTLIER & MULTICOLLINEARITY SUMMARY")
    print("=" * 72)
    raw_db = surge_summary["raw_dbscan"]
    print(f"DBSCAN Raw (eps=35, min_samples=5): {raw_db['flagged_count']} surges ({raw_db['flagged_pct']:.3f}%)")
    for name, res in surge_summary["standardized_dbscan"].items():
        print(f"  {name}: {res['flagged_count']} surges ({res['flagged_pct']:.3f}%) | range: {res['min_wh']} - {res['max_wh']} Wh")
    print(f"Z-score > 3.0 surges: {surge_summary['statistical_benchmarks']['z_score_gt_3']['flagged_count']}")
    print(f"IQR upper fence ({surge_summary['statistical_benchmarks']['iqr_upper_fence_wh']:.1f} Wh) surges: {surge_summary['statistical_benchmarks']['iqr_outliers']['flagged_count']}")
    print(f"LOF (n_neighbors=20) input outliers: {lof_summary['outlier_count']} ({lof_summary['outlier_pct']:.3f}%)")
    print(f"Engineered FeatureFrame shape: {feat_summary['resulting_shape']['rows']} x {feat_summary['resulting_shape']['columns']}")
    print(f"Features with Centered VIF > 10: {vif_summary['count_vif_centered_gt_10']} / {vif_summary['distinct_continuous_feature_count']}")
    print("\nTop 10 Highest Centered VIF Features:")
    print(vif_df.head(10).to_string(index=False))
    print("=" * 72)


if __name__ == "__main__":
    main()
