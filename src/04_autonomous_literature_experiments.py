"""Phase 2 - Script 04: Autonomous Literature Comparison & 4 Deep-Dive Experiments.

Critically benchmarks and extends Candanedo et al. (2017), "Data driven prediction
models of energy use of appliances in a low-energy house" (Energy & Buildings 140),
across four structured experiments:
  1. Experiment 1: Fixing the Linear Model Failure (Raw vs. Log1p Target, Engineered
     Features, RidgeCV/LassoCV/ElasticNetCV, Residual Normality, Noise Elimination).
  2. Experiment 2: Overfitting & Temporal Data Leakage Investigation (Random 75/25 vs.
     Strict Chronological Split, Autocorrelation & Press_mm_hg/NSM Date-Lookup Proof).
  3. Experiment 3: Predictor Subset Ablation Study (Replicating & Extending Table 6
     across Full, No-Lights, Indoor WSN+Time, and Weather+Time subsets).
  4. Experiment 4: Solving the Paper's Open Problem — TreeSHAP & LinearSHAP Optimal
     Indoor Sensor Placement (9 rooms vs. Top-3 Pareto subset).

Outputs:
  - outputs/figures/04_linear_diagnostics.png (300 DPI)
  - outputs/figures/05_ablation_and_overfitting.png (300 DPI)
  - outputs/figures/06_shap_sensor_optimization.png (300 DPI)
  - outputs/figures/07_shap_beeswarm_and_waterfall.png (300 DPI)
  - outputs/tables/literature_experiment_results.csv
  - outputs/summaries/literature_experiment_summary.json
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import xgboost as xgb
from matplotlib.patches import Patch
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, Lasso, LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "energydata_complete.csv"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
SUMMARIES_DIR = PROJECT_ROOT / "outputs" / "summaries"
RESULTS_CSV_PATH = TABLES_DIR / "literature_experiment_results.csv"
SUMMARY_JSON_PATH = SUMMARIES_DIR / "literature_experiment_summary.json"

RANDOM_STATE = 42
TRAIN_SIZE = 14803
TEST_SIZE = 4932

DAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

SENSOR_ZONES: dict[int, dict[str, str]] = {
    1: {"code": "Zone1_Kitchen", "label": "T1/RH_1 (Kitchen)", "temp": "T1", "rh": "RH_1"},
    2: {"code": "Zone2_Living", "label": "T2/RH_2 (Living Room)", "temp": "T2", "rh": "RH_2"},
    3: {"code": "Zone3_Laundry", "label": "T3/RH_3 (Laundry)", "temp": "T3", "rh": "RH_3"},
    4: {"code": "Zone4_Office", "label": "T4/RH_4 (Office)", "temp": "T4", "rh": "RH_4"},
    5: {"code": "Zone5_Bathroom", "label": "T5/RH_5 (Bathroom)", "temp": "T5", "rh": "RH_5"},
    6: {"code": "Zone6_NorthExt", "label": "T6/RH_6 (North Ext.)", "temp": "T6", "rh": "RH_6"},
    7: {"code": "Zone7_Ironing", "label": "T7/RH_7 (Ironing)", "temp": "T7", "rh": "RH_7"},
    8: {"code": "Zone8_Teen2", "label": "T8/RH_8 (Teen Room 2)", "temp": "T8", "rh": "RH_8"},
    9: {"code": "Zone9_Parents", "label": "T9/RH_9 (Parents Room)", "temp": "T9", "rh": "RH_9"},
}

PAPER_BASELINES = [
    {
        "Experiment": "Paper_Baseline",
        "Model": "Paper_LM_OLS",
        "Split": "Random_75_25_Paper",
        "Feature_Set": "Paper_All",
        "Target_Scale": "Raw_Wh",
        "Train_RMSE": 93.21,
        "Train_R2": 0.18,
        "Train_MAE": 53.13,
        "Train_MAPE_pct": 61.32,
        "Test_RMSE": 93.18,
        "Test_R2": 0.16,
        "Test_Adj_R2": np.nan,
        "Test_MAE": 51.97,
        "Test_MAPE_pct": 59.93,
    },
    {
        "Experiment": "Paper_Baseline",
        "Model": "Paper_SVM_Radial",
        "Split": "Random_75_25_Paper",
        "Feature_Set": "Paper_All",
        "Target_Scale": "Raw_Wh",
        "Train_RMSE": 39.35,
        "Train_R2": 0.85,
        "Train_MAE": 15.08,
        "Train_MAPE_pct": 15.60,
        "Test_RMSE": 70.74,
        "Test_R2": 0.52,
        "Test_Adj_R2": np.nan,
        "Test_MAE": 31.36,
        "Test_MAPE_pct": 29.76,
    },
    {
        "Experiment": "Paper_Baseline",
        "Model": "Paper_RF",
        "Split": "Random_75_25_Paper",
        "Feature_Set": "Paper_All",
        "Target_Scale": "Raw_Wh",
        "Train_RMSE": 29.61,
        "Train_R2": 0.92,
        "Train_MAE": 13.75,
        "Train_MAPE_pct": 13.43,
        "Test_RMSE": 68.48,
        "Test_R2": 0.54,
        "Test_Adj_R2": np.nan,
        "Test_MAE": 31.85,
        "Test_MAPE_pct": 31.39,
    },
    {
        "Experiment": "Paper_Baseline",
        "Model": "Paper_GBM_Full",
        "Split": "Random_75_25_Paper",
        "Feature_Set": "Subset1_Full_With_Lights",
        "Target_Scale": "Raw_Wh",
        "Train_RMSE": 17.56,
        "Train_R2": 0.97,
        "Train_MAE": 11.97,
        "Train_MAPE_pct": 16.27,
        "Test_RMSE": 66.65,
        "Test_R2": 0.57,
        "Test_Adj_R2": np.nan,
        "Test_MAE": 35.22,
        "Test_MAPE_pct": 38.29,
    },
    {
        "Experiment": "Paper_Baseline",
        "Model": "Paper_GBM_NoLights",
        "Split": "Random_75_25_Paper",
        "Feature_Set": "Subset2_No_Lights",
        "Target_Scale": "Raw_Wh",
        "Train_RMSE": 17.90,
        "Train_R2": 0.97,
        "Train_MAE": 12.24,
        "Train_MAPE_pct": 16.66,
        "Test_RMSE": 66.21,
        "Test_R2": 0.58,
        "Test_Adj_R2": np.nan,
        "Test_MAE": 35.24,
        "Test_MAPE_pct": 38.65,
    },
    {
        "Experiment": "Paper_Baseline",
        "Model": "Paper_GBM_WSN_Only",
        "Split": "Random_75_25_Paper",
        "Feature_Set": "Subset3_WSN_Time_Only",
        "Target_Scale": "Raw_Wh",
        "Train_RMSE": 18.83,
        "Train_R2": 0.97,
        "Train_MAE": 12.85,
        "Train_MAPE_pct": 17.44,
        "Test_RMSE": 68.59,
        "Test_R2": 0.54,
        "Test_Adj_R2": np.nan,
        "Test_MAE": 36.21,
        "Test_MAPE_pct": 39.23,
    },
    {
        "Experiment": "Paper_Baseline",
        "Model": "Paper_GBM_Lights_Weather",
        "Split": "Random_75_25_Paper",
        "Feature_Set": "No_Indoor_WSN_With_Lights",
        "Target_Scale": "Raw_Wh",
        "Train_RMSE": 27.47,
        "Train_R2": 0.93,
        "Train_MAE": 18.29,
        "Train_MAPE_pct": 23.71,
        "Test_RMSE": 72.64,
        "Test_R2": 0.49,
        "Test_Adj_R2": np.nan,
        "Test_MAE": 40.32,
        "Test_MAPE_pct": 45.33,
    },
    {
        "Experiment": "Paper_Baseline",
        "Model": "Paper_GBM_Weather_Time_Only",
        "Split": "Random_75_25_Paper",
        "Feature_Set": "Subset4_Weather_Time_Only",
        "Target_Scale": "Raw_Wh",
        "Train_RMSE": 28.29,
        "Train_R2": 0.92,
        "Train_MAE": 18.85,
        "Train_MAPE_pct": 24.41,
        "Test_RMSE": 72.45,
        "Test_R2": 0.49,
        "Test_Adj_R2": np.nan,
        "Test_MAE": 40.73,
        "Test_MAPE_pct": 46.53,
    },
]


def configure_plot_style() -> None:
    """Configure consistent publication-grade Matplotlib/Seaborn styling."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 8.8,
            "figure.titlesize": 14.2,
            "figure.titleweight": "bold",
            "axes.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.85,
        }
    )


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_features: int | None = None,
) -> dict[str, float]:
    """Compute RMSE, R2, Adjusted R2, MAE, and MAPE (%) safely."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-8, None))) * 100.0)
    adj_r2 = float("nan")
    if n_features is not None and len(y_true) > n_features + 1:
        n = len(y_true)
        adj_r2 = float(1.0 - (1.0 - r2) * (n - 1) / (n - n_features - 1))
    return {
        "RMSE": rmse,
        "R2": r2,
        "Adj_R2": adj_r2,
        "MAE": mae,
        "MAPE_pct": mape,
    }


def residual_normality_stats(residuals: np.ndarray) -> dict[str, float]:
    """Compute skewness, excess kurtosis, and Normal Q-Q R^2 for residuals."""
    s = pd.Series(residuals)
    (_, _), (_, _, r_val) = stats.probplot(residuals, dist="norm", plot=None)
    return {
        "skewness": float(s.skew()),
        "kurtosis": float(s.kurt()),
        "qq_r2": float(r_val ** 2),
        "std": float(np.std(residuals)),
    }


def build_feature_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Construct paper baseline features and domain-engineered features."""
    feat = df.copy()
    feat["NSM"] = feat["date"].dt.hour * 3600 + feat["date"].dt.minute * 60
    feat["WeekStatus"] = (~feat["date"].dt.dayofweek.isin([5, 6])).astype(int)

    day_names = feat["date"].dt.day_name()
    day_dummies = pd.get_dummies(day_names, dtype=int).reindex(columns=DAY_ORDER, fill_value=0)
    for col in DAY_ORDER:
        feat[f"day_{col}"] = day_dummies[col]

    # Cyclical time harmonics (12h, 8h, 24h periods) & behavioral regimes
    phase = 2.0 * np.pi * feat["NSM"] / 86400.0
    feat["nsm_sin1"] = np.sin(phase)
    feat["nsm_cos1"] = np.cos(phase)
    feat["nsm_sin2"] = np.sin(2.0 * phase)
    feat["nsm_cos2"] = np.cos(2.0 * phase)
    feat["nsm_sin3"] = np.sin(3.0 * phase)
    feat["nsm_cos3"] = np.cos(3.0 * phase)

    hour = feat["date"].dt.hour
    feat["is_evening_peak"] = hour.isin([17, 18, 19, 20]).astype(int)
    feat["is_midday_peak"] = hour.isin([10, 11, 12, 13]).astype(int)
    feat["is_night_trough"] = hour.isin([0, 1, 2, 3, 4, 5]).astype(int)

    # Indoor thermodynamic summary & inter-room gradients
    indoor_temp_cols = ["T1", "T2", "T3", "T4", "T5", "T7", "T8", "T9"]
    indoor_rh_cols = ["RH_1", "RH_2", "RH_3", "RH_4", "RH_5", "RH_7", "RH_8", "RH_9"]
    feat["T_indoor_mean"] = feat[indoor_temp_cols].mean(axis=1)
    feat["T_indoor_std"] = feat[indoor_temp_cols].std(axis=1)
    feat["RH_indoor_mean"] = feat[indoor_rh_cols].mean(axis=1)

    feat["grad_T2_Tout"] = feat["T2"] - feat["T_out"]
    feat["grad_T1_Tout"] = feat["T1"] - feat["T_out"]
    feat["grad_T1_T2"] = feat["T1"] - feat["T2"]
    feat["grad_T3_T2"] = feat["T3"] - feat["T2"]
    feat["grad_T6_Tout"] = feat["T6"] - feat["T_out"]
    feat["anom_T1"] = feat["T1"] - feat["T_indoor_mean"]
    feat["anom_T2"] = feat["T2"] - feat["T_indoor_mean"]
    feat["anom_T3"] = feat["T3"] - feat["T_indoor_mean"]

    feat["grad_RH1_RH2"] = feat["RH_1"] - feat["RH_2"]
    feat["grad_RH3_RH2"] = feat["RH_3"] - feat["RH_2"]
    feat["grad_RH5_RH4"] = feat["RH_5"] - feat["RH_4"]
    feat["grad_RH_in_out"] = feat["RH_indoor_mean"] - feat["RH_out"]

    feat["lights_log1p"] = np.log1p(feat["lights"])
    feat["lights_x_evening"] = feat["lights"] * feat["is_evening_peak"]
    feat["kitchen_heat_index"] = feat["T1"] * feat["RH_1"]
    feat["laundry_heat_index"] = feat["T3"] * feat["RH_3"]

    wsn_raw = [f"T{i}" for i in range(1, 10)] + [f"RH_{i}" for i in range(1, 10)]
    weather_raw = ["T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility", "Tdewpoint"]
    day_cols_no_ref = [f"day_{d}" for d in DAY_ORDER[1:]]  # drop Monday as reference for OLS
    paper_time = ["NSM", "WeekStatus"] + day_cols_no_ref
    eng_time = [
        "NSM",
        "WeekStatus",
        "nsm_sin1",
        "nsm_cos1",
        "nsm_sin2",
        "nsm_cos2",
        "nsm_sin3",
        "nsm_cos3",
        "is_evening_peak",
        "is_midday_peak",
        "is_night_trough",
    ] + [f"day_{d}" for d in DAY_ORDER]

    paper_features_with_noise = ["lights"] + wsn_raw + weather_raw + ["rv1", "rv2"] + paper_time
    paper_features_clean = ["lights"] + wsn_raw + weather_raw + paper_time

    indoor_eng = [
        "T_indoor_mean",
        "T_indoor_std",
        "RH_indoor_mean",
        "grad_T1_T2",
        "grad_T3_T2",
        "anom_T1",
        "anom_T2",
        "anom_T3",
        "grad_RH1_RH2",
        "grad_RH3_RH2",
        "grad_RH5_RH4",
        "kitchen_heat_index",
        "laundry_heat_index",
    ]
    cross_weather_eng = ["grad_T2_Tout", "grad_T1_Tout", "grad_T6_Tout", "grad_RH_in_out"]
    lights_eng = ["lights", "lights_log1p", "lights_x_evening"]

    eng_full_with_noise = (
        lights_eng + wsn_raw + weather_raw + ["rv1", "rv2"] + eng_time + indoor_eng + cross_weather_eng
    )
    eng_full_clean = lights_eng + wsn_raw + weather_raw + eng_time + indoor_eng + cross_weather_eng
    eng_no_lights = wsn_raw + weather_raw + eng_time + indoor_eng + cross_weather_eng
    eng_wsn_only = wsn_raw + eng_time + indoor_eng
    eng_weather_only = weather_raw + eng_time

    feature_groups = {
        "paper_with_noise": paper_features_with_noise,
        "paper_clean": paper_features_clean,
        "eng_full_with_noise": eng_full_with_noise,
        "eng_full_clean": eng_full_clean,
        "eng_no_lights": eng_no_lights,
        "eng_wsn_only": eng_wsn_only,
        "eng_weather_only": eng_weather_only,
        "eng_time": eng_time,
        "weather_raw": weather_raw,
    }
    return feat, feature_groups


def get_splits(df: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return exact 14,803 / 4,932 indices for Random and Chronological splits."""
    indices = np.arange(len(df))
    rand_tr, rand_te = train_test_split(
        indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
    )
    chrono_tr = indices[:TRAIN_SIZE]
    chrono_te = indices[TRAIN_SIZE:]
    return {
        "Random_75_25": (np.sort(rand_tr), np.sort(rand_te)),
        "Chronological_75_25": (chrono_tr, chrono_te),
    }


def make_result_row(
    experiment: str,
    model_name: str,
    split_name: str,
    feature_set: str,
    target_scale: str,
    train_metrics: dict[str, float],
    test_metrics: dict[str, float],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble standardized result row for CSV export."""
    row: dict[str, Any] = {
        "Experiment": experiment,
        "Model": model_name,
        "Split": split_name,
        "Feature_Set": feature_set,
        "Target_Scale": target_scale,
        "Train_RMSE": round(train_metrics["RMSE"], 4),
        "Train_R2": round(train_metrics["R2"], 4),
        "Train_MAE": round(train_metrics["MAE"], 4),
        "Train_MAPE_pct": round(train_metrics["MAPE_pct"], 4),
        "Test_RMSE": round(test_metrics["RMSE"], 4),
        "Test_R2": round(test_metrics["R2"], 4),
        "Test_Adj_R2": (
            round(test_metrics["Adj_R2"], 4) if not np.isnan(test_metrics["Adj_R2"]) else np.nan
        ),
        "Test_MAE": round(test_metrics["MAE"], 4),
        "Test_MAPE_pct": round(test_metrics["MAPE_pct"], 4),
        "Overfit_R2_Gap": round(train_metrics["R2"] - test_metrics["R2"], 4),
        "Overfit_RMSE_Gap": round(test_metrics["RMSE"] - train_metrics["RMSE"], 4),
    }
    if extra:
        row.update(extra)
    return row


# ---------------------------------------------------------------------------
# EXPERIMENT 1: Fixing the Linear Model Failure
# ---------------------------------------------------------------------------
def run_experiment_1(
    df: pd.DataFrame,
    feature_groups: dict[str, list[str]],
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compare Paper OLS vs. Engineered + Log1p + RidgeCV/LassoCV/ElasticNetCV."""
    print("\n" + "=" * 76)
    print("EXPERIMENT 1: Fixing the Linear Model Failure (Log1p + Regularization)")
    print("=" * 76)

    tr_idx, te_idx = splits["Random_75_25"]
    y_raw = df["Appliances"].to_numpy(dtype=float)
    y_log = np.log1p(y_raw)
    y_tr_raw, y_te_raw = y_raw[tr_idx], y_raw[te_idx]
    y_tr_log, y_te_log = y_log[tr_idx], y_log[te_idx]

    configs = [
        ("OLS_Paper_Raw", "paper_with_noise", False, "ols"),
        ("OLS_Engineered_Raw", "eng_full_with_noise", False, "ols"),
        ("RidgeCV_Engineered_Raw", "eng_full_with_noise", False, "ridge"),
        ("LassoCV_Engineered_Raw", "eng_full_with_noise", False, "lasso"),
        ("ElasticNetCV_Engineered_Raw", "eng_full_with_noise", False, "elasticnet"),
        ("OLS_Paper_Log1p", "paper_with_noise", True, "ols"),
        ("OLS_Engineered_Log1p", "eng_full_with_noise", True, "ols"),
        ("RidgeCV_Engineered_Log1p", "eng_full_with_noise", True, "ridge"),
        ("LassoCV_Engineered_Log1p", "eng_full_with_noise", True, "lasso"),
        ("Lasso1SE_Engineered_Log1p", "eng_full_with_noise", True, "lasso_1se"),
        ("ElasticNetCV_Engineered_Log1p", "eng_full_with_noise", True, "elasticnet"),
    ]

    rows: list[dict[str, Any]] = []
    diag: dict[str, Any] = {"models": {}}
    residuals_cache: dict[str, np.ndarray] = {}
    coefs_cache: dict[str, pd.Series] = {}

    for model_label, feat_key, use_log, kind in configs:
        cols = feature_groups[feat_key]
        x_df = df[cols]
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x_df.iloc[tr_idx])
        x_te = scaler.transform(x_df.iloc[te_idx])

        y_tr_fit = y_tr_log if use_log else y_tr_raw
        y_te_fit = y_te_log if use_log else y_te_raw

        t0 = time.perf_counter()
        if kind == "ols":
            est = LinearRegression()
            est.fit(x_tr, y_tr_fit)
        elif kind == "ridge":
            est = RidgeCV(alphas=np.logspace(-3, 5, 60), cv=5)
            est.fit(x_tr, y_tr_fit)
        elif kind == "lasso":
            est = LassoCV(alphas=np.logspace(-5, 1, 60), cv=5, max_iter=20000, n_jobs=-1, random_state=RANDOM_STATE)
            est.fit(x_tr, y_tr_fit)
        elif kind == "lasso_1se":
            lcv = LassoCV(alphas=np.logspace(-5, 1, 60), cv=5, max_iter=20000, n_jobs=-1, random_state=RANDOM_STATE)
            lcv.fit(x_tr, y_tr_fit)
            mse_mean = lcv.mse_path_.mean(axis=1)
            mse_se = lcv.mse_path_.std(axis=1) / np.sqrt(lcv.mse_path_.shape[1])
            best_i = int(np.argmin(mse_mean))
            thresh = mse_mean[best_i] + mse_se[best_i]
            alpha_1se = float(lcv.alphas_[np.where(mse_mean <= thresh)[0][0]])
            est = Lasso(alpha=alpha_1se, max_iter=20000, random_state=RANDOM_STATE)
            est.fit(x_tr, y_tr_fit)
        else:
            est = ElasticNetCV(
                l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.99],
                alphas=np.logspace(-5, 1, 35),
                cv=5,
                max_iter=20000,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )
            est.fit(x_tr, y_tr_fit)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        pred_tr_fit = est.predict(x_tr)
        pred_te_fit = est.predict(x_te)

        coefs = pd.Series(est.coef_, index=cols)
        n_active = int(np.sum(np.abs(coefs.to_numpy()) > 1e-8))
        coefs_cache[model_label] = coefs

        resid_tr = y_tr_fit - pred_tr_fit
        resid_te = y_te_fit - pred_te_fit
        residuals_cache[model_label] = resid_te
        norm_stats = residual_normality_stats(resid_te)

        # Target-scale metrics (Log scale for log1p models, Wh scale for raw models)
        tr_target_m = compute_regression_metrics(y_tr_fit, pred_tr_fit, n_features=n_active)
        te_target_m = compute_regression_metrics(y_te_fit, pred_te_fit, n_features=n_active)

        if use_log:
            # Direct expm1 and Duan smearing retransformation to Wh
            smearing_factor = float(np.mean(np.exp(resid_tr)))
            pred_tr_wh_direct = np.clip(np.expm1(pred_tr_fit), 0.0, None)
            pred_te_wh_direct = np.clip(np.expm1(pred_te_fit), 0.0, None)
            pred_tr_wh_smear = np.clip(smearing_factor * np.exp(pred_tr_fit) - 1.0, 0.0, None)
            pred_te_wh_smear = np.clip(smearing_factor * np.exp(pred_te_fit) - 1.0, 0.0, None)

            tr_wh_direct = compute_regression_metrics(y_tr_raw, pred_tr_wh_direct, n_features=n_active)
            te_wh_direct = compute_regression_metrics(y_te_raw, pred_te_wh_direct, n_features=n_active)
            tr_wh_smear = compute_regression_metrics(y_tr_raw, pred_tr_wh_smear, n_features=n_active)
            te_wh_smear = compute_regression_metrics(y_te_raw, pred_te_wh_smear, n_features=n_active)
        else:
            smearing_factor = 1.0
            tr_wh_direct = tr_target_m
            te_wh_direct = te_target_m
            tr_wh_smear = tr_target_m
            te_wh_smear = te_target_m

        rv1_coef = float(coefs.get("rv1", 0.0))
        rv2_coef = float(coefs.get("rv2", 0.0))

        # Primary row uses Log1p-scale R2/Adj_R2 when use_log=True, and Wh-scale row as well
        if use_log:
            rows.append(
                make_result_row(
                    "Exp1_Linear_Fix",
                    model_label,
                    "Random_75_25",
                    feat_key,
                    "Log1p_Scale",
                    tr_target_m,
                    te_target_m,
                    extra={
                        "Active_Features": n_active,
                        "Total_Features": len(cols),
                        "Resid_Skew": round(norm_stats["skewness"], 4),
                        "Resid_Kurt": round(norm_stats["kurtosis"], 4),
                        "Resid_QQ_R2": round(norm_stats["qq_r2"], 4),
                        "Coef_rv1": round(rv1_coef, 6),
                        "Coef_rv2": round(rv2_coef, 6),
                        "Fit_Time_ms": round(elapsed_ms, 2),
                    },
                )
            )
            rows.append(
                make_result_row(
                    "Exp1_Linear_Fix",
                    f"{model_label}_Wh_DirectExpm1",
                    "Random_75_25",
                    feat_key,
                    "Wh_DirectExpm1",
                    tr_wh_direct,
                    te_wh_direct,
                    extra={
                        "Active_Features": n_active,
                        "Total_Features": len(cols),
                        "Resid_Skew": round(norm_stats["skewness"], 4),
                        "Resid_Kurt": round(norm_stats["kurtosis"], 4),
                        "Resid_QQ_R2": round(norm_stats["qq_r2"], 4),
                        "Coef_rv1": round(rv1_coef, 6),
                        "Coef_rv2": round(rv2_coef, 6),
                        "Fit_Time_ms": round(elapsed_ms, 2),
                    },
                )
            )
            rows.append(
                make_result_row(
                    "Exp1_Linear_Fix",
                    f"{model_label}_Wh_DuanSmearing",
                    "Random_75_25",
                    feat_key,
                    "Wh_DuanSmearing",
                    tr_wh_smear,
                    te_wh_smear,
                    extra={
                        "Active_Features": n_active,
                        "Total_Features": len(cols),
                        "Resid_Skew": round(norm_stats["skewness"], 4),
                        "Resid_Kurt": round(norm_stats["kurtosis"], 4),
                        "Resid_QQ_R2": round(norm_stats["qq_r2"], 4),
                        "Coef_rv1": round(rv1_coef, 6),
                        "Coef_rv2": round(rv2_coef, 6),
                        "Fit_Time_ms": round(elapsed_ms, 2),
                    },
                )
            )
        else:
            rows.append(
                make_result_row(
                    "Exp1_Linear_Fix",
                    model_label,
                    "Random_75_25",
                    feat_key,
                    "Raw_Wh",
                    tr_wh_direct,
                    te_wh_direct,
                    extra={
                        "Active_Features": n_active,
                        "Total_Features": len(cols),
                        "Resid_Skew": round(norm_stats["skewness"], 4),
                        "Resid_Kurt": round(norm_stats["kurtosis"], 4),
                        "Resid_QQ_R2": round(norm_stats["qq_r2"], 4),
                        "Coef_rv1": round(rv1_coef, 6),
                        "Coef_rv2": round(rv2_coef, 6),
                        "Fit_Time_ms": round(elapsed_ms, 2),
                    },
                )
            )

        diag["models"][model_label] = {
            "use_log": use_log,
            "active_features": n_active,
            "total_features": len(cols),
            "target_scale_test": te_target_m,
            "wh_direct_test": te_wh_direct,
            "wh_smearing_test": te_wh_smear,
            "smearing_factor": smearing_factor,
            "residual_normality": norm_stats,
            "coef_rv1": rv1_coef,
            "coef_rv2": rv2_coef,
            "fit_time_ms": elapsed_ms,
            # CV estimators store the selected penalty in alpha_; a plain Lasso (the 1-SE model) in alpha.
            "alpha": float(getattr(est, "alpha_", getattr(est, "alpha", 0.0))),
            "l1_ratio": float(getattr(est, "l1_ratio_", np.nan)),
            "top_10_abs_coefs": [
                {"feature": k, "coef": float(v)}
                for k, v in coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(10).items()
            ],
        }
        print(
            f"  {model_label:<28} | Target Test R2={te_target_m['R2']:.4f} AdjR2={te_target_m['Adj_R2']:.4f} "
            f"| Wh Direct MAE={te_wh_direct['MAE']:.2f} MAPE={te_wh_direct['MAPE_pct']:.1f}% "
            f"| Wh Smear RMSE={te_wh_smear['RMSE']:.2f} "
            f"| QQ-R2={norm_stats['qq_r2']:.4f} | rv1={rv1_coef:.5f} rv2={rv2_coef:.5f}"
        )

    diag["_plot_cache"] = {
        "residuals_cache": residuals_cache,
        "coefs_cache": coefs_cache,
    }
    return rows, diag


# ---------------------------------------------------------------------------
# EXPERIMENT 2: Overfitting & Temporal Data Leakage Investigation
# ---------------------------------------------------------------------------
def run_experiment_2(
    df: pd.DataFrame,
    feature_groups: dict[str, list[str]],
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Investigate random-split temporal leakage, Press_mm_hg date-lookup, and regularization."""
    print("\n" + "=" * 76)
    print("EXPERIMENT 2: Overfitting & Temporal Data Leakage Investigation")
    print("=" * 76)

    # 1. Autocorrelation & neighbor leakage statistics
    autocorr_cols = ["Press_mm_hg", "T_out", "RH_out", "T1", "T2", "RH_1", "RH_2", "Appliances", "lights"]
    autocorr_stats = {}
    for col in autocorr_cols:
        s = df[col]
        autocorr_stats[col] = {
            "lag1_10min": float(s.autocorr(lag=1)),
            "lag6_1hr": float(s.autocorr(lag=6)),
            "lag18_3hr": float(s.autocorr(lag=18)),
        }

    rand_tr, rand_te = splits["Random_75_25"]
    tr_set = set(rand_tr.tolist())
    has_prev_or_next = sum(1 for idx in rand_te if (idx - 1) in tr_set or (idx + 1) in tr_set)
    has_both_neighbors = sum(1 for idx in rand_te if (idx - 1) in tr_set and (idx + 1) in tr_set)
    neighbor_leakage = {
        "random_test_total": int(len(rand_te)),
        "pct_with_10min_neighbor_in_train": float(100.0 * has_prev_or_next / len(rand_te)),
        "pct_with_both_10min_neighbors_in_train": float(100.0 * has_both_neighbors / len(rand_te)),
    }

    # 2. Prove Press_mm_hg + weather + NSM acts as a timestamp/date lookup under Random Split
    date_elapsed_hours = (df["date"] - df["date"].min()).dt.total_seconds() / 3600.0
    lookup_cols = ["Press_mm_hg", "T_out", "RH_out", "Tdewpoint", "NSM"]
    chrono_tr, chrono_te = splits["Chronological_75_25"]

    lookup_rf_rand = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1)
    lookup_rf_rand.fit(df[lookup_cols].iloc[rand_tr], date_elapsed_hours.iloc[rand_tr])
    rand_time_r2 = float(r2_score(date_elapsed_hours.iloc[rand_te], lookup_rf_rand.predict(df[lookup_cols].iloc[rand_te])))
    rand_time_mae_hr = float(mean_absolute_error(date_elapsed_hours.iloc[rand_te], lookup_rf_rand.predict(df[lookup_cols].iloc[rand_te])))

    # Same date lookup with Press_mm_hg + NSM only (Random Split vs Chronological Split)
    lookup_press_rf = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1)
    lookup_press_rf.fit(df[["Press_mm_hg", "NSM"]].iloc[rand_tr], date_elapsed_hours.iloc[rand_tr])
    press_only_time_train_r2 = float(r2_score(date_elapsed_hours.iloc[rand_tr], lookup_press_rf.predict(df[["Press_mm_hg", "NSM"]].iloc[rand_tr])))
    press_only_time_test_r2 = float(r2_score(date_elapsed_hours.iloc[rand_te], lookup_press_rf.predict(df[["Press_mm_hg", "NSM"]].iloc[rand_te])))

    lookup_chrono_rf = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1)
    lookup_chrono_rf.fit(df[lookup_cols].iloc[chrono_tr], date_elapsed_hours.iloc[chrono_tr])
    chrono_time_test_r2 = float(r2_score(date_elapsed_hours.iloc[chrono_te], lookup_chrono_rf.predict(df[lookup_cols].iloc[chrono_te])))

    print(
        f"  Random Split 10-min neighbor leakage: {neighbor_leakage['pct_with_10min_neighbor_in_train']:.2f}% "
        f"have t-1 or t+1 in train ({neighbor_leakage['pct_with_both_10min_neighbors_in_train']:.2f}% have both)"
    )
    print(
        f"  Press_mm_hg Lag-1 (10-min) autocorr: {autocorr_stats['Press_mm_hg']['lag1_10min']:.6f} | "
        f"Timestamp lookup (Press+Weather+NSM) Random Test R2={rand_time_r2:.4f} (MAE={rand_time_mae_hr:.2f} hrs), "
        f"Chrono Test R2={chrono_time_test_r2:.4f} | (Press+NSM) Random Test R2={press_only_time_test_r2:.4f}"
    )

    cols_paper = feature_groups["paper_clean"]
    cols_eng = feature_groups["eng_full_clean"]
    y_raw = df["Appliances"].to_numpy(dtype=float)
    y_log = np.log1p(y_raw)

    rows: list[dict[str, Any]] = []
    importance_compare: dict[str, dict[str, float]] = {}

    for split_name, (tr_idx, te_idx) in splits.items():
        print(f"\n  --- Split Regime: {split_name} (train={len(tr_idx)}, test={len(te_idx)}) ---")
        x_tr_p, x_te_p = df[cols_paper].iloc[tr_idx], df[cols_paper].iloc[te_idx]
        x_tr_e, x_te_e = df[cols_eng].iloc[tr_idx], df[cols_eng].iloc[te_idx]
        y_tr_r, y_te_r = y_raw[tr_idx], y_raw[te_idx]
        y_tr_l, y_te_l = y_log[tr_idx], y_log[te_idx]

        # Validation carve-out for early stopping
        if split_name == "Random_75_25":
            tr_sub, val_sub = train_test_split(
                np.arange(len(tr_idx)), test_size=0.15, random_state=RANDOM_STATE, shuffle=True
            )
        else:
            val_cut = int(len(tr_idx) * 0.85)
            tr_sub = np.arange(0, val_cut)
            val_sub = np.arange(val_cut, len(tr_idx))

        # Model 1: High-capacity Unregularized GBM (mimicking Paper's deep boosting overfit)
        gbm_unreg = xgb.XGBRegressor(
            n_estimators=1500,
            max_depth=5,
            learning_rate=0.05,
            subsample=1.0,
            colsample_bytree=1.0,
            reg_alpha=0.0,
            reg_lambda=0.0,
            min_child_weight=1,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        gbm_unreg.fit(x_tr_p, y_tr_r)
        m_tr = compute_regression_metrics(y_tr_r, gbm_unreg.predict(x_tr_p))
        m_te = compute_regression_metrics(y_te_r, gbm_unreg.predict(x_te_p))
        rows.append(
            make_result_row(
                "Exp2_Overfit_Leakage",
                "GBM_Unregularized_PaperStyle",
                split_name,
                "Paper_Clean",
                "Raw_Wh",
                m_tr,
                m_te,
                {"Best_Iterations": 1500},
            )
        )
        imp_gbm = pd.Series(gbm_unreg.feature_importances_, index=cols_paper)
        importance_compare[f"GBM_Unreg_{split_name}"] = {
            "Press_mm_hg": float(imp_gbm["Press_mm_hg"]),
            "NSM": float(imp_gbm["NSM"]),
            "lights": float(imp_gbm["lights"]),
            "T_out": float(imp_gbm["T_out"]),
            "RH_1": float(imp_gbm["RH_1"]),
            "T3": float(imp_gbm["T3"]),
        }
        print(
            f"    GBM_Unreg (PaperStyle) | Train R2={m_tr['R2']:.4f} Test R2={m_te['R2']:.4f} "
            f"(Gap={m_tr['R2']-m_te['R2']:.4f}) | Test RMSE={m_te['RMSE']:.2f}"
        )

        # Model 2: Unpruned Random Forest (Paper RF style: 300 trees, max_features=18)
        rf_unpruned = RandomForestRegressor(
            n_estimators=300, max_features=18, max_depth=None, random_state=RANDOM_STATE, n_jobs=-1
        )
        rf_unpruned.fit(x_tr_p, y_tr_r)
        m_tr = compute_regression_metrics(y_tr_r, rf_unpruned.predict(x_tr_p))
        m_te = compute_regression_metrics(y_te_r, rf_unpruned.predict(x_te_p))
        rows.append(
            make_result_row(
                "Exp2_Overfit_Leakage",
                "RF_Unpruned_PaperStyle",
                split_name,
                "Paper_Clean",
                "Raw_Wh",
                m_tr,
                m_te,
                {"Best_Iterations": 300},
            )
        )
        print(
            f"    RF_Unpruned            | Train R2={m_tr['R2']:.4f} Test R2={m_te['R2']:.4f} "
            f"(Gap={m_tr['R2']-m_te['R2']:.4f}) | Test RMSE={m_te['RMSE']:.2f}"
        )

        # Model 3: Regularized Random Forest (depth/leaf constrained)
        rf_reg = RandomForestRegressor(
            n_estimators=300,
            max_features=0.5,
            max_depth=14 if split_name == "Random_75_25" else 8,
            min_samples_leaf=10 if split_name == "Random_75_25" else 25,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        rf_reg.fit(x_tr_e, y_tr_r)
        m_tr = compute_regression_metrics(y_tr_r, rf_reg.predict(x_tr_e))
        m_te = compute_regression_metrics(y_te_r, rf_reg.predict(x_te_e))
        rows.append(
            make_result_row(
                "Exp2_Overfit_Leakage",
                "RF_Regularized_Engineered",
                split_name,
                "Engineered_Clean",
                "Raw_Wh",
                m_tr,
                m_te,
                {"Best_Iterations": 300},
            )
        )
        print(
            f"    RF_Regularized         | Train R2={m_tr['R2']:.4f} Test R2={m_te['R2']:.4f} "
            f"(Gap={m_tr['R2']-m_te['R2']:.4f}) | Test RMSE={m_te['RMSE']:.2f}"
        )

        # Model 4: Regularized XGBoost (Early Stopping + L1/L2 + Subsampling) on Raw Wh
        xgb_reg = xgb.XGBRegressor(
            n_estimators=2500,
            max_depth=6 if split_name == "Random_75_25" else 3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.75,
            min_child_weight=10 if split_name == "Random_75_25" else 30,
            reg_alpha=2.0 if split_name == "Random_75_25" else 10.0,
            reg_lambda=10.0 if split_name == "Random_75_25" else 50.0,
            early_stopping_rounds=60,
            eval_metric="rmse",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        xgb_reg.fit(
            x_tr_e.iloc[tr_sub],
            y_tr_r[tr_sub],
            eval_set=[(x_tr_e.iloc[val_sub], y_tr_r[val_sub])],
            verbose=False,
        )
        m_tr = compute_regression_metrics(y_tr_r, xgb_reg.predict(x_tr_e))
        m_te = compute_regression_metrics(y_te_r, xgb_reg.predict(x_te_e))
        best_iter_xgb = int(getattr(xgb_reg, "best_iteration", xgb_reg.n_estimators))
        rows.append(
            make_result_row(
                "Exp2_Overfit_Leakage",
                "XGBoost_Regularized_Raw",
                split_name,
                "Engineered_Clean",
                "Raw_Wh",
                m_tr,
                m_te,
                {"Best_Iterations": best_iter_xgb},
            )
        )
        imp_xgb = pd.Series(xgb_reg.feature_importances_, index=cols_eng)
        importance_compare[f"XGB_Reg_{split_name}"] = {
            "Press_mm_hg": float(imp_xgb["Press_mm_hg"]),
            "NSM": float(imp_xgb["NSM"]),
            "lights": float(imp_xgb["lights"]),
            "T_out": float(imp_xgb["T_out"]),
            "RH_1": float(imp_xgb["RH_1"]),
            "T3": float(imp_xgb["T3"]),
        }
        print(
            f"    XGB_Regularized (Raw)  | Train R2={m_tr['R2']:.4f} Test R2={m_te['R2']:.4f} "
            f"(Gap={m_tr['R2']-m_te['R2']:.4f}) | Test RMSE={m_te['RMSE']:.2f} | BestIter={best_iter_xgb}"
        )

        # Model 5: Regularized XGBoost on Log1p Target (optimized for MAE/MAPE & residual stability)
        xgb_log = xgb.XGBRegressor(
            n_estimators=2500,
            max_depth=6 if split_name == "Random_75_25" else 3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.75,
            min_child_weight=10 if split_name == "Random_75_25" else 30,
            reg_alpha=1.0 if split_name == "Random_75_25" else 5.0,
            reg_lambda=5.0 if split_name == "Random_75_25" else 25.0,
            early_stopping_rounds=60,
            eval_metric="rmse",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        xgb_log.fit(
            x_tr_e.iloc[tr_sub],
            y_tr_l[tr_sub],
            eval_set=[(x_tr_e.iloc[val_sub], y_tr_l[val_sub])],
            verbose=False,
        )
        pred_tr_wh = np.clip(np.expm1(xgb_log.predict(x_tr_e)), 0.0, None)
        pred_te_wh = np.clip(np.expm1(xgb_log.predict(x_te_e)), 0.0, None)
        m_tr = compute_regression_metrics(y_tr_r, pred_tr_wh)
        m_te = compute_regression_metrics(y_te_r, pred_te_wh)
        best_iter_xgb_l = int(getattr(xgb_log, "best_iteration", xgb_log.n_estimators))
        rows.append(
            make_result_row(
                "Exp2_Overfit_Leakage",
                "XGBoost_Regularized_Log1p",
                split_name,
                "Engineered_Clean",
                "Wh_DirectExpm1",
                m_tr,
                m_te,
                {"Best_Iterations": best_iter_xgb_l},
            )
        )
        print(
            f"    XGB_Regularized (Log1p)| Train R2={m_tr['R2']:.4f} Test R2={m_te['R2']:.4f} "
            f"| Test RMSE={m_te['RMSE']:.2f} Test MAE={m_te['MAE']:.2f} Test MAPE={m_te['MAPE_pct']:.1f}%"
        )

        # Model 6: Regularized LightGBM (Early Stopping + Leaf Constraints)
        lgb_reg = lgb.LGBMRegressor(
            n_estimators=2500,
            num_leaves=45 if split_name == "Random_75_25" else 15,
            max_depth=7 if split_name == "Random_75_25" else 4,
            learning_rate=0.03,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.75,
            min_child_samples=25 if split_name == "Random_75_25" else 60,
            reg_alpha=2.0 if split_name == "Random_75_25" else 10.0,
            reg_lambda=10.0 if split_name == "Random_75_25" else 50.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
        lgb_reg.fit(
            x_tr_e.iloc[tr_sub],
            y_tr_r[tr_sub],
            eval_set=[(x_tr_e.iloc[val_sub], y_tr_r[val_sub])],
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        m_tr = compute_regression_metrics(y_tr_r, lgb_reg.predict(x_tr_e))
        m_te = compute_regression_metrics(y_te_r, lgb_reg.predict(x_te_e))
        best_iter_lgb = int(getattr(lgb_reg, "best_iteration_", lgb_reg.n_estimators))
        rows.append(
            make_result_row(
                "Exp2_Overfit_Leakage",
                "LightGBM_Regularized_Raw",
                split_name,
                "Engineered_Clean",
                "Raw_Wh",
                m_tr,
                m_te,
                {"Best_Iterations": best_iter_lgb},
            )
        )
        print(
            f"    LGBM_Regularized (Raw) | Train R2={m_tr['R2']:.4f} Test R2={m_te['R2']:.4f} "
            f"(Gap={m_tr['R2']-m_te['R2']:.4f}) | Test RMSE={m_te['RMSE']:.2f} | BestIter={best_iter_lgb}"
        )

        # Model 7: Regularized LightGBM on Log1p Target
        lgb_log = lgb.LGBMRegressor(
            n_estimators=2500,
            num_leaves=45 if split_name == "Random_75_25" else 15,
            max_depth=7 if split_name == "Random_75_25" else 4,
            learning_rate=0.03,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.75,
            min_child_samples=25 if split_name == "Random_75_25" else 60,
            reg_alpha=1.0 if split_name == "Random_75_25" else 5.0,
            reg_lambda=5.0 if split_name == "Random_75_25" else 25.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
        lgb_log.fit(
            x_tr_e.iloc[tr_sub],
            y_tr_l[tr_sub],
            eval_set=[(x_tr_e.iloc[val_sub], y_tr_l[val_sub])],
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        pred_tr_wh = np.clip(np.expm1(lgb_log.predict(x_tr_e)), 0.0, None)
        pred_te_wh = np.clip(np.expm1(lgb_log.predict(x_te_e)), 0.0, None)
        m_tr = compute_regression_metrics(y_tr_r, pred_tr_wh)
        m_te = compute_regression_metrics(y_te_r, pred_te_wh)
        rows.append(
            make_result_row(
                "Exp2_Overfit_Leakage",
                "LightGBM_Regularized_Log1p",
                split_name,
                "Engineered_Clean",
                "Wh_DirectExpm1",
                m_tr,
                m_te,
                {"Best_Iterations": int(getattr(lgb_log, "best_iteration_", lgb_log.n_estimators))},
            )
        )
        print(
            f"    LGBM_Regularized(Log1p)| Train R2={m_tr['R2']:.4f} Test R2={m_te['R2']:.4f} "
            f"| Test RMSE={m_te['RMSE']:.2f} Test MAE={m_te['MAE']:.2f} Test MAPE={m_te['MAPE_pct']:.1f}%"
        )

    diag = {
        "autocorrelations": autocorr_stats,
        "random_split_neighbor_leakage": neighbor_leakage,
        "date_lookup_from_weather_nsm": {
            "press_weather_nsm_random_test_r2": rand_time_r2,
            "press_weather_nsm_random_test_mae_hours": rand_time_mae_hr,
            "press_weather_nsm_chrono_test_r2": chrono_time_test_r2,
            "press_nsm_only_random_train_r2": press_only_time_train_r2,
            "press_nsm_only_test_r2": press_only_time_test_r2,
        },
        "feature_importance_random_vs_chrono": importance_compare,
    }
    return rows, diag


# ---------------------------------------------------------------------------
# EXPERIMENT 3: Predictor Subset Ablation Study (Table 6 Replication & Extension)
# ---------------------------------------------------------------------------
def run_experiment_3(
    df: pd.DataFrame,
    feature_groups: dict[str, list[str]],
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate XGBoost, LightGBM, and LassoCV across 4 feature subsets."""
    print("\n" + "=" * 76)
    print("EXPERIMENT 3: Predictor Subset Ablation Study (Table 6 Extension)")
    print("=" * 76)

    subsets = [
        ("Subset1_Full_With_Lights", "eng_full_clean"),
        ("Subset2_No_Lights", "eng_no_lights"),
        ("Subset3_WSN_Time_Only", "eng_wsn_only"),
        ("Subset4_Weather_Time_Only", "eng_weather_only"),
    ]

    y_raw = df["Appliances"].to_numpy(dtype=float)
    y_log = np.log1p(y_raw)
    rows: list[dict[str, Any]] = []
    ablation_summary: dict[str, Any] = {}

    for split_name, (tr_idx, te_idx) in splits.items():
        ablation_summary[split_name] = {}
        y_tr_r, y_te_r = y_raw[tr_idx], y_raw[te_idx]
        y_tr_l, y_te_l = y_log[tr_idx], y_log[te_idx]

        if split_name == "Random_75_25":
            tr_sub, val_sub = train_test_split(
                np.arange(len(tr_idx)), test_size=0.15, random_state=RANDOM_STATE, shuffle=True
            )
        else:
            val_cut = int(len(tr_idx) * 0.85)
            tr_sub = np.arange(0, val_cut)
            val_sub = np.arange(val_cut, len(tr_idx))

        print(f"\n  --- Ablation Split: {split_name} ---")
        for sub_name, feat_key in subsets:
            cols = feature_groups[feat_key]
            x_tr = df[cols].iloc[tr_idx]
            x_te = df[cols].iloc[te_idx]

            # 1) XGBoost Regularized
            xgb_mod = xgb.XGBRegressor(
                n_estimators=2200,
                max_depth=6 if split_name == "Random_75_25" else 3,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=10 if split_name == "Random_75_25" else 30,
                reg_alpha=2.0 if split_name == "Random_75_25" else 10.0,
                reg_lambda=10.0 if split_name == "Random_75_25" else 50.0,
                early_stopping_rounds=50,
                eval_metric="rmse",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
            xgb_mod.fit(
                x_tr.iloc[tr_sub],
                y_tr_r[tr_sub],
                eval_set=[(x_tr.iloc[val_sub], y_tr_r[val_sub])],
                verbose=False,
            )
            m_tr_xgb = compute_regression_metrics(y_tr_r, xgb_mod.predict(x_tr))
            m_te_xgb = compute_regression_metrics(y_te_r, xgb_mod.predict(x_te))
            rows.append(
                make_result_row(
                    "Exp3_Ablation",
                    "XGBoost_Regularized",
                    split_name,
                    sub_name,
                    "Raw_Wh",
                    m_tr_xgb,
                    m_te_xgb,
                    {"Total_Features": len(cols)},
                )
            )

            # 2) LightGBM Regularized
            lgb_mod = lgb.LGBMRegressor(
                n_estimators=2200,
                num_leaves=45 if split_name == "Random_75_25" else 15,
                max_depth=7 if split_name == "Random_75_25" else 4,
                learning_rate=0.03,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                min_child_samples=25 if split_name == "Random_75_25" else 60,
                reg_alpha=2.0 if split_name == "Random_75_25" else 10.0,
                reg_lambda=10.0 if split_name == "Random_75_25" else 50.0,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbose=-1,
            )
            lgb_mod.fit(
                x_tr.iloc[tr_sub],
                y_tr_r[tr_sub],
                eval_set=[(x_tr.iloc[val_sub], y_tr_r[val_sub])],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            m_tr_lgb = compute_regression_metrics(y_tr_r, lgb_mod.predict(x_tr))
            m_te_lgb = compute_regression_metrics(y_te_r, lgb_mod.predict(x_te))
            rows.append(
                make_result_row(
                    "Exp3_Ablation",
                    "LightGBM_Regularized",
                    split_name,
                    sub_name,
                    "Raw_Wh",
                    m_tr_lgb,
                    m_te_lgb,
                    {"Total_Features": len(cols)},
                )
            )

            # 3) LassoCV on Log1p Target (evaluated on both Log1p R2 and Wh DirectExpm1 MAE)
            scaler = StandardScaler()
            x_tr_s = scaler.fit_transform(x_tr)
            x_te_s = scaler.transform(x_te)
            lasso = LassoCV(alphas=np.logspace(-5, 1, 50), cv=5, max_iter=20000, random_state=RANDOM_STATE)
            lasso.fit(x_tr_s, y_tr_l)
            m_tr_las_log = compute_regression_metrics(y_tr_l, lasso.predict(x_tr_s))
            m_te_las_log = compute_regression_metrics(y_te_l, lasso.predict(x_te_s))
            m_tr_las_wh = compute_regression_metrics(y_tr_r, np.clip(np.expm1(lasso.predict(x_tr_s)), 0.0, None))
            m_te_las_wh = compute_regression_metrics(y_te_r, np.clip(np.expm1(lasso.predict(x_te_s)), 0.0, None))
            rows.append(
                make_result_row(
                    "Exp3_Ablation",
                    "LassoCV_Log1p",
                    split_name,
                    sub_name,
                    "Log1p_Scale",
                    m_tr_las_log,
                    m_te_las_log,
                    {"Total_Features": len(cols)},
                )
            )
            rows.append(
                make_result_row(
                    "Exp3_Ablation",
                    "LassoCV_Log1p_Wh",
                    split_name,
                    sub_name,
                    "Wh_DirectExpm1",
                    m_tr_las_wh,
                    m_te_las_wh,
                    {"Total_Features": len(cols)},
                )
            )

            ablation_summary[split_name][sub_name] = {
                "xgb_test_r2": m_te_xgb["R2"],
                "xgb_test_rmse": m_te_xgb["RMSE"],
                "xgb_test_mae": m_te_xgb["MAE"],
                "lgb_test_r2": m_te_lgb["R2"],
                "lgb_test_rmse": m_te_lgb["RMSE"],
                "lasso_log1p_test_r2": m_te_las_log["R2"],
                "lasso_wh_test_mae": m_te_las_wh["MAE"],
                "lasso_wh_test_rmse": m_te_las_wh["RMSE"],
            }
            print(
                f"    {sub_name:<26} | XGB R2={m_te_xgb['R2']:.4f} RMSE={m_te_xgb['RMSE']:.2f} "
                f"| LGB R2={m_te_lgb['R2']:.4f} RMSE={m_te_lgb['RMSE']:.2f} "
                f"| Lasso(Log) R2={m_te_las_log['R2']:.4f} Wh-MAE={m_te_las_wh['MAE']:.2f}"
            )

    return rows, ablation_summary


# ---------------------------------------------------------------------------
# EXPERIMENT 4: SHAP-Driven Optimal Sensor Placement (Paper's Section 3.6 Gap)
# ---------------------------------------------------------------------------
def run_experiment_4(
    df: pd.DataFrame,
    feature_groups: dict[str, list[str]],
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Use TreeSHAP and LinearSHAP to rank all 9 sensor zones and optimize placement."""
    print("\n" + "=" * 76)
    print("EXPERIMENT 4: SHAP-Driven Optimal Sensor Placement (9 Zones -> Top-k)")
    print("=" * 76)

    tr_idx, te_idx = splits["Random_75_25"]
    y_raw = df["Appliances"].to_numpy(dtype=float)
    y_log = np.log1p(y_raw)
    y_tr_r, y_te_r = y_raw[tr_idx], y_raw[te_idx]
    y_tr_l, y_te_l = y_log[tr_idx], y_log[te_idx]

    # Base environmental feature set (all 9 WSN sensors + weather + cyclical time, NO lights)
    # Using raw sensor columns + weather + cyclical time ensures clean attribution per physical room
    wsn_cols = [f"T{i}" for i in range(1, 10)] + [f"RH_{i}" for i in range(1, 10)]
    weather_cols = feature_groups["weather_raw"]
    time_cols = feature_groups["eng_time"]
    base_env_cols = wsn_cols + weather_cols + time_cols

    x_tr_env = df[base_env_cols].iloc[tr_idx]
    x_te_env = df[base_env_cols].iloc[te_idx]

    tr_sub, val_sub = train_test_split(
        np.arange(len(tr_idx)), test_size=0.15, random_state=RANDOM_STATE, shuffle=True
    )

    # 1. TreeSHAP on XGBoost (All 9 Zones + Weather + Time)
    xgb_env = xgb.XGBRegressor(
        n_estimators=1800,
        max_depth=6,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        reg_alpha=2.0,
        reg_lambda=10.0,
        early_stopping_rounds=50,
        eval_metric="rmse",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb_env.fit(
        x_tr_env.iloc[tr_sub],
        y_tr_r[tr_sub],
        eval_set=[(x_tr_env.iloc[val_sub], y_tr_r[val_sub])],
        verbose=False,
    )
    tree_explainer = shap.TreeExplainer(xgb_env)
    shap_values_tree = tree_explainer.shap_values(x_te_env)
    tree_mean_abs = pd.Series(np.mean(np.abs(shap_values_tree), axis=0), index=base_env_cols)

    # 2. LinearSHAP on LassoCV (Log1p target, All 9 Zones + Weather + Time)
    scaler_env = StandardScaler()
    x_tr_env_s = scaler_env.fit_transform(x_tr_env)
    x_te_env_s = scaler_env.transform(x_te_env)
    lasso_env = LassoCV(alphas=np.logspace(-5, 1, 50), cv=5, max_iter=20000, random_state=RANDOM_STATE)
    lasso_env.fit(x_tr_env_s, y_tr_l)
    lin_explainer = shap.LinearExplainer(lasso_env, x_tr_env_s)
    shap_values_lin = lin_explainer.shap_values(x_te_env_s)
    lin_mean_abs = pd.Series(np.mean(np.abs(shap_values_lin), axis=0), index=base_env_cols)

    # 3. Also compute Pure-WSN TreeSHAP (only T1..T9, RH_1..RH_9 + time, NO weather)
    wsn_only_cols = wsn_cols + time_cols
    x_tr_wsn = df[wsn_only_cols].iloc[tr_idx]
    x_te_wsn = df[wsn_only_cols].iloc[te_idx]
    xgb_wsn_full = xgb.XGBRegressor(
        n_estimators=1800,
        max_depth=6,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        reg_alpha=2.0,
        reg_lambda=10.0,
        early_stopping_rounds=50,
        eval_metric="rmse",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb_wsn_full.fit(
        x_tr_wsn.iloc[tr_sub],
        y_tr_r[tr_sub],
        eval_set=[(x_tr_wsn.iloc[val_sub], y_tr_r[val_sub])],
        verbose=False,
    )
    wsn_explainer = shap.TreeExplainer(xgb_wsn_full)
    shap_values_wsn = wsn_explainer.shap_values(x_te_wsn)
    wsn_mean_abs = pd.Series(np.mean(np.abs(shap_values_wsn), axis=0), index=wsn_only_cols)

    # Aggregate Zone Importance (T_i + RH_i)
    zone_rows = []
    for z_id, z_info in SENSOR_ZONES.items():
        t_col, rh_col = z_info["temp"], z_info["rh"]
        t_shap = float(tree_mean_abs[t_col])
        rh_shap = float(tree_mean_abs[rh_col])
        lin_t = float(lin_mean_abs[t_col])
        lin_rh = float(lin_mean_abs[rh_col])
        wsn_t = float(wsn_mean_abs[t_col])
        wsn_rh = float(wsn_mean_abs[rh_col])
        zone_rows.append(
            {
                "Zone_ID": z_id,
                "Zone_Code": z_info["code"],
                "Zone_Label": z_info["label"],
                "TreeSHAP_T": t_shap,
                "TreeSHAP_RH": rh_shap,
                "TreeSHAP_Total": t_shap + rh_shap,
                "LinearSHAP_T": lin_t,
                "LinearSHAP_RH": lin_rh,
                "LinearSHAP_Total": lin_t + lin_rh,
                "PureWSN_TreeSHAP_Total": wsn_t + wsn_rh,
            }
        )

    zone_df = pd.DataFrame(zone_rows).sort_values("TreeSHAP_Total", ascending=False).reset_index(drop=True)
    zone_df["TreeSHAP_Share_pct"] = 100.0 * zone_df["TreeSHAP_Total"] / zone_df["TreeSHAP_Total"].sum()
    zone_df["LinearSHAP_Share_pct"] = 100.0 * zone_df["LinearSHAP_Total"] / zone_df["LinearSHAP_Total"].sum()
    zone_df["PureWSN_TreeSHAP_Share_pct"] = (
        100.0 * zone_df["PureWSN_TreeSHAP_Total"] / zone_df["PureWSN_TreeSHAP_Total"].sum()
    )
    zone_df["Rank_TreeSHAP"] = np.arange(1, len(zone_df) + 1)

    print("\n  Zone Ranking by TreeSHAP (and LinearSHAP comparison):")
    for _, r in zone_df.iterrows():
        print(
            f"    #{int(r['Rank_TreeSHAP'])} {r['Zone_Label']:<25} | "
            f"TreeSHAP={r['TreeSHAP_Total']:.3f} ({r['TreeSHAP_Share_pct']:5.1f}%) | "
            f"LinearSHAP={r['LinearSHAP_Total']:.4f} ({r['LinearSHAP_Share_pct']:5.1f}%)"
        )

    # Incremental Pareto Sensor Optimization (k = 1..9)
    # Test both Indoor-Only (ranked by PureWSN_TreeSHAP) and WSN+Weather (ranked by TreeSHAP)
    ordered_zones_env = zone_df.sort_values("TreeSHAP_Total", ascending=False)["Zone_ID"].tolist()
    ordered_zones_wsn = zone_df.sort_values("PureWSN_TreeSHAP_Total", ascending=False)["Zone_ID"].tolist()

    # Also evaluate Full 9-Zone Engineered model (with indoor gradients among selected rooms)
    rows: list[dict[str, Any]] = []
    pareto_records: list[dict[str, Any]] = []

    def build_zone_subset_features(zone_ids: list[int], include_weather: bool) -> pd.DataFrame:
        selected_t = [SENSOR_ZONES[z]["temp"] for z in zone_ids]
        selected_rh = [SENSOR_ZONES[z]["rh"] for z in zone_ids]
        sub_cols = selected_t + selected_rh + time_cols
        if include_weather:
            sub_cols = sub_cols + weather_cols
        sub_df = df[sub_cols].copy()
        if len(zone_ids) >= 2:
            sub_df["sel_T_mean"] = df[selected_t].mean(axis=1)
            sub_df["sel_T_std"] = df[selected_t].std(axis=1)
            sub_df["sel_RH_mean"] = df[selected_rh].mean(axis=1)
            sub_df["sel_T_range"] = df[selected_t].max(axis=1) - df[selected_t].min(axis=1)
            sub_df["sel_RH_range"] = df[selected_rh].max(axis=1) - df[selected_rh].min(axis=1)
        if include_weather:
            sub_df["sel_T_vs_Tout"] = df[selected_t[0]] - df["T_out"]
            sub_df["sel_RH_vs_RHout"] = df[selected_rh[0]] - df["RH_out"]
        return sub_df

    print("\n  Pareto Optimal Sensor Placement Sweep (k = 1..9 Zones):")
    for k in range(1, 10):
        hw_saved_pct = 100.0 * (9 - k) / 9.0

        # Track A: Top-k Zones + Weather + Time
        z_env_k = ordered_zones_env[:k]
        x_env_k = build_zone_subset_features(z_env_k, include_weather=True)
        mod_a = xgb.XGBRegressor(
            n_estimators=1800,
            max_depth=6,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=10,
            reg_alpha=2.0,
            reg_lambda=10.0,
            early_stopping_rounds=50,
            eval_metric="rmse",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        mod_a.fit(
            x_env_k.iloc[tr_idx].iloc[tr_sub],
            y_tr_r[tr_sub],
            eval_set=[(x_env_k.iloc[tr_idx].iloc[val_sub], y_tr_r[val_sub])],
            verbose=False,
        )
        m_tr_a = compute_regression_metrics(y_tr_r, mod_a.predict(x_env_k.iloc[tr_idx]))
        m_te_a = compute_regression_metrics(y_te_r, mod_a.predict(x_env_k.iloc[te_idx]))

        # Track B: Pure Indoor Top-k Zones + Time Only (no weather, no lights)
        z_wsn_k = ordered_zones_wsn[:k]
        x_wsn_k = build_zone_subset_features(z_wsn_k, include_weather=False)
        mod_b = xgb.XGBRegressor(
            n_estimators=1800,
            max_depth=6,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=10,
            reg_alpha=2.0,
            reg_lambda=10.0,
            early_stopping_rounds=50,
            eval_metric="rmse",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        mod_b.fit(
            x_wsn_k.iloc[tr_idx].iloc[tr_sub],
            y_tr_r[tr_sub],
            eval_set=[(x_wsn_k.iloc[tr_idx].iloc[val_sub], y_tr_r[val_sub])],
            verbose=False,
        )
        m_tr_b = compute_regression_metrics(y_tr_r, mod_b.predict(x_wsn_k.iloc[tr_idx]))
        m_te_b = compute_regression_metrics(y_te_r, mod_b.predict(x_wsn_k.iloc[te_idx]))

        zone_names_a = "+".join(SENSOR_ZONES[z]["temp"] for z in z_env_k)
        zone_names_b = "+".join(SENSOR_ZONES[z]["temp"] for z in z_wsn_k)

        rows.append(
            make_result_row(
                "Exp4_Sensor_Optimization",
                f"XGBoost_Top{k}_Zones_WithWeather",
                "Random_75_25",
                zone_names_a,
                "Raw_Wh",
                m_tr_a,
                m_te_a,
                {"Num_Sensor_Zones": k, "Hardware_Saved_pct": round(hw_saved_pct, 2)},
            )
        )
        rows.append(
            make_result_row(
                "Exp4_Sensor_Optimization",
                f"XGBoost_Top{k}_Zones_PureWSN",
                "Random_75_25",
                zone_names_b,
                "Raw_Wh",
                m_tr_b,
                m_te_b,
                {"Num_Sensor_Zones": k, "Hardware_Saved_pct": round(hw_saved_pct, 2)},
            )
        )

        pareto_records.append(
            {
                "k": k,
                "hardware_saved_pct": hw_saved_pct,
                "env_zones": [SENSOR_ZONES[z]["label"] for z in z_env_k],
                "env_test_r2": m_te_a["R2"],
                "env_test_rmse": m_te_a["RMSE"],
                "env_test_mae": m_te_a["MAE"],
                "wsn_zones": [SENSOR_ZONES[z]["label"] for z in z_wsn_k],
                "wsn_test_r2": m_te_b["R2"],
                "wsn_test_rmse": m_te_b["RMSE"],
                "wsn_test_mae": m_te_b["MAE"],
            }
        )

    pareto_df = pd.DataFrame(pareto_records)
    full_env_r2 = float(pareto_df.loc[pareto_df["k"] == 9, "env_test_r2"].iloc[0])
    full_env_rmse = float(pareto_df.loc[pareto_df["k"] == 9, "env_test_rmse"].iloc[0])
    full_wsn_r2 = float(pareto_df.loc[pareto_df["k"] == 9, "wsn_test_r2"].iloc[0])
    full_wsn_rmse = float(pareto_df.loc[pareto_df["k"] == 9, "wsn_test_rmse"].iloc[0])

    pareto_df["env_r2_retained_pct"] = 100.0 * pareto_df["env_test_r2"] / full_env_r2
    pareto_df["env_rmse_retained_pct"] = 100.0 * full_env_rmse / pareto_df["env_test_rmse"]
    pareto_df["wsn_r2_retained_pct"] = 100.0 * pareto_df["wsn_test_r2"] / full_wsn_r2
    pareto_df["wsn_rmse_retained_pct"] = 100.0 * full_wsn_rmse / pareto_df["wsn_test_rmse"]

    for _, pr in pareto_df.iterrows():
        print(
            f"    k={int(pr['k'])} (Save {pr['hardware_saved_pct']:5.1f}% HW) | "
            f"WithWeather: R2={pr['env_test_r2']:.4f} ({pr['env_r2_retained_pct']:5.1f}% ret) RMSE={pr['env_test_rmse']:.2f} "
            f"| PureWSN: R2={pr['wsn_test_r2']:.4f} ({pr['wsn_r2_retained_pct']:5.1f}% ret) RMSE={pr['wsn_test_rmse']:.2f}"
        )

    # Also build full SHAP explanation on full engineered XGBoost (for Figure 07 beeswarm & waterfall)
    cols_eng = feature_groups["eng_full_clean"]
    x_tr_full = df[cols_eng].iloc[tr_idx]
    x_te_full = df[cols_eng].iloc[te_idx]
    xgb_full = xgb.XGBRegressor(
        n_estimators=1800,
        max_depth=6,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        reg_alpha=2.0,
        reg_lambda=10.0,
        early_stopping_rounds=50,
        eval_metric="rmse",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb_full.fit(
        x_tr_full.iloc[tr_sub],
        y_tr_r[tr_sub],
        eval_set=[(x_tr_full.iloc[val_sub], y_tr_r[val_sub])],
        verbose=False,
    )
    full_explainer = shap.TreeExplainer(xgb_full)
    shap_full_test = full_explainer.shap_values(x_te_full)
    base_value_full = float(np.asarray(full_explainer.expected_value).reshape(-1)[0])

    # Identify extreme surge (highest Appliances in test set) vs low night baseload (~50 Wh at 03:00)
    test_df = df.iloc[te_idx].copy()
    test_df["local_pos"] = np.arange(len(te_idx))
    surge_row = test_df.sort_values("Appliances", ascending=False).iloc[0]
    night_candidates = test_df[(test_df["date"].dt.hour == 3) & (test_df["Appliances"] <= 50)]
    night_row = night_candidates.iloc[0] if len(night_candidates) > 0 else test_df.sort_values("Appliances").iloc[0]

    surge_pos = int(surge_row["local_pos"])
    night_pos = int(night_row["local_pos"])
    pred_full_te = xgb_full.predict(x_te_full)

    diag = {
        "zone_ranking": zone_df.to_dict(orient="records"),
        "pareto_sweep": pareto_df.to_dict(orient="records"),
        "top3_env_summary": pareto_df.loc[pareto_df["k"] == 3].iloc[0].to_dict(),
        "full9_env_summary": pareto_df.loc[pareto_df["k"] == 9].iloc[0].to_dict(),
        "local_explanations": {
            "base_value_wh": base_value_full,
            "surge_case": {
                "timestamp": str(surge_row["date"]),
                "actual_wh": float(surge_row["Appliances"]),
                "predicted_wh": float(pred_full_te[surge_pos]),
                "top_drivers": [
                    {
                        "feature": col,
                        "value": float(x_te_full.iloc[surge_pos][col]),
                        "shap_wh": float(shap_full_test[surge_pos, i]),
                    }
                    for i, col in sorted(
                        enumerate(cols_eng), key=lambda pair: abs(shap_full_test[surge_pos, pair[0]]), reverse=True
                    )[:8]
                ],
            },
            "night_case": {
                "timestamp": str(night_row["date"]),
                "actual_wh": float(night_row["Appliances"]),
                "predicted_wh": float(pred_full_te[night_pos]),
                "top_drivers": [
                    {
                        "feature": col,
                        "value": float(x_te_full.iloc[night_pos][col]),
                        "shap_wh": float(shap_full_test[night_pos, i]),
                    }
                    for i, col in sorted(
                        enumerate(cols_eng), key=lambda pair: abs(shap_full_test[night_pos, pair[0]]), reverse=True
                    )[:8]
                ],
            },
        },
        "_plot_cache": {
            "zone_df": zone_df,
            "pareto_df": pareto_df,
            "x_te_full": x_te_full,
            "shap_full_test": shap_full_test,
            "base_value_full": base_value_full,
            "surge_pos": surge_pos,
            "night_pos": night_pos,
            "surge_meta": {"ts": str(surge_row["date"]), "actual": float(surge_row["Appliances"]), "pred": float(pred_full_te[surge_pos])},
            "night_meta": {"ts": str(night_row["date"]), "actual": float(night_row["Appliances"]), "pred": float(pred_full_te[night_pos])},
        },
    }
    return rows, diag


# ---------------------------------------------------------------------------
# PLOTTING FUNCTIONS (4 Figures at 300 DPI)
# ---------------------------------------------------------------------------
def plot_figure_04_linear_diagnostics(exp1_diag: dict[str, Any], out_path: Path) -> None:
    """Create figures/04_linear_diagnostics.png (2x2 diagnostics panel)."""
    models_d = exp1_diag["models"]
    cache = exp1_diag["_plot_cache"]
    resid_cache = cache["residuals_cache"]
    coefs_cache = cache["coefs_cache"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Panel A: R2 & MAE Progression across Linear Models
    ax = axes[0, 0]
    labels = [
        "Paper LM\n(OLS Raw)",
        "Eng. OLS\n(Raw)",
        "Paper OLS\n(Log1p)",
        "Eng. OLS\n(Log1p)",
        "Eng. RidgeCV\n(Log1p)",
        "Eng. LassoCV\n(Log1p)",
        "Eng. ElasticNet\n(Log1p)",
    ]
    keys = [
        "OLS_Paper_Raw",
        "OLS_Engineered_Raw",
        "OLS_Paper_Log1p",
        "OLS_Engineered_Log1p",
        "RidgeCV_Engineered_Log1p",
        "LassoCV_Engineered_Log1p",
        "ElasticNetCV_Engineered_Log1p",
    ]
    adj_r2_vals = [models_d[k]["target_scale_test"]["Adj_R2"] for k in keys]
    mae_wh_vals = [models_d[k]["wh_direct_test"]["MAE"] for k in keys]

    x = np.arange(len(labels))
    width = 0.38
    ax2 = ax.twinx()

    bars1 = ax.bar(
        x - width / 2,
        adj_r2_vals,
        width=width,
        color=["#95A5A6", "#5DADE2", "#48C9B0", "#1ABC9C", "#2E86C1", "#1B4F72", "#117A65"],
        edgecolor="#2C3E50",
        label="Test Adjusted $R^2$ (on each model's fitted scale)",
    )
    # Raw-target bars are Wh-scale R^2; Log1p-target bars are Log1p-scale R^2 (hatched).
    for b, k in zip(bars1, keys):
        if models_d[k]["use_log"]:
            b.set_hatch("//")
    bars2 = ax2.bar(
        x + width / 2,
        mae_wh_vals,
        width=width,
        color="#E67E22",
        alpha=0.82,
        edgecolor="#7E5109",
        label="Test MAE (Wh Scale)",
    )

    for b in bars1:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1B4F72")
    for b in bars2:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.9, f"{h:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#A04000")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Test Adjusted $R^2$ (Higher is Better)", color="#1B4F72", fontweight="bold")
    ax2.set_ylabel("Test MAE in Wh (Lower is Better)", color="#A04000", fontweight="bold")
    ax.set_ylim(0, max(adj_r2_vals) * 1.25)
    ax2.set_ylim(0, max(mae_wh_vals) * 1.22)
    ax2.grid(False)
    ax.set_title("(A) Linear Model Transformation: Adjusted $R^2$ & Wh-MAE Progression")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    scale_key = [
        Patch(facecolor="white", edgecolor="#2C3E50", label="Solid: Raw target, Wh-scale $R^2$"),
        Patch(facecolor="white", edgecolor="#2C3E50", hatch="//", label="Hatched: Log1p target, Log1p-scale $R^2$"),
    ]
    ax.legend(h1 + h2 + scale_key, l1 + l2 + [p.get_label() for p in scale_key], loc="upper left", frameon=True, fontsize=8.0)

    # Panel B: Residual Density (Standardized Residuals) Raw OLS vs Log1p LassoCV
    ax = axes[0, 1]
    res_raw = resid_cache["OLS_Paper_Raw"]
    res_log = resid_cache["LassoCV_Engineered_Log1p"]
    res_raw_std = (res_raw - np.mean(res_raw)) / np.std(res_raw)
    res_log_std = (res_log - np.mean(res_log)) / np.std(res_log)

    sns.kdeplot(res_raw_std, color="#C0392B", linewidth=2.2, fill=True, alpha=0.22, label=f"Paper OLS Raw (Skew={models_d['OLS_Paper_Raw']['residual_normality']['skewness']:.2f}, Kurt={models_d['OLS_Paper_Raw']['residual_normality']['kurtosis']:.2f})", ax=ax)
    sns.kdeplot(res_log_std, color="#117A65", linewidth=2.2, fill=True, alpha=0.25, label=f"LassoCV Log1p (Skew={models_d['LassoCV_Engineered_Log1p']['residual_normality']['skewness']:.2f}, Kurt={models_d['LassoCV_Engineered_Log1p']['residual_normality']['kurtosis']:.2f})", ax=ax)
    grid_x = np.linspace(-4.5, 6.5, 400)
    ax.plot(grid_x, stats.norm.pdf(grid_x), color="#2C3E50", linestyle="--", linewidth=1.6, label="Ideal Standard Normal $\\mathcal{N}(0,1)$")
    ax.set_xlim(-4.2, 6.5)
    ax.set_xlabel("Standardized Test Residuals $(y - \\hat{y}) / \\sigma$")
    ax.set_ylabel("Density")
    ax.set_title("(B) Residual Distribution Collapse: Heavy Tail vs. Stabilized Symmetry")
    ax.legend(loc="upper right", frameon=True)

    # Panel C: Normal Q-Q Plot Overlay
    ax = axes[1, 0]
    (osm_r, osr_r), (sl_r, int_r, _) = stats.probplot(res_raw_std, dist="norm", plot=None)
    (osm_l, osr_l), (sl_l, int_l, _) = stats.probplot(res_log_std, dist="norm", plot=None)

    ax.scatter(osm_r, osr_r, s=8, alpha=0.4, color="#C0392B", label=f"Paper OLS Raw Residuals ($Q\\text{{-}}Q\\ R^2 = {models_d['OLS_Paper_Raw']['residual_normality']['qq_r2']:.4f}$)")
    ax.scatter(osm_l, osr_l, s=8, alpha=0.4, color="#117A65", label=f"LassoCV Log1p Residuals ($Q\\text{{-}}Q\\ R^2 = {models_d['LassoCV_Engineered_Log1p']['residual_normality']['qq_r2']:.4f}$)")
    line_x = np.array([-3.8, 3.8])
    ax.plot(line_x, line_x, color="#2C3E50", linestyle="--", linewidth=1.7, label="45° Ideal Normality Line")
    ax.set_xlabel("Theoretical Normal Quantiles")
    ax.set_ylabel("Standardized Residual Quantiles")
    ax.set_title("(C) Residual Normal Q-Q Diagnostics: Paper OLS vs. Log1p Regularized")
    ax.legend(loc="upper left", frameon=True)

    # Panel D: Coefficient Shrinkage & Automatic Noise Elimination (rv1, rv2 = 0)
    ax = axes[1, 1]
    c_ols = coefs_cache["OLS_Engineered_Log1p"]
    c_ridge = coefs_cache["RidgeCV_Engineered_Log1p"]
    c_lasso = coefs_cache["LassoCV_Engineered_Log1p"]
    c_lasso_1se = coefs_cache["Lasso1SE_Engineered_Log1p"]
    c_lasso_raw = coefs_cache["LassoCV_Engineered_Raw"]

    top_feats = (
        c_lasso.abs().sort_values(ascending=False).head(10).index.tolist()
        + ["rv1", "rv2"]
    )
    # Deduplicate preserving order
    seen = set()
    selected_feats = [f for f in top_feats if not (f in seen or seen.add(f))]

    y_pos = np.arange(len(selected_feats))
    h_bar = 0.20
    ax.barh(y_pos - 1.5 * h_bar, [c_ols[f] for f in selected_feats], height=h_bar, color="#E74C3C", alpha=0.85, label="OLS (Log1p)")
    ax.barh(y_pos - 0.5 * h_bar, [c_ridge[f] for f in selected_feats], height=h_bar, color="#3498DB", alpha=0.85, label="RidgeCV (Log1p)")
    ax.barh(y_pos + 0.5 * h_bar, [c_lasso[f] for f in selected_feats], height=h_bar, color="#1ABC9C", alpha=0.90, label="LassoCV min (Log1p)")
    ax.barh(y_pos + 1.5 * h_bar, [c_lasso_1se[f] for f in selected_feats], height=h_bar, color="#8E44AD", alpha=0.88, label="Lasso 1-SE (Log1p)")

    ax.axvline(0.0, color="#2C3E50", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(selected_feats, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("Standardized Coefficient Weight (on $\\log(1 + \\text{Appliances})$)")
    ax.set_title("(D) L1/L2 Regularization & Zeroing of Noise Probes (rv1, rv2)")
    ax.legend(loc="lower right", frameon=True)

    # Highlight box for rv1 & rv2
    ax.annotate(
        (
            f"Automatic noise zeroing (no Boruta):\n"
            f"• Lasso 1-SE (Log1p): rv1={c_lasso_1se['rv1']:.4f}, rv2={c_lasso_1se['rv2']:.4f}\n"
            f"• LassoCV (Raw):      rv1={c_lasso_raw['rv1']:.4f}, rv2={c_lasso_raw['rv2']:.4f}\n"
            f"• LassoCV min (Log1p): rv2={c_lasso['rv2']:.4f}"
        ),
        xy=(0.0, len(selected_feats) - 1.5),
        xytext=(0.06, len(selected_feats) - 2.6),
        arrowprops={"arrowstyle": "->", "color": "#117A65", "lw": 1.3},
        fontsize=8.0,
        fontweight="bold",
        color="#0E6251",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#E8F8F5", "edgecolor": "#117A65"},
    )

    fig.suptitle(
        "Experiment 1 Diagnostics: Fixing Candanedo et al. (2017) Linear Regression Failure",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved {out_path}")


def plot_figure_05_ablation_and_overfitting(
    results_df: pd.DataFrame,
    exp2_diag: dict[str, Any],
    out_path: Path,
) -> None:
    """Create figures/05_ablation_and_overfitting.png (2x2 diagnostics panel)."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Panel A: Train vs Test R2 Overfitting Gap (Paper vs Regularized Models, Random vs Chronological)
    ax = axes[0, 0]
    gap_specs = [
        ("Paper GBM\n(Random)", "Paper_Baseline", "Paper_GBM_Full", "Random_75_25_Paper"),
        ("Paper RF\n(Random)", "Paper_Baseline", "Paper_RF", "Random_75_25_Paper"),
        ("Unreg. GBM\n(Random)", "Exp2_Overfit_Leakage", "GBM_Unregularized_PaperStyle", "Random_75_25"),
        ("Reg. XGBoost\n(Random)", "Exp2_Overfit_Leakage", "XGBoost_Regularized_Raw", "Random_75_25"),
        ("Reg. LightGBM\n(Random)", "Exp2_Overfit_Leakage", "LightGBM_Regularized_Raw", "Random_75_25"),
        ("Unreg. GBM\n(Chrono)", "Exp2_Overfit_Leakage", "GBM_Unregularized_PaperStyle", "Chronological_75_25"),
        ("Reg. XGB Log1p\n(Chrono)", "Exp2_Overfit_Leakage", "XGBoost_Regularized_Log1p", "Chronological_75_25"),
        ("Reg. LGB Log1p\n(Chrono)", "Exp2_Overfit_Leakage", "LightGBM_Regularized_Log1p", "Chronological_75_25"),
    ]
    labels_a, train_r2_a, test_r2_a = [], [], []
    for lbl, exp_n, mod_n, spl_n in gap_specs:
        sub = results_df[
            (results_df["Experiment"] == exp_n)
            & (results_df["Model"] == mod_n)
            & (results_df["Split"] == spl_n)
        ]
        if len(sub) > 0:
            labels_a.append(lbl)
            train_r2_a.append(float(sub["Train_R2"].iloc[0]))
            test_r2_a.append(float(sub["Test_R2"].iloc[0]))

    x = np.arange(len(labels_a))
    w = 0.36
    test_r2_clipped = [max(v, -0.35) for v in test_r2_a]
    b_tr = ax.bar(x - w / 2, train_r2_a, width=w, color="#5D6D7E", alpha=0.85, label="Train $R^2$")
    b_te = ax.bar(
        x + w / 2,
        test_r2_clipped,
        width=w,
        color=["#C0392B" if v < 0 else "#2E86C1" for v in test_r2_a],
        alpha=0.92,
        label="Test $R^2$",
    )

    for i, (tr_v, te_v, te_clip) in enumerate(zip(train_r2_a, test_r2_a, test_r2_clipped)):
        ax.text(x[i] - w / 2, max(tr_v, 0) + 0.02, f"{tr_v:.2f}", ha="center", va="bottom", fontsize=7.8, color="#2C3E50", fontweight="bold")
        if te_v < -0.35:
            ax.text(x[i] + w / 2, te_clip - 0.02, f"{te_v:.2f}\n(clipped)", ha="center", va="top", fontsize=7.5, color="#922B21", fontweight="bold")
        else:
            ax.text(x[i] + w / 2, max(te_v, 0) + 0.02, f"{te_v:.2f}", ha="center", va="bottom", fontsize=7.8, color="#1B4F72", fontweight="bold")

    ax.axhline(0.0, color="#2C3E50", linewidth=0.9)
    ax.axvline(4.5, color="#C0392B", linestyle="--", linewidth=1.4)
    ax.text(
        4.62,
        1.08,
        "Strict Chronological Split\n(Zero 10-min Leakage)",
        color="#C0392B",
        fontsize=8.2,
        fontweight="bold",
        va="top",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FDEDEC", "edgecolor": "#C0392B", "alpha": 0.9},
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=8.0, rotation=20, ha="right")
    ax.set_ylabel("$R^2$ (Train vs. Test)")
    ax.set_ylim(-0.48, 1.18)
    ax.set_title("(A) Overfitting Gap & Temporal Leakage: Random vs. Chronological Split")
    ax.legend(loc="lower left", frameon=True)

    # Panel B: Autocorrelation & Press_mm_hg Importance Drop
    ax = axes[0, 1]
    ac = exp2_diag["autocorrelations"]
    ac_feats = ["Press_mm_hg", "T_out", "RH_out", "T1", "T2", "RH_1", "Appliances", "lights"]
    lag1 = [ac[f]["lag1_10min"] for f in ac_feats]
    lag6 = [ac[f]["lag6_1hr"] for f in ac_feats]
    x_ac = np.arange(len(ac_feats))
    ax.bar(x_ac - 0.19, lag1, width=0.38, color="#1F618D", label="Lag-1 (10-min) Autocorrelation")
    ax.bar(x_ac + 0.19, lag6, width=0.38, color="#7FB3D5", label="Lag-6 (1-hr) Autocorrelation")
    for idx_ac, v in enumerate(lag1):
        ax.text(x_ac[idx_ac] - 0.19, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1B4F72")
    ax.set_xticks(x_ac)
    ax.set_xticklabels(ac_feats, rotation=25, ha="right", fontsize=8.5)
    ax.set_ylabel("Autocorrelation ($r$)")
    ax.set_ylim(0, 1.32)
    ax.set_title("(B) Why Random Splitting Leaks: Extreme 10-Min Autocorrelation")
    ax.legend(loc="upper right", frameon=True)

    leak = exp2_diag["random_split_neighbor_leakage"]
    lk = exp2_diag["date_lookup_from_weather_nsm"]
    ax.text(
        0.02,
        0.97,
        (
            f"Random 75/25 Leakage Proof:\n"
            f"• {leak['pct_with_10min_neighbor_in_train']:.1f}% test rows have ±10m neighbor in train\n"
            f"• Press_mm_hg Lag-1 = {ac['Press_mm_hg']['lag1_10min']:.5f}\n"
            f"• (Press+Weather+NSM) timestamp $R^2$ = {lk['press_weather_nsm_random_test_r2']:.3f}"
        ),
        transform=ax.transAxes,
        va="top",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FEF9E7", "edgecolor": "#D4AC0D", "alpha": 0.95},
    )

    # Panel C: Predictor Subset Ablation Study (Random Split Test R2)
    ax = axes[1, 0]
    subset_order = [
        ("Subset1_Full_With_Lights", "1. Full\n(+lights)"),
        ("Subset2_No_Lights", "2. No lights\n(Env+Weather)"),
        ("Subset3_WSN_Time_Only", "3. Indoor WSN\n+ Time Only"),
        ("Subset4_Weather_Time_Only", "4. Weather\n+ Time Only"),
    ]
    paper_map = {
        "Subset1_Full_With_Lights": 0.57,
        "Subset2_No_Lights": 0.58,
        "Subset3_WSN_Time_Only": 0.54,
        "Subset4_Weather_Time_Only": 0.49,
    }
    xgb_r2s, lgb_r2s, las_r2s, pap_r2s = [], [], [], []
    for s_key, _ in subset_order:
        pap_r2s.append(paper_map[s_key])
        xgb_v = results_df[(results_df["Experiment"] == "Exp3_Ablation") & (results_df["Split"] == "Random_75_25") & (results_df["Model"] == "XGBoost_Regularized") & (results_df["Feature_Set"] == s_key)]["Test_R2"].iloc[0]
        lgb_v = results_df[(results_df["Experiment"] == "Exp3_Ablation") & (results_df["Split"] == "Random_75_25") & (results_df["Model"] == "LightGBM_Regularized") & (results_df["Feature_Set"] == s_key)]["Test_R2"].iloc[0]
        # Wh-scale R^2 of the Log1p LassoCV (back-transformed), so every bar in this panel is on the Wh scale
        las_v = results_df[(results_df["Experiment"] == "Exp3_Ablation") & (results_df["Split"] == "Random_75_25") & (results_df["Model"] == "LassoCV_Log1p_Wh") & (results_df["Feature_Set"] == s_key)]["Test_R2"].iloc[0]
        xgb_r2s.append(float(xgb_v))
        lgb_r2s.append(float(lgb_v))
        las_r2s.append(float(las_v))

    x_s = np.arange(len(subset_order))
    wb = 0.20
    ax.bar(x_s - 1.5 * wb, pap_r2s, width=wb, color="#95A5A6", label="Paper GBM (Table 5–6)")
    ax.bar(x_s - 0.5 * wb, xgb_r2s, width=wb, color="#1F618D", label="Our XGBoost (Reg.)")
    ax.bar(x_s + 0.5 * wb, lgb_r2s, width=wb, color="#16A085", label="Our LightGBM (Reg.)")
    ax.bar(x_s + 1.5 * wb, las_r2s, width=wb, color="#E67E22", label="Our LassoCV (Log1p fit, Wh $R^2$)")

    for i in range(len(subset_order)):
        ax.text(x_s[i] - 1.5 * wb, pap_r2s[i] + 0.01, f"{pap_r2s[i]:.2f}", ha="center", va="bottom", fontsize=7.3, color="#566573", fontweight="bold")
        ax.text(x_s[i] - 0.5 * wb, xgb_r2s[i] + 0.01, f"{xgb_r2s[i]:.2f}", ha="center", va="bottom", fontsize=7.3, color="#1B4F72", fontweight="bold")
        ax.text(x_s[i] + 0.5 * wb, lgb_r2s[i] + 0.01, f"{lgb_r2s[i]:.2f}", ha="center", va="bottom", fontsize=7.3, color="#0E6251", fontweight="bold")
        ax.text(x_s[i] + 1.5 * wb, las_r2s[i] + 0.01, f"{las_r2s[i]:.2f}", ha="center", va="bottom", fontsize=7.3, color="#A04000", fontweight="bold")

    ax.set_xticks(x_s)
    ax.set_xticklabels([s[1] for s in subset_order], fontsize=8.8)
    ax.set_ylabel("Test $R^2$, Wh scale (Random 75/25 Split)")
    ax.set_ylim(0, max(max(xgb_r2s), max(lgb_r2s)) * 1.22)
    ax.set_title("(C) Predictor Subset Ablation Study (Replicating & Extending Table 6)")
    ax.legend(loc="upper right", frameon=True, ncol=2)

    # Panel D: Test RMSE Across Subsets & Impact of Removing 'lights'
    ax = axes[1, 1]
    xgb_rmses = [
        float(results_df[(results_df["Experiment"] == "Exp3_Ablation") & (results_df["Split"] == "Random_75_25") & (results_df["Model"] == "XGBoost_Regularized") & (results_df["Feature_Set"] == s[0])]["Test_RMSE"].iloc[0])
        for s in subset_order
    ]
    lgb_rmses = [
        float(results_df[(results_df["Experiment"] == "Exp3_Ablation") & (results_df["Split"] == "Random_75_25") & (results_df["Model"] == "LightGBM_Regularized") & (results_df["Feature_Set"] == s[0])]["Test_RMSE"].iloc[0])
        for s in subset_order
    ]
    pap_rmses = [66.65, 66.21, 68.59, 72.45]
    las_maes = [
        float(results_df[(results_df["Experiment"] == "Exp3_Ablation") & (results_df["Split"] == "Random_75_25") & (results_df["Model"] == "LassoCV_Log1p_Wh") & (results_df["Feature_Set"] == s[0])]["Test_MAE"].iloc[0])
        for s in subset_order
    ]

    ax.plot(x_s, pap_rmses, marker="s", linestyle="--", linewidth=2.0, color="#7F8C8D", label="Paper GBM Test RMSE (Wh)")
    ax.plot(x_s, xgb_rmses, marker="o", linewidth=2.3, color="#1F618D", label="Our XGBoost Test RMSE (Wh)")
    ax.plot(x_s, lgb_rmses, marker="^", linewidth=2.3, color="#16A085", label="Our LightGBM Test RMSE (Wh)")
    ax.plot(x_s, las_maes, marker="D", linewidth=2.0, color="#E67E22", label="Our LassoCV (Log1p) Test MAE (Wh)")

    for i in range(len(subset_order)):
        ax.text(x_s[i], xgb_rmses[i] - 2.3, f"{xgb_rmses[i]:.1f}", ha="center", va="top", fontsize=8.0, color="#1B4F72", fontweight="bold")
        ax.text(x_s[i], pap_rmses[i] + 1.1, f"{pap_rmses[i]:.1f}", ha="center", va="bottom", fontsize=8.0, color="#566573")
        ax.text(x_s[i], las_maes[i] + 1.2, f"{las_maes[i]:.1f}", ha="center", va="bottom", fontsize=8.0, color="#A04000", fontweight="bold")

    ax.set_xticks(x_s)
    ax.set_xticklabels([s[1] for s in subset_order], fontsize=8.8)
    ax.set_ylabel("Error in Wh (Lower is Better)")
    ax.set_ylim(28, 82)
    ax.set_title("(D) Ablation Error Curves: Removing 'lights' Preserves Tree Generalization")
    ax.legend(loc="upper left", frameon=True)

    fig.suptitle(
        "Experiment 2 & 3: Overfitting, Interpolated Weather Leakage, and Ablation Analysis",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved {out_path}")


def plot_figure_06_shap_sensor_optimization(exp4_diag: dict[str, Any], out_path: Path) -> None:
    """Create figures/06_shap_sensor_optimization.png (Zone SHAP ranking & Pareto trade-off)."""
    cache = exp4_diag["_plot_cache"]
    zone_df: pd.DataFrame = cache["zone_df"].sort_values("TreeSHAP_Total", ascending=True)
    pareto_df: pd.DataFrame = cache["pareto_df"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7.2))

    # Panel A: Horizontal stacked bar chart of TreeSHAP (T + RH) vs LinearSHAP share %
    y_pos = np.arange(len(zone_df))
    t_share = 100.0 * zone_df["TreeSHAP_T"] / zone_df["TreeSHAP_Total"].sum()
    rh_share = 100.0 * zone_df["TreeSHAP_RH"] / zone_df["TreeSHAP_Total"].sum()
    lin_share = zone_df["LinearSHAP_Share_pct"]

    ax1.barh(y_pos - 0.16, t_share, height=0.32, color="#E74C3C", alpha=0.88, label="TreeSHAP: Temperature ($T_i$) Share %")
    ax1.barh(y_pos - 0.16, rh_share, left=t_share, height=0.32, color="#2E86C1", alpha=0.88, label="TreeSHAP: Humidity ($RH_i$) Share %")
    ax1.barh(y_pos + 0.18, lin_share, height=0.28, color="#F39C12", alpha=0.85, label="LinearSHAP: Total Zone ($T_i + RH_i$) Share %")

    for i, (_, r) in enumerate(zone_df.iterrows()):
        tot_t = float(r["TreeSHAP_Share_pct"])
        tot_l = float(r["LinearSHAP_Share_pct"])
        ax1.text(tot_t + 0.4, y_pos[i] - 0.16, f"{tot_t:.1f}%", va="center", ha="left", fontsize=8.3, fontweight="bold", color="#1B4F72")
        ax1.text(tot_l + 0.4, y_pos[i] + 0.18, f"{tot_l:.1f}%", va="center", ha="left", fontsize=8.0, color="#9A7D0A")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(zone_df["Zone_Label"], fontsize=9.2)
    ax1.set_xlabel("Share of Total Indoor WSN SHAP Attribution (%)")
    ax1.set_xlim(0, max(zone_df["TreeSHAP_Share_pct"].max(), zone_df["LinearSHAP_Share_pct"].max()) + 7.5)
    ax1.set_title("(A) Zone-by-Zone SHAP Sensor Ranking (TreeSHAP vs. LinearSHAP)")
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.42), frameon=True)

    # Panel B: Pareto Frontier (Number of Zones k vs Accuracy Retained % & Hardware Saved %)
    k_vals = pareto_df["k"].to_numpy()
    env_r2_ret = pareto_df["env_r2_retained_pct"].to_numpy()
    env_rmse_ret = pareto_df["env_rmse_retained_pct"].to_numpy()
    wsn_r2_ret = pareto_df["wsn_r2_retained_pct"].to_numpy()
    hw_saved = pareto_df["hardware_saved_pct"].to_numpy()

    ax2_hw = ax2.twinx()
    ax2_hw.bar(k_vals, hw_saved, width=0.55, color="#D5F5E3", edgecolor="#27AE60", alpha=0.55, label="Hardware Sensor Cost Saved (%)")

    ax2.plot(k_vals, env_rmse_ret, marker="o", linewidth=2.5, markersize=7, color="#1F618D", label="With Weather: RMSE Efficiency Retained (%)")
    ax2.plot(k_vals, env_r2_ret, marker="s", linewidth=2.3, markersize=6.5, color="#117A65", label="With Weather: $R^2$ Retained (%)")
    ax2.plot(k_vals, wsn_r2_ret, marker="^", linestyle="--", linewidth=2.0, markersize=6.5, color="#8E44AD", label="Pure Indoor WSN: $R^2$ Retained (%)")

    ax2.axvline(3, color="#C0392B", linestyle="--", linewidth=1.8)
    top3_row = pareto_df.loc[pareto_df["k"] == 3].iloc[0]
    ax2.scatter([3], [top3_row["env_r2_retained_pct"]], s=140, color="#C0392B", zorder=5)
    ax2.scatter([3], [top3_row["env_rmse_retained_pct"]], s=140, color="#C0392B", zorder=5)

    top3_names = ", ".join([z.split(" ")[0] for z in top3_row["env_zones"]])
    ax2.annotate(
        (
            f"Optimal k = 3 Zones ({top3_names})\n"
            f"• Hardware Cost Saved: {top3_row['hardware_saved_pct']:.1f}% (6/9 nodes cut)\n"
            f"• $R^2$ Retained: {top3_row['env_r2_retained_pct']:.1f}% (Pure WSN: {top3_row['wsn_r2_retained_pct']:.1f}%)\n"
            f"• RMSE Efficiency: {top3_row['env_rmse_retained_pct']:.1f}% (RMSE={top3_row['env_test_rmse']:.2f} Wh)"
        ),
        xy=(3, top3_row["env_r2_retained_pct"]),
        xytext=(3.7, 68.0),
        arrowprops={"arrowstyle": "->", "color": "#C0392B", "lw": 1.6},
        fontsize=8.6,
        fontweight="bold",
        color="#78281F",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#FDEDEC", "edgecolor": "#C0392B"},
    )

    ax2.set_xticks(k_vals)
    ax2.set_xlabel("Number of Active Indoor Sensor Zones ($k$ of 9, Ordered by TreeSHAP)")
    ax2.set_ylabel("Predictive Accuracy Retained vs. All 9 Zones (%)", fontweight="bold", color="#1B4F72")
    ax2_hw.set_ylabel("Hardware Sensor Cost Saved (%)", fontweight="bold", color="#1E8449")
    ax2.set_ylim(55, 105)
    ax2_hw.set_ylim(0, 105)
    ax2_hw.grid(False)
    ax2.set_title("(B) Pareto Optimal Sensor Placement: Accuracy Retention vs. Hardware Savings")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_hw.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True)

    fig.suptitle(
        "Experiment 4: Solving Section 3.6 Open Problem — SHAP-Driven Optimal Sensor Placement",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved {out_path}")


def plot_figure_07_shap_beeswarm_and_waterfall(exp4_diag: dict[str, Any], out_path: Path) -> None:
    """Create figures/07_shap_beeswarm_and_waterfall.png (Global Beeswarm + Local Surge vs Night)."""
    cache = exp4_diag["_plot_cache"]
    x_te: pd.DataFrame = cache["x_te_full"]
    shap_vals: np.ndarray = cache["shap_full_test"]
    base_val: float = cache["base_value_full"]
    surge_pos: int = cache["surge_pos"]
    night_pos: int = cache["night_pos"]
    surge_meta = cache["surge_meta"]
    night_meta = cache["night_meta"]

    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.35, wspace=0.28)

    # Panel A (Top full width): Custom high-clarity Beeswarm for top 15 features
    ax_bee = fig.add_subplot(gs[0, :])
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:15][::-1]
    feat_names = list(x_te.columns)

    rng = np.random.default_rng(RANDOM_STATE)
    sample_n = min(1500, len(x_te))
    sample_rows = rng.choice(len(x_te), size=sample_n, replace=False)

    cmap = plt.get_cmap("coolwarm")
    for rank_y, col_idx in enumerate(top_idx):
        sv = shap_vals[sample_rows, col_idx]
        fv = x_te.iloc[sample_rows, col_idx].to_numpy(dtype=float)
        p05, p95 = np.percentile(fv, 5), np.percentile(fv, 95)
        fv_norm = np.clip((fv - p05) / max(p95 - p05, 1e-8), 0.0, 1.0)
        jitter = rng.normal(0.0, 0.14, size=sample_n)
        ax_bee.scatter(
            sv,
            np.full(sample_n, rank_y) + jitter,
            c=fv_norm,
            cmap=cmap,
            s=11,
            alpha=0.68,
            edgecolors="none",
        )

    ax_bee.axvline(0.0, color="#2C3E50", linestyle="--", linewidth=1.1)
    ax_bee.set_yticks(np.arange(len(top_idx)))
    ax_bee.set_yticklabels([f"{feat_names[i]} (|SHAP|={mean_abs[i]:.1f})" for i in top_idx], fontsize=9.0)
    ax_bee.set_xlabel("SHAP Value Impact on Predicted Appliances Energy (Wh)")
    ax_bee.set_title("(A) Global TreeSHAP Summary (Top 15 Features Across Test Set, $n = 1{,}500$ Sampled Points)")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_bee, pad=0.015, aspect=25)
    cbar.set_ticks([0.0, 1.0])
    cbar.set_ticklabels(["Low Value", "High Value"])
    cbar.set_label("Feature Value", fontsize=9.5)

    def plot_local_waterfall(ax: plt.Axes, pos: int, title: str) -> None:
        sv_row = shap_vals[pos]
        top_k_idx = np.argsort(np.abs(sv_row))[::-1][:10]
        other_sum = float(np.sum(sv_row) - np.sum(sv_row[top_k_idx]))

        labels_loc = [
            f"{feat_names[i]} = {x_te.iloc[pos, i]:.1f}" for i in top_k_idx
        ] + [f"Other {len(feat_names) - 10} features"]
        vals_loc = [float(sv_row[i]) for i in top_k_idx] + [other_sum]

        # Plot horizontal contribution bars from most influential at top
        y_loc = np.arange(len(labels_loc))
        colors_loc = ["#C0392B" if v >= 0 else "#2980B9" for v in vals_loc]
        ax.barh(y_loc, vals_loc, color=colors_loc, alpha=0.88, edgecolor="#2C3E50", linewidth=0.6)
        ax.axvline(0.0, color="#2C3E50", linewidth=1.0)
        for j, v in enumerate(vals_loc):
            offset = 2.0 if v >= 0 else -2.0
            ha = "left" if v >= 0 else "right"
            ax.text(v + offset, y_loc[j], f"{v:+.1f} Wh", va="center", ha=ha, fontsize=8.1, fontweight="bold", color="#2C3E50")

        ax.set_yticks(y_loc)
        ax.set_yticklabels(labels_loc, fontsize=8.5)
        ax.invert_yaxis()
        x_lim_max = max(abs(min(vals_loc)), abs(max(vals_loc))) * 1.42
        ax.set_xlim(-x_lim_max if min(vals_loc) < 0 else -15, x_lim_max if max(vals_loc) > 0 else 15)
        ax.set_xlabel("Local SHAP Contribution from Expected Baseline $E[f(x)]$ (Wh)")
        ax.set_title(title, fontsize=11.0)

    # Panel B (Bottom Left): Peak Evening Surge Case
    ax_surge = fig.add_subplot(gs[1, 0])
    plot_local_waterfall(
        ax_surge,
        surge_pos,
        f"(B) Peak Surge Case: {surge_meta['ts']}\nActual = {surge_meta['actual']:.0f} Wh | Pred = {surge_meta['pred']:.1f} Wh (Base = {base_val:.1f} Wh)",
    )

    # Panel C (Bottom Right): Quiet Night Baseload Case
    ax_night = fig.add_subplot(gs[1, 1])
    plot_local_waterfall(
        ax_night,
        night_pos,
        f"(C) Quiet Night Baseload: {night_meta['ts']}\nActual = {night_meta['actual']:.0f} Wh | Pred = {night_meta['pred']:.1f} Wh (Base = {base_val:.1f} Wh)",
    )

    fig.suptitle(
        "Explainable AI (TreeSHAP): Global Feature Impact & Local Surge vs. Baseload Attribution",
        y=0.99,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved {out_path}")


def main() -> None:
    """Execute all 4 autonomous literature experiments and export reports & figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    configure_plot_style()

    print(f"[INFO] Loading dataset from {DATA_PATH} ...")
    raw_df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    assert len(raw_df) == TRAIN_SIZE + TEST_SIZE, f"Expected 19,735 rows, got {len(raw_df)}"

    feat_df, feature_groups = build_feature_dataframe(raw_df)
    splits = get_splits(feat_df)

    exp1_rows, exp1_diag = run_experiment_1(feat_df, feature_groups, splits)
    exp2_rows, exp2_diag = run_experiment_2(feat_df, feature_groups, splits)
    exp3_rows, exp3_diag = run_experiment_3(feat_df, feature_groups, splits)
    exp4_rows, exp4_diag = run_experiment_4(feat_df, feature_groups, splits)

    all_rows = PAPER_BASELINES + exp1_rows + exp2_rows + exp3_rows + exp4_rows
    results_df = pd.DataFrame(all_rows)
    results_df.to_csv(RESULTS_CSV_PATH, index=False)
    print(f"\n[INFO] Saved numerical results table ({len(results_df)} rows) to {RESULTS_CSV_PATH}")

    # Generate 4 300-DPI figures
    plot_figure_04_linear_diagnostics(exp1_diag, FIGURES_DIR / "04_linear_diagnostics.png")
    plot_figure_05_ablation_and_overfitting(results_df, exp2_diag, FIGURES_DIR / "05_ablation_and_overfitting.png")
    plot_figure_06_shap_sensor_optimization(exp4_diag, FIGURES_DIR / "06_shap_sensor_optimization.png")
    plot_figure_07_shap_beeswarm_and_waterfall(exp4_diag, FIGURES_DIR / "07_shap_beeswarm_and_waterfall.png")

    # Strip non-JSON plot caches before writing summary JSON
    exp1_clean = {k: v for k, v in exp1_diag.items() if k != "_plot_cache"}
    exp4_clean = {k: v for k, v in exp4_diag.items() if k != "_plot_cache"}
    summary_payload = {
        "dataset_rows": int(len(raw_df)),
        "train_rows": TRAIN_SIZE,
        "test_rows": TEST_SIZE,
        "experiment_1_linear_fix": exp1_clean,
        "experiment_2_overfitting_and_leakage": exp2_diag,
        "experiment_3_ablation": exp3_diag,
        "experiment_4_shap_sensor_placement": exp4_clean,
    }
    with SUMMARY_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)
    print(f"[INFO] Saved structured JSON summary to {SUMMARY_JSON_PATH}")
    print("[INFO] Phase 2 autonomous literature experiments completed successfully.")


if __name__ == "__main__":
    main()
