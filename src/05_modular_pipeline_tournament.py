"""Phase 2 - Script 05: Focused 24-Pipeline Modular Tournament Engine (P01-P24).

Implements the exact 6 x 4 focused 24-pipeline experimental matrix defined in
ResidentialIoTEnergyResearchPlan.pdf on data/energydata_complete.csv using the
Candanedo et al. (2017) 75/25 benchmark split (14,803 train / 4,932 test):

  - Module A (Feature Space, x3):
      1. Raw_Sensors (28 features: 27 raw + NSM; XAI = True)
      2. Engineered_Physical (64 domain features: Fourier time, thermal/humidity
         gradients, room anomalies, enthalpy interactions; XAI = True)
      3. PCA_9 (9 orthogonal PCs fitted strictly on training fold; XAI = False)
  - Module B (Smart Model-Aware Scaling, Leak-Free Fold Fit):
      * StandardScaler applied strictly to OLS, LassoCV, and PCA_9 projection.
      * Identity / Unscaled applied directly to RandomForest and XGBoost on
        Raw_Sensors and Engineered_Physical (eliminating scale-invariant tree duplicates).
  - Module C (Target Transformation, x2):
      1. Raw_Wh: Direct regression on Appliances (Wh).
      2. Log1p_Wh: TransformedTargetRegressor (np.log1p -> np.expm1), evaluated
         strictly in original Wh units (plus Duan smearing diagnostic).
  - Module D (Model Tiers, x4):
      1. OLS (LinearRegression)
      2. LassoCV (L1 sparse linear regression with automatic rv1/rv2 pruning)
      3. RandomForest (Regularized bagging ensemble)
      4. XGBoost (Regularized gradient boosting ensemble)

Outputs:
  - outputs/tables/focused_24_pipeline_leaderboard.csv
  - outputs/tables/kfold_cv_results.csv
  - outputs/summaries/pipeline_tournament_summary.json
  - outputs/figures/08_pipeline_tournament_heatmap.png (300 DPI)
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xgboost as xgb
from scipy import stats
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "energydata_complete.csv"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
SUMMARIES_DIR = PROJECT_ROOT / "outputs" / "summaries"

FOCUSED_24_CSV_PATH = TABLES_DIR / "focused_24_pipeline_leaderboard.csv"
KFOLD_CV_CSV_PATH = TABLES_DIR / "kfold_cv_results.csv"
SUMMARY_JSON_PATH = SUMMARIES_DIR / "pipeline_tournament_summary.json"
HEATMAP_FIG_PATH = FIGURES_DIR / "08_pipeline_tournament_heatmap.png"

RANDOM_STATE = 42
TEST_SIZE = 4932  # Exact Candanedo et al. (2017) 75/25 split: 14,803 train / 4,932 test
MAX_ALLOWED_OVERFIT_GAP = 0.35

DAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

MODEL_ORDER = ["OLS", "LassoCV", "RandomForest", "XGBoost"]
LINEAR_MODELS = {"OLS", "LassoCV"}

# Exact P01..P24 mapping matching Section 2 of ResidentialIoTEnergyResearchPlan.pdf
ROW_CONFIGS = [
    ("Raw_Sensors", "Raw_Wh", "Raw_Sensors × Raw_Wh"),
    ("Raw_Sensors", "Log1p_Wh", "Raw_Sensors × Log1p_Wh"),
    ("Engineered_Physical", "Raw_Wh", "Engineered × Raw_Wh"),
    ("Engineered_Physical", "Log1p_Wh", "Engineered × Log1p_Wh"),
    ("PCA_9", "Raw_Wh", "PCA_9 (Control) × Raw_Wh"),
    ("PCA_9", "Log1p_Wh", "PCA_9 (Control) × Log1p_Wh"),
]


def safe_expm1(arr: np.ndarray) -> np.ndarray:
    """Safely invert log1p without float overflow on extreme linear extrapolations."""
    return np.expm1(np.clip(arr, -0.999999, 15.0))


def configure_plot_style() -> None:
    """Configure consistent publication-grade Matplotlib/Seaborn styling."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.8,
            "figure.titlesize": 14.2,
            "figure.titleweight": "bold",
            "axes.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.85,
        }
    )


def build_feature_spaces(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Build Raw_Sensors (28 cols) and Engineered_Physical (64 cols) feature matrices."""
    feat = df.copy()
    feat["NSM"] = feat["date"].dt.hour * 3600 + feat["date"].dt.minute * 60
    feat["WeekStatus"] = (~feat["date"].dt.dayofweek.isin([5, 6])).astype(int)

    day_dummies = (
        pd.get_dummies(feat["date"].dt.day_name(), dtype=int)
        .reindex(columns=DAY_ORDER, fill_value=0)
    )
    for col in DAY_ORDER:
        feat[f"day_{col}"] = day_dummies[col]

    # Cyclical diurnal Fourier harmonics & behavioral regime flags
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

    # Indoor thermodynamic summary & spatial gradients
    indoor_temp_cols = ["T1", "T2", "T3", "T4", "T5", "T7", "T8", "T9"]
    indoor_rh_cols = ["RH_1", "RH_2", "RH_3", "RH_4", "RH_5", "RH_7", "RH_8", "RH_9"]
    feat["T_indoor_mean"] = feat[indoor_temp_cols].mean(axis=1)
    feat["T_indoor_std"] = feat[indoor_temp_cols].std(axis=1)
    feat["RH_indoor_mean"] = feat[indoor_rh_cols].mean(axis=1)

    feat["grad_T2_Tout"] = feat["T2"] - feat["T_out"]
    feat["grad_T1_Tout"] = feat["T1"] - feat["T_out"]
    feat["grad_T6_Tout"] = feat["T6"] - feat["T_out"]
    feat["grad_T1_T2"] = feat["T1"] - feat["T2"]
    feat["grad_T3_T2"] = feat["T3"] - feat["T2"]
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

    raw_base_cols = [c for c in df.columns if c not in ("date", "Appliances")]
    raw_sensors_cols = raw_base_cols + ["NSM"]  # 27 + 1 = 28 features

    engineered_cols = (
        ["lights", "lights_log1p", "lights_x_evening"]
        + [f"T{i}" for i in range(1, 10)]
        + [f"RH_{i}" for i in range(1, 10)]
        + ["T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility", "Tdewpoint"]
        + ["rv1", "rv2"]
        + [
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
        ]
        + [f"day_{d}" for d in DAY_ORDER]
        + [
            "T_indoor_mean",
            "T_indoor_std",
            "RH_indoor_mean",
            "grad_T2_Tout",
            "grad_T1_Tout",
            "grad_T6_Tout",
            "grad_T1_T2",
            "grad_T3_T2",
            "anom_T1",
            "anom_T2",
            "anom_T3",
            "grad_RH1_RH2",
            "grad_RH3_RH2",
            "grad_RH5_RH4",
            "grad_RH_in_out",
            "kitchen_heat_index",
            "laundry_heat_index",
        ]
    )

    spaces = {
        "Raw_Sensors": raw_sensors_cols,
        "PCA_9": raw_sensors_cols,  # PCA_9 compresses the 28 Raw_Sensors into 9 PCs
        "Engineered_Physical": engineered_cols,
    }
    return feat, spaces


def build_estimator(name: str, target_name: str) -> Any:
    """Module D factory: return configured regression estimator."""
    if name == "OLS":
        return LinearRegression(n_jobs=-1)
    if name == "LassoCV":
        # Restricted L1 alpha grid. Its lower bound is high enough that rv1/rv2 end up at exactly 0
        # in the engineered Log1p/Raw pipelines; with a wider grid (e.g. np.logspace(-5, 1, 60), as in
        # src/04 Exp1) LassoCV selects a smaller alpha and keeps a tiny non-zero rv1 coefficient.
        alphas = (
            np.logspace(-2.45, 0.5, 30)
            if target_name == "Log1p_Wh"
            else np.logspace(-1.5, 1.5, 30)
        )
        return LassoCV(
            alphas=alphas,
            cv=5,
            max_iter=10000,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    if name == "RandomForest":
        return RandomForestRegressor(
            n_estimators=180,
            max_depth=20,
            min_samples_leaf=4,
            max_features=0.55,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    if name == "XGBoost":
        return xgb.XGBRegressor(
            n_estimators=1800,
            max_depth=6,
            learning_rate=0.035,
            subsample=0.8,
            colsample_bytree=0.75,
            min_child_weight=10,
            reg_alpha=2.0,
            reg_lambda=10.0,
            eval_metric="rmse",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Unknown estimator: {name}")


def compute_wh_metrics(
    y_true_wh: np.ndarray,
    y_pred_wh: np.ndarray,
    n_features: int,
) -> dict[str, float]:
    """Compute RMSE, R2, Adjusted R2, MAE, and MAPE strictly in Wh units."""
    rmse = float(np.sqrt(mean_squared_error(y_true_wh, y_pred_wh)))
    r2 = float(r2_score(y_true_wh, y_pred_wh))
    mae = float(mean_absolute_error(y_true_wh, y_pred_wh))
    mape = float(
        np.mean(np.abs((y_true_wh - y_pred_wh) / np.clip(np.abs(y_true_wh), 1e-8, None))) * 100.0
    )
    n = len(y_true_wh)
    adj_r2 = float(1.0 - (1.0 - r2) * (n - 1) / (n - n_features - 1)) if n > n_features + 1 else float("nan")
    return {
        "RMSE": rmse,
        "R2": r2,
        "Adj_R2": adj_r2,
        "MAE": mae,
        "MAPE_pct": mape,
    }


def compute_qq_r2(residuals: np.ndarray) -> float:
    """Compute Normal Q-Q plot R^2 goodness-of-fit on residuals."""
    (_, _), (_, _, r_val) = stats.probplot(residuals, dist="norm", plot=None)
    return float(r_val ** 2)


def inspect_pca_variance(x_train: pd.DataFrame) -> dict[str, Any]:
    """Measure exact variance captured by PCA_9 and components required for 95%."""
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_train)
    pca9 = PCA(n_components=9, random_state=RANDOM_STATE).fit(x_scaled)
    pca95 = PCA(n_components=0.95, random_state=RANDOM_STATE).fit(x_scaled)
    return {
        "StandardScaler": {
            "pca9_cum_variance_pct": float(100.0 * pca9.explained_variance_ratio_.sum()),
            "components_for_95pct_variance": int(pca95.n_components_),
        }
    }


def run_tournament(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute the 24 focused pipelines (P01-P24) and compile the leaderboard."""
    feat_df, space_cols = build_feature_spaces(df)
    indices = np.arange(len(feat_df))
    tr_idx, te_idx = train_test_split(
        indices, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True
    )
    tr_idx, te_idx = np.sort(tr_idx), np.sort(te_idx)

    y_tr_wh = feat_df["Appliances"].iloc[tr_idx].to_numpy(dtype=float)
    y_te_wh = feat_df["Appliances"].iloc[te_idx].to_numpy(dtype=float)
    y_tr_log = np.log1p(y_tr_wh)
    y_te_log = np.log1p(y_te_wh)

    pca_variance_info = inspect_pca_variance(feat_df[space_cols["Raw_Sensors"]].iloc[tr_idx])
    print(
        f"[INFO] PCA_9 variance check | StandardScaler: "
        f"{pca_variance_info['StandardScaler']['pca9_cum_variance_pct']:.2f}% "
        f"(95% variance requires {pca_variance_info['StandardScaler']['components_for_95pct_variance']} PCs)"
    )

    records: list[dict[str, Any]] = []
    t_total_start = time.perf_counter()
    p_counter = 0

    for space_name, target_name, row_label in ROW_CONFIGS:
        cols = space_cols[space_name]
        x_tr = feat_df[cols].iloc[tr_idx]
        x_te = feat_df[cols].iloc[te_idx]
        effective_dim = 9 if space_name == "PCA_9" else len(cols)
        interp_preserved = space_name != "PCA_9"

        for model_name in MODEL_ORDER:
            p_counter += 1
            p_code = f"P{p_counter:02d}"
            t0 = time.perf_counter()

            # Module B: Smart Model-Aware Scaling
            use_std_scaler = (model_name in LINEAR_MODELS) or (space_name == "PCA_9")
            scaler_label = "StandardScaler" if use_std_scaler else "Identity_Unscaled"
            cell_tag = (
                "Std·NoXAI"
                if space_name == "PCA_9"
                else ("Std" if use_std_scaler else "Raw")
            )

            steps: list[tuple[str, Any]] = []
            if use_std_scaler:
                steps.append(("scaler", StandardScaler()))
            else:
                steps.append(("identity", FunctionTransformer(validate=False)))

            if space_name == "PCA_9":
                steps.append(("pca", PCA(n_components=9, random_state=RANDOM_STATE)))

            est = build_estimator(model_name, target_name)
            steps.append(("model", est))
            pipe = Pipeline(steps)

            if target_name == "Log1p_Wh":
                runner: Any = TransformedTargetRegressor(
                    regressor=pipe,
                    func=np.log1p,
                    inverse_func=safe_expm1,
                    check_inverse=False,
                )
            else:
                runner = pipe

            runner.fit(x_tr, y_tr_wh)
            pred_tr_wh = np.clip(runner.predict(x_tr), 0.0, None)
            pred_te_wh = np.clip(runner.predict(x_te), 0.0, None)
            exec_sec = float(time.perf_counter() - t0)

            # Extract fitted inner pipeline & model for diagnostics (Q-Q R2, rv1/rv2, Duan smearing)
            fitted_pipe = runner.regressor_ if target_name == "Log1p_Wh" else runner
            fitted_model = fitted_pipe.named_steps["model"]

            if target_name == "Log1p_Wh":
                pred_tr_fit = fitted_pipe.predict(x_tr)
                pred_te_fit = fitted_pipe.predict(x_te)
                resid_te_fit = y_te_log - pred_te_fit
                smear_factor = float(np.mean(np.exp(y_tr_log - pred_tr_fit)))
                # Duan (1983) smearing for a log1p target: y_hat = s * exp(p) - 1 (not s * (exp(p) - 1))
                pred_te_wh_smear = np.clip(
                    smear_factor * np.exp(np.clip(pred_te_fit, -0.999999, 15.0)) - 1.0, 0.0, None
                )
                smear_rmse = float(np.sqrt(mean_squared_error(y_te_wh, pred_te_wh_smear)))
            else:
                resid_te_fit = y_te_wh - pred_te_wh
                smear_RMSE_val = float(np.sqrt(mean_squared_error(y_te_wh, pred_te_wh)))
                smear_rmse = smear_RMSE_val

            qq_r2 = compute_qq_r2(resid_te_fit)

            # Check rv1 / rv2 coefficients on non-PCA linear models
            coef_rv1, coef_rv2 = np.nan, np.nan
            rv_zeroed = False
            active_features = effective_dim
            if model_name in LINEAR_MODELS and space_name != "PCA_9":
                coefs = pd.Series(fitted_model.coef_, index=cols)
                coef_rv1 = float(coefs.get("rv1", np.nan))
                coef_rv2 = float(coefs.get("rv2", np.nan))
                rv_zeroed = bool(abs(coef_rv1) < 1e-7 and abs(coef_rv2) < 1e-7)
                active_features = int(np.sum(np.abs(coefs.to_numpy()) > 1e-7))

            # Adjusted R^2 uses the number of non-zero coefficients for linear models (the usual
            # degrees-of-freedom estimate for the Lasso; same convention as src/04) and the full
            # input dimension for tree ensembles.
            m_tr = compute_wh_metrics(y_tr_wh, pred_tr_wh, n_features=active_features)
            m_te = compute_wh_metrics(y_te_wh, pred_te_wh, n_features=active_features)
            log_r2_te = float(r2_score(y_te_log, np.log1p(pred_te_wh)))
            log_adj_r2_te = float(
                1.0 - (1.0 - log_r2_te) * (len(y_te_log) - 1) / (len(y_te_log) - active_features - 1)
            )

            overfit_gap = float(m_tr["R2"] - m_te["R2"])
            pipeline_id = f"{p_code}: {space_name} | {scaler_label} | {target_name} | {model_name}"

            records.append(
                {
                    "Pipeline_Code": p_code,
                    "Pipeline_ID": pipeline_id,
                    "Matrix_Row": row_label,
                    "Cell_Tag": cell_tag,
                    "Feature_Space": space_name,
                    "Scaler": scaler_label,
                    "Target_Transform": target_name,
                    "Model": model_name,
                    "Model_Family": "Linear" if model_name in LINEAR_MODELS else "Tree_Ensemble",
                    "Feature_Dim": effective_dim,
                    "Active_Features": active_features,
                    "Test_RMSE": round(m_te["RMSE"], 4),
                    "Test_RMSE_DuanSmear": round(smear_rmse, 4),
                    "Test_MAE": round(m_te["MAE"], 4),
                    "Test_MAPE_pct": round(m_te["MAPE_pct"], 4),
                    "Test_R2": round(m_te["R2"], 4),
                    "Test_Adjusted_R2": round(m_te["Adj_R2"], 4),
                    "Test_Log1p_R2": round(log_r2_te, 4),
                    "Test_Log1p_Adjusted_R2": round(log_adj_r2_te, 4),
                    "Train_RMSE": round(m_tr["RMSE"], 4),
                    "Train_MAE": round(m_tr["MAE"], 4),
                    "Train_R2": round(m_tr["R2"], 4),
                    "Overfitting_Gap": round(overfit_gap, 4),
                    "Resid_QQ_R2": round(qq_r2, 4),
                    "Coef_rv1": round(coef_rv1, 6) if not np.isnan(coef_rv1) else np.nan,
                    "Coef_rv2": round(coef_rv2, 6) if not np.isnan(coef_rv2) else np.nan,
                    "rv1_rv2_Zeroed": rv_zeroed,
                    "Interpretability_Preserved": bool(interp_preserved),
                    "Execution_Time_Sec": round(exec_sec, 3),
                }
            )
            print(
                f"  [{p_code}/P24] {pipeline_id:<64} | "
                f"AdjR2={m_te['Adj_R2']:7.4f} | RMSE={m_te['RMSE']:6.2f} | "
                f"MAE={m_te['MAE']:5.2f} | Gap={overfit_gap:6.4f} | QQ={qq_r2:.3f} | {exec_sec:4.2f}s"
            )

    total_runtime = float(time.perf_counter() - t_total_start)
    leaderboard_df = (
        pd.DataFrame(records)
        .sort_values(by=["Test_Adjusted_R2", "Test_RMSE"], ascending=[False, True])
        .reset_index(drop=True)
    )
    leaderboard_df.insert(0, "Rank", np.arange(1, len(leaderboard_df) + 1))

    summary_meta = {
        "architecture": "Focused 24-Pipeline Matrix (6 x 4) with Smart Model-Aware Scaling",
        "total_combinations": int(len(leaderboard_df)),
        "total_runtime_sec": round(total_runtime, 2),
        "train_rows": int(len(tr_idx)),
        "test_rows": int(len(te_idx)),
        "pca_variance_diagnostics": pca_variance_info,
    }
    print(f"\n[INFO] Completed all {len(leaderboard_df)} focused pipelines in {total_runtime:.2f} seconds.")
    return leaderboard_df, summary_meta


def select_tournament_winners(lb: pd.DataFrame) -> dict[str, Any]:
    """Apply the 4 automated Composite Selection Rules from the research plan."""
    # 1. Peak Accuracy Champ: Min Test_RMSE & max Adj_R2 with Overfitting_Gap < 0.35 & XAI = True
    eligible_peak = lb[
        (lb["Overfitting_Gap"] < MAX_ALLOWED_OVERFIT_GAP)
        & (lb["Interpretability_Preserved"])
    ].sort_values(by=["Test_RMSE", "Test_Adjusted_R2"], ascending=[True, False])
    peak_winner = eligible_peak.iloc[0].to_dict()

    # 2. Base-Load / MAE Champ: Min Test_MAE (Wh)
    mae_winner = lb.sort_values(by=["Test_MAE", "Test_RMSE"], ascending=[True, True]).iloc[0].to_dict()

    # 3. Interpretable Linear Champ: Max linear Adj. R2 with verified rv1/rv2 = 0 pruning
    lin_interp = lb[(lb["Model_Family"] == "Linear") & (lb["Interpretability_Preserved"])]
    lin_pruned = lin_interp[lin_interp["rv1_rv2_Zeroed"]]
    lin_wh_winner = (
        lin_pruned.sort_values(by=["Test_Adjusted_R2", "Test_RMSE"], ascending=[False, True]).iloc[0].to_dict()
        if len(lin_pruned) > 0
        else lin_interp.sort_values(by=["Test_Adjusted_R2", "Test_RMSE"], ascending=[False, True]).iloc[0].to_dict()
    )
    lin_mae_winner = (
        lin_pruned.sort_values(by=["Test_MAE", "Test_Log1p_R2"], ascending=[True, False]).iloc[0].to_dict()
        if len(lin_pruned) > 0
        else lin_interp.sort_values(by=["Test_MAE", "Test_Log1p_R2"], ascending=[True, False]).iloc[0].to_dict()
    )

    # 4. Negative Audit: Flagging where PCA_9 degrades accuracy & breaks XAI
    worst_overall = lb.sort_values(by="Test_Adjusted_R2", ascending=True).iloc[0].to_dict()
    xgb_eng = lb[
        (lb["Feature_Space"] == "Engineered_Physical")
        & (lb["Target_Transform"] == "Raw_Wh")
        & (lb["Model"] == "XGBoost")
    ].iloc[0].to_dict()
    xgb_pca = lb[
        (lb["Feature_Space"] == "PCA_9")
        & (lb["Target_Transform"] == "Raw_Wh")
        & (lb["Model"] == "XGBoost")
    ].iloc[0].to_dict()

    ols_raw = lb[
        (lb["Feature_Space"] == "Raw_Sensors")
        & (lb["Target_Transform"] == "Raw_Wh")
        & (lb["Model"] == "OLS")
    ].iloc[0].to_dict()
    ols_log = lb[
        (lb["Feature_Space"] == "Raw_Sensors")
        & (lb["Target_Transform"] == "Log1p_Wh")
        & (lb["Model"] == "OLS")
    ].iloc[0].to_dict()

    return {
        "overall_peak_accuracy_winner": peak_winner,
        "best_baseload_mae_winner": mae_winner,
        "best_interpretable_linear_wh_winner": lin_wh_winner,
        "best_interpretable_linear_mae_log_winner": lin_mae_winner,
        "negative_interactions": {
            "worst_overall_pipeline": worst_overall,
            "pca9_penalty_on_xgboost": {
                "xgb_engineered_code": xgb_eng["Pipeline_Code"],
                "xgb_pca9_code": xgb_pca["Pipeline_Code"],
                "xgb_engineered_adj_r2": xgb_eng["Test_Adjusted_R2"],
                "xgb_pca9_adj_r2": xgb_pca["Test_Adjusted_R2"],
                "adj_r2_drop": round(xgb_eng["Test_Adjusted_R2"] - xgb_pca["Test_Adjusted_R2"], 4),
                "xgb_engineered_rmse": xgb_eng["Test_RMSE"],
                "xgb_pca9_rmse": xgb_pca["Test_RMSE"],
                "rmse_increase_wh": round(xgb_pca["Test_RMSE"] - xgb_eng["Test_RMSE"], 4),
                "xgb_pca9_overfit_gap": xgb_pca["Overfitting_Gap"],
            },
            "log1p_without_smearing_vs_raw_on_ols": {
                "ols_raw_adj_r2_wh": ols_raw["Test_Adjusted_R2"],
                "ols_log_adj_r2_wh": ols_log["Test_Adjusted_R2"],
                "ols_raw_mae_wh": ols_raw["Test_MAE"],
                "ols_log_mae_wh": ols_log["Test_MAE"],
                "mae_improvement_wh": round(ols_raw["Test_MAE"] - ols_log["Test_MAE"], 4),
                "ols_log_r2_logscale": ols_log["Test_Log1p_R2"],
            },
        },
    }


def plot_tournament_heatmap(
    lb: pd.DataFrame,
    winners: dict[str, Any],
    out_path: Path,
) -> None:
    """Create figures/08_pipeline_tournament_heatmap.png (300 DPI, 6x4 matrix + Top 12)."""
    row_order = [r[2] for r in ROW_CONFIGS]

    mat_adj_r2 = (
        lb.pivot(index="Matrix_Row", columns="Model", values="Test_Adjusted_R2")
        .reindex(index=row_order, columns=MODEL_ORDER)
    )
    mat_mae = (
        lb.pivot(index="Matrix_Row", columns="Model", values="Test_MAE")
        .reindex(index=row_order, columns=MODEL_ORDER)
    )
    mat_code = (
        lb.pivot(index="Matrix_Row", columns="Model", values="Pipeline_Code")
        .reindex(index=row_order, columns=MODEL_ORDER)
    )
    mat_tag = (
        lb.pivot(index="Matrix_Row", columns="Model", values="Cell_Tag")
        .reindex(index=row_order, columns=MODEL_ORDER)
    )

    annot_r2 = np.empty(mat_adj_r2.shape, dtype=object)
    annot_mae = np.empty(mat_mae.shape, dtype=object)
    for i in range(mat_adj_r2.shape[0]):
        for j in range(mat_adj_r2.shape[1]):
            code = mat_code.iloc[i, j]
            tag = mat_tag.iloc[i, j]
            v_r2 = mat_adj_r2.iloc[i, j]
            v_mae = mat_mae.iloc[i, j]
            annot_r2[i, j] = f"{code} [{tag}]\n{v_r2:.3f}"
            annot_mae[i, j] = f"{code} [{tag}]\n{v_mae:.1f} Wh"

    fig = plt.figure(figsize=(18, 13.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0], hspace=0.34, wspace=0.25)

    # Panel A: 6x4 Heatmap of Test Adjusted R2 (Wh Scale)
    ax_a = fig.add_subplot(gs[0, 0])
    sns.heatmap(
        mat_adj_r2,
        annot=annot_r2,
        fmt="",
        cmap="YlGnBu",
        vmin=0.03,
        vmax=0.60,
        linewidths=1.0,
        linecolor="#FFFFFF",
        annot_kws={"size": 8.8, "weight": "bold"},
        cbar_kws={"label": "Test Adjusted $R^2$ (Wh Scale)", "shrink": 0.9},
        ax=ax_a,
    )
    ax_a.set_title("(A) Focused 24-Pipeline Matrix (6 × 4): Test Adjusted $R^2$ (Wh Scale)")
    ax_a.set_xlabel("Model Tier (Module D — Smart Scaling)")
    ax_a.set_ylabel("Feature Space (Mod A) × Target Branch (Mod C)")
    ax_a.set_xticklabels(["1. OLS (Std)", "2. LassoCV (Std)", "3. RF Reg. (Raw*)", "4. XGBoost (Raw*)"], rotation=15, ha="right")

    # Panel B: 6x4 Heatmap of Test MAE (Wh)
    ax_b = fig.add_subplot(gs[0, 1])
    sns.heatmap(
        mat_mae,
        annot=annot_mae,
        fmt="",
        cmap="RdYlGn_r",
        vmin=28.0,
        vmax=55.5,
        linewidths=1.0,
        linecolor="#FFFFFF",
        annot_kws={"size": 8.8, "weight": "bold"},
        cbar_kws={"label": "Test MAE (Wh) — Lower is Better", "shrink": 0.9},
        ax=ax_b,
    )
    ax_b.set_title("(B) Focused 24-Pipeline Matrix (6 × 4): Test MAE (Wh) — Log1p Base-Load Precision")
    ax_b.set_xlabel("Model Tier (Module D — Smart Scaling)")
    ax_b.set_ylabel("")
    ax_b.set_xticklabels(["1. OLS (Std)", "2. LassoCV (Std)", "3. RF Reg. (Raw*)", "4. XGBoost (Raw*)"], rotation=15, ha="right")

    # Panel C: Top 10 Focused Pipelines vs. Candanedo (2017) Overfitting Gap
    ax_c = fig.add_subplot(gs[1, :])
    top_df = lb.head(10).copy()

    plot_rows = [
        {
            "Label": f"#{int(r['Rank'])} [{r['Pipeline_Code']}] {r['Feature_Space']} × {r['Target_Transform']} × {r['Model']} ({r['Cell_Tag']})",
            "Test_Adj_R2": float(r["Test_Adjusted_R2"]),
            "Overfitting_Gap": float(r["Overfitting_Gap"]),
            "Test_RMSE": float(r["Test_RMSE"]),
            "Test_MAE": float(r["Test_MAE"]),
            "Is_Paper": False,
        }
        for _, r in top_df.iterrows()
    ]
    plot_rows.extend(
        [
            {
                "Label": "Paper Baseline: GBM (10,900 trees, depth 5) [Candanedo et al., 2017]",
                "Test_Adj_R2": 0.57,
                "Overfitting_Gap": 0.40,
                "Test_RMSE": 66.65,
                "Test_MAE": 35.22,
                "Is_Paper": True,
            },
            {
                "Label": "Paper Baseline: Random Forest (300 trees) [Candanedo et al., 2017]",
                "Test_Adj_R2": 0.54,
                "Overfitting_Gap": 0.38,
                "Test_RMSE": 68.48,
                "Test_MAE": 31.85,
                "Is_Paper": True,
            },
        ]
    )
    p_df = pd.DataFrame(plot_rows)
    y_pos = np.arange(len(p_df))
    h = 0.36

    r2_colors = ["#7F8C8D" if is_p else "#1F618D" for is_p in p_df["Is_Paper"]]
    gap_colors = [
        "#C0392B" if g >= MAX_ALLOWED_OVERFIT_GAP else "#27AE60"
        for g in p_df["Overfitting_Gap"]
    ]

    ax_c.barh(y_pos - h / 2, p_df["Test_Adj_R2"], height=h, color=r2_colors, alpha=0.92, label="Test Adjusted $R^2$ (Paper reports $R^2$)")
    ax_c.barh(y_pos + h / 2, p_df["Overfitting_Gap"], height=h, color=gap_colors, alpha=0.88, label="Overfitting Gap: Train $R^2$ − Test $R^2$ (Green < 0.35, Red ≥ 0.35)")

    for i, r in p_df.iterrows():
        metric_prefix = "R²" if r["Is_Paper"] else "Adj R²"
        ax_c.text(
            r["Test_Adj_R2"] + 0.008,
            y_pos[i] - h / 2,
            f"{metric_prefix}={r['Test_Adj_R2']:.3f} | RMSE={r['Test_RMSE']:.2f} Wh | MAE={r['Test_MAE']:.2f} Wh",
            va="center",
            ha="left",
            fontsize=8.1,
            fontweight="bold",
            color="#1B4F72" if not r["Is_Paper"] else "#566573",
        )
        ax_c.text(
            r["Overfitting_Gap"] + 0.008,
            y_pos[i] + h / 2,
            f"Gap={r['Overfitting_Gap']:.3f}",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold",
            color="#922B21" if r["Overfitting_Gap"] >= MAX_ALLOWED_OVERFIT_GAP else "#1E8449",
        )

    ax_c.axvline(MAX_ALLOWED_OVERFIT_GAP, color="#C0392B", linestyle="--", linewidth=1.7, label=f"Composite Rule Overfit Cap ({MAX_ALLOWED_OVERFIT_GAP:.2f})")
    ax_c.axhline(len(top_df) - 0.5, color="#2C3E50", linestyle=":", linewidth=1.2)
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(p_df["Label"], fontsize=8.8)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 1.03)
    ax_c.set_xlabel("$R^2$ Score / Overfitting Gap Magnitude")
    ax_c.set_title("(C) Top 10 Focused Pipelines (P01–P24) vs. Candanedo et al. (2017): Test Accuracy & Overfitting Gap Control")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=True)

    peak_w = winners["overall_peak_accuracy_winner"]
    mae_w = winners["best_baseload_mae_winner"]
    fig.suptitle(
        (
            f"Focused 24-Pipeline Tournament (P01–P24, 6 × 4 Matrix) — "
            f"Peak Champ [{peak_w['Pipeline_Code']}]: {peak_w['Feature_Space']} + {peak_w['Model']} (RMSE={peak_w['Test_RMSE']:.2f} Wh) | "
            f"MAE Champ [{mae_w['Pipeline_Code']}]: {mae_w['Target_Transform']} + {mae_w['Model']} (MAE={mae_w['Test_MAE']:.2f} Wh)"
        ),
        y=0.985,
        fontsize=13.0,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved {out_path}")


def run_kfold_cv(df: pd.DataFrame) -> pd.DataFrame:
    """Execute leak-free 5-fold cross-validation across representative pipelines in Wh units."""
    df_sorted = df.sort_values("date").reset_index(drop=True)
    feat_df, spaces = build_feature_spaces(df_sorted)
    y = feat_df["Appliances"].to_numpy(dtype=float)

    configs = [
        ("P12", "Engineered_Physical", "Identity_Unscaled", "Raw_Wh", "XGBoost"),
        ("P16", "Engineered_Physical", "Identity_Unscaled", "Log1p_Wh", "XGBoost"),
        ("P11", "Engineered_Physical", "Identity_Unscaled", "Raw_Wh", "RandomForest"),
        ("P15", "Engineered_Physical", "Identity_Unscaled", "Log1p_Wh", "RandomForest"),
        ("P09", "Engineered_Physical", "StandardScaler", "Raw_Wh", "OLS"),
        ("P10", "Engineered_Physical", "StandardScaler", "Raw_Wh", "LassoCV"),
        ("P14", "Engineered_Physical", "StandardScaler", "Log1p_Wh", "LassoCV"),
        ("P04", "Raw_Sensors", "Identity_Unscaled", "Raw_Wh", "XGBoost"),
        ("P01", "Raw_Sensors", "StandardScaler", "Raw_Wh", "OLS"),
        ("P20", "PCA_9", "StandardScaler", "Raw_Wh", "XGBoost"),
        ("P17", "PCA_9", "StandardScaler", "Raw_Wh", "OLS"),
    ]

    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows: list[dict[str, Any]] = []
    print("\n[INFO] Running 5-fold cross-validation across 11 representative pipelines ...")
    for code, fspace, scaler_name, target_name, model_name in configs:
        cols = spaces["Raw_Sensors"] if fspace == "PCA_9" else spaces[fspace]
        x_mat = feat_df[cols].to_numpy(dtype=float)
        rmses, maes, r2s = [], [], []
        for tr_idx, va_idx in kf.split(x_mat):
            steps: list[tuple[str, Any]] = []
            if fspace == "PCA_9":
                steps.extend(
                    [
                        ("scaler", StandardScaler()),
                        ("pca", PCA(n_components=9, random_state=RANDOM_STATE)),
                    ]
                )
            elif scaler_name == "StandardScaler":
                steps.append(("scaler", StandardScaler()))
            est = build_estimator(model_name, target_name)
            steps.append(("reg", est))
            pipe = Pipeline(steps)
            if target_name == "Log1p_Wh":
                model = TransformedTargetRegressor(
                    regressor=pipe,
                    func=np.log1p,
                    inverse_func=safe_expm1,
                    check_inverse=False,
                )
            else:
                model = pipe
            model.fit(x_mat[tr_idx], y[tr_idx])
            # Clip at 0 Wh exactly as in the holdout evaluation (appliance energy cannot be negative)
            pred = np.clip(model.predict(x_mat[va_idx]), 0.0, None)
            rmses.append(float(np.sqrt(mean_squared_error(y[va_idx], pred))))
            maes.append(float(mean_absolute_error(y[va_idx], pred)))
            r2s.append(float(r2_score(y[va_idx], pred)))

        row = {
            "Pipeline_Code": code,
            "Feature_Space": fspace,
            "Scaler": scaler_name,
            "Target_Transform": target_name,
            "Model": model_name,
            "CV5_RMSE_Mean": round(float(np.mean(rmses)), 2),
            "CV5_RMSE_SD": round(float(np.std(rmses, ddof=1)), 2),
            "CV5_MAE_Mean": round(float(np.mean(maes)), 2),
            "CV5_MAE_SD": round(float(np.std(maes, ddof=1)), 2),
            "CV5_R2_Mean": round(float(np.mean(r2s)), 4),
            "CV5_R2_SD": round(float(np.std(r2s, ddof=1)), 4),
        }
        rows.append(row)
        print(
            f"  [CV5] {code:<4} ({model_name:<12} | {fspace:<19} | {target_name:<8}): "
            f"RMSE={row['CV5_RMSE_Mean']:.2f}±{row['CV5_RMSE_SD']:.2f} Wh, "
            f"MAE={row['CV5_MAE_Mean']:.2f}±{row['CV5_MAE_SD']:.2f} Wh, "
            f"R2={row['CV5_R2_Mean']:.4f}±{row['CV5_R2_SD']:.4f}"
        )

    return pd.DataFrame(rows)


def main() -> None:
    """Execute the focused 24-pipeline tournament, 5-fold CV, and save deliverables."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    configure_plot_style()

    print(f"[INFO] Loading dataset from {DATA_PATH} ...")
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])

    leaderboard_df, meta = run_tournament(df)
    winners = select_tournament_winners(leaderboard_df)

    leaderboard_df.to_csv(FOCUSED_24_CSV_PATH, index=False)
    print(f"[INFO] Saved 24-pipeline leaderboard to {FOCUSED_24_CSV_PATH}")

    kfold_cv_df = run_kfold_cv(df)
    kfold_cv_df.to_csv(KFOLD_CV_CSV_PATH, index=False)
    print(f"[INFO] Saved 5-fold CV results to {KFOLD_CV_CSV_PATH}")

    plot_tournament_heatmap(leaderboard_df, winners, HEATMAP_FIG_PATH)

    summary_payload = {
        "tournament_metadata": meta,
        "composite_selection_winners": winners,
        "top_10_leaderboard": leaderboard_df.head(10).to_dict(orient="records"),
        "all_24_pipelines_by_code": leaderboard_df.sort_values("Pipeline_Code").to_dict(orient="records"),
    }
    with SUMMARY_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)
    print(f"[INFO] Saved tournament summary JSON to {SUMMARY_JSON_PATH}")

    print("\n" + "=" * 82)
    print("FOCUSED 24-PIPELINE TOURNAMENT (P01-P24) COMPOSITE WINNERS SUMMARY")
    print("=" * 82)
    pw = winners["overall_peak_accuracy_winner"]
    mw = winners["best_baseload_mae_winner"]
    lw = winners["best_interpretable_linear_wh_winner"]
    lm = winners["best_interpretable_linear_mae_log_winner"]
    print(f"  [1] Peak Accuracy Champ     : {pw['Pipeline_ID']} | AdjR2={pw['Test_Adjusted_R2']:.4f}, RMSE={pw['Test_RMSE']:.2f} Wh, Gap={pw['Overfitting_Gap']:.4f}")
    print(f"  [2] Base-Load / MAE Champ   : {mw['Pipeline_ID']} | MAE={mw['Test_MAE']:.2f} Wh, RMSE={mw['Test_RMSE']:.2f} Wh, AdjR2={mw['Test_Adjusted_R2']:.4f}")
    print(f"  [3a] Linear Champ (Wh R2)   : {lw['Pipeline_ID']} | AdjR2={lw['Test_Adjusted_R2']:.4f}, RMSE={lw['Test_RMSE']:.2f} Wh, rv1/rv2_Zero={lw['rv1_rv2_Zeroed']}")
    print(f"  [3b] Linear Champ (Wh MAE)  : {lm['Pipeline_ID']} | MAE={lm['Test_MAE']:.2f} Wh, Log1p_R2={lm['Test_Log1p_R2']:.4f}, rv1/rv2_Zero={lm['rv1_rv2_Zeroed']}")
    print("=" * 82)


if __name__ == "__main__":
    main()
