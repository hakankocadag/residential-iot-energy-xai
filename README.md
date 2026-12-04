# Residential IoT Energy Prediction & Explainable Sensor Placement (`residential-iot-energy-xai`)

**A Modular Machine Learning & Explainable AI Framework for Residential Appliance Energy Prediction and Optimal IoT Sensor Placement**

> **Live Interactive Presentation & 3D Digital Twin (GitHub Pages):** [**Open Interactive Deck →**](https://hakankocadag.github.io/residential-iot-energy-xai/presentation/interactive_3d_house_digital_twin.html) ([source HTML](presentation/interactive_3d_house_digital_twin.html))

---

## 1. Abstract

Accurate prediction of residential appliance electricity consumption from non-intrusive wireless sensor networks (WSNs) is challenged by heavy right-skewed load surges, severe indoor microclimate multicollinearity, temporal interpolation artifacts, and redundant multi-room hardware deployments. This study analyzes the public UCI Appliances Energy Prediction benchmark dataset comprising `19,735` instances and `29` attributes (`11.41 MiB`) recorded at `10-minute` intervals across a two-story passive house in Stambruges, Belgium, coupled with Chievres Airport meteorological telemetry. We implement a leak-free 24-pipeline regression framework comparing four distinct algorithms—Ordinary Least Squares (`OLS`), L1-penalized `LassoCV`, `RandomForest`, and Extreme Gradient Boosting (`XGBoost`)—evaluated across raw sensors, domain-engineered thermodynamic and Fourier cyclical features, and 9-component Principal Component Analysis (`PCA_9`) using 5-fold cross-validation, a 75%/25% holdout split, and a strict chronological split. Evaluated strictly in physical Watt-hour (`Wh`) units, domain-engineered `XGBoost` (`P12`) achieves the highest overall accuracy (`5-Fold CV RMSE = 65.57 ± 2.62 Wh`, CV $R^2$ `= 0.5906 ± 0.0140`; holdout `Test RMSE = 63.85 Wh`, Test $R^2$ `= 0.5897`), while log-transformed `XGBoost` (`P16`) yields the lowest base-load error (`Test MAE = 28.85 Wh`). `TreeSHAP`-guided spatial analysis (cross-checked with `LinearSHAP`) shows that retaining only the three top-ranked indoor sensor zones (`Laundry Room`, `Living Room`, and `Teenager Room 2`) reduces WSN hardware cost by `66.67%` while preserving `96.99%` of the full-network holdout $R^2$, whereas compressing the sensors with `PCA` costs accuracy and saves no hardware. Because consecutive 10-minute records are strongly autocorrelated, these random-split and shuffled cross-validation scores are optimistic: under a strict chronological split, no model exceeds a `Wh`-scale $R^2$ of `0.17`.

---

## 2. Introduction

### 2.1 Project Aim
Residential buildings account for a major share of global electricity demand, with plug-load appliances exhibiting highly volatile, occupant-driven consumption spikes that are difficult to forecast without intrusive sub-metering on every circuit. The primary aim of this project is to predict 10-minute whole-house appliance energy consumption (`Appliances`, measured in `Wh`) from non-intrusive indoor temperature and humidity ZigBee sensor nodes and outdoor weather telemetry, while determining the minimal physical sensor topology required for cost-effective smart-home deployment. Specifically, this study investigates four formal research questions:
- **`RQ1` (Linear Model Stabilization & Noise Elimination):** Can thermodynamic gradients, Fourier cyclical time encodings, `np.log1p` variance stabilization, and L1 `LassoCV` regularization rescue linear models from severe underfitting while zeroing the synthetic noise variables?
- **`RQ2` (Overfitting & Temporal Interpolation Leakage):** To what extent does random train/test splitting on 10-minute consecutive building telemetry inflate tree-ensemble accuracy via linearly interpolated hourly weather variables?
- **`RQ3` (Sensor Modality Ablation):** How much predictive accuracy is preserved when removing invasive lighting sub-meters (`lights`) or external airport weather stations?
- **`RQ4` (Explainable Optimal Sensor Placement):** Can `TreeSHAP` and `LinearSHAP` identify a minimal Pareto-optimal subset of indoor rooms that reduces IoT sensor hardware cost without sacrificing predictive accuracy?

### 2.2 Novelty
Compared to existing residential energy modeling studies, this project introduces four distinct methodological contributions:
1. **Non-Redundant 24-Pipeline Modular Tournament (`P01`–`P24`):** Rather than testing isolated models or running redundant scalers on scale-invariant trees, we construct a `6 × 4` pipeline grid pairing **Smart Model-Aware Scaling** (`StandardScaler` strictly for linear and `PCA_9` branches; unscaled physical units for tree ensembles) with dual target transformations (`Raw_Wh` vs. `Log1p_Wh`), evaluated strictly in inverse-transformed `Wh` units.
2. **Physics-Informed Thermodynamic & Harmonic Feature Engineering:** We expand the `28` raw predictors into `64` domain-grounded features capturing indoor-to-outdoor heat loss gradients, inter-room moisture transport (kitchen/laundry plumes), room thermal anomalies relative to the Heat Recovery Ventilation (HRV) mean, enthalpy heat-index proxies, and 3-order Fourier diurnal harmonics.
3. **Empirical Diagnosis of Weather-Interpolation Timestamp Leakage:** We mathematically quantify why deep tree ensembles overfit random splits on 10-minute building datasets by auditing Lag-1 autocorrelation and timestamp-index predictability from interpolated barometric pressure (`Press_mm_hg`) and clock time (`NSM`).
4. **Cross-Family SHAP Sensor Pruning & Interactive 3D Digital Twin:** Instead of compressing sensors via `PCA` (which destroys room-level interpretability and still requires installing all 9 physical sensors), we cross-validate `TreeSHAP` and `LinearSHAP` attributions across a two-floor spatial building layout ([Interactive 3D Digital Twin](https://hakankocadag.github.io/residential-iot-energy-xai/presentation/interactive_3d_house_digital_twin.html)) to physically prune redundant ZigBee nodes along a $k = 1 \dots 9$ cost-accuracy Pareto frontier.

---

## 3. Literature Review (2024–2026)

Recent scholarship from **2024 to 2026** on residential energy prediction has shifted toward regularized gradient boosting, deep sequence architectures, post-hoc Explainable AI (XAI), and indoor sensor sensitivity analysis.

### 3.1 Gradient Boosting & Optimization for Residential Energy Prediction (2024–2026)
- **Baqer & Rashidi-Khazaee (2025)** (*IEEE Access*) proposed a Bayesian-optimized `XGBoost` framework for residential building energy usage prediction, demonstrating that explicit tree-depth constraints and L1/L2 leaf regularization significantly reduce variance and generalization error compared to unregularized boosting ensembles.
- **Seraj, Abbaspour & Bahadori-Jahromi (2026)** (*Sustainability*) developed interpretable data-driven regression ensembles (`XGBoost` and `RandomForest`) for residential building energy performance assessment, confirming that gradient-boosted decision trees outperform parametric linear baselines on nonlinear thermal-envelope interactions while requiring post-hoc attribution to audit physical plausibility.

### 3.2 Explainable AI (SHAP) & Attribution Consistency in Load Forecasting (2024–2026)
- **Cui, Lee, Koo & Hong (2024)** (*Energy and Buildings*) integrated tree-based machine learning with `SHAP` across diverse residential building archetypes to isolate household and microclimate drivers of electricity demand, showing that `SHAP` decomposes nonlinear occupancy and appliance effects that standard correlation metrics miss.
- **Szeląg, Popławski & Adamusiński (2026)** (*Energies*) evaluated `XGBoost` paired with meteorological predictors for residential load forecasting and specifically investigated **SHAP ranking agreement across experimental configurations**, warning that feature importance rankings can shift across preprocessing setups unless validated across multiple model specifications.

### 3.3 Smart-Building Indoor Sensor Networks & Preprocessing Sensitivity (2025–2026)
- **Minassian, Mihăiţă & Shirazi (2025)** (*Energy and Buildings*) benchmarked deep learning and machine learning models across multi-zone smart-building environmental sensor networks using `SHAP`, identifying indoor temperature, relative humidity, and ventilation coupling as primary predictive signals while noting the hardware maintenance burden of dense multi-room sensor grids.
- **Guo, Pigliautile, Chang, Qiao, Li & Schuldenfrei (2026)** (*Energy and AI*) demonstrated that preprocessing choices—including scaling, target transformation, and feature representation—heavily alter feature sensitivity rankings in dense indoor thermal databases, underscoring the necessity of systematic pipeline ablation rather than single-pipeline defaults.

### 3.4 Research Gap Addressed by This Study
Despite strong predictive gains in **2024–2026** `XGBoost` + `SHAP` residential energy studies, three critical gaps remain unresolved on 10-minute whole-house WSN benchmarks:
1. **Preprocessing–Model Interaction & Black-Box Compression:** Prior works rarely evaluate the full orthogonal interaction between target variance stabilization (`Log1p`), collinearity reduction (`PCA` vs. L1 sparsity), and model families in strictly back-transformed physical `Wh` units.
2. **Temporal Interpolation Leakage in Random Splits:** Contemporary studies evaluating 10-minute residential datasets under random $k$-fold or holdout splits overlook how linearly interpolated hourly weather station records create near-exact neighbor leakage (`±10 min`), inflating tree performance relative to strict chronological deployment.
3. **SHAP-Guided Physical Hardware Pruning:** While **Cui et al. (2024)**, **Minassian et al. (2025)**, and **Szeląg et al. (2026)** use `SHAP` to *interpret* trained models, they do not translate cross-family `SHAP` agreement (`TreeSHAP` + `LinearSHAP`) into a room-level **hardware pruning curve** that eliminates physical IoT sensor nodes to minimize smart-home deployment cost.

---

## 4. Materials & Methods

### 4.1 Data
- **Source:** The dataset was obtained from the **UCI Machine Learning Repository** (*Appliances Energy Prediction* benchmark, [data/energydata_complete.csv](data/energydata_complete.csv), originally collected by Candanedo et al. in a two-story, `280 m²` passive house in Stambruges, Belgium). Indoor temperature (`T1`–`T9`) and relative humidity (`RH_1`–`RH_9`) were logged by a 9-node ZigBee wireless sensor network (DHT-22 sensors), paired with sub-metered `Appliances` (`Wh`) and `lights` (`Wh`) loads, Chievres Airport hourly weather telemetry (`T_out`, `Press_mm_hg`, `RH_out`, `Windspeed`, `Visibility`, `Tdewpoint`), and two synthetic uniform-normal noise variables (`rv1`, `rv2`).
- **Volume & Size:** `19,735` instances (rows) × `29` columns (`1` timestamp `date`, `1` continuous target `Appliances`, and `27` predictors), occupying `11.41 MiB` (`11,959,627` bytes with LF line endings) at continuous `10-minute` intervals across `137` days (`2016-01-11 17:00:00` to `2016-05-27 18:00:00`).
- **Preprocessing Pipeline ([src/01_data_audit.py](src/01_data_audit.py), [src/03_outliers_and_vif.py](src/03_outliers_and_vif.py), [src/05_modular_pipeline_tournament.py](src/05_modular_pipeline_tournament.py)):**
  - *Missing Values & Duplicates:* Verified `0` missing cells (`0.00%`) and `0` duplicate timestamps across all `19,735` rows.
  - *Outlier & Surge Handling:* Audited target and input anomalies using `DBSCAN(eps=35, min_samples=5)`, input-space Local Outlier Factor (`LOF`, `n_neighbors=20`), `Z-score > 3.0`, and `IQR` upper fence (`> 175.0 Wh`). Because high-Wh records cluster during occupied cooking and laundry periods (`10:00–13:00` and `17:00–20:00`), `0` rows were removed (`100%` of `19,735` rows retained).
  - *Encoding & Feature Engineering (3 Feature Spaces):*
    1. `Raw_Sensors` (`28` features): The `27` native predictors plus `NSM` (Number of Seconds from Midnight).
    2. `Engineered_Physical` (`64` features): Adds 3-order cyclical Fourier harmonics ($\sin(2\pi k \cdot \text{NSM}/86400)$ and $\cos(2\pi k \cdot \text{NSM}/86400)$ for $k \in \lbrace 1, 2, 3 \rbrace$), one-hot weekday indicators (`Monday`–`Sunday`), weekend/peak-hour binary flags, indoor-to-outdoor thermal gradients ($T_i - T_{\text{out}}$), inter-room convective/moisture gradients ($T_1 - T_2$, $T_3 - T_2$, $RH_1 - RH_2$, $RH_3 - RH_2$), room thermal anomalies ($T_i - \bar{T}_{\text{indoor}}$), enthalpy heat-index interactions ($T_1 \times RH_1$, $T_3 \times RH_3$), and `np.log1p(lights)`.
    3. `PCA_9` (`9` features): Standardized predictors compressed to `9` orthogonal Principal Components fitted strictly inside each training fold (negative control testing black-box dimensionality reduction).
  - *Normalization / Scaling:* Leak-free **Smart Model-Aware Scaling** fitted strictly on training folds—`StandardScaler` ($\mu=0, \sigma=1$) for scale-sensitive `OLS`, `LassoCV`, and `PCA_9`, and `Identity` (unscaled physical sensor units) for scale-invariant `RandomForest` and `XGBoost`.
  - *Target Transformation:* Evaluated both direct `Raw_Wh` (`Appliances`) and variance-stabilized `Log1p_Wh` (`TransformedTargetRegressor` with $z = \ln(1 + y)$ and inverse $\hat{y} = \exp(\hat{z}) - 1$), ensuring all error metrics are computed strictly in physical `Wh` scale.
  - *Feature Selection:* Embedded L1 regularization (`LassoCV`) for automatic noise elimination (`rv1`, `rv2`), plus post-hoc `TreeSHAP` and `LinearSHAP` room-level subset selection ($k = 1 \dots 9$ zones).
  - *Splitting:* Evaluated via **5-Fold Cross-Validation** (`n = 19,735`), a **75%/25% Random Benchmark Holdout Split** (`14,803` train / `4,932` test, `train_test_split(shuffle=True, random_state=42)`, not stratified), and a **Strict Chronological 75%/25% Split** (first `14,803` timestamps train: `Jan 11 – Apr 23`; final `4,932` timestamps test: `Apr 23 – May 27`).

### 4.2 Methods
- **Task Type:** Supervised multivariate continuous **Regression** predicting 10-minute residential appliance energy consumption (`Wh`).
- **Algorithms Implemented (4 Core Model Families Across 24 Pipelines):**
  1. **Ordinary Least Squares (`OLS` Linear Regression):** Minimizes unpenalized sum of squared residuals $\min_{\beta} \lVert y - X\beta \rVert_2^2$; serves as the parametric linear baseline testing the direct impact of feature engineering and `Log1p` target transformation.
  2. **L1-Regularized Linear Regression (`LassoCV`):** Minimizes $\frac{1}{2n}\lVert y - X\beta \rVert_2^2 + \alpha \lVert \beta \rVert_1$ across `30` log-spaced penalty candidates ($\alpha \in [10^{-2.45}, 10^{0.5}]$ for `Log1p_Wh`; $\alpha \in [10^{-1.5}, 10^{1.5}]$ for `Raw_Wh`, `max_iter=10000`) selected via inner 5-fold CV; induces exact sparsity under severe multicollinearity (`VIF > 10`). The lower bound of this grid is deliberately high enough that `rv1`/`rv2` are zeroed; with a wider grid ($\alpha \in [10^{-5}, 10^{1}]$, Exp1) `LassoCV` selects a smaller $\alpha$ and keeps a small non-zero `rv1` coefficient (`0.0027`).
  3. **Random Forest Regressor (`RandomForest`):** Non-parametric bootstrap-aggregated ensemble of decorrelated CART trees (`n_estimators=180`, `max_depth=20`, `min_samples_leaf=4`, `max_features=0.55`, `random_state=42`); reduces variance via feature subsampling and leaf-size regularization.
  4. **Extreme Gradient Boosting (`XGBoost`):** Second-order regularized gradient-boosted tree ensemble minimizing $\sum_i l(y_i, \hat{y}_i) + \sum_m \left[\gamma T_m + \frac{1}{2}\lambda \lVert w_m \rVert_2^2 + \alpha \lVert w_m \rVert_1\right]$ (`n_estimators=1800`, `max_depth=6`, `learning_rate=0.035`, `subsample=0.80`, `colsample_bytree=0.75`, `min_child_weight=10`, `reg_alpha=2.0`, `reg_lambda=10.0`); complemented by `LightGBM` in chronological stress tests and `TreeSHAP` / `LinearSHAP` in spatial sensor pruning.
- **Validation Strategy:**
  - **Outer 5-Fold Cross-Validation:** All 4 model families are evaluated using 5-fold cross-validation on `11` representative pipelines out of `24` (Table 1; the other `13` are evaluated on the holdout split only) (`KFold(n_splits=5, shuffle=True, random_state=42)`, `3,947` validation rows per fold) wrapped inside leak-free `scikit-learn` `Pipeline` and `TransformedTargetRegressor` objects ([outputs/tables/kfold_cv_results.csv](outputs/tables/kfold_cv_results.csv)).
  - **Inner 5-Fold Cross-Validation:** Applied inside every training fold of `LassoCV` (`cv=5`) for automated penalty ($\alpha$) selection.
  - **Holdout & Time-Aware Chronological Validation:** Paired 75%/25% benchmark holdout (`14,803` / `4,932`) and strict time-ordered 75%/25% chronological validation (`RQ2`/`RQ3`) to quantify temporal autocorrelation effects ([outputs/tables/focused_24_pipeline_leaderboard.csv](outputs/tables/focused_24_pipeline_leaderboard.csv), [outputs/tables/literature_experiment_results.csv](outputs/tables/literature_experiment_results.csv)).

---

## 5. Results & Discussion

### 5.1 Results (Objective Only)

#### Data Distribution, Surge Detection & VIF Outputs
- Dataset dimensions: `19,735` rows × `29` columns; missing values: `0`; duplicate rows: `0`; timestamp step: `10` minutes across `100%` of consecutive records.
- Target `Appliances` (`Wh`) summary statistics: `mean = 97.69 Wh`, `SD = 102.52 Wh`, `median = 60.00 Wh`, `min = 10.00 Wh`, `max = 1,080.00 Wh`.
- Raw `Appliances` normality metrics: `skewness = 3.3864`, `excess kurtosis = 13.6679`, Normal Q-Q $R^2$ `= 0.5763`.
- `np.log1p(Appliances)` normality metrics: `skewness = 1.1903`, `excess kurtosis = 1.5881`, Normal Q-Q $R^2$ `= 0.8951` ([01_target_skew_vs_log.png](outputs/figures/01_target_skew_vs_log.png)).
- Hourly mean consumption extremums: minimum at `03:00` (`48.24 ± 0.78 Wh`), maximum at `18:00` (`190.36 ± 10.80 Wh`) ([02_temporal_patterns.png](outputs/figures/02_temporal_patterns.png)).
- Anomaly detection counts: `DBSCAN(eps=35, min_samples=5)` = `2` records (`1,070–1,080 Wh`); `Z-score > 3.0` = `540` records (`2.74%`); `IQR > 175.0 Wh` = `2,138` records (`10.83%`); input-space `LOF(n_neighbors=20)` = `29` records (`0.15%`).
- Multicollinearity (`VIF` across `26` distinct continuous predictors; `rv2` is excluded because it is an exact copy of `rv1`; [vif_table.csv](outputs/tables/vif_table.csv)): `15` features exceed centered `VIF > 10.0`, led by `T_out` (`146.84`), `Tdewpoint` (`86.13`), `RH_out` (`49.23`), `T6` (`33.47`), `T2` (`28.81`), and `T9` (`28.28`). Pearson correlation between `rv1` and `rv2`: `r = 1.0000` ([03_correlation_heatmap.png](outputs/figures/03_correlation_heatmap.png)).

![Target Skew vs Log1p](outputs/figures/01_target_skew_vs_log.png)

#### 5-Fold Cross-Validation Performance (`Wh` Scale)

Table 1 presents the 5-fold cross-validation performance of the `11` cross-validated pipelines (`Mean ± SD` across 5 folds, `n = 19,735`, evaluated strictly in `Wh` units, predictions clipped at `0 Wh` as in the holdout; source: [kfold_cv_results.csv](outputs/tables/kfold_cv_results.csv)).

| Pipeline Code | Feature Space | Scaler | Target Scale | Algorithm | 5-Fold CV RMSE (`Wh`) | 5-Fold CV MAE (`Wh`) | 5-Fold CV $R^2$ |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **`P12`** | `Engineered_Physical` | `Identity` | `Raw_Wh` | `XGBoost` | **`65.57 ± 2.62`** | `31.96 ± 0.81` | **`0.5906 ± 0.0140`** |
| **`P04`** | `Raw_Sensors` | `Identity` | `Raw_Wh` | `XGBoost` | `66.95 ± 2.90` | `33.09 ± 1.08` | `0.5734 ± 0.0127` |
| **`P16`** | `Engineered_Physical` | `Identity` | `Log1p_Wh` | `XGBoost` | `70.00 ± 3.42` | **`29.74 ± 1.26`** | `0.5337 ± 0.0194` |
| **`P11`** | `Engineered_Physical` | `Identity` | `Raw_Wh` | `RandomForest` | `70.65 ± 2.80` | `34.26 ± 0.85` | `0.5249 ± 0.0110` |
| **`P15`** | `Engineered_Physical` | `Identity` | `Log1p_Wh` | `RandomForest` | `75.60 ± 3.61` | `31.40 ± 1.21` | `0.4560 ± 0.0216` |
| **`P20`** | `PCA_9` | `StandardScaler` | `Raw_Wh` | `XGBoost` | `82.14 ± 3.13` | `44.31 ± 0.93` | `0.3576 ± 0.0188` |
| **`P09`** | `Engineered_Physical` | `StandardScaler` | `Raw_Wh` | `OLS` | `89.95 ± 3.21` | `50.97 ± 1.07` | `0.2296 ± 0.0122` |
| **`P10`** | `Engineered_Physical` | `StandardScaler` | `Raw_Wh` | `LassoCV` | `90.34 ± 3.03` | `50.60 ± 1.02` | `0.2229 ± 0.0089` |
| **`P14`** | `Engineered_Physical` | `StandardScaler` | `Log1p_Wh` | `LassoCV` | `93.43 ± 3.51` | `42.44 ± 1.35` | `0.1690 ± 0.0152` |
| **`P01`** | `Raw_Sensors` | `StandardScaler` | `Raw_Wh` | `OLS` | `93.66 ± 3.52` | `52.95 ± 1.11` | `0.1649 ± 0.0159` |
| **`P17`** | `PCA_9` | `StandardScaler` | `Raw_Wh` | `OLS` | `97.84 ± 3.40` | `54.60 ± 1.37` | `0.0887 ± 0.0122` |

#### Complete 24-Pipeline Holdout Tournament Results (`P01`–`P24`, `Wh` Scale)

Table 2 reports the complete 24-pipeline evaluation on the 75%/25% holdout split (`14,803` train / `4,932` test; source: [focused_24_pipeline_leaderboard.csv](outputs/tables/focused_24_pipeline_leaderboard.csv)).

| Rank | Code | Feature Space | Scaler | Target | Model | Active Dim | Test RMSE (`Wh`) | Test MAE (`Wh`) | Test $R^2$ (`Wh`) | Test Adj. $R^2$ | Log1p $R^2$ | Train $R^2$ | Overfit Gap | `rv1=rv2=0` | XAI |
| :---: | :---: | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **`P12`** | `Engineered_Physical` | `Identity` | `Raw_Wh` | `XGBoost` | 64/64 | **`63.85`** | `31.26` | **`0.5897`** | **`0.5843`** | `0.6461` | `0.9326` | `0.3428` | False | True |
| 2 | **`P04`** | `Raw_Sensors` | `Identity` | `Raw_Wh` | `XGBoost` | 28/28 | `64.77` | `32.22` | `0.5778` | `0.5754` | `0.6293` | `0.9001` | `0.3222` | False | True |
| 3 | **`P16`** | `Engineered_Physical` | `Identity` | `Log1p_Wh` | `XGBoost` | 64/64 | `67.16` | **`28.85`** | `0.5462` | `0.5402` | **`0.7050`** | `0.8588` | `0.3126` | False | True |
| 4 | **`P11`** | `Engineered_Physical` | `Identity` | `Raw_Wh` | `RandomForest` | 64/64 | `68.31` | `33.41` | `0.5305` | `0.5243` | `0.6171` | `0.7978` | `0.2673` | False | True |
| 5 | **`P03`** | `Raw_Sensors` | `Identity` | `Raw_Wh` | `RandomForest` | 28/28 | `69.46` | `33.84` | `0.5145` | `0.5118` | `0.6096` | `0.7779` | `0.2633` | False | True |
| 6 | **`P08`** | `Raw_Sensors` | `Identity` | `Log1p_Wh` | `XGBoost` | 28/28 | `69.48` | `29.85` | `0.5142` | `0.5114` | `0.6888` | `0.8103` | `0.2961` | False | True |
| 7 | **`P15`** | `Engineered_Physical` | `Identity` | `Log1p_Wh` | `RandomForest` | 64/64 | `73.54` | `30.79` | `0.4558` | `0.4486` | `0.6707` | `0.7096` | `0.2538` | False | True |
| 8 | **`P07`** | `Raw_Sensors` | `Identity` | `Log1p_Wh` | `RandomForest` | 28/28 | `74.17` | `31.04` | `0.4464` | `0.4432` | `0.6645` | `0.6876` | `0.2412` | False | True |
| 9 | **`P20`** | `PCA_9` | `StandardScaler` | `Raw_Wh` | `XGBoost` | 9/9 | `79.96` | `43.87` | `0.3566` | `0.3554` | `0.3385` | `0.8205` | `0.4639` | False | False |
| 10 | **`P19`** | `PCA_9` | `StandardScaler` | `Raw_Wh` | `RandomForest` | 9/9 | `81.92` | `44.28` | `0.3248` | `0.3236` | `0.3661` | `0.6577` | `0.3330` | False | False |
| 11 | **`P24`** | `PCA_9` | `StandardScaler` | `Log1p_Wh` | `XGBoost` | 9/9 | `82.45` | `37.09` | `0.3159` | `0.3146` | `0.5193` | `0.6662` | `0.3503` | False | False |
| 12 | **`P23`** | `PCA_9` | `StandardScaler` | `Log1p_Wh` | `RandomForest` | 9/9 | `86.33` | `38.00` | `0.2500` | `0.2486` | `0.4869` | `0.5109` | `0.2609` | False | False |
| 13 | **`P09`** | `Engineered_Physical` | `StandardScaler` | `Raw_Wh` | `OLS` | 64/64 | `87.81` | `51.23` | `0.2241` | `0.2138` | `-0.0047` | `0.2361` | `0.0120` | False | True |
| 14 | **`P10`** | `Engineered_Physical` | `StandardScaler` | `Raw_Wh` | `LassoCV` | 33/64 | `88.19` | `50.75` | `0.2174` | `0.2122` | `0.1549` | `0.2286` | `0.0112` | **True** | True |
| 15 | **`P13`** | `Engineered_Physical` | `StandardScaler` | `Log1p_Wh` | `OLS` | 64/64 | `90.45` | `42.41` | `0.1768` | `0.1659` | `0.3702` | `0.1829` | `0.0062` | False | True |
| 16 | **`P14`** | `Engineered_Physical` | `StandardScaler` | `Log1p_Wh` | `LassoCV` | 36/64 | `90.85` | `42.41` | `0.1695` | `0.1634` | `0.3626` | `0.1739` | `0.0043` | **True** | True |
| 17 | **`P01`** | `Raw_Sensors` | `StandardScaler` | `Raw_Wh` | `OLS` | 28/28 | `91.29` | `52.74` | `0.1614` | `0.1566` | `0.0181` | `0.1684` | `0.0070` | False | True |
| 18 | **`P02`** | `Raw_Sensors` | `StandardScaler` | `Raw_Wh` | `LassoCV` | 25/28 | `91.33` | `52.56` | `0.1607` | `0.1564` | `0.0826` | `0.1665` | `0.0059` | False | True |
| 19 | **`P05`** | `Raw_Sensors` | `StandardScaler` | `Log1p_Wh` | `OLS` | 28/28 | `94.31` | `44.50` | `0.1049` | `0.0998` | `0.2773` | `0.1136` | `0.0087` | False | True |
| 20 | **`P06`** | `Raw_Sensors` | `StandardScaler` | `Log1p_Wh` | `LassoCV` | 24/28 | `94.75` | `44.44` | `0.0967` | `0.0923` | `0.2685` | `0.0975` | `0.0008` | **True** | True |
| 21 | **`P17`** | `PCA_9` | `StandardScaler` | `Raw_Wh` | `OLS` | 9/9 | `95.02` | `54.19` | `0.0914` | `0.0898` | `0.0505` | `0.0889` | `-0.0026` | False | False |
| 22 | **`P18`** | `PCA_9` | `StandardScaler` | `Raw_Wh` | `LassoCV` | 9/9 | `95.14` | `54.39` | `0.0892` | `0.0875` | `0.0360` | `0.0855` | `-0.0037` | False | False |
| 23 | **`P21`** | `PCA_9` | `StandardScaler` | `Log1p_Wh` | `OLS` | 9/9 | `97.70` | `45.74` | `0.0395` | `0.0378` | `0.1955` | `0.0339` | `-0.0056` | False | False |
| 24 | **`P22`** | `PCA_9` | `StandardScaler` | `Log1p_Wh` | `LassoCV` | 9/9 | `97.75` | `45.72` | `0.0386` | `0.0369` | `0.1952` | `0.0329` | `-0.0057` | False | False |

*Notes:* Adjusted $R^2$ uses the number of non-zero coefficients for linear models and the full input dimension for tree ensembles. `OLS` pipelines `P09`/`P13` contain exactly collinear inputs (`rv1 = rv2`; seven weekday dummies plus `WeekStatus` plus an intercept), so their individual coefficients are not identifiable and "Active Dim" overstates the effective rank. `XGBoost` results can change in the 3rd–4th decimal across library versions, operating systems and CPU counts.

![Focused 24-Pipeline Tournament Heatmap](outputs/figures/08_pipeline_tournament_heatmap.png)
![Linear Model Rescue Diagnostics](outputs/figures/04_linear_diagnostics.png)

#### Temporal Split, Predictor Subset Ablation & SHAP Sensor Pruning Outputs (`RQ2`–`RQ4`)
- **Autocorrelation & Split Proximity (`RQ2`, [05_ablation_and_overfitting.png](outputs/figures/05_ablation_and_overfitting.png)):** Lag-1 (`10-min`) autocorrelation: `Press_mm_hg = 0.99996`, `T_out = 0.99956`, `T1 = 0.99954`, `Appliances = 0.75317`. Proportion of random-split test instances (`n = 4,932`) with at least one `±10 min` training neighbor: `93.57%` (`56.00%` have both `-10 min` and `+10 min` neighbors). Timestamp-index prediction $R^2$ from `(Press_mm_hg, T_out, RH_out, Tdewpoint, NSM)`: `0.9088` (random split) vs. `-33.1044` (chronological split).
- **Chronological 75%/25% Split Metrics (`RQ2`):** Unregularized paper-style GBM (`XGBoost`, `1,500` trees, depth `5`; random split: Test $R^2$ `= 0.5602`, `Test RMSE = 66.11 Wh`): Test $R^2$ `= -6.7468`, `Test RMSE = 245.49 Wh`; Regularized `XGBoost` (`Raw_Wh`): Test $R^2$ `= 0.0069`, `Test RMSE = 87.90 Wh`; Regularized `LightGBM` (`Log1p_Wh` fit): Test $R^2$ `= 0.1592`, `Test RMSE = 80.88 Wh`; `LassoCV` (`Log1p_Wh` fit, no-`lights` subset `S2`): Test $R^2$ `= 0.1618`, `Test RMSE = 80.75 Wh`, `Test MAE = 38.58 Wh`. All values are on the `Wh` scale (the `LassoCV` Log1p-scale $R^2$ is `0.2602` and is not comparable).
- **Predictor Subset Ablation (`RQ3`, 75%/25% holdout, Exp3 regularized `XGBoost`; a separate model from `P12`):**
  - `S1` (Full features with `lights`): Test $R^2$ `= 0.5747`, `Test RMSE = 65.01 Wh`, `Test MAE = 31.40 Wh`.
  - `S2` (No `lights`): Test $R^2$ `= 0.5719`, `Test RMSE = 65.23 Wh`, `Test MAE = 31.60 Wh`.
  - `S3` (Indoor ZigBee WSN + Time only): Test $R^2$ `= 0.5648`, `Test RMSE = 65.76 Wh`, `Test MAE = 32.08 Wh`.
  - `S4` (Airport Weather + Time only): Test $R^2$ `= 0.5338`, `Test RMSE = 68.06 Wh`, `Test MAE = 35.54 Wh`.

Table 3 reports room-level `TreeSHAP` and `LinearSHAP` attributions across all `9` ZigBee sensor zones, and Table 4 reports the cumulative sensor budget sweep ($k = 1 \dots 9$; [06_shap_sensor_optimization.png](outputs/figures/06_shap_sensor_optimization.png), [09_2d_floorplan_shap_heatmap.png](outputs/figures/09_2d_floorplan_shap_heatmap.png)).

| Rank (`TreeSHAP`) | Sensor Node | Zone Name | Floor | `TreeSHAP` Total (`Wh`) | `TreeSHAP` Share (`%`) | `LinearSHAP` Share (`%`) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | `T3 / RH_3` | Laundry Room | 1 | `12.889` | **`18.17%`** | **`25.23%`** |
| 2 | `T2 / RH_2` | Living Room | 1 | `11.103` | **`15.66%`** | **`20.10%`** |
| 3 | `T8 / RH_8` | Teenager Room 2 | 2 | `9.328` | **`13.15%`** | `16.05%` |
| 4 | `T4 / RH_4` | Office Room | 1 | `7.314` | `10.31%` | `4.59%` |
| 5 | `T1 / RH_1` | Kitchen | 1 | `7.076` | `9.98%` | `10.09%` |
| 6 | `T7 / RH_7` | Ironing Room | 2 | `6.474` | `9.13%` | `2.44%` |
| 7 | `T6 / RH_6` | North Exterior | Ext. | `6.088` | `8.59%` | `0.36%` |
| 8 | `T5 / RH_5` | Bathroom 1 | 2 | `5.652` | `7.97%` | `1.32%` |
| 9 | `T9 / RH_9` | Parents' Room | 2 | `4.994` | `7.04%` | **`19.82%`** |

| Active Sensors ($k$) | Hardware Cost Saved (`%`) | Active Zones (`TreeSHAP` Order) | Test $R^2$ (With Weather) | Test RMSE (`Wh`) | Test MAE (`Wh`) | $R^2$ Retained (`%`) | RMSE Efficiency (`%`) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `1` | `88.89%` | `T3` | `0.5305` | `68.31` | `34.74` | `93.11%` | `95.73%` |
| `2` | `77.78%` | `T3, T2` | `0.5442` | `67.30` | `33.59` | `95.51%` | `97.15%` |
| **`3`** | **`66.67%`** | **`T3, T2, T8`** | **`0.5526`** | **`66.68`** | **`33.00`** | **`96.99%`** | **`98.07%`** |
| `4` | `55.56%` | `T3, T2, T8, T4` | `0.5557` | `66.45` | `32.80` | `97.53%` | `98.41%` |
| `5` | `44.44%` | `T3, T2, T8, T4, T1` | `0.5520` | `66.73` | `32.80` | `96.87%` | `97.99%` |
| `6` | `33.33%` | `T3, T2, T8, T4, T1, T7` | `0.5585` | `66.24` | `32.50` | `98.02%` | `98.72%` |
| `7` | `22.22%` | `+ T6` | `0.5573` | `66.33` | `32.46` | `97.81%` | `98.58%` |
| `8` | `11.11%` | `+ T5` | `0.5654` | `65.72` | `32.02` | `99.23%` | `99.50%` |
| `9` | `0.00%` | All `9` Zones | `0.5698` | `65.39` | `31.92` | `100.00%` | `100.00%` |

*Notes:* Zone shares come from a dedicated 42-feature `XGBoost` without `lights` (`TreeSHAP`) and a `LassoCV` model (`LinearSHAP`), not from `P12`; they are computed on the test-set features (no target labels are used). Bold marks each method's own top-3. In Table 4, every row is a regularized `XGBoost` (Exp4: up to `1,800` trees, depth `6`, learning rate `0.03`, early stopping on a random `15%` slice of the training set) using the selected zones' `T`/`RH` plus `6` weather columns, `18` time features and `7` zone-aggregate features (`49` features at $k = 9$); `lights`, `rv1`/`rv2` and `P12`'s gradient features are excluded, so the $k = 9$ row is a different model from `P04` and `P12`. $k = 3$ was chosen by inspecting test $R^2$, and beyond $k = 3$ the curve is not monotonic ($k = 4$: `0.5557`, $k = 5$: `0.5520`), so differences between $k = 3 \dots 7$ are within run-to-run variance. Figure 07 and the interactive deck's local explanations come from a separate 62-feature `XGBoost` (Exp4), not from `P12`.

![SHAP Beeswarm and Local Waterfall](outputs/figures/07_shap_beeswarm_and_waterfall.png)
![2D Two-Floor Spatial SHAP Floor-Plan Heatmap](outputs/figures/09_2d_floorplan_shap_heatmap.png)

---

### 5.2 Discussion (Analytical)

#### 5.2.1 Benchmark Comparison Against 2024–2026 Literature
Our experimental findings align with and extend the **2024–2026** smart-building machine learning literature in four key respects:
1. **Regularized Boosting Dominance:** Consistent with **Baqer & Rashidi-Khazaee (2025)** and **Seraj et al. (2026)**, regularized `XGBoost` (`P12`: 5-Fold CV $R^2$ `= 0.5906 ± 0.0140`, holdout `RMSE = 63.85 Wh`, Test $R^2$ `= 0.5897`) substantially outperforms `RandomForest` (`P11`: CV $R^2$ `= 0.5249`, `RMSE = 68.31 Wh`) and linear models (`P09`/`P10`: CV $R^2$ `= 0.2296 / 0.2229`). `P12` also improves on the benchmark reported by Candanedo et al. (2017) (`GBM RMSE = 66.65 Wh`, $R^2$ `= 0.57`) by `2.80 Wh` RMSE while reducing the train–test overfitting gap from `0.40` (`0.97 - 0.57`) to `0.3428`. Because the 2017 study used its own random split, this comparison is indicative rather than paired.
2. **Preprocessing Sensitivity & Loss-Geometry Trade-Off:** Confirming the preprocessing sensitivity findings of **Guo et al. (2026)**, target transformation alters the effective optimization objective in physical `Wh` space. Minimizing squared error on `Log1p_Wh` (`P16`) optimizes geometric/median relative error, reducing base-load `Test MAE` to **`28.85 Wh`** (`18.1%` lower than the `35.22 Wh` benchmark GBM) and lifting residual normality Q-Q $R^2$ from `0.6676` to `0.9154`, whereas direct `Raw_Wh` optimization (`P12`) penalizes rare `800–1,080 Wh` appliance spikes more heavily to achieve the lowest `RMSE` (`63.85 Wh`).
3. **Cross-Family SHAP Ranking Agreement:** Addressing the attribution stability concern raised by **Szeląg et al. (2026)**, we compared `TreeSHAP` (on nonlinear `XGBoost`) with `LinearSHAP` (on L1-regularized `LassoCV`). The two families agree on the two dominant zones, `#1 T3/RH_3 (Laundry Room: 18.17% TreeSHAP / 25.23% LinearSHAP)` and `#2 T2/RH_2 (Living Room: 15.66% / 20.10%)`, but not on the third: `TreeSHAP` ranks `T8/RH_8 (Teenager Room 2: 13.15%)` third, while `LinearSHAP` ranks `T9/RH_9 (Parents' Room: 19.82%)` third and `T8` fourth (`16.05%`). In line with Szeląg et al.'s warning, the ranking is stable for the leading zones but not below them; the Pareto sweep (Table 4) follows the `TreeSHAP` order.
4. **Actionable IoT Hardware Reduction Beyond Interpretation:** Extending **Cui et al. (2024)** and **Minassian et al. (2025)**—who used `SHAP` purely for post-hoc feature explanation—our Pareto sweep shows that `SHAP` rankings can guide physical WSN hardware pruning on this dataset.

#### 5.2.2 Filling the Literature Gap
- **Why Domain Physics Improved Linear Models (`RQ1`):** Vanilla `OLS` on raw sensors (`P01`) failed (CV $R^2$ `= 0.1649`, `MAE = 52.95 Wh`) because linear clock time (`NSM`) treats `23:50` and `00:00` as maximally distant, raw `Wh` skewness (`3.39`) violates Gaussian homoscedasticity, and `15` features suffer `VIF > 10`. Introducing Fourier time harmonics, thermal/moisture gradients, and `Log1p` stabilization (`P14`) cut linear `MAE` to `42.41 Wh` (`CV MAE = 42.44 ± 1.35 Wh`). Most of this gain comes from the `Log1p` target rather than the L1 penalty: unpenalized `OLS` on the same features and target (`P13`) reaches the same `42.41 Wh` MAE. `LassoCV` (`P14`) drove both synthetic noise coefficients (`rv1`, `rv2`) to exactly `0` in a sub-second fit, but only with the restricted penalty grid described in Section 4.2; with a wider grid it keeps a small non-zero `rv1` coefficient (`0.0027`). L1 regularization is therefore a cheap first-pass noise filter, not a guaranteed replacement for wrapper methods such as Boruta.
- **Why Deep Trees Overfit Random Splits on 10-Minute Building Data (`RQ2`):** Because hourly Chievres Airport weather was linearly interpolated onto a 10-minute grid (`Press_mm_hg` Lag-1 autocorrelation `0.99996`) and `93.57%` of random test samples lie within `±10 min` of a training sample, `(Press_mm_hg, T_out, RH_out, Tdewpoint, NSM)` predicts the exact chronological row index with $R^2 = 0.9088$. Unregularized deep trees exploit this meteorological signature as a **timestamp lookup table**, memorizing adjacent appliance states under random splits ($R^2$ `= 0.5602` in our paper-style re-run) but collapsing to $R^2$ `= -6.7468` (`RMSE = 245.49 Wh`) under strict chronological forecasting into unseen May weather. Regularized `LassoCV` (`Wh` $R^2$ `= 0.1618`, `RMSE = 80.75 Wh`) and `LightGBM` (`Wh` $R^2$ `= 0.1592`, `RMSE = 80.88 Wh`) avoid this collapse but explain only about `16%` of out-of-time variance, and regularized `XGBoost` on raw `Wh` is close to zero ($R^2$ `= 0.0069`). The random-split and shuffled 5-fold scores in Tables 1–2 are therefore optimistic estimates of forecasting accuracy.
- **Why Invasive Sub-Meters Are Unnecessary (`RQ3`):** Removing the `lights` sub-meter (`S2`) reduced `XGBoost` Test $R^2$ by only `0.0028` (`0.5747 → 0.5719`), suggesting that non-intrusive environmental sensors and diurnal harmonics capture occupancy schedules without wiring electrical sub-meters. Moreover, standalone indoor ZigBee sensors (`S3`: $R^2$ `= 0.5648`) outperformed external airport weather (`S4`: $R^2$ `= 0.5338`).
- **Why SHAP Pruning Succeeds Where PCA Fails (`RQ4`):** Compressing collinear sensors into `PCA_9` (`P20`) degraded `XGBoost` 5-Fold CV $R^2$ from `0.5906` to `0.3576` (`+16.57 Wh` CV RMSE penalty), destroyed room-level explainability, and **saved 0% of hardware cost** because all `9` sensors must still be purchased to compute principal components. Conversely, because the passive house's 90–95% efficient HRV system thermally couples upstairs bedrooms (`T7–T9 r = 0.945`), keeping only the **Top-3 SHAP zones (`T3 Laundry` for high-draw washer/dryer/freezer plumes, `T2 Living Room` for ground-floor occupancy, and `T8 Teenager Room 2` as an evening PC/upstairs thermal proxy)** physically eliminates **6 of 9 ZigBee nodes (`66.67%` hardware cost saved)** while retaining **`96.99%` of full-network $R^2$ (`0.5526` vs. `0.5698`)** and **`98.07%` of RMSE efficiency (`66.68` vs. `65.39 Wh`)**.

#### 5.2.3 Threats to Validity
- **Neighbour leakage in random splits:** `93.57%` of random-split test rows have a training row `10 min` away, and the interpolated weather recovers the timestamp with $R^2 = 0.9088$. Random-holdout and shuffled 5-fold scores (Tables 1, 2 and 4) are therefore optimistic relative to real forecasting.
- **Different settings per split:** Exp2/Exp3 use different hyperparameters on the random and chronological splits (e.g. tree depth `6` vs. `3`), so the two splits are not a like-for-like comparison.
- **Chronological tree scores are near zero and unstable:** chronological `XGBoost` $R^2$ values lie close to `0` and change sign between software environments, so differences between chronological ablation subsets (e.g. the effect of removing `lights`) should not be read as real effects.
- **Test data used for design choices:** zone shares are computed on test-set features and $k = 3$ was chosen by looking at test $R^2$. No labels leak into training, but the $k = 3$ result is not an untouched holdout estimate.
- **Uneven tuning effort:** `LassoCV` tunes its penalty internally, while `RandomForest` and `XGBoost` use fixed hyperparameters, so the four families were not tuned with equal effort.
- **Run-to-run variance of boosted trees:** across library versions and platforms, `XGBoost`/`LightGBM` scores move by about `0.001–0.015` $R^2$; boosted-tree numbers should be read to 2–3 decimals.

---

## 6. Conclusions

This study developed and validated a modular 24-pipeline machine learning and Explainable AI framework for residential appliance energy prediction on the `19,735`-instance UCI passive-house benchmark. Across 5-fold cross-validation and holdout evaluations in physical `Wh` units, **domain-engineered `XGBoost` on raw `Wh` (`P12`)** is the winning peak-accuracy method (`5-Fold CV RMSE = 65.57 ± 2.62 Wh`, CV $R^2$ `= 0.5906 ± 0.0140`; holdout `RMSE = 63.85 Wh`, Test $R^2$ `= 0.5897`), **domain-engineered `Log1p-XGBoost` (`P16`)** is the winning base-load method (`Test MAE = 28.85 Wh`), and **`TreeSHAP`-guided spatial pruning at $k = 3$ zones (`T3 Laundry`, `T2 Living Room`, `T8 Teenager Room 2`)** offers a practical sensor placement, cutting `66.67%` of indoor ZigBee sensor hardware while preserving `96.99%` of holdout $R^2$.

**Limitations & Future Work:** All headline scores come from a random holdout split and shuffled cross-validation, which overstate forecasting accuracy on this autocorrelated data (Section 5.2.3). Telemetry also originates from a single passive house in Belgium over a 4.5-month winter-to-spring transition, causing seasonal domain shift under strict chronological extrapolation; multi-season, multi-building transfer learning should be explored next. Furthermore, whole-house `Appliances` aggregation masks individual device signatures, motivating integration with Non-Intrusive Load Monitoring (NILM) disaggregation. Finally, deploying the pruned 3-sensor `Log1p-XGBoost` / `LassoCV` models onto low-power home-automation microcontrollers represents a practical next step for real-time residential energy management.

---

## References

1. **Baqer, N. R., & Rashidi-Khazaee, P. (2025).** Residential building energy usage prediction using Bayesian-based optimized XGBoost algorithm. *IEEE Access*, 13, 2025.
2. **Candanedo, L. M., Feldheim, V., & Deramaix, D. (2017).** Data driven prediction models of energy use of appliances in a low-energy house. *Energy and Buildings*, 140, 81–97. *(Dataset origin: UCI Machine Learning Repository).*
3. **Cui, X., Lee, M., Koo, C., & Hong, T. (2024).** Energy consumption prediction and household feature analysis for different residential building types using machine learning and SHAP: Toward energy-efficient buildings. *Energy and Buildings*, 309, 113997.
4. **Guo, H., Pigliautile, I., Chang, Y., Qiao, Q., Li, Y., & Schuldenfrei, E. (2026).** Toward smarter HVAC control: Machine learning reveals hidden drivers in thermal comfort databases. *Energy and AI*, 2026.
5. **Minassian, R., Mihăiţă, A.-S., & Shirazi, A. (2025).** Optimizing indoor environmental prediction in smart buildings: A comparative analysis of deep learning models. *Energy and Buildings*, 2025.
6. **Seraj, H., Abbaspour, A., & Bahadori-Jahromi, A. (2026).** Interpretable data-driven models for energy performance assessment in residential buildings. *Sustainability*, 18(1), 2026.
7. **Szeląg, P., Popławski, T., & Adamusiński, M. (2026).** Day-ahead XGBoost forecasting of aggregated residential load: Accuracy and SHAP ranking agreement across experimental configurations. *Energies*, 19(18), 2026.

---

## Repository & Reproducibility Appendix

- **Live Interactive 6-View Presentation & 3D Digital Twin (GitHub Pages):** [https://hakankocadag.github.io/residential-iot-energy-xai/presentation/interactive_3d_house_digital_twin.html](https://hakankocadag.github.io/residential-iot-energy-xai/presentation/interactive_3d_house_digital_twin.html) ([source HTML](presentation/interactive_3d_house_digital_twin.html))
- **Full Written Report (with all 9 300-DPI Figures):** [reports/FINAL_ACADEMIC_RESEARCH_REPORT.md](reports/FINAL_ACADEMIC_RESEARCH_REPORT.md)
- **Quantitative CSV Exports:** [focused_24_pipeline_leaderboard.csv](outputs/tables/focused_24_pipeline_leaderboard.csv), [kfold_cv_results.csv](outputs/tables/kfold_cv_results.csv), [literature_experiment_results.csv](outputs/tables/literature_experiment_results.csv), [vif_table.csv](outputs/tables/vif_table.csv)
- **Structured JSON Summaries:** [audit_summary.json](outputs/summaries/audit_summary.json), [eda_summary.json](outputs/summaries/eda_summary.json), [outliers_vif_summary.json](outputs/summaries/outliers_vif_summary.json), [literature_experiment_summary.json](outputs/summaries/literature_experiment_summary.json), [pipeline_tournament_summary.json](outputs/summaries/pipeline_tournament_summary.json)

```bash
pip install -r requirements.txt

# Run the entire pipeline end-to-end:
python run_all.py

# Or run individual stages sequentially:
python src/01_data_audit.py
python src/02_eda_visuals.py
python src/03_outliers_and_vif.py
python src/04_autonomous_literature_experiments.py
python src/05_modular_pipeline_tournament.py
python src/06_spatial_house_and_3d_twin.py
```
