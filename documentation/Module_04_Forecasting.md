# Module 4: Baseline Forecasting, XGBoost Regression & Model Evaluation

**Project:** PowerGrid Intelligence — AI-Based Electricity Load Forecasting and Intelligent Anomaly Detection System  
**Modules:** [`src/evaluation.py`](../src/evaluation.py), [`src/baseline.py`](../src/baseline.py), [`src/forecasting.py`](../src/forecasting.py)  
**Test Suites:** [`tests/test_evaluation.py`](../tests/test_evaluation.py), [`tests/test_forecasting.py`](../tests/test_forecasting.py)  
**Persisted Artifacts:** [`models/xgboost_forecast.json`](../models/xgboost_forecast.json), [`models/forecast_metadata.json`](../models/forecast_metadata.json), [`results/baseline_metrics.json`](../results/baseline_metrics.json), [`results/forecast_metrics.json`](../results/forecast_metrics.json), `results/validation_predictions.csv`, `results/forecast_predictions.csv`, [`results/forecast_experiments.csv`](../results/forecast_experiments.csv), [`results/meter_wise_forecast_metrics.csv`](../results/meter_wise_forecast_metrics.csv), `results/forecasting/*.png`

---

## 1. Environment Dependency Verification Note

During Module 4 startup verification in Python `3.14.11`, importing `xgboost` (`3.4.1`) initially failed with:
```text
XGBoostError: Library not loaded: @rpath/libomp.dylib
  tried: '/opt/homebrew/opt/libomp/lib/libomp.dylib' (no such file)
```
**Root Cause & Resolution:** On Apple Silicon macOS, `xgboost` binary wheels link dynamically against Homebrew's OpenMP runtime (`libomp.dylib`). Installing `libomp` via arm64 Homebrew (`/opt/homebrew/bin/brew install libomp`, yielding `libomp 23.1.7` at `/opt/homebrew/opt/libomp/lib/libomp.dylib`) resolved the native library dependency cleanly while keeping the existing Python `3.14.11` `.venv` completely intact.

---

## 2. Generated Code Responsibilities

### A. [`src/evaluation.py`](../src/evaluation.py)
- `_validate_prediction_arrays`: Validates 1D shape, matching lengths, non-emptiness, and finite values.
- `compute_mae`, `compute_rmse`, `compute_mape`, `compute_wape`, `compute_r2`: Reusable metric primitives. Zero denominators return `None` explicitly rather than adding arbitrary $\epsilon$.
- `compute_regression_metrics`: Computes all metrics together, including `mean_signed_error_kw = mean(actual - predicted)`, `zero_load_count`, `zero_load_mae_kw`, and `mape_evaluated_count`.
- `compute_meter_wise_metrics`: Computes pooled-style metrics per `meter_id`.
- `compute_error_reduction_pct`: Calculates $\frac{\text{baseline} - \text{model}}{\text{baseline}} \times 100\%$.

### B. [`src/baseline.py`](../src/baseline.py)
- `postprocess_nonnegative`: Enforces $\hat{y} \leftarrow \max(0.0, \hat{y})$ since physical kW consumption cannot be negative.
- `generate_baseline_predictions`: Builds `persistence_lag_1h`, `daily_seasonal_lag_24h` (falling back to `lag_1h` when `lag_24h` is missing), and `weekly_seasonal_lag_168h` (falling back to `lag_1h`), returning exact fallback/coverage statistics.
- `evaluate_baselines`: Evaluates all 3 baselines on identical eligible rows (fair comparison) plus standalone seasonal performance on directly available rows only.

### C. [`src/forecasting.py`](../src/forecasting.py)
- `load_features_dataset` & `prepare_forecast_splits`: Loads `features.csv` with strict dtypes and strict boolean parsing, enforces `MODEL_FEATURE_ALLOWLIST` (34 features), and splits chronologically into `train` (`234,742`), `validation` (`64,785`), and `test` (`65,865`).
- `get_controlled_experiment_configs`: Defines 8 predetermined configurations covering `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `min_child_weight`, `reg_alpha`, `reg_lambda`, and a `log1p`-target experiment.
- `train_single_xgboost`: Trains `XGBRegressor` strictly on `train` with early stopping on `validation`, logs learning curves, and evaluates validation metrics in original kW scale.
- `build_predictions_frame`: Outputs `timestamp, meter_id, split, actual_load_kw, predicted_load_kw, residual_kw, absolute_error_kw` for Module 5.
- `verify_saved_model_reload`: Reloads `models/xgboost_forecast.json` and verifies feature order, `best_iteration`, and zero prediction drift (`max_abs_prediction_diff_kw = 0.0`).
- `run_forecasting_pipeline`: Orchestrates baselines, tuning, frozen test evaluation, 7 diagnostic charts, and JSON/CSV persistence.

---

## 3. Core Machine Learning & Mathematical Theory

### 1. Supervised Regression & Baseline Forecasting
We solve one-hour-ahead rolling regression: learn $f(\mathbf{x}_t) \approx y_t \in \mathbb{R}_{\ge 0}$, where $\mathbf{x}_t \in \mathbb{R}^{34}$ contains historical loads up to $t - 1\text{h}$, meter identity, and deterministic calendar features.
- **Baselines** establish the minimum useful bar: Persistence ($\hat{y}_t = y_{t-1}$), Daily Seasonal ($\hat{y}_t = y_{t-24}$), and Weekly Seasonal ($\hat{y}_t = y_{t-168}$). Because short-term electrical inertia is strong ($r_{1\text{h}} \approx 0.80\text{–}0.99$), Persistence (`Test MAE = 8.0707 kW`) is already a competitive benchmark that any ML model must substantially beat.

### 2. Decision Trees, Ensemble Learning & Gradient Boosting
- **Regression Tree:** Partitions $\mathbb{R}^d$ into $T$ disjoint leaf regions $R_1, \dots, R_T$, predicting a constant score $w_j$ for each leaf: $f(\mathbf{x}) = \sum_{j=1}^T w_j \mathbb{I}(\mathbf{x} \in R_j)$.
- **Ensemble Learning:** Combines weak base learners to reduce variance (Bagging / Random Forests) or bias (Boosting).
- **Gradient Boosting:** Builds an additive model sequentially, fitting each new tree $f_k$ to minimize the residual error of the current ensemble:
  $$\hat{y}_i^{(k)} = \hat{y}_i^{(k-1)} + \eta \, f_k(\mathbf{x}_i)$$
  where $\eta$ is the `learning_rate` (shrinkage factor).

### 3. XGBoost Second-Order Objective, Split Gain & Regularization
At boosting step $t$, XGBoost minimizes the regularized objective:
$$\mathcal{L}^{(t)} = \sum_{i=1}^n \ell\big(y_i, \hat{y}_i^{(t-1)} + f_t(\mathbf{x}_i)\big) + \Omega(f_t), \qquad \Omega(f) = \gamma T + \alpha \sum_{j=1}^T |w_j| + \frac{1}{2}\lambda \sum_{j=1}^T w_j^2$$
Using a **second-order Taylor expansion** around $\hat{y}_i^{(t-1)}$:
$$\mathcal{L}^{(t)} \approx \sum_{i=1}^n \left[ g_i f_t(\mathbf{x}_i) + \frac{1}{2} h_i f_t(\mathbf{x}_i)^2 \right] + \Omega(f_t)$$
where the **first-order derivative (gradient)** and **second-order derivative (Hessian)** are:
$$g_i = \frac{\partial \ell(y_i, \hat{y})}{\partial \hat{y}}\Big|_{\hat{y}=\hat{y}_i^{(t-1)}}, \qquad h_i = \frac{\partial^2 \ell(y_i, \hat{y})}{\partial \hat{y}^2}\Big|_{\hat{y}=\hat{y}_i^{(t-1)}}$$
For squared error loss $\ell(y, \hat{y}) = \frac{1}{2}(y - \hat{y})^2$, $g_i = \hat{y}_i^{(t-1)} - y_i$ and $h_i = 1$.

For a fixed tree structure with leaf sample sets $I_j = \{i : q(\mathbf{x}_i) = j\}$, let $G_j = \sum_{i \in I_j} g_i$ and $H_j = \sum_{i \in I_j} h_i$. Without L1 ($\alpha=0$), minimizing the quadratic yields optimal leaf weights and minimal leaf loss:
$$w_j^* = -\frac{G_j}{H_j + \lambda}, \qquad \tilde{\mathcal{L}}^{(t)} = -\frac{1}{2} \sum_{j=1}^T \frac{G_j^2}{H_j + \lambda} + \gamma T$$
(With L1 penalty `reg_alpha` $\alpha > 0$, soft-thresholding shrinks $G_j$ toward zero: $G_j \mapsto \text{sign}(G_j)\max(0, |G_j| - \alpha)$, driving small leaf weights to exactly `0` for sparsity!)

Evaluating a candidate split into Left ($L$) and Right ($R$) children yields the exact **Split Gain**:
$$\text{Gain} = \frac{1}{2} \left[ \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda} \right] - \gamma$$

### 4. Key Hyperparameters, Overfitting & Early Stopping
- **`max_depth` (`4, 6, 8`):** Controls tree depth / feature interaction order ($2^{\text{depth}}$ max leaves). Too deep overfits training noise; too shallow underfits complex meter interactions.
- **`learning_rate` ($\eta$):** Shrinks each tree's contribution, trading more iterations (`best_iteration = 944` at $\eta=0.03$) for better generalization.
- **`subsample` & `colsample_bytree`:** Stochastic row and column subsampling per tree reduce variance and prevent a single lag (`lag_1h`) from dominating every split.
- **`min_child_weight`:** Minimum sum of Hessians $H_j$ required in a child leaf (for `reg:squarederror`, equals minimum sample count per leaf), preventing tiny noisy leaves.
- **`reg_alpha` ($\alpha$, L1) & `reg_lambda` ($\lambda$, L2):** Shrink leaf weights to prevent extreme predictions.
- **`tree_method="hist"`:** Buckets continuous features into fast histogram bins ($\mathcal{O}(\#\text{bins})$ split search instead of sorting $\mathcal{O}(n \log n)$).
- **Early Stopping (`early_stopping_rounds=30`):** Monitors `validation` MAE after every tree and halts training if validation MAE fails to improve for 30 consecutive rounds, automatically restoring `best_iteration` to prevent late-iteration overfitting.

### 5. Evaluation Metrics & MAPE Limitations on Zero / Near-Zero Loads
- **MAE:** $\frac{1}{n}\sum |y_i - \hat{y}_i|$ (kW, linear penalty, robust to rare spikes).
- **RMSE:** $\sqrt{\frac{1}{n}\sum (y_i - \hat{y}_i)^2}$ (kW, quadratic penalty on large errors).
- **WAPE:** $\frac{\sum |y_i - \hat{y}_i|}{\sum |y_i|} \times 100\%$ (volume-weighted percentage error; well-defined even when individual $y_i = 0$).
- **MAPE:** $\frac{100}{n_+}\sum_{y_i > 0} \frac{|y_i - \hat{y}_i|}{y_i}$ (scale-free unweighted percentage error).
- **$R^2$:** $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ (proportion of target variance explained).
- **Why MAPE diverges from WAPE on real UCI data:** In our Test set, `MT_001` has `MAE = 0.9514 kW` yet **`MAPE = 50.8226%`** because its load frequently drops near `0.1–1.5 kW`, where tiny sub-kW errors yield huge relative ratios. Meanwhile, large-scale meters like `MT_008` (`4.5143%`) and `MT_002` (`4.0867%`) sit well below `6.2%`. Consequently, pooled **Test WAPE is `6.1462%`**, whereas unweighted **Test MAPE is `10.5069%`**. *(Note: Our project target `MAPE <= 6.2%` remains an unverified benchmark target, not achieved on pooled unweighted MAPE, though exceeded in pooled WAPE and on 7 of 15 individual meters.)*

### 6. Model Persistence & Feature Importance Limitations
- **Persistence:** `models/xgboost_forecast.json` stores exact tree splits, `feature_names`, and `best_iteration = 944`; paired with `models/forecast_metadata.json`, reloaded inference produces `max_abs_prediction_diff_kw = 0.0`.
- **Feature Importance (`gain`) Limitations:** Average split gain favors dominant correlated predictors (`lag_1h`, `lag_24h`, `lag_168h`), can split credit arbitrarily across collinear features (`lag_1h` vs `rolling_mean_3h`), and does not indicate directional effect or statistical significance.

### 7. Why Module 5 Must Use Out-of-Sample Residuals
In-sample training residuals underestimate true forecasting error variance because trees have seen training targets during fitting. Using `results/validation_predictions.csv` (`64,785` out-of-sample rows) gives unbiased residual distributions for calibrating Module 5's Isolation Forest and statistical validation thresholds.

---

## 4. Technical Interview & Viva Questions (22 Q&As)

1. **Why must `validation` data—never `test` data—be used for early stopping and hyperparameter tuning?**  
   *Answer:* Early stopping chooses the tree count minimizing validation error; using `test` data for early stopping or config selection leaks test information into model complexity and biases generalization estimates downward.

2. **Derive XGBoost's optimal leaf weight $w_j^*$ for squared-error loss with L2 penalty $\lambda$.**  
   *Answer:* Objective in leaf $j$ is $G_j w_j + \frac{1}{2}(H_j + \lambda) w_j^2$. Differentiating wrt $w_j$ and setting to $0$ gives $G_j + (H_j + \lambda) w_j = 0 \implies w_j^* = -\frac{G_j}{H_j + \lambda}$. For squared error, $H_j = |I_j|$ and $G_j = \sum (\hat{y}_i - y_i)$, so $w_j^*$ is the regularized average residual!

3. **What is the role of the second-order derivative (Hessian $h_i$) in XGBoost compared to standard Gradient Boosting?**  
   *Answer:* Standard GBDT uses only first-order gradients (steepest descent) and often requires separate line search for leaf values. XGBoost uses Newton-Raphson second-order curvature $h_i$, enabling closed-form optimal leaf weights, unified split gain, and curvature-aware `min_child_weight` regularization across arbitrary twice-differentiable losses.

4. **Why did `cfg_03_deep_d8_reg` (`max_depth=8, lr=0.03, min_child_weight=10, reg_lambda=2.0`) beat the initial `max_depth=6` model?**  
   *Answer:* Deeper trees (`depth=8`) capture richer meter-specific interactions (e.g., `meter_code × hour_sin × lag_24h`), while smaller `learning_rate=0.03`, higher `min_child_weight=10`, and stronger L2 (`2.0`) prevent overfitting those deeper leaves.

5. **Why did `cfg_08_log1p_d6` achieve the lowest validation MAPE (`9.494%`) yet lose on validation MAE (`4.7501 kW` vs `4.6422 kW`)?**  
   *Answer:* Minimizing squared error on $\log(1 + y)$ approximates minimizing relative/percentage error (helping low-load meters like `MT_001`), whereas minimizing squared error on raw $y$ prioritizes larger-kW errors (`MT_008`), yielding lower kW MAE and WAPE. Furthermore, $\mathbb{E}[\exp(Z)] > \exp(\mathbb{E}[Z])$ (Jensen's inequality) introduces slight downward bias (`mean_signed_error = +0.3062 kW`) upon naive `expm1` inversion.

6. **Why should you never add an arbitrary $\epsilon = 10^{-6}$ to MAPE's denominator when $y_t = 0$?**  
   *Answer:* If $y_t = 0$ and $\hat{y}_t = 1\text{ kW}$, dividing by $10^{-6}$ produces a $10^8\%$ error that single-handedly destroys the mean across 65,000 rows, making the metric depend completely on the arbitrary choice of $\epsilon$.

7. **Contrast MAPE vs. WAPE for multi-customer smart-meter portfolios.**  
   *Answer:* MAPE weights every observation equally regardless of load magnitude (amplifying near-zero meters); WAPE weights errors by actual kW volume ($\frac{\sum |e_i|}{\sum y_i}$), measuring total grid-level percentage accuracy cleanly even with valid zeros.

8. **Why is `R²` low (`0.1538`) on `MT_003` in Test even though its `MAE` is tiny (`0.1826 kW`)?**  
   *Answer:* $R^2 = 1 - \text{MSE}/\text{Var}(y)$. When a meter's consumption stays very flat with tiny variance around `1.7 kW` (aside from rare spikes), $\text{Var}(y)$ is small so even sub-kW errors yield a modest $R^2$.

9. **Why did Persistence (`lag_1h`, MAE `8.07 kW`) outperform Daily Seasonal (`lag_24h`, MAE `9.27 kW`) on this task?**  
   *Answer:* In one-hour-ahead rolling forecasting, `t - 1h` is immediately adjacent to `t`, capturing current weather, occupancy state, and ongoing facility activity better than 24 hours ago (which can cross weekday/weekend boundaries!).

10. **Why is it critical to evaluate baselines on the exact same observation set as XGBoost?**  
    *Answer:* If `lag_168h` skipped ~360 rows after activation/DST where load transitions happen, comparing its score on `65,505` easier rows against XGBoost on `65,865` rows would be an apples-to-oranges comparison. Using `lag_1h` fallback ensures identical `N = 65,865` rows, while standalone coverage reports transparent raw performance.

11. **Why does XGBoost `hist` tree method train in ~10s on 234k × 34 instead of minutes?**  
    *Answer:* `hist` bins continuous features into ~256 quantiles once before tree building, reducing split search per node from $\mathcal{O}(n \log n)$ sorted scans to $\mathcal{O}(\#\text{bins})$ integer histogram subtractions.

12. **How does `colsample_bytree=0.75` improve generalization here?**  
    *Answer:* With `lag_1h` having massive predictive power, sampling 75% of columns per tree forces ~25% of trees to learn patterns without `lag_1h` (exploiting `lag_24h`, `lag_168h`, and calendar features), acting like structural dropout.

13. **Why can XGBoost predict negative values under `reg:squarederror`, and how did we handle it?**  
    *Answer:* `reg:squarederror` optimizes unconstrained real-valued outputs; linear extrapolations near `0 kW` can undershoot slightly below zero. Applying `max(0.0, y_hat)` post-processing enforces physical nonnegativity consistently across baselines and XGBoost.

14. **Why must `residual_kw = actual_load_kw - predicted_load_kw` preserve its sign instead of storing only `absolute_error_kw`?**  
    *Answer:* In electricity anomaly detection, **negative residuals** (`actual << predicted`) can indicate meter bypass/theft or unscheduled outage, whereas **positive residuals** (`actual >> predicted`) indicate sudden load spikes or meter faults.

15. **Why shouldn't we use in-sample training residuals to calibrate Module 5's anomaly thresholds?**  
    *Answer:* Tree ensembles fit training targets closely, yielding artificially narrow in-sample residuals. Thresholds calibrated on training residuals will trigger excessive false alarms on out-of-sample test data.

16. **How does XGBoost handle missing feature values (`NaN`) in `lag_24h` or `lag_168h` at inference time?**  
    *Answer:* During training, XGBoost evaluates sending `NaN` samples left vs right at each split and stores the higher-gain default direction inside the saved JSON tree—requiring zero artificial imputation.

17. **What happens if `features` columns are passed in a different order during model reload?**  
    *Answer:* Positional feature mismatch silently feeds wrong columns into tree thresholds unless feature names are validated. Our `verify_saved_model_reload()` explicitly checks `reloaded.feature_names_in_` matches `MODEL_FEATURE_ALLOWLIST`.

18. **Why is `gain` feature importance preferred over `weight` (split count) in XGBoost?**  
    *Answer:* `weight` merely counts how many times a feature appears in splits (often inflating high-cardinality continuous features like `day_of_year` used in minor fine-tuning leaves), whereas `gain` measures average objective reduction contributed by splits on that feature.

19. **Why did `lag_1h` get `1.89M` gain while `lag_2h` got `3.56k`?**  
    *Answer:* Because `lag_1h` and `lag_2h` are strongly collinear ($r > 0.85$), once the top splits condition on `lag_1h`, `lag_2h` adds mostly incremental rate-of-change information (`lag_1h - lag_2h`), receiving smaller marginal split gain.

20. **What caused the `libomp.dylib` error on macOS, and why shouldn't we downgrade Python blindly?**  
    *Answer:* `xgboost` C++ OpenMP multithreading requires Apple Silicon `libomp.dylib` from Homebrew; Python `3.14.11` itself was completely compatible. Diagnosing the exact shared-library error avoided breaking a working environment.

21. **What is the difference between L1 (`reg_alpha`) and L2 (`reg_lambda`) regularization in tree leaves?**  
    *Answer:* L2 adds $\frac{1}{2}\lambda w_j^2$, smoothly shrinking leaf weights toward zero; L1 adds $\alpha |w_j|$, applying soft-thresholding that forces small leaf weights to exact zero.

22. **If test error happened to be worse than baseline, would it be valid to tweak `max_depth` and re-evaluate on test?**  
    *Answer:* No—adjusting hyperparameters after viewing held-out test metrics turns the test set into a second validation set, invalidating the unbiased generalization claim.
