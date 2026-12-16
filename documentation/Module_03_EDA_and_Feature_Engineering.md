# Module 3: Exploratory Data Analysis & Leakage-Free Feature Engineering

**Project:** PowerGrid Intelligence — AI-Based Electricity Load Forecasting and Intelligent Anomaly Detection System  
**Modules:** [`src/eda.py`](../src/eda.py) & [`src/feature_engineering.py`](../src/feature_engineering.py)  
**Test Suite:** [`tests/test_feature_engineering.py`](../tests/test_feature_engineering.py)  
**Outputs:** `data/processed/features.csv`, [`results/eda_report.json`](../results/eda_report.json), [`results/feature_engineering_report.json`](../results/feature_engineering_report.json), `results/eda/*.png`

---

## 1. Module 2 Audit Fix & DST Attribution Verification

Before building Module 3, we audited [`src/preprocessing.py`](../src/preprocessing.py):
- **Fixed minor reporting bug:** `dst_transition_dates` previously included `2015-03-29` and `2015-10-25` because the final timestamp `2015-01-01 00:00:00` introduced year `2015`. We filtered `dst_dates` to `[ts_min_date, ts_max_date]` so only the 8 actual transition dates (`2011-03-27` through `2014-10-26`) appear in `results/preprocessing_report.json`.
- **Verified DST right-endpoint attribution & exclusion overlaps:** Module 2 evaluates `is_dst_affected` on `timestamp.dt.date` (`2,880` rows = `8 × 24 × 15`). Because `864` of those rows also occur prior to meter activation (`is_active == False`), the mutually exclusive invalid categories reconcile cleanly:
  - `pre_activation_non_dst_hourly`: `157,588`
  - `pre_activation_and_dst_overlap_hourly`: `864`
  - `active_incomplete_non_dst_hourly`: `1` (`MT_015` partial activation hour `2013-06-04 15:00:00`)
  - `active_dst_excluded_hourly`: `2,016`
  - **Total invalid (`160,469`) + Total valid (`365,491`) = `525,960`**.

---

## 2. Exploratory Data Analysis (EDA) & Strict Train-Only Separation

### Why Separate Quality Audit from Model-Development EDA?
Inspecting demand distributions, seasonal peaks, correlations, or autocorrelations on **validation or test data** introduces subtle human/feature-selection leakage (choosing lags or transformations based on future data). Therefore:
- **Full-Dataset Data Quality Summary** (`08_missing_and_invalid_distribution.png` and `dataset_quality_summary` in `eda_report.json`): inspects data completeness flags across all `525,960` rows without inspecting validation/test load magnitudes.
- **Model-Development EDA** (Charts `01`–`07`, `09`–`10`, descriptive statistics, Pearson correlation, and autocorrelation): strictly restricted to **Train (`Jan 2012 – Dec 2013`, `n = 234,811` valid observations)**.

### Observed Training-Period Findings (`results/eda_report.json`)
- **Right-skewed heterogeneous load:** Global Train mean is `69.9409 kW` vs median `41.9151 kW` (`std = 77.9034`, `min = 0.0`, `q25 = 22.9136`, `q75 = 88.0664`, `max = 501.6835 kW`). Individual customer scales range from small residential/commercial meters (`MT_003` mean `4.9948 kW`, `MT_001` mean `5.9166 kW`) up to large industrial/commercial customers (`MT_008` mean `257.3370 kW`, `MT_006` mean `189.3297 kW`).
- **Diurnal Seasonality:** Early-morning trough at `06:00` (`48.1879 kW`), morning ramp (`08:00` = `68.4817 kW`), midday peak (`11:00` = `81.1202 kW`), and evening peak (`19:00` = `94.0883 kW`).
- **Weekly Seasonality:** Weekday average (`71.8350 kW`, `n = 168,595`) exceeds weekend average (`65.1183 kW`, `n = 66,216`).
- **Annual / Monthly Seasonality:** Winter heating/lighting demand peaks in December (`82.4147 kW`) and January (`81.5546 kW`), while late spring drops to a June trough (`60.7284 kW`).
- **Cross-Meter Pearson Correlation:**
  $$r_{X, Y} = \frac{\sum_{i=1}^{n} (X_i - \bar{X})(Y_i - \bar{Y})}{\sqrt{\sum_{i=1}^{n} (X_i - \bar{X})^2}\sqrt{\sum_{i=1}^{n} (Y_i - \bar{Y})^2}}$$
  Commercial/synchronized meters (`MT_004, MT_005, MT_006, MT_008, MT_011, MT_012`) correlate strongly (`r = 0.71` to `0.89`, peaking at `MT_006–MT_011 = 0.8878`), while meters with distinct operational schedules (`MT_001, MT_003, MT_007`) show weak or negative correlations.
- **Grid-Preserved Autocorrelation ($\text{ACF}(k)$):**
  Computed on the complete hourly Train index with invalid observations kept as `NaN` so lag $k$ strictly equals $k$ real clock hours:
  $$\text{ACF}(k) = \text{Corr}(y_t, y_{t-k})$$
  Across the 15 meters, `lag 1h` ranges from `0.8020` (`MT_009`) to `0.9893` (`MT_007`), `lag 24h` reaches `0.9567` (`MT_015`) and `0.9291` (`MT_007`), and `lag 168h` (same hour last week) reaches `0.9178` (`MT_006`) and `0.9013` (`MT_013` — even where `lag 48h` is only `0.3441`), directly justifying our lag set `{1, 2, 3, 6, 12, 24, 48, 72, 168}`.

---

## 3. Trend vs. Seasonality in Electricity Load

- **Trend:** Long-term slow shifts in baseline demand (e.g., facility expansion, new meters coming online like `MT_012` and `MT_015` in mid-2013, or gradual equipment changes).
- **Seasonality:** Repeating, predictable cycles at fixed periods:
  - **24-hour (diurnal) cycle:** Human wake/work/sleep & lighting schedules.
  - **7-day (weekly) cycle:** Weekday business operations vs weekend reductions.
  - **12-month (annual) cycle:** Seasonal weather, daylight hours, heating/cooling demand.

---

## 4. Calendar Features & Cyclical Encoding Mathematics

### Timestamp Convention
Every row's `timestamp` in `hourly_energy.csv` is the **right endpoint** of `(timestamp - 1h, timestamp]`. To map every interval to the actual clock period when electricity was consumed, we define:
$$\text{consumption\_ts} = \text{timestamp} - 1\text{ hour}$$
Thus `2014-01-01 00:00:00` maps to `2013-12-31 23:00:00` (`hour = 23`, `month = 12`, `split = "train"`).

### Why Cyclical Sine/Cosine Encoding?
Raw integer `hour` jumps from `23` back to `0`, making `23` and `0` appear maximally distant (`|23 - 0| = 23`) despite being 1 hour apart. Mapping a periodic feature $x \in \{0, \dots, P - 1\}$ with period $P$ onto the unit circle:
$$x_{\sin} = \sin\!\left(\frac{2\pi x}{P}\right), \qquad x_{\cos} = \cos\!\left(\frac{2\pi x}{P}\right)$$
gives:
1. **Smooth wrap-around continuity:** Distance between `hour = 23` and `hour = 0` equals distance between `hour = 0` and `hour = 1`.
2. **Unit norm:** $x_{\sin}^2 + x_{\cos}^2 = 1$ everywhere.
3. **Unique 2D representation:** Why *both* $\sin$ and $\cos$? Because $\sin$ alone is non-injective (e.g., $\sin(2\pi \cdot 3/24) = \sin(2\pi \cdot 9/24)$), whereas $(\sin \theta, \cos \theta)$ uniquely identifies every angle $\theta \in [0, 2\pi)$.

We retain **both** raw integer calendar features (great for tree splits like `hour >= 18`) and cyclical pairs (`hour_sin/cos` with $P=24$, `weekday_sin/cos` with $P=7$, `month_sin/cos` using $(month - 1)/12$ with $P=12$).

---

## 5. Lag Features, Rolling Statistics & Pandas Mechanics

### Core Pandas Methods Used
- **`groupby("meter_id", observed=True, sort=False)`:** Partitions the panel by customer meter so sequential operations never cross from `MT_001`'s 2014 tail into `MT_002`'s 2011 head.
- **`shift(k)`:** Moves values down by $k$ rows within each group (`lag_k` at row $t$ equals masked historical load at $t - k$).
- **`rolling(window=w, min_periods=p)`:** Computes statistics over the trailing $w$ rows. **Crucially, we call `shift(1)` per meter *before* `.rolling(...)`** so `load_kw[t]` never enters its own rolling mean, std, min, or max!
- **`transform()` vs `rolling()`:** `groupby(...).transform(func)` returns a Series aligned 1-to-1 with the original DataFrame index; for `rolling()`, chaining `.reset_index(level=0, drop=True)` achieves the same aligned index cleanly without leaking across groups.

### Missing-History Handling (`min_periods` & XGBoost)
- Before shifting/rolling, any row with `is_valid_target == False` (pre-activation, incomplete `<4`, or DST transition date) is masked to `NaN` so anomalous DST spikes ($2\times$ in Oct, $0$ in Mar) never corrupt lags.
- Rolling windows require at least `min_periods = max(2, window // 2)` (50% historical coverage, e.g., `12` for `24h` and `84` for `168h`).
- **Why keep rows with partial missing lags?** Gradient boosted trees (XGBoost) learn optimal default split directions for `NaN` values. Requiring only `lag_1h` to be non-missing preserves `365,392` eligible rows (`234,742` train, `64,785` val, `65,865` test) rather than discarding thousands of valid hours after activations or DST exclusions.

---

## 6. Chronological Splitting & Forecasting Paradigm

- **Paradigm:** **One-hour-ahead rolling forecasting** — at forecast origin $t - 1\text{h}$, we predict mean kW over $(t - 1\text{h}, t]$ using observed valid loads up through $t - 1\text{h}$ and deterministic calendar attributes of the target hour. *(This is **not** fixed-origin multi-month forecasting, where `lag_1h` would not be available months ahead.)*
- **Splits (never randomly shuffled):**
  - `pre_train`: `< 2012-01-01` (`131,400` rows, `0` eligible)
  - `train`: `2012-01-01` to `2013-12-31` (`263,160` total, `234,742` eligible)
  - `validation`: `2014-01-01` to `2014-06-30` (`65,160` total, `64,785` eligible)
  - `test`: `2014-07-01` to `2014-12-31` (`66,240` total, `65,865` eligible)

---

## 7. Time & Space Complexity

Let $R = 525,960$ be the hourly panel rows, $M = 15$ meters, $L = 9$ lags, and $W = 5$ rolling windows:
- **Validation & sorting:** $\mathcal{O}(R \log R)$ time, $\mathcal{O}(R)$ memory.
- **Calendar & cyclical features:** $\mathcal{O}(R)$ vectorized trigonometric operations.
- **Lag features:** $\mathcal{O}(L \cdot R)$ time and $\mathcal{O}(L \cdot R)$ memory.
- **Rolling statistics:** Pandas sliding window Cython engine runs in $\mathcal{O}(R)$ amortized per statistic ($\mathcal{O}((W + 6) \cdot R)$ overall).
- **In-memory size of `features.csv` (`525,960 × 43`):** `66.7126 MiB` (`float32` + `int8`/`int16` + `category` + `bool`); full pipeline runtime: `4.6194 seconds`.

---

## 8. Viva & Technical Interview Questions (Module 3 — 16 Q&As)

1. **Why must model-development EDA strictly exclude validation and test periods?**  
   *Answer:* Exploring test demand patterns biases feature selection, lag choices, or outlier thresholds toward test-set idiosyncrasies (human/meta leakage), inflating offline metrics that won't generalize to unseen future periods.

2. **How do you compute autocorrelation accurately when some timestamps are invalid (`NaN`)?**  
   *Answer:* Keep the complete uniform 1-hour grid and set invalid entries to `NaN` rather than dropping rows. Dropping rows collapses gaps so `shift(24)` would compare hours >24h apart; preserving `NaN`s computes pairwise correlations at exact clock offsets.

3. **Why does `bool("False")` evaluate to `True` in Python, and how did we prevent it when reading CSVs?**  
   *Answer:* Any non-empty string in Python is truthy (`bool("False") == True`). We read boolean columns as strings first and explicitly map `{"true": True, "false": False, "1": True, "0": False}`, raising a `ValueError` on unexpected tokens.

4. **Explain why `2014-01-01 00:00:00` belongs to the `train` split rather than `validation`.**  
   *Answer:* Under right-endpoint aggregation `(t - 1h, t]`, `2014-01-01 00:00:00` averages consumption from `2013-12-31 23:15` through `2014-01-01 00:00`, which occurred in December 2013 (`train`). Subtracting `1 hour` before assigning splits aligns every midnight boundary cleanly.

5. **Why encode `hour`, `day_of_week`, and `month` using both `sin` and `cos`?**  
   *Answer:* A single trigonometric function maps two distinct angles to the same value (e.g., $\sin(\pi/4) = \sin(3\pi/4)$). The 2D pair $(\sin \theta, \cos \theta)$ uniquely encodes every point on the unit circle while preserving cyclic wrap-around continuity ($23 \leftrightarrow 0$).

6. **Do tree-based models like XGBoost even benefit from cyclical encodings if they already have raw `hour`?**  
   *Answer:* Trees can isolate `hour == 23` and `hour == 0` separately, so raw `hour` often suffices for deep trees; however, cyclical features help shallower trees/linear/distance-based models capture smooth diurnal transitions with fewer splits and keep the feature pipeline model-agnostic.

7. **How does `groupby("meter_id")["load"].shift(k)` prevent cross-meter contamination?**  
   *Answer:* Without `groupby`, `shift(1)` at the first row of `MT_002` would pull the final December 2014 reading of `MT_001`! Grouping forces each meter's first $k$ rows to receive `NaN`.

8. **Why must you call `shift(1)` *before* `rolling()` for forecasting features?**  
   *Answer:* Pandas `.rolling(w)` includes the current row $t$ (`[t - w + 1, ..., t]`). Calling `rolling().mean()` directly on `load_kw` leaks the target `load_kw[t]` into its own predictor, causing near-zero training error and catastrophic production failure.

9. **Why did we mask `~is_valid_target` observations (including DST rows) to `NaN` *before* computing lags and rolling windows?**  
   *Answer:* October DST rows contain $2\times$ doubled consumption and March DST rows contain $0$-padded values. If left unmasked, those artificial distortions propagate into `lag_1h`, `lag_24h`, `lag_168h`, and `rolling_max_24h` for subsequent valid hours.

10. **What is the difference between one-hour-ahead rolling forecasting and fixed-origin multi-horizon forecasting?**  
    *Answer:* In one-hour-ahead rolling forecasting, actual load at $t - 1\text{h}$ is known before predicting $t$. In fixed-origin multi-month forecasting (predicting 6 months ahead all at once), `lag_1h` is unknown beyond horizon 1 and would require recursive predictions or dropping short lags.

11. **Why didn't we drop every row where `lag_168h` is `NaN`?**  
    *Answer:* Dropping any row with a missing 7-day lag wastes ~4,500 valid hours (right after meter activation or DST transitions). XGBoost learns native missing-value split directions, so we only require `lag_1h` to be present.

12. **What is a `MODEL_FEATURE_ALLOWLIST` and why is it safer than a blocklist?**  
    *Answer:* A blocklist risks accidentally passing newly added metadata or target-derived columns into `model.fit()`. An explicit allowlist enumerates only verified leakage-free predictors and asserts zero overlap with `FORBIDDEN_LEAKAGE_COLUMNS`.

13. **Why is `rolling_mean_168h` missing on fewer total rows (`159,713`) than `lag_1h` (`160,484`) across the full dataset?**  
    *Answer:* `lag_1h` is `NaN` immediately after any single missing/DST hour (`t` is valid, `t - 1` is `NaN`), whereas `rolling_mean_168h` uses `min_periods=84` (still has $\ge 84$ valid observations inside `[t-168, t-1]` even right after a 24h DST day!). On `is_model_eligible` rows (`lag_1h.notna()`), `lag_1h` has `0` missing and `rolling_mean_168h` has `1,245` missing.

14. **Why should you never run `StandardScaler().fit_transform(full_df)` before splitting?**  
    *Answer:* Computing global mean and variance across train + val + test leaks future demand scale and extreme peaks into training features. (Tree models like XGBoost are scale-invariant anyway; if scaling is needed for linear/neural/anomaly models, fit strictly on `train` only.)

15. **How do you verify programmatically in tests that target leakage cannot occur?**  
    *Answer:* Perturb `load_kw[t]` to an extreme value (e.g., `888,888.0`) and assert that every single column in `MODEL_FEATURE_ALLOWLIST` at row `t` remains bit-for-bit identical.

16. **In `eda.py`, why did `MT_013` have `ACF(48h) = 0.3441` yet `ACF(168h) = 0.9013`?**  
    *Answer:* A customer with strong weekday-vs-weekend differences (e.g., Friday vs Sunday = 48h apart) has lower 2-day correlation, while comparing the exact same day and hour one week earlier (`168h`) captures nearly identical operational schedules.
