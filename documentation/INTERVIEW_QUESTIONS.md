# PowerGrid Intelligence — 50 Technical Interview & Viva Questions

---

## Section A: Data Engineering & Preprocessing (Q1–Q10)

1. **Why use two-pass selective column loading (`nrows=0` + `usecols` + `float32`) on `LD2011_2014.txt`?**  
   `LD2011_2014.txt` has 371 columns (~678 MB). Pass 1 reads only the header line; Pass 2 tells Pandas' C parser to tokenize only the 15 target meters in `float32`, keeping memory at `9.10 MB` instead of `>400 MB`.
   - *Follow-up:* Why didn't `float32` reduce total DataFrame RAM by exactly 50% vs `float64` (`9.10 MB` vs `17.12 MB`, `46.87%`)? Because `timestamp` (`datetime64[us]`, 8 bytes/row $\approx 1.07\text{ MB}$) stays 64-bit in both runs.

2. **Why does UCI `LD2011_2014.txt` require `resample("1h", closed="right", label="right")`?**  
   Raw timestamps are hour-ending (`00:15, 00:30, 00:45, 01:00` belong to hour `01:00`). Default `closed="left", label="left"` splits the first hour to 3 points and strands `2015-01-01 00:00:00` into a 1-row `35,065`th bucket instead of exact `35,064` hours.

3. **Why take the `mean()` of four 15-minute `kW` readings rather than `sum()`?**  
   kW is power (rate). Four 15-minute slots ($\Delta t = 0.25\text{ h}$) sum to $\sum 0.25 P_i = \frac{1}{4}\sum P_i = \text{mean}(P)$ kWh = $\bar{P}$ kW. Summing inflates demand by $4\times$.

4. **How did you separate pre-activation zeros from legitimate post-activation zeros?**  
   Meters `MT_001`–`MT_011, MT_013, MT_014` start `2012-01-01 00:15`, `MT_015` starts `2013-06-04 14:45`, and `MT_012` starts `2013-08-29 14:15`. Leading zeros before each meter's first non-DST positive reading (`633,810` 15-min rows) become `NaN` (`is_active=False`), while `17,045` post-activation zeros (`2,789` hourly) are preserved as `0.0`.
   - *Follow-up:* Why did `MT_015`'s activation hour `2013-06-04 15:00` become invalid despite `is_active=True`? Only 2 of 4 quarter-hour readings (`14:45, 15:00`) were active, failing `valid_readings == 4`.

5. **How does the UCI dataset handle Portuguese Daylight Saving Time in March and October?**  
   It forces 96 rows/day in local time (`Europe/Lisbon`): March `01:00–01:45` is zero-padded (`2014-03-30` all 15 meters zero, plus `02:00` spillover in `MT_003/MT_014`), while October `01:00–01:45` doubles up (~$2\times$ nocturnal load). We conservatively flag the 8 actual transition dates (`2,880` rows) as `is_dst_affected=True`, `is_valid_target=False`.

6. **Why did Module 3 fix `dst_transition_dates` in `preprocessing_report.json`?**  
   `2015-01-01 00:00:00` pulled year `2015` into `years`, reporting `2015-03-29` and `2015-10-25` even though they lay outside the dataset. Filtering `ts_min_date <= d <= ts_max_date` fixed it without altering preprocessing counts.

7. **Why preserve invalid (`NaN`) rows in `hourly_energy.csv` instead of dropping them?**  
   Dropping rows destroys uniform 1-hour spacing so `shift(24)` would look across >24 real hours. Keeping the `525,960`-row grid preserves exact lag offsets.

8. **How do duplicate timestamps get handled in `validate_and_prepare_15min_data`?**  
   Identical duplicates are collapsed deterministically (`keep="first"`), while conflicting readings at the same timestamp raise a `ValueError` via vectorized `groupby("timestamp")[meters].nunique(dropna=False)`.

9. **Why is `bool("False") == True` a real CSV hazard, and how did we prevent it?**  
   In Python any non-empty string is truthy. `parse_strict_bool_series` reads flags as strings and explicitly maps `{"true": True, "false": False, "1": True, "0": False}`, raising `ValueError` on unknown tokens.

10. **Why compute `consumption_ts = timestamp - 1h` for calendar features and splits?**  
    An interval ending at `2014-01-01 00:00:00` represents consumption during `2013-12-31 23:00–24:00` (`hour=23`, `Dec 2013`, `train` split). Subtracting 1 hour attributes every midnight boundary accurately.

---

## Section B: EDA & Feature Engineering (Q11–Q20)

11. **Why restrict model-development EDA strictly to `Jan 2012 – Dec 2013` (`Train`)?**  
    Exploring validation/test distributions leaks future demand characteristics into human feature-selection decisions. Only data quality completeness counts span all 4 years.

12. **How did you compute autocorrelation on `Train` without lag-offset distortion?**  
    On the complete 1-hour grid with `~is_valid_target` masked to `NaN`, pairwise `series.corr(series.shift(k))` guarantees lag `k` is strictly `k` real clock hours.

13. **Why encode `hour`, `day_of_week`, and `month` using both `sin` and `cos`?**  
    A single sine wave maps two distinct hours to equal values (e.g., $\sin(3\pi/12) = \sin(9\pi/12)$); the pair $(\sin\theta, \cos\theta)$ gives a unique 2D point on the unit circle with continuous `23 -> 0` wrap-around.

14. **Why must `shift(1)` precede `rolling()` when creating rolling means/stds?**  
    Pandas `.rolling(w)` includes current row $t$. Calling `shift(1)` grouped by `meter_id` first guarantees current `load_kw[t]` never enters its own predictors.

15. **Why mask `~is_valid_target` (including DST rows) to `NaN` *before* computing lags?**  
    Otherwise October's $2\times$ DST spike or March's $0$ drop leaks into `lag_1h`, `lag_24h`, `lag_168h`, and `rolling_max_24h` for subsequent normal hours.

16. **Why retain rows with missing `lag_168h` instead of calling `.dropna()`?**  
    Dropping rows missing `lag_168h` discards `4,521` valid observations right after activations/DST; XGBoost learns native missing-value split routing, so only `lag_1h` non-missing is required (`365,392` eligible rows).

17. **What is the difference between one-hour-ahead rolling forecasting and fixed-origin forecasting?**  
    One-hour-ahead rolling assumes actual load up through $t - 1\text{h}$ (`lag_1h`) is observed at forecast time; fixed-origin 6-month forecasting cannot use actual `lag_1h` without recursive prediction.

18. **Why use `MODEL_FEATURE_ALLOWLIST` + `FORBIDDEN_LEAKAGE_COLUMNS`?**  
    An explicit allowlist guarantees newly added metadata (`split`, `is_valid_target`, `load_kw`) can never accidentally enter `X_train`, verified by unit test perturbation of `load_kw[t]`.

19. **Explain why `MT_013` had `ACF(48h) = 0.3441` yet `ACF(168h) = 0.9013`.**  
    Strong day-of-week schedule differences cause 48h offsets (e.g., weekday vs weekend) to diverge, whereas 168h compares the exact same weekday and hour one week prior.

20. **Why did `train` have `234,742` eligible rows while `eda` had `234,811` valid train rows?**  
    `69` valid train rows lacked `lag_1h` (immediately following meter activation or DST-excluded dates) and were kept in EDA but excluded from `is_model_eligible`.

---

## Section C: XGBoost Forecasting & Evaluation (Q21–Q30)

21. **Derive XGBoost's optimal leaf weight $w_j^*$ and split gain formula.**  
    Minimizing $G_j w_j + \frac{1}{2}(H_j + \lambda)w_j^2$ gives $w_j^* = -G_j / (H_j + \lambda)$, and split gain is $\frac{1}{2}\left[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma$ (with L1 soft-thresholding when $\alpha > 0$).

22. **Why does XGBoost use second-order Hessians $h_i$ instead of only first-order gradients?**  
    Newton curvature scales step sizes automatically per leaf, giving closed-form leaf weights and curvature-weighted `min_child_weight` regularization.

23. **Why did `cfg_03_deep_d8_reg` beat `cfg_01_initial_d6` and `cfg_08_log1p_d6`?**  
    Depth 8 with `lr=0.03`, `min_child_weight=10`, and `reg_lambda=2.0` captured meter-specific interactions (`Val MAE 4.6422 kW`) without overfitting; `log1p` achieved better relative error (`Val MAPE 9.494%`) but worse kW MAE (`4.7501 kW`) due to Jensen's inequality bias on `expm1` and lower focus on high-kW meters.

24. **Why did Test MAPE (`10.5069%`) miss `<= 6.2%` while Test WAPE (`6.1462%`) was below `6.2%`?**  
    Unweighted MAPE gives equal weight to tiny meters (`MT_001`: `MAE = 0.95 kW`, `MAPE = 50.82%`), whereas WAPE weights errors by actual kW volume. We report both honestly without substituting WAPE for MAPE.

25. **Why never add $\epsilon = 10^{-6}$ to MAPE's denominator for zero-load observations?**  
    Dividing a `1 kW` error by $10^{-6}$ yields a $10^8\%$ error that distorts the entire dataset average based solely on an arbitrary constant.

26. **Why did Persistence (`lag_1h`, MAE `8.07 kW`) beat Daily Seasonal (`lag_24h`, MAE `9.27 kW`)?**  
    At a 1-hour horizon, `t - 1h` captures immediate weather, occupancy, and ongoing facility state better than 24 hours earlier (which also crosses weekday/weekend shifts).

27. **Why evaluate baselines with `lag_1h` fallback alongside standalone available-only metrics?**  
    Without fallback, seasonal baselines skip ~360 transition rows and would be evaluated on easier subsets than XGBoost (`65,865` rows).

28. **Why does `tree_method="hist"` accelerate training (`11.7s` on `234k × 34`)?**  
    It quantizes continuous features into histogram bins once up front, reducing split search from $\mathcal{O}(n \log n)$ sorts to $\mathcal{O}(\#\text{bins})$ integer scans.

29. **Why is `save_model` JSON reload parity (`max_abs_diff = 0.0`) important?**  
    Verifies `feature_names_in_` ordering and `best_iteration = 944` are preserved identically after serialization.

30. **Why must Module 5 use `validation_predictions.csv` rather than in-sample training residuals?**  
    Training residuals understate real generalization variance; calibrating anomaly thresholds on training residuals causes severe false-positive inflation out of sample.

---

## Section D: Isolation Forest & Multi-Stage Anomaly Detection (Q31–Q40)

31. **How does Isolation Forest isolate anomalies mathematically?**  
    Random axis-aligned splits isolate sparse anomalies near tree roots (short path $h(\mathbf{x})$). Normalized score $s(\mathbf{x}, \psi) = 2^{-E[h(\mathbf{x})]/c(\psi)}$ uses BST expected path length $c(\psi) = 2H(\psi-1) - 2(\psi-1)/\psi$; we negate `score_samples()` so higher values = more anomalous.

32. **Why use `max_samples=512` rather than `32,025` in Isolation Forest?**  
    Subsampling mitigates *swamping* and *masking* while keeping trees shallow (`~9` levels) and fitting under `0.3s`.

33. **Why choose Median and MAD over Mean and Standard Deviation for residual scaling?**  
    Median and MAD have a `50%` breakdown point; extreme spikes do not inflate the scale and mask moderate anomalies.

34. **What does the `1.4826` factor in Modified Z-score represent, and how do we handle `MAD = 0`?**  
    $1 / \Phi^{-1}(0.75) \approx 1.4826$ makes MAD consistent with $\sigma$ under normality. Zero-MAD meters use a strictly positive floor (`0.006684 kW`) learned from positive fitting MADs.

35. **Why divide relative residuals by `max(predicted_load, floor)` instead of `actual_load`?**  
    Using `actual_load` explodes near `0 kW` and is undefined on zero-load anomalies; predicted load with a learned floor stays bounded and clean.

36. **Why didn't the semi-synthetic benchmark reach `89%` precision (`27.53%`), even with `89.23%` recall and `97.63%` specificity?**  
    By Bayes' theorem at `1%` prevalence, $\text{FPR} = 2.37\%$ produces `1,548` FPs vs `588` TPs (`588 / 2136 = 27.53%`). Moreover, unmodified UCI rows are assumed negative and likely contain real unlabelled spikes (`MT_001`, `MT_007`, `MT_013`).

37. **How did Stage-2 (`|robust_z| >= 4.0`) cut false positives by `49.41%`?**  
    Restricting Stage 2 to a subset of Stage-1 candidates rejected `1,512` mild-residual IF flags (`3,060 -> 1,548` FPs) on final evaluation.

38. **Why do both Stage 1 and Stage 2 report `PR-AUC = 0.4953`?**  
    PR-AUC evaluates the unchanged continuous `-score_samples()` ranking across all thresholds, whereas Stage 2 applies a binary Z-score cutoff rather than altering the continuous ranking score.

39. **Why disclose that XGBoost used Jan–Jun 2014 validation MAE?**  
    Because forecasting hyperparameters were chosen on Jan–Jun 2014, those residuals aren't 100% independent of forecasting model selection—while Jul–Dec 2014 remains completely held out.

40. **Why must original-data alerts (`1,565` validated) never be called "confirmed theft"?**  
    The UCI dataset has no verified theft/fault labels; alerts are unverified statistical deviations requiring meter/billing inspection.

---

## Section E: PostgreSQL Integration & Streamlit Dashboard (Q41–Q50)

41. **Why skip creating a secondary index on `(meter_id, timestamp)`?**  
    `PRIMARY KEY (meter_id, timestamp)` already creates that composite B-tree index (`32 MB` on `hourly_energy`).

42. **Why did PostgreSQL keep `Seq Scan` on `q3` (`WHERE split = 'test'`) even with an index on `(split, timestamp)`?**  
    `'test'` selects `50.4%` (`65,865 / 130,650`) of the table; sequential page I/O beats random index heap fetches at low selectivity, whereas partial indexes on `validated_alert = TRUE` (`2.38%` selectivity) accelerated `q4` by `9.91×` (`2.804 ms -> 0.283 ms`).

43. **How did Psycopg 3 `COPY` + `TEMP` tables + `ON CONFLICT` achieve fast idempotency?**  
    `COPY` streams `525,960` rows into a transaction-scoped `TEMP` table in seconds, and `INSERT ... ON CONFLICT DO UPDATE` deduplicates cleanly without dropping FKs/indexes (`7.58s` run 1, `8.84s` run 2, identical row counts).

44. **What caused Psycopg 3's `AmbiguousParameter` error on `(:start_ts IS NULL OR ...)` and how was it fixed?**  
    Psycopg 3 uses typed server-side prepared statements; `$n IS NULL` leaves `$n` untyped. Dynamically assembling static `WHERE` predicates only for non-`None` parameters resolved typing and unlocked index plans.

45. **How did we prevent `usecols`/`if_exists="replace"` and `SQL NULL` pitfalls?**  
    Never used `if_exists="replace"` (which destroys constraints); used `COPY ... NULL '\N'` so `NaN` stays `SQL NULL` (`158,453` NULL rows, `0` pre-active zeros).

46. **How does the dashboard enforce read-only safety and SQL injection defense?**  
    All queries use bound SQLAlchemy parameters (`text()`), Page 6 allows only 4 whitelisted queries, and `read_only_connection()` executes `SET TRANSACTION READ ONLY` on every checkout.

47. **How does Historical Forecast Replay prevent target leakage and avoid loading 140 MB `features.csv`?**  
    It queries strictly the prior `168` hours (`timestamp < target_ts`) from `hourly_energy`, builds the 34 `MODEL_FEATURE_ALLOWLIST` features in memory, runs cached `xgboost_forecast.json`, and matches the DB prediction within `2e-06 kW`.

48. **Contrast `@st.cache_resource` vs `@st.cache_data` in `dashboard/services.py`.**  
    `@st.cache_resource` holds shared singleton engines/models; `@st.cache_data(ttl=300, max_entries=64)` caches query DataFrames per filter tuple with a user Refresh button (`st.cache_data.clear()`).

49. **Why use `AppTest` + isolated PostgreSQL test schemas in pytest?**  
    Integration tests create/drop disposable schemas (`test_powergrid_*`) so `public`'s 722,496 rows are never modified, and `AppTest` verifies all 7 pages and widget callbacks headlessly.

50. **What security and engineering changes are needed before deploying this prototype to production?**  
    Replace local trust auth (`password_configured=false`) with SCRAM-SHA-256 + SSL/TLS, create a least-privilege read-only DB role, add auth/HTTPS reverse proxy, use verified industrial ground-truth labels, and add monitoring/alerting pipelines.
