# Module 5: Isolation Forest Anomaly Detection & Multi-Stage Statistical Validation

**Project:** PowerGrid Intelligence — AI-Based Electricity Load Forecasting and Intelligent Anomaly Detection System  
**Modules:** [`src/anomaly_detection.py`](../src/anomaly_detection.py), [`src/anomaly_benchmark.py`](../src/anomaly_benchmark.py), [`src/optimization.py`](../src/optimization.py)  
**Test Suites:** [`tests/test_anomaly_detection.py`](../tests/test_anomaly_detection.py), [`tests/test_anomaly_benchmark.py`](../tests/test_anomaly_benchmark.py), [`tests/test_optimization.py`](../tests/test_optimization.py)  
**Artifacts:** [`models/isolation_forest.joblib`](../models/isolation_forest.joblib), [`models/anomaly_metadata.json`](../models/anomaly_metadata.json), [`results/anomaly_metrics.json`](../results/anomaly_metrics.json), `results/anomaly_predictions.csv`, [`results/anomaly_experiments.csv`](../results/anomaly_experiments.csv), [`results/meter_wise_anomaly_metrics.csv`](../results/meter_wise_anomaly_metrics.csv), `results/anomaly_alerts.csv`, `results/anomalies/*.png`

---

## 1. Architecture & Chronological Design

Module 5 decouples **model fitting**, **threshold calibration**, and **final evaluation** across strict chronological windows using right-endpoint consumption timestamps (`timestamp - 1h`):

| Period | Consumption Window | Rows | Purpose |
| :--- | :--- | ---: | :--- |
| **Detector Fitting** | Jan 1 – Mar 31, 2014 | 32,025 | Fit per-meter median residual, MAD, scale floors, and Isolation Forest (`score_quantile=0.97`). |
| **Calibration** | Apr 1 – Jun 30, 2014 | 32,760 | Semi-synthetic benchmark (`seed=101`, `1.0012%` anomalies) to select Stage-2 `|robust_z|` threshold. |
| **Final Evaluation** | Jul 1 – Dec 31, 2014 | 65,865 | Frozen evaluation on semi-synthetic benchmark (`seed=202`, `1.0005%` anomalies) + separate unlabelled monitoring. |

> **Important Leakage Disclosure:** Module 4 selected the XGBoost forecasting model (`cfg_03_deep_d8_reg`) using Jan–Jun 2014 validation MAE. Consequently, Jan–Jun 2014 residuals are *not* fully independent of forecasting hyperparameter selection, whereas Jul–Dec 2014 residuals remain strictly held-out from both forecasting tuning and anomaly calibration.

---

## 2. Anomaly Types & Residual-Based Detection

- **Unsupervised Learning:** Learning structure or rarity directly from unlabelled features without ground-truth anomaly labels during fitting.
- **Point Anomalies:** Single hourly readings sharply deviating from expectation (e.g., sudden equipment fault or meter spike).
- **Contextual Anomalies:** Readings abnormal *only given context* (e.g., `60 kW` at 3:00 AM is anomalous for a meter that normally consumes `5 kW` overnight, even if `60 kW` is normal at noon!).
  - **Why Residual-Based Detection Works:** XGBoost already models time-of-day, day-of-week, seasonality, and recent lags (`predicted_load_kw`). Taking $r_t = y_t - \hat{y}_t$ removes expected contextual variation, turning contextual load anomalies into clear point anomalies in residual space!
- **Collective Anomalies:** Sequences of individually mild points forming an unusual multi-hour or multi-day pattern (outside the isolated point-corruption scope of Module 5's semi-synthetic benchmark).

---

## 3. Isolation Forest Mathematics

Unlike density- or distance-based detectors ($\mathcal{O}(n^2)$), **Isolation Forest** (Liu, Ting & Zhou, 2008) isolates anomalies directly via random axis-aligned partitions:

1. **Random Isolation Trees (iTrees):** For a subsample of size $\psi$ (`max_samples = 256` or `512`), recursively pick a random feature $q$ and a random split threshold $p \in [\min(x_q), \max(x_q)]$ until each point is isolated or tree height hits $\lceil \log_2 \psi \rceil$.
   - **Intuition:** Anomalies lie in sparse regions far from the main cluster, so random cuts isolate them near the root (short path length $h(\mathbf{x})$), whereas dense normal points require many splits (long path length).
2. **Harmonic Numbers & Expected Path Length $c(\psi)$:**
   Because an iTree has the same structure as an unsuccessful search in a Binary Search Tree (BST) of $\psi$ points, the average path length of an unsuccessful BST search is:
   $$c(\psi) = \begin{cases} 2 H(\psi - 1) - \dfrac{2(\psi - 1)}{\psi}, & \psi > 2 \\ 1, & \psi = 2 \\ 0, & \psi < 2 \end{cases}$$
   where $H(k) = \ln(k) + \gamma$ ($\gamma \approx 0.5772156649$, Euler–Mascheroni constant) is the $k$-th harmonic number.
3. **Normalized Anomaly Score:**
   $$s(\mathbf{x}, \psi) = 2^{-\frac{E[h(\mathbf{x})]}{c(\psi)}} \in (0, 1]$$
   - If $E[h(\mathbf{x})] \ll c(\psi)$ (short path) $\implies s \to 1$ (strong anomaly).
   - If $E[h(\mathbf{x})] \approx c(\psi)$ $\implies s \approx 0.5$ (normal).
   - If $E[h(\mathbf{x})] \gg c(\psi)$ $\implies s \to 0$ (deep inside dense core).
4. **Scikit-Learn Conventions:**
   - `model.score_samples(X)` returns the **negative** average anomaly score $-s(\mathbf{x}, \psi) \in [-1, 0)$ (so *lower* = more anomalous).
   - `model.decision_function(X)` shifts `score_samples(X)` by an offset so `< 0` means anomaly.
   - **Our Convention:** We compute `-model.score_samples(X)` so **higher values strictly represent more anomalous observations**, and threshold Stage 1 at the fitting-period `97th` percentile (`0.589059`).

---

## 4. Robust Meter-Wise Normalization (Median & MAD)

Standard mean and standard deviation ($\mu, \sigma$) are easily distorted by extreme spikes. We instead compute per-meter **Median** and **Median Absolute Deviation (MAD)** strictly on `Jan–Mar 2014` fitting residuals:
$$\tilde{r}_m = \operatorname{median}(r_{m, \text{fit}}), \qquad \operatorname{MAD}_m = \operatorname{median}(|r_{m, \text{fit}} - \tilde{r}_m|)$$
To align MAD with standard deviation for Gaussian errors ($\sigma \approx 1.4826 \cdot \operatorname{MAD}$ where $1 / \Phi^{-1}(0.75) \approx 1.4826$), the **Modified Z-score** (Iglewicz & Hoaglin, 1993) is:
$$Z_{\text{rob}, t} = \frac{0.6745 \, (r_t - \tilde{r}_m)}{\max(\operatorname{MAD}_m, \, \delta_{\text{floor}})} = \frac{r_t - \tilde{r}_m}{1.4826 \cdot \max(\operatorname{MAD}_m, \, \delta_{\text{floor}})}$$
- **Zero-MAD Protection:** $\delta_{\text{floor}}$ is learned strictly from positive fitting MADs (`max(1e-4, 0.05 * min(positive_MADs)) = 0.006684 kW`), preventing division by zero if a constant meter appears.
- **Bounded Relative Residual Feature:** Instead of dividing by $y_t$ (which explodes when $y_t = 0$), we compute $|r_t| / \max(\hat{y}_t, \text{pred\_floor}_m)$ using the forecast $\hat{y}_t$ and a positive floor learned from fitting data.

---

## 5. Multi-Stage Validation, Metrics & Semi-Synthetic Evaluation

### Confusion Matrix & Metrics
- $\text{Precision} = \frac{TP}{TP + FP}$, $\quad \text{Recall} = \frac{TP}{TP + FN}$, $\quad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$, $\quad \text{FPR} = \frac{FP}{FP + TN}$.
- **PR-AUC (`average_precision_score`):** Evaluates continuous `-score_samples()` ranking without fixing a single cutoff—critical under extreme class imbalance (`~1%` anomaly prevalence), where ROC-AUC can look misleadingly optimistic due to massive $TN$.
- **False Alarm Reduction (FAR):** $\frac{FP_{\text{base}} - FP_{\text{opt}}}{FP_{\text{base}}} \times 100\%$.
- **Recall Difference:** $(\text{Recall}_{\text{opt}} - \text{Recall}_{\text{base}}) \times 100$ percentage points.

### Why Multi-Stage Statistical Validation Works (and Base-Rate Reality)
- **Stage 1 (Isolation Forest)** captures multivariate patterns across residual magnitude, relative error, and load regime, flagging `3,684` alerts (`3,060` FP) on the final benchmark (`Recall = 94.69%`, `Precision = 16.94%`).
- **Stage 2 (`|robust_z_score| >= 4.0`, calibrated on Apr–Jun 2014)** ensures every flagged alert also exhibits a statistically extreme meter-normalized deviation, cutting final benchmark false positives from `3,060` to `1,548` (**`49.41%` false alarm reduction**) and raising precision from `16.94%` to `27.53%` (`F1: 0.2874 -> 0.4208`, `Recall = 89.23%`).
- **Why benchmark precision is `27.53%` rather than `>= 89%`:** First, at `1%` prevalence (`659` positives vs `65,206` negatives), even a `2.37%` false positive rate generates `1,548` FPs (`588 / (588 + 1548) = 27.53%`). Second, unmodified UCI observations are *assumed negative* for benchmarking, not verified normal—meaning real unlabelled spikes in Jul–Dec 2014 (e.g., on noisy meters `MT_001`, `MT_007`, `MT_010`, `MT_013`) count as "false positives" in the benchmark, whereas stable large meters achieve high precision (`MT_004: 89.83%`, `MT_006: 84.00%`, `MT_011: 83.33%`, `MT_015: 84.31%`).

### Model Serialization & Security
- `IsolationForest` is saved via `joblib.dump(..., compress=3)` to [`models/isolation_forest.joblib`](../models/isolation_forest.joblib) (`800K`) with exact reload verification (`max_abs_score_diff = 0.0`). Because `joblib`/pickle deserialization can execute arbitrary code on untrusted files, **only load locally generated, trusted artifacts**.

---

## 6. Technical Interview & Viva Questions (22 Q&As)

1. **Why detect anomalies on forecasting residuals ($y_t - \hat{y}_t$) rather than raw load $y_t$ directly?**  
   *Answer:* Raw load varies hugely by hour, weekday, season, and meter (`1.7 kW` vs `257 kW`). A `50 kW` spike at 3 AM is normal at noon but anomalous overnight; residuals remove expected predictable context so anomalies stand out uniformly.

2. **Explain how Isolation Forest isolates anomalies without computing distances or densities.**  
   *Answer:* It builds random binary space-partitioning trees. Points far from dense clusters require far fewer random splits (shorter root-to-leaf path length $h(\mathbf{x})$) to become isolated in their own leaf, running in $\mathcal{O}(t \psi \log \psi)$ fit time and $\mathcal{O}(t \log \psi)$ scoring time.

3. **What is the mathematical role of $c(n)$ in $s(x, n) = 2^{-E(h(x))/c(n)}$?**  
   *Answer:* $c(n) = 2H(n-1) - 2(n-1)/n$ is the expected path length of an unsuccessful BST search on $n$ items, normalizing raw path lengths across different subsample sizes $\psi$ so scores always map cleanly to $(0, 1]$ with $0.5$ as the neutral baseline.

4. **Why do we negate `IsolationForest.score_samples(X)` in this project?**  
   *Answer:* Scikit-learn's `score_samples()` returns negative anomaly scores (lower = more anomalous). Negating it (`-score_samples()`) aligns with standard ranking/PR-AUC conventions where higher scores indicate greater anomaly likelihood.

5. **Why is `max_samples=256` or `512` often *better* than using all `32,025` rows in Isolation Forest?**  
   *Answer:* Subsampling prevents **swamping** (normal points near anomalies getting isolated early) and **masking** (large clusters of anomalies hiding inside dense sub-regions), while keeping tree depth compact and training under `0.3s`.

6. **Why use Median and MAD instead of Mean and Standard Deviation for residual normalization?**  
   *Answer:* Sample mean and standard deviation have a `0%` breakdown point—a single extreme outage or spike inflates $\sigma$, masking moderate anomalies! Median and MAD have a `50%` breakdown point, resisting outliers cleanly.

7. **Where does the constant `1.4826` (or `0.6745`) in the Modified Z-score come from?**  
   *Answer:* For $Z \sim \mathcal{N}(0, 1)$, $\operatorname{MAD} = \Phi^{-1}(0.75) \approx 0.67449$, so $1 / 0.67449 \approx 1.4826$ scales MAD to match $\sigma$ under Gaussian noise.

8. **How do you handle a meter whose fitting-period residuals yield `MAD = 0`?**  
   *Answer:* Division by zero would yield `inf`/`NaN`. We learn a strictly positive scale floor from positive fitting MADs (`max(1e-4, 0.05 * min(positive_MADs))`), keeping `Z_rob` finite without peeking at test data.

9. **Why avoid percentage residual $(y_t - \hat{y}_t)/y_t$ as an anomaly detector feature?**  
   *Answer:* When actual load $y_t$ is `0.0` or near-zero standby, the percentage residual explodes or becomes undefined. Using `|residual| / max(predicted_load, floor)` keeps the denominator bounded and independent of corrupted current actuals.

10. **Why is our Stage-2 detector constrained to be a subset of Stage-1 candidate alerts (`validated = candidate & (|Z| >= tau)`)?**  
    *Answer:* Enforcing `validated <= candidate` guarantees Stage 2 can only *filter out* weak Stage-1 false positives rather than introducing unrelated alerts, enabling an unambiguous false-alarm reduction (`49.41%`) vs recall-loss (`-5.46 pp`) trade-off comparison.

11. **Why use Precision–Recall AUC (`average_precision_score`) instead of ROC-AUC for anomaly detection?**  
    *Answer:* At `1%` anomaly prevalence, 99% of observations are negative; ROC's False Positive Rate divides by `65,206`, hiding thousands of false alarms! PR-AUC focuses directly on minority-class Precision vs Recall.

12. **Explain the base-rate fallacy behind `27.53%` benchmark precision despite `89.23%` recall and `97.63%` specificity.**  
    *Answer:* By Bayes' rule, when prevalence $P(A) = 0.01$, $\text{FPR} = 0.0237$, and $\text{Recall} = 0.8923$:
    $$\text{Precision} = \frac{0.01 \times 0.8923}{0.01 \times 0.8923 + 0.99 \times 0.0237} \approx 0.275$$
    Low base rate magnifies even a small `2.4%` false-positive rate into more FPs than TPs.

13. **Why must calibration and final evaluation use *different* random seeds (`101` vs `202`) for semi-synthetic injection?**  
    *Answer:* Reusing the same random seed or index pattern across calibration and evaluation could let threshold calibration overfit specific random anomaly draws; independent seeds ensure unbiased out-of-sample evaluation.

14. **Why must negative-drop injection guarantee `injected_load >= 0` and `injected_load != original_load`?**  
    *Answer:* Physical power cannot be negative (`>= 0.0 kW`), and subtracting from an already-`0.0 kW` row produces zero change—which would inject a fake "positive" label onto an unmodified point!

15. **What is a key limitation of our semi-synthetic benchmark?**  
    *Answer:* It corrupts isolated current observations against fixed precomputed forecasts without regenerating subsequent `lag_1h` / `rolling_*` features; therefore, multi-hour cascading drift or persistent theft streaks behave differently in live closed-loop operation.

16. **Why must Jan–Mar fitting data remain *unmodified* (no injected anomalies during fitting)?**  
    *Answer:* Isolation Forest is an unsupervised model calibrated on normal operating residuals; injecting synthetic spikes into fitting data would shift the 97th-percentile threshold upward and normalize anomalies.

17. **Why disclose that XGBoost was tuned on Jan–Jun 2014 validation MAE?**  
    *Answer:* Because XGBoost hyperparameters were selected using Jan–Jun 2014 errors, Jan–Jun 2014 residuals could slightly understate true generalization error compared to the completely untouched Jul–Dec 2014 period.

18. **Why can't we claim `precision` or "confirmed power theft" on `results/anomaly_alerts.csv`?**  
    *Answer:* The public UCI dataset has zero ground-truth theft or fault labels. Alerts on unmodified data (`1,565` validated alerts) are strictly *unverified statistical deviations* requiring field/billing audit—they could also reflect holidays, sudden weather shifts, or legitimate operational changes.

19. **Why did `MT_004` reach `89.83%` benchmark precision while `MT_001` had `5.98%`?**  
    *Answer:* `MT_004` has a very predictable commercial schedule (`R² = 0.933`), so unmodified residuals are tight and injected anomalies stand out cleanly. `MT_001` operates at tiny erratic loads with frequent unlabelled standby spikes in Jul–Dec 2014, generating high unlabelled alert counts.

20. **How do you prevent test-set leakage during multi-stage Z-threshold selection?**  
    *Answer:* Evaluate candidate thresholds (`2.0..4.0`) strictly on `Apr–Jun 2014` calibration data, freeze the winning threshold (`4.0`), and run it only once on `Jul–Dec 2014`.

21. **Why save `meter_residual_statistics` inside `anomaly_metadata.json` alongside `isolation_forest.joblib`?**  
    *Answer:* At inference time, a new single observation must be normalized using the *exact* fitting-period `median_residual_kw` and `effective_scale_kw`—never recomputed on incoming batches or single points.

22. **Why is `joblib` preferred over raw `pickle` for scikit-learn models, and what security caveat applies?**  
    *Answer:* `joblib` efficiently memory-maps and compresses large NumPy arrays inside tree ensembles (`800 KB` for 200 trees). However, it uses pickle serialization under the hood, so only locally generated trusted artifacts should ever be loaded.
