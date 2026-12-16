# Module 2: Data Preprocessing & Hourly Aggregation

**Project:** PowerGrid Intelligence — AI-Based Electricity Load Forecasting and Intelligent Anomaly Detection System  
**Module File:** [`src/preprocessing.py`](../src/preprocessing.py)  
**Test Suite:** [`tests/test_preprocessing.py`](../tests/test_preprocessing.py)  
**Generated Artifacts:** `data/processed/hourly_energy.csv`, [`results/preprocessing_report.json`](../results/preprocessing_report.json)

---

## 1. Module Architecture & Function Responsibilities

Module 2 builds directly on Module 1 by importing `load_selected_columns`, `DEFAULT_RAW_DATA_PATH`, and `DEFAULT_NUM_METERS` from [`src/inspect_data.py`](../src/inspect_data.py). This avoids duplicating selective column loading and keeps memory usage minimal.

| Function / Class | Responsibility |
| :--- | :--- |
| `ValidationSummary` | Immutable dataclass capturing input dimensions, duplicate timestamp resolution, missing/negative/non-finite counts, and 15-minute grid alignment stats. |
| `PreprocessingReport` | Immutable dataclass storing all end-to-end preprocessing quality metrics, DST exclusions, per-meter activation timestamps, memory footprint, and runtime; serialized to JSON. |
| `_last_sunday_of_month(year, month)` | Computes the exact calendar date of the final Sunday of a given month (used to find Portuguese DST transitions). |
| `get_portuguese_dst_dates(years)` | Returns sorted Portuguese DST transition dates (last Sunday of March and October) for every year present in the dataset. |
| `validate_and_prepare_15min_data(df, meter_columns)` | Validates schema, parses timestamps, checks numeric dtypes, sorts chronologically, resolves identical duplicate timestamps (raising `ValueError` on conflicting duplicates), counts & masks negative/non-finite values to `NaN`, casts to `float32`, and reindexes onto a complete 15-minute grid. |
| `estimate_meter_activations_and_mask_pre_activation(...)` | Finds each meter's first strictly positive (`> 0`), finite reading outside DST transition dates. Converts pre-activation readings to `NaN`, preserves legitimate post-activation `0.0`s, and handles all-zero meters gracefully (`None`). |
| `aggregate_to_hourly(cleaned_15min_df, meters, min_valid_readings=4)` | Aggregates 15-minute readings to hourly mean kW using `resample("1h", closed="right", label="right")`. Counts valid quarter-hour points per hour and marks any bucket with `< 4` valid readings as `NaN`. |
| `build_long_hourly_dataset(...)` | Converts wide hourly mean and count matrices into tidy long format via `melt()`, adds `is_active`, `is_dst_affected`, and `is_valid_target`, optimizes dtypes (`category`, `float32`, `int8`, `bool`), sorts by `(meter_id, timestamp)`, and verifies composite key uniqueness. |
| `preprocess_dataframe(...)` | Pure in-memory orchestrator running validation, activation handling, hourly aggregation, wide-to-long melting, and quality reporting (ideal for unit testing). |
| `run_preprocessing_pipeline(...)` | End-to-end file I/O pipeline: selectively loads raw UCI data via Module 1, calls `preprocess_dataframe()`, and persists `hourly_energy.csv` + `preprocessing_report.json` without touching raw data. |
| `format_preprocessing_summary(report)` & `main()` | Formats terminal output and provides CLI arguments (`--input`, `--output-csv`, `--report-json`, `--num-meters`). |

---

## 2. Core Pandas Operations Explained

### A. `df.loc[row_condition, column_name]` (Label/Boolean Indexing)
- **What it does:** Selects or modifies rows and columns explicitly by **label** or **boolean mask** without ambiguous chained indexing (`df[mask][col] = ...` can silently fail under Pandas Copy-on-Write).
- **In our code:**
  ```python
  activation_ts = cleaned_df.loc[valid_positive_mask, "timestamp"].iloc[0]
  cleaned_df.loc[pre_mask, meter] = np.float32(np.nan)
  ```
  Here `.loc` ensures pre-activation timestamps for a specific `meter` are mutated cleanly on `cleaned_df`.

### B. `df.groupby(...)` (Split-Apply-Combine)
- **What it does:** Splits rows into groups sharing a key, applies an aggregation or check per group, and combines the results.
- **In our code:**
  ```python
  has_conflict = (
      dup_subset.groupby("timestamp")[meters]
      .nunique(dropna=False)
      .gt(1)
      .any(axis=1)
  )
  ```
  When duplicate timestamps occur, `groupby("timestamp")` groups rows sharing the same timestamp and checks whether any meter has `> 1` distinct value (`nunique(dropna=False)` treats `NaN == NaN` as identical). Identical duplicates are collapsed deterministically; conflicting duplicates raise `ValueError`.

### C. `df.resample("1h", closed="right", label="right")` (Time-Series Binning)
- **What it does:** Groups irregular or high-frequency time-series indices into fixed 1-hour calendar buckets.
- **Why `closed="right", label="right"` is essential for UCI data:**
  - `LD2011_2014.txt` uses **hour-ending** 15-minute timestamps starting at `2011-01-01 00:15:00` and ending at `2015-01-01 00:00:00`.
  - Default `resample("1h")` uses `closed="left", label="left"` (`[00:00, 01:00)`), which would split the first hour into only 3 points (`00:15, 00:30, 00:45`) and strand `2015-01-01 00:00:00` into a 1-point bucket (`35,065` uneven buckets!).
  - With `closed="right", label="right"`:
    - Bucket `(00:00, 01:00]` $\rightarrow$ `{00:15, 00:30, 00:45, 01:00}` labeled `01:00`.
    - Bucket `(23:00, 00:00]` $\rightarrow$ `{23:15, 23:30, 23:45, 00:00}` labeled `00:00` next day.
    - Every single day aligns cleanly into `24` complete 4-point buckets $\rightarrow$ `35,064` exact hours across `2011–2014`.

### D. `df.melt(...)` (Wide-to-Long Reshaping)
- **What it does:** Unpivots wide meter columns (`MT_001`..`MT_015`) into two columns: `meter_id` and a value column (`load_kw` or `valid_readings`), keeping `timestamp` as the identifier (`id_vars`).
- **Why tidy (long) format:**
  - Enables unified SQL/PostgreSQL storage with a composite primary key `(meter_id, timestamp)`.
  - Allows vectorized `groupby("meter_id")` lag/rolling features in Module 3 and per-meter filtering in Streamlit/Plotly.
  - Transforms `35,064 × 15` wide matrix $\rightarrow$ `525,960` tidy panel rows.

---

## 3. Mathematical Intuition: Hourly Mean Power (kW) vs Sum

In `LD2011_2014.txt`, each 15-minute observation $P_{t}$ is **average power in kilowatts (kW)** over that 15-minute ($\Delta t = 0.25\text{ h}$) interval.

1. **Energy in each 15-minute slot (kWh):**
   $$E_i = P_i \times \frac{15}{60} = 0.25 \, P_i\text{ kWh}$$
2. **Total energy over 1 hour (4 slots):**
   $$E_{\text{hour}} = \sum_{i=1}^{4} 0.25 \, P_i = \frac{1}{4} \sum_{i=1}^{4} P_i = \bar{P}_{\text{hour}}\text{ kWh}$$
3. **Average hourly power (kW):**
   $$\bar{P}_{\text{hour}} = \frac{E_{\text{hour}}}{1\text{ h}} = \frac{1}{4}\sum_{i=1}^{4} P_i\text{ kW}$$

**Key Takeaway:** Taking the **mean** of the 4 quarter-hour kW readings gives **both** the exact hourly average power in **kW** and the exact hourly energy consumption in **kWh**! Summing the 4 kW values ($\sum_{i=1}^{4} P_i$) would overestimate power demand by $4\times$ ($4 \times \bar{P}$).

---

## 4. Zero-Reading & Meter Activation Handling

In smart-meter datasets, `0.0` is ambiguous:
1. **Pre-activation zeros (Unavailable / Not Yet Onboarded):** In `LD2011_2014.txt`, `MT_001`–`MT_011`, `MT_013`, `MT_014` do not begin reporting positive load until `2012-01-01 00:15:00`, `MT_015` until `2013-06-04 14:45:00`, and `MT_012` until `2013-08-29 14:15:00`. Across all 15 meters, **633,810** 15-minute readings (`158,452` hourly buckets) occur *before* meter activation.
   - **Why masking to `NaN` matters:** Forecast accuracy uses MAPE $= \frac{100}{N}\sum \frac{|y_t - \hat{y}_t|}{|y_t|}$. Leaving pre-activation zeros in training or test sets causes division-by-zero instability and tricks Isolation Forest into treating `0 kW` as normal baseline consumption.
2. **Post-activation zeros (Preserved):** After a meter's activation timestamp, `0.0` readings (**17,045** quarter-hour / **2,789** hourly readings across the 15 meters) can represent genuine zero consumption (weekend shutdowns, holiday closures, meter outages, or potential anomalies). We **preserve** them as `0.0` rather than blindly replacing them with global means/medians.
3. **All-zero / completely inactive meters:** Handled cleanly by assigning `activation_timestamp = None`, `is_active = False`, and `load_kw = NaN` across the timeline.

---

## 5. Daylight Saving Time (DST) Handling: Methodology & Limitations

### Official UCI Documentation & Empirical Verification
Per the UCI `ElectricityLoadDiagrams20112014` documentation, timestamps are in **local Portuguese time (`Europe/Lisbon`, WET/WEST)**, yet every calendar day strictly contains **96 rows** ($24 \times 4$). Consequently:
- **March "Spring Forward" (last Sunday of March, 23-hour day):** The skipped hour `01:00–02:00` is padded with zeros/near-zeros (verified empirically on `LD2011_2014.txt`: e.g., on `2014-03-30 01:00–01:45`, all 15 meters drop to `0.00`; in `2012-03-25` and `2013-03-31`, 12/15 meters drop to `0.00` at `01:00–01:45`, and `2014-03-30 02:00–02:45` also exhibits spillover zeros in `MT_003` and `MT_014`).
- **October "Fall Back" (last Sunday of October, 25-hour day):** The repeated hour `01:00–02:00` sums/aggregates two hours into one slot (verified empirically: e.g., on `2012-10-28`, `2013-10-27`, and `2014-10-26`, mean 15-meter load at `01:00–01:45` roughly **doubles** from ~50–65 kW to ~90–114 kW).

### Conservative Methodology & Limitations
- **Methodology:** We programmatically compute Portuguese DST transition dates (last Sunday of March and October for every year in the dataset), exclude those dates when estimating meter activation timestamps, keep all rows in the chronological hourly grid, flag every hour on those dates with `is_dst_affected = True`, and set `is_valid_target = False`.
- **Actual Impact on Real Data:** `2,880` hourly rows (`8 active DST dates × 24 hours × 15 meters`, or `0.55%` of `525,960` rows) are flagged and excluded from valid forecasting targets.
- **Limitations:**
  1. Flagging the entire 24-hour transition calendar date is conservative: ~20–21 unaffected hours on each DST day are also excluded (`is_valid_target = False`), trading a tiny `0.55%` data reduction for zero risk of `01:00/02:00/03:00` boundary spillover or meter-clock skew.
  2. Downstream feature engineering (Module 3) must ensure lag/rolling features handle `is_dst_affected` rows cleanly (e.g., masking `load_kw` on DST rows before creating lags) so October $2\times$ spikes or March $0$-drops do not corrupt next-hour lag features.

---

## 6. Temporal Data Leakage Prevention

Module 2 enforces strict zero-leakage guarantees:
1. **No backward fill (`bfill`):** Future readings never propagate backward into past missing slots.
2. **No centered rolling averages (`center=True`):** Only purely causal operations are used.
3. **No global imputation or normalization:** No mean/median/std is computed across the time series.
4. **Grid preservation instead of row deletion:** Missing or invalid hours remain in the chronological grid with `load_kw = NaN` and `is_valid_target = False`, so downstream lag shifts (`t - 1h`, `t - 24h`) never silently jump across missing days.
5. **Per-meter independent activation:** One meter's activation date never influences another meter. *(Note: Activation estimation scans a meter's own timeline for its first positive reading, which is an observable infrastructure metadata fact—the meter was offline prior to activation—not a statistical distribution parameter.)*

---

## 7. Time & Space Complexity Analysis

Let $N$ be the number of raw 15-minute timestamps ($140,256$), $M$ the number of selected meters ($15$), and $H \approx N / 4$ the number of hourly buckets ($35,064$):

| Stage | Time Complexity | Space Complexity |
| :--- | :--- | :--- |
| Selective CSV load (`usecols`) | $\mathcal{O}(N \cdot M_{\text{total}})$ disk scan, $\mathcal{O}(N \cdot M)$ parse | $\mathcal{O}(N \cdot M)$ (`~9.10 MiB` in `float32`) |
| Chronological sort (`mergesort`) & duplicate check | $\mathcal{O}(N \log N + N \cdot M)$ | $\mathcal{O}(N \cdot M)$ |
| 15-min grid reindex & pre-activation masking | $\mathcal{O}(N \cdot M)$ | $\mathcal{O}(N \cdot M)$ |
| Right-closed hourly resampling (`mean`, `count`) | $\mathcal{O}(N \cdot M)$ | $\mathcal{O}(H \cdot M)$ |
| Wide-to-long `melt()` + sort by `(meter_id, timestamp)` | $\mathcal{O}(H \cdot M \log(H \cdot M))$ | $\mathcal{O}(H \cdot M)$ (`~8.53 MiB` with `category` + `float32` + `int8`) |

On the real UCI dataset ($140,256 \times 15 \rightarrow 525,960$ rows), the full pipeline including CSV and JSON serialization ran in **0.8877 seconds**.

---

## 8. Actual UCI Execution Summary

From [`results/preprocessing_report.json`](../results/preprocessing_report.json):
- **Input:** `140,256 rows × 16 columns` (`15` meters: `MT_001`–`MT_015`)
- **Output Grid:** `525,960 rows × 7 columns` (`35,064 hours/meter`, `matches_expected_uci_grid = true`)
- **Valid Targets (`is_valid_target = True`):** `365,491`
- **Invalid Hourly Rows:** `160,469` (`158,452` pre-activation + `1` active-but-incomplete bucket on `MT_015`'s activation hour `2013-06-04 15:00:00` + `2,016` active DST-date observations)
- **Post-Activation Zeros Preserved:** `17,045` (15-min) / `2,789` (hourly)
- **Raw Missing / Negative / Non-Finite / Duplicates:** `0 / 0 / 0 / 0`
- **Output Memory (`deep=True`):** `8.5274 MiB` (`8,941,664 bytes`)

---

## 9. Viva & Technical Interview Questions (Module 2)

1. **Why do we use `resample("1h", closed="right", label="right")` instead of Pandas' default `resample("1h")`?**  
   *Answer:* UCI timestamps are hour-ending (`00:15, 00:30, 00:45, 01:00` belong to hour `01:00`). Default `closed="left", label="left"` groups `[00:00, 01:00)`, cutting the first hour to 3 readings and creating a stray `2015-01-01 00:00` single-row bucket (`35,065` buckets instead of `35,064`).

2. **Why is hourly aggregation computed as the `mean()` of 15-minute kW values instead of the `sum()`?**  
   *Answer:* kW is instantaneous/average power (rate of energy), not energy. Over four 15-minute intervals ($\Delta t = 0.25\text{ h}$ each), total energy is $\sum 0.25 P_i = \frac{1}{4}\sum P_i = \text{mean}(P)$, so average kW equals hourly kWh. Summing would inflate demand by $4\times$.

3. **Why shouldn't you drop `NaN` or pre-activation rows before building the hourly panel?**  
   *Answer:* Dropping rows breaks uniform temporal spacing. Later, `shift(1)` or `shift(24)` for lag features would silently pull observations from days or months earlier instead of `t - 1h` or `t - 24h`. Retaining the complete grid with `is_valid_target=False` prevents temporal misalignment.

4. **How do you distinguish a meter that wasn't installed yet from a meter experiencing an outage or zero load?**  
   *Answer:* Pre-activation readings form a continuous leading block of `0.0` before the meter's first positive non-DST observation and are converted to `NaN` (`is_active=False`). Zeros occurring *after* activation are preserved as `0.0` (`is_active=True`) for downstream outage/anomaly analysis.

5. **Why exclude DST transition dates when estimating a meter's activation timestamp?**  
   *Answer:* Clock-change days contain artificial padding or doubled consumption. Excluding DST dates ensures a spurious clock-change artifact cannot falsely trigger a meter's activation boundary.

6. **What happens in the UCI dataset during March and October Portuguese DST transitions?**  
   *Answer:* To maintain 96 rows/day in local time, March's skipped `01:00–02:00` hour is zero-padded (with occasional `02:00` spillover), while October's repeated `01:00–02:00` hour roughly doubles the reported kW values.

7. **Why require `valid_readings == 4` instead of averaging partial hours (e.g., 1 or 2 readings)?**  
   *Answer:* Electricity load varies significantly within an hour (ramp-up/ramp-down). Averaging 1 or 2 readings creates higher-variance estimates and boundary spikes (e.g., on `MT_015`'s partial activation hour `2013-06-04 15:00:00`).

8. **How should duplicate timestamps be handled in a production data pipeline?**  
   *Answer:* Distinguish *idempotent retries* (identical timestamp and identical meter values $\rightarrow$ deduplicate deterministically) from *data corruption* (same timestamp with conflicting values $\rightarrow$ fail loudly with an informative error so upstream ingestion issues are investigated).

9. **Why convert `meter_id` to `category` and `load_kw` to `float32` in the long DataFrame?**  
   *Answer:* With 525,960 rows and only 15 unique meter IDs, `category` stores 1-byte integer codes instead of 15-character Python strings, and `float32` halves floating-point storage—keeping the entire tidy panel at `8.53 MiB` in RAM.

10. **Why is `df.loc[mask, col] = val` preferred over `df[mask][col] = val` in Pandas?**  
    *Answer:* Chained indexing (`df[mask][col]`) can operate on a temporary copy, raising `SettingWithCopyError`/`ChainedAssignmentError` in Pandas 2/3 under Copy-on-Write. `.loc` performs single-step indexing directly on the DataFrame.

11. **Why is backward-filling (`bfill`) a form of temporal data leakage?**  
    *Answer:* `bfill` copies a value from timestamp $t + k$ into $t$, giving a model trained or evaluated at $t$ direct knowledge of future demand that would be unavailable in real-time forecasting.
