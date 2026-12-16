# Module 6: PostgreSQL Integration, SQL Analytics & Database Optimization

**Project:** PowerGrid Intelligence — AI-Based Electricity Load Forecasting and Intelligent Anomaly Detection System  
**Modules:** [`src/database.py`](../src/database.py), [`src/database_ingestion.py`](../src/database_ingestion.py), [`src/database_queries.py`](../src/database_queries.py)  
**SQL Scripts:** [`sql/schema.sql`](../sql/schema.sql), [`sql/indexes.sql`](../sql/indexes.sql), [`sql/analytics_queries.sql`](../sql/analytics_queries.sql)  
**Test Suites:** [`tests/test_database.py`](../tests/test_database.py), [`tests/test_database_ingestion.py`](../tests/test_database_ingestion.py), [`tests/test_database_queries.py`](../tests/test_database_queries.py)  
**Generated Reports:** [`results/database_report.json`](../results/database_report.json), [`results/database_query_benchmarks.csv`](../results/database_query_benchmarks.csv)

---

## 1. Module 5 Entrypoint Note & Code Architecture

- **Module 5 CLI Entrypoint:** [`src/anomaly_detection.py`](../src/anomaly_detection.py) is a reusable library module without a `main()` block (`python -m src.anomaly_detection` produces no output). The executable Module 5 entrypoint is **`python -m src.optimization`** ([`src/optimization.py`](../src/optimization.py)).
- **Module 6 File Responsibilities:**
  - [`src/database.py`](../src/database.py): Loads `.env` safely via `python-dotenv`, validates port/host/db/user, constructs SQLAlchemy Psycopg 3 URLs via `URL.create()` (never logging passwords), checks connectivity, and runs DDL scripts inside atomic transactions.
  - [`src/database_ingestion.py`](../src/database_ingestion.py): Validates all 8 source files before DB writes, streams CSV frames via Psycopg 3 `COPY FROM STDIN` into `TEMP` staging tables, merges idempotently via `ON CONFLICT (...) DO UPDATE`, rolls back on failure, and verifies row counts, `NULL`s, FKs, alert counts, and SQL-vs-Python MAE/RMSE parity.
  - [`src/database_queries.py`](../src/database_queries.py): Provides bounded, parameterized SQL queries (`text()` with bound params) for analytics, future Streamlit dashboard views, and `EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)` benchmarking.

---

## 2. Relational Schema & Data Integrity (`sql/schema.sql`)

```text
meters (15) ──< hourly_energy (525,960) ──< forecast_predictions (130,650) ──< anomaly_monitoring (65,865)
model_metrics (6 JSONB snapshot records)
```

- **Local-Time Timestamp Convention:** All time-series columns use `TIMESTAMP WITHOUT TIME ZONE` to preserve the original Portuguese WET/WEST grid and right-endpoint `(timestamp - 1h, timestamp]` intervals without falsely converting timestamps to UTC.
- **Snapshot Isolation:** Tables hold the frozen snapshot (`cfg_03_deep_d8_reg_iter944` + `if_alt_200_512_p97_z4.0`). Semi-synthetic benchmark rows are kept strictly separate in `results/anomaly_predictions.csv` and are never mixed into `anomaly_monitoring`.
- **SQL `NULL` Preservation:** Pre-activation and incomplete `<4` hours remain SQL `NULL` in `hourly_energy.load_kw` (`158,453` NULL rows; `0` invalid pre-activation zeros).
- **Database-Layer `CHECK` Constraints:** Nonnegative loads (`>= 0.0`), `valid_readings BETWEEN 0 AND 4`, target validity consistency, and `CHECK ((NOT validated_alert) OR candidate_alert)` guaranteeing Stage 2 is strictly a subset of Stage 1.

---

## 3. Database Concepts Explained (Beginner-Friendly Guide)

- **DBMS vs. RDBMS:** A Database Management System (DBMS) manages structured data storage and retrieval; a Relational DBMS (RDBMS) organizes data into normalized tables linked by keys and governed by relational algebra and ACID constraints.
- **PostgreSQL:** An enterprise open-source object-relational DBMS supporting strong constraints, partial indexes, `JSONB`, window functions, and `EXPLAIN ANALYZE`.
- **SQLAlchemy & Psycopg 3:** Psycopg 3 (`postgresql+psycopg`) is the modern C/Python PostgreSQL driver supporting true server-side prepared statements and fast `COPY` streaming; SQLAlchemy provides connection pooling, `URL.create()`, and clean transaction boundaries.
- **Primary Key, Composite Key & Foreign Key:** A Primary Key uniquely identifies every row (e.g., `meters.meter_id`). A **Composite Primary Key** combines multiple columns (`(meter_id, timestamp)`). A **Foreign Key** enforces **Referential Integrity** so a child row in `anomaly_monitoring` cannot exist without a matching parent in `forecast_predictions`.
- **Database Normalization:** Separating `meters` metadata (15 rows) from `hourly_energy` (525,960 rows) eliminates repeating `dataset_source` and `estimated_activation_ts` half a million times (3NF).
- **`SQL JOIN`, `GROUP BY`, `HAVING` & `FILTER`:** `JOIN` combines matching keys across tables; `GROUP BY` aggregates rows per bucket (`meter_id`, `split`, `month`); `HAVING` filters groups *after* aggregation (unlike `WHERE`, which filters rows *before*); PostgreSQL's `COUNT(*) FILTER (WHERE cond)` computes conditional counts in a single scan.
- **B-Tree Indexes & Partial Indexes:** A B-tree keeps sorted keys in balanced pages for $\mathcal{O}(\log N)$ range/point lookups. A **Partial Index** (`WHERE validated_alert = TRUE`) indexes only matching rows (`1,565` alerts instead of `65,865`, just `120 kB`!), speeding up dashboard alert queries while minimizing disk and write overhead.
- **Query Execution Plans (`EXPLAIN ANALYZE`):** Shows the optimizer's chosen physical operators (`Seq Scan`, `Index Scan`, `Bitmap Index Scan` + `Bitmap Heap Scan`), buffer hits, and actual execution time in milliseconds.
- **ACID & Transactions:** **A**tomicity (all-or-nothing via `COMMIT`/`ROLLBACK`), **C**onsistency (PK/FK/CHECK invariants preserved), **I**solation (concurrent queries see consistent snapshots), **D**urability (committed WAL logs survive crashes).
- **Connection Pooling:** Reuses open TCP/socket DB sessions (`pool_size=5`, `pool_pre_ping=True`) instead of paying handshake overhead on every dashboard widget callback.
- **SQL Injection Prevention:** Always pass user inputs as **bound parameters** (`WHERE meter_id = :meter_id`), never string-concatenation (`f"... '{meter_id}'"`). Note that Psycopg 3 uses typed server-side bindings, so optional `WHERE` clauses should be built cleanly from static predicates for non-`None` parameters rather than untyped `(:param IS NULL OR ...)`.
- **Batch Processing (`COPY`) & Idempotency (`ON CONFLICT`):** `COPY` streams CSV buffers into `TEMP` tables in ~1–2s; merging via `ON CONFLICT (...) DO UPDATE` guarantees running ingestion multiple times leaves exact row counts unchanged (`counts_identical = True`).
- **`JSONB`:** Binary-parsed JSON column inside `model_metrics` enabling flexible schema storage of heterogeneous forecasting/anomaly evaluation reports alongside relational provenance.

---

## 4. Measured PostgreSQL Results & `EXPLAIN ANALYZE` Analysis

From [`results/database_report.json`](../results/database_report.json) and [`results/database_query_benchmarks.csv`](../results/database_query_benchmarks.csv) on PostgreSQL `17.12`:

- **Row Counts Verified:** `meters = 15`, `hourly_energy = 525,960`, `forecast_predictions = 130,650` (`64,785` val + `65,865` test), `anomaly_monitoring = 65,865`, `model_metrics = 6`.
- **Idempotent Re-ingestion:** `7.5789s` (run 1) and `8.8401s` (run 2) with identical final counts and `0` orphan FKs.
- **SQL vs Python Parity:** SQL `test` MAE = `4.5578 kW` (Python `4.5578 kW`, diff `0.0`), SQL `test` RMSE = `7.8637 kW` (Python `7.8637 kW`, diff `0.0`).
- **Alert Verification:** `3,091` candidate alerts, `1,565` validated alerts (`1,017` high, `548` medium), `0` subset violations.
- **EXPLAIN ANALYZE (3 warmed repeats per phase; PK/FK indexes preserved in both phases):**
  1. `q1_meter_date_range_pk_lookup`: `Index Scan` on PK `(meter_id, timestamp)` — `0.072 ms` $\rightarrow$ `0.070 ms` (proves PK already optimizes per-meter lookups).
  2. `q2_cross_meter_timestamp_aggregation`: `Seq Scan` (`26.733 ms`) $\rightarrow$ `Bitmap Index Scan` on `idx_hourly_energy_valid_target_ts` (`11.791 ms`, **2.27× faster**).
  3. `q3_test_split_forecast_metrics`: `Seq Scan` (`9.298 ms` vs `9.615 ms`) — because `'test'` comprises `50.4%` of `forecast_predictions`, PostgreSQL's planner rightly prefers sequential scanning over random index heap fetches.
  4. `q4_validated_high_severity_alerts`: `Seq Scan` (`2.804 ms`) $\rightarrow$ `Bitmap Index Scan` on partial alert indexes (`0.283 ms`, **9.91× faster**).
  *(Note: Repeated warmed queries read from PostgreSQL shared buffers / OS page cache, so cold-disk latency on first run is higher.)*

---

## 5. Technical Interview & Viva Questions (22 Q&As)

1. **Why didn't we add a secondary index on `(meter_id, timestamp)` in `sql/indexes.sql`?**  
   *Answer:* PostgreSQL automatically builds a composite B-tree index to back `PRIMARY KEY (meter_id, timestamp)`. Adding another index on the same column order duplicates ~32 MB of storage and slows down writes for zero benefit.

2. **Why does column order `(meter_id, timestamp)` work for `WHERE meter_id = 'MT_008' AND timestamp >= ...` but NOT for `WHERE timestamp >= ...` alone?**  
   *Answer:* A composite B-tree sorts first by `meter_id`, then `timestamp` (leftmost-prefix rule). Filtering only by `timestamp` requires scanning all 15 meter prefixes, which is why `idx_hourly_energy_timestamp (timestamp)` was added.

3. **Why did PostgreSQL still choose a `Seq Scan` on `q3` (`WHERE split = 'test'`) even after creating `idx_forecast_predictions_split_ts`?**  
   *Answer:* Because `'test'` matches `50.4%` (`65,865 / 130,650`) of rows! When selectivity is low (>~15–20%), scanning contiguous pages sequentially avoids random heap page lookups and is faster.

4. **How does a partial index (`WHERE validated_alert = TRUE`) save space and speed up queries?**  
   *Answer:* Only `1,565` of `65,865` rows (`2.38%`) satisfy `validated_alert = TRUE`. The partial index stays `120 kB` instead of `4 MB`, fitting easily in RAM while skipping `97.6%` of rows.

5. **Why use `TIMESTAMP WITHOUT TIME ZONE` instead of `TIMESTAMPTZ` for `LD2011_2014`?**  
   *Answer:* `LD2011_2014.txt` records local Portuguese clock labels with 96 rows/day even on DST transitions. Using `TIMESTAMPTZ` would attach the server's local timezone or shift labels to UTC, breaking alignment with the raw dataset and right-endpoint day boundaries.

6. **How did you make ingestion idempotent without `if_exists="replace"`?**  
   *Answer:* `if_exists="replace"` drops the table—destroying foreign keys, CHECK constraints, and indexes. Instead, we stream data into `TEMP` tables via `COPY` and execute `INSERT ... ON CONFLICT (...) DO UPDATE` inside one transaction.

7. **Why stream via `COPY` into a `TEMP` table rather than running `COPY` directly into `hourly_energy`?**  
   *Answer:* Direct `COPY` fails immediately on duplicate keys (`ON CONFLICT` isn't supported directly in `COPY`). Staging in a `TEMP` table gives `COPY`'s ~1s speed for 525k rows *plus* `ON CONFLICT` idempotency.

8. **Why store `NULL` instead of `0.0` in `hourly_energy.load_kw` for pre-activation hours?**  
   *Answer:* In SQL, `AVG(load_kw)` automatically ignores `NULL`s, whereas `0.0` drags down averages and corrupts `MIN(load_kw)`. Preserving `NULL` maintains semantic separation between "unknown/inactive" and "zero demand."

9. **What caused Psycopg 3's `AmbiguousParameter` error on `(:start_ts IS NULL OR timestamp >= :start_ts)`?**  
   *Answer:* Psycopg 3 uses true server-side prepared statements where PostgreSQL must infer each `$n` parameter's data type from SQL context. Passing `None` in `($2 IS NULL OR ...)` leaves `$2` ambiguous; building static `WHERE` predicates only for non-`None` filters solves both typing and index plan quality.

10. **What is the difference between `WHERE` and `HAVING` in SQL?**  
    *Answer:* `WHERE` filters individual rows *before* grouping; `HAVING` filters aggregated groups *after* `GROUP BY` (e.g., `HAVING COUNT(*) >= 1000`).

11. **What does `ON DELETE RESTRICT` protect against in our schema?**  
    *Answer:* It prevents accidentally deleting a row from `meters` or `hourly_energy` while child `forecast_predictions` or `anomaly_monitoring` records still reference it.

12. **Explain why `COUNT(*) FILTER (WHERE cond)` is cleaner than `SUM(CASE WHEN cond THEN 1 ELSE 0 END)`.**  
    *Answer:* `FILTER (WHERE ...)` is ANSI/PostgreSQL SQL directly expressing conditional aggregation on any aggregate (`AVG`, `MIN`, `MAX`, `COUNT`) in one table scan, and must wrap the aggregate (`AVG(...) FILTER (...)`), not outer scalar functions like `ROUND()`.

13. **What are ACID properties in the context of our ingestion pipeline?**  
    *Answer:* **Atomicity** (if `anomaly_monitoring` fails FK check, `meters` and `hourly_energy` roll back), **Consistency** (all PK/FK/CHECK invariants hold), **Isolation** (readers don't see half-ingested snapshots), **Durability** (committed data survives restarts).

14. **Why store `model_metrics` in `JSONB` instead of creating 30 nullable metric columns?**  
    *Answer:* Forecasting metrics (`MAE`, `WAPE`, `R²`) and anomaly metrics (`TP`, `FP`, `PR-AUC`, `FAR`) have different schemas. `JSONB` stores binary-indexed structured JSON cleanly while relational columns (`metric_id`, `model_name`, `evaluation_scope`) keep lookups fast.

15. **How does connection pooling (`pool_size=5, pool_pre_ping=True`) help a Streamlit dashboard?**  
    *Answer:* Every user slider/dropdown interaction triggers queries; pooling reuses established connections (`<1 ms`) instead of reconnecting each time, and `pool_pre_ping` transparently recovers stale connections.

16. **How do you benchmark queries fairly without exaggerating speedups?**  
    *Answer:* Never drop PK/FK indexes; measure warmed repeated runs; report exact `EXPLAIN (ANALYZE, BUFFERS)` plan nodes (`Seq Scan` vs `Bitmap Index Scan`), cache effects, and cases where the optimizer intentionally keeps `Seq Scan` (`q3`).

17. **Why separate unit tests (`-m "not integration"`) from PostgreSQL integration tests?**  
    *Answer:* Unit tests validate logic/parsing without external services in CI; integration tests verify real SQL constraints, Psycopg 3 types, and `EXPLAIN` plans in an isolated test schema without risking production data.

18. **Why must automated integration tests never `TRUNCATE` or `DROP` tables in the `public` schema?**  
    *Answer:* Running tests against `public` would wipe the ingested 525k-row project snapshot. Scoping tests to a disposable schema (`test_powergrid_mod6`) via `SET search_path` ensures complete isolation.

19. **What is the difference between `Bitmap Index Scan` and `Index Scan` in `EXPLAIN ANALYZE`?**  
    *Answer:* `Index Scan` fetches table heap rows in index order (best for small ranges or `LIMIT`, like `q1`); `Bitmap Index Scan` collects matching row pointers into a bitmap and reads heap pages sequentially (faster for medium-sized subsets like `q2` or `q4`).

20. **How do you verify SQL vs Python metric parity after ingestion?**  
    *Answer:* Recompute `AVG(absolute_error_kw)` and `SQRT(AVG(POWER(residual_kw, 2)))` inside PostgreSQL over `split = 'test'` and assert they match `results/forecast_metrics.json` (`4.5578 kW` and `7.8637 kW`, diff `0.0`).

21. **Why should `.env` be gitignored while `.env.example` is committed?**  
    *Answer:* `.env` contains environment-specific credentials/secrets that must never enter version control, whereas `.env.example` documents required variable names cleanly for collaborators.

22. **Why add `LIMIT` bounds to dashboard data-access functions?**  
    *Answer:* Fetching 525,960 raw rows into Python/browser memory on an unbounded request can freeze a Streamlit app; bounded parameterized queries and SQL-side aggregations keep UI latency sub-second.
