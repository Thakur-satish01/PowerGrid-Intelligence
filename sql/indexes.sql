-- PowerGrid Intelligence — Module 6: Non-Redundant Performance Indexes
--
-- Note on Existing Primary-Key Indexes:
-- PostgreSQL automatically creates composite B-tree indexes on `(meter_id, timestamp)`
-- for `hourly_energy`, `forecast_predictions`, and `anomaly_monitoring`.
-- Meter-specific historical queries (`WHERE meter_id = ... AND timestamp BETWEEN ...`)
-- already leverage those primary-key indexes, so we do NOT create duplicate
-- `(meter_id, timestamp)` indexes.

-- 1. Cross-meter timestamp range scans & daily/monthly aggregations on hourly_energy
CREATE INDEX IF NOT EXISTS idx_hourly_energy_timestamp
    ON hourly_energy (timestamp);

-- 2. Partial B-tree index restricted to valid forecasting target observations
CREATE INDEX IF NOT EXISTS idx_hourly_energy_valid_target_ts
    ON hourly_energy (timestamp, meter_id)
    WHERE is_valid_target = TRUE;

-- 3. Split-filtered forecasting metric and timeline queries
CREATE INDEX IF NOT EXISTS idx_forecast_predictions_split_ts
    ON forecast_predictions (split, timestamp);

-- 4. Partial B-tree index for dashboard queries of validated statistical alerts
CREATE INDEX IF NOT EXISTS idx_anomaly_monitoring_validated_ts
    ON anomaly_monitoring (timestamp DESC, meter_id)
    WHERE validated_alert = TRUE;

-- 5. Partial B-tree index for severity filtering over candidate/validated alerts
CREATE INDEX IF NOT EXISTS idx_anomaly_monitoring_severity_ts
    ON anomaly_monitoring (severity, timestamp DESC)
    WHERE candidate_alert = TRUE;
