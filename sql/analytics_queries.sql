-- PowerGrid Intelligence — Module 6: Reference SQL Analytics Queries
-- All application calls use bound parameters via SQLAlchemy `text()`.

-- 1. Total records and meter counts
SELECT
    (SELECT COUNT(*) FROM meters) AS total_meters,
    (SELECT COUNT(*) FROM hourly_energy) AS hourly_energy_rows,
    (SELECT COUNT(*) FROM forecast_predictions) AS forecast_prediction_rows,
    (SELECT COUNT(*) FROM anomaly_monitoring) AS anomaly_monitoring_rows,
    (SELECT COUNT(*) FROM model_metrics) AS model_metric_rows;

-- 2. Valid vs invalid hourly observations
SELECT
    COUNT(*) AS total_rows,
    COUNT(*) FILTER (WHERE is_valid_target) AS valid_hourly_observations,
    COUNT(*) FILTER (WHERE NOT is_valid_target) AS invalid_hourly_observations,
    COUNT(*) FILTER (WHERE NOT is_active) AS pre_activation_observations,
    COUNT(*) FILTER (WHERE is_dst_affected) AS dst_affected_observations
FROM hourly_energy;

-- 3. Average electricity consumption per meter (valid targets only)
SELECT
    m.meter_id,
    m.estimated_activation_ts,
    COUNT(*) FILTER (WHERE h.is_valid_target) AS valid_hours,
    ROUND((AVG(h.load_kw) FILTER (WHERE h.is_valid_target))::numeric, 4) AS avg_load_kw,
    ROUND((MIN(h.load_kw) FILTER (WHERE h.is_valid_target))::numeric, 4) AS min_load_kw,
    ROUND((MAX(h.load_kw) FILTER (WHERE h.is_valid_target))::numeric, 4) AS max_load_kw
FROM meters m
JOIN hourly_energy h ON h.meter_id = m.meter_id
GROUP BY m.meter_id, m.estimated_activation_ts
ORDER BY m.meter_id;

-- 4. Monthly electricity consumption trend across valid targets (right-endpoint adjusted)
SELECT
    DATE_TRUNC('month', timestamp - INTERVAL '1 hour')::date AS consumption_month,
    COUNT(*) AS valid_observations,
    ROUND(AVG(load_kw)::numeric, 4) AS mean_load_kw,
    ROUND(SUM(load_kw)::numeric, 2) AS total_kwh_equivalent
FROM hourly_energy
WHERE is_valid_target = TRUE
GROUP BY DATE_TRUNC('month', timestamp - INTERVAL '1 hour')
ORDER BY consumption_month;

-- 5. Daily electricity consumption trend across valid targets
SELECT
    (timestamp - INTERVAL '1 hour')::date AS consumption_date,
    COUNT(*) AS valid_observations,
    ROUND(AVG(load_kw)::numeric, 4) AS mean_load_kw
FROM hourly_energy
WHERE is_valid_target = TRUE
GROUP BY (timestamp - INTERVAL '1 hour')::date
ORDER BY consumption_date;

-- 6. MAE and RMSE calculated directly in SQL (grouped by split)
SELECT
    split,
    COUNT(*) AS total_observations,
    ROUND(AVG(absolute_error_kw)::numeric, 4) AS mae_kw,
    ROUND(SQRT(AVG(POWER(residual_kw, 2)))::numeric, 4) AS rmse_kw,
    ROUND(AVG(residual_kw)::numeric, 4) AS mean_signed_error_kw
FROM forecast_predictions
GROUP BY split
ORDER BY split;

-- 7. Forecast error metrics grouped by meter (for test split)
SELECT
    meter_id,
    COUNT(*) AS total_observations,
    ROUND(AVG(absolute_error_kw)::numeric, 4) AS mae_kw,
    ROUND(SQRT(AVG(POWER(residual_kw, 2)))::numeric, 4) AS rmse_kw,
    ROUND((SUM(absolute_error_kw) / NULLIF(SUM(actual_load_kw), 0) * 100.0)::numeric, 4) AS wape_pct
FROM forecast_predictions
WHERE split = 'test'
GROUP BY meter_id
ORDER BY meter_id;

-- 8. Candidate and validated alert counts & severity distribution
SELECT
    COUNT(*) AS total_monitored,
    COUNT(*) FILTER (WHERE candidate_alert) AS candidate_alerts,
    COUNT(*) FILTER (WHERE validated_alert) AS validated_alerts,
    COUNT(*) FILTER (WHERE severity = 'high') AS high_severity_alerts,
    COUNT(*) FILTER (WHERE severity = 'medium') AS medium_severity_alerts,
    COUNT(*) FILTER (WHERE severity = 'low') AS low_severity_alerts,
    COUNT(*) FILTER (WHERE severity = 'candidate_only') AS candidate_only_alerts
FROM anomaly_monitoring;

-- 9. Top residual observations (largest |residual_kw| in test period)
SELECT
    timestamp,
    meter_id,
    observed_load_kw,
    predicted_load_kw,
    residual_kw,
    robust_z_score,
    isolation_forest_score,
    validated_alert,
    severity
FROM anomaly_monitoring
ORDER BY ABS(residual_kw) DESC
LIMIT 25;

-- 10. Daily validated anomaly alert counts
SELECT
    (timestamp - INTERVAL '1 hour')::date AS consumption_date,
    COUNT(*) FILTER (WHERE candidate_alert) AS candidate_alerts,
    COUNT(*) FILTER (WHERE validated_alert) AS validated_alerts
FROM anomaly_monitoring
WHERE candidate_alert = TRUE
GROUP BY (timestamp - INTERVAL '1 hour')::date
ORDER BY consumption_date;
