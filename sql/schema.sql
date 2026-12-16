-- PowerGrid Intelligence — Module 6: Relational PostgreSQL Schema
--
-- Design Notes:
-- 1. Timestamps use TIMESTAMP WITHOUT TIME ZONE to preserve the original
--    Portuguese local-time grid (WET/WEST) and right-endpoint hourly interval
--    convention `(timestamp - 1h, timestamp]` without incorrectly shifting
--    timestamps to UTC.
-- 2. These tables store the currently selected frozen experimental snapshot
--    (XGBoost `cfg_03_deep_d8_reg` + Two-Stage Isolation Forest `if_alt_200_512_p97`).
--    Semi-synthetic benchmark rows are NOT mixed into `anomaly_monitoring`.
-- 3. Unavailable load values are preserved strictly as SQL NULL (never 0.0).

CREATE TABLE IF NOT EXISTS meters (
    meter_id TEXT PRIMARY KEY,
    estimated_activation_ts TIMESTAMP WITHOUT TIME ZONE NULL,
    dataset_source TEXT NOT NULL DEFAULT 'UCI ElectricityLoadDiagrams20112014',
    unit TEXT NOT NULL DEFAULT 'kW',
    sampling_interval_minutes SMALLINT NOT NULL DEFAULT 15 CHECK (sampling_interval_minutes > 0),
    notes TEXT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS hourly_energy (
    meter_id TEXT NOT NULL REFERENCES meters(meter_id) ON DELETE RESTRICT,
    timestamp TIMESTAMP WITHOUT TIME ZONE NOT NULL,
    load_kw DOUBLE PRECISION NULL CHECK (load_kw IS NULL OR load_kw >= 0.0),
    valid_readings SMALLINT NOT NULL CHECK (valid_readings BETWEEN 0 AND 4),
    is_active BOOLEAN NOT NULL,
    is_dst_affected BOOLEAN NOT NULL,
    is_valid_target BOOLEAN NOT NULL,
    PRIMARY KEY (meter_id, timestamp),
    CHECK ((NOT is_valid_target) OR (is_active AND NOT is_dst_affected AND valid_readings = 4 AND load_kw IS NOT NULL))
);

CREATE TABLE IF NOT EXISTS forecast_predictions (
    meter_id TEXT NOT NULL,
    timestamp TIMESTAMP WITHOUT TIME ZONE NOT NULL,
    split TEXT NOT NULL CHECK (split IN ('validation', 'test')),
    actual_load_kw DOUBLE PRECISION NOT NULL CHECK (actual_load_kw >= 0.0),
    predicted_load_kw DOUBLE PRECISION NOT NULL CHECK (predicted_load_kw >= 0.0),
    residual_kw DOUBLE PRECISION NOT NULL,
    absolute_error_kw DOUBLE PRECISION NOT NULL CHECK (absolute_error_kw >= 0.0),
    model_version TEXT NOT NULL DEFAULT 'cfg_03_deep_d8_reg_iter944',
    PRIMARY KEY (meter_id, timestamp),
    FOREIGN KEY (meter_id, timestamp)
        REFERENCES hourly_energy(meter_id, timestamp)
        ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS anomaly_monitoring (
    meter_id TEXT NOT NULL,
    timestamp TIMESTAMP WITHOUT TIME ZONE NOT NULL,
    observed_load_kw DOUBLE PRECISION NOT NULL CHECK (observed_load_kw >= 0.0),
    predicted_load_kw DOUBLE PRECISION NOT NULL CHECK (predicted_load_kw >= 0.0),
    residual_kw DOUBLE PRECISION NOT NULL,
    robust_z_score DOUBLE PRECISION NOT NULL,
    isolation_forest_score DOUBLE PRECISION NOT NULL,
    candidate_alert BOOLEAN NOT NULL,
    validated_alert BOOLEAN NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('none', 'candidate_only', 'low', 'medium', 'high')),
    suggested_review_reason TEXT NOT NULL,
    detector_version TEXT NOT NULL DEFAULT 'if_alt_200_512_p97_z4.0',
    PRIMARY KEY (meter_id, timestamp),
    FOREIGN KEY (meter_id, timestamp)
        REFERENCES forecast_predictions(meter_id, timestamp)
        ON DELETE RESTRICT,
    -- Enforce Stage-2 subset invariant at the database layer:
    -- validated_alert can only be TRUE when candidate_alert is TRUE.
    CHECK ((NOT validated_alert) OR candidate_alert)
);

CREATE TABLE IF NOT EXISTS model_metrics (
    metric_id TEXT PRIMARY KEY,
    model_name TEXT NOT NULL,
    evaluation_scope TEXT NOT NULL,
    metrics JSONB NOT NULL,
    provenance JSONB NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
