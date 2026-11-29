-- Voice Biometric Authentication System - SQLite schema (version 1)
-- Raw audio and passwords are never stored here. Speaker representations are
-- stored as float32 BLOBs and are deleted with their user (ON DELETE CASCADE).

CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id       TEXT    NOT NULL UNIQUE,
    display_name  TEXT    NOT NULL DEFAULT '',
    created_at    TEXT    NOT NULL,
    updated_at    TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS enrollments (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    user_ref          INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    embedding         BLOB    NOT NULL,
    embedding_dim     INTEGER NOT NULL,
    embedding_method  TEXT    NOT NULL,
    sample_count      INTEGER NOT NULL,
    consistency       REAL,             -- mean pairwise cosine of enrollment samples
    quality_json      TEXT    NOT NULL DEFAULT '{}',
    created_at        TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_enrollments_user ON enrollments(user_ref);

CREATE TABLE IF NOT EXISTS models (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT    NOT NULL,      -- e.g. 'antispoof_cnn'
    version       TEXT    NOT NULL,
    path          TEXT    NOT NULL,      -- relative to the artifacts directory
    config_json   TEXT    NOT NULL DEFAULT '{}',
    metrics_json  TEXT    NOT NULL DEFAULT '{}',
    trained_at    TEXT    NOT NULL,
    is_active     INTEGER NOT NULL DEFAULT 0,
    UNIQUE(name, version)
);

CREATE TABLE IF NOT EXISTS auth_logs (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp            TEXT    NOT NULL,
    claimed_user_id      TEXT    NOT NULL,
    antispoof_score      REAL,
    antispoof_threshold  REAL,
    antispoof_passed     INTEGER,
    speaker_score        REAL,
    speaker_threshold    REAL,
    speaker_passed       INTEGER,
    decision             TEXT    NOT NULL,
    reason               TEXT    NOT NULL DEFAULT '',
    processing_ms        REAL
);
CREATE INDEX IF NOT EXISTS idx_auth_logs_user ON auth_logs(claimed_user_id);
CREATE INDEX IF NOT EXISTS idx_auth_logs_time ON auth_logs(timestamp);

CREATE TABLE IF NOT EXISTS settings (
    key    TEXT PRIMARY KEY,
    value  TEXT NOT NULL
);
