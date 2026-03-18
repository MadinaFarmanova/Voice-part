
-- Migration: Add Voice Tables (PostgreSQL Compatible)

CREATE TABLE IF NOT EXISTS users (
    id UUID PRIMARY KEY,
    name VARCHAR(255)
);
-- Table: voice_profiles
CREATE TABLE IF NOT EXISTS voice_profiles (
    id UUID PRIMARY KEY,
    user_id UUID NOT NULL UNIQUE REFERENCES users(id),
    f0_baseline REAL,
    f0_std REAL,
    intensity_baseline REAL,
    speech_rate_baseline REAL,
    voice_quality_baseline JSONB,
    baseline_confidence REAL NOT NULL DEFAULT 0.0
        CHECK (baseline_confidence >= 0 AND baseline_confidence <= 1),
    sample_count INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_updated TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_voice_profiles_user_id ON voice_profiles(user_id);

-- Table: health_signals
CREATE TABLE IF NOT EXISTS health_signals (
    id UUID PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES users(id),
    signal_type varchar(50), -- 'stress', 'anxiety', 'fatigue', etc.
    confidence_score REAL NOT NULL
         CHECK (confidence_score >= 0 AND confidence_score <= 1),
    raw_features JSONB, -- Stored as JSON string
    baseline_comparison JSONB, -- Stored as JSON string
    explanation TEXT,
    session_id UUID,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    dismissed_at TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_health_signals_user_id_created_at ON health_signals(user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_health_signals_signal_type ON health_signals(signal_type);

-- Table: speech_patterns
CREATE TABLE IF NOT EXISTS speech_patterns (
    id UUID PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES users(id),
    pattern_category VARCHAR(50), -- 'mood', 'fatigue', 'neuro', etc.
    features JSONB, -- Stored as JSON string
    "timestamp" TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    session_id UUID

);

CREATE INDEX IF NOT EXISTS idx_speech_patterns_user_id_timestamp ON speech_patterns(user_id, timestamp);



