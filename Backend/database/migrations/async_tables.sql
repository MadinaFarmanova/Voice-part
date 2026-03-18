-- =========================
-- Week 9: wellness_insights
-- =========================
CREATE TABLE IF NOT EXISTS wellness_insights (
  id UUID PRIMARY KEY,
  user_id UUID NOT NULL,

  insight_type VARCHAR(32) NOT NULL,   -- observation / trend / recommendation
  category VARCHAR(32) NOT NULL,       -- stress / energy / mood / sleep / voice_quality

  description TEXT NOT NULL,
  confidence_level DOUBLE PRECISION NOT NULL CHECK (confidence_level >= 0 AND confidence_level <= 1),

  evidence JSONB NOT NULL DEFAULT '{}'::jsonb,

  time_period VARCHAR(16) NOT NULL,    -- daily / weekly / monthly
  period_start DATE NOT NULL,
  period_end DATE NOT NULL,

  generated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  viewed_at TIMESTAMPTZ NULL,
  dismissed_at TIMESTAMPTZ NULL
);

CREATE INDEX IF NOT EXISTS idx_wellness_user_generated
  ON wellness_insights (user_id, generated_at DESC);

CREATE INDEX IF NOT EXISTS idx_wellness_viewed
  ON wellness_insights (viewed_at);


-- =========================
-- Week 9: background_jobs
-- =========================
CREATE TABLE IF NOT EXISTS background_jobs (
  id UUID PRIMARY KEY,

  job_type VARCHAR(64) NOT NULL,      -- voice_analysis / trend_computation / etc
  user_id UUID NULL,

  status VARCHAR(16) NOT NULL,        -- pending / processing / completed / failed
  priority INT NOT NULL DEFAULT 5 CHECK (priority >= 1 AND priority <= 5),

  input_data JSONB NOT NULL DEFAULT '{}'::jsonb,
  output_data JSONB NOT NULL DEFAULT '{}'::jsonb,

  error_message TEXT NULL,

  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  started_at TIMESTAMPTZ NULL,
  completed_at TIMESTAMPTZ NULL,

  retry_count INT NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_jobs_status_priority_created
  ON background_jobs (status, priority, created_at);

CREATE INDEX IF NOT EXISTS idx_jobs_user_created
  ON background_jobs (user_id, created_at DESC);