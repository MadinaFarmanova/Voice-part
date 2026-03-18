
-- Admin Dashboard Queries

-- 1. View all user baselines sorted by confidence
SELECT user_id, f0_baseline, speech_rate_baseline, baseline_confidence, sample_count, last_updated
FROM voice_profiles
ORDER BY baseline_confidence DESC;

-- 2. View recent health signals for a specific user
-- Replace 'USER_UUID' with actual ID
SELECT signal_type, confidence_score, explanation, created_at
FROM health_signals
WHERE user_id = 'USER_UUID'
ORDER BY created_at DESC
LIMIT 20;

-- 3. Analyze signal trends (count per type per day)
SELECT DATE(created_at) as day, signal_type, COUNT(*) as count
FROM health_signals
GROUP BY day, signal_type
ORDER BY day DESC, count DESC;

-- 4. Find users with high fatigue frequency
SELECT user_id, COUNT(*) as fatigue_count
FROM health_signals
WHERE signal_type = 'fatigue'
GROUP BY user_id
HAVING COUNT(*) > 5
ORDER BY fatigue_count DESC;
