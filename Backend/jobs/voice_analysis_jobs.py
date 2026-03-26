import os
import json
import logging
import datetime
import uuid
from typing import Any, Dict, Optional
from dotenv import load_dotenv

import psycopg2
from psycopg2.extras import RealDictCursor

from Backend.services.voice_baseline_manager import VoiceBaselineManager
from Backend.services.health_signals_detector import HealthSignalsDetector
from Backend.database.db_adapter import PostgresDBInterface
from Backend.services.respiratory_analyzer import RespiratoryAnalyzer
from Backend.services.audio_features_extractor import AudioFeaturesExtractor
from Backend.services.neuro_speech_analyzer import NeuroSpeechAnalyzer
from Backend.services.wellness_insights_generator import WellnessInsightsGenerator

load_dotenv()
DB_URL = os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/voice_db")

# ---------------------------------------------------------
# Logging
# ---------------------------------------------------------
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# ---------------------------------------------------------
# JSON helpers (your tables store JSON as TEXT)
# ---------------------------------------------------------
def dumps_json(value: Any) -> str:
    """Serialize Python object -> JSON string for TEXT columns."""
    return json.dumps(value, ensure_ascii=False)

def loads_json(value: Any) -> Dict[str, Any]:
    """Deserialize JSON string -> dict safely."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


# ---------------------------------------------------------
# DB helper
# ---------------------------------------------------------
def get_db_connection():
    """
    Uses DATABASE_URL if provided; otherwise falls back to local.
    NOTE: Your current local schema uses TEXT ids/user_ids and JSON stored as TEXT.
    """
    if not os.environ.get("DATABASE_URL"):
        logger.warning("DATABASE_URL not set, using default local postgres")
    return psycopg2.connect(DB_URL)


# =========================================================
# Task 1: Deep feature extraction -> speech_patterns
# =========================================================
def extract_deep_features(user_id: str, audio_file_path: str, session_id: Optional[str] = None, transcript: Optional[str] = None, pattern_category: str = 'general') -> bool:
    """
    Extract features from audio and store them in speech_patterns.

    MATCHES YOUR CURRENT LOCAL SCHEMA:
    - speech_patterns.features is TEXT (JSON string)
    - speech_patterns.timestamp exists
    - ids/user_id/session_id are TEXT
    """
    logger.info(f"Starting deep feature extraction for user {user_id}, file {audio_file_path}")

    if not session_id:
        raise ValueError("session_id must be provided (do not generate it inside the background job)")

    # Extract real features using AudioFeaturesExtractor
    try:
        extractor = AudioFeaturesExtractor()
        y = extractor.load_audio(audio_file_path)
        
        prosodic_features = extractor.extract_prosodic_features(y)
        spectral_features = extractor.extract_spectral_features(y)
        voice_quality_metrics = extractor.extract_voice_quality_metrics(y)

        # Extract Respiratory Features
        resp_analyzer = RespiratoryAnalyzer()
        respiratory_features = resp_analyzer.analyze_audio(audio_file_path)

        # Extract Neuro Speech Features
        neuro_analyzer = NeuroSpeechAnalyzer()
        neuro_features = neuro_analyzer.analyze_audio(audio_file_path, transcript=transcript)
    except Exception as e:
        logger.error(f"Failed to extract features from {audio_file_path}: {e}")
        raise ValueError(f"Feature extraction failed: {e}")

    all_features: Dict[str, Any] = {
        "prosodic": prosodic_features,
        "spectral": spectral_features,
        "voice_quality": voice_quality_metrics,
        "respiratory": respiratory_features,
        "neuro": neuro_features,
    }

    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            # IMPORTANT: features is TEXT in your schema, so store JSON string (no ::jsonb cast)
            cursor.execute(
                """
                INSERT INTO speech_patterns
                (id, user_id, session_id, pattern_category, features, timestamp)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (
                    str(uuid.uuid4()),
                    str(user_id),
                    str(session_id),
                    pattern_category,
                    dumps_json(all_features),
                    datetime.datetime.utcnow(),
                ),
            )
            conn.commit()
            logger.info(f"Successfully stored speech patterns for user {user_id}")
    except Exception as e:
        logger.error(f"Error storing speech patterns: {e}")
        conn.rollback()
        raise
    finally:
        conn.close()

    return True


# =========================================================
# Task 2: Trend analysis -> wellness_insights
# =========================================================
def analyze_trends(user_id: str, days: int = 7) -> bool:
    """
    Trend analysis:
    - Fetch last N days of speech_patterns
    - Calculate simple aggregates
    - Store a weekly insight row in wellness_insights (Week 9 schema)

    NOTE:
    If you are NOT using the Week 9 schema locally yet, this insert will fail because
    wellness_insights won't exist. That's okay—create it when ready.
    """
    logger.info(f"Starting trend analysis for user {user_id}")

    now = datetime.datetime.utcnow()
    window_start = now - datetime.timedelta(days=days)
    period_start = window_start.date()
    period_end = now.date()

    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            # speech_patterns.timestamp exists in your schema
            cursor.execute(
                """
                SELECT features, timestamp
                FROM speech_patterns
                WHERE user_id = %s AND timestamp >= %s
                ORDER BY timestamp ASC
                """,
                (str(user_id), window_start),
            )

            records = cursor.fetchall()
            if not records:
                logger.info(f"No data available for trend analysis in the past {days} days for user {user_id}")
                return False

            parsed_records = []
            for r in records:
                feats = loads_json(r["features"])
                if feats:
                    parsed_records.append(feats)

            num_records = len(parsed_records)
            if num_records == 0:
                logger.info(f"No valid feature data available for trend analysis in the past {days} days for user {user_id}")
                return False

            # Extract key metrics over time
            f0_means = [float(r.get("prosodic", {}).get("f0_mean", 0.0) or 0.0) for r in parsed_records]
            f0_stds = [float(r.get("prosodic", {}).get("f0_std", 0.0) or 0.0) for r in parsed_records]

            # f0_range is a list [min, max]
            f0_mins = [
                float((r.get("prosodic", {}).get("f0_range", [0.0, 0.0]) or [0.0, 0.0])[0] or 0.0)
                for r in parsed_records
            ]
            f0_maxs = [
                float((r.get("prosodic", {}).get("f0_range", [0.0, 0.0]) or [0.0, 0.0])[1] or 0.0)
                for r in parsed_records
            ]

            speech_rates = [float(r.get("prosodic", {}).get("speech_rate", 0.0) or 0.0) for r in parsed_records]
            intensities = [float(r.get("prosodic", {}).get("intensity", 0.0) or 0.0) for r in parsed_records]

            jitters = [float(r.get("voice_quality", {}).get("jitter", 0.0) or 0.0) for r in parsed_records]
            shimmers = [float(r.get("voice_quality", {}).get("shimmer", 0.0) or 0.0) for r in parsed_records]
            hnrs = [float(r.get("voice_quality", {}).get("hnr", 0.0) or 0.0) for r in parsed_records]

            spectral_centroids = [float(r.get("spectral", {}).get("spectral_centroid", 0.0) or 0.0) for r in parsed_records]
            spectral_rolloffs = [float(r.get("spectral", {}).get("spectral_rolloff", 0.0) or 0.0) for r in parsed_records]
            zero_crossing_rates = [float(r.get("spectral", {}).get("zero_crossing_rate", 0.0) or 0.0) for r in parsed_records]

            # Respiratory metrics
            estimated_bpms = [float(r.get("respiratory", {}).get("metrics", {}).get("estimated_bpm", 0.0) or 0.0) for r in parsed_records]
            coughs_detected = [int(r.get("respiratory", {}).get("metrics", {}).get("coughs_detected", 0) or 0) for r in parsed_records]
            wheeze_detected_flags = [1 if r.get("respiratory", {}).get("metrics", {}).get("wheeze_detected", False) else 0 for r in parsed_records]
            stridor_detected_flags = [1 if r.get("respiratory", {}).get("metrics", {}).get("stridor_detected", False) else 0 for r in parsed_records]
            words_per_breaths = [float(r.get("respiratory", {}).get("metrics", {}).get("words_per_breath", 0.0) or 0.0) for r in parsed_records]
            breathy_voices = [1 if r.get("respiratory", {}).get("metrics", {}).get("has_breathy_voice", False) else 0 for r in parsed_records]
            breath_duration_avgs = [float(r.get("respiratory", {}).get("metrics", {}).get("breath_duration_avg", 0.0) or 0.0) for r in parsed_records]
            breath_intensity_avgs = [float(r.get("respiratory", {}).get("metrics", {}).get("breath_intensity_avg", 0.0) or 0.0) for r in parsed_records]
            total_words_estimated = [int(r.get("respiratory", {}).get("metrics", {}).get("total_words_estimated", 0) or 0) for r in parsed_records]
            interrupts_mid_sentence_flags = [1 if r.get("respiratory", {}).get("metrics", {}).get("interrupts_mid_sentence", False) else 0 for r in parsed_records]
            breath_regularity_vars = [float(r.get("respiratory", {}).get("metrics", {}).get("breath_regularity_variance", 0.0) or 0.0) for r in parsed_records]
            respiratory_signal_flags = [1 if r.get("respiratory", {}).get("has_respiratory_signals", False) else 0 for r in parsed_records]

            # Neuro metrics
            pause_counts = [float(r.get("neuro", {}).get("metrics", {}).get("pauses", {}).get("pause_count", 0.0) or 0.0) for r in parsed_records]
            max_pause_secs = [float(r.get("neuro", {}).get("metrics", {}).get("pauses", {}).get("max_pause_sec", 0.0) or 0.0) for r in parsed_records]
            mean_pause_secs = [float(r.get("neuro", {}).get("metrics", {}).get("pauses", {}).get("mean_pause_sec", 0.0) or 0.0) for r in parsed_records]
            total_pause_secs = [float(r.get("neuro", {}).get("metrics", {}).get("pauses", {}).get("total_pause_sec", 0.0) or 0.0) for r in parsed_records]
            median_pause_secs = [float(r.get("neuro", {}).get("metrics", {}).get("pauses", {}).get("median_pause_sec", 0.0) or 0.0) for r in parsed_records]
            pauses_ge_threshold = [float(r.get("neuro", {}).get("metrics", {}).get("pauses", {}).get("pauses_ge_threshold", 0.0) or 0.0) for r in parsed_records]

            ttrs = [float(r.get("neuro", {}).get("metrics", {}).get("language", {}).get("ttr", 0.0) or 0.0) for r in parsed_records]
            filled_pause_rates = [float(r.get("neuro", {}).get("metrics", {}).get("language", {}).get("filled_pause_rate", 0.0) or 0.0) for r in parsed_records]

            parkinsons_f0_stds = [float(r.get("neuro", {}).get("metrics", {}).get("parkinsons", {}).get("f0_std", 0.0) or 0.0) for r in parsed_records]
            tremor_scores = [float(r.get("neuro", {}).get("metrics", {}).get("parkinsons", {}).get("tremor_score", 0.0) or 0.0) for r in parsed_records]
            monotone_scores = [float(r.get("neuro", {}).get("metrics", {}).get("parkinsons", {}).get("monotone_score", 0.0) or 0.0) for r in parsed_records]
            hypophonia_scores = [float(r.get("neuro", {}).get("metrics", {}).get("parkinsons", {}).get("hypophonia_score", 0.0) or 0.0) for r in parsed_records]
            intensity_std_dbs = [float(r.get("neuro", {}).get("metrics", {}).get("parkinsons", {}).get("intensity_std_db", 0.0) or 0.0) for r in parsed_records]
            tremor_power_ratios = [float(r.get("neuro", {}).get("metrics", {}).get("parkinsons", {}).get("tremor_power_ratio", 0.0) or 0.0) for r in parsed_records]

            stroke_rate_cvs = [float(r.get("neuro", {}).get("metrics", {}).get("stroke_motor", {}).get("rate_cv", 0.0) or 0.0) for r in parsed_records]
            blur_flags = [1 if r.get("neuro", {}).get("metrics", {}).get("stroke_motor", {}).get("blur_flag", False) else 0 for r in parsed_records]
            blur_scores = [float(r.get("neuro", {}).get("metrics", {}).get("stroke_motor", {}).get("blur_score", 0.0) or 0.0) for r in parsed_records]
            pitch_jump_counts = [float(r.get("neuro", {}).get("metrics", {}).get("stroke_motor", {}).get("pitch_jump_count", 0.0) or 0.0) for r in parsed_records]
            pitch_jump_scores = [float(r.get("neuro", {}).get("metrics", {}).get("stroke_motor", {}).get("pitch_jump_score", 0.0) or 0.0) for r in parsed_records]
            instability_scores = [float(r.get("neuro", {}).get("metrics", {}).get("stroke_motor", {}).get("instability_score", 0.0) or 0.0) for r in parsed_records]
            max_pitch_jump_hzs = [float(r.get("neuro", {}).get("metrics", {}).get("stroke_motor", {}).get("max_pitch_jump_hz", 0.0) or 0.0) for r in parsed_records]
            mean_pitch_jump_hzs = [float(r.get("neuro", {}).get("metrics", {}).get("stroke_motor", {}).get("mean_pitch_jump_hz", 0.0) or 0.0) for r in parsed_records]
            blur_threshold_scores = [float(r.get("neuro", {}).get("metrics", {}).get("stroke_motor", {}).get("blur_threshold_score", 0.0) or 0.0) for r in parsed_records]
            pitch_jump_threshold_hzs = [float(r.get("neuro", {}).get("metrics", {}).get("stroke_motor", {}).get("pitch_jump_threshold_hz", 0.0) or 0.0) for r in parsed_records]
            pitch_jump_count_per_secs = [float(r.get("neuro", {}).get("metrics", {}).get("stroke_motor", {}).get("pitch_jump_count_per_sec", 0.0) or 0.0) for r in parsed_records]
            formant_mean_bandwidth_hzs = [float(r.get("neuro", {}).get("metrics", {}).get("stroke_motor", {}).get("formant_mean_bandwidth_hz", 0.0) or 0.0) for r in parsed_records]

            adhd_rate_cvs = [float(r.get("neuro", {}).get("metrics", {}).get("adhd_acoustic", {}).get("rate_cv", 0.0) or 0.0) for r in parsed_records]
            adhd_thresholds = [float(r.get("neuro", {}).get("metrics", {}).get("adhd_acoustic", {}).get("threshold", 0.0) or 0.0) for r in parsed_records]

            # Calculate averages
            avg_f0 = float(sum(f0_means)) / float(num_records) if num_records > 0 else 0.0
            avg_f0_std = float(sum(f0_stds)) / float(num_records) if num_records > 0 else 0.0
            avg_f0_min = float(sum(f0_mins)) / float(num_records) if num_records > 0 else 0.0
            avg_f0_max = float(sum(f0_maxs)) / float(num_records) if num_records > 0 else 0.0
            avg_speech_rate = float(sum(speech_rates)) / float(num_records) if num_records > 0 else 0.0
            avg_intensity = float(sum(intensities)) / float(num_records) if num_records > 0 else 0.0

            avg_jitter = float(sum(jitters)) / float(num_records) if num_records > 0 else 0.0
            avg_shimmer = float(sum(shimmers)) / float(num_records) if num_records > 0 else 0.0
            avg_hnr = float(sum(hnrs)) / float(num_records) if num_records > 0 else 0.0

            avg_spectral_centroid = float(sum(spectral_centroids)) / float(num_records) if num_records > 0 else 0.0
            avg_spectral_rolloff = float(sum(spectral_rolloffs)) / float(num_records) if num_records > 0 else 0.0
            avg_zero_crossing_rate = float(sum(zero_crossing_rates)) / float(num_records) if num_records > 0 else 0.0

            # Respiratory averages / counts
            avg_estimated_bpm = float(sum(estimated_bpms)) / float(num_records) if num_records > 0 else 0.0
            total_coughs = sum(coughs_detected)
            wheeze_occurrences = sum(wheeze_detected_flags)
            stridor_occurrences = sum(stridor_detected_flags)
            avg_words_per_breath = float(sum(words_per_breaths)) / float(num_records) if num_records > 0 else 0.0
            breathy_voice_days = sum(breathy_voices)
            avg_breath_duration = float(sum(breath_duration_avgs)) / float(num_records) if num_records > 0 else 0.0
            avg_breath_intensity = float(sum(breath_intensity_avgs)) / float(num_records) if num_records > 0 else 0.0
            avg_total_words_estimated = float(sum(total_words_estimated)) / float(num_records) if num_records > 0 else 0.0
            interrupts_mid_sentence_occurrences = sum(interrupts_mid_sentence_flags)
            avg_breath_regularity_variance = float(sum(breath_regularity_vars)) / float(num_records) if num_records > 0 else 0.0
            respiratory_signal_days = sum(respiratory_signal_flags)

            # Neuro averages / counts
            avg_pause_count = float(sum(pause_counts)) / float(num_records) if num_records > 0 else 0.0
            avg_max_pause_sec = float(sum(max_pause_secs)) / float(num_records) if num_records > 0 else 0.0
            avg_mean_pause_sec = float(sum(mean_pause_secs)) / float(num_records) if num_records > 0 else 0.0
            avg_total_pause_sec = float(sum(total_pause_secs)) / float(num_records) if num_records > 0 else 0.0
            avg_median_pause_sec = float(sum(median_pause_secs)) / float(num_records) if num_records > 0 else 0.0
            avg_pauses_ge_threshold = float(sum(pauses_ge_threshold)) / float(num_records) if num_records > 0 else 0.0

            avg_ttr = float(sum(ttrs)) / float(num_records) if num_records > 0 else 0.0
            avg_filled_pause_rate = float(sum(filled_pause_rates)) / float(num_records) if num_records > 0 else 0.0

            avg_parkinsons_f0_std = float(sum(parkinsons_f0_stds)) / float(num_records) if num_records > 0 else 0.0
            avg_tremor_score = float(sum(tremor_scores)) / float(num_records) if num_records > 0 else 0.0
            avg_monotone_score = float(sum(monotone_scores)) / float(num_records) if num_records > 0 else 0.0
            avg_hypophonia_score = float(sum(hypophonia_scores)) / float(num_records) if num_records > 0 else 0.0
            avg_intensity_std_db = float(sum(intensity_std_dbs)) / float(num_records) if num_records > 0 else 0.0
            avg_tremor_power_ratio = float(sum(tremor_power_ratios)) / float(num_records) if num_records > 0 else 0.0

            avg_rate_cv = float(sum(stroke_rate_cvs)) / float(num_records) if num_records > 0 else 0.0
            blur_occurrences = sum(blur_flags)
            avg_blur_score = float(sum(blur_scores)) / float(num_records) if num_records > 0 else 0.0
            avg_pitch_jump_count = float(sum(pitch_jump_counts)) / float(num_records) if num_records > 0 else 0.0
            avg_pitch_jump_score = float(sum(pitch_jump_scores)) / float(num_records) if num_records > 0 else 0.0
            avg_instability_score = float(sum(instability_scores)) / float(num_records) if num_records > 0 else 0.0
            avg_max_pitch_jump_hz = float(sum(max_pitch_jump_hzs)) / float(num_records) if num_records > 0 else 0.0
            avg_mean_pitch_jump_hz = float(sum(mean_pitch_jump_hzs)) / float(num_records) if num_records > 0 else 0.0
            avg_blur_threshold_score = float(sum(blur_threshold_scores)) / float(num_records) if num_records > 0 else 0.0
            avg_pitch_jump_threshold_hz = float(sum(pitch_jump_threshold_hzs)) / float(num_records) if num_records > 0 else 0.0
            avg_pitch_jump_count_per_sec = float(sum(pitch_jump_count_per_secs)) / float(num_records) if num_records > 0 else 0.0
            avg_formant_mean_bandwidth_hz = float(sum(formant_mean_bandwidth_hzs)) / float(num_records) if num_records > 0 else 0.0

            avg_adhd_rate_cv = float(sum(adhd_rate_cvs)) / float(num_records) if num_records > 0 else 0.0
            avg_adhd_threshold = float(sum(adhd_thresholds)) / float(num_records) if num_records > 0 else 0.0

            # Detect trend (comparing first half vs second half of f0_mean as a proxy for 'overall trend')
            trend_status = "stable"
            if num_records >= 2:
                half = int(num_records / 2)
                first_half_sum = sum(f0_means[i] for i in range(half))
                first_half_avg = float(first_half_sum) / float(half) if half > 0 else 0.0

                second_half_count = num_records - half
                second_half_sum = sum(f0_means[i] for i in range(half, num_records))
                second_half_avg = float(second_half_sum) / float(second_half_count) if second_half_count > 0 else 0.0

                # If change is more than 5%, consider it a trend
                if first_half_avg > 0:
                    change = (second_half_avg - first_half_avg) / first_half_avg
                    if change > 0.05:
                        trend_status = "increasing"
                    elif change < -0.05:
                        trend_status = "decreasing"

            evidence = {
                "period_days": days,
                "records_analyzed": num_records,
                "overall_trend": trend_status,
                "metrics_averages": {
                    "f0_mean": float(f"{avg_f0:.2f}"),
                    "f0_std": float(f"{avg_f0_std:.2f}"),
                    "f0_range": [float(f"{avg_f0_min:.2f}"), float(f"{avg_f0_max:.2f}")],
                    "speech_rate": float(f"{avg_speech_rate:.2f}"),
                    "intensity": float(f"{avg_intensity:.2f}"),
                    "jitter": float(f"{avg_jitter:.4f}"),
                    "shimmer": float(f"{avg_shimmer:.4f}"),
                    "hnr": float(f"{avg_hnr:.2f}"),
                    "spectral_centroid": float(f"{avg_spectral_centroid:.2f}"),
                    "spectral_rolloff": float(f"{avg_spectral_rolloff:.2f}"),
                    "zero_crossing_rate": float(f"{avg_zero_crossing_rate:.4f}"),

                    "estimated_bpm": float(f"{avg_estimated_bpm:.2f}"),
                    "total_coughs": total_coughs,
                    "wheeze_occurrences": wheeze_occurrences,
                    "stridor_occurrences": stridor_occurrences,
                    "avg_words_per_breath": float(f"{avg_words_per_breath:.2f}"),
                    "breathy_voice_occurrences": breathy_voice_days,
                    "avg_breath_duration": float(f"{avg_breath_duration:.2f}"),
                    "avg_breath_intensity": float(f"{avg_breath_intensity:.8f}"),
                    "avg_total_words_estimated": float(f"{avg_total_words_estimated:.2f}"),
                    "interrupts_mid_sentence_occurrences": interrupts_mid_sentence_occurrences,
                    "avg_breath_regularity_variance": float(f"{avg_breath_regularity_variance:.4f}"),
                    "respiratory_signal_days": respiratory_signal_days,

                    "avg_pause_count": float(f"{avg_pause_count:.2f}"),
                    "avg_max_pause_sec": float(f"{avg_max_pause_sec:.2f}"),
                    "avg_mean_pause_sec": float(f"{avg_mean_pause_sec:.2f}"),
                    "avg_total_pause_sec": float(f"{avg_total_pause_sec:.2f}"),
                    "avg_median_pause_sec": float(f"{avg_median_pause_sec:.2f}"),
                    "avg_pauses_ge_threshold": float(f"{avg_pauses_ge_threshold:.2f}"),

                    "avg_ttr": float(f"{avg_ttr:.4f}"),
                    "avg_filled_pause_rate": float(f"{avg_filled_pause_rate:.4f}"),

                    "avg_parkinsons_f0_std": float(f"{avg_parkinsons_f0_std:.2f}"),
                    "avg_tremor_score": float(f"{avg_tremor_score:.4f}"),
                    "avg_monotone_score": float(f"{avg_monotone_score:.4f}"),
                    "avg_hypophonia_score": float(f"{avg_hypophonia_score:.4f}"),
                    "avg_intensity_std_db": float(f"{avg_intensity_std_db:.2f}"),
                    "avg_tremor_power_ratio": float(f"{avg_tremor_power_ratio:.4f}"),

                    "avg_rate_cv": float(f"{avg_rate_cv:.4f}"),
                    "blur_occurrences": blur_occurrences,
                    "avg_blur_score": float(f"{avg_blur_score:.4f}"),
                    "avg_pitch_jump_count": float(f"{avg_pitch_jump_count:.2f}"),
                    "avg_pitch_jump_score": float(f"{avg_pitch_jump_score:.4f}"),
                    "avg_instability_score": float(f"{avg_instability_score:.4f}"),
                    "avg_max_pitch_jump_hz": float(f"{avg_max_pitch_jump_hz:.2f}"),
                    "avg_mean_pitch_jump_hz": float(f"{avg_mean_pitch_jump_hz:.2f}"),
                    "avg_blur_threshold_score": float(f"{avg_blur_threshold_score:.4f}"),
                    "avg_pitch_jump_threshold_hz": float(f"{avg_pitch_jump_threshold_hz:.2f}"),
                    "avg_pitch_jump_count_per_sec": float(f"{avg_pitch_jump_count_per_sec:.4f}"),
                    "avg_formant_mean_bandwidth_hz": float(f"{avg_formant_mean_bandwidth_hz:.2f}"),

                    "avg_adhd_rate_cv": float(f"{avg_adhd_rate_cv:.4f}"),
                    "avg_adhd_threshold": float(f"{avg_adhd_threshold:.2f}"),
                },
            }

            # Generate human readable insights using the new generator
            generator = WellnessInsightsGenerator()
            insights_list = generator.generate_insights(evidence)

            # Pick the primary insight for the description column.
            # Prefer more "actionable" insight types when present instead of always
            # defaulting to the first (usually 'consistency'). Also map the chosen
            # insight type into top-level (insight_type, category) for easier querying.
            description = "No significant voice trends detected this week."
            confidence = 0.50
            db_insight_type = "trend"
            db_category = "voice_quality"
            if insights_list:
                priority_order = [
                    "observation",              # stress / fatigue / sleep_deprivation
                    "neuro_observation",
                    "respiratory_observation",
                    "voice_quality",
                    "trend",
                    "recovery",
                    "consistency",
                ]
                chosen = None
                for p_type in priority_order:
                    for ins in insights_list:
                        if ins.get("type") == p_type:
                            chosen = ins
                            break
                    if chosen:
                        break
                if not chosen:
                    chosen = insights_list[0]
                
                special_insights = [ins for ins in insights_list if ins.get("type") not in ("consistency", "stable")]
                if special_insights:
                    description = " ".join([ins.get("insight_text") for ins in special_insights])
                else:
                    description = chosen.get("insight_text", description)
                
                confidence = float(chosen.get("confidence", confidence))

                chosen_type = chosen.get("type")
                if chosen_type == "neuro_observation":
                    db_insight_type = "observation"
                    db_category = "neuro"
                elif chosen_type == "respiratory_observation":
                    db_insight_type = "observation"
                    db_category = "respiratory"
                elif chosen_type == "voice_quality":
                    db_insight_type = "observation"
                    db_category = "voice_quality"
                elif chosen_type == "trend":
                    db_insight_type = "trend"
                    db_category = "voice_quality"
                elif chosen_type == "consistency":
                    db_insight_type = "observation"
                    db_category = "voice_quality"
                elif chosen_type == "observation" or chosen_type == "recovery":
                    db_insight_type = "observation"
                    db_category = "health_signals"

            # Store full insights list in evidence
            evidence["generated_insights"] = insights_list

            # Duplicate guard for the same window/category/type
            time_period_label = 'daily' if days == 1 else 'weekly'
            cursor.execute(
                """
                SELECT 1
                FROM wellness_insights
                WHERE user_id = %s
                  AND time_period = %s
                  AND insight_type = 'trend'
                  AND category = 'voice_quality'
                  AND period_start = %s
                  AND period_end = %s
                LIMIT 1
                """,
                (str(user_id), time_period_label, period_start, period_end),
            )
            if cursor.fetchone():
                logger.info(f"{time_period_label.capitalize()} trend insight already exists for user {user_id} ({period_start} -> {period_end})")
                return True

            cursor.execute(
                """
                INSERT INTO wellness_insights
                (id, user_id, insight_type, category, description, confidence_level,
                 evidence, time_period, period_start, period_end, generated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s)
                """,
                (
                    str(uuid.uuid4()),
                    str(user_id),
                    "trend",
                    "voice_quality",
                    description,
                    float(confidence),
                    dumps_json(evidence),  # evidence is JSONB in Week 9 schema
                    time_period_label,
                    period_start,
                    period_end,
                    now,
                ),
            )

            conn.commit()
            logger.info(f"Successfully generated and stored trend analysis for user {user_id}")

    except Exception as e:
        logger.error(f"Error in trend analysis: {e}")
        conn.rollback()
        raise
    finally:
        conn.close()

    return True




# =========================================================
# Task 4: Daily Summary -> wellness_insights
# =========================================================
def analyze_daily_summary(user_id: str) -> bool:
    """
    Daily summary:
    - Reads today's data from speech_patterns and health_signals
    - Summarizes it using WellnessInsightsGenerator
    - Inserts a daily insight row into wellness_insights
    """
    logger.info(f"Generating daily summary for user {user_id}")
    
    now = datetime.datetime.utcnow()
    one_day_ago = now - datetime.timedelta(days=1)
    period_start = one_day_ago.date()
    period_end = now.date()

    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            # 1. Duplicate guard - don't generate if we already did today
            cursor.execute(
                """
                SELECT 1 FROM wellness_insights
                WHERE user_id = %s
                  AND time_period = 'daily'
                  AND period_start = %s
                  AND period_end = %s
                LIMIT 1
                """,
                (str(user_id), period_start, period_end)
            )
            if cursor.fetchone():
                logger.info(f"Daily insight already exists for user {user_id}")
                return True

            # 2. Fetch raw speech patterns from today to get a sense of volume/basic averages
            cursor.execute(
                """
                SELECT features, timestamp
                FROM speech_patterns
                WHERE user_id = %s AND timestamp >= %s
                ORDER BY timestamp ASC
                """,
                (str(user_id), one_day_ago),
            )
            records = cursor.fetchall()

            # We need to construct the `aggregated_data` dictionary the generator expects
            metrics_dict: Dict[str, Any] = {}
            aggregated_data: Dict[str, Any] = {
                "period_days": 1,
                "overall_trend": "stable", # Default for 1 day
                "metrics_averages": metrics_dict
            }

            if records:
                parsed_records = []
                for r in records:
                    f = loads_json(r["features"])
                    if f: parsed_records.append(f)
                
                num_records = len(parsed_records)
                if num_records > 0:
                    # Voice Quality
                    jitter_sum = sum(float(r.get("voice_quality", {}).get("jitter", 0.0) or 0.0) for r in parsed_records)
                    shimmer_sum = sum(float(r.get("voice_quality", {}).get("shimmer", 0.0) or 0.0) for r in parsed_records)
                    hnr_sum = sum(float(r.get("voice_quality", {}).get("hnr", 0.0) or 0.0) for r in parsed_records)

                    # Respiratory
                    wheeze_occurrences = sum(1 if r.get("respiratory", {}).get("metrics", {}).get("wheeze_detected", False) else 0 for r in parsed_records)
                    respiratory_signals = sum(1 if r.get("respiratory", {}).get("has_respiratory_signals", False) else 0 for r in parsed_records)
                    words_per_breath_sum = sum(float(r.get("respiratory", {}).get("metrics", {}).get("words_per_breath", 0.0) or 0.0) for r in parsed_records)
                    breath_reg_var_sum = sum(float(r.get("respiratory", {}).get("metrics", {}).get("breath_regularity_variance", 0.0) or 0.0) for r in parsed_records)

                    # Neuro
                    pause_sum = sum(float(r.get("neuro", {}).get("metrics", {}).get("pauses", {}).get("pause_count", 0.0) or 0.0) for r in parsed_records)
                    mean_pause_sec_sum = sum(float(r.get("neuro", {}).get("metrics", {}).get("pauses", {}).get("mean_pause_sec", 0.0) or 0.0) for r in parsed_records)
                    blur_score_sum = sum(float(r.get("neuro", {}).get("metrics", {}).get("stroke_motor", {}).get("blur_score", 0.0) or 0.0) for r in parsed_records)
                    instability_score_sum = sum(float(r.get("neuro", {}).get("metrics", {}).get("stroke_motor", {}).get("instability_score", 0.0) or 0.0) for r in parsed_records)
                    
                    aggregated_data["metrics_averages"] = {
                        "jitter": jitter_sum / num_records,
                        "shimmer": shimmer_sum / num_records,
                        "hnr": hnr_sum / num_records,
                        "wheeze_occurrences": wheeze_occurrences,  # raw count
                        "respiratory_signal_days": respiratory_signals, # treating samples as occurrences for daily
                        "avg_words_per_breath": words_per_breath_sum / num_records,
                        "avg_breath_regularity_variance": breath_reg_var_sum / num_records,
                        "avg_pause_count": pause_sum / num_records,
                        "avg_mean_pause_sec": mean_pause_sec_sum / num_records,
                        "avg_blur_score": blur_score_sum / num_records,
                        "avg_instability_score": instability_score_sum / num_records
                    }

            # 3. Fetch anomalies (health_signals) from today
            cursor.execute(
                """
                SELECT signal_type, confidence_score, created_at as timestamp
                FROM health_signals
                WHERE user_id = %s AND created_at >= %s
                ORDER BY created_at ASC
                """,
                (str(user_id), one_day_ago),
            )
            signals_history_raw = cursor.fetchall()
            
            # Format signals for the generator
            signals_history = []
            for sig in signals_history_raw:
                signals_history.append({
                    "signal_type": sig["signal_type"],
                    "timestamp": sig["timestamp"].isoformat() + "Z" if isinstance(sig.get("timestamp"), datetime.datetime) else ""
                })

            # If no data at all, nothing to generate
            if not records and not signals_history:
                logger.info(f"No voice data or signals found today for {user_id}")
                return False

            # 4. Generate the insights using WellnessInsightsGenerator
            generator = WellnessInsightsGenerator()
            insights_list = generator.generate_insights(aggregated_data, signals_history)

            # Choose a primary description with the same priority rules as weekly:
            # prefer stress/fatigue/sleep (observation), then neuro/respiratory/voice_quality,
            # then trend/consistency. Map the chosen type into (insight_type, category)
            # for the top-level wellness_insights row.
            description = "Your voice patterns were stable today."
            confidence = 0.50
            db_insight_type = "observation"
            db_category = "voice_quality"
            if insights_list:
                priority_order = [
                    "observation",              # stress / fatigue / sleep_deprivation
                    "neuro_observation",
                    "respiratory_observation",
                    "voice_quality",
                    "trend",
                    "recovery",
                    "consistency",
                ]
                chosen = None
                for p_type in priority_order:
                    for ins in insights_list:
                        if ins.get("type") == p_type:
                            chosen = ins
                            break
                    if chosen:
                        break
                if not chosen:
                    chosen = insights_list[0]
                
                special_insights = [ins for ins in insights_list if ins.get("type") not in ("consistency", "stable")]
                if special_insights:
                    description = " ".join([ins.get("insight_text") for ins in special_insights])
                else:
                    description = chosen.get("insight_text", description)
                
                confidence = float(chosen.get("confidence", confidence))

                chosen_type = chosen.get("type")
                if chosen_type == "neuro_observation":
                    db_insight_type = "observation"
                    db_category = "neuro"
                elif chosen_type == "respiratory_observation":
                    db_insight_type = "observation"
                    db_category = "respiratory"
                elif chosen_type == "voice_quality":
                    db_insight_type = "observation"
                    db_category = "voice_quality"
                elif chosen_type == "trend":
                    db_insight_type = "trend"
                    db_category = "voice_quality"
                elif chosen_type == "consistency":
                    db_insight_type = "observation"
                    db_category = "voice_quality"
                elif chosen_type == "observation" or chosen_type == "recovery":
                    db_insight_type = "observation"
                    db_category = "health_signals"

            evidence = {
                "generated_insights": insights_list,
                "samples_analyzed": len(records),
                "signals_detected": len(signals_history)
            }

            # 5. Insert into wellness_insights
            cursor.execute(
                """
                INSERT INTO wellness_insights
                (id, user_id, insight_type, category, description, confidence_level,
                 evidence, time_period, period_start, period_end, generated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s)
                """,
                (
                    str(uuid.uuid4()),
                    str(user_id),
                    db_insight_type,
                    db_category,
                    description,
                    float(confidence),
                    dumps_json(evidence),
                    "daily",
                    period_start,
                    period_end,
                    now,
                ),
            )
            conn.commit()
            logger.info(f"Successfully created daily summary for user {user_id}")

    except Exception as e:
        logger.error(f"Error generating daily summary: {e}")
        conn.rollback()
        raise
    finally:
        conn.close()

    return True


# =========================================================
# Task 3: Anomaly detection -> health_signals
# =========================================================
def detect_anomalies(user_id: str, current_features: Dict[str, Any]) -> bool:
    """
    Compare current patterns to baseline using VoiceBaselineManager 
    and HealthSignalsDetector, then store alerts into health_signals.
    """
    logger.info(f"Starting anomaly detection for user {user_id}")

    try:
        db_interface = PostgresDBInterface(DB_URL)
        baseline_manager = VoiceBaselineManager(db_interface=db_interface)
        detector = HealthSignalsDetector()

        # 1. Let the Baseline Manager do the EMA Math & save to voice_profiles
        deviations = baseline_manager.process_sample(user_id, current_features)
        
        # 1b. Check Respiratory features which were calculated during deep extraction (Doesn't need baseline!)
        respiratory_result = {"confidence_score": 0.0, "signal_type": "respiratory_issues", "explanation": ""}
        resp_data = current_features.get("respiratory", {})
        primary_pattern = resp_data.get("primary_pattern", "normal")
        
        if primary_pattern != "normal":
            # Map the respiratory pattern to a high confidence score so it saves to the database
            respiratory_result["signal_type"] = primary_pattern
            respiratory_result["confidence_score"] = 0.8
            
            # Build an explanation from the metrics
            metrics = resp_data.get("metrics", {})
            issues = []
            if metrics.get("wheeze_detected"): issues.append("Wheezing detected")
            if metrics.get("stridor_detected"): issues.append("Stridor (high-pitched breathing) detected")
            if metrics.get("coughs_detected", 0) > 0: issues.append(f"{metrics.get('coughs_detected')} coughs detected")
            if metrics.get("has_breathy_voice"): issues.append("Breathy voice pattern identified")
            
            respiratory_result["explanation"] = " and ".join(issues) if issues else f"Abnormal respiratory pattern: {primary_pattern.replace('_', ' ')}"
        
        results_to_save = [respiratory_result]
        
        # 1c. Check Neuro Speech features which were calculated during deep extraction (Doesn't need baseline!)
        neuro_data = current_features.get("neuro", {})
        neuro_signals = neuro_data.get("signals", [])
        for signal in neuro_signals:
            results_to_save.append({
                "signal_type": signal["type"],
                "confidence_score": signal["confidence"],
                "explanation": f"{signal['label']}: {signal['details']}"
            })
        
        # 2. Let the Detector apply the logical Rules (Needs baseline)
        if deviations and deviations.get("status") != "initializing":
            stress_result = detector.detect_stress_signals(deviations)
            anxiety_result = detector.detect_anxiety_patterns(deviations)
            fatigue_result = detector.detect_fatigue_patterns(deviations)
            sleep_result = detector.detect_sleep_deprivation(deviations)
            results_to_save.extend([stress_result, anxiety_result, fatigue_result, sleep_result])
        else:
            logger.info(f"User {user_id} is initializing their baseline. Skipping baseline-dependent anomalies.")
        
        # 3. Save triggered alerts to Database!
        conn = get_db_connection()
        try:
            with conn.cursor() as cursor:
                session_id = current_features.get("session_id", "")
                
                # Check all detector results and insert into health_signals if confidence_score > 0.4
                for result in results_to_save:
                    if result["confidence_score"] >= 0.4:
                        logger.warning(f"Health Signal detected for user {user_id}: {result['signal_type']} (Confidence: {result['confidence_score']})")
                        
                        cursor.execute(
                            """
                            INSERT INTO health_signals
                            (id, user_id, signal_type, confidence_score,
                             raw_features, baseline_comparison,
                             explanation, session_id, created_at)
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                            """,
                            (
                                str(uuid.uuid4()),
                                str(user_id),
                                result["signal_type"],
                                result["confidence_score"],
                                dumps_json(current_features),
                                dumps_json(result.get("baseline_comparison", deviations)),
                                result["explanation"],
                                str(session_id),
                                datetime.datetime.utcnow(),
                            ),
                        )
                conn.commit()
                logger.info(f"Anomaly detection complete for user {user_id}")
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            conn.close()

    except Exception as e:
        logger.error(f"Error in anomaly detection: {e}")
        raise

    return True


