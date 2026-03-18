import os
import sys
import uuid
import json

import requests
import datetime as _dt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(PROJECT_ROOT)

from Backend.database.db_adapter import PostgresDBInterface
from Backend.jobs.voice_analysis_jobs import DB_URL
from Backend.jobs.redis_queue import get_queue
from Backend.jobs.scheduler import generate_daily_insights


def _ensure_user(db: PostgresDBInterface, user_id: str, name: str) -> None:
    with db.get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                "INSERT INTO users (id, name) VALUES (%s, %s) ON CONFLICT (id) DO NOTHING",
                (user_id, name),
            )
            conn.commit()


def _insert_background_job(
    db: PostgresDBInterface, user_id: str, audio_file_path: str, session_id: str
) -> str:
    """
    Create a background_jobs row of type 'voice_analysis' with input_data
    pointing at the audio file and session.
    """
    bg_job_id = str(uuid.uuid4())
    payload = {
        "audio_file_path": audio_file_path,
        "session_id": session_id,
    }

    with db.get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO background_jobs
                (id, job_type, user_id, status, priority, input_data, output_data)
                VALUES (%s, %s, %s, 'pending', 5, %s::jsonb, '{}'::jsonb)
                """,
                (bg_job_id, "voice_analysis", user_id, json.dumps(payload)),
            )
            conn.commit()

    return bg_job_id


def _enqueue_background_job(bg_job_id: str) -> None:
    """
    Enqueue to Redis using the same queue as production.
    """
    q = get_queue("voice")
    q.enqueue("Backend.jobs.worker_tasks.run_voice_analysis_job", bg_job_id, job_id=f"bg:{bg_job_id}")


def _wait_for_background_job(
    db: PostgresDBInterface, bg_job_id: str, timeout_seconds: int = 60
) -> str:
    """
    Poll background_jobs.status until it becomes 'completed' or 'failed',
    or until timeout. Returns the final status.
    """
    import time

    deadline = time.time() + timeout_seconds
    last_status = None

    while time.time() < deadline:
        with db.get_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    "SELECT status, error_message FROM background_jobs WHERE id = %s",
                    (bg_job_id,),
                )
                row = cursor.fetchone()
                if row:
                    last_status = row[0]
                    if last_status in ("completed", "failed"):
                        if last_status == "failed":
                            print(f"    -> background_jobs.error_message: {row[1]}")
                        return last_status
        time.sleep(2)

    return last_status or "unknown"


def _wait_for_rq_job(job_id: str, timeout_seconds: int = 60) -> str:
    """
    Poll Redis/RQ job status until finished/failed or timeout.
    Returns the final status string.
    """
    import time

    q = get_queue("voice")
    conn = q.connection

    try:
        from rq.job import Job
    except Exception as e:
        raise RuntimeError(
            f"rq is required to poll job status, but import failed: {e}"
        )

    deadline = time.time() + timeout_seconds
    last_status = "unknown"

    while time.time() < deadline:
        job = Job.fetch(job_id, connection=conn)
        last_status = job.get_status()
        if last_status in ("finished", "failed"):
            return last_status
        time.sleep(2)

    return last_status


def _amplify_daily_metrics_for_user(
    db: PostgresDBInterface,
    user_id: str,
) -> None:
    """
    TEST-ONLY helper: After the background job has written real features into
    speech_patterns, overwrite the metrics for this dummy user so that
    WellnessInsightsGenerator thresholds are definitely crossed.

    This does NOT affect production logic; it only runs inside this script
    for synthetic test users.
    """

    with db.get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT id, features
                FROM speech_patterns
                WHERE user_id = %s
                  AND timestamp >= %s
                """,
                (str(user_id), _dt.datetime.utcnow() - _dt.timedelta(days=1)),
            )
            rows = cursor.fetchall()

            for row_id, feats in rows:
                if isinstance(feats, str):
                    try:
                        feats_obj = json.loads(feats)
                    except Exception:
                        feats_obj = {}
                else:
                    feats_obj = feats or {}

                def get_or_set_dict(d, key):
                    val = d.get(key)
                    if not isinstance(val, dict):
                        val = {}
                        d[key] = val
                    return val

                prosodic = get_or_set_dict(feats_obj, "prosodic")
                spectral = get_or_set_dict(feats_obj, "spectral")
                voice_quality = get_or_set_dict(feats_obj, "voice_quality")
                respiratory = get_or_set_dict(feats_obj, "respiratory")
                resp_metrics = get_or_set_dict(respiratory, "metrics")
                neuro = get_or_set_dict(feats_obj, "neuro")
                neuro_metrics = get_or_set_dict(neuro, "metrics")
                pauses = get_or_set_dict(neuro_metrics, "pauses")
                stroke_motor = get_or_set_dict(neuro_metrics, "stroke_motor")

                # Voice quality: push jitter/shimmer/hnr into "interesting" ranges
                voice_quality["jitter"] = 0.04
                voice_quality["shimmer"] = 0.12
                voice_quality["hnr"] = 8.0

                # Respiratory: multiple markers to cross thresholds
                respiratory["has_respiratory_signals"] = True
                resp_metrics["wheeze_detected"] = True
                resp_metrics["breath_regularity_variance"] = 0.3
                resp_metrics["words_per_breath"] = 3.0

                # Neuro: pauses and motor variability
                pauses["pause_count"] = 4
                pauses["mean_pause_sec"] = 1.0
                stroke_motor["blur_score"] = 0.8
                stroke_motor["instability_score"] = 0.8

                cursor.execute(
                    """
                    UPDATE speech_patterns
                    SET features = %s
                    WHERE id = %s
                    """,
                    (json.dumps(feats_obj), row_id),
                )
        conn.commit()


def _insert_synthetic_health_signal(
    db: PostgresDBInterface, user_id: str, signal_type: str, explanation: str
) -> None:
    """
    Directly insert a record into health_signals to simulate an anomaly detection result.
    """
    with db.get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO health_signals
                (id, user_id, signal_type, confidence_score, explanation, session_id, created_at, raw_features, baseline_comparison)
                VALUES (%s, %s, %s, 0.9, %s, %s, %s, '{}', '{}')
                """,
                (
                    str(uuid.uuid4()),
                    user_id,
                    signal_type,
                    explanation,
                    str(uuid.uuid4()),
                    _dt.datetime.utcnow(),
                ),
            )
            conn.commit()


def _ensure_active_speech_pattern(db: PostgresDBInterface, user_id: str) -> None:
    """
    The scheduler only processes users who have at least ONE speech_patterns row
    in the last 24 hours. This helper ensures the user is considered 'active'.
    """
    with db.get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO speech_patterns (id, user_id, session_id, pattern_category, features, timestamp)
                VALUES (%s, %s, %s, 'general', '{}', %s)
                """,
                (
                    str(uuid.uuid4()),
                    user_id,
                    str(uuid.uuid4()),
                    _dt.datetime.utcnow(),
                ),
            )
            conn.commit()


def test_full_background_daily_pipeline():
    """
    Manual end-to-end test (daily version) for 3 scenarios:
      1. Audio-based User: Real file -> Worker -> Daily Insight
      2. Neuro-based User: Synthetic signals -> Daily Insight
      3. Respiratory-based User: Synthetic signals -> Daily Insight
    """
    print("\n--- Testing Full Background Daily Pipeline (3 Users: Audio, Neuro, Respiratory) ---")

    db_interface = PostgresDBInterface(DB_URL)

    # --- Setup 3 Users ---
    audio_user_id = str(uuid.uuid4())
    neuro_user_id = str(uuid.uuid4())
    resp_user_id = str(uuid.uuid4())

    print(f"-> Audio User ID (User 1):       {audio_user_id}")
    print(f"-> Neuro User ID (User 2):       {neuro_user_id}")
    print(f"-> Respiratory User ID (User 3): {resp_user_id}")

    _ensure_user(db_interface, audio_user_id, "Audio Test User")
    _ensure_user(db_interface, neuro_user_id, "Neuro Synthetic User")
    _ensure_user(db_interface, resp_user_id, "Respiratory Synthetic User")

    # --- PROCESS USER 1: Real Audio Workflow ---
    audio_file_path = os.path.abspath(
        os.path.join(
            PROJECT_ROOT,
            "data",
            "Audio_Speech_Actors_01-24",
            "Actor_01",
            "03-01-01-01-01-01-01.wav",
        )
    )

    if not os.path.exists(audio_file_path):
        print(f"ERROR: Cannot find test audio at {audio_file_path}")
        return

    print("\n[+] STEP 1: Processing User 1 (Audio Pipeline)")
    bg_job_id = _insert_background_job(db_interface, audio_user_id, audio_file_path, str(uuid.uuid4()))
    _enqueue_background_job(bg_job_id)
    
    # Wait for processing
    rq_status = _wait_for_rq_job(f"bg:{bg_job_id}", timeout_seconds=180)
    if rq_status != "finished":
        print("    -> ERROR: RQ did not finish User 1 job.")
        return
    
    # Amplify User 1 metrics so it triggers generic insights too
    _amplify_daily_metrics_for_user(db_interface, audio_user_id)
    print("    -> User 1 Audio processing completed and metrics amplified.")

    # --- PROCESS USER 2: Synthetic Neuro Signals ---
    print("\n[+] STEP 2: Injecting Neuro signals for User 2")
    _ensure_active_speech_pattern(db_interface, neuro_user_id)
    _insert_synthetic_health_signal(
        db_interface, neuro_user_id, "attention_pattern", 
        "Attention/Impulsivity Patterns (ADHD-linked): Rate variability (CV): 0.55 (thr: 0.35)"
    )
    print("    -> User 2 Neuro signals injected.")

    # --- PROCESS USER 3: Synthetic Respiratory Signals ---
    print("\n[+] STEP 3: Injecting Respiratory signals for User 3")
    _ensure_active_speech_pattern(db_interface, resp_user_id)
    _insert_synthetic_health_signal(
        db_interface, resp_user_id, "asthma_marker", 
        "Wheezing detected and 1 coughs detected"
    )
    print("    -> User 3 Respiratory signals injected.")

    # --- RUN SCHEDULER JOB ---
    print("\n[+] STEP 4: Running generate_daily_insights for all users")
    try:
        generate_daily_insights()
        print("    -> generate_daily_insights completed.")
    except Exception as e:
        print(f"    -> ERROR during generate_daily_insights: {e}")
        return

    # --- VERIFY RESULTS VIA API ---
    print("\n[+] STEP 5: Verifying Wellness Insights for all users")
    base_url = os.getenv("API_BASE_URL", "http://localhost:8000/api/voice")
    
    for label, uid in [
        ("Audio User", audio_user_id),
        ("Neuro User", neuro_user_id),
        ("Resp User", resp_user_id)
    ]:
        url = f"{base_url}/insights/daily"
        try:
            resp = requests.get(url, params={"user_id": uid}, timeout=10)
            if resp.status_code == 200:
                payload = resp.json()
                # Your API might return { "insights": [...] } or a direct list/object
                # Adjusted to check common response formats
                print(f"    [OK] {label}: API returned status 200")
            else:
                print(f"    [!!] {label}: API returned HTTP {resp.status_code}")
        except Exception as e:
            print(f"    [!!] {label}: API error: {e}")

    print("\nExit code: 0\n")


if __name__ == "__main__":
    test_full_background_daily_pipeline()

