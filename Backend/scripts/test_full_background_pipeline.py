import os
import sys
import uuid
import json

import requests

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(PROJECT_ROOT)

from Backend.database.db_adapter import PostgresDBInterface
from Backend.jobs.voice_analysis_jobs import DB_URL
from Backend.jobs.redis_queue import get_queue
from Backend.jobs.scheduler import compute_weekly_trends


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

    NOTE: For a *true* end-to-end test, you must have a separate
    RQ worker process running (e.g. `python Backend/jobs/run_worker.py`).
    This test will only enqueue; the worker must pull and execute.
    """
    q = get_queue("voice")
    q.enqueue("Backend.jobs.worker_tasks.run_voice_analysis_job", bg_job_id, job_id=f"bg:{bg_job_id}")


def _wait_for_background_job(db: PostgresDBInterface, bg_job_id: str, timeout_seconds: int = 60) -> str:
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
            if last_status == "failed":
                # Print server-side traceback / error info to help debugging
                exc = job.exc_info or ""
                print(f"    -> RQ job {job_id} failed. exc_info:\n{exc[:1000]}")
            return last_status
        time.sleep(2)

    return last_status


def test_full_background_pipeline():
    """
    Manual end-to-end test:
      users
        ↓
      background_jobs (voice_analysis)
        ↓
      enqueue via redis_queue / RQ
        ↓
      worker task (run_voice_analysis_job) → speech_patterns
        ↓
      trend generation into wellness_insights
        ↓
      FastAPI weekly insights endpoint
    """
    print("\n--- Testing Full Background Pipeline Into FastAPI Insights ---")

    dummy_user_id = str(uuid.uuid4())
    dummy_session_id = str(uuid.uuid4())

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

    print(f"-> Using Audio File: {audio_file_path}")
    print(f"-> User ID: {dummy_user_id}")
    print(f"-> Session ID: {dummy_session_id}")

    db_interface = PostgresDBInterface(DB_URL)

    # 1) Ensure user exists
    _ensure_user(db_interface, dummy_user_id, "Full Pipeline Test User")

    # 2) Insert background_jobs row
    print("\n[+] STEP 1: Creating background_jobs row")
    bg_job_id = _insert_background_job(
        db_interface, dummy_user_id, audio_file_path, dummy_session_id
    )
    print(f"    -> Created background job {bg_job_id}")

    # 3) Enqueue job to Redis (real queue)
    print("\n[+] STEP 2: Enqueueing job via Redis queue (real worker must be running)")
    try:
        _enqueue_background_job(bg_job_id)
        print("    -> Enqueued voice-analysis job to Redis. Waiting for worker to process it...")
    except Exception as e:
        print(f"    -> ERROR enqueueing job: {e}")
        return

    # 4) Wait for RQ job completion + DB status update
    rq_status = _wait_for_rq_job(f"bg:{bg_job_id}", timeout_seconds=180)
    print(f"    -> RQ job status for bg:{bg_job_id}: {rq_status!r}")
    if rq_status != "finished":
        print("    -> ERROR: RQ did not finish the voice-analysis job. Ensure run_worker.py is running.")
        return

    db_status = _wait_for_background_job(db_interface, bg_job_id, timeout_seconds=30)
    print(f"    -> background_jobs final status: {db_status!r}")
    if db_status != "completed":
        print("    -> ERROR: background_jobs did not reach 'completed'. Check worker logs / DB.")
        return

    # 5) Run weekly trends computation synchronously via the scheduler job
    print("\n[+] STEP 3: Running compute_weekly_trends (weekly scheduler job)")
    try:
        compute_weekly_trends()
        print("    -> compute_weekly_trends completed.")
    except Exception as e:
        print(f"    -> ERROR during compute_weekly_trends: {e}")
        return

    # 6) Call FastAPI weekly insights endpoint
    print("\n[+] STEP 4: Calling FastAPI weekly insights endpoint")
    base_url = os.getenv("API_BASE_URL", "http://localhost:8000/api/voice")
    url = f"{base_url}/insights/weekly"
    try:
        resp = requests.get(url, params={"user_id": dummy_user_id}, timeout=10)
    except Exception as e:
        print(f"    -> ERROR calling FastAPI endpoint {url}: {e}")
        return

    print(f"    -> HTTP {resp.status_code}")
    try:
        payload = resp.json()
    except Exception:
        print(f"    -> Non-JSON response: {resp.text[:200]}")
        return

    print(f"    -> Response JSON: {json.dumps(payload, indent=2)[:800]}...")

    if payload.get("count", 0) > 0 or payload.get("insights"):
        print("    -> SUCCESS: FastAPI endpoint returned weekly wellness insights.")
    else:
        print("    -> WARNING: FastAPI endpoint did not return insights for this user.")

    print("\nExit code: 0\n")


if __name__ == "__main__":
    test_full_background_pipeline()

