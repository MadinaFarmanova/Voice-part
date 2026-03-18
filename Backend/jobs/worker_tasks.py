import logging
from psycopg2.extras import RealDictCursor

from Backend.jobs.voice_analysis_jobs import get_db_connection, extract_deep_features

logger = logging.getLogger(__name__)

def run_voice_analysis_job(bg_job_id: str) -> bool:
    """
    Worker entrypoint:
    - reads background_jobs.input_data (JSONB) for audio_file_path + session_id
    - runs extract_deep_features(...)
    - updates background_jobs status/timestamps/error
    """
    conn = get_db_connection()
    try:
        # Fetch job payload
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                """
                SELECT user_id, input_data
                FROM background_jobs
                WHERE id=%s
                """,
                (bg_job_id,),
            )
            row = cursor.fetchone()
            if not row:
                raise ValueError(f"background_jobs row not found for id={bg_job_id}")

            user_id = str(row["user_id"]) if row["user_id"] else None
            input_data = row["input_data"] or {}

            audio_file_path = input_data.get("audio_file_path")
            session_id = input_data.get("session_id")

            if not user_id:
                raise ValueError("background_jobs.user_id is missing")
            if not audio_file_path:
                raise ValueError("input_data.audio_file_path is missing")
            if not session_id:
                raise ValueError("input_data.session_id is missing")

        # Do the work (this inserts into speech_patterns)
        extract_deep_features(user_id=user_id, audio_file_path=audio_file_path, session_id=session_id)

        # Mark completed
        with conn.cursor() as cursor:
            cursor.execute(
                """
                UPDATE background_jobs
                SET status='completed',
                    completed_at=now(),
                    error_message=NULL,
                    output_data = jsonb_set(output_data, '{result}', to_jsonb(%s::text), true)
                WHERE id=%s
                """,
                ("ok", bg_job_id),
            )
        conn.commit()
        logger.info(f"background job {bg_job_id} completed")
        return True

    except Exception as e:
        conn.rollback()
        # Mark failed
        with conn.cursor() as cursor:
            cursor.execute(
                """
                UPDATE background_jobs
                SET status='failed',
                    completed_at=now(),
                    error_message=%s,
                    retry_count=retry_count+1
                WHERE id=%s
                """,
                (str(e), bg_job_id),
            )
        conn.commit()
        logger.exception(f"background job {bg_job_id} failed: {e}")
        raise

    finally:
        conn.close()