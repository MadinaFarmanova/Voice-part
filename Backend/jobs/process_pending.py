import logging
from psycopg2.extras import RealDictCursor

from Backend.jobs.voice_analysis_jobs import get_db_connection
from Backend.jobs.redis_queue import get_queue
from Backend.jobs.worker_tasks import run_voice_analysis_job

logger = logging.getLogger(__name__)

def process_pending_voice_analyses(limit: int = 25) -> int:
    """
    Scheduler job (every 15 min):
    - pick pending jobs ordered by priority then created_at
    - enqueue them to Redis
    - mark them processing + started_at
    """
    q = get_queue("voice")
    conn = get_db_connection()

    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                """
                SELECT id
                FROM background_jobs
                WHERE status='pending'
                  AND job_type='voice_analysis'
                ORDER BY priority ASC, created_at ASC
                LIMIT %s
                """,
                (limit,),
            )
            rows = cursor.fetchall()
            job_ids = [str(r["id"]) for r in rows]

            for bg_job_id in job_ids:
                # enqueue using RQ; job_id ensures no duplicates if retried
                q.enqueue(run_voice_analysis_job, bg_job_id, job_id=f"bg:{bg_job_id}")

                cursor.execute(
                    """
                    UPDATE background_jobs
                    SET status='processing',
                        started_at = COALESCE(started_at, now())
                    WHERE id=%s AND status='pending'
                    """,
                    (bg_job_id,),
                )

            conn.commit()
            logger.info(f"Enqueued {len(job_ids)} pending voice_analysis jobs.")
            return len(job_ids)

    finally:
        conn.close()