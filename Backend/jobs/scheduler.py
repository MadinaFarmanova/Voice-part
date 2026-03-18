import logging
import datetime
import uuid
import json

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from psycopg2.extras import RealDictCursor

from Backend.jobs.voice_analysis_jobs import get_db_connection
from Backend.jobs.voice_analysis_jobs import analyze_trends
from Backend.jobs.voice_analysis_jobs import analyze_daily_summary

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Use a timezone explicitly so "midnight" means what you think it means.
# Choose one:
#   - "UTC" (recommended for servers)
#   - "America/Los_Angeles" (if you want local product time)
scheduler = BackgroundScheduler(timezone="UTC")
from apscheduler.triggers.interval import IntervalTrigger
from Backend.jobs.process_pending import process_pending_voice_analyses


# ---------------------------------------------------------
# Daily Job
# ---------------------------------------------------------
def generate_daily_insights() -> bool:
    """
    Daily scheduler job:
    - find users with speech data in the last 24 hours
    - run daily summary generation for each user
    - let analyze_daily_summary() handle duplicate protection and DB inserts
    """
    logger.info("Running scheduled job: generate_daily_insights")

    now = datetime.datetime.utcnow()
    one_day_ago = now - datetime.timedelta(days=1)

    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                """
                SELECT DISTINCT user_id
                FROM speech_patterns
                WHERE timestamp >= %s
                ORDER BY user_id
                """,
                (one_day_ago,),
            )
            active_users = cursor.fetchall()

        if not active_users:
            logger.info("No active users found with speech data in the last 24 hours.")
            return True

        success_count = 0
        failure_count = 0

        for user_row in active_users:
            user_id = str(user_row["user_id"])

            try:
                logger.info(f"Running daily summary generation for user {user_id}")
                analyze_daily_summary(user_id)
                success_count += 1
            except Exception as e:
                failure_count += 1
                logger.error(f"Failed to generate daily insight for user {user_id}: {e}")

        logger.info(
            f"generate_daily_insights completed. "
            f"Users processed: {len(active_users)}, "
            f"successes: {success_count}, failures: {failure_count}"
        )
        return True

    except Exception as e:
        logger.error(f"Error in generate_daily_insights: {e}")
        raise
    finally:
        conn.close()


# ---------------------------------------------------------
# Weekly Job
# ---------------------------------------------------------
def compute_weekly_trends():
    """
    Weekly job:
    - find users with speech data in the last 7 days
    - run 7-day trend analysis
    - store weekly wellness insights
    """
    logger.info("Running scheduled job: compute_weekly_trends")

    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            now = datetime.datetime.utcnow()

            this_week_start = now - datetime.timedelta(days=7)

            # Period dates for storage (this week's window)
            period_end = now.date()
            period_start = (now - datetime.timedelta(days=7)).date()

            # users with any data in last 7 days
            cursor.execute(
                """
                SELECT DISTINCT user_id
                FROM speech_patterns
                WHERE timestamp >= %s
                """,
                (this_week_start,),
            )
            active_users = cursor.fetchall()

            for user_row in active_users:
                user_id = user_row["user_id"]

                # Run the 7-day trend analysis for the Weekly Job ONLY
                try:
                    analyze_trends(user_id, days=7)
                except Exception as inner_e:
                    logger.error(f"Failed to generate weekly voice feature trend for {user_id}: {inner_e}")

            conn.commit()
            logger.info("compute_weekly_trends completed successfully.")

    except Exception as e:
        logger.error(f"Error in compute_weekly_trends: {e}")
        conn.rollback()
        raise
    finally:
        conn.close()


# ---------------------------------------------------------
# Monthly Job
# ---------------------------------------------------------
def cleanup_old_data():
    """
    Monthly job:
    - delete/archive old features
    """
    logger.info("Running scheduled job: cleanup_old_data")

    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            ninety_days_ago = datetime.datetime.utcnow() - datetime.timedelta(days=90)

            cursor.execute(
                """
                DELETE FROM speech_patterns
                WHERE timestamp < %s
                """,
                (ninety_days_ago,),
            )

            deleted_count = cursor.rowcount
            logger.info(f"cleanup_old_data: Removed {deleted_count} old records.")
            conn.commit()

    except Exception as e:
        logger.error(f"Error in cleanup_old_data: {e}")
        conn.rollback()
        raise
    finally:
        conn.close()


# ---------------------------------------------------------
# Scheduler Initialization
# ---------------------------------------------------------
def start_scheduler():
    """
    Configure APScheduler mapping the jobs to daily, weekly, and monthly triggers.
    """
    if scheduler.running:
        return

    # Daily at 00:00 (UTC)
    scheduler.add_job(
        generate_daily_insights,
        CronTrigger(hour=0, minute=0),
        id="daily_insights",
        replace_existing=True,
        coalesce=True,
        max_instances=1,
        misfire_grace_time=3600,
    )

    # Weekly on Sunday at 01:00 (UTC)
    scheduler.add_job(
        compute_weekly_trends,
        CronTrigger(day_of_week="sun", hour=1, minute=0),
        id="weekly_trends",
        replace_existing=True,
        coalesce=True,
        max_instances=1,
        misfire_grace_time=6 * 3600,
    )

    # Monthly on the 1st day at 02:00 (UTC)
    scheduler.add_job(
        cleanup_old_data,
        CronTrigger(day="1", hour=2, minute=0),
        id="monthly_cleanup",
        replace_existing=True,
        coalesce=True,
        max_instances=1,
        misfire_grace_time=12 * 3600,
    )
    scheduler.add_job(
        process_pending_voice_analyses,
        IntervalTrigger(minutes=15),
        id="process_pending_voice_analyses",
        replace_existing=True,
    )

    scheduler.start()
    logger.info("APScheduler started with Daily, Weekly, and Monthly jobs.")


def stop_scheduler():
    if scheduler.running:
        scheduler.shutdown()
        logger.info("APScheduler stopped.")


