from fastapi import APIRouter, Query, HTTPException
import datetime
import json

from Backend.jobs.voice_analysis_jobs import get_db_connection
from psycopg2.extras import RealDictCursor

router = APIRouter(tags=["insights"])


# ---------------------------------------------------------
# Daily Insights
# ---------------------------------------------------------
@router.get("/insights/daily")
def get_daily_insights(user_id: str):
    """
    GET /api/voice/insights/daily?user_id=...
    Returns the most recent DAILY insights (not dismissed).
    """
    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            one_day_ago = datetime.datetime.utcnow() - datetime.timedelta(days=1)

            cursor.execute(
                """
                SELECT id, insight_type, category, description, confidence_level,
                       evidence, time_period, period_start, period_end, generated_at,
                       viewed_at, dismissed_at
                FROM wellness_insights
                WHERE user_id = %s
                  AND time_period = 'daily'
                  AND generated_at >= %s
                  AND dismissed_at IS NULL
                ORDER BY generated_at DESC
                LIMIT 10
                """,
                (user_id, one_day_ago),
            )

            rows = cursor.fetchall()

            # Normalize JSONB evidence if it comes back as a string
            for r in rows:
                ev = r.get("evidence")
                if isinstance(ev, str):
                    r["evidence"] = json.loads(ev)

                # Make datetimes JSON-friendly
                for k in ("generated_at", "viewed_at", "dismissed_at"):
                    if r.get(k) is not None:
                        r[k] = r[k].isoformat()

            if rows:
                return {"period": "daily", "count": len(rows), "insights": rows}

            # fallback for empty state
            return {
                "period": "daily",
                "message": "No daily insights available yet.",
                "insights": [],
            }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        conn.close()


# ---------------------------------------------------------
# Weekly Insights
# ---------------------------------------------------------
@router.get("/insights/weekly")
def get_weekly_insights(user_id: str):
    """
    GET /api/voice/insights/weekly?user_id=...
    Returns the most recent WEEKLY insights (not dismissed).
    """
    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                """
                SELECT id, insight_type, category, description, confidence_level,
                       evidence, time_period, period_start, period_end, generated_at,
                       viewed_at, dismissed_at
                FROM wellness_insights
                WHERE user_id = %s
                  AND time_period = 'weekly'
                  AND dismissed_at IS NULL
                ORDER BY generated_at DESC
                LIMIT 10
                """,
                (user_id,),
            )

            rows = cursor.fetchall()

            for r in rows:
                ev = r.get("evidence")
                if isinstance(ev, str):
                    r["evidence"] = json.loads(ev)

                for k in ("generated_at", "viewed_at", "dismissed_at"):
                    if r.get(k) is not None:
                        r[k] = r[k].isoformat()

                for k in ("period_start", "period_end"):
                    if r.get(k) is not None:
                        r[k] = r[k].isoformat()

            if rows:
                return {"period": "weekly", "count": len(rows), "insights": rows}

            return {
                "period": "weekly",
                "message": "No weekly insights available yet.",
                "insights": [],
            }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        conn.close()


# ---------------------------------------------------------
# Trends Endpoint (reads speech_patterns, unchanged)
# ---------------------------------------------------------
@router.get("/trends")
def get_voice_trends(
    user_id: str,
    days: int = Query(7, ge=1, le=30, description="Number of days for trend analysis"),
):
    """
    GET /api/voice/trends?user_id=...&days=7
    Returns trend points from speech_patterns (features JSON).
    """
    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            days_ago = datetime.datetime.utcnow() - datetime.timedelta(days=days)

            cursor.execute(
                """
                SELECT features, created_at
                FROM speech_patterns
                WHERE user_id = %s AND created_at >= %s
                ORDER BY created_at ASC
                """,
                (user_id, days_ago),
            )

            records = cursor.fetchall()

            trend_data = []
            for record in records:
                features = record["features"]
                if isinstance(features, str):
                    features = json.loads(features)

                trend_data.append(
                    {
                        "date": record["created_at"].isoformat(),
                        "f0_mean": features.get("prosodic", {}).get("f0_mean", 0),
                        "speech_rate": features.get("prosodic", {}).get("speech_rate", 0),
                        "jitter": features.get("voice_quality", {}).get("jitter", 0),
                    }
                )

            if trend_data:
                return {
                    "days": days,
                    "data_points": len(trend_data),
                    "trends": trend_data,
                }

            return {"days": days, "data_points": 0, "trends": []}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        conn.close()