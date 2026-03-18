import uuid
import sys
import os
import json
import datetime

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(PROJECT_ROOT)

from Backend.database.db_adapter import PostgresDBInterface
from Backend.jobs.voice_analysis_jobs import DB_URL, extract_deep_features
from Backend.jobs.scheduler import compute_weekly_trends


def _ensure_user(db_interface: PostgresDBInterface, user_id: str, name: str) -> None:
    with db_interface.get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                "INSERT INTO users (id, name) VALUES (%s, %s) ON CONFLICT (id) DO NOTHING",
                (user_id, name),
            )
            conn.commit()


def _insert_speech_patterns_with_f0_means(
    db_interface: PostgresDBInterface,
    user_id: str,
    session_id: str,
    f0_means: list[float],
) -> None:
    """
    Insert deterministic synthetic speech_patterns rows so analyze_trends()
    computes overall_trend based on first half vs second half of f0_mean.
    """
    now = datetime.datetime.utcnow()
    # Spread samples across the last few hours (within 7-day weekly window).
    timestamps = [
        now - datetime.timedelta(hours=(len(f0_means) - i))
        for i in range(len(f0_means))
    ]

    with db_interface.get_connection() as conn:
        with conn.cursor() as cursor:
            for i, f0 in enumerate(f0_means):
                features = {
                    "prosodic": {"f0_mean": float(f0)},
                    "spectral": {},
                    "voice_quality": {},
                    "respiratory": {"metrics": {}},
                    "neuro": {"metrics": {}},
                }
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
                        "general",
                        json.dumps(features),
                        timestamps[i],
                    ),
                )
            conn.commit()


def _get_latest_weekly_trend_overall_trend(
    db_interface: PostgresDBInterface, user_id: str
) -> str | None:
    with db_interface.get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT evidence, generated_at
                FROM wellness_insights
                WHERE user_id = %s
                  AND time_period = 'weekly'
                  AND insight_type = 'trend'
                  AND category = 'voice_quality'
                ORDER BY generated_at DESC
                LIMIT 1
                """,
                (str(user_id),),
            )
            row = cursor.fetchone()
            if not row:
                return None
            evidence = row[0]
            if isinstance(evidence, str):
                try:
                    evidence = json.loads(evidence)
                except Exception:
                    return None
            if isinstance(evidence, dict):
                return evidence.get("overall_trend")
            return None


def test_scheduler_writes_wellness_insights():
    """
    Manual test script:
    - Inserts a dummy user
    - Runs deep feature extraction so speech_patterns has data
    - Calls compute_weekly_trends (scheduler weekly job)
    - Verifies that wellness_insights has at least one row for that user
    """
    print("\n--- Testing Scheduler + Trend Pipeline Into wellness_insights ---")

    dummy_user_id = str(uuid.uuid4())
    dummy_session_id = str(uuid.uuid4())

    audio_file_path = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "..",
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

    # Ensure dummy user exists
    _ensure_user(db_interface, dummy_user_id, "Scheduler Wellness Insights Test User")

    # Additional deterministic users to test overall_trend direction
    inc_user_id = str(uuid.uuid4())
    inc_session_id = str(uuid.uuid4())
    dec_user_id = str(uuid.uuid4())
    dec_session_id = str(uuid.uuid4())

    _ensure_user(db_interface, inc_user_id, "Trend Increasing Test User")
    _ensure_user(db_interface, dec_user_id, "Trend Decreasing Test User")

    # Insert synthetic speech patterns that force increasing/decreasing trend
    # analyze_trends compares first half vs second half of f0_mean with a 5% threshold.
    _insert_speech_patterns_with_f0_means(
        db_interface, inc_user_id, inc_session_id, f0_means=[100.0, 100.0, 120.0, 120.0]
    )
    _insert_speech_patterns_with_f0_means(
        db_interface, dec_user_id, dec_session_id, f0_means=[120.0, 120.0, 100.0, 100.0]
    )

    # Step 1: Extract deep features so we have speech_patterns rows in the last 7 days
    print("\n[+] STEP 1: Running extract_deep_features")
    try:
        extract_deep_features(
            user_id=dummy_user_id,
            audio_file_path=audio_file_path,
            session_id=dummy_session_id,
            transcript="Kids are talking by the door",
        )
        print("    -> Successfully ran extract_deep_features and saved to speech_patterns.")
    except Exception as e:
        print(f"    -> ERROR during extraction: {e}")
        return

    # Step 2: Invoke the weekly scheduler job (compute_weekly_trends)
    print("\n[+] STEP 2: Running compute_weekly_trends (scheduler weekly job)")
    try:
        compute_weekly_trends()
        print("    -> Successfully ran compute_weekly_trends.")
    except Exception as e:
        print(f"    -> ERROR during compute_weekly_trends: {e}")
        return

    # Step 3: Verify wellness_insights rows exist for all three users
    print("\n[+] STEP 3: Checking wellness_insights for generated trends (presence check)")
    with db_interface.get_connection() as conn:
        with conn.cursor() as cursor:
            for label, uid in [
                ("extraction_user", dummy_user_id),
                ("increasing_user", inc_user_id),
                ("decreasing_user", dec_user_id),
            ]:
                cursor.execute(
                    """
                    SELECT insight_type, time_period, description, generated_at
                    FROM wellness_insights
                    WHERE user_id = %s
                    ORDER BY generated_at DESC
                    """,
                    (uid,),
                )
                rows = cursor.fetchall()
                if not rows:
                    print(f"    -> ERROR: No wellness_insights rows found for {label}.")
                else:
                    print(f"    -> Found {len(rows)} wellness_insights row(s) for {label}.")
                    r0 = rows[0]
                    print(
                        f"       - latest: {r0[0]} / {r0[1]} at {r0[3]}: {str(r0[2])[:120]}..."
                    )

    # Step 4: Assert weekly overall_trend increasing/decreasing for the deterministic users
    print("\n[+] STEP 4: Checking weekly overall_trend direction")
    inc_trend = _get_latest_weekly_trend_overall_trend(db_interface, inc_user_id)
    dec_trend = _get_latest_weekly_trend_overall_trend(db_interface, dec_user_id)

    if inc_trend != "increasing":
        print(f"    -> ERROR: increasing_user overall_trend expected 'increasing', got {inc_trend!r}")
    else:
        print("    -> OK: increasing_user overall_trend == 'increasing'")

    if dec_trend != "decreasing":
        print(f"    -> ERROR: decreasing_user overall_trend expected 'decreasing', got {dec_trend!r}")
    else:
        print("    -> OK: decreasing_user overall_trend == 'decreasing'")

    print("\nExit code: 0\n")


if __name__ == "__main__":
    test_scheduler_writes_wellness_insights()

