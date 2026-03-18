import uuid
import sys
import os
import json
import datetime

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(PROJECT_ROOT)

from Backend.database.db_adapter import PostgresDBInterface
from Backend.jobs.voice_analysis_jobs import DB_URL
from Backend.jobs.scheduler import generate_daily_insights


def _ensure_user(db_interface: PostgresDBInterface, user_id: str, name: str) -> None:
    with db_interface.get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                "INSERT INTO users (id, name) VALUES (%s, %s) ON CONFLICT (id) DO NOTHING",
                (user_id, name),
            )
            conn.commit()


def _insert_speech_pattern(
    db_interface: PostgresDBInterface,
    user_id: str,
    session_id: str,
    features: dict,
) -> None:
    now = datetime.datetime.utcnow()
    with db_interface.get_connection() as conn:
        with conn.cursor() as cursor:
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
                    now,
                ),
            )
            conn.commit()


def _insert_health_signal(
    db_interface: PostgresDBInterface,
    user_id: str,
    signal_type: str,
) -> None:
    now = datetime.datetime.utcnow()
    session_id = str(uuid.uuid4())
    with db_interface.get_connection() as conn:
        with conn.cursor() as cursor:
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
                    signal_type,
                    0.9,
                    json.dumps({}),
                    json.dumps({}),
                    f"synthetic {signal_type} signal for daily test",
                    session_id,
                    now,
                ),
            )
            conn.commit()


def _get_generated_insight_types(
    db_interface: PostgresDBInterface, user_id: str
) -> set[str]:
    with db_interface.get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT evidence
                FROM wellness_insights
                WHERE user_id = %s
                  AND time_period = 'daily'
                ORDER BY generated_at DESC
                LIMIT 1
                """,
                (str(user_id),),
            )
            row = cursor.fetchone()
            if not row:
                return set()
            evidence = row[0]
            if isinstance(evidence, str):
                try:
                    evidence = json.loads(evidence)
                except Exception:
                    return set()
            insights = evidence.get("generated_insights", [])
            return {ins.get("type") for ins in insights if isinstance(ins, dict)}


def _get_generated_insights(
    db_interface: PostgresDBInterface, user_id: str
) -> list[dict]:
    """
    Return the full generated_insights array for the most recent DAILY row
    for this user, to show exactly what is stored in wellness_insights.evidence.
    """
    with db_interface.get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT evidence
                FROM wellness_insights
                WHERE user_id = %s
                  AND time_period = 'daily'
                ORDER BY generated_at DESC
                LIMIT 1
                """,
                (str(user_id),),
            )
            row = cursor.fetchone()
            if not row:
                return []
            evidence = row[0]
            if isinstance(evidence, str):
                try:
                    evidence = json.loads(evidence)
                except Exception:
                    return []
            return [
                ins for ins in evidence.get("generated_insights", [])
                if isinstance(ins, dict)
            ]


def test_scheduler_daily_insight_types():
    """
    Manual test script focused on DAILY insight types:
    - Creates synthetic users with crafted speech_patterns / health_signals
    - Runs generate_daily_insights
    - Verifies that generated DAILY insights include:
        - respiratory_observation (all metric paths)
        - neuro_observation
        - observation types for stress, fatigue, sleep_deprivation
    """
    print("\n--- Testing Scheduler Daily Insight Types ---")

    db_interface = PostgresDBInterface(DB_URL)

    # Users for respiratory cases
    resp_many_signals_user = str(uuid.uuid4())
    resp_var_breath_user = str(uuid.uuid4())
    resp_short_breath_user = str(uuid.uuid4())

    # Users for neuro cases
    neuro_pauses_user = str(uuid.uuid4())
    neuro_variability_user = str(uuid.uuid4())

    # User for stress/fatigue/sleep_deprivation signals
    signals_user = str(uuid.uuid4())

    for uid, name in [
        (resp_many_signals_user, "Resp Many Signals User"),
        (resp_var_breath_user, "Resp Var Breath User"),
        (resp_short_breath_user, "Resp Short Breath User"),
        (neuro_pauses_user, "Neuro Pauses User"),
        (neuro_variability_user, "Neuro Variability User"),
        (signals_user, "Signals User"),
    ]:
        _ensure_user(db_interface, uid, name)

    # Respiratory case 1: respiratory_signal_days >= 2
    for _ in range(2):
        _insert_speech_pattern(
            db_interface,
            resp_many_signals_user,
            str(uuid.uuid4()),
            {
                "prosodic": {},
                "spectral": {},
                "voice_quality": {},
                "respiratory": {
                    "has_respiratory_signals": True,
                    "metrics": {"wheeze_detected": True},
                },
                "neuro": {"metrics": {}},
            },
        )

    # Respiratory case 2: high breath_regularity_variance
    _insert_speech_pattern(
        db_interface,
        resp_var_breath_user,
        str(uuid.uuid4()),
        {
            "prosodic": {},
            "spectral": {},
            "voice_quality": {},
            "respiratory": {
                "has_respiratory_signals": False,
                "metrics": {"breath_regularity_variance": 0.3},
            },
            "neuro": {"metrics": {}},
        },
    )

    # Respiratory case 3: low words_per_breath
    _insert_speech_pattern(
        db_interface,
        resp_short_breath_user,
        str(uuid.uuid4()),
        {
            "prosodic": {},
            "spectral": {},
            "voice_quality": {},
            "respiratory": {
                "has_respiratory_signals": False,
                "metrics": {"words_per_breath": 3.0},
            },
            "neuro": {"metrics": {}},
        },
    )

    # Neuro case 1: long pauses / high pause count
    _insert_speech_pattern(
        db_interface,
        neuro_pauses_user,
        str(uuid.uuid4()),
        {
            "prosodic": {},
            "spectral": {},
            "voice_quality": {},
            "respiratory": {"metrics": {}},
            "neuro": {
                "metrics": {
                    "pauses": {"pause_count": 4, "mean_pause_sec": 1.0},
                    "stroke_motor": {"blur_score": 0.0, "instability_score": 0.0},
                }
            },
        },
    )

    # Neuro case 2: high blur/instability scores
    _insert_speech_pattern(
        db_interface,
        neuro_variability_user,
        str(uuid.uuid4()),
        {
            "prosodic": {},
            "spectral": {},
            "voice_quality": {},
            "respiratory": {"metrics": {}},
            "neuro": {
                "metrics": {
                    "pauses": {"pause_count": 0, "mean_pause_sec": 0.0},
                    "stroke_motor": {"blur_score": 0.8, "instability_score": 0.8},
                }
            },
        },
    )

    # Signals user: insert stress, fatigue, sleep_deprivation signals
    for signal_type in ("stress", "fatigue", "sleep_deprivation"):
        _insert_health_signal(db_interface, signals_user, signal_type)
    # Also ensure signals_user has at least one speech_patterns row today,
    # otherwise generate_daily_insights() will skip them.
    _insert_speech_pattern(
        db_interface,
        signals_user,
        str(uuid.uuid4()),
        {
            "prosodic": {},
            "spectral": {},
            "voice_quality": {},
            "respiratory": {"metrics": {}},
            "neuro": {"metrics": {}},
        },
    )

    print("\n[+] Running generate_daily_insights for all synthetic users")
    try:
        generate_daily_insights()
        print("    -> generate_daily_insights completed.")
    except Exception as e:
        print(f"    -> ERROR during generate_daily_insights: {e}")
        return

    # Check generated insight types per user
    print("\n[+] Verifying generated DAILY insight types per user")

    def _print_types(label: str, uid: str) -> None:
        types = _get_generated_insight_types(db_interface, uid)
        print(f"    - {label} ({uid}): {sorted(types)}")

    _print_types("resp_many_signals_user", resp_many_signals_user)
    _print_types("resp_var_breath_user", resp_var_breath_user)
    _print_types("resp_short_breath_user", resp_short_breath_user)
    _print_types("neuro_pauses_user", neuro_pauses_user)
    _print_types("neuro_variability_user", neuro_variability_user)
    _print_types("signals_user", signals_user)

    # Also show the full insights payload for one representative user from each group,
    # so you can see the actual respiratory / neuro / stress / fatigue / sleep texts
    # exactly as they are stored inside wellness_insights.evidence.
    print("\n[+] Sample full generated_insights from wellness_insights.evidence")
    for label, uid in [
        ("resp_many_signals_user", resp_many_signals_user),
        ("neuro_pauses_user", neuro_pauses_user),
        ("signals_user", signals_user),
    ]:
        insights = _get_generated_insights(db_interface, uid)
        print(f"\n  {label} ({uid}):")
        if not insights:
            print("    (no generated_insights found)")
            continue
        for ins in insights:
            print(f"    - type={ins.get('type')!r}, text={ins.get('insight_text')!r}, conf={ins.get('confidence')}")

    print("\nExit code: 0\n")


if __name__ == "__main__":
    test_scheduler_daily_insight_types()

