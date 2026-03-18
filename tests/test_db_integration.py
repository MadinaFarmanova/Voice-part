import pytest
import psycopg2
import time
import uuid
import json
import os
from dotenv import load_dotenv
from pathlib import Path
from Backend.database.db_adapter import PostgresDBInterface

load_dotenv()
TEST_DB_URL = os.environ.get("TEST_DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/test_voice_db")

# Path to migration script relative to project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MIGRATION_SCRIPT = PROJECT_ROOT / "Backend" / "database" / "migrations" / "add_voice_tables.sql"

@pytest.fixture
def db_interface():
    # Setup test DB
    conn = psycopg2.connect(TEST_DB_URL)
    with open(MIGRATION_SCRIPT, "r", encoding="utf-8") as f:
        sql = f.read()
    
    cursor = conn.cursor()
    # Drop existing tables to ensure clean state
    cursor.execute("DROP TABLE IF EXISTS voice_profiles, health_signals, speech_patterns CASCADE;")
    
    # Initialize Schema
    cursor.execute(sql)
    conn.commit()
    conn.close()

    yield PostgresDBInterface(TEST_DB_URL)

    # Teardown
    conn = psycopg2.connect(TEST_DB_URL)
    cursor = conn.cursor()
    cursor.execute("DROP TABLE IF EXISTS voice_profiles, health_signals, speech_patterns CASCADE;")
    conn.commit()
    conn.close()


def test_health_signal_storage_with_timestamps(db_interface):
    """
    Test that health signals are stored correctly with timestamps.
    """
    user_id = str(uuid.uuid4())
    session_id = str(uuid.uuid4())
    timestamp = "2023-10-27T10:00:00Z"

    dummy_signal = {
        "user_id": user_id,
        "signal_type": "stress",
        "confidence": 0.85,
        "features_used": ["f0_elevation"],
        "baseline_comparison": {"f0_deviation": 0.2},
        "explanation": "Test signal",
        "session_id": session_id,
        "timestamp": timestamp
    }

    db_interface.save_health_signal(dummy_signal)

    # Verify storage
    conn = db_interface.get_connection()
    cursor = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    cursor.execute(
        "SELECT * FROM health_signals WHERE user_id = %s ORDER BY created_at DESC LIMIT 1",
        (user_id,)
    )
    row = cursor.fetchone()
    conn.close()

    assert row is not None
    assert row["user_id"] == user_id
    assert row["signal_type"] == "stress"
    assert row["explanation"] == "Test signal"

    # Timestamp check
    row_keys = set(row.keys())
    if "created_at" in row_keys and row["created_at"] is not None:
        assert row["created_at"] is not None
    else:
        pytest.fail("No timestamp column found.")

    # Verify JSON storage
    if "raw_features" in row_keys and row["raw_features"] is not None:
        raw = json.loads(row["raw_features"])

        if isinstance(raw, list):
            assert "f0_elevation" in raw
        elif isinstance(raw, dict):
            if "features_used" in raw:
                assert "f0_elevation" in raw["features_used"]
            else:
                assert "f0_elevation" in json.dumps(raw)
        else:
            pytest.fail(f"Unexpected raw_features JSON type: {type(raw)}")
    else:
        pytest.fail("raw_features column missing or NULL (expected JSON storage).")


def test_baseline_retrieval_performance(db_interface):
    """
    Performance Test: Query can retrieve user's baseline in <50ms.
    """
    user_id = str(uuid.uuid4())

    profile = {
        "id": str(uuid.uuid4()),
        "user_id": user_id,
        "f0_baseline": 150.0,
        "f0_std": 15.0,
        "intensity_baseline": 60.0,
        "speech_rate_baseline": 4.5,
        "voice_quality_baseline": {"jitter": 0.01},
        "baseline_confidence": 1.0,
        "sample_count": 50,
        "created_at": "2023-01-01T00:00:00Z",
        "last_updated": "2023-01-01T00:00:00Z"
    }

    db_interface.save_profile(profile)

    # Warm-up query to avoid disk/cache effects
    _ = db_interface.get_profile(user_id)

    # Measure multiple times for stability
    timings = []
    retrieved = None

    for _ in range(5):
        start = time.perf_counter()
        retrieved = db_interface.get_profile(user_id)
        duration_ms = (time.perf_counter() - start) * 1000
        timings.append(duration_ms)

    best_ms = min(timings)

    print(f"\nBaseline Retrieval Times (ms): {[round(x, 4) for x in timings]}")
    print(f"Best Retrieval Time: {best_ms:.4f} ms")

    assert retrieved is not None
    assert retrieved["user_id"] == user_id

    # Validation: < 50ms
    assert best_ms < 50.0, f"Retrieval took {best_ms:.4f} ms, strictly > 50ms allowed"
