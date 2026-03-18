import pytest
import numpy as np
import soundfile as sf
import uuid
from unittest.mock import MagicMock
from Backend.services.voice_service import VoiceService

import psycopg2
import os
from dotenv import load_dotenv

load_dotenv()
TEST_DB_URL = os.environ.get("TEST_DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/test_voice_db")

@pytest.fixture
def setup_service(tmp_path):
    # Setup test DB
    conn = psycopg2.connect(TEST_DB_URL)
    with open("Backend/database/migrations/add_voice_tables.sql", "r") as f:
        sql = f.read()

    cursor = conn.cursor()
    cursor.execute("DROP TABLE IF EXISTS voice_profiles, health_signals, speech_patterns CASCADE;")
    cursor.execute(sql)
    conn.commit()
    conn.close()

    # Initialize Service
    service = VoiceService(db_url=TEST_DB_URL)

    # Mock Emotion Detector to avoid model load
    service.emotion_detector.predict = MagicMock(return_value={
        "emotion": "happy",
        "confidence": 0.85,
        "all_emotions": {"happy": 0.85, "neutral": 0.1}
    })

    yield service

    # Teardown
    conn = psycopg2.connect(TEST_DB_URL)
    cursor = conn.cursor()
    cursor.execute("DROP TABLE IF EXISTS voice_profiles, health_signals, speech_patterns CASCADE;")
    conn.commit()
    conn.close()


def test_process_audio_interaction(setup_service, tmp_path):
    """
    Test the main orchestrator flow.
    """
    # Generate dummy audio (1 second @ 16kHz)
    audio_path = tmp_path / "user_input.wav"
    sr = 16000
    t = np.arange(sr) / sr
    signal = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    sf.write(str(audio_path), signal, sr)

    user_id = str(uuid.uuid4())

    # Run process
    result = setup_service.process_audio_interaction(user_id, str(audio_path))

    # Verify structure
    assert result["user_id"] == user_id
    assert "timestamp" in result
    assert "features" in result
    assert "emotion" in result
    assert "health_signals" in result
    assert "baseline_status" in result

    # Timestamp should not be placeholder
    assert result["timestamp"] != "now"

    # Verify mock usage
    assert result["emotion"]["emotion"] == "happy"

    # Verify baseline update (be tolerant to naming)
    assert result["baseline_status"]["status"] in ("initializing", "collecting", "building")
