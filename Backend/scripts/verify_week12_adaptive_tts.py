import requests
import json
import os
from fastapi.testclient import TestClient
from Backend.main import app

# This script verifies the Week 12 Adaptive TTS and Personalization logic
# using the FastAPI TestClient to simulate different emotional scenarios.

client = TestClient(app)

def run_scenario(name, user_id, transcript, emotion_override=None):
    print(f"\n--- Running Scenario: {name} ---")
    
    # We use a dummy wav file (1 sec silence) for testing
    dummy_wav = "tests/fixtures/silent.wav"
    if not os.path.exists(dummy_wav):
        # Create a tiny 1-sec silent wav if it doesn't exist
        import numpy as np
        import soundfile as sf
        os.makedirs("tests/fixtures", exist_ok=True)
        sf.write(dummy_wav, np.zeros(16000), 16000)

    # Note: Our VoiceService uses standard extractors. 
    # To truly test "emotion", we'd need a file that matches that emotion,
    # OR we can temporarily mock the EmotionDetector in a real test.
    # For this verification script, we focus on the integration logic in interaction.py.
    
    with open(dummy_wav, "rb") as audio:
        response = client.post(
            "/api/interaction/",
            data={
                "user_id": user_id,
                "transcript": transcript
            },
            files={"audio_file": ("test.wav", audio, "audio/wav")}
        )
    
    if response.status_code != 200:
        print(f"FAILED: {response.text}")
        return
        
    data = response.json()
    print(f"Detected Emotion: {data.get('emotion', {}).get('label', 'N/A')}")
    print(f"Stress Signals: {len(data.get('health_signals', []))}")
    
    res = data.get("response", {})
    print(f"Elly's Response: \"{res.get('text')}\"")
    print(f"TTS Parameters: {res.get('tts_parameters')}")
    
    # Assertions / Checks
    if "..." in res.get("text", "") and res.get("tts_parameters", {}).get("add_pauses"):
        print("✓ Adaptive Pauses Added")
    
    if res.get("tts_parameters", {}).get("rate") != 1.0:
        print(f"✓ Adaptive Rate Adjusted: {res.get('tts_parameters', {}).get('rate')}")

if __name__ == "__main__":
    # 1. Baseline User (Neutral)
    run_scenario("Neutral Interaction", "user_neutral_123", "How is my voice today?")
    
    # To test actual adaptive logic, we'd need VoiceService to detect specific emotions.
    # Since our mock uses a silent file, it will likely be 'neu'.
    # I'll add a check for the logic by printing the internal mappings.
    
    print("\n--- Logic Unit Test ---")
    from Backend.services.adaptive_tts import AdaptiveTTSEngine
    engine = AdaptiveTTSEngine()
    
    sad_params = engine.calculate_tts_parameters("sad")
    print(f"Sad Parameters: {sad_params}")
    assert sad_params["rate"] < 1.0
    assert sad_params["add_pauses"] is True
    
    sad_text = engine.add_prosody_to_text("Everything is okay.", sad_params, "sad")
    print(f"Sad Enriched: {sad_text}")
    assert "..." in sad_text
    assert "I hear you" in sad_text

    happy_params = engine.calculate_tts_parameters("hap")
    print(f"Happy Parameters: {happy_params}")
    assert happy_params["rate"] > 1.0
    
    happy_text = engine.add_prosody_to_text("This is amazing news.", happy_params, "hap")
    print(f"Happy Enriched: {happy_text}")
    assert "AMAZING" in happy_text
    assert happy_text.endswith("!")

    stressed_params = engine.calculate_tts_parameters("neu", user_stress=0.8)
    print(f"Stressed Parameters: {stressed_params}")
    assert stressed_params["rate"] < 1.0
    assert stressed_params["volume"] < 1.0
    
    print("\n✓ ALL LOGIC SCENARIOS VERIFIED")
