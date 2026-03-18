
import os
import json
import numpy as np
import soundfile as sf
from Backend.services.voice_service import VoiceService

def generate_synthetic_audio(filename="temp_test/synthetic_voice.wav"):
    if not os.path.exists("temp_test"):
        os.makedirs("temp_test")
        
    sr = 16000
    duration = 2.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    
    # Generate a signal with some "jitter" and "tremor"
    # Carrier 150Hz
    f0 = 150.0
    # Tremor: 5Hz AM/FM modulation
    tremor_rate = 5.0
    
    # PM: Phase modulation for pitch tremor
    phase = 2 * np.pi * f0 * t + 0.5 * np.sin(2 * np.pi * tremor_rate * t)
    
    # AM: Amplitude modulation for shimmer/intensity tremor
    amp = 0.5 * (1.0 + 0.2 * np.sin(2 * np.pi * tremor_rate * t))
    
    y = amp * np.sin(phase)
    
    # Add some noise for HNR
    noise = np.random.normal(0, 0.01, len(t))
    y += noise
    
    sf.write(filename, y, sr)
    return filename

def test_full_flow():
    print(">>> 1. Generating Audio...")
    audio_path = generate_synthetic_audio()
    
    print(">>> 2. Initializing VoiceService...")
    from dotenv import load_dotenv
    import psycopg2
    
    load_dotenv()
    db_url = os.environ.get("TEST_DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/test_voice_db")

    # Reset tables
    conn = psycopg2.connect(db_url)
    cursor = conn.cursor()
    cursor.execute("DROP TABLE IF EXISTS voice_profiles, health_signals, speech_patterns CASCADE;")
    with open("Backend/database/migrations/add_voice_tables.sql", "r") as f:
        cursor.execute(f.read())
    conn.commit()
    conn.close()

    service = VoiceService(db_url=db_url)
    
    user_id = "test_user_neuro_123"
    
    print(">>> 3. Processing Audio (Pass 1 - Establish Baseline)...")
    # Run 5 times to establish baseline
    for i in range(5):
        print(f"   Sample {i+1}...")
        result = service.process_audio_interaction(user_id, audio_path)
        
        # Check if features extracted
        feats = result.get("features", {})
        if "jitter" not in feats:
            print("ERROR: Jitter not found in features!")
        else:
            print(f"      Jitter: {feats['jitter']:.5f}, Shimmer: {feats['shimmer']:.5f}, HNR: {feats['hnr']:.2f}")

    print(">>> 4. Verifying Baseline...")
    profile = service.db_adapter.get_profile(user_id)
    if not profile:
        print("ERROR: Profile not saved.")
        return
        
    vq_base = profile.get("voice_quality_baseline")
    # If using SQLite adapter as updated, checks if it's parsed dict or str
    if isinstance(vq_base, str):
        vq_base = json.loads(vq_base)
        
    print(f"   Baseline VQ: {vq_base}")
    if vq_base.get("jitter", 0) > 0:
        print("SUCCESS: Jitter baseline established.")
    else:
        print("FAILURE: Jitter baseline is 0 or missing.")
        
    print(">>> 5. Verifying Neuro Analysis...")
    # The last result should have neuro_analysis
    neuro = result.get("neuro_analysis", {})
    print(f"   Neuro Result Keys: {neuro.keys()}")
    
    pd_metrics = neuro.get("metrics", {}).get("parkinsons", {})
    print(f"   Parkinsonian Metrics: {pd_metrics}")
    
    if "tremor_score" in pd_metrics:
        print(f"SUCCESS: Tremor detected (Score: {pd_metrics['tremor_score']:.2f})")
    else:
        print("FAILURE: Tremor analysis missing.")

if __name__ == "__main__":
    try:
        test_full_flow()
    except Exception as e:
        print(f"TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
