import sys
import os
import uuid
import json
import time
from pprint import pprint
from dotenv import load_dotenv
load_dotenv()

# Add the Backend folder to the python path so imports work
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from database.db_adapter import PostgresDBInterface
from services.voice_baseline_manager import VoiceBaselineManager

# NOTE: Replace this with your actual local database URL if it's different!
DB_URL = os.environ.get("DATABASE_URL")

def test_baseline_manager():
    print(f"Connecting to Database at: {DB_URL}")
    db_interface = PostgresDBInterface(DB_URL)
    manager = VoiceBaselineManager(db_interface=db_interface)
    
    # Generate a dummy user ID so we don't mess up real data
    dummy_user_id = str(uuid.uuid4())
    print(f"\n[+] Created Dummy User ID: {dummy_user_id}")
    
    # We must insert this dummy user into the 'users' table first to satisfy the Foreign Key constraint
    conn = db_interface.get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("INSERT INTO users (id, name) VALUES (%s, %s)", (dummy_user_id, "Test User"))
        
        # Now, let's also insert 5 mock "historical" recordings into speech_patterns
        # This simulates that the user has been using the app and we are just now building their baseline
        for i in range(5):
            features_json = json.dumps({
                "prosodic": {
                    "f0_mean": 180.0 + i, # Slightly varying pitch
                    "speech_rate": 4.2,
                    "intensity": 65.0,
                    "f0_std": 5.0,
                },
                "voice_quality": {
                    "jitter": 0.02,
                    "shimmer": 0.03,
                    "hnr": 18.5
                }
            })
            cursor.execute(
                """
                INSERT INTO speech_patterns (id, user_id, pattern_category, features) 
                VALUES (%s, %s, %s, %s)
                """, 
                (str(uuid.uuid4()), dummy_user_id, 'baseline_test', features_json)
            )
            time.sleep(0.01) # Ensure timestamps are slightly different
        
        conn.commit()
    finally:
        conn.close()
    
    # We don't need to send 5 samples manually anymore, we just send 1 to trigger the initialization
    # because the manager will go look at our 5 historical records!
    print("\n[+] Phase 1: Sending FIRST sample to trigger History Lookup and Initialization")
    
    current_sample = {
        "prosodic": {
            "f0_mean": 184.0,
            "speech_rate": 4.2,
            "intensity": 65.0,
            "f0_std": 5.0,
        },
        "voice_quality": {
            "jitter": 0.02,
            "shimmer": 0.03,
            "hnr": 18.5
        }
    }
    
    result = manager.process_sample(dummy_user_id, current_sample)
    print(f"   -> Result: {result}")

    print("\n[+] Let's check the database to see the initialized profile:")
    profile_in_db = db_interface.get_profile(dummy_user_id)
    pprint(profile_in_db)
    
    print("\n[+] Phase 2: Updating an established baseline")
    print("   -> Sending a slightly different sample (Sample 6)")
    slightly_different_features = {
        "prosodic": {
            "f0_mean": 185.0, # Slight increase in pitch
            "speech_rate": 4.5, # Slightly faster
            "intensity": 66.0,
            "f0_std": 5.1,
        },
        "voice_quality": {
            "jitter": 0.02,
            "shimmer": 0.03,
            "hnr": 18.5
        }
    }
    
    comparison_result = manager.process_sample(dummy_user_id, slightly_different_features)
    print("\n   -> Deviation Calculation Results:")
    pprint(comparison_result)
    
    print("\n[+] Let's check the database again to see if the sample_count increased and baseline shifted:")
    updated_profile_in_db = db_interface.get_profile(dummy_user_id)
    pprint(updated_profile_in_db)
    
    print("\n[+] Phase 3: Sending 11 more samples to watch the baseline adapt (EMA at work)")
    for i in range(1, 12):
        print(f"   -> Sending additional sample {i} / 11...")
        extra_sample = {
            "prosodic": {
                "f0_mean": 188.0, # consistently higher pitch to pull the baseline up
                "speech_rate": 4.5,
                "intensity": 66.0,
                "f0_std": 5.1,
            },
            "voice_quality": {
                "jitter": 0.02,
                "shimmer": 0.03,
                "hnr": 18.5
            }
        }
        manager.process_sample(dummy_user_id, extra_sample)
        time.sleep(0.01)
        
    print("\n[+] Final check of the database (Should have sample_count = 17):")
    final_profile_in_db = db_interface.get_profile(dummy_user_id)
    pprint(final_profile_in_db)
    
    print("\n" + "="*50)
    print("[+] Phase 4: Triggering Health Signal Alerts!")
    print("="*50)
    
    # 0. NORMAL SAMPLE (Should NOT trigger an alert)
    print("   -> Sending a 'Normal' sample...")
    normal_sample = {
        "prosodic": {"f0_mean": 188.0, "speech_rate": 4.5, "intensity": 66.0, "f0_std": 5.1},
        "voice_quality": {"jitter": 0.02, "shimmer": 0.03, "hnr": 18.5},
        "session_id": str(uuid.uuid4())
    }
    
    # 1. STRESS ALERT
    print("   -> Sending a highly divergent 'Stress' sample...")
    extreme_stress_sample = {
        "prosodic": {"f0_mean": 240.0, "speech_rate": 6.0, "intensity": 66.0, "f0_std": 8.0},
        "voice_quality": {"jitter": 0.08, "shimmer": 0.03, "hnr": 15.0},
        "session_id": str(uuid.uuid4())
    }
    
    # 2. ANXIETY ALERT
    print("   -> Sending a highly divergent 'Anxiety' sample...")
    extreme_anxiety_sample = {
        "prosodic": {"f0_mean": 187.0, "speech_rate": 6.8, "intensity": 66.0, "f0_std": 20.0}, # Huge pitch variability & very inconsistent speech rate jumps
        "voice_quality": {"jitter": 0.55, "shimmer": 0.15, "hnr": 2.0}, # Massive drop in voice quality (cracks)
        "session_id": str(uuid.uuid4())
    }
    
    # 3. FATIGUE ALERT
    print("   -> Sending a highly divergent 'Fatigue' sample...")
    extreme_fatigue_sample = {
        "prosodic": {"f0_mean": 187.0, "speech_rate": 2.5, "intensity": 40.0, "f0_std": 1.0}, # Slow, quiet, monotone
        "voice_quality": {"jitter": 0.02, "shimmer": 0.03, "hnr": 10.0}, # Breathier
        "session_id": str(uuid.uuid4())
    }
    
    # We call your newly integrated background job!
    from jobs.voice_analysis_jobs import detect_anomalies
    detect_anomalies(dummy_user_id, normal_sample)
    detect_anomalies(dummy_user_id, extreme_stress_sample)
    detect_anomalies(dummy_user_id, extreme_anxiety_sample)
    detect_anomalies(dummy_user_id, extreme_fatigue_sample)
    
    print("\n[+] Checking the health_signals PostgreSQL table for the newly generated alerts:")
    import psycopg2.extras
    conn = db_interface.get_connection()
    try:
        cursor = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cursor.execute("SELECT signal_type, confidence_score, explanation, created_at FROM health_signals WHERE user_id = %s", (dummy_user_id,))
        signals = cursor.fetchall()
        for count, signal in enumerate(signals, 1):
            print(f"\n   --- ALARM #{count} ---")
            pprint(dict(signal))
    finally:
        conn.close()
    
    print("\n[+] Test complete! You can delete this dummy user from your DB later if needed.")

if __name__ == "__main__":
    test_baseline_manager()
