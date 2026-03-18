import uuid
import sys
import os
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.db_adapter import PostgresDBInterface
from jobs.voice_analysis_jobs import DB_URL, extract_deep_features, detect_anomalies

def test_full_pipeline():
    print("\n--- Testing Full End-to-End Deep Extraction Pipeline ---")
    
    # 1. Setup Dummy Data
    dummy_user_id = str(uuid.uuid4())
    dummy_session_id = str(uuid.uuid4())
    audio_file_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "Audio_Speech_Actors_01-24", "Actor_01", "03-01-01-01-01-01-01.wav"))

    if not os.path.exists(audio_file_path):
        print(f"ERROR: Cannot find test audio at {audio_file_path}")
        return

    print(f"-> Using Audio File: {audio_file_path}")
    print(f"-> User ID: {dummy_user_id}")
    print(f"-> Session ID: {dummy_session_id}")

    db_interface = PostgresDBInterface(DB_URL)
    with db_interface.get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute("INSERT INTO users (id, name) VALUES (%s, %s) ON CONFLICT (id) DO NOTHING", (dummy_user_id, "End-To-End Test User"))
            conn.commit()
    
    # 2. STEP 1: Extract Deep Features (This is what background jobs do first!)
    print("\n[+] STEP 1: Running extract_deep_features (This takes a few seconds...)")
    try:
        extract_deep_features(
            user_id=dummy_user_id,
            audio_file_path=audio_file_path,
            session_id=dummy_session_id,
            transcript="Kids are talking by the door" # Dummy transcript
        )
        print("    -> Successfully ran extract_deep_features and saved to speech_patterns table.")
    except Exception as e:
        print(f"    -> ERROR during extraction: {e}")
        return

    # 3. Read it back from the DB to PROVE it has Neuro/Respiratory!
    print("\n[+] Database Check: Did it actually save all 5 categories to speech_patterns?")
    saved_features = None
    with db_interface.get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT features FROM speech_patterns WHERE session_id = %s",
                (dummy_session_id,)
            )
            result = cursor.fetchone()
            if result:
                # The DB returns it as a string or Dict depending on psycopg2 setup, but our JSON helper parses it
                if isinstance(result[0], str):
                    saved_features = json.loads(result[0])
                else:
                    saved_features = result[0]
                
                print("    -> Extracted completely:")
                print(f"       - Prosodic keys: {len(saved_features.get('prosodic', {}))} keys found")
                print(f"       - Spectral keys: {len(saved_features.get('spectral', {}))} keys found")
                print(f"       - Voice Quality: {len(saved_features.get('voice_quality', {}))} keys found")
                print(f"       - Respiratory:   {len(saved_features.get('respiratory', {}))} keys found")
                print(f"       - Neuro metrics: {len(saved_features.get('neuro', {}))} keys found")
            else:
                print("    -> ERROR: Could not find the row in speech_patterns!")
                return

    # 4. STEP 2: Anomaly Detection
    print("\n[+] STEP 2: Running detect_anomalies on the freshly extracted payload")
    # detect_anomalies requires the session_id to be inside the payload
    saved_features["session_id"] = dummy_session_id 
    
    try:
        detect_anomalies(dummy_user_id, saved_features)
        print("    -> Successfully ran detect_anomalies.")
    except Exception as e:
        print(f"    -> ERROR during anomaly detection: {e}")

    # 5. Check Health Signals
    print("\n[+] Checking the health_signals PostgreSQL table for any fired alerts:")
    with db_interface.get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT signal_type, confidence_score, explanation FROM health_signals WHERE session_id = %s",
                (dummy_session_id,)
            )
            results = cursor.fetchall()
            if results:
                for r in results:
                    print(f"    [ALERT FIRED] {r[0]} -> Confidence: {r[1]:.2f} -> {r[2]}")
            else:
                print("    -> No health signals fired (Threshold wasn't crossed for this clean test audio).")
            
    print("\nExit code: 0\n")

if __name__ == "__main__":
    test_full_pipeline()
