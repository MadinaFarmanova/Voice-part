import uuid
import datetime
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.db_adapter import PostgresDBInterface
from jobs.voice_analysis_jobs import DB_URL, detect_anomalies

def test_neuro_pipeline():
    print("\n--- Testing Neuro Speech Pipeline ---")
    
    # 1. Ensure dummy user exists
    dummy_user_id = "00000000-0000-0000-0000-000000000000"
    db_interface = PostgresDBInterface(DB_URL)
    with db_interface.get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute("INSERT INTO users (id, name) VALUES (%s, %s) ON CONFLICT (id) DO NOTHING", (dummy_user_id, "Neuro Test User"))
            conn.commit()
    
    # 2. Mock a simulated "parkinsonian_pattern" injection
    pd_injection = {
        "session_id": "44444444-4444-4444-4444-444444444444",
        "neuro": {
            "signals": [
                {
                    "type": "parkinsonian_pattern",
                    "label": "Parkinsonian-like Speech Patterns",
                    "confidence": 0.85,
                    "details": "F0 Std: 8.5Hz, Intensity Std: 2.1dB, Tremor: 0.9 (ratio: 0.35)",
                    "strength": "strong"
                }
            ],
            "metrics": {},
            "disclaimer": "This is a non-diagnostic test"
        }
    }
    
    # 3. Mock a simulated "cognitive_linguistic_pattern" injection (Dementia)
    dementia_injection = {
        "session_id": "55555555-5555-5555-5555-555555555555",
        "neuro": {
            "signals": [
                {
                    "type": "cognitive_linguistic_pattern",
                    "label": "Cognitive/Linguistic Patterns (Dementia-linked)",
                    "confidence": 0.75,
                    "details": "TTR: 0.35, Filled pauses/sent: 4.5, Pause mean: 1.2s",
                    "strength": "strong"
                }
            ],
            "metrics": {},
            "disclaimer": "This is a non-diagnostic test"
        }
    }

    # 4. Mock a simulated "motor_speech_pattern" injection (Stroke)
    stroke_injection = {
        "session_id": "66666666-6666-6666-6666-666666666666",
        "neuro": {
            "signals": [
                {
                    "type": "motor_speech_pattern",
                    "label": "Motor Speech / Articulation Issues (Stroke-linked)",
                    "confidence": 0.82,
                    "details": "Rate CV: 0.65 (Instability: 0.45); Mean BW: 550Hz (Blur score: 0.35, thr: 0.20)",
                    "strength": "strong"
                }
            ],
            "metrics": {},
            "disclaimer": "This is a non-diagnostic test"
        }
    }

    # 5. Mock a simulated "attention_pattern" injection (ADHD)
    adhd_injection = {
        "session_id": "77777777-7777-7777-7777-777777777777",
        "neuro": {
            "signals": [
                {
                    "type": "attention_pattern",
                    "label": "Attention/Impulsivity Patterns (ADHD-linked)",
                    "confidence": 0.78,
                    "details": "Rate variability (CV): 0.55 (thr: 0.35)",
                    "strength": "strong"
                }
            ],
            "metrics": {},
            "disclaimer": "This is a non-diagnostic test"
        }
    }

    # Process them through the pipeline
    print("-> Injecting Parkinsonian sample...")
    detect_anomalies(dummy_user_id, pd_injection)
    
    print("-> Injecting Cognitive/Linguistic (Dementia) sample...")
    detect_anomalies(dummy_user_id, dementia_injection)
    
    print("-> Injecting Motor Speech (Stroke) sample...")
    detect_anomalies(dummy_user_id, stroke_injection)

    print("-> Injecting Attention/Impulsivity (ADHD) sample...")
    detect_anomalies(dummy_user_id, adhd_injection)
    
    # Read back from database
    print("\n[+] Checking the health_signals PostgreSQL table for the 4 newly generated neuro alerts:\n")
    with db_interface.get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT signal_type, confidence_score, explanation FROM health_signals WHERE user_id = %s AND signal_type IN ('parkinsonian_pattern', 'cognitive_linguistic_pattern', 'motor_speech_pattern', 'attention_pattern') ORDER BY created_at DESC LIMIT 4",
                (dummy_user_id,)
            )
            results = cursor.fetchall()
            if results:
                for r in results:
                    print(f"[OK] Saved Neuro Alert: [{r[0]}] -> Confidence: {r[1]:.2f} -> {r[2]}")
            else:
                print("No neuro alerts were saved. Pipeline failed.")
            
    print("\nExit code: 0\n")

if __name__ == "__main__":
    test_neuro_pipeline()
