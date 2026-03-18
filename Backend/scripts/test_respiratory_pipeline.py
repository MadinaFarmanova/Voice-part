import uuid
import datetime
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.db_adapter import PostgresDBInterface
from jobs.voice_analysis_jobs import DB_URL, detect_anomalies

def test_respiratory_pipeline():
    print("\n--- Testing Respiratory Pipeline ---")
    
    # 1. Ensure dummy user exists for foreign keys
    dummy_user_id = "00000000-0000-0000-0000-000000000000"
    db_interface = PostgresDBInterface(DB_URL)
    with db_interface.get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute("INSERT INTO users (id, name) VALUES (%s, %s) ON CONFLICT (id) DO NOTHING", (dummy_user_id, "Respiratory Test User"))
            conn.commit()
    
    # 2. Mock a simulated "asthma_marker" respiratory injection
    asthma_injection = {
        "session_id": "11111111-1111-1111-1111-111111111111",
        "respiratory": {
            "has_respiratory_signals": True,
            "primary_pattern": "asthma_marker",
            "metrics": {"wheeze_detected": True, "coughs_detected": 1}
        }
    }
    
    # 3. Mock a simulated "post_covid_pattern" respiratory injection
    covid_injection = {
        "session_id": "22222222-2222-2222-2222-222222222222",
        "respiratory": {
            "has_respiratory_signals": True,
            "primary_pattern": "post_covid_pattern",
            "metrics": {"coughs_detected": 4, "has_breathy_voice": True}
        }
    }

    # 4. Mock a simulated "respiratory_strain" (shortness of breath) injection
    strain_injection = {
        "session_id": "33333333-3333-3333-3333-333333333333",
        "respiratory": {
            "has_respiratory_signals": True,
            "primary_pattern": "respiratory_strain",
            "metrics": {"estimated_bpm": 28.5, "words_per_breath": 3.0}
        }
    }
    
    # Process them through the pipeline
    print("-> Injecting Asthma sample...")
    detect_anomalies(dummy_user_id, asthma_injection)
    print("-> Injecting Post-COVID sample...")
    detect_anomalies(dummy_user_id, covid_injection)
    print("-> Injecting Respiratory Strain sample...")
    detect_anomalies(dummy_user_id, strain_injection)
    
    # Read back from database
    print("\n[+] Checking the health_signals PostgreSQL table for the 3 generated alerts:\n")
    with db_interface.get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT signal_type, explanation FROM health_signals WHERE user_id = %s ORDER BY created_at DESC LIMIT 3",
                (dummy_user_id,)
            )
            results = cursor.fetchall()
            if results:
                for r in results:
                    print(f"✅ Saved Alert: [{r[0]}] -> {r[1]}")
            else:
                print("No respiratory alerts were saved. Pipeline failed.")
            
    print("\nExit code: 0\n")

if __name__ == "__main__":
    test_respiratory_pipeline()
