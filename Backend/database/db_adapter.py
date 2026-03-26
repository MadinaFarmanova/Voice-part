import psycopg2
from psycopg2.extras import RealDictCursor
import json
import uuid
import datetime

class PostgresDBInterface:
    def __init__(self, db_url):
        self.db_url = db_url

    def get_connection(self):
        return psycopg2.connect(self.db_url)

    def get_profile(self, user_id):
        conn = self.get_connection()
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        
        try:
            cursor.execute("SELECT * FROM voice_profiles WHERE user_id = %s", (str(user_id),))
            row = cursor.fetchone()
            
            if row:
                profile = dict(row)
                
                # Parse JSON fields if they are strings
                if profile.get("voice_quality_baseline") and isinstance(profile["voice_quality_baseline"], str):
                    profile["voice_quality_baseline"] = json.loads(profile["voice_quality_baseline"])
                
                return profile
            return None
        finally:
            conn.close()

    def get_recent_speech_patterns(self, user_id, limit=5):
        """Fetches the N most recent features from the speech_patterns table."""
        conn = self.get_connection()
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        
        try:
            cursor.execute(
                """
                SELECT features 
                FROM speech_patterns 
                WHERE user_id = %s 
                ORDER BY timestamp DESC 
                LIMIT %s
                """, 
                (str(user_id), int(limit))
            )
            rows = cursor.fetchall()
            
            recent_features = []
            for row in rows:
                if row.get("features"):
                    features_str = row["features"]
                    if isinstance(features_str, dict):
                        recent_features.append(features_str)
                    else:
                        try:
                            recent_features.append(json.loads(features_str))
                        except Exception:
                            pass
            return recent_features
        finally:
            conn.close()

    def save_profile(self, profile):
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Serialize JSON fields
        voice_quality = profile.get("voice_quality_baseline")
        if isinstance(voice_quality, dict) or isinstance(voice_quality, list):
            voice_quality = json.dumps(voice_quality)
            
        try:
            # PostgreSQL UPSERT syntax
            cursor.execute("""
                INSERT INTO voice_profiles 
                (id, user_id, f0_baseline, f0_std, intensity_baseline, speech_rate_baseline, 
                 voice_quality_baseline, baseline_confidence, sample_count, created_at, last_updated)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (user_id) DO UPDATE SET
                    user_id = EXCLUDED.user_id,
                    f0_baseline = EXCLUDED.f0_baseline,
                    f0_std = EXCLUDED.f0_std,
                    intensity_baseline = EXCLUDED.intensity_baseline,
                    speech_rate_baseline = EXCLUDED.speech_rate_baseline,
                    voice_quality_baseline = EXCLUDED.voice_quality_baseline,
                    baseline_confidence = EXCLUDED.baseline_confidence,
                    sample_count = EXCLUDED.sample_count,
                    last_updated = EXCLUDED.last_updated
            """, (
                profile.get("id"),
                profile.get("user_id"),
                profile.get("f0_baseline"),
                profile.get("f0_std_baseline", profile.get("f0_std", 0.0)),
                profile.get("intensity_baseline"),
                profile.get("speech_rate_baseline"),
                voice_quality,
                profile.get("baseline_confidence"),
                profile.get("sample_count"),
                profile.get("created_at"),
                profile.get("last_updated")
            ))
            conn.commit()
        finally:
            conn.close()
            
    def save_health_signal(self, signal):
        conn = self.get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute("""
                INSERT INTO health_signals 
                (id, user_id, signal_type, confidence_score, raw_features, baseline_comparison, explanation, session_id, created_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, (
                str(uuid.uuid4()),
                signal.get("user_id", "unknown"),
                signal.get("signal_type"),
                signal.get("confidence"),
                json.dumps(signal.get("raw_features", signal.get("features_used", {}))),
                json.dumps(signal.get("baseline_comparison", {})),
                signal.get("explanation"),
                signal.get("session_id", str(uuid.uuid4())),
                signal.get("timestamp") or datetime.datetime.utcnow().isoformat()
            ))
            conn.commit()
        finally:
            conn.close()

    def insert_background_job(self, job_id, job_type, user_id, status, input_data):
        conn = self.get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute("""
                INSERT INTO background_jobs 
                (id, job_type, user_id, status, input_data, created_at)
                VALUES (%s, %s, %s, %s, %s, %s)
            """, (
                str(job_id),
                job_type,
                str(user_id) if user_id else None,
                status,
                json.dumps(input_data),
                datetime.datetime.utcnow().isoformat()
            ))
            conn.commit()
        finally:
            conn.close()
