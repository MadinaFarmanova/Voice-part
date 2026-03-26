import os
import uuid
import logging
from datetime import datetime, timezone  # NEW

from Backend.services.audio_features_extractor import AudioFeaturesExtractor
from Backend.services.emotion_wav2vec2 import EmotionDetector
from Backend.services.voice_baseline_manager import VoiceBaselineManager
from Backend.services.health_signals_detector import HealthSignalsDetector
from Backend.database.db_adapter import PostgresDBInterface
from dotenv import load_dotenv

load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VoiceService:
    """
    Orchestrator service for the Voice Interface.
    Integrates Feature Extraction, Emotion Recognition, and Health Signal Detection.
    """
    def __init__(self, db_url=None):
        self.extractor = AudioFeaturesExtractor()
        self.emotion_detector = EmotionDetector()
        
        # Database & Baseline Manager
        if db_url is None:
            db_url = os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/voice_db")
        self.db_adapter = PostgresDBInterface(db_url)
        self.baseline_manager = VoiceBaselineManager(db_interface=self.db_adapter)
        self.health_detector = HealthSignalsDetector()

        # NEW: Feature flag for ML emotion system (Step 4 requirement)
        self.use_ml_emotion = os.getenv("USE_ML_EMOTION", "true").lower() in ("1", "true", "yes")

    def process_audio_interaction(self, user_id, audio_file_path, session_id=None, transcript=None):
        """
        Process a single user audio interaction.
        
        Steps:
        1. Extract low-level audio features (f0, rate, etc.)
        2. Detect Emotion (ML model)
        3. Update/Check Baseline
        4. Detect Health Signals (Stress, Fatigue)
        5. Persist results
        
        Args:
            user_id (str): User Identifier.
            audio_file_path (str): Path to temp audio file.
            session_id (str): Optional session ID.
            transcript (str): Optional transcript of the audio.
            
        Returns:
            dict: Combined analysis results.
        """
        if session_id is None:
            session_id = str(uuid.uuid4())

        # NEW: Proper ISO timestamp instead of "now"
        timestamp = datetime.now(timezone.utc).isoformat()
            
        logger.info(f"Processing audio for user {user_id}, session {session_id}")
        
        results = {
            "user_id": user_id,
            "session_id": session_id,
            "timestamp": timestamp,  # NEW: ISO timestamp
            "features": {}, # Fast features only
            "emotion": {},
            "health_signals": [],
            "baseline_status": {},
            "async_jobs_queued": [] # NEW: Tracking background tasks
        }
        
        # 1. Low-Level Extraction 
        try:
            y = self.extractor.load_audio(audio_file_path)
            # FAST: prosodic
            prosodic = self.extractor.extract_prosodic_features(y)
            # USER REQUESTED: voice quality (jitter, shimmer, hnr)
            quality = self.extractor.extract_voice_quality_metrics(y)
            
            features = {**prosodic, **quality}
            results["features"] = features
            
            # Note: Spectral metrics are still skipped here as they are heavy.
        except Exception as e:
            logger.error(f"Fast feature extraction failed: {e}")
            return {"error": str(e)}

        # 2. Emotion Recognition (Fast Path)
        try:
            if self.use_ml_emotion:
                emotion_res = self.emotion_detector.predict(audio_file_path)
                if isinstance(emotion_res, dict):
                    emotion_res["_source"] = "ml"
                results["emotion"] = emotion_res
            else:
                results["emotion"] = {"emotion": "disabled", "confidence": 0.0}
        except Exception as e:
            logger.error(f"Emotion detection failed: {e}")
            results["emotion"] = {"error": str(e)}

        # 3. Baseline & Immediate Health Signals
        try:
            # Baseline Update / Comparison using prosodic + quality features
            baseline_res = self.baseline_manager.process_sample(user_id, features)
            results["baseline_status"] = baseline_res
            
            # Fetch current baseline profile for immediate detection context
            profile = self.db_adapter.get_profile(user_id)
            
            baseline_features = {}
            if profile:
                 quality_base = profile.get("voice_quality_baseline", {}) or {}
                 baseline_features = {
                    "f0_mean": profile.get("f0_baseline"),
                    "speech_rate": profile.get("speech_rate_baseline"),
                    "f0_std": profile.get("f0_std_baseline", profile.get("f0_std", 0.0)),
                    "intensity": profile.get("intensity_baseline"),
                    "jitter": quality_base.get("jitter", 0.0),
                    "shimmer": quality_base.get("shimmer", 0.0),
                    "hnr": quality_base.get("hnr", 0.0),
                 }
            
            # Check Health Signals
            # Use baseline manager's 'deviations' dict (which is what baseline_res becomes after initialization)
            deviations = baseline_res if baseline_res and "f0_deviation" in baseline_res else features
            
            stress = self.health_detector.detect_stress_signals(deviations)
            fatigue = self.health_detector.detect_fatigue_patterns(deviations)
            anxiety = self.health_detector.detect_anxiety_patterns(deviations)
            
            # Collect significant signals
            for sig in [stress, fatigue, anxiety]:
                if isinstance(sig, dict) and sig.get("confidence", 0.0) > 0.4:
                    sig["user_id"] = user_id
                    sig["session_id"] = session_id
                    sig["timestamp"] = timestamp 

                    sig["features_used"] = {
                        k: features.get(k)
                        for k in ("f0_mean", "f0_std", "speech_rate", "intensity", "hnr", "jitter", "shimmer")
                        if k in features
                    }
                    
                    self.db_adapter.save_health_signal(sig)
                    results["health_signals"].append(sig)

        except Exception as e:
             logger.error(f"Immediate Health signal logic failed: {e}")
             results["health_signals_error"] = str(e)

        # 4. KICK OFF BACKGROUND JOBS (Week 9 Architecture)
        # We push this into the actual `background_jobs` table in the database.
        job_id = str(uuid.uuid4())
        
        input_data = {
            "audio_file": audio_file_path,
            "transcript": transcript,
            "session_id": session_id
        }
        
        async_job = {
            "job_id": job_id,
            "user_id": user_id,
            "session_id": session_id,
            "job_type": "deep_voice_analysis", # This worker will run Neuro/Respiratory/Spectral analysis
            "status": "pending",
            "input_data": input_data
        }
        
        try:
            self.db_adapter.insert_background_job(
                job_id=job_id,
                job_type=async_job["job_type"],
                user_id=async_job["user_id"],
                status=async_job["status"],
                input_data=async_job["input_data"]
            )
            logger.info(f"Queued real DB background analysis job: {job_id}")
        except Exception as e:
            logger.error(f"Failed to queue background job {job_id} to DB: {e}")
            async_job["error"] = str(e)

        results["async_jobs_queued"].append(async_job)

        return results

