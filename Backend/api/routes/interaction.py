import os
import shutil
import tempfile
import uuid
import logging
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from typing import Optional

from Backend.services.voice_service import VoiceService
from Backend.services.voice_personalization_engine import VoicePersonalizationEngine
from Backend.services.adaptive_tts import AdaptiveTTSEngine
from Backend.services.llm_service import OllamaLLMService

logger = logging.getLogger(__name__)

router = APIRouter()
# We instantiate services here so they can maintain resources
voice_service = VoiceService()
personalization_engine = VoicePersonalizationEngine(db_interface=voice_service.db_adapter)
adaptive_tts = AdaptiveTTSEngine()
llm_service = OllamaLLMService()

@router.post("/")
async def process_interaction(
    audio_file: UploadFile = File(...),
    user_id: str = Form(...),
    session_id: Optional[str] = Form(None),
    transcript: Optional[str] = Form(None)
):
    """
    Endpoint to receive audio from the frontend.
    Returns immediate synchronous analysis and an adaptively generated response.
    """

    if not user_id:
        raise HTTPException(status_code=400, detail="user_id is required")

    temp_file_path = None
    try:
        # Create a temporary file to store the uploaded audio
        tmp_dir = tempfile.gettempdir()
        temp_file_ext = os.path.splitext(audio_file.filename)[1] or ".wav"
        temp_file_path = os.path.join(tmp_dir, f"{uuid.uuid4()}{temp_file_ext}")
        
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(audio_file.file, buffer)
            
        logger.info(f"Received audio interaction for user {user_id}, saved to {temp_file_path}")
            
        # 1. Standard Voice Processing (Features, Emotion, Health)
        results = voice_service.process_audio_interaction(
            user_id=user_id,
            audio_file_path=temp_file_path,
            session_id=session_id,
            transcript=transcript
        )

        # 2. PERSONALIZATION: Get Speaker Profile
        speaker_profile = personalization_engine.build_speaker_profile(user_id)
        results["speaker_profile"] = speaker_profile

        # 3. LLM RESPONSE: Generate response text using Ollama
        # Use detected state for better empathy
        emotion = results.get("emotion", {}).get("label", "neutral")
        stress_signals = [s for s in results.get("health_signals", []) if s.get("signal_type") == "stress"]
        stress_level = max([s.get("confidence", 0.0) for s in stress_signals], default=0.0)
        
        fatigue_signals = [s for s in results.get("health_signals", []) if s.get("signal_type") == "fatigue"]
        fatigue_level = max([s.get("confidence", 0.0) for s in fatigue_signals], default=0.0)

        user_state = {
            "emotion": emotion,
            "stress": stress_level,
            "fatigue": fatigue_level
        }

        # If transcript is missing, we use a placeholder or skip LLM
        if transcript:
            raw_response = llm_service.generate_response(transcript, user_state, speaker_profile)
        else:
            raw_response = "I'm listening. How can I help?"

        # 4. ADAPTIVE TTS: Calculate Parameters and Enrich Text
        tts_params = adaptive_tts.calculate_tts_parameters(emotion, user_energy=0.5, user_stress=stress_level)
        enriched_response = adaptive_tts.add_prosody_to_text(raw_response, tts_params, emotion)

        # 5. FINAL PAYLOAD: Prepare for Frontend
        results["response"] = {
            "text": enriched_response,
            "raw_text": raw_response,
            "tts_parameters": tts_params
        }
        
        return results
        
    except Exception as e:
        logger.error(f"Error processing audio interaction: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Cleanup the temporary file once the fast processing (and queueing) is done
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
            except Exception as cleanup_err:
                logger.error(f"Failed to clean up temp file {temp_file_path}: {cleanup_err}")
