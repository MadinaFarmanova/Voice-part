import os
import shutil
import tempfile
import uuid
import logging
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from typing import Optional

from Backend.services.voice_service import VoiceService

logger = logging.getLogger(__name__)

router = APIRouter()
# We instantiate VoiceService here so it can maintain DB connections and resources
voice_service = VoiceService()

@router.post("/")
async def process_interaction(
    audio_file: UploadFile = File(...),
    user_id: str = Form(...),
    session_id: Optional[str] = Form(None),
    transcript: Optional[str] = Form(None)
):
    """

    Endpoint to receive audio from the frontend.
    Returns immediate synchronous analysis and queues deep analysis.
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
            
        # Call the voice service to process the audio
        results = voice_service.process_audio_interaction(
            user_id=user_id,
            audio_file_path=temp_file_path,
            session_id=session_id,
            transcript=transcript
        )
        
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
