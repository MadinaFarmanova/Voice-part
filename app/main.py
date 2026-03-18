
import numpy as np
import librosa
import soundfile as sf
import json

# Import feature extractors
from app.features.prosodic import extract_prosodic_features
from app.features.spectral import extract_spectral_features
from app.features.quality import extract_quality_features

def extract_features(audio_path):
    """
    Main function to extract all features from an audio file.
    
    Args:
        audio_path (str): Path to the audio file.
        
    Returns:
        dict: All extracted features
    """
    
    # Load audio
    # Load with librosa (it handles resampling to 22050 by default, 
    # but for prosodic analysis (PyWorld) 16kHz or integer multiples ok. 
    # PyWorld often preferred at 16k or up to 48k. usage usually recommends casting to double.
    # Let's use 16000 Hz as suggested in prompt for prosodic but keep native for others or standard?
    # Prompt said "Input: Raw audio (PCM16, 16kHz mono)" for Component 1.
    # So we will load at 16k.
    
    try:
        y, sr = librosa.load(audio_path, sr=16000)
    except Exception as e:
        return {"error": f"Failed to load audio: {str(e)}"}
        
    # 1. Prosodic
    prosodic = extract_prosodic_features(y, sr)
    
    # 2. Spectral
    spectral = extract_spectral_features(y, sr)
    
    # 3. Quality
    quality = extract_quality_features(y, sr)
    
    # Combine results
    results = {
        "prosodic": prosodic,
        "spectral": spectral,
        "quality": quality
    }
    
    return results

def main():
    # Example usage (will be handled by verify.py mostly)
    print("Audio Feature Extractor. Use verify.py to test.")

if __name__ == "__main__":
    main()
