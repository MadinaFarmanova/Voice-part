import os
import logging
import datetime
import uuid
import numpy as np
from Backend.services.voice_baseline_manager import VoiceBaselineManager
from Backend.database.db_adapter import PostgresDBInterface

logger = logging.getLogger(__name__)

class VoicePersonalizationEngine:
    """
    Component 1: Speaker Profile Building.
    Responsible for learning user voice characteristics and building holistic speaker profiles.
    """

    def __init__(self, db_interface=None):
        self.db = db_interface
        self.baseline_manager = VoiceBaselineManager(db_interface=db_interface)

    def build_speaker_profile(self, user_id):
        """
        Learns about each user from their history.
        Expected after approx 10-30 interactions.
        
        Returns:
            dict: The holistic speaker profile.
        """
        user_id = str(user_id)
        
        # 1. Fetch current baseline (f0, rate, intensity, VQ)
        profile = self.db.get_profile(user_id)
        if not profile or profile.get("sample_count", 0) < 5:
            return {"status": "profile_incomplete", "samples_needed": 5 - profile.get("sample_count", 0) if profile else 5}

        # 2. Extract key metrics for TTS customization
        baseline_pitch = profile.get("f0_baseline", 0.0)
        pitch_std = profile.get("f0_std", 0.0)
        typical_rate = profile.get("speech_rate_baseline", 0.0)
        typical_energy = profile.get("intensity_baseline", 0.0)
        
        # 3. Derive "Emotional Expressiveness" 
        # (Standard deviation of pitch over time is a good proxy for variety)
        # 0 = Flat/Monotone, 1 = Very expressive
        # Let's normalize pitch_std. A typical std might be 20-40Hz.
        emotional_expressiveness = min(max(pitch_std / 50.0, 0.0), 1.0)
        
        # 4. Determine "Preferred Interaction Style"
        # We look at historical transcript lengths if available, or just patterns.
        # Here we'll default to conversational but could check speech_patterns table.
        interaction_style = "conversational"
        
        # 5. Accent/Dialect Markers (Placeholder for now)
        accent_markers = [] 

        speaker_profile = {
            "user_id": user_id,
            "baseline_pitch": float(baseline_pitch),
            "pitch_std": float(pitch_std),
            "typical_rate": float(typical_rate),
            "typical_energy": float(typical_energy),
            "emotional_expressiveness": float(emotional_expressiveness),
            "interaction_style": interaction_style,
            "accent_markers": accent_markers,
            "sample_count": profile.get("sample_count", 0),
            "last_updated": profile.get("last_updated")
        }
        
        return speaker_profile

    def update_speaker_profile(self, user_id, current_features):
        """
        Updates the profile with new features using EMA (delegated to baseline manager).
        
        Args:
            user_id (str): User ID.
            current_features (dict): New audio features extracted from speech.
        """
        # The VoiceBaselineManager already handles EMA updates for core features
        # we just call it to keep everything synchronized in the voice_profiles table.
        return self.baseline_manager.process_sample(user_id, current_features)

    def get_tts_adaptation_profile(self, user_id):
        """
        Returns a simplified profile specifically for the AdaptiveTTS engine.
        """
        profile = self.build_speaker_profile(user_id)
        if profile.get("status") == "profile_incomplete":
            return {
                "pitch_preference": "normal",
                "rate_preference": "normal",
                "expressiveness": 0.5,
                "style": "neutral"
            }
            
        return {
            "pitch_preference": "high" if profile["baseline_pitch"] > 180 else ("low" if profile["baseline_pitch"] < 100 else "normal"),
            "rate_preference": "fast" if profile["typical_rate"] > 160 else ("slow" if profile["typical_rate"] < 120 else "normal"),
            "expressiveness": profile["emotional_expressiveness"],
            "style": profile["interaction_style"]
        }
