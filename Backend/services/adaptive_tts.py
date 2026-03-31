import logging
import re

logger = logging.getLogger(__name__)

class AdaptiveTTSEngine:
    """
    Component 2: Emotion-Responsive TTS Parameter Calculator and Text Modifiers.
    Adapts Elly's voice to match the user's state.
    """

    def calculate_tts_parameters(self, user_emotion, user_energy=0.5, user_stress=0.0):
        """
        Maps user emotional state to TTS synthesis parameters.
        
        Args:
            user_emotion (str): Detected emotion label (neu, ang, hap, sad, or from Health Signals: stressed, fatigued).
            user_energy (float): 0-1 range.
            user_stress (float): 0-1 range.
            
        Returns:
            dict: Synthesis parameters for Piper (rate, pitch, volume, etc.).
        """
        params = {
            "rate": 1.0,           # 1.0 is normal speed
            "pitch_shift": 0,      # Semitones
            "volume": 1.0,         # 1.0 is normal loudness
            "add_pauses": False,
            "brevity_mode": False
        }

        # Logic based on User Requirements
        if user_stress > 0.6 or user_emotion == "ang":
            # Scenario 1: User sounds stressed/angry
            params["rate"] = 0.9  # Slower to have a calming effect
            params["volume"] = 0.8 # Gentle, reduced intensity
            params["add_pauses"] = True
            
        elif user_emotion == "hap" or user_energy > 0.8:
            # Scenario 2: User sounds excited/happy
            params["rate"] = 1.1 # Match energy (upbeat)
            params["volume"] = 1.0
            params["pitch_shift"] = 1 # Brighter tone
            
        elif user_emotion == "sad":
            # Scenario 4: User sounds sad
            params["rate"] = 0.85 # Empathetic, slower
            params["volume"] = 0.85
            params["pitch_shift"] = -1 # Lower (warm/matching)
            params["add_pauses"] = True
            
        elif user_energy < 0.3:
            # Scenario 3: User sounds fatigued
            params["rate"] = 0.9 # Don't rush
            params["volume"] = 0.8 # Gentle
            params["brevity_mode"] = True # Keep it short

        return params

    def add_prosody_to_text(self, text, params, emotion="neu"):
        """
        Component 3: Text Modification for Prosody.
        Enriches text with pauses, emphasis, and empathy markers.
        """
        enriched_text = text

        # 1. Empathy Markers for Sadness
        if emotion == "sad":
            if not enriched_text.startswith(("I'm so sorry", "I hear you")):
                enriched_text = "I hear you... " + enriched_text

        # 2. Add Punctuation-based Pauses
        if params.get("add_pauses"):
            # Replace periods and commas with extended ellipses for Piper/Manual synthesis pauses
            enriched_text = enriched_text.replace(". ", "... ")
            enriched_text = enriched_text.replace(", ", ", ... ")

        # 3. Emphasis for High Energy (Excitement)
        if emotion == "hap" or emotion == "excited":
            # Capitalize exclamatory words
            exclamations = ["great", "amazing", "wonderful", "excellent", "happy", "yes"]
            for word in exclamations:
                # Use regex for case-insensitive whole word replacement
                enriched_text = re.sub(fr'\b{word}\b', word.upper(), enriched_text, flags=re.IGNORECASE)
                
            # Ensure at least one exclamation point
            if not enriched_text.endswith("!"):
                enriched_text = enriched_text.rstrip(".") + "!"

        # 4. Brevity for Fatigue (if already generated, we might truncate or add a gentle closing)
        if params.get("brevity_mode"):
             # We can't really re-generate here nicely without the LLM, but we can shorten.
             # In integration, brevity_mode should be passed to the LLM prompt.
             pass

        return enriched_text

    def prepare_piper_command(self, text, params):
        """
        Helper to prepare the final formatted request for the TTS synthesis stage.
        """
        return {
            "text": text,
            "rate": params.get("rate", 1.0),
            "pitch": params.get("pitch_shift", 0),
            "volume": params.get("volume", 1.0)
        }
