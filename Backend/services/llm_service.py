import os
import requests
import json
import logging

logger = logging.getLogger(__name__)

class OllamaLLMService:
    """
    Component 5: LLM Integration with Ollama.
    Generates intelligent text responses for Elly.
    """

    def __init__(self, model="llama3"):
        self.host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        self.model = model

    def generate_response(self, user_input, user_state=None, speaker_profile=None):
        """
        Generates a text response tailored to the user's current psychological state.
        
        Args:
            user_input (str): The transcribed text from the user.
            user_state (dict): Emotional and health signals detected (emotion, stress, fatigue).
            speaker_profile (dict): Long-term user characteristics (style, expressiveness).
            
        Returns:
            str: Response text.
        """
        if not user_state:
            user_state = {"emotion": "neutral", "stress": 0.0, "fatigue": 0.0}
            
        # Build the system prompt based on user personalization
        system_instruction = (
            "You are Elly, a supportive and empathetic voice assistant for health and wellness. "
            f"Currently, the user sounds '{user_state.get('emotion', 'neutral')}'. "
        )
        
        # Adaptive prompting based on fatigue (brevity requirement)
        fatigue_val = float(user_state.get("fatigue", 0.0))
        stress_val = float(user_state.get("stress", 0.0))

        if fatigue_val > 0.6:
            system_instruction += "The user is fatigued. Keep your response very brief, direct, and supportive. "
        elif stress_val > 0.6:
            system_instruction += "The user is stressed. Use a calming, gentle tone. "
        
        # Style adaptation from profile
        if speaker_profile and speaker_profile.get("style"):
            system_instruction += f"The user prefers a '{speaker_profile['style']}' interaction style. "

        prompt_payload = {
            "model": self.model,
            "prompt": user_input,
            "system": system_instruction,
            "stream": False
        }

        try:
            response = requests.post(f"{self.host}/api/generate", json=prompt_payload, timeout=30)
            response.raise_for_status()
            result = response.json()
            return result.get("response", "I understand. How else can I help you today?")
        except Exception as e:
            logger.error(f"Ollama generation failed: {e}")
            # Fallback response
            return "I am here for you. How are you feeling right now?"
