import unittest
from unittest.mock import MagicMock
from Backend.services.adaptive_tts import AdaptiveTTSEngine
from Backend.services.voice_personalization_engine import VoicePersonalizationEngine

class TestWeek12Logic(unittest.TestCase):
    def setUp(self):
        self.adaptive_engine = AdaptiveTTSEngine()
        self.mock_db = MagicMock()
        self.personalization_engine = VoicePersonalizationEngine(db_interface=self.mock_db)

    def test_adaptive_tts_parameters(self):
        # Stress Scenario
        stressed_params = self.adaptive_engine.calculate_tts_parameters("neu", user_stress=0.8)
        self.assertLess(stressed_params["rate"], 1.0)
        self.assertLess(stressed_params["volume"], 1.0)
        self.assertTrue(stressed_params["add_pauses"])

        # Sad Scenario
        sad_params = self.adaptive_engine.calculate_tts_parameters("sad")
        self.assertLess(sad_params["rate"], 1.0)
        self.assertEqual(sad_params["pitch_shift"], -1)

        # Happy Scenario
        happy_params = self.adaptive_engine.calculate_tts_parameters("hap")
        self.assertGreater(happy_params["rate"], 1.0)
        self.assertEqual(happy_params["pitch_shift"], 1)

    def test_prosody_enrichment(self):
        # Sad Prosody
        params = {"add_pauses": True}
        text = "I am sad today. I need help."
        enriched = self.adaptive_engine.add_prosody_to_text(text, params, "sad")
        self.assertIn("I hear you...", enriched)
        self.assertIn("...", enriched)

        # Happy Prosody
        params = {"add_pauses": False}
        text = "This is amazing news."
        enriched = self.adaptive_engine.add_prosody_to_text(text, params, "hap")
        self.assertIn("AMAZING", enriched)
        self.assertTrue(enriched.endswith("!"))

    def test_speaker_profile(self):
        # Mock a profile from DB
        self.mock_db.get_profile.return_value = {
            "user_id": "user123",
            "sample_count": 10,
            "f0_baseline": 200.0,
            "f0_std": 30.0,
            "speech_rate_baseline": 150.0,
            "intensity_baseline": 0.5,
            "last_updated": "2026-03-26T14:00:00Z"
        }

        profile = self.personalization_engine.build_speaker_profile("user123")
        self.assertEqual(profile["user_id"], "user123")
        self.assertGreater(profile["emotional_expressiveness"], 0.5)

if __name__ == "__main__":
    unittest.main()
