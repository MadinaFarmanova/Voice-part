import pytest
from Backend.services.voice_baseline_manager import VoiceBaselineManager

@pytest.fixture
def manager():
    return VoiceBaselineManager()

def test_initialization_flow(manager):
    user_id = "user_123"
    
    # First 4 samples -> Initializing
    for i in range(4):
        features = {
            "prosodic": {
                "f0_mean": 140.0,
                "speech_rate": 4.0,
                "intensity": 60.0,
                "f0_std": 10.0
            }
        }
        
        result = manager.process_sample(user_id, features)
        assert result["status"] == "initializing"
        assert result["samples_needed"] == 5 - (i + 1)

        
    # 2. 5th sample -> Established
    features = {
        "prosodic": {
            "f0_mean": 140.0, 
            "speech_rate": 4.0, 
            "intensity": 60.0, 
            "f0_std": 10.0
        }
    }
    result = manager.process_sample(user_id, features)
    assert result["status"] == "baseline_established"
    assert result["confidence"] == 0.6
    
    # Check baseline values
    profile = manager._get_profile(user_id)
    assert profile["f0_baseline"] == 140.0

def test_ema_adaptation(manager):
    user_id = "user_ema"
    
    # Establish baseline first (5 samples of 100)
    for _ in range(5):
        manager.process_sample(user_id, {"prosodic": {"f0_mean": 100.0, "speech_rate": 4.0, "intensity": 60.0, "f0_std": 10.0}})
        
    profile = manager._get_profile(user_id)
    assert abs(profile["f0_baseline"] - 100.0) < 1e-6

    
    # 6th sample: 110.0
    # Alpha should be around 0.2 (sample count 6)
    # New = 0.8 * 100 + 0.2 * 110 = 80 + 22 = 102.0
    # Wait, my implementation uses update_baseline manually called inside process_sample.
    # Let's check logic.
    
    manager.process_sample(user_id, {"prosodic": {"f0_mean": 110.0, "speech_rate": 4.0, "intensity": 60.0, "f0_std": 10.0}})
    
    profile = manager._get_profile(user_id)
    # Exact alpha verification might be tricky if formula changes, but check direction
    assert 100.0 < profile["f0_baseline"] < 110.0
    # With alpha=0.2 approx: 102.0
    # Actually alpha = 0.2 (hardcoded for <= 20 samples in my code)
    # Expected: 102.0
    assert abs(profile["f0_baseline"] - 102.0) < 0.1

def test_outlier_rejection(manager):
    user_id = "user_outlier"
    # Establish
    for _ in range(5):
        manager.process_sample(user_id, {"prosodic": {"f0_mean": 100.0, "speech_rate": 4.0, "intensity": 60.0, "f0_std": 10.0}})
        
    # Outlier sample: 200.0 (100% higher) -> Should be rejected
    manager.process_sample(user_id, {"prosodic": {"f0_mean": 200.0, "speech_rate": 4.0, "intensity": 60.0, "f0_std": 10.0}})
    
    profile = manager._get_profile(user_id)
    assert profile["f0_baseline"] == 100.0 # Should NOT change
