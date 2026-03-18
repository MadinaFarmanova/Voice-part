
import pytest
from Backend.services.health_signals_detector import HealthSignalsDetector

@pytest.fixture
def detector():
    return HealthSignalsDetector()

@pytest.fixture
def baseline_features():
    return {
        "f0_mean": 140.0,
        "f0_std": 20.0,
        "speech_rate": 4.0,
        "intensity": 60.0, # Approximate linear dB value
        "jitter": 0.01,
        "shimmer": 0.05,
        "hnr": 20.0
    }

def test_detect_stress_high(detector, baseline_features):
    # Simulate high stress: Pitch +15%, Rate +30%, Variability +30%
    current = {
        "f0_deviation": 0.15, # Pitch +15%
        "f0_std_deviation": 0.30,   # Variability +30%
        "rate_deviation": 0.30, # Rate +30%
        "intensity_deviation": 0.08
    }
    
    result = detector.detect_stress_signals(current)
    
    assert result["signal_type"] == "stress"
    assert result["confidence_score"] >= 0.6 # Expect at least 0.6 score from 3 indicators
    assert "Pitch" in result["explanation"]
    assert "Speech rate" in result["explanation"]
    assert "stress" in result["signal_type"]

def test_detect_no_stress(detector, baseline_features):
    # Simulate normal
    current = {
        "f0_deviation": 0.01, # Slight change, under threshold
        "f0_std_deviation": 0.0,
        "rate_deviation": 0.0,
        "intensity_deviation": 0.0
    }
    
    result = detector.detect_stress_signals(current)
    assert result["confidence_score"] == 0.0

def test_detect_anxiety(detector, baseline_features):
    # Anxiety: High variability, Voice breaks (HNR drop, Shimmer increase)
    current = {
        "f0_std": 40.0, # Double standard deviation (High variability)
        "jitter": 0.03, # 3x baseline
        "hnr": 10.0 # Drop by 10
    }
    
    result = detector.detect_anxiety_patterns(current)
    
    # Check if anxiety detected
    assert result["signal_type"] == "anxiety"
    assert result["confidence_score"] > 0.0
    assert "variability" in result["explanation"]

def test_detect_fatigue(detector, baseline_features):
    # Fatigue: Low energy (-25%), Monotone (std < 50%), Slow rate (-20%)
    current = {
        "intensity_deviation": -0.33, # Drop from 60 to 40 is ~33% drop linearly? Or arithmetic diff?
        # Logic: (40-60)/60 = -0.33 (-33%) -> Triggers > -20%
        "f0_std_deviation": -0.6, # < 10.0 (50% of 20) -> using -0.6 to get to 8.0/20.0
        "rate_deviation": -0.25 # < 3.2 (20% drop) -> using -0.25
    }
    
    result = detector.detect_fatigue_patterns(current)
    
    assert result["signal_type"] == "fatigue"
    assert result["confidence_score"] >= 0.5
    assert "Energy" in result["explanation"]
    assert "monotone" in result["explanation"].lower()

def test_detect_sleep_deprivation(detector, baseline_features):
    # Sleep Deprivation: Fatigue + History
    # Trigger fatigue
    current = {
        "intensity_deviation": -0.33, 
        "f0_std_deviation": -0.6,
        "rate_deviation": -0.25
    }
    
    # Mock history with fatigue
    history = [
        {"timestamp": "t1", "fatigue_score": 0.5},
        {"timestamp": "t2", "fatigue_score": 0.4},
        {"timestamp": "t3", "fatigue_score": 0.6}
    ]
    
    result = detector.detect_sleep_deprivation(current, history=history)
    
    assert result["signal_type"] == "sleep_deprivation"
    assert "Consistent fatigue" in result["explanation"]
    assert result["confidence_score"] > 0.4

def test_detect_mood_trends(detector):
    # Trend Analysis
    prev_week = {"f0_mean": 140.0, "intensity": 60.0, "speech_rate": 4.0}
    curr_week = {"f0_mean": 155.0, "intensity": 68.0, "speech_rate": 4.5}
    

    result = detector.detect_mood_trends(curr_week, prev_week)
    
    assert "Increasing" in result["trends"]["pitch"]
    assert "Increasing" in result["trends"]["energy"]

def test_false_positive_rate_normal_speech(detector, baseline_features):
    """
    Ensure the stress detector does not trigger too often on normal speech.
    We simulate 100 samples with small natural variation (+/- 5%).
    False positive rate must stay below 15%.
    """
    import numpy as np

    rng = np.random.default_rng(42)

    false_positives = 0
    n_samples = 100

    for _ in range(n_samples):
        # Start from baseline and vary only stress-relevant features slightly
        current = {
            "f0_deviation": rng.uniform(-0.05, 0.05),
            "rate_deviation": rng.uniform(-0.05, 0.05),
            "f0_std_deviation": rng.uniform(-0.05, 0.05),
            "intensity_deviation": rng.uniform(-0.05, 0.05)
        }

        result = detector.detect_stress_signals(current)

        # Count as false positive if detector reports any confidence
        if result.get("confidence_score", 0.0) > 0.0:
            false_positives += 1

    fp_rate = false_positives / n_samples
    print(f"False Positive Rate: {fp_rate*100:.1f}%")

    assert fp_rate < 0.15, f"False positive rate too high: {fp_rate:.2f}"

def test_synthetic_scenarios_comprehensive(detector, baseline_features):
    """
    Cover specific user-requested synthetic scenarios:
    1. High pitch + fast rate -> triggers stress
    2. Low energy + monotone -> triggers fatigue
    3. Normal speech -> no signals
    """
    # 1. High pitch + fast rate
    stress_input = {
        "f0_deviation": 0.25, # +25%
        "rate_deviation": 0.40 # +40%
    }
    
    stress_res = detector.detect_stress_signals(stress_input)
    assert stress_res["signal_type"] == "stress"
    assert 0.0 <= stress_res["confidence_score"] <= 1.0
    assert "pitch" in stress_res["explanation"].lower() or "rate" in stress_res["explanation"].lower()
    
    # 2. Low energy + monotone
    fatigue_input = {
        "intensity_deviation": -0.40, # -40%
        "f0_std_deviation": -0.75 # -75% (Monotone)
    }
    
    fatigue_res = detector.detect_fatigue_patterns(fatigue_input)
    assert fatigue_res["signal_type"] == "fatigue"
    assert 0.0 <= fatigue_res["confidence_score"] <= 1.0
    assert "energy" in fatigue_res["explanation"].lower()
    
    # 3. Normal speech
    normal_input = {
        "f0_deviation": 0.01,
        "rate_deviation": 0.02,
        "intensity_deviation": -0.01,
        "f0_std_deviation": 0.01
    }
    normal_stress = detector.detect_stress_signals(normal_input)
    normal_fatigue = detector.detect_fatigue_patterns(normal_input)
    
    assert normal_stress["confidence_score"] == 0.0
    assert normal_fatigue["confidence_score"] == 0.0
