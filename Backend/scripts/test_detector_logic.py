import sys
import os
import pprint

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from services.health_signals_detector import HealthSignalsDetector

def test_detector():
    detector = HealthSignalsDetector()
    
    print("\n" + "="*50)
    print("                 STRESS DETECTION")
    print("="*50)
    
    # NORMAL: Small deviations
    normal_devs = {
        "f0_deviation": 0.05,
        "rate_deviation": -0.05,
        "f0_std_deviation": 0.05,
        "hnr_diff": 1.0,
        "jitter_deviation": 0.1,
        "intensity_deviation": -0.05
    }
    result = detector.detect_stress_signals(normal_devs)
    print("\n[SCENARIO 1] Normal Voice (Small variations)")
    pprint.pprint(result)
    
    # ELEVATED STRESS: High pitch, fast speech, higher pitch variability
    stress_devs = {
        "f0_deviation": 0.15,         # +15% pitch 
        "rate_deviation": 0.25,       # +25% speech rate
        "f0_std_deviation": 0.25      # +25% variability
    }
    result = detector.detect_stress_signals(stress_devs)
    print("\n[SCENARIO 2] Elevated Stress (High, fast pitch)")
    pprint.pprint(result)


    print("\n" + "="*50)
    print("                ANXIETY DETECTION")
    print("="*50)
    
    result = detector.detect_anxiety_patterns(normal_devs)
    print("\n[SCENARIO 1] Normal Voice")
    pprint.pprint(result)
    
    # ELEVATED ANXIETY: High pitch variability (ratio > 1.5 translates to std_dev > 0.5), breathy voice cracks (hnr_diff > 5)
    anxiety_devs = {
        "f0_std_deviation": 0.6,      # Huge pitch jumps
        "hnr_diff": 6.0,              # Voice cracks/breathiness
        "jitter_deviation": 0.6       # Shakiness
    }
    result = detector.detect_anxiety_patterns(anxiety_devs)
    print("\n[SCENARIO 2] Elevated Anxiety (Shaky, cracking voice)")
    pprint.pprint(result)


    print("\n" + "="*50)
    print("                FATIGUE DETECTION")
    print("="*50)
    
    result = detector.detect_fatigue_patterns(normal_devs)
    print("\n[SCENARIO 1] Normal Voice")
    pprint.pprint(result)
    
    # ELEVATED FATIGUE: Low energy (-25%), Monotone (f0_std_drop < 0.5 -> -0.6 deviation), Slow speech (-20%)
    fatigue_devs = {
        "intensity_deviation": -0.25, # Quieter
        "f0_std_deviation": -0.60,    # Flat / Monotone
        "rate_deviation": -0.20,      # Slower speech
        "hnr_diff": 4.0               # Breathier
    }
    result = detector.detect_fatigue_patterns(fatigue_devs)
    print("\n[SCENARIO 2] Elevated Fatigue (Quiet, slow, monotone)")
    pprint.pprint(result)


    print("\n" + "="*50)
    print("            SLEEP DEPRIVATION DETECTION")
    print("="*50)
    
    result = detector.detect_sleep_deprivation(normal_devs)
    print("\n[SCENARIO 1] Normal Voice")
    pprint.pprint(result)
    
    # ELEVATED SLEEP DEPRIVATION: Uses the same fatigue deviations, but looks for clarity drop (hnr_diff > 4)
    sleep_devs = fatigue_devs.copy()
    sleep_devs["hnr_diff"] = 5.0      # Significant speech clarity drop
    result = detector.detect_sleep_deprivation(sleep_devs)
    print("\n[SCENARIO 2] Elevated Sleep Deprivation (Fatigue + Reduced Clarity)")
    pprint.pprint(result)


if __name__ == "__main__":
    test_detector()
