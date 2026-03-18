
import numpy as np
import soundfile as sf
import os
import parselmouth
from Backend.services.neuro_speech_analyzer import NeuroSpeechAnalyzer

def generate_variable_rate_speech(filename, variance_level="high"):
    """
    Generates a signal with bursts of sound and variable silences 
    to simulate high speech rate variability (ADHD/Stroke).
    """
    sr = 16000
    # Create a simple "voice" pulse train
    t_pulse = np.linspace(0, 0.2, int(0.2*sr))
    pulse = np.sin(2 * np.pi * 200 * t_pulse) * np.hanning(len(t_pulse))
    
    audio = np.array([])
    
    # Generate 10 segments with random spacing
    np.random.seed(42)
    for _ in range(10):
        audio = np.concatenate([audio, pulse])
        
        if variance_level == "high":
            # Random silence between 0.1s and 1.5s (high variance)
            silence_dur = np.random.uniform(0.1, 1.5)
        else:
            # Consistent silence 0.3s (low variance)
            silence_dur = 0.3
            
        silence = np.zeros(int(silence_dur * sr))
        audio = np.concatenate([audio, silence])
        
    # Ensure dir exists
    if not os.path.exists(os.path.dirname(filename)):
        os.makedirs(os.path.dirname(filename))
        
    sf.write(filename, audio, sr)
    return filename

def test_neuro_markers():
    print(">>> Initializing NeuroSpeechAnalyzer...")
    analyzer = NeuroSpeechAnalyzer()
    
    # 1. Test Rate Variability (ADHD / Stroke)
    print("\n[Test 1] Rate Variability (Simulating ADHD/Stroke)...")
    path_high_var = "temp_test/neuro_high_var.wav"
    generate_variable_rate_speech(path_high_var, variance_level="high")
    
    res_high = analyzer.analyze_audio(path_high_var)
    cv_high = res_high["metrics"].get("stroke_motor", {}).get("rate_cv", 0.0)
    print(f"   High Variance CV: {cv_high:.2f}")
    
    signals = [s["type"] for s in res_high["signals"]]
    if "motor_speech_pattern" in signals or "attention_pattern" in signals:
        print("   SUCCESS: Detected variable rate pattern (Stroke/ADHD).")
    else:
        print("   FAILURE: Did not detect variable rate pattern.", signals)

    # 2. Test Consistent Rate (Normal)
    print("\n[Test 2] Consistent Rate (Normal)...")
    path_low_var = "temp_test/neuro_low_var.wav"
    generate_variable_rate_speech(path_low_var, variance_level="low")
    
    res_low = analyzer.analyze_audio(path_low_var)
    cv_low = res_low["metrics"].get("stroke_motor", {}).get("rate_cv", 0.0)
    print(f"   Low Variance CV: {cv_low:.2f}")
    
    signals_low = [s["type"] for s in res_low["signals"]]
    if "motor_speech_pattern" not in signals_low and "attention_pattern" not in signals_low:
        print("   SUCCESS: Correctly ignored normal rate.")
    else:
        print("   FAILURE: False positive on normal rate.", signals_low)

if __name__ == "__main__":
    try:
        test_neuro_markers()
    except Exception as e:
        print(f"TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
