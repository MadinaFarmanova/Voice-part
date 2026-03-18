
import numpy as np
import soundfile as sf
import os
import json
from app.main import extract_features

def generate_synthetic_audio(filename, duration=3.0, sr=16000):
    """
    Generates a synthetic audio signal with FM modulation (vibrato) and AM modulation (tremolo)
    to test pitch and intensity features.
    """
    t = np.linspace(0, duration, int(sr * duration))
    
    # Carrier frequency (Average Pitch) around 145 Hz
    f0 = 145.0
    
    # Modulator for vibrato (Pitch variability)
    # 5 Hz vibrato rate, +/- 5 Hz depth
    vibrato = 5.0 * np.sin(2 * np.pi * 5.0 * t)
    
    # Instantaneous frequency
    freq = f0 + vibrato
    
    # Phase integration
    phase = 2 * np.pi * np.cumsum(freq) / sr
    
    # Modulator for tremolo (Intensity variability)
    # 2 Hz tremolo rate
    tremolo = 1.0 + 0.2 * np.sin(2 * np.pi * 2.0 * t)
    
    # Signal generation
    signal = tremolo * 0.5 * np.sin(phase)
    
    # Add some noise for Spectral/HNR features
    noise = 0.005 * np.random.randn(len(t))
    
    signal = signal + noise
    
    # Normalize to avoid clipping
    signal = signal / np.max(np.abs(signal)) * 0.9
    
    sf.write(filename, signal, sr)
    print(f"Generated synthetic audio: {filename}")
    return filename

def main():
    test_file = "synthetic_test_audio.wav"
    
    try:
        generate_synthetic_audio(test_file)
        
        print("\n--- Extracting Features ---")
        features = extract_features(test_file)
        
        print(json.dumps(features, indent=2))
        
        # Basic validation
        if "error" in features:
            print("\n[FAIL] Extraction returned error.")
        else:
            print("\n[PASS] Feature extraction completed.")
            
            # Check for non-zero or specific values expected from synthetic signal
            f0_mean = features["prosodic"]["f0_mean"]
            print(f"Predicted F0 Mean: {f0_mean:.2f} Hz (Expected ~145 Hz)")
            
    except Exception as e:
        print(f"\n[FAIL] Verification script failed: {e}")
    finally:
        # Cleanup
        if os.path.exists(test_file):
            os.remove(test_file)
            print(f"\nRemoved test file: {test_file}")

if __name__ == "__main__":
    main()
