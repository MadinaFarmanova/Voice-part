
import numpy as np
import parselmouth
from parselmouth.praat import call
import soundfile as sf
import os

def test_parselmouth_direct():
    print("Testing Parselmouth...")
    
    # 1. Generate Synthetic Sine Wave (150Hz)
    sr = 16000
    duration = 1.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    y = 0.5 * np.sin(2 * np.pi * 150 * t)
    
    # Add tiny noise to avoid numerical issues
    y += np.random.normal(0, 0.0001, len(y))
    
    # Save temp
    temp_path = "temp_test/test_sine.wav"
    if not os.path.exists("temp_test"):
        os.makedirs("temp_test")
    sf.write(temp_path, y, sr)
    
    # 2. Extract with Parselmouth
    try:
        sound = parselmouth.Sound(temp_path)
        pitch = sound.to_pitch()
        
        # Jitter
        point_process = call(sound, "To PointProcess (periodic, cc)", 75.0, 600.0)
        jitter = call(point_process, "Get jitter (local)", 0.0, 0.0, 0.0001, 0.02, 1.3)
        print(f"Jitter: {jitter}")
        
        # Shimmer
        shimmer = call([sound, point_process], "Get shimmer (local)", 0.0, 0.0, 0.0001, 0.02, 1.3, 1.6)
        print(f"Shimmer: {shimmer}")
        
        # HNR
        harmonicity = sound.to_harmonicity()
        hnr = harmonicity.values[harmonicity.values != -200].mean()
        print(f"HNR: {hnr}")
        
        print("Parselmouth extraction successful.")
        
    except Exception as e:
        print(f"Parselmouth Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_parselmouth_direct()
