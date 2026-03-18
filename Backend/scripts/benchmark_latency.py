import time
import sys
import os
import numpy as np

# Add backend directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from services.audio_features_extractor import AudioFeaturesExtractor

def benchmark_extractor():
    print("Initializing extractor...")
    extractor = AudioFeaturesExtractor(sr=16000)
    
    # Generate 3 seconds of dummy audio (16kHz sine wave as a proxy for speech)
    duration = 3.0
    sr = 16000
    t = np.linspace(0, duration, int(sr * duration), False)
    y = 0.5 * np.sin(2 * np.pi * 200 * t) # 200 Hz tone
    
    print(f"Testing extraction on {duration}s of audio...")
    
    # WARMUP PASS: Librosa uses Numba for JIT compilation, which takes ~1 second the first time it runs!
    print("Running warmup pass to compile Numba JIT (Ignored in timing)...")
    _ = extractor._compute_f0(y)
    _ = extractor.extract_prosodic_features(y)
    _ = extractor.extract_spectral_features(y)
    _ = extractor.extract_voice_quality_metrics(y)
    print("Warmup complete. Measuring true latency now...\n")
    
    # Measure F0 / Prosodic
    start_time = time.time()
    f0, time_axis = extractor._compute_f0(y)
    prosodic = extractor.extract_prosodic_features(y, f0=f0, time_axis=time_axis)
    prosodic_time = time.time() - start_time
    print(f"Prosodic extraction: {prosodic_time * 1000:.2f} ms")
    
    # Measure Spectral
    start_time = time.time()
    spectral = extractor.extract_spectral_features(y)
    spectral_time = time.time() - start_time
    print(f"Spectral extraction: {spectral_time * 1000:.2f} ms")
    
    # Measure Voice Quality (Praat)
    start_time = time.time()
    vq = extractor.extract_voice_quality_metrics(y)
    vq_time = time.time() - start_time
    print(f"Voice Quality extraction: {vq_time * 1000:.2f} ms")
    
    total_time = prosodic_time + spectral_time + vq_time
    print(f"Total Extraction Time: {total_time * 1000:.2f} ms")

if __name__ == "__main__":
    benchmark_extractor()
