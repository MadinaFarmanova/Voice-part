import os
import sys

# Set environment variable to disable ML emotions for the test
# CRITICAL: This MUST be set before importing any Backend components!
os.environ["USE_ML_EMOTION"] = "false"

import time
import uuid
import numpy as np
import soundfile as sf
import tempfile
from fastapi.testclient import TestClient

# Ensure we can import from Backend
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from Backend.main import app

client = TestClient(app)

def create_test_audio(duration=1.0, sr=16000):
    tmp_dir = tempfile.gettempdir()
    file_path = os.path.join(tmp_dir, f"test_bench_{uuid.uuid4()}.wav")
    t = np.linspace(0, duration, int(sr * duration), False)
    y = 0.5 * np.sin(2 * np.pi * 440 * t)  # 440Hz A tone
    sf.write(file_path, y, sr)
    return file_path

def run_benchmark(iterations=5):
    print(f"--- Starting API Performance Benchmark ({iterations} iterations) ---")
    print(f"ML Emotions: DISABLED (USE_ML_EMOTION=false)")
    
    audio_path = create_test_audio()
    # Use a real user_id that exists in your 'users' table to avoid foreign key errors
    user_id = "7da1174c-25ea-4d69-93a1-0178addc2f9a" 
    
    # Warmup pass (Numba/Library initialization)
    print("Running warmup pass...")
    with open(audio_path, "rb") as f:
        _ = client.post(
            "/api/interaction/",
            files={"audio_file": ("test.wav", f, "audio/wav")},
            data={"user_id": user_id}
        )
    
    latencies = []
    
    for i in range(iterations):
        with open(audio_path, "rb") as f:
            start_time = time.perf_counter()
            response = client.post(
                "/api/interaction/",
                files={"audio_file": ("test.wav", f, "audio/wav")},
                data={"user_id": user_id}
            )
            end_time = time.perf_counter()
            
            latency_ms = (end_time - start_time) * 1000
            if response.status_code == 200:
                latencies.append(latency_ms)
                print(f"Iteration {i+1}: {latency_ms:.2f} ms")
                if i == 0:
                     import json
                     print("\n--- Sample Response (Iteration 1) ---")
                     print(json.dumps(response.json(), indent=2))
                     print("--------------------------------------\n")
            else:
                print(f"Iteration {i+1}: FAILED (Status {response.status_code})")
                print(response.json())

    if latencies:
        avg_latency = sum(latencies) / len(latencies)
        print(f"\n--- Results ---")
        print(f"Average Latency: {avg_latency:.2f} ms")
        print(f"Min Latency: {min(latencies):.2f} ms")
        print(f"Max Latency: {max(latencies):.2f} ms")
    
    # Cleanup
    if os.path.exists(audio_path):
        os.remove(audio_path)

if __name__ == "__main__":
    run_benchmark(iterations=5)
