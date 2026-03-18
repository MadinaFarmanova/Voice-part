import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from tests.test_respiratory_analyzer import *
from Backend.services.respiratory_analyzer import RespiratoryAnalyzer

if __name__ == "__main__":
    analyzer = RespiratoryAnalyzer(sr=16000)
    
    import tempfile
    from pathlib import Path

    temp_dir = tempfile.mkdtemp()
    tmp_path = Path(temp_dir)
    
    print("Testing normal breathing...")
    try:
        audio_file = tmp_path / "normal_speech.wav"
        pauses = ((2.0, 2.6), (4.0, 4.6))
        create_synthetic_respiratory_audio(str(audio_file), duration=6.0, pauses=pauses)
        results = analyzer.analyze_audio(str(audio_file))
        
        print("\n=== METRICS ===")
        for k, v in results["metrics"].items():
            print(f"{k}: {v}")
            
        print(f"\nPRIMARY PATTERN: {results['primary_pattern']}")
        print(f"HAS RESP SIGNALS: {results['has_respiratory_signals']}")
    except Exception as e:
        print(f"  [ERROR] {e}")

