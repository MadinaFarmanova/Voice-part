from tests.test_respiratory_analyzer import create_synthetic_respiratory_audio
from Backend.services.respiratory_analyzer import RespiratoryAnalyzer
import json

def debug():
    analyzer = RespiratoryAnalyzer(sr=16000)
    
    # 1. Asthma test
    audio_file = "asthma_debug.wav"
    create_synthetic_respiratory_audio(
        audio_file,
        duration=3.0,
        pauses=((0.8, 1.2), (2.0, 2.4)),
        add_wheeze=True
    )
    res_asthma = analyzer.analyze_audio(audio_file)
    print("ASTHMA RESULT:")
    print(json.dumps(res_asthma, indent=2))
    
    # 2. Labored test
    audio_file2 = "labored_debug.wav"
    pauses = ((0.4, 0.7), (1.1, 1.4), (2.0, 2.3))
    create_synthetic_respiratory_audio(audio_file2, duration=3.0, pauses=pauses)
    res_labored = analyzer.analyze_audio(audio_file2)
    print("\nLABORED RESULT:")
    print(json.dumps(res_labored, indent=2))

if __name__ == "__main__":
    debug()
