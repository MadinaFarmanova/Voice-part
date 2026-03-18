import librosa
print("librosa imported")
import numpy as np
print("numpy imported")
from Backend.services.respiratory_analyzer import RespiratoryAnalyzer
print("RespiratoryAnalyzer imported")

analyzer = RespiratoryAnalyzer()
print("Initialized")

try:
    print("Writing dummy audio")
    import soundfile as sf
    sf.write("debug_dummy.wav", np.zeros(16000), 16000)
    print("Running analyze_audio")
    res = analyzer.analyze_audio("debug_dummy.wav")
    print("Done:", res.get("primary_pattern"))
except Exception as e:
    print("Error:", e)
