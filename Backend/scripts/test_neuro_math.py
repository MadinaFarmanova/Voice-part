import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.neuro_speech_analyzer import NeuroSpeechAnalyzer

def test_neuro_math():
    print("\n--- Testing Neuro Speech Math Pipeline ---")

    # In a real scenario, you'd use a real audio file path here. 
    # Since we are just testing the structure, we'll need an audio file.
    # Let's see if there is any sample audio in the project we can use.

    print("To test the neuro math, we need an audio file.")
    print("Please provide the path to a sample .wav file:")
    print("For example: `tests/sample_data/sample.wav`")
    
    # We will try a dummy one if none exists just to see if it loads
    audio_path = input("Enter path to audio file (or press enter to skip): ").strip()
    
    transcript = "This is a test transcript with some, um, filled pauses to see if the dementia marker, er, picks them up. And also checking if the TTR works properly."

    if not audio_path:
        print("Skipping audio analysis since no file was provided.")
        return

    analyzer = NeuroSpeechAnalyzer()
    
    print(f"\nAnalyzing {audio_path}...")
    print(f"Transcript: {transcript}\n")
    
    results = analyzer.analyze_audio(audio_path, transcript=transcript)
    
    import json
    print(json.dumps(results, indent=2))
    
if __name__ == "__main__":
    test_neuro_math()
