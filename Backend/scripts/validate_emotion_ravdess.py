
import os
import glob
import numpy as np
import argparse
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from Backend.services.emotion_wav2vec2 import EmotionDetector

# RAVDESS Filename Convention:
# Modality (01 = full-AV, 02 = video-only, 03 = audio-only).
# Vocal channel (01 = speech, 02 = song).
# Emotion (01 = neutral, 02 = calm, 03 = happy, 04 = sad, 05 = angry, 06 = fearful, 07 = disgust, 08 = surprised).
# Intensity (01 = normal, 02 = strong).
# Statement (01 = "Kids are talking by the door", 02 = "Dogs are sitting by the door").
# Repetition (01 = 1st repetition, 02 = 2nd repetition).
# Actor (01 to 24. Odd numbered actors are male, even numbered actors are female).

EMOTION_MAP = {
    "01": "neutral",
    "02": "calm", # often mapped to neutral or distinct
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

# Wav2Vec2 Emotion often handles: neutral, happy, sad, angry, fearful, disgust, surprised, (sometimes calm)
# We might need to map "calm" to "neutral" if the model doesn't support it, 
# but SpeechBrain's emotion model usually supports: happy, neutral, sad, anger, fear, disgust, surp
# Let's assume direct mapping.

def evaluate_ravdess(data_dir, num_samples=None):
    print(f"Loading Emotion Model...")
    detector = EmotionDetector()
    detector.load_model()
    
    if not detector.model:
        print("Model failed to load. Aborting.")
        return

    print(f"Scanning {data_dir} for RAVDESS files...")
    # RAVDESS structure often Actor_01/*.wav or just *.wav
    files = glob.glob(os.path.join(data_dir, "**/*.wav"), recursive=True)
    
    if num_samples:
        import random
        random.shuffle(files)
        files = files[:num_samples]
        
    print(f"Found {len(files)} files. Starting evaluation...")
    
    y_true = []
    y_pred = []
    latencies = []
    
    import time
    
    for i, fpath in enumerate(files):
        filename = os.path.basename(fpath)
        parts = filename.split("-")
        if len(parts) < 3:
            continue
            
        emotion_code = parts[2]
        true_emotion = EMOTION_MAP.get(emotion_code, "unknown")
        
        if true_emotion == "unknown":
            continue
            
        start = time.time()
        res = detector.predict(fpath)
        end = time.time()
        latencies.append((end - start) * 1000)
        
        pred_emotion = res["emotion"].lower()
        
        # Simple mapping normalization if needed
        if pred_emotion == "joy": pred_emotion = "happy"
        if pred_emotion == "anger": pred_emotion = "angry"
        if pred_emotion == "fear": pred_emotion = "fearful"
        if pred_emotion == "sadness": pred_emotion = "sad"
        
        y_true.append(true_emotion)
        y_pred.append(pred_emotion)
        
        if (i+1) % 10 == 0:
            print(f"Processed {i+1}/{len(files)}...")

    print("\n--- Evaluation Results ---")
    print(f"Average Latency: {np.mean(latencies):.2f} ms")
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate Emotion Model on RAVDESS")
    parser.add_argument("data_dir", help="Path to RAVDESS dataset directory")
    parser.add_argument("--samples", type=int, default=100, help="Number of samples to test")
    
    args = parser.parse_args()
    evaluate_ravdess(args.data_dir, args.samples)
