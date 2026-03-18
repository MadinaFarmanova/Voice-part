import os
import glob
import time
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from Backend.services.emotion_wav2vec2 import EmotionDetector

# RAVDESS: Emotion code -> label
RAVDESS_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

# Model supports these labels (per you)
MODEL_LABELS = {"angry", "happy", "sad", "neutral", "fearful", "disgusted", "calm"}

# Canonical label set we will score on (intersection after mapping)
# We'll map model "disgusted" -> dataset "disgust"
CANONICAL_LABELS = {"angry", "happy", "sad", "neutral", "fearful", "calm", "disgust"}

def normalize_model_label(label: str) -> str:
    """
    Normalize model output into canonical labels.
    Handles common variants and the key mismatch: disgusted -> disgust.
    """
    if label is None:
        return ""
    l = str(label).strip().lower()

    mapping = {
        # key mismatch
        "disgusted": "disgust",

        # common alternates (just in case)
        "anger": "angry",
        "joy": "happy",
        "sadness": "sad",
        "fear": "fearful",
        "surprise": "surprised",
    }
    return mapping.get(l, l)

def parse_true_label_from_ravdess_filename(filename: str) -> str:
    """
    Example: 03-01-05-01-02-02-12.wav
    Emotion code is parts[2] -> '05' -> angry
    """
    parts = filename.split("-")
    if len(parts) < 3:
        return "unknown"
    code = parts[2]
    return RAVDESS_MAP.get(code, "unknown")

def analyze_dataset(data_dir: str, output_csv: str, max_files: int | None = None):
    print("--- Emotion Model Validation (RAVDESS) ---")

    # 1) Load model
    detector = EmotionDetector()
    detector.load_model()

    if getattr(detector, "model", None) is None:
        print("CRITICAL: Model failed to load (detector.model is None).")
        return 1

    # 2) Scan WAVs
    files = sorted(glob.glob(os.path.join(data_dir, "**/*.wav"), recursive=True))
    if not files:
        print(f"No .wav files found under: {data_dir}")
        return 1

    if max_files is not None:
        files = files[:max_files]
        print(f"Limiting to {len(files)} files")

    print(f"Found {len(files)} wav files. Running predictions...")

    rows = []
    latencies = []

    start_all = time.time()

    for i, fpath in enumerate(files):
        filename = os.path.basename(fpath)

        true_label = parse_true_label_from_ravdess_filename(filename)

        t0 = time.time()
        try:
            pred_res = detector.predict(fpath)
            error_msg = pred_res.get("error", "")
        except Exception as e:
            pred_res = {}
            error_msg = str(e)

        latency_ms = (time.time() - t0) * 1000.0
        latencies.append(latency_ms)

        pred_raw = pred_res.get("emotion", "")
        pred_norm = normalize_model_label(pred_raw)
        conf_raw = pred_res.get("confidence", 0.0)

        try:
            confidence = float(conf_raw) if conf_raw is not None else 0.0
        except Exception:
            confidence = 0.0

        # Determine if this sample is scorable
        # We score only labels that exist in our canonical set AND are supported by the model.
        # "surprised" is not supported by your model list, so it's excluded from scoring.
        scorable = (true_label in CANONICAL_LABELS) and (pred_norm in CANONICAL_LABELS)

        # Match only meaningful if scorable
        match = bool(scorable and (true_label == pred_norm))

        rows.append({
            "filename": filename,
            "filepath": fpath,
            "true_emotion": true_label,
            "predicted_emotion_raw": str(pred_raw),
            "predicted_emotion": pred_norm,
            "confidence": confidence,
            "latency_ms": latency_ms,
            "scorable": scorable,
            "match": match,
            "error": error_msg,
        })

        if (i + 1) % 25 == 0:
            print(f"Processed {i+1}/{len(files)}")

    total_time = time.time() - start_all
    print(f"\nCompleted in {total_time:.2f}s")

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"Saved detailed CSV to: {output_csv}")

    # 3) Compute metrics on scorable samples only
    df_scored = df[df["scorable"] == True].copy()

    if len(df_scored) == 0:
        print("No scorable samples found. Check mapping or model outputs.")
        return 1

    y_true = df_scored["true_emotion"].tolist()
    y_pred = df_scored["predicted_emotion"].tolist()

    acc = accuracy_score(y_true, y_pred)
    avg_latency = float(np.mean(latencies)) if latencies else 0.0

    print("\n--- RESULTS (Scorable labels only) ---")
    print(f"Scored samples: {len(df_scored)} / {len(df)} total")
    print(f"Average latency: {avg_latency:.2f} ms")
    print(f"Accuracy: {acc*100:.2f}%")

    labels = sorted(CANONICAL_LABELS)  # stable order

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, labels=labels, zero_division=0))

    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    print(cm_df)

    # Helpful: show how many "surprised" were excluded
    excluded_surprised = int((df["true_emotion"] == "surprised").sum())
    if excluded_surprised:
        print(f"\nNote: Excluded {excluded_surprised} 'surprised' samples from scoring (model doesn't support it).")

    return 0

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate EmotionDetector on RAVDESS with correct label mapping")
    parser.add_argument("data_dir", help="Path to RAVDESS dataset (Audio_Speech_Actors_01-24)")
    parser.add_argument("--output", default="emotion_test_results.csv", help="CSV output filename")
    parser.add_argument("--max-files", type=int, default=None, help="Limit number of wav files for faster runs")
    args = parser.parse_args()

    raise SystemExit(analyze_dataset(args.data_dir, args.output, args.max_files))
