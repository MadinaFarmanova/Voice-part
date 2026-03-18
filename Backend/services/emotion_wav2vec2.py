import torch
import torchaudio
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

class EmotionDetector:
    """
    Emotion recognition using Hugging Face Transformers audio classification.
    This bypasses SpeechBrain's hyperparams.yaml loading (avoids k2 + class path issues).
    """
    def __init__(self, run_opts=None):
        self.model_id = "speechbrain/emotion-recognition-wav2vec2-IEMOCAP"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if run_opts and "device" in run_opts:
            self.device = run_opts["device"]

        self.extractor = None
        self.model = None
        self.is_ready = False

    def load_model(self):
        if self.is_ready:
            return

        print(f"Loading HF Emotion Model from {self.model_id} on {self.device}...")
        try:
            self.extractor = AutoFeatureExtractor.from_pretrained(self.model_id)
            self.model = AutoModelForAudioClassification.from_pretrained(self.model_id).to(self.device)
            self.model.eval()
            self.is_ready = True
            print("HF Emotion Model loaded successfully.")
        except Exception as e:
            print(f"Failed to load HF Emotion Model: {e}")
            self.model = None

    def predict(self, file_path: str):
        if not self.is_ready:
            self.load_model()

        if self.model is None:
            return self._fallback_predict("Model not loaded")

        try:
            wav, sr = torchaudio.load(file_path)

            # Convert to mono if needed
            if wav.shape[0] > 1:
                wav = wav.mean(dim=0, keepdim=True)

            # Resample to 16k if needed
            target_sr = 16000
            if sr != target_sr:
                wav = torchaudio.transforms.Resample(sr, target_sr)(wav)
                sr = target_sr

            # Convert to 1D numpy float array
            audio = wav.squeeze(0).cpu().numpy()

            inputs = self.extractor(audio, sampling_rate=sr, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                logits = self.model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)[0]

            pred_id = int(torch.argmax(probs).item())
            confidence = float(probs[pred_id].item())

            # id2label comes from the HF config
            label = self.model.config.id2label[pred_id].lower()

            # Also return all probs (nice for debugging)
            all_emotions = {
                self.model.config.id2label[i].lower(): float(probs[i].item())
                for i in range(probs.shape[0])
            }

            return {"emotion": label, "confidence": confidence, "all_emotions": all_emotions}

        except Exception as e:
            return self._fallback_predict(str(e))

    def _fallback_predict(self, err):
        return {"emotion": "neutral", "confidence": 0.0, "error": err}
