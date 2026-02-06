import os
import re
import json
import datetime
import collections
from pathlib import Path
import ctypes
from ctypes import c_void_p, c_float, c_int, c_short, POINTER, byref

import numpy as np
import requests
import pyaudio
import pvorca
from scipy.signal import resample_poly

import torch
from transformers import AutoConfig, AutoFeatureExtractor, AutoModelForAudioClassification

from dotenv import load_dotenv
from ten_vad import TenVad
from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess


# =========================================================
# RNNoise wrapper (Windows DLL)  (Noise Suppression only)
# =========================================================
class RNNoiseSuppressor:
    """
    RNNoise expects:
      - 48kHz mono
      - 10ms frames = 480 samples
      - float samples (-1..1)
    """

    RNNOISE_SR = 48000
    FRAME = 480  # 10ms @ 48kHz

    def __init__(self, dll_path: str):
        self.lib = ctypes.CDLL(dll_path)

        self.lib.rnnoise_create.restype = c_void_p
        self.lib.rnnoise_create.argtypes = []

        self.lib.rnnoise_destroy.restype = None
        self.lib.rnnoise_destroy.argtypes = [c_void_p]

        self.lib.rnnoise_process_frame.restype = c_float
        self.lib.rnnoise_process_frame.argtypes = [c_void_p, POINTER(c_float), POINTER(c_float)]

        self.state = self.lib.rnnoise_create()
        if not self.state:
            raise RuntimeError("rnnoise_create() failed")

        self._in_buf = (c_float * self.FRAME)()
        self._out_buf = (c_float * self.FRAME)()

    def close(self):
        if self.state:
            self.lib.rnnoise_destroy(self.state)
            self.state = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    @staticmethod
    def _i16_to_f32(x: np.ndarray) -> np.ndarray:
        return x.astype(np.float32) / 32768.0

    @staticmethod
    def _f32_to_i16(x: np.ndarray) -> np.ndarray:
        x = np.clip(x, -1.0, 1.0)
        return (x * 32767.0).astype(np.int16)

    def suppress(self, pcm16: np.ndarray, in_sr: int) -> np.ndarray:
        """Denoise PCM16 at in_sr, return PCM16 at in_sr."""
        if pcm16.size == 0:
            return pcm16

        x = self._i16_to_f32(pcm16)

        # resample to 48kHz for RNNoise
        if in_sr != self.RNNOISE_SR:
            x48 = resample_poly(x, self.RNNOISE_SR, in_sr).astype(np.float32)
        else:
            x48 = x

        # pad to multiple of 480 samples
        n = x48.shape[0]
        pad = (-n) % self.FRAME
        if pad:
            x48 = np.pad(x48, (0, pad), mode="constant")

        y48 = np.empty_like(x48, dtype=np.float32)

        # process frame-by-frame
        for i in range(0, x48.shape[0], self.FRAME):
            frame = x48[i : i + self.FRAME]
            for j in range(self.FRAME):
                self._in_buf[j] = float(frame[j])

            self.lib.rnnoise_process_frame(self.state, self._out_buf, self._in_buf)

            for j in range(self.FRAME):
                y48[i + j] = float(self._out_buf[j])

        # remove padding
        if pad:
            y48 = y48[:-pad]

        # resample back to original rate
        if in_sr != self.RNNOISE_SR:
            y = resample_poly(y48, in_sr, self.RNNOISE_SR).astype(np.float32)
        else:
            y = y48

        return self._f32_to_i16(y)


# =========================================================
# SpeexDSP Echo Canceller (AEC) + optional residual NS
# Requires libspeexdsp.dll next to this file
# =========================================================
class SpeexEchoCanceller:
    """
    SpeexDSP AEC works on fixed frames.
    At 16kHz, 10ms frame = 160 samples.
    It needs:
      - mic frame (near-end) int16
      - speaker reference frame (far-end) int16 (what YOU played)
    Output:
      - echo-reduced mic frame int16
    """

    # From speex_preprocess.h
    SPEEX_PREPROCESS_SET_DENOISE = 0
    SPEEX_PREPROCESS_SET_AGC = 2
    SPEEX_PREPROCESS_SET_ECHO_STATE = 24
    SPEEX_PREPROCESS_SET_NOISE_SUPPRESS = 15

    def __init__(self, dll_path: str, sample_rate: int = 16000, frame_ms: int = 10, filter_ms: int = 200, enable_ns: bool = True):
        self.sample_rate = int(sample_rate)
        self.frame_size = int(self.sample_rate * frame_ms / 1000)   # 160 @ 16kHz
        self.filter_len = int(self.sample_rate * filter_ms / 1000)  # 3200 @ 16kHz for 200ms
        self.enable_ns = bool(enable_ns)

        self.lib = ctypes.CDLL(dll_path)

        # Echo state
        self.lib.speex_echo_state_init.restype = c_void_p
        self.lib.speex_echo_state_init.argtypes = [c_int, c_int]

        self.lib.speex_echo_state_destroy.restype = None
        self.lib.speex_echo_state_destroy.argtypes = [c_void_p]

        self.lib.speex_echo_cancellation.restype = None
        self.lib.speex_echo_cancellation.argtypes = [
            c_void_p,
            POINTER(c_short),  # rec
            POINTER(c_short),  # play
            POINTER(c_short),  # out
        ]

        # Preprocess (residual cleanup)
        self.lib.speex_preprocess_state_init.restype = c_void_p
        self.lib.speex_preprocess_state_init.argtypes = [c_int, c_int]

        self.lib.speex_preprocess_state_destroy.restype = None
        self.lib.speex_preprocess_state_destroy.argtypes = [c_void_p]

        self.lib.speex_preprocess_ctl.restype = c_int
        self.lib.speex_preprocess_ctl.argtypes = [c_void_p, c_int, c_void_p]

        self.lib.speex_preprocess_run.restype = c_int
        self.lib.speex_preprocess_run.argtypes = [c_void_p, POINTER(c_short)]

        self.echo_state = self.lib.speex_echo_state_init(self.frame_size, self.filter_len)
        if not self.echo_state:
            raise RuntimeError("speex_echo_state_init failed")

        self.pre_state = self.lib.speex_preprocess_state_init(self.frame_size, self.sample_rate)
        if not self.pre_state:
            raise RuntimeError("speex_preprocess_state_init failed")

        # Attach echo state to preprocessor
        self.lib.speex_preprocess_ctl(self.pre_state, self.SPEEX_PREPROCESS_SET_ECHO_STATE, c_void_p(self.echo_state))

        # Disable AGC by default (can pump / distort)
        agc = c_int(0)
        self.lib.speex_preprocess_ctl(self.pre_state, self.SPEEX_PREPROCESS_SET_AGC, byref(agc))

        if self.enable_ns:
            denoise = c_int(1)
            self.lib.speex_preprocess_ctl(self.pre_state, self.SPEEX_PREPROCESS_SET_DENOISE, byref(denoise))
            # Mild NS: -15..-30 (more negative = stronger)
            ns_db = c_int(-20)
            self.lib.speex_preprocess_ctl(self.pre_state, self.SPEEX_PREPROCESS_SET_NOISE_SUPPRESS, byref(ns_db))

        self._zero = np.zeros(self.frame_size, dtype=np.int16)

    def close(self):
        if getattr(self, "pre_state", None):
            self.lib.speex_preprocess_state_destroy(self.pre_state)
            self.pre_state = None
        if getattr(self, "echo_state", None):
            self.lib.speex_echo_state_destroy(self.echo_state)
            self.echo_state = None

    def process_frame(self, mic_i16: np.ndarray, spk_i16: np.ndarray | None) -> np.ndarray:
        if mic_i16.size != self.frame_size:
            raise ValueError(f"mic frame must be {self.frame_size} samples")
        if spk_i16 is None or spk_i16.size != self.frame_size:
            spk_i16 = self._zero

        mic = np.ascontiguousarray(mic_i16, dtype=np.int16)
        spk = np.ascontiguousarray(spk_i16, dtype=np.int16)
        out = np.empty(self.frame_size, dtype=np.int16)

        self.lib.speex_echo_cancellation(
            self.echo_state,
            mic.ctypes.data_as(POINTER(c_short)),
            spk.ctypes.data_as(POINTER(c_short)),
            out.ctypes.data_as(POINTER(c_short)),
        )

        # residual cleanup / NS
        self.lib.speex_preprocess_run(self.pre_state, out.ctypes.data_as(POINTER(c_short)))
        return out


# =========================================================
# Helpers
# =========================================================
def normalize_text_for_cmd(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def is_punct_or_empty(text: str) -> bool:
    t = (text or "").strip()
    return not any(ch.isalnum() for ch in t)


# =========================================================
# Main
# =========================================================
class RasaVoiceAssistant:
    def __init__(self):
        load_dotenv()

        # ---- config ----
        self.sample_rate = 16000
        self.device_index = 1

        # ---- logging ----
        self.log_dir = Path(r"C:\CS\MIS\hangout\rasa_project\conversation_logs")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = None

        # ---- clients/resources ----
        self.http = requests.Session()
        self.p = pyaudio.PyAudio()

        # ---- models ----
        self.ten_vad = TenVad(256, 0.5)

        # SenseVoice: STT + language + event_type ONLY
        self.sensevoice_model = AutoModel(
            model="iic/SenseVoiceSmall",
            trust_remote_code=True,
            disable_update=True,
            disable_pbar=True,
            device="cpu",
        )

        # ---- transcript ----
        self.full_transcript = [{"role": "system", "content": "Voice assistant started."}]
        self.empty_like_count = 0

        # -------------------------------
        # SpeexDSP AEC init
        # -------------------------------
        self.use_speex_aec = True
        self.aec: SpeexEchoCanceller | None = None

        # Speaker reference buffer (int16 samples). Needs enough history for echo tail.
        # 2 seconds is safe; you can reduce later.
        self._spk_ref = collections.deque(maxlen=self.sample_rate * 2)

        speex_dll = str(Path(__file__).parent / "libspeexdsp.dll")
        if self.use_speex_aec and Path(speex_dll).exists():
            try:
                self.aec = SpeexEchoCanceller(
                    speex_dll,
                    sample_rate=self.sample_rate,
                    frame_ms=10,
                    filter_ms=200,
                    enable_ns=True,
                )
                print(f"[SpeexAEC] Loaded: {speex_dll} (frame={self.aec.frame_size})")
            except Exception as e:
                print("[SpeexAEC] Failed to init:", e)
                self.aec = None
        else:
            print("[SpeexAEC] DLL not found or disabled:", speex_dll)

        # -------------------------------
        # RNNoise init (optional extra NS)
        # -------------------------------
        self.use_rnnoise = False  # turn ON if you want extra denoise after AEC
        self.rnnoise: RNNoiseSuppressor | None = None
        rnnoise_dll = str(Path(__file__).parent / "librnnoise-0.dll")

        if self.use_rnnoise and Path(rnnoise_dll).exists():
            try:
                self.rnnoise = RNNoiseSuppressor(rnnoise_dll)
                print("[RNNoise] Loaded:", rnnoise_dll)
            except Exception as e:
                print("[RNNoise] Failed to load:", e)
                self.rnnoise = None
        else:
            if self.use_rnnoise:
                print("[RNNoise] DLL not found:", rnnoise_dll)

        # -------------------------------
        # Emotion model (Wav2Vec2)
        # -------------------------------
        self.er_model_id = "superb/wav2vec2-base-superb-er"
        self.er_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        try:
            self.er_config = AutoConfig.from_pretrained(self.er_model_id)
            self.er_feature_extractor = AutoFeatureExtractor.from_pretrained(self.er_model_id)
            self.er_model = AutoModelForAudioClassification.from_pretrained(self.er_model_id).to(self.er_device)
            self.er_model.eval()
            self.er_id2label = self.er_model.config.id2label
            print(f"[Emotion] Loaded {self.er_model_id} on {self.er_device}")
        except Exception as e:
            print("[Emotion] Failed to load wav2vec2 emotion model:", e)
            self.er_model = None
            self.er_feature_extractor = None
            self.er_id2label = None

        # -------------------------------
        # Orca TTS setup
        # -------------------------------
        self.pv_access_key = os.environ.get("PICOVOICE_ACCESS_KEY", "").strip()
        self.orca_model_path = None
        self.orca = None

        if self.pv_access_key:
            try:
                if self.orca_model_path:
                    self.orca = pvorca.create(access_key=self.pv_access_key, model_path=self.orca_model_path)
                else:
                    self.orca = pvorca.create(access_key=self.pv_access_key)
                print(f"[Orca] Ready. sample_rate={self.orca.sample_rate}")
            except Exception as e:
                print("Orca init error:", e)
                self.orca = None
        else:
            print("WARNING: PICOVOICE_ACCESS_KEY not set. Orca won't run.")

        # -------------------------------
        # LLM (Ollama) config
        # -------------------------------
        self.ollama_url = "http://127.0.0.1:11434"
        self.ollama_model = "mistral"

    # =========================================================
    # Logging
    # =========================================================
    def start_new_conversation(self):
        ts_for_name = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.log_file = self.log_dir / f"conversation_{ts_for_name}.txt"
        with open(self.log_file, "w", encoding="utf-8") as f:
            ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            f.write(f"[{ts}] SYSTEM: --- New conversation started ---\n")

    def log_line(self, role: str, text: str, lang=None, emotion=None, event_type=None):
        if self.log_file is None:
            raise RuntimeError("log_file is not set. Call start_new_conversation() first.")

        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        meta_parts = []
        if lang:
            meta_parts.append(f"lang={lang}")
        if emotion:
            meta_parts.append(f"emotion={emotion}")
        if event_type:
            meta_parts.append(f"event={event_type}")

        meta = f" ({' | '.join(meta_parts)})" if meta_parts else ""
        line = f"[{ts}] {role}: {text}{meta}"

        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    # =========================================================
    # Exit command detection
    # =========================================================
    def is_exit_command(self, text: str) -> bool:
        t = normalize_text_for_cmd(text)
        exit_phrases = ["stop", "quit", "exit", "cancel", "goodbye", "bye", "end", "стоп"]
        if any(p in t for p in exit_phrases):
            return True
        t2 = re.sub(r"[^a-z\s]", " ", t)
        t2 = re.sub(r"\s+", " ", t2).strip()
        return bool(re.search(r"\b(stop|quit|exit)\b", t2))

    # =========================================================
    # AEC helpers
    # =========================================================
    def _push_speaker_ref(self, pcm_any):
        """Store played speaker samples (int16) so AEC can cancel them from the mic."""
        if self.aec is None:
            return

        if isinstance(pcm_any, (bytes, bytearray, memoryview)):
            spk = np.frombuffer(pcm_any, dtype=np.int16)
        else:
            spk = np.asarray(pcm_any, dtype=np.int16)

        self._spk_ref.extend(spk.tolist())

    def _aec_process_buffer(self, mic_pcm16: np.ndarray) -> np.ndarray:
        """Process mic buffer with Speex AEC using 10ms frames."""
        if self.aec is None or mic_pcm16.size == 0:
            return mic_pcm16

        fs = self.aec.frame_size
        out = np.empty_like(mic_pcm16)
        i = 0

        while i < mic_pcm16.size:
            chunk = mic_pcm16[i : i + fs]
            take = min(fs, mic_pcm16.size - i)

            if chunk.size < fs:
                padded = np.zeros(fs, dtype=np.int16)
                padded[:chunk.size] = chunk
                chunk = padded

            # Pop a speaker frame if available; else pass None
            if len(self._spk_ref) >= fs:
                spk = np.array([self._spk_ref.popleft() for _ in range(fs)], dtype=np.int16)
            else:
                spk = None

            cleaned = self.aec.process_frame(chunk, spk)
            out[i : i + take] = cleaned[:take]
            i += fs

        return out

    # =========================================================
    # Recording chunks (TEN-VAD) tuned for short commands
    # =========================================================
    def record_chunk(self) -> np.ndarray:
        frames_per_buffer = 1024
        hop_size = 256

        padding_ms = 500
        end_silence_ms = 700
        start_ratio = 0.35
        end_ratio = 0.85
        max_record_seconds = 10.0

        ms_per_buffer = (frames_per_buffer / self.sample_rate) * 1000.0
        max_buffers = int((max_record_seconds * self.sample_rate) / frames_per_buffer)

        pre_roll_len = max(1, int(padding_ms / ms_per_buffer))
        end_win_len = max(1, int(end_silence_ms / ms_per_buffer))

        pre_roll = collections.deque(maxlen=pre_roll_len)
        decision = collections.deque(maxlen=end_win_len)

        stream = self.p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self.sample_rate,
            input=True,
            input_device_index=self.device_index,
            frames_per_buffer=frames_per_buffer,
        )

        print("\nListening (TEN-VAD until silence)...")

        triggered = False
        collected = []

        try:
            for _ in range(max_buffers):
                data = stream.read(frames_per_buffer, exception_on_overflow=False)

                if not triggered:
                    pre_roll.append(data)

                pcm = np.frombuffer(data, dtype=np.int16)

                speech_hits = 0
                for i in range(0, len(pcm) - hop_size + 1, hop_size):
                    prob, flag = self.ten_vad.process(pcm[i : i + hop_size])
                    if flag == 1 or prob >= 0.5:
                        speech_hits += 1

                is_speech = (speech_hits >= 2)
                decision.append(is_speech)

                if not triggered:
                    if len(decision) == decision.maxlen:
                        voiced = sum(1 for x in decision if x)
                        if voiced >= start_ratio * len(decision):
                            triggered = True
                            collected.extend(pre_roll)
                            pre_roll.clear()
                            decision.clear()
                else:
                    collected.append(data)
                    if len(decision) == decision.maxlen:
                        unvoiced = sum(1 for x in decision if not x)
                        if unvoiced >= end_ratio * len(decision):
                            break
        finally:
            stream.stop_stream()
            stream.close()

        audio_bytes = b"".join(collected)
        if not audio_bytes:
            return np.zeros(0, dtype=np.int16)

        pcm16 = np.frombuffer(audio_bytes, dtype=np.int16)

        # 1) Speex AEC first (echo cancellation)
        if self.aec is not None:
            try:
                pcm16 = self._aec_process_buffer(pcm16)
            except Exception as e:
                print("[SpeexAEC] process error:", e)

        # 2) Optional RNNoise after AEC (extra denoise)
        if self.rnnoise is not None:
            try:
                pcm16 = self.rnnoise.suppress(pcm16, in_sr=self.sample_rate)
            except Exception as e:
                print("[RNNoise] suppress error:", e)

        return pcm16

    # =========================================================
    # Emotion: Wav2Vec2
    # =========================================================
    def predict_emotion_wav2vec2(self, pcm16: np.ndarray, sample_rate: int):
        """
        Returns: (best_label, best_conf, topk_list)
        topk_list = [(label, prob), ...]
        """
        if self.er_model is None or self.er_feature_extractor is None:
            return None, None, []

        if pcm16.size == 0:
            return None, None, []

        wav = pcm16.astype(np.float32) / 32768.0

        inputs = self.er_feature_extractor(
            wav,
            sampling_rate=sample_rate,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self.er_device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.er_model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).squeeze(0)

        k = min(3, probs.numel())
        topk_probs, topk_idx = torch.topk(probs, k=k)

        topk = []
        for p, idx in zip(topk_probs.tolist(), topk_idx.tolist()):
            label = self.er_id2label.get(idx, str(idx)) if self.er_id2label else str(idx)
            topk.append((label, float(p)))

        best_label, best_p = topk[0]
        return best_label, best_p, topk

    # =========================================================
    # STT: SenseVoice (emotion REMOVED/ignored)
    # =========================================================
    def transcribe_with_sensevoice(self, pcm: np.ndarray):
        if pcm.dtype != np.int16:
            raise ValueError(f"Expected int16 PCM, got {pcm.dtype}")

        wav_float = pcm.astype("float32") / 32768.0

        res = self.sensevoice_model.generate(
            input=wav_float,
            cache={},
            language="auto",
            use_itn=True,
            batch_size_s=60,
            merge_vad=False,
            fs=self.sample_rate,
        )

        raw_text = res[0]["text"]
        print("[DEBUG] RAW TEXT:", raw_text)

        tags = re.findall(r"<\|([^|]+)\|>", raw_text)

        language = None
        event_type = None

        for t in tags:
            if t in ["en", "zh", "yue", "ja", "ko", "nospeech"]:
                language = t
            elif t in ["Speech", "Music", "Noise"]:
                event_type = t

        text_wo_tags = re.sub(r"<\|[^|]+\|>", "", raw_text).strip()
        clean_text = rich_transcription_postprocess(text_wo_tags).strip()

        print(f"[SenseVoice] Text: {clean_text}, Lang: {language}, Event: {event_type}")
        return clean_text, language, event_type

    # =========================================================
    # LLM stream (Ollama)
    # =========================================================
    def llm_stream(self, user_text: str):
        url = f"{self.ollama_url}/api/generate"
        payload = {"model": self.ollama_model, "prompt": user_text, "stream": True}

        try:
            with self.http.post(url, json=payload, stream=True, timeout=300) as r:
                r.raise_for_status()
                for line in r.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    chunk = data.get("response", "")
                    if chunk:
                        yield chunk

                    if data.get("done", False):
                        break
        except Exception as e:
            print("Ollama stream error:", e)
            return

    # =========================================================
    # Orca TTS streaming
    # =========================================================
    def _token_to_chunks(self, token_iter, min_chars=35, max_chars=120):
        buf = ""
        punct = set(".!?;:,")
        for tok in token_iter:
            if not tok:
                continue
            buf += str(tok)

            if (buf and buf[-1] in punct) or (len(buf) >= min_chars):
                while len(buf) > max_chars:
                    cut = buf.rfind(" ", 0, max_chars)
                    if cut == -1:
                        cut = max_chars
                    yield buf[:cut].strip() + " "
                    buf = buf[cut:].lstrip()

                if buf.strip():
                    yield buf.strip() + " "
                buf = ""

        if buf.strip():
            yield buf.strip() + " "

    def speak_from_llm_stream(self, token_iter):
        if self.orca is None:
            print("Orca not initialized (set PICOVOICE_ACCESS_KEY).")
            return

        audio_out = None
        orca_stream = None

        try:
            # (Pylance squiggles here are usually just missing type hints in pvorca)
            audio_out = self.p.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=self.orca.sample_rate,
                output=True,
                frames_per_buffer=2048,
            )

            orca_stream = self.orca.stream_open()

            for chunk in self._token_to_chunks(token_iter):
                pcm = orca_stream.synthesize(chunk)
                if pcm is None:
                    continue

                # IMPORTANT: feed speaker reference for AEC
                self._push_speaker_ref(pcm)

                if isinstance(pcm, (bytes, bytearray, memoryview)):
                    audio_out.write(pcm)
                else:
                    audio_out.write(np.asarray(pcm, dtype=np.int16).tobytes())

            pcm = orca_stream.flush()
            if pcm is not None:
                # feed speaker reference for AEC
                self._push_speaker_ref(pcm)

                if isinstance(pcm, (bytes, bytearray, memoryview)):
                    audio_out.write(pcm)
                else:
                    audio_out.write(np.asarray(pcm, dtype=np.int16).tobytes())

        except Exception as e:
            print("Orca streaming TTS error:", e)

        finally:
            if orca_stream is not None:
                try:
                    orca_stream.close()
                except Exception:
                    pass

            if audio_out is not None:
                try:
                    audio_out.stop_stream()
                    audio_out.close()
                except Exception:
                    pass

    # =========================================================
    # Main loop
    # =========================================================
    def run(self):
        print("Say something to talk to your assistant. Say 'stop' or 'exit' to quit.")
        self.start_new_conversation()

        try:
            while True:
                pcm = self.record_chunk()
                if pcm.size == 0:
                    print("No speech captured, skipping.")
                    continue

                # Emotion from Wav2Vec2
                emo_label, emo_conf, emo_topk = self.predict_emotion_wav2vec2(pcm, self.sample_rate)
                if emo_label:
                    print(f"[Emotion] {emo_label} ({emo_conf:.2f}) top3={emo_topk}")

                # STT
                try:
                    text, lang, event_type = self.transcribe_with_sensevoice(pcm)
                except Exception as e:
                    print("Could not transcribe audio:", e)
                    continue

                if is_punct_or_empty(text):
                    self.empty_like_count += 1
                    print("Heard nothing clear (punct/empty). Please repeat.")
                    if self.empty_like_count >= 2:
                        print("Tip: say STOP louder/longer, or closer to the mic.")
                    continue
                else:
                    self.empty_like_count = 0

                print(f"You said: {text}")

                self.full_transcript.append({"role": "user", "content": text})
                self.log_line("USER", text, lang=lang, emotion=emo_label, event_type=event_type)

                if self.is_exit_command(text):
                    print("Stopping voice assistant.")
                    break

                token_iter = self.llm_stream(text)
                assistant_parts = []

                print("Bot: ", end="", flush=True)

                def token_tap():
                    for tok in token_iter:
                        if tok:
                            assistant_parts.append(tok)
                            print(tok, end="", flush=True)
                        yield tok

                self.speak_from_llm_stream(token_tap())
                print()

                final_reply = "".join(assistant_parts).strip()
                if final_reply:
                    self.full_transcript.append({"role": "assistant", "content": final_reply})
                    self.log_line("BOT", final_reply)

        except KeyboardInterrupt:
            print("\nStopped by user (Ctrl+C).")

        finally:
            # close Speex AEC
            if getattr(self, "aec", None) is not None:
                try:
                    self.aec.close()
                except Exception:
                    pass
                self.aec = None

            # close RNNoise
            if getattr(self, "rnnoise", None) is not None:
                try:
                    self.rnnoise.close()
                except Exception:
                    pass
                self.rnnoise = None

            # close Orca
            if getattr(self, "orca", None) is not None:
                try:
                    # some pvorca builds use delete(); if it fails, ignore
                    self.orca.delete()
                except Exception:
                    pass
                self.orca = None

            if self.p is not None:
                try:
                    self.p.terminate()
                except Exception:
                    pass
                self.p = None


if __name__ == "__main__":
    assistant = RasaVoiceAssistant()
    assistant.run()
