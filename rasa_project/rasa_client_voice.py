import requests
# from gtts import gTTS
# from playsound import playsound
import os
from dotenv import load_dotenv
load_dotenv()
print("CWD:", os.getcwd())
print("PICOVOICE_ACCESS_KEY(raw):", repr(os.environ.get("PICOVOICE_ACCESS_KEY")))
import uuid
import numpy as np
from ten_vad import TenVad
from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess
import pyaudio
import re
from pathlib import Path
import datetime
import collections
# from piper import PiperVoice
import winsound
import wave
import subprocess
import json
import pvorca




class RasaVoiceAssistant:
    def __init__(self):
        # ---- config  ----

        self.sample_rate = 16000
        self.device_index = 1

        # ---- logging (like screenshot: state lives on self) ----
        self.log_dir = Path(r"C:\CS\MIS\hangout\rasa_project\conversation_logs")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = None

        # ---- clients/resources ----
        self.http = requests.Session()
        self.p = pyaudio.PyAudio()

        # ---- models ----
        self.ten_vad = TenVad(256, 0.5)

        self.sensevoice_model = AutoModel(
            model="iic/SenseVoiceSmall",
            trust_remote_code=True,
            disable_update=True,
            disable_pbar=True,
            device="cpu",
        )

        # ---- transcript  ----
        self.full_transcript = [
            {"role": "system", "content": "Voice assistant started."}
        ]


# -------------------------------
# Orca TTS setup
# -------------------------------

        self.pv_access_key = os.environ.get("PICOVOICE_ACCESS_KEY", "").strip()
        self.orca_model_path = None  #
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
# LLM (Ollama) config ----
# -------------------------------
        self.ollama_url = "http://127.0.0.1:11434"
        self.ollama_model = "mistral"   





# =========================================================
# Recording in chuncks from mic
# =========================================================
    def record_chunk(self) -> np.ndarray:
        """
        Record microphone audio until speech ends using TEN-VAD
        trigger/detrigger logic with pre-roll padding.

        Returns:
            np.ndarray: int16 PCM audio at self.sample_rate
        """
        frames_per_buffer = 1024          # ~64ms at 16kHz
        hop_size = 256                    # TenVad hop size (16ms at 16kHz)

        padding_ms = 300                 
        end_silence_ms = 1200             #  end_utterance_silence_threshold ( 1000–1500)
        start_ratio = 0.6                 # triggering if >=60% of recent are speech
        end_ratio = 0.9                   # stoping if >=90% of recent are silence
        max_record_seconds = 15.0         # safety cap

        ms_per_buffer = (frames_per_buffer / self.sample_rate) * 1000.0
        max_buffers = int((max_record_seconds * self.sample_rate) / frames_per_buffer)

        # How many buffers correspond to padding and end-silence windows
        pre_roll_len = max(1, int(padding_ms / ms_per_buffer))
        end_win_len  = max(1, int(end_silence_ms / ms_per_buffer))

        # Ring buffers
        pre_roll = collections.deque(maxlen=pre_roll_len)   # storing raw bytes before trigger
        decision = collections.deque(maxlen=end_win_len)    # storing bool speech decisions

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
        collected = []  # list of bytes

        try:
            for _ in range(max_buffers):
                data = stream.read(frames_per_buffer, exception_on_overflow=False)

                # Keeping a small pre-roll so don't cut the first phoneme
                if not triggered:
                    pre_roll.append(data)

                pcm = np.frombuffer(data, dtype=np.int16)

                # Deciding if THIS buffer contains speech using TenVad over 256-sample hops
                speech_hits = 0
                hop_count = 0

                for i in range(0, len(pcm) - hop_size + 1, hop_size):
                    prob, flag = self.ten_vad.process(pcm[i:i + hop_size])
                    hop_count += 1
                    if flag == 1 or prob >= 0.5:
                        speech_hits += 1

                # buffer speech decision: at least one hop says speech
                is_speech = (speech_hits >= 1)
                decision.append(is_speech)

                if not triggered:
                    # Triggering when enough of the recent window is speech
                    if len(decision) == decision.maxlen:
                        voiced = sum(1 for x in decision if x)
                        if voiced >= start_ratio * len(decision):
                            triggered = True
                            collected.extend(pre_roll)
                            pre_roll.clear()
                            decision.clear()
                else:
                    # While triggered, collecting audio continuously
                    collected.append(data)

                    # Detriggering when enough of the recent window is silence
                    if len(decision) == decision.maxlen:
                        unvoiced = sum(1 for x in decision if not x)
                        if unvoiced >= end_ratio * len(decision):
                            break

        finally:
            stream.stop_stream()
            stream.close()

        audio_bytes = b"".join(collected)

        # If never triggered (no speech), returning empty array (caller can skip)
        if not audio_bytes:
            return np.zeros(0, dtype=np.int16)

        return np.frombuffer(audio_bytes, dtype=np.int16)

    # =========================================================
    # STT: SenseVoice (Speech → Text)
    # =========================================================
    def transcribe_with_sensevoice(self, pcm: np.ndarray):
        """
        Returns (text, language, emotion, event_type).
        """
        if pcm.dtype != np.int16:
            raise ValueError(f"Expected int16 PCM, got {pcm.dtype}")

        # int16 -> float32 [-1, 1]
        wav_float = pcm.astype("float32") / 32768.0

        res = self.sensevoice_model.generate(
            input=wav_float,
            cache={},
            language="auto",   # language decision: 'zh','en','yue','ja','ko','nospeech'
            use_itn=True,
            batch_size_s=60,
            merge_vad=False,   # we already do Ten-VAD
            fs=self.sample_rate,
        )

        raw_text = res[0]["text"]
        print("[DEBUG] RAW TEXT:", raw_text)

        # 1. Extract all tokens like <|...|>
        tags = re.findall(r"<\|([^|]+)\|>", raw_text)
        # tags will look like ['en', 'EMO_UNKNOWN', 'Speech', 'withitn']

        language = None
        emotion = None
        event_type = None

        for t in tags:
            if t in ["en", "zh", "yue", "ja", "ko", "nospeech"]:
                language = t
            elif t.startswith("EMO_") or t in ["NEUTRAL", "HAPPY", "SAD", "ANGRY"]:
                emotion = t
            elif t in ["Speech", "Music", "Noise"]:
                event_type = t

        # 2. Removing all <|...|> tokens from the text
        text_wo_tags = re.sub(r"<\|[^|]+\|>", "", raw_text).strip()

        # 3. Postprocessing for punctuation, spacing, etc.
        clean_text = rich_transcription_postprocess(text_wo_tags).strip()

        print(f"[SenseVoice] Text: {clean_text}, Lang: {language}, Emotion: {emotion}, Event: {event_type}")

        return clean_text, language, emotion, event_type
    
    

    def llm_stream(self, user_text: str):
        """
        Streams text chunks from Ollama as they arrive.
        Yields small strings (token-ish deltas).
        """
        url = f"{self.ollama_url}/api/generate"
        payload = {
            "model": self.ollama_model,
            "prompt": user_text,
            "stream": True,
        }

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

                    # Ollama sending pieces in "response"
                    chunk = data.get("response", "")
                    if chunk:
                        yield chunk

                    # Done flag means completion finished
                    if data.get("done", False):
                        break

        except Exception as e:
            print("Ollama stream error:", e)
            return



# =========================================================
# ---------- TTS using Orca  ----------
# =========================================================

    def _token_to_chunks(self, token_iter, min_chars=40, max_chars=120):
        """
        Buffers tiny token/delta pieces into speakable chunks.
        Emits on punctuation OR once enough characters accumulated.
        """
        buf = ""
        punct = set(".!?;:,")

        for tok in token_iter:
            if not tok:
                continue
            buf += str(tok)

            # Emiting when buffer ends with punctuation or is big enough
            if (buf and buf[-1] in punct) or (len(buf) >= min_chars):
                # If too long, split at last space before max_chars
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
        """
        True streaming entry point:
        - token_iter yields text pieces (tokens/deltas) as they arrive
        - streams text into Orca
        - plays PCM as soon as it becomes available (single-thread)

        """
        if self.orca is None:
            print("Orca not initialized (set PICOVOICE_ACCESS_KEY).")
            return

        import numpy as np

        audio_out = None
        orca_stream = None

        try:
            # Open speaker output stream using Orca's sample rate
            audio_out = self.p.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=self.orca.sample_rate,
                output=True,
                frames_per_buffer=2048,
            )

            # Open Orca streaming synthesizer
            orca_stream = self.orca.stream_open()

            # Feeding chunked text into Orca and playing returned PCM immediately
            for chunk in self._token_to_chunks(token_iter):
                pcm = orca_stream.synthesize(chunk)
                if pcm is None:
                    continue

                # Orca may return bytes or a list[int] depending on platform/version
                if isinstance(pcm, (bytes, bytearray, memoryview)):
                    audio_out.write(pcm)
                else:
                    audio_out.write(np.asarray(pcm, dtype=np.int16).tobytes())

            # Flushing remaining buffered audio
            pcm = orca_stream.flush()
            if pcm is not None:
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
                except:
                    pass

            if audio_out is not None:
                try:
                    audio_out.stop_stream()
                    audio_out.close()
                except:
                    pass


    def speak_orca_chunked(self, text: str):
        """
        Rasa-compatible helper:
        Rasa returns full text (non-streaming), so we chunk it into a generator
        and reuse the streaming Orca pipeline.
        """
        if not text or not text.strip():
            return

        # Turn the full reply into a chunk stream (sentences/phrases)
        def gen():
            parts = re.split(r"(?<=[.!?])\s+", text.strip())
            for p in parts:
                p = p.strip()
                if p:
                    yield p + " "

        self.speak_from_llm_stream(gen())




    # =========================================================
    #  Creating a new conversation log file and mark the start of a fresh assistant session
    # =========================================================
    def start_new_conversation(self):
        ts_for_name = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.log_file = self.log_dir / f"conversation_{ts_for_name}.txt"

        with open(self.log_file, "w", encoding="utf-8") as f:
            ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            f.write(f"[{ts}] SYSTEM: --- New conversation started ---\n")

    # =========================================================
    # Recording a message to the conversation log with time, role, and optional language, emotion, and event data.
    # =========================================================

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
    # Checking if the given text contains a command that should terminate the voice assistant.
    # =========================================================
    def is_exit_command(self, text: str) -> bool:
        t = re.sub(r"[^a-z\s]", " ", (text or "").lower())
        t = re.sub(r"\s+", " ", t).strip()
        words = t.split()
        exit_words = {"stop", "quit", "exit"}
        return any(w in exit_words for w in words)



    def run(self):
        """
        Main loop (LLM streaming version):
        record (TEN-VAD) -> transcribe (SenseVoice) -> LLM stream (Ollama) -> speak stream (Orca) -> log
        Prints streamed LLM text to terminal while speaking.
        """
        print("Say something to talk to your assistant. Say 'stop' to exit.")
        self.start_new_conversation()

        try:
            while True:
                pcm = self.record_chunk()
                if pcm.size == 0:
                    print("No speech captured, skipping.")
                    continue

                # ---------- STT ----------
                try:
                    text, lang, emotion, event_type = self.transcribe_with_sensevoice(pcm)
                except Exception as e:
                    print("Could not transcribe audio:", e)
                    continue

                if not text or not text.strip():
                    print("Empty transcript, skipping.")
                    continue

                print(f"You said: {text}")

                self.full_transcript.append({"role": "user", "content": text})
                self.log_line("USER", text, lang=lang, emotion=emotion, event_type=event_type)

                if self.is_exit_command(text):
                    print("Stopping voice assistant.")
                    break

                # ---------- LLM (STREAM) ----------
                token_iter = self.llm_stream(text)

                assistant_parts = []

                # Print bot response live in terminal while streaming
                print("Bot: ", end="", flush=True)

                def token_tap():
                    for tok in token_iter:
                        if tok:
                            assistant_parts.append(tok)
                            print(tok, end="", flush=True)  # show streamed text
                        yield tok

                # ---------- TTS (STREAM) ----------
                self.speak_from_llm_stream(token_tap())

                # the "Bot:" line
                print()

                # ---------- LOG FINAL BOT TEXT ----------
                final_reply = "".join(assistant_parts).strip()
                if final_reply:
                    self.full_transcript.append({"role": "assistant", "content": final_reply})
                    self.log_line("BOT", final_reply)

        except KeyboardInterrupt:
            print("\nStopped by user (Ctrl+C).")

        finally:
            if getattr(self, "orca", None) is not None:
                try:
                    self.orca.delete()
                except Exception:
                    pass
                self.orca = None

            if self.p is not None:
                self.p.terminate()
                self.p = None




if __name__ == "__main__":
    assistant = RasaVoiceAssistant()
    assistant.run()


 
# region
# ------------------------------------
#   mic + TEN VAD + Faster-Whisper + Rasa + TTS.
#  Mic → TEN VAD → SenseVoice + FSMN-VAD → Rasa → gTTS → audio

# Light VAD (Silero / Ten-VAD) = detects possible speech events very fast.
# Heavy VAD (SenseVoice / FunASR) = verifies if it’s actually speech.

# 1. Google’s SpeechRecognition library is NOT local —
# it sends your audio to Google’s servers

#         Summary Table
# Feature	            FunAudio Support
# ASR	                Yes
# Streaming ASR	        Yes
# Multilingual	        Yes
# Translation	        Yes
# VAD	                Yes 
# Diarization	        Partial
# Noise Reduction	    Some models
# Emotion	            Basic in SenseVoice
# Punctuation	        Yes
# ITN                   Yes                   Text Normalization
# GPU / CPU	Both
# Audio Event Detection	Yes 

# ------------------------------------
# endregion




