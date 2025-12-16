import requests
import speech_recognition as sr
from gtts import gTTS
from playsound import playsound
import os
import uuid
import numpy as np
from faster_whisper import WhisperModel
from ten_vad import TenVad
from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess
import pyaudio
import wave
import re
from pathlib import Path
import datetime
import collections

LOG_DIR = Path(r"C:\CS\MIS\hangout\rasa_project\conversation_logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "conversation_log.txt"


                      

RASA_URL = "http://localhost:5005/webhooks/rest/webhook"
# whisper_model = WhisperModel( "small", device="cpu", compute_type="int8" )

# region FunAudio Summary Table
# ------------------------------------

sensevoice_model = AutoModel(
    model="iic/SenseVoiceSmall",
    trust_remote_code=True,
    #remote_code="./model.py", 
    # vad_model="fsmn-vad",      # built-in VAD from FunAudio
    # vad_kwargs={"max_single_segment_time": 30000},
    disable_update=True,   # optional, to skip update check each time
    disable_pbar=True,  
    device="cpu",             
)
 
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

# ---------- TEN VAD (Voice Activity Detection) ----------
ten_vad = TenVad(256, 0.5)

# ---------- AUDIO CONFIG ----------
SAMPLE_RATE = 16000       # 16 kHz, matches your VAD + Whisper setup
# CHUNK_SECONDS = 3.0       # how long each recorded chunk is
DEVICE_INDEX = 1          # 👈 try 1 first; change to 9/25/38 if needed
p = pyaudio.PyAudio()


# # ---------- STT SETUP ----------
# recognizer = sr.Recognizer()
# mic = sr.Microphone()

print("Say something to talk to your Rasa assistant. Say 'stop' to exit.")





# ---------- RASA CALL ----------
def send_to_rasa(message: str) -> list[str]:
    payload = {"sender": "user", "message": message}
    response = requests.post(RASA_URL, json=payload)
    data = response.json()

    replies: list[str] = []
    for msg in data:
        if "text" in msg:
            replies.append(msg["text"])
    return replies


# ---------- TTS USING gTTS ----------
def speak(text: str):
    print("Bot:", text)

    filename = f"tts_{uuid.uuid4().hex}.mp3"

    try:
        # Converting text -> speech file
        tts = gTTS(text=text, lang="en") 
        tts.save(filename)

        # Playing the audio file
        playsound(filename)

    except Exception as e:
        print("TTS error:", e)

    finally:
        # Cleaning up temp file
        if os.path.exists(filename):
            os.remove(filename)



def has_voice(pcm: np.ndarray) -> bool:
    """
    Use TEN VAD to decide if this audio chunk contains speech.
    """
    hop_size = 256  # 16 ms at 16 kHz (matches TEN VAD example)
    num_frames = len(pcm) // hop_size
    if num_frames == 0:
        return False  # audio too short

    voice_frames = 0

    for i in range(num_frames):
        frame = pcm[i * hop_size : (i + 1) * hop_size]

        # TEN VAD returns (probability, flag)
        prob, flag = ten_vad.process(frame)

        # Debug (optional)
        # print(f"[frame {i}] prob={prob:.3f}, flag={flag}")

        if flag == 1 or prob >= 0.5:
            voice_frames += 1

    # Require at least a few speech frames to consider it "real voice"
    # 3 frames ≈ 48 ms of detected speech
    return voice_frames >= 3


# region
# ------------------------------------
# def transcribe_with_whisper(pcm: np.ndarray, sample_rate: int = SAMPLE_RATE) -> str:
#     """
#     Convert SpeechRecognition's AudioData to text using Faster-Whisper.
#     """


#     # 2. Save to a temporary WAV file
#     temp_name = f"temp_{uuid.uuid4().hex}.wav"
#    # 1. Save PCM as a WAV file
#     with wave.open(temp_name, "wb") as wf:
#         wf.setnchannels(1)
#         wf.setsampwidth(2)               # 16-bit audio -> 2 bytes
#         wf.setframerate(sample_rate)
#         wf.writeframes(pcm.tobytes())

#     try:
#         # 3. Transcribe the temp file with Faster-Whisper
#         segments, info = whisper_model.transcribe(
#             temp_name,
#             beam_size=1,
#             vad_filter=True,  # use Silero VAD to cut silence
#         )

#         # 4. Join all segment texts into a single string
#         text_pieces = [seg.text for seg in segments]
#         full_text = " ".join(text_pieces).strip()

#         # (optional) debug print language
#         print(f"[Whisper] Detected language: {info.language} (p={info.language_probability:.2f})")

#         return full_text

#     finally:
#         # 5. Clean up the temp file
#         if os.path.exists(temp_name):
#             os.remove(temp_name)
# ------------------------------------
# endregion


# region
# ------------------------------------
def transcribe_with_sensevoice(pcm: np.ndarray, sample_rate: int = SAMPLE_RATE):
    """
    Returns (text, language, emotion, event_type).
    - text: cleaned ASR text
    - language: e.g. 'en', 'ko'
    - emotion: e.g. '<|NEUTRAL|>', '<|EMO_UNKNOWN|>', etc.
    - event_type: e.g. '<|Speech|>'
    """
    if pcm.dtype != np.int16:
        raise ValueError(f"Expected int16 PCM, got {pcm.dtype}")

    # int16 -> float32 [-1, 1]
    wav_float = pcm.astype("float32") / 32768.0

    res = sensevoice_model.generate(
        input=wav_float,
        cache={},
        language="auto",   # let it detect: 'zh','en','yue','ja','ko','nospeech'
        use_itn=True,
        batch_size_s=60,
        merge_vad=False,   # we already do Ten-VAD
        fs=sample_rate,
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
            # raw can be 'EMO_UNKNOWN' or 'NEUTRAL', etc.
            emotion = t
        elif t in ["Speech", "Music", "Noise"]:
            event_type = t

    # 2. Remove all <|...|> tokens from the text
    text_wo_tags = re.sub(r"<\|[^|]+\|>", "", raw_text).strip()

    # 3. Postprocess for punctuation, spacing, etc.
    clean_text = rich_transcription_postprocess(text_wo_tags).strip()

    print(f"[SenseVoice] Text: {clean_text}, Lang: {language}, Emotion: {emotion}, Event: {event_type}")

    return clean_text, language, emotion, event_type




# ------------------------------------
# endregion

def record_chunk() -> np.ndarray:
    """
    Record from mic until end-of-utterance (silence) using a WebRTC-like
    trigger/detrigger sliding-window rule.

    - Trigger when >= start_ratio of recent frames are speech
    - Detrigger (stop) when >= end_ratio of recent frames are silence
    - Includes pre-roll padding so you don't cut the first word

    Returns: 1D np.int16 PCM at SAMPLE_RATE
    """
    frames_per_buffer = 1024          # ~64ms at 16kHz
    hop_size = 256                    # TenVad hop size (16ms at 16kHz)

    padding_ms = 300                  # like WebRTC example padding
    end_silence_ms = 1200             # like end_utterance_silence_threshold (try 1000–1500)
    start_ratio = 0.6                 # trigger if >=60% of recent are speech
    end_ratio = 0.9                   # stop if >=90% of recent are silence
    max_record_seconds = 15.0         # safety cap

    ms_per_buffer = (frames_per_buffer / SAMPLE_RATE) * 1000.0
    max_buffers = int((max_record_seconds * SAMPLE_RATE) / frames_per_buffer)

    # How many buffers correspond to padding and end-silence windows
    pre_roll_len = max(1, int(padding_ms / ms_per_buffer))
    end_win_len  = max(1, int(end_silence_ms / ms_per_buffer))

    # Ring buffers
    pre_roll = collections.deque(maxlen=pre_roll_len)   # stores raw bytes before trigger
    decision = collections.deque(maxlen=end_win_len)    # stores bool speech decisions

    stream = p.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=SAMPLE_RATE,
        input=True,
        input_device_index=DEVICE_INDEX,
        frames_per_buffer=frames_per_buffer,
    )

    print("\nListening (WebRTC-style until silence)...")

    triggered = False
    collected = []  # list of bytes

    try:
        for _ in range(max_buffers):
            data = stream.read(frames_per_buffer, exception_on_overflow=False)

            # Keep a small pre-roll so we don't cut the first phoneme
            if not triggered:
                pre_roll.append(data)

            pcm = np.frombuffer(data, dtype=np.int16)

            # Decide if THIS buffer contains speech using TenVad over 256-sample hops
            speech_hits = 0
            hop_count = 0
            for i in range(0, len(pcm) - hop_size + 1, hop_size):
                prob, flag = ten_vad.process(pcm[i:i + hop_size])
                hop_count += 1
                if flag == 1 or prob >= 0.5:
                    speech_hits += 1

            # buffer speech decision: at least one hop says speech
            is_speech = (speech_hits >= 1)
            decision.append(is_speech)

            if not triggered:
                # Trigger when enough of the recent window is speech
                if len(decision) == decision.maxlen:
                    voiced = sum(1 for x in decision if x)
                    if voiced >= start_ratio * len(decision):
                        triggered = True
                        # include pre-roll frames first
                        collected.extend(pre_roll)
                        pre_roll.clear()
                        decision.clear()
            else:
                # While triggered, collect audio continuously
                collected.append(data)

                # Detrigger when enough of the recent window is silence
                if len(decision) == decision.maxlen:
                    unvoiced = sum(1 for x in decision if not x)
                    if unvoiced >= end_ratio * len(decision):
                        break

    finally:
        stream.stop_stream()
        stream.close()

    audio_bytes = b"".join(collected)

    # If we never triggered (no speech), return empty array (caller can skip)
    if not audio_bytes:
        return np.zeros(0, dtype=np.int16)

    return np.frombuffer(audio_bytes, dtype=np.int16)

def start_new_conversation():
    global LOG_FILE

    ts_for_name = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    LOG_FILE = LOG_DIR / f"conversation_{ts_for_name}.txt"

    # create the file + optional header
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"[{ts}] SYSTEM: --- New conversation started ---\n")

    return LOG_FILE


def log_line(role: str, text: str, lang=None, emotion=None, event_type=None):
    if LOG_FILE is None:
        raise RuntimeError("LOG_FILE is not set. Call start_new_conversation() first.")

    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    meta_parts = []
    if lang: meta_parts.append(f"lang={lang}")
    if emotion: meta_parts.append(f"emotion={emotion}")
    if event_type: meta_parts.append(f"event={event_type}")
    meta = f" ({' | '.join(meta_parts)})" if meta_parts else ""

    line = f"[{ts}] {role}: {text}{meta}"

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def is_exit_command(text: str) -> bool:
    t = re.sub(r"[^a-z\s]", " ", (text or "").lower())
    t = re.sub(r"\s+", " ", t).strip()
    first = t.split(" ")[0] if t else ""
    return first in ("stop", "quit", "exit")


start_new_conversation()

while True:
    pcm = record_chunk()
    if pcm.size == 0:
       print("No voice detected, skipping.")
       continue

    if not has_voice(pcm):
        print("No voice detected, skipping.")
        continue

    try:
        text, lang, emotion, event_type = transcribe_with_sensevoice(pcm)
        print(f"You said: {text} | Lang: {lang} | Emotion: {emotion} | Event: {event_type}")
        # text = transcribe_with_whisper(pcm)
        print("You said:", text)
        log_line("USER", text, lang=lang, emotion=emotion, event_type=event_type)

    except Exception as e:
        print("Could not understand audio:", e)
        continue

    if is_exit_command(text):
        print("Stopping voice client.")
        break

    replies = send_to_rasa(text)

    for r in replies:
        log_line("BOT", r)
        speak(r)

p.terminate() 