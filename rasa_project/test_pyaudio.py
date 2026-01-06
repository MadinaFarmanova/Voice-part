# from piper import PiperVoice
# import wave
# import winsound

# voice = PiperVoice.load("models/piper/en_US-lessac-medium.onnx")
# output_file = "test.wav"

# with wave.open(output_file, "wb") as wf:
#     # We can use the chunk metadata, but we already know it's 22050/16-bit/mono
#     wf.setnchannels(1)
#     wf.setsampwidth(2)      # 16-bit
#     wf.setframerate(22050)

#     for chunk in voice.synthesize("Hello! Piper is working perfectly."):
#         wf.writeframes(chunk.audio_int16_bytes)

# winsound.PlaySound(output_file, winsound.SND_FILENAME)
# print("Done!")

import os
import numpy as np
import pyaudio
import pvorca

access_key = os.environ.get("PICOVOICE_ACCESS_KEY") 

orca = pvorca.create(access_key=access_key)

p = pyaudio.PyAudio()
out = p.open(
    format=pyaudio.paInt16,
    channels=1,
    rate=orca.sample_rate,
    output=True,
    frames_per_buffer=2048,
)

s = orca.stream_open()
pcm = s.synthesize("Hello Madina. Orca streaming test.")
pcm2 = s.flush()

if pcm is not None:
    out.write(np.array(pcm, dtype=np.int16).tobytes())
if pcm2 is not None:
    out.write(np.array(pcm2, dtype=np.int16).tobytes())

s.close()
out.stop_stream()
out.close()
p.terminate()
orca.delete()

