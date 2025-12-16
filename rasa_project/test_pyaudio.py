import pyaudio

DEVICE_INDEX = 1   # <-- Try 1 first, or 9 if you want

p = pyaudio.PyAudio()

try:
    print(f"Trying to open input device {DEVICE_INDEX}...")
    stream = p.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=16000,
        input=True,
        input_device_index=DEVICE_INDEX,
        frames_per_buffer=1024
    )
    print("Success! Microphone stream opened.")

    stream.stop_stream()
    stream.close()

except Exception as e:
    print("Failed to open microphone:", e)

p.terminate()
