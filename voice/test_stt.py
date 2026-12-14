
import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000
DURATION = 8

print("Loading Whisper model...")

model = WhisperModel(
    "base",
    device="cpu",
    compute_type="int8"
)

print("Whisper loaded successfully!")

input("\nPress ENTER when you're ready to speak...")

print(f"\nRecording for {DURATION} seconds. Speak now!")

audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype="float32"
)

sd.wait()

print("Recording complete. Transcribing...")

audio = audio.flatten()

segments, info = model.transcribe(
    audio,
    language="en",
    vad_filter=True
)

transcription = " ".join(
    segment.text.strip() for segment in segments
)

print("\nYou said:")
print(transcription)
