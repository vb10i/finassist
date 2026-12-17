
import os
import tempfile
import wave

from faster_whisper import WhisperModel


def load_whisper():
    return WhisperModel(
        "small",
        device="cpu",
        compute_type="int8"
    )


def transcribe_audio(audio_bytes, language, whisper):

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False
        ) as temp_file:
            temp_path = temp_file.name

        with wave.open(temp_path, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(16000)
            wav_file.writeframes(audio_bytes)

        segments, info = whisper.transcribe(
            temp_path,
            language=language,
            vad_filter=False,
            beam_size=5,
            temperature=0,
            condition_on_previous_text=False
        )

        return " ".join(
            segment.text.strip()
            for segment in segments
        ).strip()

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
