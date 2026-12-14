
import edge_tts


VOICES = {
    "English": "en-US-AriaNeural",
    "Hindi": "hi-IN-SwaraNeural"
}


async def generate_speech(text, language):
    voice = VOICES[language]

    communicate = edge_tts.Communicate(
        text,
        voice
    )

    audio_data = []

    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_data.append(chunk["data"])

    return b"".join(audio_data)
