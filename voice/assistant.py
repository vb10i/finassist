
import os
import time
import asyncio
from pathlib import Path

import sounddevice as sd
import numpy as np
import pygame
import edge_tts

from dotenv import load_dotenv
from faster_whisper import WhisperModel

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate


# Configuration
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

SAMPLE_RATE = 16000
DURATION = 8
VOICE = "en-US-AriaNeural"


# Initialize Whisper
print("Loading Whisper...")
whisper = WhisperModel(
    "base",
    device="cpu",
    compute_type="int8"
)


# Initialize embeddings and ChromaDB
print("Connecting to knowledge base...")

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

vectorstore = Chroma(
    collection_name="finassist_knowledge",
    persist_directory=str(BASE_DIR / "chroma_db"),
    embedding_function=embeddings
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)


# Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    timeout=30,
    max_retries=1
)


# Prompt
prompt = ChatPromptTemplate.from_template("""
You are FinAssist, a professional financial services voice assistant.

Answer using only the provided context.

Rules:
- Answer directly and concisely.
- Use simple conversational language.
- Keep answers to 1-3 sentences.
- Never invent information.
- If the answer is unavailable, say you don't have that information.

Context:
{context}

Question:
{question}

Answer:
""")

chain = prompt | llm


# Extract text from Gemini response
def extract_text(content):
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return " ".join(
            block["text"]
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
        )

    return str(content)


# Record microphone audio
def record_audio():
    input("\nPress ENTER to speak...")

    print(f"Listening for {DURATION} seconds...")

    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )

    sd.wait()

    return audio.flatten()


# Convert speech to text
def transcribe(audio):
    segments, info = whisper.transcribe(
        audio,
        language="en",
        vad_filter=True
    )

    return " ".join(
        segment.text.strip() for segment in segments
    ).strip()


# Generate spoken response
async def speak(text):
    communicate = edge_tts.Communicate(
        text,
        VOICE
    )

    output_file = BASE_DIR / "voice" / "response.mp3"

    await communicate.save(str(output_file))

    pygame.mixer.music.load(str(output_file))
    pygame.mixer.music.play()

    while pygame.mixer.music.get_busy():
        await asyncio.sleep(0.1)

    pygame.mixer.music.unload()


# Main voice assistant
def main():
    pygame.mixer.init()

    print("\n================================")
    print("       FINASSIST VOICE")
    print("================================")
    print("Ask your financial questions.")
    print("Say 'exit' to stop.\n")

    while True:

        # 1. Record
        audio = record_audio()

        # 2. Transcribe
        print("\nTranscribing...")
        question = transcribe(audio)

        if not question:
            print("Didn't catch that. Try again.")
            continue

        print(f"\nYou: {question}")

        if question.lower() in ["exit", "quit", "stop"]:
            print("FinAssist: Goodbye!")
            break

        # 3. Retrieve context
        print("\nSearching knowledge base...")

        try:
            docs = retriever.invoke(question)

            context = "\n\n".join(
                doc.page_content for doc in docs
            )

            # 4. Generate response
            print("Generating response...")

            response = chain.invoke({
                "context": context,
                "question": question
            })

            answer = extract_text(response.content)

            # 5. Display and speak
            print(f"\nFinAssist: {answer}")

            print("\nSpeaking...")
            asyncio.run(speak(answer))

        except Exception as e:
            print(f"\nError: {type(e).__name__}: {e}")

    pygame.mixer.quit()


if __name__ == "__main__":
    main()
