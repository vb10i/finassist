
import os
import time
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    max_retries=0,
    timeout=60
)

print("Testing Gemini directly...")

start = time.perf_counter()

try:
    response = llm.invoke("Reply with only: Hello from FinAssist")

    print("\nResponse:")
    if isinstance(response.content, str):
        print(response.content)
    else:
        for block in response.content:
            if isinstance(block, dict) and block.get("type") == "text":
                print(block["text"])

    print(f"\nTime taken: {time.perf_counter() - start:.2f} seconds")

except Exception as e:
    print(f"\nError: {type(e).__name__}: {e}")
    print(f"Time taken: {time.perf_counter() - start:.2f} seconds")
