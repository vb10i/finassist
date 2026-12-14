
from pathlib import Path
from dotenv import load_dotenv
import os
import time

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

# 1. Configuration
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

print("Initializing FinAssist...")

# 2. Load embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    request_timeout=30
)

# 3. Connect to ChromaDB
vectorstore = Chroma(
    collection_name="finassist_knowledge",
    persist_directory=str(BASE_DIR / "chroma_db"),
    embedding_function=embeddings
)

# 4. Create retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# 5. Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    timeout=30,
    max_retries=0
)

# 6. Define prompt
prompt = ChatPromptTemplate.from_template("""
You are FinAssist, a professional financial services assistant.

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

# 7. Ask user
question = input("\nAsk FinAssist: ")

# 8. Retrieve relevant chunks
print("\nRetrieving relevant information...")

start = time.perf_counter()

try:
    docs = retriever.invoke(question)
    retrieval_time = time.perf_counter() - start

    print(f"Retrieval completed in {retrieval_time:.2f} seconds")
    print(f"Relevant chunks found: {len(docs)}")

except Exception as e:
    print(f"\nRetrieval failed: {type(e).__name__}: {e}")
    raise SystemExit(1)

context = "\n\n".join(
    doc.page_content for doc in docs
)

# 9. Generate answer
print("\nGenerating answer...")

start = time.perf_counter()

try:
    response = chain.invoke({
        "context": context,
        "question": question
    })

    llm_time = time.perf_counter() - start
    print(f"Generation completed in {llm_time:.2f} seconds")

except Exception as e:
    print(f"\nGemini generation failed: {type(e).__name__}: {e}")
    raise SystemExit(1)

# 10. Display answer
print("\nFinAssist:")

if isinstance(response.content, str):
    print(response.content)
else:
    for block in response.content:
        if isinstance(block, dict) and block.get("type") == "text":
            print(block["text"])

print(f"\nTotal response time: {retrieval_time + llm_time:.2f} seconds")
