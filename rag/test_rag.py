
from pathlib import Path
from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# 1. Initialize the same embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

# 2. Connect to existing ChromaDB
vectorstore = Chroma(
    collection_name="finassist_knowledge",
    persist_directory=str(BASE_DIR / "chroma_db"),
    embedding_function=embeddings
)

# 3. Create retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# 4. Ask a question
question = input("\nAsk FinAssist: ")

# 5. Retrieve relevant chunks
results = retriever.invoke(question)

# 6. Display retrieved information
print("\n--- RETRIEVED DOCUMENTS ---")

for i, doc in enumerate(results, start=1):
    print(f"\nChunk {i}:")
    print(doc.page_content)

    print("\nMetadata:")
    print(doc.metadata)
