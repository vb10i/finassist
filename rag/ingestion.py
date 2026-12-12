
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

DOCUMENT_PATH = (
    BASE_DIR
    / "documents"
    / "policies"
    / "personal_loan_policy.txt"
)

DB_DIRECTORY = BASE_DIR / "chroma_db"

COLLECTION_NAME = "finassist_knowledge"


# --------------------------------------------------
# 2. LOAD DOCUMENT
# --------------------------------------------------

print("Loading financial policy document...")

if not DOCUMENT_PATH.exists():
    raise FileNotFoundError(
        f"Document not found: {DOCUMENT_PATH}"
    )

loader = TextLoader(
    str(DOCUMENT_PATH),
    encoding="utf-8"
)

documents = loader.load()

print(f"Successfully loaded {len(documents)} document(s).")


# --------------------------------------------------
# 3. SPLIT DOCUMENT INTO CHUNKS
# --------------------------------------------------

print("Splitting document into chunks...")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_documents(documents)

print(f"Total chunks created: {len(chunks)}")


# --------------------------------------------------
# 4. INITIALIZE GEMINI EMBEDDINGS
# --------------------------------------------------

print("Initializing Gemini embeddings...")

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)


# --------------------------------------------------
# 5. STORE VECTORS IN CHROMADB
# --------------------------------------------------

print("Creating vector database...")

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name=COLLECTION_NAME,
    persist_directory=str(DB_DIRECTORY)
)


# --------------------------------------------------
# 6. COMPLETION
# --------------------------------------------------

print("\nIngestion completed successfully!")
print(f"Documents processed: {len(documents)}")
print(f"Chunks stored: {len(chunks)}")
print(f"Database location: {DB_DIRECTORY}")
