
from pathlib import Path
from dotenv import load_dotenv

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

# 1. Configuration
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# 2. Load embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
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
    model="gemini-4-hydrogen"
)

# 6. Define prompt template
prompt = ChatPromptTemplate.from_template("""
You are FinAssist, a professional financial services
voice assistant.

Answer the user's question using the provided context.

STRICT INSTRUCTIONS:
- Give a direct and concise answer.
- Answer only what the user has asked.
- Do not repeat the entire document.
- Do not list unrelated policies.
- Use simple, natural conversational language.
- Keep answers to 1-3 sentences whenever possible.
- Never invent information.
- If the answer is unavailable in the context,
  say that you don't have that information.

Context:
{context}

User question:
{question}

Your answer:
""")

# 7. Ask user
question = input("\nAsk FinAssist: ")

# 8. Retrieve relevant chunks
docs = retriever.invoke(question)

context = "\n\n".join(
    doc.page_content for doc in docs
)

# 9. Generate answer
chain = prompt | llm

response = chain.invoke({
    "context": context,
    "question": question
})

# 10. Display clean response
print("\nFinAssist:")

if isinstance(response.content, str):
    print(response.content)
else:
    for block in response.content:
        if isinstance(block, dict) and block.get("type") == "text":
            print(block["text"])


