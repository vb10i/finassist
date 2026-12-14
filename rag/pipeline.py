
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


LANGUAGES = {
    "English": {
        "code": "en",
        "instruction": "Respond entirely in natural English."
    },
    "Hindi": {
        "code": "hi",
        "instruction": (
            "Respond entirely in natural Hindi using Devanagari script. "
            "Keep financial terms understandable."
        )
    }
}


def load_rag():
    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing from .env")

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )

    vectorstore = Chroma(
        collection_name="finassist_knowledge",
        persist_directory=str(BASE_DIR / "chroma_db"),
        embedding_function=embeddings
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=api_key,
        timeout=30,
        max_retries=1
    )

    prompt = ChatPromptTemplate.from_template("""
You are FinAssist, a professional financial services assistant.

LANGUAGE:
{language_instruction}

STRICT RULES:
- Answer using the provided financial policy context.
- Use previous conversation only to understand follow-up questions.
- Never invent financial information.
- If the requested information is unavailable in the context, say so.
- Give direct, concise answers.
- Keep answers conversational and natural.
- Do not unnecessarily repeat previous answers.

PREVIOUS CONVERSATION:
{history}

FINANCIAL POLICY CONTEXT:
{context}

CURRENT USER QUESTION:
{question}

YOUR RESPONSE:
""")

    chain = prompt | llm

    return retriever, chain


def generate_answer(question, language, history, retriever, chain):
    retrieval_query = question

    if history:
        retrieval_query = (
            history + "\nCurrent question: " + question
        )

    docs = retriever.invoke(retrieval_query)

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    response = chain.invoke({
        "language_instruction": LANGUAGES[language]["instruction"],
        "history": history if history else "No previous conversation.",
        "context": context,
        "question": question
    })

    content = response.content

    if isinstance(content, str):
        return content

    return " ".join(
        block["text"]
        for block in content
        if isinstance(block, dict)
        and block.get("type") == "text"
    )
