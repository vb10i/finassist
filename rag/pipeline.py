
import os
from pathlib import Path

from dotenv import load_dotenv

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import ToolMessage

from agent.tools import TOOLS


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

MAX_TOOL_ROUNDS = 4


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


PROMPT = ChatPromptTemplate.from_template("""
You are FinAssist, a professional financial services assistant.

LANGUAGE:
{language_instruction}

PREVIOUS CONVERSATION:
{history}

FINANCIAL POLICY CONTEXT:
{context}

CURRENT USER QUESTION:
{question}

TOOL USAGE:

1. EMI CALCULATION:
Use calculate_emi when the user asks for an EMI or loan repayment calculation.

Required parameters:
- loan_amount
- annual_interest_rate
- tenure_months

2. LOAN ELIGIBILITY:
Use check_loan_eligibility when the user asks whether they qualify for a personal loan.

Required parameters:
- age
- monthly_income
- employment_type

3. APPLICATION STATUS:
Use check_application_status when the user asks about an application status.

Required parameter:
- application_id

MULTI-TURN CONVERSATION RULES:

- Check the previous conversation for parameters already provided.
- Remember values the user has supplied in earlier turns.
- If some parameters are missing, ask the user for only those missing parameters.
- Do not call a tool until all its required parameters are available.
- When the user supplies a missing value, combine it with previously supplied values.
- Do not invent or assume financial values.
- Do not ask again for information already provided.
- If the user changes a previously supplied value, use the latest value.

GENERAL RULES:

- Use financial policy context for policy-related questions.
- Never invent financial information.
- Eligibility checks are preliminary and do not guarantee loan approval.
- If policy information is unavailable, clearly say so.
- Give concise, conversational answers.
- Always respond in the selected language.

After executing a tool, explain its result naturally to the user.

YOUR RESPONSE:
""")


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

    llm_with_tools = llm.bind_tools(TOOLS)

    return retriever, llm_with_tools


def execute_tool_calls(response):

    tool_map = {
        tool.name: tool
        for tool in TOOLS
    }

    tool_messages = []

    for tool_call in response.tool_calls:

        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_id = tool_call["id"]

        print(f"\n[TOOL CALLED] {tool_name}")
        print(f"[TOOL ARGUMENTS] {tool_args}")

        if tool_name not in tool_map:
            result = f"Unknown tool: {tool_name}"

        else:
            try:
                result = tool_map[tool_name].invoke(tool_args)

            except Exception as error:
                result = f"Tool execution failed: {str(error)}"

        print(f"[TOOL RESULT] {result}")

        tool_messages.append(
            ToolMessage(
                content=str(result),
                tool_call_id=tool_id
            )
        )

    return tool_messages


def generate_answer(
    question,
    language,
    history,
    retriever,
    llm_with_tools
):

    retrieval_query = question

    if history:
        retrieval_query = (
            history + "\nCurrent question: " + question
        )

    docs = retriever.invoke(retrieval_query)

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    prompt_messages = PROMPT.format_messages(
        language_instruction=LANGUAGES[language]["instruction"],
        history=history if history else "No previous conversation.",
        context=context if context else "No relevant policy information found.",
        question=question
    )

    response = llm_with_tools.invoke(prompt_messages)

    tool_rounds = 0

    while response.tool_calls and tool_rounds < MAX_TOOL_ROUNDS:

        prompt_messages.append(response)

        tool_messages = execute_tool_calls(response)

        prompt_messages.extend(tool_messages)

        response = llm_with_tools.invoke(prompt_messages)

        tool_rounds += 1

    if response.tool_calls:
        return (
            "I couldn't complete that request. "
            "Please try again."
        )

    content = response.content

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
