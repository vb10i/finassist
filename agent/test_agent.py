
from rag.pipeline import load_rag, generate_answer


retriever, llm_with_tools = load_rag()


def ask(question, history=""):

    print("\n" + "=" * 55)
    print("USER:", question)

    answer = generate_answer(
        question=question,
        language="English",
        history=history,
        retriever=retriever,
        llm_with_tools=llm_with_tools
    )

    print("\nFINASSIST:", answer)

    return answer


# TEST 1: EMI calculation
ask(
    "Calculate EMI for a loan of 5 lakh rupees "
    "at 10.5 percent annual interest for 36 months."
)


# TEST 2: Eligibility
ask(
    "I am 22 years old, earn 35000 rupees monthly "
    "and work as a salaried employee. Am I eligible?"
)


# TEST 3: Application status
ask(
    "Can you check the status of my application FA1001?"
)


# TEST 4: Missing information
first_answer = ask(
    "Calculate my EMI."
)


# TEST 5: Continue the previous conversation
ask(
    "The loan amount is 5 lakh rupees.",
    history=(
        "User: Calculate my EMI.\n"
        f"FinAssist: {first_answer}"
    )
)
