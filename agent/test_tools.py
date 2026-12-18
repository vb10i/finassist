
from agent.tools import (
    calculate_emi,
    check_loan_eligibility
)


print("\n========== EMI TEST ==========\n")

result = calculate_emi.invoke({
    "loan_amount": 500000,
    "annual_interest_rate": 10.5,
    "tenure_months": 36
})

print(result)


print("\n========== ELIGIBILITY TEST ==========\n")

result = check_loan_eligibility.invoke({
    "age": 21,
    "monthly_income": 35000,
    "employment_type": "salaried"
})

print(result)
