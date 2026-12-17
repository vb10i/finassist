
from langchain_core.tools import tool


# Mock application database.
# These records are only for development and testing.

APPLICATIONS = {
    "FA1001": {
        "applicant": "Rahul",
        "status": "Under Review",
        "message": "Your application is currently being reviewed."
    },
    "FA1002": {
        "applicant": "Priya",
        "status": "Approved",
        "message": "Your loan application has been approved."
    },
    "FA1003": {
        "applicant": "Aman",
        "status": "Rejected",
        "message": "Your application was not approved."
    },
    "FA1004": {
        "applicant": "Neha",
        "status": "Documents Required",
        "message": "Please submit the pending documents to continue processing."
    }
}


@tool
def calculate_emi(
    loan_amount: float,
    annual_interest_rate: float,
    tenure_months: int
) -> str:
    """
    Calculate the monthly EMI for a personal loan.

    Args:
        loan_amount: Principal loan amount in INR.
        annual_interest_rate: Annual interest rate in percentage.
        tenure_months: Loan repayment period in months.
    """

    if loan_amount <= 0:
        return "Error: Loan amount must be greater than zero."

    if annual_interest_rate < 0:
        return "Error: Interest rate cannot be negative."

    if tenure_months <= 0:
        return "Error: Tenure must be greater than zero."

    monthly_rate = annual_interest_rate / (12 * 100)

    if monthly_rate == 0:
        emi = loan_amount / tenure_months
    else:
        emi = (
            loan_amount
            * monthly_rate
            * (1 + monthly_rate) ** tenure_months
            / ((1 + monthly_rate) ** tenure_months - 1)
        )

    total_payment = emi * tenure_months
    total_interest = total_payment - loan_amount

    return (
        f"Loan Amount: Rs. {loan_amount:,.2f}\n"
        f"Monthly EMI: Rs. {emi:,.2f}\n"
        f"Total Interest: Rs. {total_interest:,.2f}\n"
        f"Total Repayment: Rs. {total_payment:,.2f}\n"
        f"Tenure: {tenure_months} months"
    )


@tool
def check_loan_eligibility(
    age: int,
    monthly_income: float,
    employment_type: str
) -> str:
    """
    Check basic personal loan eligibility using FinAssist's policy.

    Args:
        age: Applicant's age in years.
        monthly_income: Applicant's monthly income in INR.
        employment_type: Either salaried or self-employed.
    """

    if age < 0 or monthly_income < 0:
        return "Invalid applicant details."

    employment_type = employment_type.strip().lower()

    if employment_type not in ["salaried", "self-employed"]:
        return (
            "Unsupported employment type. "
            "Choose salaried or self-employed."
        )

    reasons = []

    if age < 21:
        reasons.append("Applicant must be at least 21 years old.")

    if monthly_income < 25000:
        reasons.append(
            "Minimum monthly income required is Rs. 25,000."
        )

    if reasons:
        return (
            "Applicant does not meet the basic eligibility criteria.\n"
            + "\n".join(reasons)
        )

    return (
        "Applicant meets the basic eligibility criteria "
        "based on the available policy.\n"
        f"Age: {age}\n"
        f"Monthly Income: Rs. {monthly_income:,.2f}\n"
        f"Employment Type: {employment_type.title()}\n"
        "Final approval remains subject to credit assessment "
        "and document verification."
    )


@tool
def check_application_status(application_id: str) -> str:
    """
    Check the status of a loan application using its application ID.

    Args:
        application_id: The applicant's application ID, e.g. FA1001.
    """

    application_id = application_id.strip().upper()

    if not application_id:
        return "Please provide a valid application ID."

    application = APPLICATIONS.get(application_id)

    if not application:
        return (
            f"No application found for ID {application_id}. "
            "Please verify the application ID."
        )

    return (
        f"Application ID: {application_id}\n"
        f"Applicant: {application['applicant']}\n"
        f"Status: {application['status']}\n"
        f"Details: {application['message']}"
    )


TOOLS = [
    calculate_emi,
    check_loan_eligibility,
    check_application_status
]
