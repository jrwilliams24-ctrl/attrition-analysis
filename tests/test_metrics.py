import pandas as pd
from src.load_data import clean_employee_data, REQUIRED_COLUMNS
from src.metrics import (
    attrition_rate,
    attrition_by_department,
    attrition_by_travel,
    satisfaction_summary,
)


def test_attrition_rate_returns_expected_percent():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["Sales", "Sales", "HR", "HR"],
            "attrition": ["Yes", "No", "No", "Yes"],
        }
    )
    assert attrition_rate(df) == 50.0


def test_attrition_by_department_returns_expected_columns():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["Sales", "Sales", "HR", "HR"],
            "attrition": ["Yes", "No", "No", "Yes"],
        }
    )
    result = attrition_by_department(df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_satisfaction_summary_rate_is_within_each_group():
    # Level 1: 1 of 2 leave (50%). Level 4: 1 of 4 leave (25%).
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "job_satisfaction": [1, 1, 4, 4, 4, 4],
            "attrition": ["Yes", "No", "Yes", "No", "No", "No"],
        }
    )
    result = satisfaction_summary(df).set_index("job_satisfaction")
    assert result.loc[1, "attrition_rate"] == 50.0
    assert result.loc[4, "attrition_rate"] == 25.0


def test_attrition_rate_empty_table_returns_zero():
    df = pd.DataFrame({"employee_id": [], "attrition": []})
    assert attrition_rate(df) == 0.0


def test_attrition_by_travel_rate_is_within_each_group():
    # Frequent: 2 of 2 leave (100%). Rarely: 1 of 4 leave (25%).
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "travel_frequency": ["Frequent", "Frequent", "Rarely", "Rarely", "Rarely", "Rarely"],
            "attrition": ["Yes", "Yes", "Yes", "No", "No", "No"],
        }
    )
    result = attrition_by_travel(df).set_index("travel_frequency")
    assert result.loc["Frequent", "attrition_rate"] == 100.0
    assert result.loc["Rarely", "attrition_rate"] == 25.0


def test_clean_drops_rows_with_blank_attrition():
    df = pd.DataFrame({col: ["x", "x", "x"] for col in REQUIRED_COLUMNS})
    df["monthly_income"] = [4000, 5000, 6000]
    df["job_satisfaction"] = [2, 3, 4]
    df["attrition"] = ["Yes", None, "no"]
    cleaned = clean_employee_data(df)
    assert len(cleaned) == 2
    assert list(cleaned["attrition"]) == ["Yes", "No"]
