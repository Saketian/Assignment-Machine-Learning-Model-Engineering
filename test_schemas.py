import pytest
from pydantic import ValidationError

from src.serving.schemas import CustomerPayload

VALID = dict(CreditScore=650, Geography="France", Gender="Female", Age=40,
             Tenure=5, Balance=50000.0, NumOfProducts=2, HasCrCard=1,
             IsActiveMember=1, EstimatedSalary=70000.0)


def test_valid_payload_accepted():
    assert CustomerPayload(**VALID).Age == 40


@pytest.mark.parametrize("field,bad", [
    ("CreditScore", 900), ("Age", 5), ("Tenure", 40), ("Balance", -1.0),
    ("NumOfProducts", 9), ("HasCrCard", 2), ("Geography", "Moon_Base"),
    ("Gender", "Other"),
])
def test_invalid_values_rejected(field, bad):
    with pytest.raises(ValidationError):
        CustomerPayload(**{**VALID, field: bad})


def test_missing_field_rejected():
    payload = {k: v for k, v in VALID.items() if k != "Age"}
    with pytest.raises(ValidationError):
        CustomerPayload(**payload)
