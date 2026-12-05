"""Pydantic request / response schemas for the online API."""
from typing import Literal

from pydantic import BaseModel, Field


class CustomerPayload(BaseModel):
    CreditScore: int = Field(..., ge=300, le=850)
    Geography: Literal["France", "Spain", "Germany"]
    Gender: Literal["Female", "Male"]
    Age: int = Field(..., ge=18, le=120)
    Tenure: int = Field(..., ge=0, le=10)
    Balance: float = Field(..., ge=0.0)
    NumOfProducts: int = Field(..., ge=1, le=4)
    HasCrCard: int = Field(..., ge=0, le=1)
    IsActiveMember: int = Field(..., ge=0, le=1)
    EstimatedSalary: float = Field(..., ge=0.0)


class PredictionResponse(BaseModel):
    churn_prediction: int
    churn_probability: float
    model_version: str
