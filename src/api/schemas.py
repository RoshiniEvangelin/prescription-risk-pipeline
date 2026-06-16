"""src/api/schemas.py — Pydantic request/response models."""

from pydantic import BaseModel, Field
from typing import Literal, Optional


class PatientProfile(BaseModel):
    age: int = Field(..., ge=0, le=120)
    weight_kg: Optional[float] = Field(None, ge=1, le=300)
    num_conditions: int = Field(0, ge=0)
    renal_severity: int = Field(0, ge=0, le=4, description="0=normal, 1=mild, 2=moderate, 3=severe, 4=dialysis")
    hepatic_severity: int = Field(0, ge=0, le=3, description="0=normal, 1=mild, 2=moderate, 3=severe")
    has_allergy: bool = False
    allergy_matches_drug: bool = False

    model_config = {"json_schema_extra": {"example": {
        "age": 72, "weight_kg": 68, "num_conditions": 3,
        "renal_severity": 1, "hepatic_severity": 0,
        "has_allergy": True, "allergy_matches_drug": False
    }}}


class PrescriptionData(BaseModel):
    drug_name: str
    drug_class: str = Field(..., description="e.g. anticoagulant, antidiabetic, antibiotic")
    dose_mg: float = Field(..., gt=0)
    dose_ratio: float = Field(..., gt=0, description="dose / max_safe_dose")
    is_overdose: bool = False
    route: Literal["oral", "iv", "im", "subcutaneous", "topical", "inhaled"] = "oral"
    frequency_per_day: float = Field(1.0, gt=0)
    num_concurrent_drugs: int = Field(0, ge=0)
    has_known_interaction: bool = False
    interaction_severity: int = Field(0, ge=0, le=4)
    drug_class_overlap: bool = False

    model_config = {"json_schema_extra": {"example": {
        "drug_name": "warfarin", "drug_class": "anticoagulant",
        "dose_mg": 10.0, "dose_ratio": 0.667, "is_overdose": False,
        "route": "oral", "frequency_per_day": 1,
        "num_concurrent_drugs": 3, "has_known_interaction": True,
        "interaction_severity": 3, "drug_class_overlap": False
    }}}


class PredictRequest(BaseModel):
    patient: PatientProfile
    prescription: PrescriptionData

    def to_feature_dict(self) -> dict:
        return {**self.patient.model_dump(), **self.prescription.model_dump()}


class CheckResult(BaseModel):
    category: str
    status: Literal["PASS", "WARNING", "DANGER"]
    finding: str
    explanation: str
    suggestion: Optional[str] = None


class PredictResponse(BaseModel):
    risk_level: Literal["SAFE", "LOW", "MODERATE", "HIGH", "CRITICAL"]
    risk_score: float
    confidence: float
    needs_review: bool
    probabilities: dict[str, float]
    model_votes: dict[str, str]
    latency_ms: float


class ExplanationResult(BaseModel):
    overall_summary: str
    checks: list[CheckResult]
    disclaimer: str


class PredictWithExplainResponse(PredictResponse):
    explanation: Optional[ExplanationResult] = None


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    version: str
