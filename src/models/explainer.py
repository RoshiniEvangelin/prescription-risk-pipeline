"""
src/models/explainer.py
────────────────────────
LLM explanation layer — sits on top of the ML pipeline.

The ML model gives us WHAT the risk is (confidence-scored prediction).
This module calls Claude to explain WHY — the pharmacological mechanism,
the clinical consequence, and the suggested correction.

Design principle: the LLM is not the classifier. It's the explainer.
We pass the ML prediction as context so the LLM validates, not invents.
"""

import httpx
import json
from typing import Optional

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"

SYSTEM_PROMPT = """You are MediScript AI's clinical explanation engine.

You receive:
1. A patient profile and prescription (structured data)
2. An ML model's risk prediction (pre-computed, treat as ground truth)

Your job is to EXPLAIN the ML prediction in plain clinical language.
Do NOT re-classify. Do NOT contradict the ML risk level.
Expand on the mechanism behind each identified risk.

Return ONLY valid JSON (no markdown, no preamble):
{
  "overall_summary": "one sentence plain-English summary consistent with the ML risk level",
  "checks": [
    {
      "category": "Dosage" | "Drug Interaction" | "Contraindication" | "Renal/Hepatic" | "Allergy" | "Route",
      "status": "PASS" | "WARNING" | "DANGER",
      "finding": "short label (5 words max)",
      "explanation": "clinical mechanism in plain English — specific, not generic",
      "suggestion": "corrective action or null if PASS"
    }
  ],
  "disclaimer": "This is an AI-assisted analysis. A licensed pharmacist or physician must review before any clinical decision."
}

Be medically accurate. Cite real mechanisms (e.g. CYP2C9 inhibition, QTc prolongation).
"""


async def generate_explanation(
    patient: dict,
    prescription: dict,
    ml_result: dict,
    api_key: str,
) -> Optional[dict]:
    """
    Calls Claude to generate a clinical explanation of the ML prediction.
    Returns parsed JSON dict or None on failure.
    """

    user_content = f"""
ML Model Prediction (treat as ground truth):
- Risk level: {ml_result['risk_level']}
- Risk score: {ml_result['risk_score']} (0=safe, 1=critical)
- Confidence: {ml_result['confidence']:.0%}
- Model votes: {ml_result['model_votes']}

Patient:
- Age: {patient.get('age')} years, Weight: {patient.get('weight_kg', 'unknown')} kg
- Active conditions: {patient.get('num_conditions', 0)}
- Renal severity: {patient.get('renal_severity', 0)}/4
- Hepatic severity: {patient.get('hepatic_severity', 0)}/3
- Allergy present: {patient.get('has_allergy', False)}
- Allergy matches drug: {patient.get('allergy_matches_drug', False)}

Prescription:
- Drug: {prescription.get('drug_name')} ({prescription.get('drug_class')})
- Dose ratio: {prescription.get('dose_ratio', 1.0):.2f} of maximum safe dose
- Route: {prescription.get('route')}
- Frequency: {prescription.get('frequency_per_day')} times/day
- Concurrent drugs: {prescription.get('num_concurrent_drugs', 0)}
- Known interaction severity: {prescription.get('interaction_severity', 0)}/4
- Drug class overlap: {prescription.get('drug_class_overlap', False)}

Generate a clinical explanation for this {ml_result['risk_level']} risk prediction.
""".strip()

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                ANTHROPIC_API_URL,
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                },
                json={
                    "model": "claude-sonnet-4-20250514",
                    "max_tokens": 1000,
                    "system": SYSTEM_PROMPT,
                    "messages": [{"role": "user", "content": user_content}],
                }
            )
            response.raise_for_status()
            data = response.json()
            raw = "".join(b.get("text", "") for b in data.get("content", []))
            clean = raw.replace("```json", "").replace("```", "").strip()
            return json.loads(clean)
    except Exception as e:
        print(f"LLM explanation failed: {e}")
        return None
