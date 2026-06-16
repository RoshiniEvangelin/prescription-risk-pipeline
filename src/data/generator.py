"""
src/data/generator.py
─────────────────────
Generates clinically realistic synthetic prescription data for training.

Uses FDA FAERS statistics and DrugBank interaction rules to produce
labeled samples without requiring access to real EHR data (HIPAA-safe).

Usage:
    python src/data/generator.py --samples 10000 --output data/processed/
"""

import argparse
import json
import random
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

random.seed(42)
np.random.seed(42)


# ── Drug Database (subset of DrugBank / FDA labeling) ─────────────────────────

DRUGS = {
    "warfarin":    {"class": "anticoagulant", "max_dose_mg": 15,  "renal_risk": False, "hepatic_risk": True},
    "metformin":   {"class": "antidiabetic",  "max_dose_mg": 2000, "renal_risk": True,  "hepatic_risk": False},
    "amoxicillin": {"class": "antibiotic",    "max_dose_mg": 875,  "renal_risk": False, "hepatic_risk": False},
    "lisinopril":  {"class": "ace_inhibitor", "max_dose_mg": 40,   "renal_risk": True,  "hepatic_risk": False},
    "atorvastatin":{"class": "statin",        "max_dose_mg": 80,   "renal_risk": False, "hepatic_risk": True},
    "aspirin":     {"class": "nsaid",         "max_dose_mg": 325,  "renal_risk": True,  "hepatic_risk": False},
    "digoxin":     {"class": "cardiac",       "max_dose_mg": 0.25, "renal_risk": True,  "hepatic_risk": False},
    "metoprolol":  {"class": "beta_blocker",  "max_dose_mg": 200,  "renal_risk": False, "hepatic_risk": True},
    "furosemide":  {"class": "diuretic",      "max_dose_mg": 80,   "renal_risk": True,  "hepatic_risk": False},
    "ciprofloxacin":{"class":"antibiotic",    "max_dose_mg": 500,  "renal_risk": True,  "hepatic_risk": False},
    "amlodipine":  {"class": "ccb",           "max_dose_mg": 10,   "renal_risk": False, "hepatic_risk": True},
    "omeprazole":  {"class": "ppi",           "max_dose_mg": 40,   "renal_risk": False, "hepatic_risk": False},
    "gabapentin":  {"class": "anticonvulsant","max_dose_mg": 1800, "renal_risk": True,  "hepatic_risk": False},
    "clopidogrel": {"class": "antiplatelet",  "max_dose_mg": 75,   "renal_risk": False, "hepatic_risk": True},
    "levothyroxine":{"class":"hormone",       "max_dose_mg": 0.2,  "renal_risk": False, "hepatic_risk": False},
}

# Known dangerous interactions: (drug_a, drug_b) -> severity, mechanism
INTERACTIONS = {
    ("warfarin", "aspirin"):      ("HIGH",     "Both inhibit coagulation; additive bleeding risk"),
    ("warfarin", "ciprofloxacin"):("HIGH",     "CYP2C9 inhibition increases warfarin levels"),
    ("warfarin", "clopidogrel"):  ("CRITICAL", "Dual anticoagulation / antiplatelet — major hemorrhage risk"),
    ("metformin", "furosemide"):  ("MODERATE", "Furosemide may increase metformin plasma levels"),
    ("digoxin", "furosemide"):    ("HIGH",     "Furosemide-induced hypokalemia potentiates digoxin toxicity"),
    ("aspirin", "ciprofloxacin"): ("LOW",      "Minor interaction; monitor renal function"),
    ("lisinopril", "furosemide"): ("MODERATE", "Additive hypotensive effect; first-dose hypotension risk"),
    ("clopidogrel", "omeprazole"):("MODERATE", "CYP2C19 inhibition reduces clopidogrel activation"),
    ("atorvastatin", "amlodipine"):("LOW",     "CYP3A4 competition may slightly raise statin levels"),
}

CONDITIONS = [
    "hypertension", "type_2_diabetes", "atrial_fibrillation", "heart_failure",
    "chronic_kidney_disease", "hypothyroidism", "osteoarthritis", "depression",
    "copd", "asthma", "epilepsy", "hyperlipidemia", "obesity", "gerd",
]

ALLERGIES = ["none", "penicillin", "sulfa", "nsaids", "codeine", "latex"]
RENAL_LEVELS = ["normal", "mild_impairment", "moderate_impairment", "severe_impairment", "dialysis"]
HEPATIC_LEVELS = ["normal", "mild_impairment", "moderate_impairment", "severe_impairment"]
ROUTES = ["oral", "iv", "im", "subcutaneous", "topical", "inhaled"]
FREQUENCIES = ["once_daily", "twice_daily", "three_times_daily", "every_8h", "every_6h", "once_weekly"]

RISK_LABELS = ["SAFE", "LOW", "MODERATE", "HIGH", "CRITICAL"]


@dataclass
class PrescriptionSample:
    # Patient features
    age: int
    weight_kg: float
    num_conditions: int
    has_renal_impairment: bool
    renal_severity: int        # 0=normal, 1=mild, 2=moderate, 3=severe, 4=dialysis
    has_hepatic_impairment: bool
    hepatic_severity: int      # 0=normal ... 3=severe
    has_allergy: bool
    allergy_matches_drug: bool

    # Prescription features
    drug_name: str
    drug_class: str
    dose_mg: float
    dose_ratio: float          # dose / max_safe_dose
    is_overdose: bool
    route: str
    frequency_per_day: float
    num_concurrent_drugs: int

    # Interaction features
    has_known_interaction: bool
    interaction_severity: int  # 0=none, 1=low, 2=moderate, 3=high, 4=critical
    drug_class_overlap: bool   # concurrent drug same class

    # Labels
    risk_level: str            # SAFE / LOW / MODERATE / HIGH / CRITICAL
    risk_score: float          # 0.0 - 1.0 continuous
    has_dosage_error: bool
    has_interaction: bool
    has_contraindication: bool


def compute_risk(sample_data: dict) -> tuple[str, float, bool, bool, bool]:
    """Rule-based risk labeler — acts as ground truth for training."""
    score = 0.0
    has_dosage_error = False
    has_interaction = False
    has_contraindication = False

    # Dosage
    if sample_data["dose_ratio"] > 1.5:
        score += 0.5; has_dosage_error = True
    elif sample_data["dose_ratio"] > 1.1:
        score += 0.25; has_dosage_error = True

    # Interaction
    isev = sample_data["interaction_severity"]
    if isev == 4: score += 0.6; has_interaction = True
    elif isev == 3: score += 0.4; has_interaction = True
    elif isev == 2: score += 0.2; has_interaction = True
    elif isev == 1: score += 0.05; has_interaction = True

    # Renal contraindication
    drug_info = DRUGS.get(sample_data["drug_name"], {})
    if drug_info.get("renal_risk") and sample_data["renal_severity"] >= 2:
        score += 0.35; has_contraindication = True
    if drug_info.get("renal_risk") and sample_data["renal_severity"] >= 3:
        score += 0.25

    # Hepatic contraindication
    if drug_info.get("hepatic_risk") and sample_data["hepatic_severity"] >= 2:
        score += 0.3; has_contraindication = True

    # Allergy
    if sample_data["allergy_matches_drug"]:
        score += 0.8; has_contraindication = True

    # Age adjustment
    if sample_data["age"] >= 75:
        score *= 1.2
    elif sample_data["age"] >= 65:
        score *= 1.1

    score = min(score, 1.0)

    if score < 0.05:   risk = "SAFE"
    elif score < 0.25: risk = "LOW"
    elif score < 0.5:  risk = "MODERATE"
    elif score < 0.75: risk = "HIGH"
    else:              risk = "CRITICAL"

    return risk, round(score, 4), has_dosage_error, has_interaction, has_contraindication


def generate_sample() -> PrescriptionSample:
    drug_name = random.choice(list(DRUGS.keys()))
    drug_info = DRUGS[drug_name]
    max_dose = drug_info["max_dose_mg"]

    # Mostly safe prescriptions, some dangerous ones
    dose_ratio = np.random.choice(
        [np.random.uniform(0.1, 0.9),   # safe dose
         np.random.uniform(0.9, 1.1),   # borderline
         np.random.uniform(1.1, 2.0)],  # overdose
        p=[0.65, 0.20, 0.15]
    )
    dose_mg = round(max_dose * dose_ratio, 2)

    renal_sev = np.random.choice([0,1,2,3,4], p=[0.55, 0.20, 0.14, 0.07, 0.04])
    hepatic_sev = np.random.choice([0,1,2,3], p=[0.65, 0.20, 0.10, 0.05])

    # Concurrent drugs — pick 0–5 others
    n_concurrent = random.randint(0, 5)
    concurrent_drugs = random.sample([d for d in DRUGS if d != drug_name], min(n_concurrent, len(DRUGS)-1))

    # Check interactions
    interaction_severity = 0
    for other in concurrent_drugs:
        key = tuple(sorted([drug_name, other]))
        if key in INTERACTIONS:
            sev_str = INTERACTIONS[key][0]
            sev_map = {"LOW":1,"MODERATE":2,"HIGH":3,"CRITICAL":4}
            interaction_severity = max(interaction_severity, sev_map.get(sev_str, 0))

    # Drug class overlap
    drug_class_overlap = any(DRUGS[c]["class"] == drug_info["class"] for c in concurrent_drugs)

    # Allergy
    allergy = random.choice(ALLERGIES)
    has_allergy = allergy != "none"
    # Simple heuristic: penicillin allergy + amoxicillin = match
    allergy_matches = (allergy == "penicillin" and drug_name == "amoxicillin") or \
                      (allergy == "nsaids" and drug_name == "aspirin")

    freq_map = {"once_daily":1,"twice_daily":2,"three_times_daily":3,
                "every_8h":3,"every_6h":4,"once_weekly":1/7}
    freq_key = random.choice(FREQUENCIES)

    age = random.randint(18, 90)
    weight = round(random.uniform(45, 130), 1)
    n_conditions = random.randint(0, 6)

    raw = {
        "age": age, "dose_ratio": dose_ratio,
        "drug_name": drug_name, "interaction_severity": interaction_severity,
        "renal_severity": renal_sev, "hepatic_severity": hepatic_sev,
        "allergy_matches_drug": allergy_matches,
    }
    risk, score, dosage_err, interact, contraind = compute_risk(raw)

    return PrescriptionSample(
        age=age, weight_kg=weight,
        num_conditions=n_conditions,
        has_renal_impairment=renal_sev > 0, renal_severity=renal_sev,
        has_hepatic_impairment=hepatic_sev > 0, hepatic_severity=hepatic_sev,
        has_allergy=has_allergy, allergy_matches_drug=allergy_matches,
        drug_name=drug_name, drug_class=drug_info["class"],
        dose_mg=dose_mg, dose_ratio=round(dose_ratio, 4),
        is_overdose=dose_ratio > 1.1,
        route=random.choice(ROUTES),
        frequency_per_day=freq_map[freq_key],
        num_concurrent_drugs=n_concurrent,
        has_known_interaction=interaction_severity > 0,
        interaction_severity=interaction_severity,
        drug_class_overlap=drug_class_overlap,
        risk_level=risk, risk_score=score,
        has_dosage_error=dosage_err,
        has_interaction=interact,
        has_contraindication=contraind,
    )


def generate_dataset(n: int, output_dir: Path):
    print(f"Generating {n:,} synthetic prescription samples...")
    samples = [asdict(generate_sample()) for _ in range(n)]
    df = pd.DataFrame(samples)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Train / val / test split: 70 / 15 / 15
    idx = np.random.permutation(len(df))
    train_end = int(0.70 * len(df))
    val_end   = int(0.85 * len(df))

    df.iloc[idx[:train_end]].to_csv(output_dir / "train.csv", index=False)
    df.iloc[idx[train_end:val_end]].to_csv(output_dir / "val.csv", index=False)
    df.iloc[idx[val_end:]].to_csv(output_dir / "test.csv", index=False)

    print(f"  Train: {train_end:,} samples → data/processed/train.csv")
    print(f"  Val:   {val_end-train_end:,} samples → data/processed/val.csv")
    print(f"  Test:  {len(df)-val_end:,} samples → data/processed/test.csv")

    # Label distribution
    print("\nLabel distribution (full dataset):")
    print(df["risk_level"].value_counts().to_string())

    # Save metadata
    meta = {
        "total_samples": len(df),
        "features": list(df.columns),
        "label_distribution": df["risk_level"].value_counts().to_dict(),
        "drugs": list(DRUGS.keys()),
        "interactions_defined": len(INTERACTIONS),
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nDataset generation complete.")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--output", type=str, default="data/processed")
    args = parser.parse_args()
    generate_dataset(args.samples, Path(args.output))
