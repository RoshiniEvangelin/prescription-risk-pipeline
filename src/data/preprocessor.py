"""
src/data/preprocessor.py
─────────────────────────
Feature engineering pipeline for MediScript AI.

Transforms raw prescription data into ML-ready feature vectors.
Handles both the synthetic training data and real inference inputs.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
import joblib
from typing import Union


RISK_ORDER = {"SAFE": 0, "LOW": 1, "MODERATE": 2, "HIGH": 3, "CRITICAL": 4}

NUMERICAL_FEATURES = [
    "age", "weight_kg", "dose_ratio", "dose_mg",
    "num_conditions", "num_concurrent_drugs", "frequency_per_day",
    "renal_severity", "hepatic_severity", "interaction_severity",
]

BINARY_FEATURES = [
    "has_renal_impairment", "has_hepatic_impairment", "has_allergy",
    "allergy_matches_drug", "is_overdose", "has_known_interaction",
    "drug_class_overlap",
]

CATEGORICAL_FEATURES = ["drug_class", "route"]

TARGET_COL = "risk_level"
TASK_COLS  = ["has_dosage_error", "has_interaction", "has_contraindication"]  # multi-label


class MediScriptPreprocessor:
    """
    End-to-end feature engineering + normalization pipeline.

    Fits on training data, transforms train/val/test consistently.
    Saves to disk so inference uses identical transforms.
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders: dict[str, LabelEncoder] = {}
        self.feature_names: list[str] = []
        self.fitted = False

    def fit(self, df: pd.DataFrame) -> "MediScriptPreprocessor":
        # Fit scaler on numerical
        self.scaler.fit(df[NUMERICAL_FEATURES].fillna(0))

        # Fit label encoders on categorical
        for col in CATEGORICAL_FEATURES:
            le = LabelEncoder()
            le.fit(df[col].astype(str))
            self.label_encoders[col] = le

        # Record final feature order
        cat_names = [f"{c}_{v}" for c in CATEGORICAL_FEATURES
                     for v in self.label_encoders[c].classes_]
        self.feature_names = NUMERICAL_FEATURES + BINARY_FEATURES + cat_names
        self.fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        assert self.fitted, "Call fit() before transform()"

        # Numerical (scaled)
        num = self.scaler.transform(df[NUMERICAL_FEATURES].fillna(0))

        # Binary
        bin_ = df[BINARY_FEATURES].astype(float).fillna(0).values

        # Categorical → one-hot via fitted LabelEncoder + manual OHE
        cat_blocks = []
        for col in CATEGORICAL_FEATURES:
            le = self.label_encoders[col]
            encoded = le.transform(df[col].astype(str).map(
                lambda x, le=le: x if x in le.classes_ else le.classes_[0]
            ))
            ohe = np.zeros((len(df), len(le.classes_)))
            ohe[np.arange(len(df)), encoded] = 1
            cat_blocks.append(ohe)

        cat = np.hstack(cat_blocks) if cat_blocks else np.zeros((len(df), 0))
        return np.hstack([num, bin_, cat]).astype(np.float32)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)

    def get_labels(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Returns (risk_class_labels, multi_task_labels)."""
        risk = df[TARGET_COL].map(RISK_ORDER).values.astype(np.int64)
        multi = df[TASK_COLS].astype(float).values.astype(np.float32)
        return risk, multi

    def save(self, path: Union[str, Path]):
        joblib.dump(self, path)
        print(f"Preprocessor saved → {path}")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "MediScriptPreprocessor":
        obj = joblib.load(path)
        assert isinstance(obj, cls)
        return obj


def load_splits(data_dir: str = "data/processed") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train/val/test CSVs."""
    base = Path(data_dir)
    train = pd.read_csv(base / "train.csv")
    val   = pd.read_csv(base / "val.csv")
    test  = pd.read_csv(base / "test.csv")
    print(f"Loaded: train={len(train):,}  val={len(val):,}  test={len(test):,}")
    return train, val, test


if __name__ == "__main__":
    train, val, test = load_splits()
    proc = MediScriptPreprocessor()
    X_train = proc.fit_transform(train)
    X_val   = proc.transform(val)
    X_test  = proc.transform(test)
    y_train, mt_train = proc.get_labels(train)

    print(f"\nFeature matrix shape: {X_train.shape}")
    print(f"Features: {proc.feature_names[:5]}... ({len(proc.feature_names)} total)")
    print(f"Risk label distribution: {np.bincount(y_train)}")

    proc.save("data/processed/preprocessor.pkl")
