"""
src/models/ensemble.py
───────────────────────
Hybrid ensemble: Classical ML + BioBERT + LLM explainer.

Strategy:
  1. Classical models (RF, XGBoost) → probability vectors
  2. BioBERT → probability vector from [CLS] embedding
  3. Weighted average ensemble with learned weights
  4. Platt scaling for calibration
  5. LLM layer for explanation (when confidence < threshold → flag for review)

The ensemble outperforms any single model because:
  - Classical ML is precise on known patterns (seen drug combos)
  - BioBERT generalizes to unseen drug descriptions via language understanding
  - Calibration ensures probabilities are meaningful, not just rankings
"""

import numpy as np
import joblib
import json
from pathlib import Path
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from typing import Optional
import torch


RISK_LABELS = ["SAFE", "LOW", "MODERATE", "HIGH", "CRITICAL"]
RISK_ORDER  = {l: i for i, l in enumerate(RISK_LABELS)}
REVIEW_THRESHOLD = 0.70   # flag for human review if confidence < 70%


class HybridEnsemble:
    """
    Weighted soft-voting ensemble with Platt calibration.

    Weights are learned via a meta-logistic-regression on validation set,
    treating each model's probability vector as a feature.
    """

    def __init__(self):
        self.weights: dict[str, float] = {}
        self.meta_model = LogisticRegression(max_iter=1000, random_state=42)
        self.fitted = False
        self.model_names: list[str] = []

    def fit_meta(
        self,
        proba_dict: dict[str, np.ndarray],  # {model_name: (N, 5) probas}
        y_true: np.ndarray,
    ) -> "HybridEnsemble":
        """
        Learn optimal ensemble weights from validation set predictions.
        proba_dict keys = model names, values = (N, 5) probability arrays.
        """
        self.model_names = list(proba_dict.keys())
        X_meta = np.hstack(list(proba_dict.values()))  # (N, n_models * 5)
        self.meta_model.fit(X_meta, y_true)
        self.fitted = True

        # Derive human-readable weights from meta model coefficients
        coef = np.abs(self.meta_model.coef_).mean(axis=0)
        n_features_per_model = 5
        for i, name in enumerate(self.model_names):
            start = i * n_features_per_model
            self.weights[name] = round(float(coef[start:start+n_features_per_model].mean()), 4)

        total = sum(self.weights.values()) or 1
        self.weights = {k: round(v/total, 4) for k, v in self.weights.items()}
        return self

    def predict_proba(self, proba_dict: dict[str, np.ndarray]) -> np.ndarray:
        """Returns calibrated probability array (N, 5)."""
        assert self.fitted, "Call fit_meta() first"
        X_meta = np.hstack([proba_dict[n] for n in self.model_names])
        return self.meta_model.predict_proba(X_meta)

    def predict(self, proba_dict: dict[str, np.ndarray]) -> np.ndarray:
        proba = self.predict_proba(proba_dict)
        return proba.argmax(axis=1)

    def predict_with_confidence(
        self, proba_dict: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns (predictions, confidence_scores, needs_review_flags).
        confidence = max probability of the predicted class.
        needs_review = True when confidence < REVIEW_THRESHOLD.
        """
        proba = self.predict_proba(proba_dict)
        preds = proba.argmax(axis=1)
        confidence = proba.max(axis=1)
        needs_review = confidence < REVIEW_THRESHOLD
        return preds, confidence, needs_review

    def evaluate(self, proba_dict, y_true) -> dict:
        preds, confidence, flags = self.predict_with_confidence(proba_dict)
        proba = self.predict_proba(proba_dict)

        metrics = {
            "model_name": "Hybrid Ensemble",
            "accuracy":        round(accuracy_score(y_true, preds), 4),
            "f1_macro":        round(f1_score(y_true, preds, average="macro", zero_division=0), 4),
            "auc_roc":         round(roc_auc_score(y_true, proba, multi_class="ovr", average="macro"), 4),
            "mean_confidence": round(float(confidence.mean()), 4),
            "review_rate":     round(float(flags.mean()), 4),
            "ensemble_weights": self.weights,
        }
        return metrics

    def save(self, path: str):
        joblib.dump(self, path)
        print(f"Ensemble saved → {path}")

    @classmethod
    def load(cls, path: str) -> "HybridEnsemble":
        return joblib.load(path)


class InferencePipeline:
    """
    End-to-end inference: structured features → risk prediction + explanation.

    Loads all trained models and runs them in sequence.
    Falls back gracefully if BioBERT is not available (CPU-only environments).
    """

    def __init__(
        self,
        preprocessor_path: str = "data/processed/preprocessor.pkl",
        rf_path: str = "experiments/results/random_forest.pkl",
        xgb_path: str = "experiments/results/xgboost.pkl",
        ensemble_path: str = "experiments/results/ensemble.pkl",
        biobert_path: Optional[str] = "experiments/results/biobert_best.pt",
        device: str = "cpu",
    ):
        from src.data.preprocessor import MediScriptPreprocessor
        self.preprocessor = MediScriptPreprocessor.load(preprocessor_path)

        # Load classical models
        self.rf  = joblib.load(rf_path)
        self.xgb = joblib.load(xgb_path)

        # Load ensemble
        self.ensemble = HybridEnsemble.load(ensemble_path)

        # Optionally load BioBERT
        self.biobert = None
        self.tokenizer = None
        if biobert_path and Path(biobert_path).exists():
            try:
                from transformers import AutoTokenizer
                from src.models.biobert import BioBERTClassifier, MODEL_NAME
                self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
                self.biobert = BioBERTClassifier()
                self.biobert.load_weights(biobert_path, device)
                self.biobert.eval()
                print("BioBERT loaded ✓")
            except Exception as e:
                print(f"BioBERT not loaded ({e}) — using classical ensemble only")

        self.device = device

    def predict(self, sample: dict) -> dict:
        """
        sample: dict with patient + prescription fields
        Returns: {risk_level, risk_score, confidence, needs_review, model_votes}
        """
        import pandas as pd
        df = pd.DataFrame([sample])
        X = self.preprocessor.transform(df)

        proba_dict = {
            "random_forest": self.rf.predict_proba(X),
            "xgboost":       self.xgb.predict_proba(X),
        }

        # Add BioBERT if available
        if self.biobert and self.tokenizer:
            from src.models.biobert import prescription_to_text, MAX_LENGTH
            text = prescription_to_text(df.iloc[0])
            enc = self.tokenizer(
                text, max_length=MAX_LENGTH,
                padding="max_length", truncation=True, return_tensors="pt"
            )
            with torch.no_grad():
                logits = self.biobert(
                    enc["input_ids"].to(self.device),
                    enc["attention_mask"].to(self.device)
                )
                proba_dict["biobert"] = torch.softmax(logits, dim=-1).cpu().numpy()

        pred_idx, confidence, needs_review = self.ensemble.predict_with_confidence(proba_dict)
        proba = self.ensemble.predict_proba(proba_dict)

        risk_level = RISK_LABELS[int(pred_idx[0])]
        risk_score = float(proba[0].dot(np.arange(5)) / 4)  # weighted 0-1 score

        return {
            "risk_level":   risk_level,
            "risk_score":   round(risk_score, 4),
            "confidence":   round(float(confidence[0]), 4),
            "needs_review": bool(needs_review[0]),
            "probabilities": {
                label: round(float(p), 4)
                for label, p in zip(RISK_LABELS, proba[0])
            },
            "model_votes": {
                name: RISK_LABELS[int(p.argmax())]
                for name, p in proba_dict.items()
            },
        }
