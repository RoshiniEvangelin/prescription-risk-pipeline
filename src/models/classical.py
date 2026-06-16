import numpy as np
import joblib
import json
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional, Union

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    precision_score, recall_score, classification_report
)
import xgboost as xgb

RISK_LABELS = ["SAFE", "LOW", "MODERATE", "HIGH", "CRITICAL"]

@dataclass
class ModelMetrics:
    model_name: str
    accuracy: float
    f1_macro: float
    auc_roc: float
    precision_macro: float
    recall_macro: float

    def display(self):
        print(f"\n{'='*50}")
        print(f"  {self.model_name}")
        print(f"{'='*50}")
        print(f"  Accuracy:          {self.accuracy:.4f}")
        print(f"  F1 (macro):        {self.f1_macro:.4f}")
        print(f"  AUC-ROC:           {self.auc_roc:.4f}")
        print(f"  Precision (macro): {self.precision_macro:.4f}")
        print(f"  Recall (macro):    {self.recall_macro:.4f}")

    def to_dict(self) -> dict:
        return asdict(self)


class BaseMLModel:
    name: str = "base"

    def __init__(self):
        self.model = None
        self.feature_names = []

    def fit(self, X, y, feature_names=None):
        if feature_names:
            self.feature_names = feature_names
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def evaluate(self, X, y):
        preds = self.predict(X)
        proba = self.predict_proba(X)
        return ModelMetrics(
            model_name=self.name,
            accuracy=round(accuracy_score(y, preds), 4),
            f1_macro=round(f1_score(y, preds, average="macro", zero_division=0), 4),
            auc_roc=round(roc_auc_score(y, proba, multi_class="ovr", average="macro"), 4),
            precision_macro=round(precision_score(y, preds, average="macro", zero_division=0), 4),
            recall_macro=round(recall_score(y, preds, average="macro", zero_division=0), 4),
        )

    def feature_importance(self, top_n=15):
        return []

    def save(self, path):
        joblib.dump(self, path)

    @classmethod
    def load(cls, path):
        return joblib.load(path)


class LogisticRegressionModel(BaseMLModel):
    name = "Logistic Regression"

    def __init__(self, C=1.0, max_iter=1000):
        super().__init__()
        base = LogisticRegression(
            C=C, max_iter=max_iter, class_weight="balanced",
            solver="lbfgs", random_state=42
        )
        self.model = CalibratedClassifierCV(base, cv=5, method="sigmoid")

    def feature_importance(self, top_n=15):
        try:
            coefs = np.abs(
                self.model.calibrated_classifiers_[0].estimator.coef_
            ).mean(axis=0)
            if self.feature_names:
                pairs = list(zip(self.feature_names, coefs))
                return sorted(pairs, key=lambda x: x[1], reverse=True)[:top_n]
        except Exception:
            pass
        return []


class RandomForestModel(BaseMLModel):
    name = "Random Forest"

    def __init__(self, n_estimators=200, max_depth=12):
        super().__init__()
        base = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            class_weight="balanced", random_state=42, n_jobs=-1
        )
        self.model = CalibratedClassifierCV(base, cv=5, method="sigmoid")

    def feature_importance(self, top_n=15):
        try:
            importances = self.model.calibrated_classifiers_[0].estimator.feature_importances_
            if self.feature_names:
                pairs = list(zip(self.feature_names, importances))
                return sorted(pairs, key=lambda x: x[1], reverse=True)[:top_n]
        except Exception:
            pass
        return []


class XGBoostModel(BaseMLModel):
    name = "XGBoost"

    def __init__(self, n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8):
        super().__init__()
        self.model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=0.8,
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )

    def fit(self, X, y, feature_names=None, X_val=None, y_val=None):
        if feature_names:
            self.feature_names = feature_names
        eval_set = [(X_val, y_val)] if X_val is not None else None
        self.model.fit(X, y, eval_set=eval_set, verbose=False)
        return self

    def feature_importance(self, top_n=15):
        importances = self.model.feature_importances_
        if self.feature_names:
            pairs = list(zip(self.feature_names, importances))
            return sorted(pairs, key=lambda x: x[1], reverse=True)[:top_n]
        return []
