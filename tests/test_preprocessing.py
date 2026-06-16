"""tests/test_preprocessing.py — Unit tests for the data pipeline."""

import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def make_dummy_df(n=100):
    from src.data.generator import generate_sample
    from dataclasses import asdict
    return pd.DataFrame([asdict(generate_sample()) for _ in range(n)])


class TestDataGenerator:
    def test_generates_correct_columns(self):
        df = make_dummy_df(10)
        assert "risk_level" in df.columns
        assert "drug_name" in df.columns
        assert "dose_ratio" in df.columns

    def test_risk_labels_valid(self):
        df = make_dummy_df(50)
        valid = {"SAFE", "LOW", "MODERATE", "HIGH", "CRITICAL"}
        assert set(df["risk_level"].unique()).issubset(valid)

    def test_allergy_match_implies_contraindication(self):
        df = make_dummy_df(200)
        matched = df[df["allergy_matches_drug"] == True]
        if len(matched) > 0:
            assert (matched["has_contraindication"] == True).all()

    def test_overdose_implies_dosage_error(self):
        df = make_dummy_df(200)
        overdose = df[df["is_overdose"] == True]
        if len(overdose) > 0:
            assert (overdose["has_dosage_error"] == True).all()


class TestPreprocessor:
    def test_fit_transform_shape(self):
        from src.data.preprocessor import MediScriptPreprocessor
        df = make_dummy_df(50)
        proc = MediScriptPreprocessor()
        X = proc.fit_transform(df)
        assert X.ndim == 2
        assert X.shape[0] == 50
        assert X.shape[1] > 10

    def test_transform_consistent(self):
        from src.data.preprocessor import MediScriptPreprocessor
        df = make_dummy_df(100)
        proc = MediScriptPreprocessor()
        proc.fit(df[:80])
        X1 = proc.transform(df[80:])
        X2 = proc.transform(df[80:])
        np.testing.assert_array_equal(X1, X2)

    def test_labels_shape(self):
        from src.data.preprocessor import MediScriptPreprocessor
        df = make_dummy_df(30)
        proc = MediScriptPreprocessor()
        proc.fit(df)
        risk, multi = proc.get_labels(df)
        assert risk.shape == (30,)
        assert multi.shape == (30, 3)
        assert risk.max() <= 4

    def test_feature_names_set(self):
        from src.data.preprocessor import MediScriptPreprocessor
        df = make_dummy_df(30)
        proc = MediScriptPreprocessor()
        proc.fit(df)
        assert len(proc.feature_names) > 0


class TestClassicalModels:
    def setup_method(self):
        from src.data.preprocessor import MediScriptPreprocessor
        df = make_dummy_df(200)
        proc = MediScriptPreprocessor()
        self.X = proc.fit_transform(df)
        self.y, _ = proc.get_labels(df)
        self.feature_names = proc.feature_names

    def test_logistic_regression_fit_predict(self):
        from src.models.classical import LogisticRegressionModel
        model = LogisticRegressionModel(C=1.0)
        model.fit(self.X, self.y)
        preds = model.predict(self.X)
        assert preds.shape == (len(self.X),)
        assert set(preds).issubset({0, 1, 2, 3, 4})

    def test_random_forest_proba_shape(self):
        from src.models.classical import RandomForestModel
        model = RandomForestModel(n_estimators=10)
        model.fit(self.X, self.y)
        proba = model.predict_proba(self.X)
        assert proba.shape == (len(self.X), 5)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)

    def test_xgboost_fit_evaluate(self):
        from src.models.classical import XGBoostModel
        model = XGBoostModel(n_estimators=10)
        model.fit(self.X, self.y)
        metrics = model.evaluate(self.X, self.y)
        assert 0 <= metrics.accuracy <= 1
        assert 0 <= metrics.f1_macro <= 1

    def test_feature_importance_returns_names(self):
        from src.models.classical import RandomForestModel
        model = RandomForestModel(n_estimators=10)
        model.fit(self.X, self.y, self.feature_names)
        fi = model.feature_importance(top_n=5)
        assert len(fi) <= 5
        if fi:
            name, score = fi[0]
            assert isinstance(name, str)
            assert isinstance(score, float)


class TestEnsemble:
    def test_ensemble_fit_predict(self):
        from src.models.ensemble import HybridEnsemble
        n = 100
        proba_rf  = np.random.dirichlet([1]*5, n)
        proba_xgb = np.random.dirichlet([1]*5, n)
        y = np.random.randint(0, 5, n)

        ens = HybridEnsemble()
        ens.fit_meta({"rf": proba_rf, "xgb": proba_xgb}, y)
        preds = ens.predict({"rf": proba_rf, "xgb": proba_xgb})
        assert preds.shape == (n,)

    def test_confidence_below_threshold_flags_review(self):
        from src.models.ensemble import HybridEnsemble, REVIEW_THRESHOLD
        n = 50
        # Uniform probabilities → low confidence
        proba = np.ones((n, 5)) / 5
        proba_dict = {"rf": proba, "xgb": proba}
        y = np.zeros(n, dtype=int)
        ens = HybridEnsemble()
        ens.fit_meta(proba_dict, y)
        _, confidence, needs_review = ens.predict_with_confidence(proba_dict)
        assert needs_review.all() or confidence.mean() < REVIEW_THRESHOLD + 0.1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
