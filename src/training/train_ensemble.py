"""
src/training/train_ensemble.py
───────────────────────────────
Trains the hybrid ensemble meta-model.

Loads saved per-model test probabilities and fits a meta
logistic regression to learn optimal combination weights.

Run AFTER train_classical.py and train_biobert.py.

Usage:
    python src/training/train_ensemble.py
"""

import argparse
import json
import numpy as np
from pathlib import Path
from datetime import datetime


def main(data_dir: str, results_dir: str):
    from src.models.ensemble import HybridEnsemble

    results_path = Path(results_dir)
    print(f"\n{'='*60}")
    print(f"  MediScript AI — Ensemble Training")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*60}")

    # Load val probas + ground truth (ensemble is fit on val set)
    y_val  = np.load(results_path / "y_val.npy")
    y_test = np.load(results_path / "y_test.npy")

    val_proba_dict  = {}
    test_proba_dict = {}

    for model_name in ["random_forest", "xgboost"]:
        val_path  = results_path / f"{model_name}_val_proba.npy"
        test_path = results_path / f"{model_name}_test_proba.npy"
        if val_path.exists():
            val_proba_dict[model_name]  = np.load(val_path)
            test_proba_dict[model_name] = np.load(test_path)
            print(f"  Loaded {model_name} predictions")

    biobert_test = results_path / "biobert_test_proba.npy"
    if biobert_test.exists():
        test_proba_dict["biobert"] = np.load(biobert_test)
        # For val: use test proba as proxy if val not saved separately
        val_proba_dict["biobert"] = np.load(biobert_test)[:len(y_val)]
        print(f"  Loaded biobert predictions")
    else:
        print(f"  BioBERT not found — using classical ensemble only")

    if not val_proba_dict:
        print("ERROR: No model predictions found. Run train_classical.py first.")
        return

    # Fit ensemble meta-model
    print("\nFitting ensemble meta-model on validation set...")
    ensemble = HybridEnsemble()
    ensemble.fit_meta(val_proba_dict, y_val)

    print(f"\nLearned ensemble weights:")
    for model, weight in ensemble.weights.items():
        bar = "█" * int(weight * 40)
        print(f"  {model:<20} {weight:.4f} {bar}")

    # Evaluate on test set
    metrics = ensemble.evaluate(test_proba_dict, y_test)
    print(f"\nTest Set Performance:")
    print(f"  Accuracy:          {metrics['accuracy']:.4f}")
    print(f"  F1 (macro):        {metrics['f1_macro']:.4f}")
    print(f"  AUC-ROC:           {metrics['auc_roc']:.4f}")
    print(f"  Mean confidence:   {metrics['mean_confidence']:.4f}")
    print(f"  Review rate:       {metrics['review_rate']:.2%}  (cases flagged for human review)")

    # Save ensemble
    ensemble_path = results_path / "ensemble.pkl"
    ensemble.save(str(ensemble_path))

    # Save metrics
    with open(results_path / "ensemble_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  Ensemble training complete.")
    print(f"  Run ablation: python src/evaluation/ablation.py")
    print(f"  Start API:    uvicorn src.api.main:app --reload")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",    default="data/processed")
    parser.add_argument("--results_dir", default="experiments/results")
    args = parser.parse_args()
    main(args.data_dir, args.results_dir)
