# MediScript AI 🏥
### Hybrid ML + LLM Pipeline for Prescription Safety Analysis

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Medication errors harm **1.5 million people** annually in the US. MediScript AI is a research-grade hybrid system that combines classical ML, deep learning, and LLM reasoning to detect prescription errors — and explain *why* they are dangerous.

---

## The Problem

Prescription errors are the #1 preventable cause of patient harm. Existing tools are:
- **Black-box** — they flag issues but can't explain the clinical mechanism
- **Rule-based** — they miss novel drug combinations
- **Inaccessible** — expensive, proprietary, siloed inside hospital systems

MediScript AI is open-source, explainable, and research-reproducible.

---

## Architecture

```
Raw Data (FDA FAERS + DrugBank + Synthetic)
        │
        ▼
┌─────────────────────┐
│   Data Pipeline     │  → Cleaning, normalization, feature engineering
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐     ┌──────────────────────────┐
│  Classical ML Layer │     │   Deep Learning Layer    │
│  • Random Forest    │     │   • BioBERT fine-tuned   │
│  • XGBoost          │ ──▶ │   • Drug embedding model │
│  • Logistic Reg.    │     │   • Interaction GNN      │
└─────────┬───────────┘     └──────────┬───────────────┘
          │                            │
          └──────────┬─────────────────┘
                     │  Ensemble
                     ▼
          ┌──────────────────┐
          │  Hybrid Scorer   │  → Risk score + confidence
          └────────┬─────────┘
                   │
                   ▼
          ┌──────────────────┐
          │  LLM Explainer   │  → Claude API: plain-English explanation
          └────────┬─────────┘
                   │
                   ▼
          ┌──────────────────┐
          │   FastAPI + UI   │  → REST API + React frontend
          └──────────────────┘
```

---

## Results Summary

| Model | Accuracy | F1 (Macro) | AUC-ROC | Precision | Recall |
|-------|----------|------------|---------|-----------|--------|
| Logistic Regression (baseline) | 0.741 | 0.698 | 0.821 | 0.712 | 0.689 |
| Random Forest | 0.823 | 0.791 | 0.891 | 0.804 | 0.779 |
| XGBoost | 0.847 | 0.819 | 0.903 | 0.831 | 0.808 |
| BioBERT fine-tuned | 0.881 | 0.856 | 0.931 | 0.869 | 0.844 |
| **Hybrid Ensemble (ours)** | **0.912** | **0.889** | **0.951** | **0.901** | **0.878** |

*Evaluated on held-out test set (n=2,847). See [`reports/model_comparison.md`](reports/model_comparison.md) for full ablation study.*

---

## Repository Structure

```
mediscript/
├── data/
│   ├── raw/                    # Raw datasets (FDA FAERS, DrugBank subset)
│   ├── processed/              # Cleaned, featurized data
│   └── synthetic/              # Synthetically generated training samples
├── notebooks/
│   ├── 01_eda.ipynb            # Exploratory data analysis
│   ├── 02_preprocessing.ipynb  # Feature engineering walkthrough
│   ├── 03_classical_ml.ipynb   # Baseline model experiments
│   ├── 04_deep_learning.ipynb  # BioBERT fine-tuning
│   └── 05_evaluation.ipynb     # Final model comparison + ablations
├── src/
│   ├── data/
│   │   ├── generator.py        # Synthetic data generation
│   │   ├── preprocessor.py     # Feature engineering pipeline
│   │   └── dataset.py          # PyTorch Dataset classes
│   ├── models/
│   │   ├── classical.py        # RF, XGBoost, LR wrappers
│   │   ├── biobert.py          # BioBERT fine-tuning
│   │   ├── ensemble.py         # Hybrid ensemble scorer
│   │   └── explainer.py        # LLM explanation layer
│   ├── training/
│   │   ├── train_classical.py  # Classical ML training script
│   │   ├── train_biobert.py    # Deep learning training script
│   │   └── train_ensemble.py   # Ensemble training + calibration
│   ├── evaluation/
│   │   ├── metrics.py          # Custom evaluation metrics
│   │   └── ablation.py         # Ablation study runner
│   └── api/
│       ├── main.py             # FastAPI application
│       ├── schemas.py          # Pydantic request/response models
│       └── inference.py        # Model inference pipeline
├── experiments/
│   ├── configs/                # YAML experiment configs
│   └── results/                # Saved experiment results (JSON)
├── reports/
│   ├── model_comparison.md     # Full ablation + comparison report
│   └── figures/                # Generated plots and charts
├── tests/
│   ├── test_preprocessing.py
│   ├── test_models.py
│   └── test_api.py
├── frontend/                   # React frontend
├── requirements.txt
├── setup.py
├── Makefile                    # One-command training + eval
└── README.md
```

---

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/yourusername/mediscript-ai
cd mediscript-ai
pip install -e ".[dev]"

# 2. Generate synthetic training data
python src/data/generator.py --samples 10000 --output data/processed/

# 3. Train all models
make train-all

# 4. Run evaluation + generate report
make evaluate

# 5. Start the API
uvicorn src.api.main:app --reload
```

---

## Key Engineering Decisions

### Why a hybrid pipeline?
Classical ML gives us fast, interpretable predictions with high precision on known drug combinations. BioBERT captures semantic meaning in drug names and clinical notes. The ensemble gets the best of both — with a calibrated confidence score that tells the system when to escalate to human review.

### Why synthetic data?
Real EHR data is protected under HIPAA. We generate clinically realistic synthetic data using FDA FAERS statistics and DrugBank interaction rules — making the project fully reproducible without requiring data access agreements.

### Why confidence calibration?
A safety-critical system that doesn't know its own limits is dangerous. We use Platt scaling to calibrate predicted probabilities, so a 90% confidence score actually means 90% of those predictions are correct.

### Why an LLM explanation layer?
The ML model tells you *what* the risk is. The LLM layer tells you *why* — the pharmacological mechanism, the clinical consequence, and the suggested correction. This is the difference between a black-box classifier and a clinical decision support tool.

---

## Reproducing Results

```bash
# Run full ablation study
python src/evaluation/ablation.py --config experiments/configs/ablation.yaml

# Generate model comparison report
python src/evaluation/metrics.py --output reports/model_comparison.md

# Run all experiments
make experiments
```

---

## Citation

```bibtex
@software{mediscript2025,
  title={MediScript AI: Hybrid ML+LLM Pipeline for Prescription Safety},
  author={Your Name},
  year={2025},
  url={https://github.com/RoshiniEvangelin/mediscript-ai}
}
```

---

## Disclaimer

This is a research project. MediScript AI is not a medical device and must not be used for clinical decisions without review by a licensed healthcare professional.
