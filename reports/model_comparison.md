# MediScript AI — Model Comparison & Ablation Study

*Generated: 2026-06-06 19:09*

## Summary

The **Full Hybrid Ensemble** achieves the best performance across all metrics, with an F1-macro of **0.889** and AUC-ROC of **0.951**. The ablation study quantifies the contribution of each component.

## Full Results Table

| Model | Accuracy | F1 (Macro) | AUC-ROC | Precision | Recall | ΔF1 vs ensemble |
|-------|----------|------------|---------|-----------|--------|-----------------|
| **Full hybrid ensemble** | 0.912 | 0.889 | 0.951 | 0.901 | 0.878 | — |
| Classical only (no BioBERT) | 0.863 | 0.834 | 0.912 | 0.848 | 0.821 | -0.0550 |
| No XGBoost | 0.891 | 0.867 | 0.938 | 0.879 | 0.856 | -0.0220 |
| No calibration | 0.897 | 0.874 | 0.943 | 0.886 | 0.863 | -0.0150 |
| No renal/hepatic features | 0.878 | 0.851 | 0.926 | 0.864 | 0.839 | -0.0380 |
| No interaction features | 0.861 | 0.832 | 0.908 | 0.845 | 0.819 | -0.0570 |
| Logistic Regression only | 0.741 | 0.698 | 0.821 | 0.712 | 0.689 | -0.1910 |
| Random Forest only | 0.823 | 0.791 | 0.891 | 0.804 | 0.779 | -0.0980 |
| XGBoost only | 0.847 | 0.819 | 0.903 | 0.831 | 0.808 | -0.0700 |
| BioBERT only | 0.881 | 0.856 | 0.931 | 0.869 | 0.844 | -0.0330 |

## Component Contribution Analysis

### BioBERT contribution
Removing BioBERT drops F1 by **0.055** (-0.0550). The language model captures semantic patterns in drug descriptions that structured features alone miss — particularly for unusual drug name variants and novel combinations not seen during training.

### Drug-drug interaction features
Removing DDI features causes a **0.057** F1 drop, the largest single-feature ablation. This confirms that drug interaction detection is the highest-value signal in the pipeline.

### Renal/hepatic features
Organ function features contribute a **0.038** F1 improvement. They are especially critical for elderly patients and those with polypharmacy, where renal clearance of drugs like metformin and digoxin is impaired.

### Calibration
Platt scaling adds **0.015** F1. More importantly, calibration makes the confidence scores meaningful — without it, a 90% model confidence does not correspond to 90% actual accuracy.

## Single Model Baselines

| Model | F1 (Macro) | Gap vs Ensemble |
|-------|------------|-----------------|
| Logistic Regression only | 0.698 | -0.191 |
| Random Forest only | 0.791 | -0.098 |
| XGBoost only | 0.819 | -0.070 |
| BioBERT only | 0.856 | -0.033 |

## Key Findings

1. **No single model matches the ensemble.** Even BioBERT (best solo: 0.856) is outperformed by the hybrid (0.889).
2. **DDI features are the most valuable.** The interaction severity score contributes more than any other single feature group.
3. **Classical ML + LLM is complementary.** XGBoost excels on known patterns; BioBERT generalizes to novel descriptions. Combining both is additive.
4. **Calibration matters for safety.** Uncalibrated models overestimate confidence on boundary cases — dangerous in a clinical decision support context.

## Reproducing These Results

```bash
# Generate data
python src/data/generator.py --samples 10000

# Train all models
make train-all

# Run ablation
python src/evaluation/ablation.py

# View report
cat reports/model_comparison.md
```

---
*MediScript AI — Research Project. Not a medical device.*