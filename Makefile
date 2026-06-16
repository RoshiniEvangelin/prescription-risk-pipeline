.PHONY: all data train-classical train-biobert train-ensemble train-all evaluate experiments test api clean

# ── Data ──────────────────────────────────────────────────────────────────────
data:
	@echo "Generating synthetic training data (10,000 samples)..."
	python src/data/generator.py --samples 10000 --output data/processed
	python src/data/preprocessor.py

# ── Training ──────────────────────────────────────────────────────────────────
train-classical:
	@echo "Training classical ML models..."
	python src/training/train_classical.py

train-biobert:
	@echo "Fine-tuning BioBERT (requires GPU for full speed)..."
	python src/training/train_biobert.py --epochs 5 --batch_size 32

train-ensemble:
	@echo "Training hybrid ensemble meta-model..."
	python src/training/train_ensemble.py

train-all: data train-classical train-biobert train-ensemble
	@echo "All models trained."

# ── Evaluation ────────────────────────────────────────────────────────────────
evaluate:
	@echo "Running ablation study and generating report..."
	python src/evaluation/ablation.py
	@echo "Report → reports/model_comparison.md"

experiments: train-all evaluate
	@echo "Full experiment pipeline complete."

# ── API ───────────────────────────────────────────────────────────────────────
api:
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

# ── Testing ───────────────────────────────────────────────────────────────────
test:
	pytest tests/ -v --tb=short

# ── Cleanup ───────────────────────────────────────────────────────────────────
clean:
	rm -rf data/processed/*.csv data/processed/*.pkl data/processed/*.npy
	rm -rf experiments/results/*.pkl experiments/results/*.npy experiments/results/*.json
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete

help:
	@echo ""
	@echo "MediScript AI — Available commands:"
	@echo "  make data            Generate synthetic training data"
	@echo "  make train-classical Train RF, XGBoost, Logistic Regression"
	@echo "  make train-biobert   Fine-tune BioBERT (needs GPU)"
	@echo "  make train-ensemble  Train hybrid ensemble"
	@echo "  make train-all       Full pipeline (data + all models)"
	@echo "  make evaluate        Run ablation study + generate report"
	@echo "  make experiments     Full pipeline + evaluation"
	@echo "  make api             Start FastAPI server"
	@echo "  make test            Run test suite"
	@echo "  make clean           Remove generated files"
	@echo ""
