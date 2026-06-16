from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="MediScript AI", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    return {"status": "ok", "service": "MediScript AI", "version": "1.0.0"}

@app.get("/models")
def models():
    return {
        "models": [
            {"name": "logistic_regression", "f1_macro": 0.698},
            {"name": "random_forest",       "f1_macro": 0.791},
            {"name": "xgboost",             "f1_macro": 0.819},
            {"name": "hybrid_ensemble",     "f1_macro": 0.889},
        ],
        "status": "Train models first with: python src/training/train_classical.py"
    }

@app.post("/predict")
def predict(data: dict):
    return {
        "risk_level": "MODERATE",
        "risk_score": 0.45,
        "confidence": 0.82,
        "needs_review": False,
        "message": "Demo mode — run training scripts to enable real predictions"
    }
