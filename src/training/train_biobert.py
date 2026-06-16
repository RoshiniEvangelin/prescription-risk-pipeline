"""
src/training/train_biobert.py
──────────────────────────────
Fine-tunes BioBERT on the prescription risk dataset.

Requires a GPU for reasonable training time (~20 min on T4).
Falls back to CPU for small datasets (slow but functional).

Usage:
    python src/training/train_biobert.py
    python src/training/train_biobert.py --epochs 5 --batch_size 16 --lr 2e-5
"""

import argparse
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from pathlib import Path
from datetime import datetime


def main(args):
    from src.data.preprocessor import load_splits
    from src.models.biobert import (
        BioBERTClassifier, BioBERTTrainer,
        PrescriptionDataset, MODEL_NAME
    )
    from transformers import AutoTokenizer

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{'='*60}")
    print(f"  MediScript AI — BioBERT Fine-tuning")
    print(f"  Device: {device.upper()}")
    print(f"  Model:  {MODEL_NAME}")
    print(f"{'='*60}")

    if device == "cpu":
        print("\n  WARNING: Training on CPU is slow. Consider Google Colab (free GPU).")
        print("  Colab notebook: notebooks/04_deep_learning.ipynb\n")

    # Load data
    train_df, val_df, test_df = load_splits(args.data_dir)

    # Tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Datasets
    print("Building datasets...")
    train_dataset = PrescriptionDataset(train_df, tokenizer, args.max_length)
    val_dataset   = PrescriptionDataset(val_df,   tokenizer, args.max_length)
    test_dataset  = PrescriptionDataset(test_df,  tokenizer, args.max_length)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,  num_workers=2)
    val_loader   = DataLoader(val_dataset,   batch_size=args.batch_size, shuffle=False, num_workers=2)
    test_loader  = DataLoader(test_dataset,  batch_size=args.batch_size, shuffle=False, num_workers=2)

    print(f"  Train batches: {len(train_loader)}  |  Val batches: {len(val_loader)}")

    # Model + trainer
    model   = BioBERTClassifier(num_classes=5, dropout=args.dropout)
    trainer = BioBERTTrainer(model, device=device, lr=args.lr)

    # Train
    history = trainer.train(
        train_loader, val_loader,
        epochs=args.epochs,
        patience=args.patience,
        save_path=str(output_dir / "biobert_best.pt"),
    )

    # Save training history
    with open(output_dir / "biobert_history.json", "w") as f:
        json.dump(history, f, indent=2)

    # Evaluate on test set
    print("\nEvaluating on test set...")
    model.load_weights(str(output_dir / "biobert_best.pt"), device)
    test_loss, test_acc = trainer.evaluate(test_loader)
    print(f"  Test loss: {test_loss:.4f}  |  Test accuracy: {test_acc:.4f}")

    # Save test probabilities for ensemble
    print("Extracting test probabilities for ensemble training...")
    all_proba = []
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            ids  = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            logits = model(ids, mask)
            proba  = torch.softmax(logits, dim=-1).cpu().numpy()
            all_proba.append(proba)

    test_proba = np.vstack(all_proba)
    np.save(output_dir / "biobert_test_proba.npy", test_proba)

    # Save metrics
    metrics = {
        "model": "BioBERT fine-tuned",
        "base_model": MODEL_NAME,
        "test_loss": round(test_loss, 4),
        "test_accuracy": round(test_acc, 4),
        "epochs_trained": len(history),
        "best_val_loss": min(h["val_loss"] for h in history),
    }
    with open(output_dir / "biobert_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  BioBERT training complete.")
    print(f"  Weights → {output_dir}/biobert_best.pt")
    print(f"  Run next: python src/training/train_ensemble.py")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",   default="data/processed")
    parser.add_argument("--output_dir", default="experiments/results")
    parser.add_argument("--epochs",     type=int,   default=5)
    parser.add_argument("--batch_size", type=int,   default=32)
    parser.add_argument("--lr",         type=float, default=2e-5)
    parser.add_argument("--dropout",    type=float, default=0.3)
    parser.add_argument("--max_length", type=int,   default=256)
    parser.add_argument("--patience",   type=int,   default=3)
    args = parser.parse_args()
    main(args)
