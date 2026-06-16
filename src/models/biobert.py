"""
src/models/biobert.py
──────────────────────
BioBERT fine-tuning for prescription text classification.

BioBERT (Lee et al., 2020) is pre-trained on PubMed abstracts and PMC full texts,
making it ideal for biomedical NLP tasks. We fine-tune it to classify
prescription risk from natural-language descriptions.

Architecture:
  BioBERT-base → [CLS] token → Dropout → Linear(768, 256) → GELU → Linear(256, 5)

Usage:
  python src/training/train_biobert.py --epochs 5 --batch_size 32
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from pathlib import Path
import numpy as np
import pandas as pd
from typing import Optional


MODEL_NAME = "dmis-lab/biobert-base-cased-v1.2"
MAX_LENGTH = 256
RISK_LABELS = ["SAFE", "LOW", "MODERATE", "HIGH", "CRITICAL"]
RISK_ORDER  = {l: i for i, l in enumerate(RISK_LABELS)}


def prescription_to_text(row: pd.Series) -> str:
    """
    Converts structured prescription features into a natural language string
    that BioBERT can process.

    Example output:
      "Patient age 65, weight 80kg. Conditions: type 2 diabetes, CKD.
       Renal function: moderate impairment. Prescribed metformin 1000mg
       twice daily oral. Concurrent: amlodipine 5mg daily."
    """
    renal = row.get("renal_severity", 0)
    renal_str = ["normal", "mild impairment", "moderate impairment",
                 "severe impairment", "dialysis"][int(renal)]
    hepatic = row.get("hepatic_severity", 0)
    hepatic_str = ["normal", "mild impairment", "moderate impairment",
                   "severe impairment"][int(hepatic)]

    text = (
        f"Patient age {int(row.get('age', 0))}, "
        f"weight {row.get('weight_kg', 70):.0f}kg. "
        f"Conditions: {int(row.get('num_conditions', 0))} active conditions. "
        f"Renal function: {renal_str}. "
        f"Hepatic function: {hepatic_str}. "
        f"Allergy present: {'yes' if row.get('has_allergy') else 'no'}. "
        f"Drug class: {row.get('drug_class', 'unknown')}. "
        f"Dose ratio: {row.get('dose_ratio', 1.0):.2f} of maximum. "
        f"Route: {row.get('route', 'oral')}. "
        f"Concurrent drugs: {int(row.get('num_concurrent_drugs', 0))}. "
        f"Known interaction severity: {int(row.get('interaction_severity', 0))} out of 4."
    )
    return text


class PrescriptionDataset(Dataset):
    """PyTorch Dataset wrapping tokenized prescription texts."""

    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int = MAX_LENGTH):
        self.texts = [prescription_to_text(row) for _, row in df.iterrows()]
        self.labels = df["risk_level"].map(RISK_ORDER).values.astype(np.int64)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label":          torch.tensor(self.labels[idx], dtype=torch.long),
        }


class BioBERTClassifier(nn.Module):
    """
    Fine-tuned BioBERT for 5-class prescription risk classification.

    Head: [CLS] → Dropout(0.3) → Linear(768→256) → GELU → Linear(256→5)
    """

    def __init__(self, num_classes: int = 5, dropout: float = 0.3):
        super().__init__()
        self.bert = AutoModel.from_pretrained(MODEL_NAME)
        hidden = self.bert.config.hidden_size  # 768 for base

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, 256),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(256, num_classes),
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_token = outputs.last_hidden_state[:, 0, :]  # [CLS]
        logits = self.classifier(cls_token)
        return logits

    def get_embeddings(self, input_ids, attention_mask) -> torch.Tensor:
        """Extract [CLS] embeddings for use in ensemble."""
        with torch.no_grad():
            outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state[:, 0, :]

    def save(self, path: str):
        torch.save(self.state_dict(), path)
        print(f"BioBERT weights saved → {path}")

    def load_weights(self, path: str, device: str = "cpu"):
        self.load_state_dict(torch.load(path, map_location=device))
        return self


class BioBERTTrainer:
    """
    Training loop with:
      - Linear warmup LR schedule
      - Gradient clipping
      - Early stopping on val loss
      - Per-epoch metrics logging
    """

    def __init__(
        self,
        model: BioBERTClassifier,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        lr: float = 2e-5,
        warmup_steps: int = 100,
    ):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        self.criterion = nn.CrossEntropyLoss()
        self.history: list[dict] = []

    def train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        for batch in loader:
            ids  = batch["input_ids"].to(self.device)
            mask = batch["attention_mask"].to(self.device)
            labels = batch["label"].to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(ids, mask)
            loss = self.criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            total_loss += loss.item()

        return total_loss / len(loader)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> tuple[float, float]:
        self.model.eval()
        total_loss, correct, total = 0.0, 0, 0
        for batch in loader:
            ids  = batch["input_ids"].to(self.device)
            mask = batch["attention_mask"].to(self.device)
            labels = batch["label"].to(self.device)

            logits = self.model(ids, mask)
            loss = self.criterion(logits, labels)
            total_loss += loss.item()
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += len(labels)

        return total_loss / len(loader), correct / total

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 5,
        patience: int = 3,
        save_path: str = "experiments/results/biobert_best.pt",
    ):
        best_val_loss = float("inf")
        patience_counter = 0
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)

        print(f"\nTraining BioBERT on {self.device}")
        print(f"  Epochs: {epochs}  |  Patience: {patience}")

        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(train_loader)
            val_loss, val_acc = self.evaluate(val_loader)

            self.history.append({
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 4),
            })

            print(f"  Epoch {epoch:2d} | train_loss={train_loss:.4f} "
                  f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                self.model.save(save_path)
                print(f"           ↑ New best — saved")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\n  Early stopping at epoch {epoch}")
                    break

        print(f"\nBest val_loss: {best_val_loss:.4f}")
        return self.history
