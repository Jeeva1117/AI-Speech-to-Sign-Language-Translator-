"""
SignAI Temporal Landmark Sequence Model Trainer & Evaluator
============================================================
Trains and evaluates a Bidirectional GRU / Temporal Convolutional Network
on extracted WLASL kinematics sequences, strictly partitioned by signer_id
(from dataset/splits.json) to evaluate real generalization on unseen signers.

Usage:
    python training/train_sign_model.py
"""

import os
import sys
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Seeds
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
LANDMARKS_DIR = DATASET_DIR / "WLASL" / "landmarks"
SPLITS_PATH = DATASET_DIR / "splits.json"
MODELS_DIR = ROOT / "models" / "sign_classifier"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_DIM = 16  # 3 L-arm + 3 R-arm + 5 L-fingers + 5 R-fingers
SEQ_LEN = 60
EPOCHS = 25
BATCH_SIZE = 4
LR = 2e-3


def extract_features_from_frame(frame: dict) -> np.ndarray:
    """Extract 16-dimensional kinematics vector from a structured frame."""
    ret = frame.get("retargeting", {})
    r_arm = ret.get("right_arm", {})
    l_arm = ret.get("left_arm", {})
    r_fin = ret.get("right_fingers", {})
    l_fin = ret.get("left_fingers", {})
    
    vec = [
        r_arm.get("elevation", 0.0),
        r_arm.get("abduction", 0.0),
        r_arm.get("elbow_flex", 0.0),
        l_arm.get("elevation", 0.0),
        l_arm.get("abduction", 0.0),
        l_arm.get("elbow_flex", 0.0),
        r_fin.get("thumb", 0.0),
        r_fin.get("index", 0.0),
        r_fin.get("middle", 0.0),
        r_fin.get("ring", 0.0),
        r_fin.get("pinky", 0.0),
        l_fin.get("thumb", 0.0),
        l_fin.get("index", 0.0),
        l_fin.get("middle", 0.0),
        l_fin.get("ring", 0.0),
        l_fin.get("pinky", 0.0),
    ]
    return np.array(vec, dtype=np.float32)


def load_sequence_tensor(json_path: Path, target_len: int = SEQ_LEN) -> np.ndarray:
    """Load JSON sequence, extract temporal features, and resample to uniform length."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    frames = data.get("frames", [])
    if not frames:
        return np.zeros((target_len, FEATURE_DIM), dtype=np.float32)
        
    feats = np.array([extract_features_from_frame(f) for f in frames], dtype=np.float32)
    n_frames = len(feats)
    
    # Linear temporal interpolation to target_len
    orig_indices = np.linspace(0, n_frames - 1, n_frames)
    new_indices = np.linspace(0, n_frames - 1, target_len)
    
    resampled = np.zeros((target_len, FEATURE_DIM), dtype=np.float32)
    for d in range(FEATURE_DIM):
        resampled[:, d] = np.interp(new_indices, orig_indices, feats[:, d])
        
    return resampled


class SignDataset(Dataset):
    def __init__(self, samples: List[dict], label_to_idx: Dict[str, int]):
        self.tensors = []
        self.labels = []
        self.metadata = []
        
        for s in samples:
            fname = s["file"].replace(".mp4", ".json")
            fpath = LANDMARKS_DIR / fname
            if not fpath.exists():
                continue
            gloss = s["gloss"].lower()
            if gloss not in label_to_idx:
                continue
            t = load_sequence_tensor(fpath)
            self.tensors.append(torch.tensor(t, dtype=torch.float32))
            self.labels.append(label_to_idx[gloss])
            self.metadata.append(s)
            
    def __len__(self):
        return len(self.labels)
        
    def __getitem__(self, idx):
        return self.tensors[idx], self.labels[idx]


class SignTemporalClassifier(nn.Module):
    """
    Temporal Sequence Model:
    1D Conv feature projection + LayerNorm + Bidirectional GRU + Temporal MaxPool + Classification head.
    """
    def __init__(self, in_features: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.conv1 = nn.Conv1d(in_features, hidden_dim, kernel_size=3, padding=1)
        self.norm1 = nn.BatchNorm1d(hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_classes),
        )
        
    def forward(self, x):
        # x: (B, T, D) -> Conv1d expects (B, D, T)
        x = x.transpose(1, 2)
        x = self.dropout(self.relu(self.norm1(self.conv1(x))))
        x = x.transpose(1, 2) # (B, T, H)
        out, _ = self.gru(x)  # (B, T, 2*H)
        pooled = torch.max(out, dim=1)[0] # (B, 2*H)
        logits = self.fc(pooled)
        return logits


def train_and_eval():
    print("=" * 65)
    print("SignAI Temporal Landmark Classifier Training")
    print("=" * 65)
    
    if not SPLITS_PATH.exists():
        raise FileNotFoundError(f"Splits file not found: {SPLITS_PATH}")
        
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)
        
    train_samples = splits["train"]
    val_samples = splits["val"]
    test_samples = splits["test"]
    
    # Collect all unique gloss labels
    all_glosses = sorted(list(set(s["gloss"].lower() for s in train_samples + val_samples + test_samples)))
    label_to_idx = {g: idx for idx, g in enumerate(all_glosses)}
    idx_to_label = {idx: g for g, idx in label_to_idx.items()}
    num_classes = len(all_glosses)
    
    print(f"Dataset summary: {num_classes} classes, {len(train_samples)} train, {len(val_samples)} val, {len(test_samples)} test")
    print(f"Classes: {', '.join(all_glosses)}")
    
    train_ds = SignDataset(train_samples, label_to_idx)
    val_ds = SignDataset(val_samples, label_to_idx)
    test_ds = SignDataset(test_samples, label_to_idx)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    
    device = torch.device("cpu")
    model = SignTemporalClassifier(FEATURE_DIM, hidden_dim=32, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    
    history = []
    best_loss = 1e9
    
    print("\nStarting Training on CPU...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_train_loss = 0.0
        correct = 0
        total = 0
        
        for x, y in train_loader:
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            
            total_train_loss += loss.item() * len(y)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
            total += len(y)
            
        train_loss = total_train_loss / max(1, total)
        train_acc = correct / max(1, total)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for x, y in val_loader:
                logits = model(x)
                loss = criterion(logits, y)
                val_loss += loss.item() * len(y)
                preds = torch.argmax(logits, dim=1)
                val_correct += (preds == y).sum().item()
                val_total += len(y)
                
        val_loss = val_loss / max(1, val_total) if val_total > 0 else 0.0
        val_acc = val_correct / max(1, val_total) if val_total > 0 else 0.0
        
        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
        })
        
        if epoch % 5 == 0 or epoch == EPOCHS:
            print(f"Epoch [{epoch:2d}/{EPOCHS}] | Train Loss: {train_loss:.4f} (Acc: {train_acc*100:.1f}%) | Val Loss: {val_loss:.4f} (Acc: {val_acc*100:.1f}%)")
            
    # Final Evaluation on Held-Out Test Split (unseen signers)
    model.eval()
    test_correct = 0
    test_total = 0
    per_class_results = {g: {"total": 0, "correct": 0, "tp": 0, "fp": 0, "fn": 0} for g in all_glosses}
    confusion_mat = {true_g: {pred_g: 0 for pred_g in all_glosses} for true_g in all_glosses}
    
    with torch.no_grad():
        for x, y in test_loader:
            logits = model(x)
            preds = torch.argmax(logits, dim=1)
            for true_y, pred_y in zip(y.tolist(), preds.tolist()):
                true_lbl = idx_to_label[true_y]
                pred_lbl = idx_to_label[pred_y]
                confusion_mat[true_lbl][pred_lbl] += 1
                per_class_results[true_lbl]["total"] += 1
                if true_y == pred_y:
                    per_class_results[true_lbl]["correct"] += 1
                    per_class_results[true_lbl]["tp"] += 1
                    test_correct += 1
                else:
                    per_class_results[true_lbl]["fn"] += 1
                    per_class_results[pred_lbl]["fp"] += 1
                test_total += 1
                
    test_acc = test_correct / max(1, test_total) if test_total > 0 else 0.0
    print("\n" + "=" * 65)
    print("HELD-OUT TEST SET EVALUATION (Unseen Signers)")
    print("=" * 65)
    print(f"Overall Test Accuracy: {test_acc * 100:.1f}% ({test_correct}/{test_total} correct)")
    for g, r in per_class_results.items():
        if r["total"] > 0:
            acc = (r["correct"] / r["total"]) * 100
            prec = (r["tp"] / (r["tp"] + r["fp"])) * 100 if (r["tp"] + r["fp"]) > 0 else 0.0
            rec = (r["tp"] / (r["tp"] + r["fn"])) * 100 if (r["tp"] + r["fn"]) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            print(f"  Class [{g.upper():<10s}]: Acc: {acc:.1f}% | Prec: {prec:.1f}% | Rec: {rec:.1f}% | F1: {f1:.1f}%")
            
    # Save Model Checkpoint & Metadata
    ckpt_path = MODELS_DIR / "checkpoint.pt"
    torch.save(model.state_dict(), ckpt_path)
    
    label_map_path = MODELS_DIR / "label_map.json"
    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump({"label_to_idx": label_to_idx, "idx_to_label": idx_to_label}, f, indent=2)
        
    cfg_path = MODELS_DIR / "config.json"
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump({
            "model_type": "SignTemporalClassifier (Conv1d + BiGRU)",
            "feature_dim": FEATURE_DIM,
            "seq_len": SEQ_LEN,
            "hidden_dim": 32,
            "num_classes": num_classes,
            "seed": SEED,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "purpose": "Sign classification from kinematics sequence (distinct from 3D animation generation)",
        }, f, indent=2)

    cm_path = MODELS_DIR / "confusion_matrix.json"
    with open(cm_path, "w", encoding="utf-8") as f:
        json.dump(confusion_mat, f, indent=2)
        
    metrics_path = MODELS_DIR / "eval_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({
            "final_train_loss": history[-1]["train_loss"],
            "final_train_acc": history[-1]["train_acc"],
            "final_val_loss": history[-1]["val_loss"],
            "final_val_acc": history[-1]["val_acc"],
            "held_out_test_acc": round(test_acc, 4),
            "per_class": per_class_results,
            "confusion_matrix": confusion_mat,
            "history": history,
        }, f, indent=2)
        
    print(f"\nArtifacts saved to: {MODELS_DIR}")
    print("  - checkpoint.pt")
    print("  - label_map.json")
    print("  - config.json")
    print("  - confusion_matrix.json")
    print("  - eval_metrics.json")
    print("=" * 65)


if __name__ == "__main__":
    train_and_eval()
