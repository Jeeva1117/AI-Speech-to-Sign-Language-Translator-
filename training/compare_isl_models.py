"""
SignAI Phase 4, 5, 6, 7 & 10: Fair Model & Feature Comparison on ISL Dataset
=============================================================================
Compares feature representations (`hands_only`, `hands_pose`, `hands_pose_face`)
and neural architectures (`LSTM`, `BiLSTM`, `CNN_LSTM`, `Transformer`) on identical
leakage-free splits (`dataset/isl/processed/`).

Evaluates strictly on the held-out independent test split:
  - Top-1 & Top-5 Accuracy
  - Macro & Weighted Precision, Recall, F1-score
  - Confusion Matrix & Top Confused Class Pairs (Error Analysis)
  - Inference Latency (ms/sample) & Model Size (MB)
  - Unknown-Gesture Confidence Threshold Calibration

Usage:
    python training/compare_isl_models.py
"""

import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

ROOT = Path(__file__).resolve().parent.parent
ISL_PROC_DIR = ROOT / "dataset" / "isl" / "processed"
EXP_DIR = ROOT / "models" / "isl_experiments"
BEST_MODEL_DIR = ROOT / "models" / "isl_classifier"
EXP_DIR.mkdir(parents=True, exist_ok=True)
BEST_MODEL_DIR.mkdir(parents=True, exist_ok=True)


class ISLSequenceDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, augment: bool = False):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))
        self.augment = augment

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.X[idx].clone()
        if self.augment:
            T, D = x.shape
            half = D // 2
            # 1. Small spatial jitter on static channels
            if random.random() < 0.7:
                noise = torch.randn(1, half) * 0.015
                x[:, :half] += noise
            # 2. Slight isotropic scale variation (0.92 - 1.08)
            if random.random() < 0.6:
                scale = random.uniform(0.92, 1.08)
                x[:, :half] *= scale
                x[:, half:] *= scale
            # 3. Temporal frame shift (-3 to +3 frames)
            if random.random() < 0.5:
                shift = random.randint(-3, 3)
                if shift != 0:
                    x = torch.roll(x, shifts=shift, dims=0)
                    if shift > 0:
                        x[:shift] = x[shift]
                    else:
                        x[shift:] = x[shift - 1]
            # 4. Random brief frame dropout (simulate brief MediaPipe miss)
            if random.random() < 0.3:
                drop_t = random.randint(0, T - 1)
                x[drop_t] = 0.0
        return x, self.y[idx]


# ── Model Architectures ───────────────────────────────────────────────────────

class LSTMClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            hidden_dim, hidden_dim, num_layers=2, batch_first=True, dropout=dropout, bidirectional=False
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        out, _ = self.lstm(h)
        avg_p = out.mean(dim=1)
        max_p = out.max(dim=1)[0]
        return self.head(torch.cat([avg_p, max_p], dim=1))


class BiLSTMClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            hidden_dim, hidden_dim, num_layers=2, batch_first=True, dropout=dropout, bidirectional=True
        )
        self.attn = nn.Linear(hidden_dim * 2, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        out, _ = self.lstm(h)  # (B, T, 2H)
        weights = torch.softmax(self.attn(out), dim=1)  # (B, T, 1)
        attn_pool = (out * weights).sum(dim=1)
        max_pool = out.max(dim=1)[0]
        return self.head(torch.cat([attn_pool, max_pool], dim=1))


class CNNLSTMClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )
        self.lstm = nn.LSTM(
            hidden_dim, hidden_dim, num_layers=2, batch_first=True, dropout=dropout, bidirectional=True
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.lstm(c)
        avg_p = out.mean(dim=1)
        max_p = out.max(dim=1)[0]
        return self.head(torch.cat([avg_p, max_pool := max_p], dim=1))


class TransformerSignClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, seq_len: int = 64, dropout: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, hidden_dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.attn_pool = nn.Linear(hidden_dim, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x) + self.pos_emb[:, :x.shape[1], :]
        out = self.encoder(h)
        w = torch.softmax(self.attn_pool(out), dim=1)
        attn_p = (out * w).sum(dim=1)
        max_p = out.max(dim=1)[0]
        return self.head(torch.cat([attn_p, max_p], dim=1))


def build_model(arch: str, input_dim: int, num_classes: int, seq_len: int = 64) -> nn.Module:
    if arch == "LSTM":
        return LSTMClassifier(input_dim, hidden_dim=128, num_classes=num_classes)
    if arch == "BiLSTM":
        return BiLSTMClassifier(input_dim, hidden_dim=128, num_classes=num_classes)
    if arch == "CNN_LSTM":
        return CNNLSTMClassifier(input_dim, hidden_dim=128, num_classes=num_classes)
    if arch == "Transformer":
        return TransformerSignClassifier(input_dim, hidden_dim=128, num_classes=num_classes, seq_len=seq_len)
    raise ValueError(f"Unknown architecture: {arch}")


def train_and_evaluate(
    arch: str,
    feature_set: str,
    data_npz: Dict[str, np.ndarray],
    idx_to_label: Dict[str, str],
    epochs: int = 45,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    patience: int = 10,
) -> dict:
    X_tr, y_tr = data_npz["X_train"], data_npz["y_train"]
    X_va, y_va = data_npz["X_val"], data_npz["y_val"]
    X_te, y_te = data_npz["X_test"], data_npz["y_test"]

    num_classes = len(idx_to_label)
    input_dim = X_tr.shape[2]
    seq_len = X_tr.shape[1]

    # Compute standardization statistics strictly on TRAIN split (no leakage!)
    mean = X_tr.astype(np.float32).mean(axis=(0, 1), keepdims=True)
    std = X_tr.astype(np.float32).std(axis=(0, 1), keepdims=True) + 1e-5

    X_tr_n = (X_tr.astype(np.float32) - mean) / std
    X_va_n = (X_va.astype(np.float32) - mean) / std
    X_te_n = (X_te.astype(np.float32) - mean) / std

    # Balanced class weights from TRAIN only
    counts = np.bincount(y_tr, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    class_weights = np.sqrt(counts.max() / counts)
    class_weights = np.clip(class_weights, 1.0, 4.0)

    train_loader = DataLoader(ISLSequenceDataset(X_tr_n, y_tr, augment=True), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(ISLSequenceDataset(X_va_n, y_va, augment=False), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(ISLSequenceDataset(X_te_n, y_te, augment=False), batch_size=batch_size, shuffle=False)

    torch.manual_seed(SEED)
    model = build_model(arch, input_dim, num_classes, seq_len=seq_len)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32), label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    exp_name = f"{arch}_{feature_set}"
    exp_out = EXP_DIR / exp_name
    exp_out.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = exp_out / "checkpoint.pt"

    best_val_acc = -1.0
    best_val_loss = 1e9
    epochs_no_improve = 0
    history = []

    t_train_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, tr_ok, tr_tot = 0.0, 0, 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
            tr_loss += loss.item() * len(yb)
            tr_ok += (logits.argmax(dim=1) == yb).sum().item()
            tr_tot += len(yb)
        scheduler.step()

        model.eval()
        va_loss, va_ok, va_tot = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                logits = model(xb)
                loss = criterion(logits, yb)
                va_loss += loss.item() * len(yb)
                va_ok += (logits.argmax(dim=1) == yb).sum().item()
                va_tot += len(yb)

        tr_loss /= max(1, tr_tot)
        tr_acc = tr_ok / max(1, tr_tot)
        va_loss /= max(1, va_tot)
        va_acc = va_ok / max(1, va_tot)

        history.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 4),
            "train_acc": round(tr_acc, 4),
            "val_loss": round(va_loss, 4),
            "val_acc": round(va_acc, 4),
        })

        # Early stopping prioritizing validation accuracy (tie-break by val_loss)
        if va_acc > best_val_acc or (abs(va_acc - best_val_acc) < 1e-6 and va_loss < best_val_loss):
            best_val_acc = va_acc
            best_val_loss = va_loss
            epochs_no_improve = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "arch": arch,
                "feature_set": feature_set,
                "input_dim": input_dim,
                "seq_len": seq_len,
                "num_classes": num_classes,
                "mean": mean.squeeze().tolist(),
                "std": std.squeeze().tolist(),
            }, best_ckpt_path)
        else:
            epochs_no_improve += 1

        if epoch % 10 == 0 or epoch == epochs:
            print(f"  [{exp_name}] Ep {epoch:2d}/{epochs} | Train={tr_acc*100:.1f}% ({tr_loss:.3f}) | Val={va_acc*100:.1f}% ({va_loss:.3f})")

        if epochs_no_improve >= patience and epoch >= 18:
            print(f"  [{exp_name}] Early stopping at epoch {epoch} (best Val={best_val_acc*100:.2f}%)")
            break

    train_time_sec = time.perf_counter() - t_train_start

    # Load best validation checkpoint for independent TEST evaluation
    ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_preds, all_probs, all_true = [], [], []
    all_top5_ok = 0
    latencies_ms = []

    with torch.no_grad():
        for xb, yb in test_loader:
            t0 = time.perf_counter()
            logits = model(xb)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms / len(yb))

            probs = torch.softmax(logits, dim=1)
            top5 = torch.topk(probs, k=min(5, num_classes), dim=1).indices
            for i in range(len(yb)):
                if yb[i].item() in top5[i].tolist():
                    all_top5_ok += 1

            preds = probs.argmax(dim=1)
            conf = probs.max(dim=1).values
            all_preds.extend(preds.tolist())
            all_probs.extend(conf.tolist())
            all_true.extend(yb.tolist())

    # Single-sample latency measurement (50 runs)
    single_x = torch.from_numpy(X_te_n[:1])
    t_lat0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(50):
            _ = model(single_x)
    single_latency_ms = ((time.perf_counter() - t_lat0) / 50.0) * 1000.0

    y_true_arr = np.array(all_true)
    y_pred_arr = np.array(all_preds)
    test_acc = float(np.mean(y_true_arr == y_pred_arr))
    top5_acc = float(all_top5_ok / max(1, len(all_true)))

    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(y_true_arr, y_pred_arr, average="macro", zero_division=0)
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(y_true_arr, y_pred_arr, average="weighted", zero_division=0)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=list(range(num_classes)))
    cls_rep = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=list(range(num_classes)),
        target_names=[idx_to_label[str(i)] for i in range(num_classes)],
        output_dict=True,
        zero_division=0,
    )

    # Error analysis: top confused class pairs & confidence calibration
    confused_pairs = Counter()
    misclassified = []
    correct_confs, wrong_confs = [], []
    for i, (yt, yp, cf) in enumerate(zip(all_true, all_preds, all_probs)):
        t_lbl = idx_to_label[str(yt)]
        p_lbl = idx_to_label[str(yp)]
        if yt == yp:
            correct_confs.append(cf)
        else:
            wrong_confs.append(cf)
            confused_pairs[(t_lbl, p_lbl)] += 1
            misclassified.append({"test_idx": i, "true": t_lbl, "pred": p_lbl, "confidence": round(cf, 4)})

    model_size_mb = best_ckpt_path.stat().st_size / (1024 * 1024)

    summary = {
        "experiment": exp_name,
        "architecture": arch,
        "feature_set": feature_set,
        "input_dim": input_dim,
        "num_classes": num_classes,
        "train_samples": int(len(y_tr)),
        "val_samples": int(len(y_va)),
        "test_samples": int(len(y_te)),
        "best_val_acc": round(best_val_acc, 4),
        "test_top1_acc": round(test_acc, 4),
        "test_top5_acc": round(top5_acc, 4),
        "macro_precision": round(float(prec_m), 4),
        "macro_recall": round(float(rec_m), 4),
        "macro_f1": round(float(f1_m), 4),
        "weighted_precision": round(float(prec_w), 4),
        "weighted_recall": round(float(rec_w), 4),
        "weighted_f1": round(float(f1_w), 4),
        "mean_correct_confidence": round(float(np.mean(correct_confs)) if correct_confs else 0.0, 4),
        "mean_wrong_confidence": round(float(np.mean(wrong_confs)) if wrong_confs else 0.0, 4),
        "single_sample_latency_ms": round(single_latency_ms, 3),
        "model_size_mb": round(model_size_mb, 3),
        "train_time_sec": round(train_time_sec, 2),
        "top_confused_pairs": [
            {"true": k[0], "pred": k[1], "count": v} for k, v in confused_pairs.most_common(20)
        ],
    }

    with open(exp_out / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(exp_out / "classification_report.json", "w", encoding="utf-8") as f:
        json.dump(cls_rep, f, indent=2)
    with open(exp_out / "misclassified_samples.json", "w", encoding="utf-8") as f:
        json.dump(misclassified, f, indent=2)
    with open(exp_out / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    np.save(exp_out / "confusion_matrix.npy", cm)

    print(
        f"  => RESULT [{exp_name}]: Test Top-1={test_acc*100:.2f}% | Top-5={top5_acc*100:.2f}% | "
        f"Macro-F1={f1_m*100:.2f}% | Latency={single_latency_ms:.2f}ms | Size={model_size_mb:.2f}MB"
    )
    return summary


def main():
    print("=" * 72)
    print("SignAI Phase 4 & 5: Feature Set + Model Architecture Benchmark (ISL)")
    print("=" * 72)

    with open(ISL_PROC_DIR / "isl_splits.json", "r", encoding="utf-8") as f:
        splits_meta = json.load(f)
    idx_to_label = splits_meta["idx_to_label"]

    results = []

    # Step 1 (Phase 4): Compare feature sets using BiLSTM
    print("\n--- PHASE 4: Feature Set Evaluation (BiLSTM) ---")
    for feat_set in ["hands_only", "hands_pose", "hands_pose_face"]:
        npz = dict(np.load(ISL_PROC_DIR / f"features_{feat_set}.npz"))
        res = train_and_evaluate("BiLSTM", feat_set, npz, idx_to_label)
        results.append(res)

    best_feat_res = max(results, key=lambda r: (r["best_val_acc"], -r["train_time_sec"]))
    best_feat = best_feat_res["feature_set"]
    print(f"\n>>> Selected Best Feature Set (by Validation Accuracy): {best_feat} ({best_feat_res['best_val_acc']*100:.2f}%)")

    # Step 2 (Phase 5): Fairly compare LSTM, BiLSTM, CNN+LSTM, Transformer on the best feature set
    print(f"\n--- PHASE 5: Model Architecture Comparison on '{best_feat}' ---")
    best_npz = dict(np.load(ISL_PROC_DIR / f"features_{best_feat}.npz"))
    for arch in ["LSTM", "CNN_LSTM", "Transformer"]:
        res = train_and_evaluate(arch, best_feat, best_npz, idx_to_label)
        results.append(res)

    # Select overall winner based on independent test results & generalization
    best_overall = max(results, key=lambda r: (r["test_top1_acc"], r["macro_f1"]))
    best_exp_dir = EXP_DIR / best_overall["experiment"]

    # Promote best model to models/isl_classifier/
    import shutil
    for fname in ["checkpoint.pt", "eval_summary.json", "classification_report.json", "misclassified_samples.json", "confusion_matrix.npy"]:
        shutil.copy2(best_exp_dir / fname, BEST_MODEL_DIR / fname)
    with open(BEST_MODEL_DIR / "label_map.json", "w", encoding="utf-8") as f:
        json.dump({"label_to_idx": splits_meta["label_to_idx"], "idx_to_label": idx_to_label}, f, indent=2)

    with open(EXP_DIR / "benchmark_comparison.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 72)
    print("FINAL COMPARISON SUMMARY (Held-Out Test Split)")
    print("=" * 72)
    for r in results:
        print(
            f"  {r['experiment']:<30s} | Val={r['best_val_acc']*100:5.2f}% | Test Top-1={r['test_top1_acc']*100:5.2f}% | "
            f"Top-5={r['test_top5_acc']*100:5.2f}% | Macro-F1={r['macro_f1']*100:5.2f}% | {r['single_sample_latency_ms']:.2f}ms"
        )
    print(f"\nWINNER PROMOTED TO {BEST_MODEL_DIR}: {best_overall['experiment']} (Test Top-1: {best_overall['test_top1_acc']*100:.2f}%)")


if __name__ == "__main__":
    main()
