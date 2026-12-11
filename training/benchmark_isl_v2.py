"""
SignAI Stage 2A: Leakage-Free ISL Model Benchmark (v2)
=====================================================
Trains and evaluates LSTM, BiLSTM, CNN_LSTM, and Transformer on BOTH:
  - hands_pose      (360 dims) — exact parity with current video upload inference
  - hands_pose_face (426 dims) — Parquet holistic benchmark (+ simulated no-face video mode)

Reads strictly from:
  - dataset/isl/processed_v2/

Saves strictly to:
  - models/isl_experiments_v2/<arch>_<feature_set>/
  - reports/audit_v2/benchmark_comparison_v2.json

Never overwrites models/isl_classifier/ or models/isl_experiments/.
Runs sequentially (one experiment at a time) with CPU-friendly settings.
Model selection & early stopping use ONLY validation accuracy/loss (never test set).
"""

import argparse
import gc
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.compare_isl_models import ISLSequenceDataset, build_model

SEED = 42
PROC_V2_DIR = ROOT / "dataset" / "isl" / "processed_v2"
EXP_V2_DIR = ROOT / "models" / "isl_experiments_v2"
AUDIT_V2_DIR = ROOT / "reports" / "audit_v2"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate_model(
    model: nn.Module,
    X_te_norm: np.ndarray,
    y_te: np.ndarray,
    idx_to_label: Dict[str, str],
    num_classes: int,
) -> dict:
    model.eval()
    test_loader = DataLoader(ISLSequenceDataset(X_te_norm, y_te, augment=False), batch_size=32, shuffle=False)

    all_preds, all_probs, all_true = [], [], []
    all_top5_ok = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            logits = model(xb)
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

    # Single-sample CPU latency (50 warmup-free runs after 5 warmups)
    single_x = torch.from_numpy(X_te_norm[:1])
    with torch.no_grad():
        for _ in range(5):
            _ = model(single_x)
        t0 = time.perf_counter()
        for _ in range(50):
            _ = model(single_x)
    single_latency_ms = ((time.perf_counter() - t0) / 50.0) * 1000.0

    y_true_arr = np.array(all_true)
    y_pred_arr = np.array(all_preds)
    top1_acc = float(np.mean(y_true_arr == y_pred_arr))
    top5_acc = float(all_top5_ok / max(1, len(all_true)))

    eval_labels = sorted(set(y_true_arr.tolist()))
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=eval_labels, average="macro", zero_division=0
    )
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=eval_labels, average="weighted", zero_division=0
    )

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=list(range(num_classes)))
    cls_rep = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=list(range(num_classes)),
        target_names=[idx_to_label[str(i)] for i in range(num_classes)],
        output_dict=True,
        zero_division=0,
    )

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

    return {
        "top1_acc": top1_acc,
        "top5_acc": top5_acc,
        "evaluated_classes_in_test": len(eval_labels),
        "macro_precision": float(prec_m),
        "macro_recall": float(rec_m),
        "macro_f1": float(f1_m),
        "weighted_precision": float(prec_w),
        "weighted_recall": float(rec_w),
        "weighted_f1": float(f1_w),
        "mean_correct_confidence": float(np.mean(correct_confs)) if correct_confs else 0.0,
        "mean_wrong_confidence": float(np.mean(wrong_confs)) if wrong_confs else 0.0,
        "single_latency_ms": float(single_latency_ms),
        "top_confused_pairs": [
            {"true": k[0], "pred": k[1], "count": v} for k, v in confused_pairs.most_common(20)
        ],
        "cm": cm,
        "cls_rep": cls_rep,
        "misclassified": misclassified,
    }


def run_single_experiment(
    arch: str,
    feature_set: str,
    idx_to_label: Dict[str, str],
    epochs: int = 45,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    patience: int = 10,
) -> dict:
    set_seed(SEED)
    EXP_V2_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_V2_DIR.mkdir(parents=True, exist_ok=True)

    exp_name = f"{arch}_{feature_set}"
    exp_out = EXP_V2_DIR / exp_name
    exp_out.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = exp_out / "checkpoint.pt"

    npz = dict(np.load(PROC_V2_DIR / f"features_{feature_set}.npz"))
    X_tr, y_tr = npz["X_train"], npz["y_train"]
    X_va, y_va = npz["X_val"], npz["y_val"]
    X_te, y_te = npz["X_test"], npz["y_test"]

    num_classes = len(idx_to_label)
    input_dim = int(X_tr.shape[2])
    seq_len = int(X_tr.shape[1])

    # Fit normalization strictly on TRAIN split
    mean = X_tr.astype(np.float32).mean(axis=(0, 1), keepdims=True)
    std = X_tr.astype(np.float32).std(axis=(0, 1), keepdims=True) + 1e-5

    X_tr_n = (X_tr.astype(np.float32) - mean) / std
    X_va_n = (X_va.astype(np.float32) - mean) / std
    X_te_n = (X_te.astype(np.float32) - mean) / std

    counts = np.bincount(y_tr, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    class_weights = np.clip(np.sqrt(counts.max() / counts), 1.0, 4.0)

    train_loader = DataLoader(ISLSequenceDataset(X_tr_n, y_tr, augment=True), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(ISLSequenceDataset(X_va_n, y_va, augment=False), batch_size=batch_size, shuffle=False)

    model = build_model(arch, input_dim, num_classes, seq_len=seq_len)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32), label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_acc = -1.0
    best_val_loss = 1e9
    epochs_no_improve = 0
    history = []

    print(f"\n>>> Starting [{exp_name}] (train={len(y_tr)}, val={len(y_va)}, test={len(y_te)}, dim={input_dim})", flush=True)
    t_start = time.perf_counter()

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
                "split_version": "v2",
            }, best_ckpt_path)
        else:
            epochs_no_improve += 1

        if epoch % 5 == 0 or epoch == epochs:
            print(
                f"  [{exp_name}] Ep {epoch:2d}/{epochs} | Train={tr_acc*100:.2f}% ({tr_loss:.3f}) | "
                f"Val={va_acc*100:.2f}% ({va_loss:.3f}) | BestVal={best_val_acc*100:.2f}%",
                flush=True,
            )

        if epochs_no_improve >= patience and epoch >= 18:
            print(f"  [{exp_name}] Early stopping at epoch {epoch} (best Val={best_val_acc*100:.2f}%)", flush=True)
            break

    train_time_sec = time.perf_counter() - t_start

    # Load best validation checkpoint for untouched TEST evaluation
    ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    ev = evaluate_model(model, X_te_n, y_te, idx_to_label, num_classes)
    model_size_mb = best_ckpt_path.stat().st_size / (1024 * 1024)

    summary = {
        "split_version": "v2",
        "experiment": exp_name,
        "architecture": arch,
        "feature_set": feature_set,
        "input_dim": input_dim,
        "num_classes": num_classes,
        "evaluated_classes_in_test": ev["evaluated_classes_in_test"],
        "train_samples": int(len(y_tr)),
        "val_samples": int(len(y_va)),
        "test_samples": int(len(y_te)),
        "epochs_run": len(history),
        "best_val_acc": round(best_val_acc, 4),
        "test_top1_acc": round(ev["top1_acc"], 4),
        "test_top5_acc": round(ev["top5_acc"], 4),
        "macro_precision": round(ev["macro_precision"], 4),
        "macro_recall": round(ev["macro_recall"], 4),
        "macro_f1": round(ev["macro_f1"], 4),
        "weighted_precision": round(ev["weighted_precision"], 4),
        "weighted_recall": round(ev["weighted_recall"], 4),
        "weighted_f1": round(ev["weighted_f1"], 4),
        "mean_correct_confidence": round(ev["mean_correct_confidence"], 4),
        "mean_wrong_confidence": round(ev["mean_wrong_confidence"], 4),
        "single_sample_latency_ms": round(ev["single_latency_ms"], 3),
        "model_size_mb": round(model_size_mb, 3),
        "train_time_sec": round(train_time_sec, 2),
        "top_confused_pairs": ev["top_confused_pairs"],
    }

    if feature_set == "hands_pose_face":
        X_te_nf = X_te.astype(np.float32).copy()
        X_te_nf[:, :, 180:213] = mean[:, :, 180:213]
        X_te_nf[:, :, 393:426] = mean[:, :, 393:426]
        X_te_nf_n = (X_te_nf - mean) / std
        ev_nf = evaluate_model(model, X_te_nf_n, y_te, idx_to_label, num_classes)
        summary["video_mode_no_face_top1_acc"] = round(ev_nf["top1_acc"], 4)
        summary["video_mode_no_face_top5_acc"] = round(ev_nf["top5_acc"], 4)
        summary["video_mode_no_face_macro_f1"] = round(ev_nf["macro_f1"], 4)

    with open(exp_out / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(exp_out / "classification_report.json", "w", encoding="utf-8") as f:
        json.dump(ev["cls_rep"], f, indent=2)
    with open(exp_out / "misclassified_samples.json", "w", encoding="utf-8") as f:
        json.dump(ev["misclassified"], f, indent=2)
    with open(exp_out / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    np.save(exp_out / "confusion_matrix.npy", ev["cm"])

    print(
        f"  => DONE [{exp_name}]: Val={best_val_acc*100:.2f}% | Test Top-1={ev['top1_acc']*100:.2f}% | "
        f"Top-5={ev['top5_acc']*100:.2f}% | Macro-F1={ev['macro_f1']*100:.2f}% | "
        f"Lat={ev['single_latency_ms']:.2f}ms | Size={model_size_mb:.2f}MB | Time={train_time_sec/60:.1f}m",
        flush=True,
    )

    del X_tr, X_va, X_te, X_tr_n, X_va_n, X_te_n, npz, model
    gc.collect()
    return summary


def aggregate_comparison() -> None:
    summaries: List[dict] = []
    for sub in sorted(EXP_V2_DIR.iterdir()):
        sp = sub / "eval_summary.json"
        if sp.exists():
            with open(sp, "r", encoding="utf-8") as f:
                summaries.append(json.load(f))

    old_bench_path = ROOT / "models" / "isl_experiments" / "benchmark_comparison.json"
    old_bench = json.loads(old_bench_path.read_text(encoding="utf-8")) if old_bench_path.exists() else []

    out = {
        "split_version": "v2",
        "v2_results": summaries,
        "v1_reference_for_comparison": old_bench,
    }
    AUDIT_V2_DIR.mkdir(parents=True, exist_ok=True)
    with open(AUDIT_V2_DIR / "benchmark_comparison_v2.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    with open(EXP_V2_DIR / "benchmark_comparison_v2.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-set", choices=["hands_pose", "hands_pose_face", "all"], default="all")
    parser.add_argument("--arch", choices=["CNN_LSTM", "BiLSTM", "Transformer", "LSTM", "all"], default="all")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--patience", type=int, default=10)
    args = parser.parse_args()

    with open(PROC_V2_DIR / "isl_splits_v2.json", "r", encoding="utf-8") as f:
        splits_meta = json.load(f)
    idx_to_label = splits_meta["idx_to_label"]

    feat_sets = ["hands_pose", "hands_pose_face"] if args.feature_set == "all" else [args.feature_set]
    archs = ["CNN_LSTM", "BiLSTM", "Transformer", "LSTM"] if args.arch == "all" else [args.arch]

    for fs in feat_sets:
        for arch in archs:
            run_single_experiment(arch, fs, idx_to_label, epochs=args.epochs, patience=args.patience)
            aggregate_comparison()


if __name__ == "__main__":
    main()
