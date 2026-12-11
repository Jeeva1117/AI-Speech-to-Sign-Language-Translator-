 """
SignAI Stage 2B: Leakage-Free V2 Sequential Training & Validation-Only Selection
==============================================================================
Uses ONLY:
  - dataset/isl/processed_v2/isl_splits_v2.json
  - dataset/isl/processed_v2/features_hands_pose.npz (360-dim Hands + Pose)

Saves ALL checkpoints, configs, logs, and evaluation outputs to:
  D:\\ISL_Experiments_V2\\

Copies final summary/audit reports to:
  reports/audit_v2/

Strict separation of phases:
  1. --phase train --arch <CNN_LSTM|BiLSTM|LSTM|Transformer>
     Fits on X_train, tunes/early-stops on X_val ONLY. Does NOT load X_test.
  2. --phase select_and_evaluate
     Selects the winning model strictly from validation results, then evaluates
     all trained models once on the untouched X_test split.
"""

import argparse
import gc
import json
import os
import random
import shutil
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
FEATURE_SET = "hands_pose"
PROC_V2_DIR = ROOT / "dataset" / "isl" / "processed_v2"
AUDIT_V2_DIR = ROOT / "reports" / "audit_v2"
OUT_ROOT = Path(r"D:\ISL_Experiments_V2")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _log(msg: str, log_path: Path) -> None:
    print(msg, flush=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def train_single(arch: str, epochs: int = 45, batch_size: int = 32, lr: float = 1.5e-3, patience: int = 10) -> dict:
    set_seed(SEED)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    exp_name = f"{arch}_{FEATURE_SET}"
    exp_dir = OUT_ROOT / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    log_path = exp_dir / "train.log"
    log_path.write_text("", encoding="utf-8")

    with open(PROC_V2_DIR / "isl_splits_v2.json", "r", encoding="utf-8") as f:
        splits_meta = json.load(f)
    idx_to_label = splits_meta["idx_to_label"]
    num_classes = len(idx_to_label)

    # Load ONLY train and val during training phase (never touch X_test!)
    npz = np.load(PROC_V2_DIR / f"features_{FEATURE_SET}.npz")
    X_tr, y_tr = npz["X_train"], npz["y_train"]
    X_va, y_va = npz["X_val"], npz["y_val"]
    npz.close()

    input_dim = int(X_tr.shape[2])
    seq_len = int(X_tr.shape[1])

    mean = X_tr.astype(np.float32).mean(axis=(0, 1), keepdims=True)
    std = X_tr.astype(np.float32).std(axis=(0, 1), keepdims=True) + 1e-5

    X_tr_n = (X_tr.astype(np.float32) - mean) / std
    X_va_n = (X_va.astype(np.float32) - mean) / std

    counts = np.bincount(y_tr, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    class_weights = np.clip(np.sqrt(counts.max() / counts), 1.0, 4.0)

    train_loader = DataLoader(ISLSequenceDataset(X_tr_n, y_tr, augment=True), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(ISLSequenceDataset(X_va_n, y_va, augment=False), batch_size=batch_size, shuffle=False)

    model = build_model(arch, input_dim, num_classes, seq_len=seq_len)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32), label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    config = {
        "stage": "2B",
        "split_file": str(PROC_V2_DIR / "isl_splits_v2.json"),
        "feature_set": FEATURE_SET,
        "architecture": arch,
        "input_dim": input_dim,
        "seq_len": seq_len,
        "num_classes": num_classes,
        "seed": SEED,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": 2e-4,
        "label_smoothing": 0.05,
        "patience": patience,
        "train_samples": int(len(y_tr)),
        "val_samples": int(len(y_va)),
    }
    (exp_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    best_val_acc = -1.0
    best_val_loss = 1e9
    best_epoch = 0
    epochs_no_improve = 0
    history = []
    ckpt_path = exp_dir / "checkpoint.pt"

    _log(f"=== Stage 2B Training [{exp_name}] | train={len(y_tr)}, val={len(y_va)}, dim={input_dim}, classes={num_classes} ===", log_path)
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
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "arch": arch,
                "feature_set": FEATURE_SET,
                "input_dim": input_dim,
                "seq_len": seq_len,
                "num_classes": num_classes,
                "mean": mean.squeeze().tolist(),
                "std": std.squeeze().tolist(),
                "split_version": "v2",
                "stage": "2B",
            }, ckpt_path)
        else:
            epochs_no_improve += 1

        if epoch % 5 == 0 or epoch == epochs:
            _log(
                f"  [{exp_name}] Ep {epoch:2d}/{epochs} | Train={tr_acc*100:.2f}% ({tr_loss:.3f}) | "
                f"Val={va_acc*100:.2f}% ({va_loss:.3f}) | BestVal={best_val_acc*100:.2f}% (ep {best_epoch})",
                log_path,
            )

        if epochs_no_improve >= patience and epoch >= 18:
            _log(f"  [{exp_name}] Early stopping at epoch {epoch} (best Val={best_val_acc*100:.2f}% at ep {best_epoch})", log_path)
            break

    train_time_sec = time.perf_counter() - t_start
    ckpt_size_mb = ckpt_path.stat().st_size / (1024 * 1024)

    val_summary = {
        "experiment": exp_name,
        "architecture": arch,
        "feature_set": FEATURE_SET,
        "input_dim": input_dim,
        "num_classes": num_classes,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "best_val_acc": round(best_val_acc, 4),
        "best_val_loss": round(best_val_loss, 4),
        "model_size_mb": round(ckpt_size_mb, 3),
        "train_time_sec": round(train_time_sec, 2),
        "checkpoint_path": str(ckpt_path),
    }

    (exp_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (exp_dir / "val_summary.json").write_text(json.dumps(val_summary, indent=2), encoding="utf-8")
    (exp_dir / "label_map.json").write_text(
        json.dumps({"label_to_idx": splits_meta["label_to_idx"], "idx_to_label": idx_to_label}, indent=2),
        encoding="utf-8",
    )

    _log(
        f"  => TRAIN DONE [{exp_name}]: BestVal={best_val_acc*100:.2f}% (loss={best_val_loss:.4f}, ep={best_epoch}) | "
        f"Size={ckpt_size_mb:.2f}MB | Duration={train_time_sec/60:.2f}m",
        log_path,
    )
    del X_tr, X_va, X_tr_n, X_va_n, model
    gc.collect()
    return val_summary


def select_and_evaluate(archs: List[str]) -> dict:
    with open(PROC_V2_DIR / "isl_splits_v2.json", "r", encoding="utf-8") as f:
        splits_meta = json.load(f)
    with open(AUDIT_V2_DIR / "split_audit_v2.json", "r", encoding="utf-8") as f:
        split_audit = json.load(f)

    idx_to_label = splits_meta["idx_to_label"]
    num_classes = len(idx_to_label)
    pcd = split_audit["per_class_distribution"]

    common_words = sorted([w for w, v in pcd.items() if v["train_samples"] > 0 and v["val_samples"] > 0 and v["test_samples"] > 0])
    test_supported_words = sorted([w for w, v in pcd.items() if v["test_samples"] > 0])
    no_test_words = sorted([w for w, v in pcd.items() if v["test_samples"] == 0])
    no_val_words = sorted([w for w, v in pcd.items() if v["val_samples"] == 0])
    one_burst_words = sorted([w for w, v in pcd.items() if v["total_bursts"] == 1])

    label_to_idx = splits_meta["label_to_idx"]
    test_supported_ids = [label_to_idx[w] for w in test_supported_words]
    common_ids = [label_to_idx[w] for w in common_words]

    # Step 1: Model selection strictly from validation results
    val_candidates = []
    for arch in archs:
        vs_path = OUT_ROOT / f"{arch}_{FEATURE_SET}" / "val_summary.json"
        if vs_path.exists():
            val_candidates.append(json.loads(vs_path.read_text(encoding="utf-8")))
    if not val_candidates:
        raise RuntimeError("No trained validation summaries found in D:\\ISL_Experiments_V2\\")

    selected = max(val_candidates, key=lambda r: (r["best_val_acc"], -r["best_val_loss"]))
    selection_record = {
        "selection_criterion": "Validation accuracy ONLY (tie-break: lowest validation loss). Test set NOT used for selection or threshold tuning.",
        "selected_experiment": selected["experiment"],
        "selected_architecture": selected["architecture"],
        "selected_checkpoint": selected["checkpoint_path"],
        "selected_best_val_acc": selected["best_val_acc"],
        "selected_best_val_loss": selected["best_val_loss"],
        "validation_ranking": sorted(val_candidates, key=lambda r: (-r["best_val_acc"], r["best_val_loss"])),
    }
    (OUT_ROOT / "selected_model_v2.json").write_text(json.dumps(selection_record, indent=2), encoding="utf-8")

    # Step 2: Final untouched Test evaluation across all trained models
    npz = np.load(PROC_V2_DIR / f"features_{FEATURE_SET}.npz")
    X_te_raw = npz["X_test"].astype(np.float32)
    y_te = npz["y_test"].astype(np.int64)
    npz.close()

    test_results = []
    for cand in val_candidates:
        exp_dir = OUT_ROOT / cand["experiment"]
        ckpt = torch.load(cand["checkpoint_path"], map_location="cpu", weights_only=True)
        model = build_model(ckpt["arch"], ckpt["input_dim"], ckpt["num_classes"], seq_len=ckpt["seq_len"])
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        mean = np.array(ckpt["mean"], dtype=np.float32).reshape(1, 1, -1)
        std = np.array(ckpt["std"], dtype=np.float32).reshape(1, 1, -1)
        X_te_n = (X_te_raw - mean) / std

        test_loader = DataLoader(ISLSequenceDataset(X_te_n, y_te, augment=False), batch_size=32, shuffle=False)
        all_preds, all_probs, all_true = [], [], []
        top5_ok = 0
        with torch.no_grad():
            for xb, yb in test_loader:
                logits = model(xb)
                probs = torch.softmax(logits, dim=1)
                top5 = torch.topk(probs, k=min(5, num_classes), dim=1).indices
                for i in range(len(yb)):
                    if yb[i].item() in top5[i].tolist():
                        top5_ok += 1
                all_preds.extend(probs.argmax(dim=1).tolist())
                all_probs.extend(probs.max(dim=1).values.tolist())
                all_true.extend(yb.tolist())

        # Single-sample CPU latency (50 runs after 5 warmups)
        single_x = torch.from_numpy(X_te_n[:1])
        with torch.no_grad():
            for _ in range(5):
                _ = model(single_x)
            t0 = time.perf_counter()
            for _ in range(50):
                _ = model(single_x)
        latency_ms = ((time.perf_counter() - t0) / 50.0) * 1000.0

        y_true_arr = np.array(all_true)
        y_pred_arr = np.array(all_preds)
        top1_acc = float(np.mean(y_true_arr == y_pred_arr))
        top5_acc = float(top5_ok / max(1, len(y_true_arr)))

        # Metrics over 244 test-supported classes
        pm, rm, f1m, _ = precision_recall_fscore_support(
            y_true_arr, y_pred_arr, labels=test_supported_ids, average="macro", zero_division=0
        )
        pw, rw, f1w, _ = precision_recall_fscore_support(
            y_true_arr, y_pred_arr, labels=test_supported_ids, average="weighted", zero_division=0
        )
        # Metrics over 228 common classes (present in train, val, and test)
        pm_c, rm_c, f1m_c, _ = precision_recall_fscore_support(
            y_true_arr, y_pred_arr, labels=common_ids, average="macro", zero_division=0
        )
        # Metrics over all 262 output classes (classes with 0 test support contribute 0.0)
        pm_262, rm_262, f1m_262, _ = precision_recall_fscore_support(
            y_true_arr, y_pred_arr, labels=list(range(num_classes)), average="macro", zero_division=0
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

        # Annotate per-class coverage status
        per_class_annotated = {}
        insufficient_eval_classes = {}
        for i in range(num_classes):
            w = idx_to_label[str(i)]
            c_info = pcd[w]
            metrics_w = cls_rep[w]
            if c_info["total_bursts"] == 1:
                cov_status = "one_burst_train_only"
            elif c_info["test_samples"] == 0:
                cov_status = "two_burst_train_and_val_only_no_test"
            elif c_info["val_samples"] == 0:
                cov_status = "two_burst_train_and_test_only_no_val"
            else:
                cov_status = "common_train_val_test"

            entry = {
                "class_idx": i,
                "coverage_status": cov_status,
                "train_samples": c_info["train_samples"],
                "val_samples": c_info["val_samples"],
                "test_samples": c_info["test_samples"],
                "precision": round(float(metrics_w["precision"]), 4),
                "recall": round(float(metrics_w["recall"]), 4),
                "f1_score": round(float(metrics_w["f1-score"]), 4),
            }
            per_class_annotated[w] = entry
            if cov_status != "common_train_val_test":
                insufficient_eval_classes[w] = entry

        confused = Counter()
        misclassified = []
        corr_c, wrong_c = [], []
        for idx_s, (yt, yp, cf) in enumerate(zip(all_true, all_preds, all_probs)):
            if yt == yp:
                corr_c.append(cf)
            else:
                wrong_c.append(cf)
                confused[(idx_to_label[str(yt)], idx_to_label[str(yp)])] += 1
                misclassified.append({
                    "test_idx": idx_s,
                    "true": idx_to_label[str(yt)],
                    "pred": idx_to_label[str(yp)],
                    "confidence": round(cf, 4),
                })

        summary = {
            **cand,
            "selected_by_validation": cand["experiment"] == selected["experiment"],
            "test_samples": int(len(y_te)),
            "class_coverage": {
                "total_output_vocabulary": num_classes,
                "test_supported_classes": len(test_supported_words),
                "common_train_val_test_classes": len(common_words),
                "classes_without_test_support": len(no_test_words),
                "classes_without_val_support": len(no_val_words),
                "one_burst_train_only_classes": one_burst_words,
            },
            "test_top1_acc": round(top1_acc, 4),
            "test_top5_acc": round(top5_acc, 4),
            "macro_precision": round(float(pm), 4),
            "macro_recall": round(float(rm), 4),
            "macro_f1": round(float(f1m), 4),
            "weighted_precision": round(float(pw), 4),
            "weighted_recall": round(float(rw), 4),
            "weighted_f1": round(float(f1w), 4),
            "common_228_macro_f1": round(float(f1m_c), 4),
            "all_262_macro_f1_incl_zero_support": round(float(f1m_262), 4),
            "mean_correct_confidence": round(float(np.mean(corr_c)) if corr_c else 0.0, 4),
            "mean_wrong_confidence": round(float(np.mean(wrong_c)) if wrong_c else 0.0, 4),
            "single_sample_latency_ms": round(latency_ms, 3),
            "top_confused_pairs": [
                {"true": k[0], "pred": k[1], "count": v} for k, v in confused.most_common(20)
            ],
            "signer_independence_claimed": False,
        }

        (exp_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (exp_dir / "classification_report.json").write_text(json.dumps(per_class_annotated, indent=2), encoding="utf-8")
        (exp_dir / "insufficient_eval_classes_report.json").write_text(
            json.dumps(insufficient_eval_classes, indent=2), encoding="utf-8"
        )
        (exp_dir / "misclassified_samples.json").write_text(json.dumps(misclassified, indent=2), encoding="utf-8")
        np.save(exp_dir / "confusion_matrix.npy", cm)
        test_results.append(summary)

    final_report = {
        "stage": "2B",
        "split_file": str(PROC_V2_DIR / "isl_splits_v2.json"),
        "feature_set": FEATURE_SET,
        "output_root": str(OUT_ROOT),
        "selection_by_validation": selection_record,
        "models": test_results,
    }
    (OUT_ROOT / "stage2b_final_report.json").write_text(json.dumps(final_report, indent=2), encoding="utf-8")

    AUDIT_V2_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT_ROOT / "stage2b_final_report.json", AUDIT_V2_DIR / "stage2b_final_report.json")
    shutil.copy2(OUT_ROOT / "selected_model_v2.json", AUDIT_V2_DIR / "stage2b_selected_model.json")
    for r in test_results:
        shutil.copy2(
            OUT_ROOT / r["experiment"] / "classification_report.json",
            AUDIT_V2_DIR / f"stage2b_{r['experiment']}_per_class.json",
        )
    return final_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["train", "select_and_evaluate"], required=True)
    parser.add_argument("--arch", choices=["CNN_LSTM", "BiLSTM", "LSTM", "Transformer"])
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--patience", type=int, default=10)
    args = parser.parse_args()

    if args.phase == "train":
        if not args.arch:
            parser.error("--arch is required when --phase train")
        train_single(args.arch, epochs=args.epochs, patience=args.patience)
    else:
        res = select_and_evaluate(["CNN_LSTM", "BiLSTM", "LSTM", "Transformer"])
        sel = res["selection_by_validation"]
        print(f"\nSELECTED BY VALIDATION ONLY: {sel['selected_experiment']} (Val={sel['selected_best_val_acc']*100:.2f}%)")
        for m in res["models"]:
            mark = " [SELECTED]" if m["selected_by_validation"] else ""
            print(
                f"  {m['experiment']:<22s}{mark} | Val={m['best_val_acc']*100:5.2f}% | "
                f"Test Top1={m['test_top1_acc']*100:5.2f}% | Top5={m['test_top5_acc']*100:5.2f}% | "
                f"MacroF1={m['macro_f1']*100:5.2f}% | WtF1={m['weighted_f1']*100:5.2f}% | "
                f"Lat={m['single_sample_latency_ms']:.2f}ms | Size={m['model_size_mb']:.2f}MB"
            )


if __name__ == "__main__":
    main()
