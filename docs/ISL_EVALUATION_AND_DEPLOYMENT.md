# SignAI — ISL Evaluation & Deployment Guide

## 1. Benchmark & Evaluation Summary (Independent Held-Out Test Split: `n = 616`, `262` Classes)

| Experiment | Features | Dim | Val Acc | Test Top-1 | Test Top-5 | Macro Precision | Macro Recall | Macro F1 | Latency (CPU) | Size |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BiLSTM_hands_only` | Hands + curls + presence + vel | 276 | 79.06% | 78.25% | 92.86% | 79.16% | 79.83% | 77.10% | 5.91 ms | 3.18 MB |
| `BiLSTM_hands_pose` | Hands + upper-body pose + vel | 360 | 84.25% | 85.06% | 96.27% | 85.92% | 87.02% | 84.85% | 4.68 ms | 3.23 MB |
| `BiLSTM_hands_pose_face` | Hands + pose + 11-pt face + vel | 426 | 85.39% | 86.85% | 96.92% | 88.28% | 88.49% | 86.67% | 4.49 ms | 3.26 MB |
| `LSTM_hands_pose_face` | Hands + pose + face + vel | 426 | 85.06% | 84.74% | 96.27% | 85.58% | 86.70% | 84.68% | 4.01 ms | 1.49 MB |
| **`CNN_LSTM_hands_pose_face` (Promoted)** | Hands + pose + face + vel | 426 | **86.69%** | **87.82%** | **96.59%** | **88.33%** | **88.93%** | **87.15%** | 29.23 ms | 4.28 MB |
| `Transformer_hands_pose_face` | Hands + pose + face + vel | 426 | 86.69% | 86.69% | 94.64% | 87.20% | 87.98% | 86.19% | 1.94 ms | 1.53 MB |

Baseline comparison (`models/sign_classifier/checkpoint.pt` on old WLASL `splits.json`, `n = 34`, `61` classes): `2.94%` (`1/34`).

### Calibration & Error Analysis (`CNN_LSTM_hands_pose_face`)
- `172 / 262` classes reached `F1 = 1.00` on held-out test takes; `75 / 616` total misclassifications.
- Mean softmax confidence on correct predictions: **`0.8240`** vs incorrect predictions: **`0.4512`**, supporting the default `0.45` `UNKNOWN` / uncertain rejection threshold.
- Most frequent confused pairs reflect visually/semantically close ISL articulations (`clothing -> dress` (3), `warm -> goodafternoon` (3), `you -> i` (3), `pink -> red` (2), `narrow -> wide` (2)).
- Known limitations: INCLUDE Kaggle Parquet files omit explicit `signer_id` (splits are contiguous-take-block stratified rather than unseen-signer disjoint); video uploads use `hand_landmarker.task` + `pose_landmarker.task` and neutralize face slots with training means because `face_landmarker.task` is not bundled locally.

## 2. Local Windows Execution

```powershell
# Terminal 1 — Backend API (FastAPI + static mounts at http://127.0.0.1:8000)
.\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Standalone Frontend UI (http://127.0.0.1:5500)
.\venv\Scripts\python.exe -m http.server 5500 --directory frontend
```

## 3. Containerized Deployment (`Dockerfile`)

```bash
docker build -t signai-translator .
docker run -p 8000:8000 -e PORT=8000 -e WHISPER_MODEL=base signai-translator
```
