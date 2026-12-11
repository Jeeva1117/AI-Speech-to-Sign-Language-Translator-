# SignAI ASL Video Dataset & Pipeline Documentation

A structured, standardized, and auditable American Sign Language (ASL) video dataset and automated engineering pipeline for word-level and sentence-level AI research, gesture recognition, and 3D avatar animation.

---

## 1. Dataset Overview & Verified Metrics

| Metric | Verified Value | Verification Method |
| :--- | :--- | :--- |
| **Total Verified Videos** | **74 MP4 clips** | OpenCV decodability, SHA-256 hash, duration & FPS check |
| **Unique Sign Glosses** | **61 vocabulary classes** | WLASL & Stokoe-aligned gloss mapping |
| **Vocabulary Categories** | **14 Categories (A–N)** | Greetings, Pronouns, Verbs, People, Places, Food, Numbers/Time, Questions, Emotions, Tech, Descriptive, Communication, Emergencies, Colors |
| **Duplicate Files** | **0 (Zero)** | SHA-256 checksum deduplication against full inventory |
| **Signer Identity Leakage** | **0.0% (Zero overlap)** | Strict signer-disjoint partitioning (12 signers) |
| **Signer Splits** | Train: 17 clips (signer 116, 56, 8, 36, 13, 4) <br> Val: 7 clips (signer 18) <br> Test: 50 clips (signer 118, 114, 115, 117, 102) | Verified via `dataset/splits/train.csv`, `validation.csv`, `test.csv` |
| **Canonical Sequences** | **61 motion files** | Dual 21-point hand + 33-point pose in `dataset/WLASL/landmarks/` |
| **Planned Vocabulary Audited** | **105 words tracked** | `dataset/metadata/missing_words.csv` |

---

## 2. Directory Layout

The dataset follows the standardized hierarchical structure specified in the project engineering standard:

```
dataset/
├── raw_videos/                  # Locally verified MP4 video files
│   ├── apple_69213.mp4
│   ├── hello_27173.mp4
│   └── ... (74 files)
├── metadata/                    # Auditable machine-readable records
│   ├── videos.jsonl             # Per-sample schema (id, gloss, signer, resolution, SHA-256, URL)
│   ├── vocabulary.csv           # Vocabulary inventory, categories & avatar status
│   ├── source_manifest.csv      # File sizes, decodability, hashes, and URLs
│   ├── licenses.csv             # Permitted license and redistribution terms
│   ├── missing_words.csv        # 105 planned category words tracked for expansion
│   └── failed_downloads.csv     # Restricted or inaccessible mirror attempts log
├── splits/                      # Signer-disjoint evaluation sets
│   ├── train.csv                # 17 samples, 6 unique signers
│   ├── validation.csv           # 7 samples, 1 unique signer
│   └── test.csv                 # 50 samples, 5 unique signers
├── reports/                     # Automated audit and summary reports
│   ├── dataset_summary.json     # Machine-readable aggregate metrics
│   ├── duplicate_report.csv     # SHA-256 collision report (0 duplicates)
│   └── validation_report.json   # Full video codec and stream inspection
├── sign_language/               # Standardized ML-ready multi-task structure
│   ├── landmarks/hands/         # Decomposed dual hand coordinates (21 points × 2)
│   ├── landmarks/body/          # Decomposed upper body pose coordinates (33 points)
│   ├── metadata/                # Normalized annotations schema
│   └── splits/                  # Multi-task JSON manifests (tasks 1, 2, 3, 5)
├── WLASL/
│   ├── landmarks/               # Complete canonical landmark JSONs for 3D avatar
│   └── raw_videos/              # Symlink/copy mirror for backward compatibility
└── README.md                    # This comprehensive guide
```

---

## 3. Trusted Video Sources & License Requirements

All videos collected in this project strictly respect license conditions, website terms of service, and access policies. No paywalls or scraping protections were bypassed.

| Source | Official Link | License Type | Terms & Usage Policy |
| :--- | :--- | :--- | :--- |
| **WLASL v0.3** | [dxli94.github.io/WLASL](https://dxli94.github.io/WLASL/) | **C-UDA-1.0** (Computational Use) | Non-commercial academic research use only. Attribution: *Li et al., WACV 2020*. Direct downloads via open research mirrors. |
| **ASL Citizen** | [Microsoft Research ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) | **CC-BY-4.0** | Open-access citizen science ASL dataset. Attribution: *Desai et al., NeurIPS 2023*. Downloadable via official Microsoft Research / Hugging Face release. |
| **How2Sign** | [how2sign.github.io](https://how2sign.github.io/) | **CC BY-NC 4.0** | Multimodal continuous ASL dataset (2.5 TB). Academic registration and data use agreement required. Continuous sentence research. |
| **YouTube-ASL** | [Google Research YouTube-ASL](https://github.com/google-research/google-research/tree/master/youtube_asl) | Academic Research | Open-domain continuous ASL dataset. YouTube API Terms of Service apply. |

### Access & Limitations Notice:
- **Commercial Scraping Prohibited**: Commercial dictionaries such as SigningSavvy enforce bot protections (HTTP 403 Forbidden) and proprietary copyright; these are intentionally skipped and logged in `dataset/metadata/failed_downloads.csv`.
- **Large Video Binaries**: Per git best practices, `raw_videos/*.mp4` files are excluded from Git commits via `.gitignore`. Dataset manifests, checksums, splits, and landmark sequences are versioned.

---

## 4. Pipeline Execution & Commands

The project includes fully automated scripts to inspect, download, validate, extract, and train models.

### Step 1: Ingest & Download Permitted Missing Videos
```powershell
# Ingest missing category vocabulary from verified open research mirrors:
.\venv\Scripts\python.exe dataset\asl_dataset_pipeline.py
```
This script:
- Verifies MD5/SHA-256 integrity and OpenCV decodability.
- Populates `dataset/raw_videos/`, `metadata/videos.jsonl`, `metadata/vocabulary.csv`, `splits/`, and `reports/`.
- Deduplicates using SHA-256 hashes.

### Step 2: Extract MediaPipe Landmarks (Hands + Pose)
```powershell
# Extract 21-point dual hands and 33-point upper body pose:
.\venv\Scripts\python.exe preprocess_pipeline.py
```
Outputs:
- Canonical sequences: `dataset/WLASL/landmarks/<gloss>.json`
- Signer-disjoint splits: `dataset/splits.json`
- Multi-task ML structure: `dataset/sign_language/landmarks/`

### Step 3: Audit Landmark Quality & A-Z Coverage
```powershell
# Run data-quality validation on landmark sequences:
.\venv\Scripts\python.exe dataset\landmark_quality_audit.py

# Generate comprehensive A-Z vocabulary coverage summary:
.\venv\Scripts\python.exe dataset\generate_coverage_report.py
```

### Step 4: Prepare Multi-Task Learning Splits
```powershell
# Generate separate task manifests for isolated, continuous, and translation tasks:
.\venv\Scripts\python.exe training\prepare_dataset_tasks.py
```

### Step 5: Train & Evaluate Baseline Temporal Classifier
```powershell
# Train BiGRU + 1D-CNN classifier on held-out signers:
.\venv\Scripts\python.exe training\train_sign_model.py
```
Saves to `models/sign_classifier/`:
- `checkpoint.pt`: Model weights.
- `label_map.json`: Index-to-gloss mappings across all 61 classes.
- `eval_metrics.json`: Per-class precision, recall, and F1 scores.
- `confusion_matrix.json`: Held-out evaluation confusion matrix.

### Step 6: Run Comprehensive Test Suite
```powershell
# Run the complete test suite (32 tests across API, pipeline, and regression):
.\venv\Scripts\pytest.exe tests/ -v
```

---

## 5. Live Dataset Dashboard & Avatar Integration

1. Start the FastAPI backend:
   ```powershell
   .\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```
2. Open the frontend in your browser:
   `http://127.0.0.1:8000/`
3. Click **Dataset Hub** in the header navigation pills to view live metrics:
   - Total verified videos & unique glosses.
   - Category distribution bar charts across all 14 categories.
   - Signer-disjoint split balance and 0.0% leakage guarantee.
   - Baseline classifier training readiness and saved artifacts.
   - Licensing terms and attribution table.
4. Speak or type supported signs (e.g., `"hello"`, `"help"`, `"school"`, `"apple"`, `"family"`) to see real-time 3D avatar signing synchronized with the verified landmark motions!
