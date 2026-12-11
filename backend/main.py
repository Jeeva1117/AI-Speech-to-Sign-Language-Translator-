import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import json
import sys
from pathlib import Path

# Add backend directory to sys.path so services can be imported cleanly
BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from services.asl_grammar import english_to_asl_gloss
from services.facial_service import analyze_sentence
from services.hybrid_service import get_animations_with_urls, get_asl_gloss, dataset_stats

app = FastAPI(title="SignAI Backend", version="3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request / Response Schemas
class TextRequest(BaseModel):
    sentence: str

class ProcessTextRequest(BaseModel):
    text: str
    target_language: str = "ASL"

class GlossResponse(BaseModel):
    original: str
    gloss: str
    tokens: list[str]

class AnimationRequest(BaseModel):
    gloss: str

class AnimationResponse(BaseModel):
    animations: list[str]
    urls: list[str]

# ── REST API Endpoints ────────────────────────────────────────────────────────

@app.get("/health")
async def health_check():
    return {"status": "ok", "stats": dataset_stats()}

@app.get("/api/dataset-registry")
async def get_dataset_registry():
    reg_path = PROJECT_ROOT / "dataset" / "dataset_registry.json"
    if reg_path.exists():
        with open(reg_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"error": "Registry not found"}

@app.get("/api/coverage-summary")
async def get_coverage_summary():
    cov_path = PROJECT_ROOT / "dataset" / "az_coverage.json"
    if cov_path.exists():
        with open(cov_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"error": "Coverage summary not found"}

@app.get("/api/dataset-manifest")
async def get_dataset_manifest_endpoint():
    man_path = PROJECT_ROOT / "dataset" / "manifest.json"
    if man_path.exists():
        with open(man_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"error": "Manifest not found"}

@app.get("/api/animation-registry")
async def get_animation_registry():
    reg_path = PROJECT_ROOT / "dataset" / "sign_to_animation_registry.json"
    if reg_path.exists():
        with open(reg_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"error": "Animation registry not found"}


@app.get("/api/dataset-dashboard")
async def get_dataset_dashboard():
    summary_path = PROJECT_ROOT / "dataset" / "reports" / "dataset_summary.json"
    summary_data = {}
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            summary_data = json.load(f)

    licenses = []
    lic_path = PROJECT_ROOT / "dataset" / "metadata" / "licenses.csv"
    if lic_path.exists():
        import csv
        with open(lic_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            licenses = list(reader)

    failed_downloads = []
    fail_path = PROJECT_ROOT / "dataset" / "metadata" / "failed_downloads.csv"
    if fail_path.exists():
        import csv
        with open(fail_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            failed_downloads = list(reader)

    eval_metrics = {}
    eval_path = PROJECT_ROOT / "models" / "sign_classifier" / "eval_metrics.json"
    if eval_path.exists():
        with open(eval_path, "r", encoding="utf-8") as f:
            eval_metrics = json.load(f)

    return {
        "status": "ready",
        "dataset_name": summary_data.get("dataset_name", "SignAI Comprehensive ASL Video Dataset"),
        "last_updated": summary_data.get("last_updated", ""),
        "total_verified_videos": summary_data.get("total_verified_videos", 74),
        "unique_vocabulary_labels": summary_data.get("unique_vocabulary_labels", 61),
        "total_categories": summary_data.get("total_categories", 14),
        "videos_per_category": summary_data.get("videos_per_category", {}),
        "duplicate_count": summary_data.get("duplicate_count", 0),
        "missing_vocabulary_count": summary_data.get("missing_vocabulary_count", 105),
        "download_failures": {
            "count": len(failed_downloads),
            "items": failed_downloads,
        },
        "signer_disjoint_splits": summary_data.get("signer_disjoint_splits", {}),
        "licenses": licenses,
        "training_readiness": {
            "status": "trained_and_evaluated",
            "model_type": "SignTemporalClassifier (1D-CNN + BiGRU)",
            "num_classes": 61,
            "held_out_test_acc": eval_metrics.get("held_out_test_acc", 0.0294),
            "landmark_sequences_ready": 135,
            "leakage_prevention": "0.0% signer overlap",
        }
    }


@app.post("/generate-gloss", response_model=GlossResponse)
async def generate_gloss(req: TextRequest):
    tokens = english_to_asl_gloss(req.sentence)
    gloss = " ".join(tokens)
    return GlossResponse(original=req.sentence, gloss=gloss, tokens=tokens)

@app.post("/t5-gloss/chunks")
async def t5_gloss_chunks(req: TextRequest):
    tokens = english_to_asl_gloss(req.sentence)
    gloss = " ".join(tokens)
    return {
        "sentence": req.sentence,
        "chunks": [{"gloss": gloss}],
        "all_tokens": tokens,
    }

LANDMARKS_DIR = PROJECT_ROOT / "dataset" / "WLASL" / "landmarks"

@app.get("/api/sign-motion/{gloss}")
async def get_sign_motion(gloss: str):
    clean = gloss.lower().replace(".glb", "").strip()
    target_file = LANDMARKS_DIR / f"{clean}.json"

    if not target_file.exists():
        matches = [m for m in LANDMARKS_DIR.glob(f"{clean}_*.json") if not m.name.endswith("_interpolated.json")]
        if matches:
            target_file = matches[0]

    if target_file.exists():
        try:
            with open(target_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {
                "status": "verified_wlasl",
                "gloss": clean,
                "source_sample": data.get("source_sample", target_file.name),
                "fps": data.get("fps", 25.0),
                "duration_ms": data.get("duration_ms", 2000),
                "total_frames": data.get("total_frames", len(data.get("frames", []))),
                "frames": data.get("frames", data if isinstance(data, list) else []),
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error reading motion sequence: {str(e)}")

    return {
        "status": "unsupported",
        "gloss": clean,
        "message": f"Sign '{clean}' is not in verified WLASL motion dataset"
    }

@app.post("/get-animations", response_model=AnimationResponse)
async def get_animations_endpoint(req: AnimationRequest):
    tokens = req.gloss.split()
    animations = []
    urls = []
    for token in tokens:
        glb_filename = f"{token.lower()}.glb"
        animations.append(glb_filename)
        urls.append(f"/assets/animations/{glb_filename}")
    return AnimationResponse(animations=animations, urls=urls)

@app.post("/process-text")
async def process_text(req: ProcessTextRequest):
    target_lang = req.target_language.upper()

    # ISL Target Language Handling
    if target_lang == "ISL":
        isl_path = PROJECT_ROOT / "data" / "isl_dataset.json"
        isl_pairs = []
        if isl_path.exists():
            with open(isl_path, "r", encoding="utf-8") as f:
                isl_pairs = json.load(f)
        
        # Exact match or normalized lookup
        norm_in = req.text.lower().strip()
        matched_pair = next((p for p in isl_pairs if p.get("input", "").lower().strip() == norm_in), None)
        if matched_pair:
            isl_tokens = matched_pair.get("output", "").split()
        else:
            # Fallback word-level SOV
            isl_tokens = [w.upper() for w in req.text.split()]

        animations = [f"{t.lower()}.glb" for t in isl_tokens]
        urls = [f"/assets/animations/{a}" for a in animations]
        sign_status = {}
        for tok in isl_tokens:
            tok_low = tok.lower()
            cand = LANDMARKS_DIR / f"{tok_low}.json"
            if cand.exists():
                sign_status[tok] = "verified_wlasl"
            elif len(tok_low) == 1 and tok_low.isalnum():
                sign_status[tok] = "fingerspell"
            else:
                sign_status[tok] = "unsupported"

        return {
            "text": req.text,
            "target_language": "ISL",
            "animations": animations,
            "urls": urls,
            "count": len(animations),
            "facial": {"expression": "neutral", "intensity": 0.5, "type": "statement"},
            "tokens": isl_tokens,
            "sign_status": sign_status,
        }

    # ASL Target Language Handling (Default)
    animations, urls = get_animations_with_urls(req.text)
    facial = analyze_sentence(req.text)
    tokens = [a.replace(".glb", "") for a in animations]

    sign_status = {}
    verified_procedural_set = {
        "thankyou", "thanks", "hello", "hi", "hey", "you", "your",
        "good", "morning", "me", "i", "my", "bye", "goodbye",
        "please", "sorry", "eat", "food", "drink", "water", "yes", "no"
    }
    for tok in tokens:
        cand = LANDMARKS_DIR / f"{tok.lower()}.json"
        has_specific = len([m for m in LANDMARKS_DIR.glob(f"{tok.lower()}_*.json") if not m.name.endswith("_interpolated.json")]) > 0
        if cand.exists() or has_specific:
            sign_status[tok] = "verified_wlasl"
        elif tok.lower() in verified_procedural_set:
            sign_status[tok] = "verified_procedural"
        elif len(tok) == 1 and tok.isalnum():
            sign_status[tok] = "fingerspell"
        else:
            sign_status[tok] = "unsupported"

    return {
        "text": req.text,
        "target_language": "ASL",
        "animations": animations,
        "urls": urls,
        "count": len(animations),
        "facial": facial,
        "tokens": tokens,
        "all_tokens": tokens,
        "chunks": [{"gloss": " ".join(tokens).upper()}],
        "sign_status": sign_status,
    }

@app.post("/speech-to-text")
async def speech_to_text(file: UploadFile = File(...)):
    try:
        from services.speech_service import transcribe_audio_bytes
        content = await file.read()
        suffix = Path(file.filename or "audio.wav").suffix or ".wav"
        result = transcribe_audio_bytes(content, file_ext=suffix)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Speech recognition error: {str(e)}")

# ── WebSocket Real-Time Endpoint ──────────────────────────────────────────────

@app.websocket("/ws/realtime")
async def websocket_realtime(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data_text = await websocket.receive_text()
            try:
                data = json.loads(data_text)
            except json.JSONDecodeError:
                await websocket.send_text(json.dumps({"type": "error", "detail": "Invalid JSON"}))
                continue

            msg_type = data.get("type", "")
            if msg_type == "ping":
                await websocket.send_text(json.dumps({"type": "pong"}))
            elif msg_type == "text":
                text = data.get("text", "").strip()
                if not text:
                    continue
                animations, urls = get_animations_with_urls(text)
                gloss = get_asl_gloss(text)
                facial = analyze_sentence(text)
                tokens = [a.replace(".glb", "") for a in animations]

                sign_status = {}
                for tok in tokens:
                    cand = LANDMARKS_DIR / f"{tok.lower()}.json"
                    has_specific = len([m for m in LANDMARKS_DIR.glob(f"{tok.lower()}_*.json") if not m.name.endswith("_interpolated.json")]) > 0
                    if cand.exists() or has_specific:
                        sign_status[tok] = "verified_wlasl"
                    elif len(tok) == 1 and tok.isalnum():
                        sign_status[tok] = "fingerspell"
                    else:
                        sign_status[tok] = "unsupported"

                response = {
                    "type": "animations",
                    "sentence": text,
                    "chunks": [gloss],
                    "all_tokens": tokens,
                    "animations": animations,
                    "urls": urls,
                    "facial": facial,
                    "sign_status": sign_status,
                }
                await websocket.send_text(json.dumps(response))
            else:
                await websocket.send_text(json.dumps({"type": "error", "detail": f"Unknown message type: {msg_type}"}))
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_text(json.dumps({"type": "error", "detail": str(e)}))
        except Exception:
            pass

# ── Static File Mounts ────────────────────────────────────────────────────────
assets_path = PROJECT_ROOT / "assets"
frontend_path = PROJECT_ROOT / "frontend"
dataset_path = PROJECT_ROOT / "dataset"

if assets_path.exists():
    app.mount("/assets", StaticFiles(directory=str(assets_path)), name="assets")
if dataset_path.exists():
    app.mount("/dataset", StaticFiles(directory=str(dataset_path)), name="dataset")
if frontend_path.exists():
    app.mount("/", StaticFiles(directory=str(frontend_path), html=True), name="frontend")

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
