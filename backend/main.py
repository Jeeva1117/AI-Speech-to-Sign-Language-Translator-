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
from services.isl_fingerspelling import get_isl_alphabet_metadata, get_isl_fingerspelling_sequence
from services.isl_grammar import english_to_isl_gloss, plan_isl_sequence
from services.isl_motion_registry import CanonicalISLMotionRegistry, orchestrate_sentence_motion
from services.facial_service import analyze_sentence
from services.hybrid_service import get_animations_with_urls, get_asl_gloss, dataset_stats
from services.speech_service import SUPPORTED_AUDIO_EXTENSIONS, get_audio_support_status
from services.isl_motion_service import (
    WebcamSequenceSession,
    clear_webcam_session,
    decode_base64_image_to_bgr,
    extract_features_from_landmark_dicts,
    get_active_isl_model_info,
    get_isl_motion_sequence,
    get_isl_word_index,
    get_webcam_session,
    load_isl_classifier,
    predict_isl_from_features,
    predict_isl_from_parquet,
    predict_isl_from_video,
    set_active_isl_model,
)
from services.speech_provider import get_speech_provider, AzureSpeechProvider, LocalWhisperProvider
from services.truetext_service import TrueTextNormalizer, ContextAwareTranslationPlanner
from services.pipeline_telemetry import PipelineTelemetryTracker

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
    translation_mode: str = "ASL_GRAMMATICAL"  # "ASL_GRAMMATICAL" or "WORD_BY_WORD_DEMO"
    trace_id: str | None = None

class GlossResponse(BaseModel):
    original: str
    gloss: str
    tokens: list[str]

class AnimationRequest(BaseModel):
    gloss: str

class AnimationResponse(BaseModel):
    animations: list[str]
    urls: list[str]


class ISLSelectModelRequest(BaseModel):
    model_version: str


class ISLLandmarkPredictRequest(BaseModel):
    frames: list[dict]
    confidence_threshold: float = 0.45
    model_version: str | None = None


class ISLWebcamFrameRequest(BaseModel):
    session_id: str = "default"
    image: str
    confidence_threshold: float = 0.45
    model_version: str | None = None

# ── REST API Endpoints ────────────────────────────────────────────────────────

@app.get("/health")
async def health_check():
    return {"status": "ok", "stats": dataset_stats()}


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    from fastapi.responses import Response
    return Response(status_code=204)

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

@app.get("/api/isl/sign-motion/{gloss}")
async def get_isl_sign_motion(
    gloss: str,
    one_euro: bool | None = None,
    palm_guard: bool | None = None,
):
    seq = get_isl_motion_sequence(gloss, use_one_euro=one_euro, use_palm_guard=palm_guard)
    if seq is not None:
        return seq
    clean = gloss.lower().replace(".glb", "").strip()
    if clean.startswith("fs:") and len(clean) == 4:
        fs_seq = get_isl_fingerspelling_sequence(clean)
        if fs_seq is not None:
            return fs_seq
    return {
        "status": "unsupported",
        "language": "ISL",
        "gloss": clean,
        "message": f"ISL sign '{clean}' is not in verified INCLUDE dataset",
    }


@app.get("/api/isl/fingerspell/{char}")
async def get_isl_fingerspell(char: str):
    seq = get_isl_fingerspelling_sequence(char)
    if seq is not None:
        return seq
    return {
        "status": "unsupported",
        "language": "ISL",
        "gloss": char.lower().strip(),
        "message": f"Character '{char}' is not supported by two-handed ISL fingerspelling (A-Z, 0-9).",
    }


@app.get("/api/isl/alphabet")
async def get_isl_alphabet():
    return get_isl_alphabet_metadata()


@app.get("/api/isl/status")
async def get_isl_status():
    index = get_isl_word_index()
    bundle = load_isl_classifier()
    eval_summary = bundle.get("eval_summary", {}) if bundle else {}
    model_info = get_active_isl_model_info()
    bench_path = PROJECT_ROOT / "models" / "isl_experiments" / "benchmark_comparison.json"
    benchmark = []
    if bench_path.exists():
        with open(bench_path, "r", encoding="utf-8") as f:
            benchmark = json.load(f)
    bench_v2_path = PROJECT_ROOT / "reports" / "audit_v2" / "stage2b_final_report.json"
    benchmark_v2 = {}
    if bench_v2_path.exists():
        with open(bench_v2_path, "r", encoding="utf-8") as f:
            benchmark_v2 = json.load(f)
    return {
        "status": "ready" if index else "dataset_not_loaded",
        "language": "ISL",
        "dataset": "INCLUDE (swaptr/indian-sign-language-mediapipe-holistic-landmarks)",
        "vocab_count": len(index),
        "total_takes": sum(len(v) for v in index.values()),
        "sample_vocab": sorted(list(index.keys()))[:40],
        "classifier_ready": bundle is not None,
        "active_model_version": model_info["active_version"],
        "active_model_dir": model_info["active_dir"],
        "available_models": model_info["available_models"],
        "best_model": eval_summary,
        "benchmark_comparison": benchmark,
        "benchmark_v2": benchmark_v2,
    }


@app.post("/api/isl/select-model")
async def select_isl_model(req: ISLSelectModelRequest):
    try:
        info = set_active_isl_model(req.model_version)
        return {"status": "ok", **info}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to switch ISL model: {str(e)}")


@app.post("/api/isl/predict")
async def predict_isl_landmarks(req: ISLLandmarkPredictRequest):
    """Run ISL prediction directly on a sequence of MediaPipe Hands + Pose landmark frames."""
    try:
        feats = extract_features_from_landmark_dicts(req.frames)
        res, _ = predict_isl_from_features(
            feats,
            confidence_threshold=req.confidence_threshold,
            model_version=req.model_version,
            invalid_reason="Need >= 5 landmark frames with at least one detected hand.",
        )
        res["frames_received"] = len(req.frames)
        return res
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ISL landmark prediction error: {str(e)}")


@app.post("/api/isl/webcam/frame")
async def webcam_isl_frame(req: ISLWebcamFrameRequest):
    try:
        frame_bgr = decode_base64_image_to_bgr(req.image)
        if frame_bgr is None:
            raise HTTPException(status_code=400, detail="Invalid or unreadable image frame.")
        session = get_webcam_session(req.session_id)
        return session.add_bgr_frame_and_predict(
            frame_bgr,
            confidence_threshold=req.confidence_threshold,
            model_version=req.model_version,
        )
    except HTTPException:
        raise
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Webcam frame processing error: {str(e)}")


@app.post("/api/isl/webcam/reset")
async def webcam_isl_reset(session_id: str = "default"):
    clear_webcam_session(session_id)
    return {"status": "reset", "session_id": session_id}


@app.post("/api/isl/recognize")
async def recognize_isl_sign(
    file: UploadFile = File(...),
    confidence_threshold: float = 0.45,
    model_version: str | None = None,
):
    import tempfile
    import os
    suffix = Path(file.filename or "sample.parquet").suffix.lower()
    if suffix not in (".parquet", ".mp4", ".avi", ".mov", ".webm"):
        raise HTTPException(status_code=400, detail=f"Unsupported file format '{suffix}'. Upload .parquet or .mp4/.webm/.avi.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        if suffix == ".parquet":
            result = predict_isl_from_parquet(
                tmp_path, confidence_threshold=confidence_threshold, model_version=model_version
            )
        else:
            result = predict_isl_from_video(
                tmp_path, confidence_threshold=confidence_threshold, model_version=model_version
            )
        return result
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ISL sign recognition error: {str(e)}")
    finally:
        if tmp_path.exists():
            try:
                os.remove(tmp_path)
            except Exception:
                pass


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

@app.get("/api/speech-providers")
async def get_speech_providers():
    azure_prov = AzureSpeechProvider()
    return {
        "providers": [
            {
                "id": "local_whisper",
                "name": "Local Whisper (Offline)",
                "description": "16kHz PCM WAV + FFmpeg multi-format transcoder + OpenAI Whisper Base.",
                "available": True,
                "configured": True,
                "is_default": not azure_prov.is_configured()
            },
            {
                "id": "azure_speech",
                "name": "Microsoft Azure Cognitive Services Speech",
                "description": "Azure Speech SDK. Configured via AZURE_SPEECH_KEY & AZURE_SPEECH_REGION.",
                "available": True,
                "configured": azure_prov.is_configured(),
                "is_default": azure_prov.is_configured()
            }
        ],
        "active_default": "azure_speech" if azure_prov.is_configured() else "local_whisper",
        "audio_support": get_audio_support_status(),
    }

@app.post("/process-text")
async def process_text(req: ProcessTextRequest):
    telemetry = PipelineTelemetryTracker(trace_id=req.trace_id if req.trace_id else None)
    target_lang = req.target_language.upper()

    # Step 1: TrueText Normalization (Disfluencies, Repetitions, Case, Contractions)
    tt_res = TrueTextNormalizer.normalize(req.text)
    telemetry.record_truetext_normalization(
        raw_text=req.text,
        cleaned_text=tt_res["cleaned_text"],
        disfluencies_removed=tt_res["disfluencies_removed"],
        repetitions_removed=tt_res["repetitions_removed"],
    )

    clean_text = tt_res["cleaned_text"]

    # ISL Target Language Handling (Strictly separated from ASL labels)
    if target_lang == "ISL":
        isl_index = get_isl_word_index()
        isl_input_text = tt_res.get("unicode_safe_text") or req.text
        planned_isl = plan_isl_sequence(
            isl_input_text,
            isl_index=isl_index,
            translation_mode=req.translation_mode,
            fingerspell_oov=True,
        )
        orchestration_plan = orchestrate_sentence_motion(planned_isl, CanonicalISLMotionRegistry())
        gloss_tokens = planned_isl["gloss_tokens"]
        play_tokens = planned_isl["play_tokens"]
        animations = planned_isl["animations"]
        urls = planned_isl["urls"]
        sign_status = planned_isl["sign_status"]
        rules_applied = planned_isl["rules_applied"]

        facial = analyze_sentence(isl_input_text) if isl_input_text else {"expression": "neutral", "intensity": 0.0, "type": "statement"}

        telemetry.record_context_translation(
            "ISL_GRAMMATICAL" if req.translation_mode != "WORD_BY_WORD_DEMO" else "WORD_BY_WORD_DEMO",
            " ".join(gloss_tokens).upper(),
            play_tokens,
            rules_applied,
        )
        telemetry.record_asset_verification(play_tokens, sign_status)
        telemetry.record_avatar_dispatch(animations, urls)

        return {
            "text": req.text,
            "normalized_text": planned_isl.get("normalized_text", clean_text),
            "target_language": "ISL",
            "translation_mode": req.translation_mode,
            "translation_status": planned_isl.get("translation_status", "RULE_BASED_UNVALIDATED_SOV"),
            "stage4c_translation_status": planned_isl.get("stage4c_translation_status", "RULE_BASED_UNVALIDATED"),
            "expert_validated": False,
            "requires_linguistic_review": planned_isl.get("requires_linguistic_review", True),
            "supported_concepts": planned_isl.get("supported_concepts", []),
            "bridgeconn_supported_concepts": planned_isl.get("bridgeconn_supported_concepts", []),
            "bridgeconn_motions": planned_isl.get("bridgeconn_motions", {}),
            "fallback_concepts": planned_isl.get("fallback_concepts", []),
            "sentence_type": planned_isl.get("sentence_type", "declarative"),
            "clauses": planned_isl.get("clauses", []),
            "semantic_roles": planned_isl.get("semantic_roles", []),
            "time_expressions": planned_isl.get("time_expressions", []),
            "entities": planned_isl.get("entities", []),
            "negation": planned_isl.get("negation", {}),
            "question_markers": planned_isl.get("question_markers", {}),
            "modal_information": planned_isl.get("modal_information", {}),
            "non_manual_markers": planned_isl.get("non_manual_markers", {}),
            "unresolved_linguistic_decisions": planned_isl.get("unresolved_linguistic_decisions", []),
            "context_disambiguation": planned_isl.get("context_disambiguation", []),
            "truetext": tt_res,
            "animations": animations,
            "urls": urls,
            "count": len(animations),
            "facial": facial,
            "tokens": gloss_tokens,
            "play_tokens": play_tokens,
            "all_tokens": play_tokens,
            "gloss_tokens": gloss_tokens,
            "vocabulary_resolution": planned_isl.get("vocabulary_resolution", []),
            "sign_sources": planned_isl.get("sign_sources", {}),
            "expert_review_record": planned_isl.get("expert_review_record"),
            "unsupported_words": planned_isl["unsupported_words"],
            "fingerspelled_words": planned_isl["fingerspelled_words"],
            "orchestration_plan": orchestration_plan,
            "chunks": [{"gloss": " ".join(gloss_tokens).upper()}],
            "sign_status": sign_status,
            "rules_applied": rules_applied,
            "telemetry": telemetry.to_dict(),
        }

    # ASL Target Language Handling (Default)
    if not clean_text:
        animations = []
        urls = []
        tokens = []
        sign_status = {}
    elif req.translation_mode == "WORD_BY_WORD_DEMO":
        # Literal token-by-token sequencing
        planned = ContextAwareTranslationPlanner.plan_translation(clean_text, mode="WORD_BY_WORD_DEMO")
        animations = planned["animations"]
        urls = planned["urls"]
        tokens = planned["tokens"]
        sign_status = planned["sign_status"]
    else:
        # ASL_GRAMMATICAL
        animations, urls = get_animations_with_urls(clean_text)
        tokens = [a.replace(".glb", "") for a in animations]
        sign_status = {}
        verified_procedural_set = {
            "thankyou", "thanks", "hello", "hi", "hey", "you", "your",
            "good", "morning", "me", "i", "my", "bye", "goodbye",
            "please", "sorry", "eat", "food", "drink", "water", "yes", "no",
            "happy", "sad", "help", "home", "school", "love", "friend", "family"
        }
        for tok in tokens:
            tok_low = tok.lower()
            cand = LANDMARKS_DIR / f"{tok_low}.json"
            has_specific = len([m for m in LANDMARKS_DIR.glob(f"{tok_low}_*.json") if not m.name.endswith("_interpolated.json")]) > 0
            if cand.exists() or has_specific:
                sign_status[tok] = "verified_wlasl"
            elif len(tok_low) == 1 and tok_low.isalnum():
                sign_status[tok] = "fingerspell"
            elif tok_low in verified_procedural_set:
                sign_status[tok] = "verified_procedural"
            else:
                sign_status[tok] = "unsupported"

    facial = analyze_sentence(clean_text) if clean_text else {"expression": "neutral", "intensity": 0.0, "type": "statement"}

    telemetry.record_context_translation(
        mode=req.translation_mode,
        gloss_sequence=" ".join(tokens).upper(),
        tokens=tokens,
        rules_applied=[f"Mode: {req.translation_mode}", f"Tokens resolved: {len(tokens)}"]
    )
    telemetry.record_asset_verification(tokens, sign_status)
    telemetry.record_avatar_dispatch(animations, urls)

    return {
        "text": req.text,
        "target_language": "ASL",
        "translation_mode": req.translation_mode,
        "truetext": tt_res,
        "animations": animations,
        "urls": urls,
        "count": len(animations),
        "facial": facial,
        "tokens": tokens,
        "all_tokens": tokens,
        "chunks": [{"gloss": " ".join(tokens).upper()}],
        "sign_status": sign_status,
        "telemetry": telemetry.to_dict()
    }

@app.post("/speech-to-text")
async def speech_to_text(
    file: UploadFile = File(...),
    provider: str = "auto",
    language: str = "en-US",
):
    try:
        max_bytes = 5 * 1024 * 1024  # Matches V3 MAX_AUDIO_UPLOAD_BYTES (5 MB)
        buf = bytearray()
        while True:
            chunk = await file.read(65536)
            if not chunk:
                break
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Audio upload exceeds {max_bytes} byte cap.",
                )
        content = bytes(buf)
        suffix = (Path(file.filename or "audio.wav").suffix or ".wav").lower()
        if suffix not in SUPPORTED_AUDIO_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported audio format '{suffix}'. Supported: {', '.join(sorted(SUPPORTED_AUDIO_EXTENSIONS))}.",
            )

        telemetry = PipelineTelemetryTracker()
        telemetry.record_audio_captured(len(content), suffix)

        sp = get_speech_provider(provider)
        rec_res = sp.transcribe(content, file_ext=suffix, language=language)
        if rec_res.status == "error":
            raise HTTPException(status_code=422, detail=rec_res.error_message or "Audio could not be decoded.")

        telemetry.record_speech_recognition(
            provider=rec_res.provider,
            raw_transcript=rec_res.text,
            latency_ms=rec_res.latency_ms,
            language=rec_res.language,
            confidence=rec_res.confidence,
            status=rec_res.status,
            error_msg=rec_res.error_message,
        )

        tt_res = TrueTextNormalizer.normalize(rec_res.text) if rec_res.text else {
            "raw_input": "", "cleaned_text": "", "disfluencies_removed": [], "repetitions_removed": []
        }

        raw_det = rec_res.raw_details or {}
        return {
            "text": rec_res.text,
            "language": rec_res.language,
            "provider": rec_res.provider,
            "source_format": suffix,
            "latency_ms": rec_res.latency_ms,
            "confidence": rec_res.confidence,
            "status": rec_res.status,
            "error_message": rec_res.error_message,
            "vad_has_speech": raw_det.get("vad_has_speech", False if rec_res.status in ("empty_audio", "silence") else True),
            "whisper_skipped": raw_det.get("whisper_skipped", rec_res.status == "empty_audio"),
            "truetext": tt_res,
            "telemetry": telemetry.to_dict()
        }
    except HTTPException:
        raise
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
                mode = data.get("translation_mode", "ASL_GRAMMATICAL")
                target_lang = str(data.get("target_language", "ASL")).upper()
                tt_res = TrueTextNormalizer.normalize(text)
                clean_text = tt_res["cleaned_text"]
                
                telemetry = PipelineTelemetryTracker()
                telemetry.record_truetext_normalization(
                    raw_text=text,
                    cleaned_text=clean_text,
                    disfluencies_removed=tt_res["disfluencies_removed"],
                    repetitions_removed=tt_res["repetitions_removed"],
                )

                if target_lang == "ISL":
                    isl_index = get_isl_word_index()
                    isl_input_text = tt_res.get("unicode_safe_text") or text
                    planned_isl = plan_isl_sequence(
                        isl_input_text,
                        isl_index=isl_index,
                        translation_mode=mode,
                        fingerspell_oov=True,
                    )
                    orchestration_plan = orchestrate_sentence_motion(planned_isl, CanonicalISLMotionRegistry())
                    tokens = planned_isl["play_tokens"]
                    gloss_tokens = planned_isl["gloss_tokens"]
                    animations = planned_isl["animations"]
                    urls = planned_isl["urls"]
                    gloss = " ".join(gloss_tokens).upper()
                    sign_status = planned_isl["sign_status"]
                    rules_applied = planned_isl["rules_applied"]
                    unsupported_words = planned_isl["unsupported_words"]
                    fingerspelled_words = planned_isl["fingerspelled_words"]
                    vocab_res = planned_isl.get("vocabulary_resolution", [])
                    sign_sources = planned_isl.get("sign_sources", {})
                    sentence_type = planned_isl.get("sentence_type", "declarative")
                    non_manual_markers = planned_isl.get("non_manual_markers", {})
                elif mode == "WORD_BY_WORD_DEMO":
                    planned = ContextAwareTranslationPlanner.plan_translation(clean_text, mode="WORD_BY_WORD_DEMO")
                    animations = planned["animations"]
                    urls = planned["urls"]
                    tokens = planned["tokens"]
                    sign_status = planned["sign_status"]
                    gloss = planned["gloss_sequence"]
                    rules_applied = [f"Mode: {mode}", f"Tokens: {len(tokens)}"]
                else:
                    animations, urls = get_animations_with_urls(clean_text)
                    gloss = get_asl_gloss(clean_text)
                    tokens = [a.replace(".glb", "") for a in animations]
                    sign_status = {}
                    rules_applied = [f"Mode: {mode}", f"Tokens: {len(tokens)}"]
                    verified_procedural_set = {
                        "thankyou", "thanks", "hello", "hi", "hey", "you", "your",
                        "good", "morning", "me", "i", "my", "bye", "goodbye",
                        "please", "sorry", "eat", "food", "drink", "water", "yes", "no",
                        "happy", "sad", "help", "home", "school", "love", "friend", "family"
                    }
                    for tok in tokens:
                        tok_low = tok.lower()
                        cand = LANDMARKS_DIR / f"{tok_low}.json"
                        has_specific = len([m for m in LANDMARKS_DIR.glob(f"{tok_low}_*.json") if not m.name.endswith("_interpolated.json")]) > 0
                        if cand.exists() or has_specific:
                            sign_status[tok] = "verified_wlasl"
                        elif len(tok_low) == 1 and tok_low.isalnum():
                            sign_status[tok] = "fingerspell"
                        elif tok_low in verified_procedural_set:
                            sign_status[tok] = "verified_procedural"
                        else:
                            sign_status[tok] = "unsupported"

                facial = analyze_sentence(clean_text) if clean_text else {"expression": "neutral", "intensity": 0.0, "type": "statement"}

                telemetry.record_context_translation(
                    mode=f"{target_lang}:{mode}",
                    gloss_sequence=gloss,
                    tokens=tokens,
                    rules_applied=rules_applied
                )
                telemetry.record_asset_verification(tokens, sign_status)
                telemetry.record_avatar_dispatch(animations, urls)

                response = {
                    "type": "animations",
                    "target_language": target_lang,
                    "sentence": text,
                    "clean_sentence": clean_text,
                    "translation_mode": mode,
                    "expert_validated": False,
                    "sentence_type": locals().get("sentence_type", "declarative"),
                    "non_manual_markers": locals().get("non_manual_markers", {}),
                    "vocabulary_resolution": locals().get("vocab_res", []),
                    "sign_sources": locals().get("sign_sources", {}),
                    "expert_review_record": planned_isl.get("expert_review_record") if target_lang == "ISL" else None,
                    "bridgeconn_supported_concepts": planned_isl.get("bridgeconn_supported_concepts", []) if target_lang == "ISL" else [],
                    "bridgeconn_motions": planned_isl.get("bridgeconn_motions", {}) if target_lang == "ISL" else {},
                    "orchestration_plan": locals().get("orchestration_plan"),
                    "chunks": [gloss],
                    "all_tokens": tokens,
                    "gloss_tokens": locals().get("gloss_tokens", tokens),
                    "unsupported_words": locals().get("unsupported_words", []),
                    "fingerspelled_words": locals().get("fingerspelled_words", []),
                    "animations": animations,
                    "urls": urls,
                    "facial": facial,
                    "sign_status": sign_status,
                    "truetext": tt_res,
                    "telemetry": telemetry.to_dict(),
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


@app.websocket("/ws/isl-webcam")
async def websocket_isl_webcam(websocket: WebSocket):
    """Real-time webcam ISL Sign-to-Text endpoint with rolling 64-frame window & stabilization."""
    await websocket.accept()
    session = WebcamSequenceSession()
    try:
        while True:
            raw_text = await websocket.receive_text()
            try:
                msg = json.loads(raw_text)
            except json.JSONDecodeError:
                await websocket.send_text(json.dumps({"type": "error", "detail": "Invalid JSON"}))
                continue

            mtype = msg.get("type", "frame")
            if mtype == "ping":
                await websocket.send_text(json.dumps({"type": "pong"}))
            elif mtype == "reset":
                session.reset()
                await websocket.send_text(json.dumps({"type": "reset_ack"}))
            elif mtype == "frame":
                img_data = msg.get("image", "")
                if not img_data:
                    continue
                frame_bgr = decode_base64_image_to_bgr(img_data)
                if frame_bgr is None:
                    await websocket.send_text(json.dumps({"type": "error", "detail": "Unreadable image frame"}))
                    continue
                conf_thr = float(msg.get("confidence_threshold", 0.45))
                mv = msg.get("model_version")
                res = session.add_bgr_frame_and_predict(frame_bgr, confidence_threshold=conf_thr, model_version=mv)
                await websocket.send_text(json.dumps(res))
            else:
                await websocket.send_text(json.dumps({"type": "error", "detail": f"Unknown message type: {mtype}"}))
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_text(json.dumps({"type": "error", "detail": str(e)}))
        except Exception:
            pass

# ── Stage 3D Additive V3 Router (Isolated from Legacy Routes) ───────────────
try:
    from v3.router import v3_router as _v3_router
    app.include_router(_v3_router)
except Exception as _v3_exc:
    print(f"[SignAI] V3 router not mounted: {_v3_exc}")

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
