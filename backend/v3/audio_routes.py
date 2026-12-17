"""V3 Audio-to-ISL Endpoint: POST /v3/process-audio"""
import asyncio
import re
from pathlib import Path
from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import JSONResponse

from .dependencies import (
    V3Container,
    build_error_response,
    build_idempotent_replay_payload,
    get_v3_container,
    require_v3_auth_stub,
)
from .schemas import AudioProcessResponseV3
from .services import MAX_AUDIO_UPLOAD_BYTES, SESSION_RE, execute_audio_to_isl_v3

router = APIRouter(tags=["V3 Audio Pipeline"])


@router.post("/process-audio", response_model=AudioProcessResponseV3)
async def v3_process_audio(
    file: UploadFile = File(...),
    request_id: str = Form(...),
    session_id: str = Form(...),
    language: str = Form("en"),
    c: V3Container = Depends(get_v3_container),
    _auth: dict = Depends(require_v3_auth_stub),
):
    if not SESSION_RE.match(session_id or ""):
        c.obs.record_error("E02_INVALID_UNICODE_OR_PAYLOAD")
        return JSONResponse(status_code=422, content=build_error_response("E02_INVALID_UNICODE_OR_PAYLOAD", request_id=str(request_id)[:64], detail="Invalid session_id format"))

    # Audio requests may include cold CPU Whisper load + decode (~15-22s on 8GB CPU), matching v3Api audioTimeoutMs=60000
    reg = c.lifecycle.register(request_id, session_id, timeout_s=60.0)
    if not reg["ok"]:
        c.obs.record_error(reg["error_code"])
        code = reg.get("http_status") or (409 if reg["error_code"] == "E04_DUPLICATE_REQUEST" else 400)
        return JSONResponse(status_code=code, content=build_error_response(reg["error_code"], request_id=request_id, detail=reg["message"]))
    if reg.get("idempotent_replay"):
        c.obs.log("INFO", "v3_audio_idempotent_replay", request_id=request_id, session_id=session_id)
        return JSONResponse(
            status_code=200,
            content=build_idempotent_replay_payload(reg["result"]),
            headers={"X-Idempotent-Replay": "true"},
        )

    # Sanitize filename strictly (only extract safe suffix; never trust raw path)
    safe_name = Path(file.filename or "utterance.wav").name
    suffix = Path(safe_name).suffix.lower() or ".wav"
    if not re.match(r"^\.[a-z0-9]{2,5}$", suffix):
        c.lifecycle.mark_failed(request_id, "E10_UNSUPPORTED_AUDIO_ENCODING")
        return JSONResponse(status_code=400, content=build_error_response("E10_UNSUPPORTED_AUDIO_ENCODING", request_id=request_id))

    # Incremental bounded read BEFORE buffering large payloads into 8 GB RAM
    buf = bytearray()
    while True:
        chunk = await file.read(65536)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > MAX_AUDIO_UPLOAD_BYTES:
            c.obs.record_error("E11_AUDIO_TOO_LARGE")
            c.lifecycle.mark_failed(request_id, "E11_AUDIO_TOO_LARGE")
            return JSONResponse(status_code=413, content=build_error_response("E11_AUDIO_TOO_LARGE", request_id=request_id, detail=f"Upload exceeded {MAX_AUDIO_UPLOAD_BYTES} byte cap"))

    c.lifecycle.mark_processing(request_id, task=asyncio.current_task())
    try:
        res = await execute_audio_to_isl_v3(c, request_id, session_id, bytes(buf), suffix, language)
        if not res["ok"]:
            return JSONResponse(status_code=res["status_code"], content=res["error"])
        return JSONResponse(status_code=200, content=res["response"].model_dump())
    except asyncio.CancelledError:
        c.lifecycle.finalize_cancelled(request_id)
        c.obs.record_error("E05_CANCELLED_REQUEST")
        c.whisper_diag.record(
            request_id=request_id,
            audio_duration_sec=0.0,
            vad_has_speech=False,
            vad_score=0.0,
            whisper_invoked=False,
            result_category="CANCELLED",
            error_code="E05_CANCELLED_REQUEST",
        )
        return JSONResponse(status_code=499, content=build_error_response("E05_CANCELLED_REQUEST", request_id=request_id))


@router.get("/diagnostics/whisper")
async def v3_whisper_diagnostics(
    c: V3Container = Depends(get_v3_container),
    _auth: dict = Depends(require_v3_auth_stub),
):
    return JSONResponse(status_code=200, content=c.whisper_diag.snapshot())
