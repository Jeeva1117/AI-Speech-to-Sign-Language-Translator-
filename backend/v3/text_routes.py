"""V3 Text-to-ISL Endpoint: POST /v3/process-text"""
import asyncio
import json
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from .dependencies import (
    V3Container,
    build_error_response,
    build_idempotent_replay_payload,
    get_v3_container,
    require_v3_auth_stub,
)
from .schemas import TextRequestV3, TextResponseV3
from .services import execute_text_to_isl_v3

router = APIRouter(tags=["V3 Text Pipeline"])
MAX_TEXT_JSON_BYTES = 65536


@router.post("/process-text", response_model=TextResponseV3)
async def v3_process_text(
    raw_req: Request,
    c: V3Container = Depends(get_v3_container),
    _auth: dict = Depends(require_v3_auth_stub),
):
    body_bytes = await raw_req.body()
    if len(body_bytes) > MAX_TEXT_JSON_BYTES:
        c.obs.record_error("E02_INVALID_UNICODE_OR_PAYLOAD")
        return JSONResponse(status_code=413, content=build_error_response("E02_INVALID_UNICODE_OR_PAYLOAD", detail="JSON body exceeds 65536 byte cap"))

    try:
        raw_obj = json.loads(body_bytes.decode("utf-8", errors="strict"))
        req = TextRequestV3.model_validate(raw_obj)
    except (UnicodeDecodeError, json.JSONDecodeError, ValidationError) as exc:
        err_code = "E01_EMPTY_TEXT" if "empty or whitespace" in str(exc).lower() else "E02_INVALID_UNICODE_OR_PAYLOAD"
        c.obs.record_error(err_code)
        rid = raw_obj.get("request_id", "req_invalid") if "raw_obj" in locals() and isinstance(raw_obj, dict) else "req_invalid"
        return JSONResponse(status_code=422, content=build_error_response(err_code, request_id=str(rid)[:64], detail=str(exc)[:180]))

    reg = c.lifecycle.register(req.request_id, req.session_id)
    if not reg["ok"]:
        c.obs.record_error(reg["error_code"])
        code = reg.get("http_status") or (409 if reg["error_code"] == "E04_DUPLICATE_REQUEST" else 400)
        return JSONResponse(status_code=code, content=build_error_response(reg["error_code"], request_id=req.request_id, detail=reg["message"]))
    if reg.get("idempotent_replay"):
        c.obs.log("INFO", "v3_text_idempotent_replay", request_id=req.request_id, session_id=req.session_id)
        return JSONResponse(
            status_code=200,
            content=build_idempotent_replay_payload(reg["result"]),
            headers={"X-Idempotent-Replay": "true"},
        )

    c.lifecycle.mark_processing(req.request_id, task=asyncio.current_task())
    try:
        res = await execute_text_to_isl_v3(c, req.request_id, req.session_id, req.text, req.options)
        if not res["ok"]:
            return JSONResponse(status_code=res["status_code"], content=res["error"])
        return JSONResponse(status_code=200, content=res["response"].model_dump())
    except asyncio.CancelledError:
        delay = c.lifecycle.finalize_cancelled(req.request_id)
        c.obs.record_metric("cancel_delay_ms", delay or 0.0)
        c.obs.record_error("E05_CANCELLED_REQUEST")
        return JSONResponse(status_code=499, content=build_error_response("E05_CANCELLED_REQUEST", request_id=req.request_id))
