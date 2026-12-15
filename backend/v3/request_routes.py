"""V3 Request Status & Cooperative Cancellation Routes (Strict Session Ownership)"""
from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse

from .dependencies import V3Container, build_error_response, get_v3_container, require_v3_auth_stub
from .schemas import RequestCancelRequestV3, RequestCancelResponseV3, RequestStatusResponseV3

router = APIRouter(tags=["V3 Request Lifecycle"])


@router.get("/requests/{request_id}", response_model=RequestStatusResponseV3)
async def v3_get_request_status(
    request_id: str,
    session_id: str = Query(..., pattern=r"^[A-Za-z0-9_-]{4,64}$"),
    c: V3Container = Depends(get_v3_container),
    _auth: dict = Depends(require_v3_auth_stub),
):
    if not c.lifecycle.validate_request_id(request_id):
        c.obs.record_error("E03_INVALID_REQUEST_ID")
        return JSONResponse(status_code=400, content=build_error_response("E03_INVALID_REQUEST_ID", request_id=request_id[:64]))

    c.lifecycle.expire_stale()
    rec = c.lifecycle._records.get(request_id)
    if rec is None:
        return JSONResponse(status_code=404, content=build_error_response("E03_INVALID_REQUEST_ID", request_id=request_id, detail="Request ID not found"))

    if rec.session_id != session_id:
        c.obs.record_error("E03_INVALID_REQUEST_ID")
        return JSONResponse(status_code=403, content=build_error_response("E03_INVALID_REQUEST_ID", request_id=request_id, detail="Forbidden: session_id mismatch"))

    out = RequestStatusResponseV3(
        request_id=request_id,
        session_id=rec.session_id,
        state=rec.state.value,
        published=rec.published,
        error_code=rec.error_code,
        playback_queue=c.queue_mgr.session_snapshot(rec.session_id),
    )
    return JSONResponse(status_code=200, content=out.model_dump())


@router.post("/requests/{request_id}/cancel", response_model=RequestCancelResponseV3)
async def v3_cancel_request(
    request_id: str,
    req: RequestCancelRequestV3,
    c: V3Container = Depends(get_v3_container),
    _auth: dict = Depends(require_v3_auth_stub),
):
    if not c.lifecycle.validate_request_id(request_id):
        c.obs.record_error("E03_INVALID_REQUEST_ID")
        return JSONResponse(status_code=400, content=build_error_response("E03_INVALID_REQUEST_ID", request_id=request_id[:64]))

    c.lifecycle.expire_stale()
    rec = c.lifecycle._records.get(request_id)
    if rec is None:
        return JSONResponse(status_code=404, content=build_error_response("E03_INVALID_REQUEST_ID", request_id=request_id, detail="Request ID not found"))

    if rec.session_id != req.session_id:
        c.obs.record_error("E03_INVALID_REQUEST_ID")
        return JSONResponse(status_code=403, content=build_error_response("E03_INVALID_REQUEST_ID", request_id=request_id, detail="Forbidden: cannot cancel another session's request"))

    c_res = c.lifecycle.request_cancel(request_id, propagate_task=True)
    pb_res = c.queue_mgr.cancel_request(req.session_id, request_id)
    c.audio_mgr.clear_buffer(request_id)
    idemp = c_res.get("reason") in ("already_terminal", "already_completed")

    out = RequestCancelResponseV3(
        request_id=request_id,
        session_id=req.session_id,
        ok=bool(c_res.get("ok")),
        state=c_res.get("state", rec.state.value),
        idempotent=idemp,
        removed_pending_playback=pb_res.get("removed_pending", 0),
        stopped_active_playback=pb_res.get("stopped_active", False),
        neutral_reset_emitted=pb_res.get("neutral_reset_emitted", False),
        detail=c_res.get("reason", req.reason),
    )
    c.obs.log("INFO", "v3_cancel_request", request_id=request_id, session_id=req.session_id, data={"state": out.state, "idempotent": idemp})
    return JSONResponse(status_code=200, content=out.model_dump())
