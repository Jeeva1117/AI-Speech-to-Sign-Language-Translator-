"""V3 Real-Time WebSocket Endpoint: WS /v3/ws/realtime (All 14 Stage 3C Envelopes)"""
import asyncio
import json
from typing import Optional
from fastapi import APIRouter, Depends, Query, WebSocket, WebSocketDisconnect

from .dependencies import V3Container, build_error_response, get_v3_container
from .schemas import TextOptionsV3
from .services import execute_audio_to_isl_v3, execute_text_to_isl_v3

router = APIRouter(tags=["V3 WebSocket"])


@router.websocket("/ws/realtime")
async def v3_websocket_realtime(
    websocket: WebSocket,
    session_id: str = Query(..., pattern=r"^[A-Za-z0-9_-]{4,64}$"),
    reconnect: bool = Query(False),
    c: V3Container = Depends(get_v3_container),
):
    conn = c.ws_proto.connect(session_id, is_reconnect=reconnect)
    if not conn["ok"]:
        await websocket.close(code=1008)
        return

    await websocket.accept()
    active_task: Optional[asyncio.Task] = None

    try:
        while True:
            raw_text = await websocket.receive_text()
            c.obs.ws_messages_in += 1

            chk = c.ws_proto.validate_and_receive(session_id, raw_text)
            if not chk["ok"]:
                c.obs.record_error(chk["error_code"])
                err_evt = c.ws_proto.make_event("error", session_id, build_error_response(chk["error_code"], detail=chk["message"]))
                c.obs.ws_messages_out += 1
                await websocket.send_text(json.dumps(err_evt))
                continue

            env = chk["envelope"]
            mtype = env["type"]
            rid = env.get("request_id") or f"req_ws_{env['event_id']}"
            payload = env.get("payload", {})

            if mtype == "session.start":
                ack = c.ws_proto.make_event("session.start", session_id, {"epoch": conn["epoch"], "connected": True, "auth_note": "session_id is routing only"})
                c.obs.ws_messages_out += 1
                await websocket.send_text(json.dumps(ack))

            elif mtype == "request.cancel":
                target_rid = str(payload.get("target_request_id", rid))
                rec = c.lifecycle._records.get(target_rid)
                if rec is not None and rec.session_id != session_id:
                    err_evt = c.ws_proto.make_event("error", session_id, build_error_response("E03_INVALID_REQUEST_ID", request_id=target_rid, detail="Cross-session cancel rejected"), request_id=target_rid)
                    c.obs.ws_messages_out += 1
                    await websocket.send_text(json.dumps(err_evt))
                    continue

                if rec is None:
                    c.lifecycle.register(target_rid, session_id)
                c_res = c.lifecycle.request_cancel(target_rid, propagate_task=True)
                pb_res = c.queue_mgr.cancel_request(session_id, target_rid)
                c.audio_mgr.clear_buffer(target_rid)
                out_evt = c.ws_proto.make_event("request.cancelled", session_id, {"target_request_id": target_rid, **c_res, **pb_res}, request_id=target_rid)
                c.obs.ws_messages_out += 1
                await websocket.send_text(json.dumps(out_evt))

            elif mtype in ("audio.chunk", "audio.end"):
                chunk_seq = int(payload.get("chunk_sequence", 0))
                chunk_msg = {**payload, "request_id": rid, "session_id": session_id, "sequence_number": chunk_seq, "chunk_type": mtype}
                a_res = c.audio_mgr.ingest_chunk(chunk_msg)
                if not a_res["ok"]:
                    c.obs.record_error(a_res["error_code"])
                    err_evt = c.ws_proto.make_event("error", session_id, build_error_response(a_res["error_code"], request_id=rid, detail=a_res["message"]), request_id=rid)
                    c.obs.ws_messages_out += 1
                    await websocket.send_text(json.dumps(err_evt))
                elif a_res["status"] == "BUFFERED_PARTIAL_TRANSPORT":
                    part_evt = c.ws_proto.make_event("transcript.partial", session_id, {"can_translate": False, "chunks": a_res["chunks_received"], "asr_mode": a_res["asr_mode"]}, request_id=rid)
                    c.obs.ws_messages_out += 1
                    await websocket.send_text(json.dumps(part_evt))
                else:
                    # Final utterance ready -> execute full non-streaming batch ASR + V3 translation + playback enqueue
                    reg = c.lifecycle.register(rid, session_id)
                    if not reg["ok"]:
                        err_evt = c.ws_proto.make_event("error", session_id, build_error_response(reg["error_code"], request_id=rid, detail=reg["message"]), request_id=rid)
                        c.obs.ws_messages_out += 1
                        await websocket.send_text(json.dumps(err_evt))
                        continue

                    async def _run_audio_utterance() -> None:
                        c.lifecycle.mark_processing(rid, task=asyncio.current_task())
                        sr = int(payload.get("sample_rate", 16000))
                        ch = int(payload.get("channels", 1))
                        # Wrap raw PCM in WAV header if raw pcm_s16le
                        raw_pcm = a_res["audio_bytes"]
                        if payload.get("audio_encoding", "pcm_s16le") == "pcm_s16le":
                            import io, wave
                            bio = io.BytesIO()
                            with wave.open(bio, "wb") as wf:
                                wf.setnchannels(ch)
                                wf.setsampwidth(2)
                                wf.setframerate(sr)
                                wf.writeframes(raw_pcm)
                            wav_payload = bio.getvalue()
                            ext = ".wav"
                        else:
                            wav_payload = raw_pcm
                            ext = ".webm"

                        aud_out = await execute_audio_to_isl_v3(c, rid, session_id, wav_payload, ext)
                        if not aud_out["ok"]:
                            err_e = c.ws_proto.make_event("error", session_id, aud_out["error"], request_id=rid)
                            c.obs.ws_messages_out += 1
                            await websocket.send_text(json.dumps(err_e))
                            return

                        ares = aud_out["response"]
                        fin_t = c.ws_proto.make_event("transcript.final", session_id, {"transcript": ares.raw_transcript, "asr_mode": ares.asr_mode, "vad_has_speech": ares.vad_has_speech}, request_id=rid)
                        c.obs.ws_messages_out += 1
                        await websocket.send_text(json.dumps(fin_t))

                        if ares.text_pipeline is not None:
                            tr_done = c.ws_proto.make_event("translation.completed", session_id, {"gloss_sequence": ares.text_pipeline.gloss_sequence, "expert_validated": False}, request_id=rid)
                            c.obs.ws_messages_out += 1
                            await websocket.send_text(json.dumps(tr_done))
                            for cmd in ares.text_pipeline.playback_commands[:8]:
                                pb_e = c.ws_proto.make_event("playback.queued", session_id, cmd, request_id=rid)
                                q_push = c.ws_proto.push_outbound(session_id, pb_e)
                                if not q_push.get("queued"):
                                    c.obs.record_error(q_push["error_code"])
                                    break
                                c.obs.ws_messages_out += 1
                                await websocket.send_text(json.dumps(pb_e))

                    await _run_audio_utterance()

            elif mtype == "translation.started":
                # Also allow clean V3 WebSocket text trigger cleanly
                txt = str(payload.get("text", ""))
                reg = c.lifecycle.register(rid, session_id)
                if not reg["ok"]:
                    err_evt = c.ws_proto.make_event("error", session_id, build_error_response(reg["error_code"], request_id=rid, detail=reg["message"]), request_id=rid)
                    c.obs.ws_messages_out += 1
                    await websocket.send_text(json.dumps(err_evt))
                    continue
                c.lifecycle.mark_processing(rid, task=asyncio.current_task())
                tr_res = await execute_text_to_isl_v3(c, rid, session_id, txt, TextOptionsV3())
                if not tr_res["ok"]:
                    err_e = c.ws_proto.make_event("error", session_id, tr_res["error"], request_id=rid)
                    c.obs.ws_messages_out += 1
                    await websocket.send_text(json.dumps(err_e))
                else:
                    tp_resp = tr_res["response"]
                    comp_e = c.ws_proto.make_event("translation.completed", session_id, {"gloss_sequence": tp_resp.gloss_sequence, "expert_validated": False, "avatar_integration_status": tp_resp.avatar_integration_status}, request_id=rid)
                    c.obs.ws_messages_out += 1
                    await websocket.send_text(json.dumps(comp_e))
                    if tp_resp.playback_commands:
                        pb_e = c.ws_proto.make_event("playback.queued", session_id, tp_resp.playback_commands[0], request_id=rid)
                        c.obs.ws_messages_out += 1
                        await websocket.send_text(json.dumps(pb_e))

            elif mtype == "session.end":
                c.lifecycle.cancel_session(session_id)
                c.queue_mgr.stop_and_clear(session_id, reason="session_end")
                c.ws_proto.disconnect(session_id)
                end_evt = c.ws_proto.make_event("session.end", session_id, {"closed": True})
                c.obs.ws_messages_out += 1
                await websocket.send_text(json.dumps(end_evt))
                await websocket.close(code=1000)
                break

            else:
                # Explicitly accept valid remaining Stage 3C protocol envelopes cleanly
                ack = c.ws_proto.make_event(mtype, session_id, {"accepted": True, **payload}, request_id=rid)
                c.obs.ws_messages_out += 1
                await websocket.send_text(json.dumps(ack))

    except WebSocketDisconnect:
        if active_task and not active_task.done():
            active_task.cancel()
        c.lifecycle.cancel_session(session_id)
        c.queue_mgr.stop_and_clear(session_id, reason="ws_disconnect")
        c.ws_proto.disconnect(session_id)
