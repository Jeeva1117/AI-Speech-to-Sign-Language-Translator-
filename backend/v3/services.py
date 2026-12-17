"""
Stage 3D V3 Service Orchestration Adapters:
  - Text -> Validation -> Case-Preserving Normalization -> Translation -> Vocab/Motion Lookup -> Mock Playback Boundary
  - Audio Upload/WAV -> Bounds Check -> Temp Decode -> Stage 2A NumPy VAD -> Serialized Whisper -> Text Pipeline
Never claims expert ISL validation on unreviewed dataset/FK entries and keeps Tahin real-avatar playback detached.
"""
import asyncio
import gc
import io
import os
import re
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from services.isl_grammar import plan_isl_sequence  # noqa: E402
from services.isl_motion_service import get_isl_word_index  # noqa: E402
from services import speech_service  # noqa: E402

from .dependencies import (  # noqa: E402
    CasePreservingTextAdapter,
    TMP_UPLOAD_DIR,
    VADConfig,
    V3Container,
    build_error_response,
    detect_speech_segments,
)
from .schemas import AudioProcessResponseV3, TextOptionsV3, TextResponseV3  # noqa: E402

MAX_AUDIO_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB strict RAM protection on 8 GB laptop
SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
REQ_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def _abort_if_cancelled_or_expired(c: V3Container, request_id: str) -> Optional[Dict[str, Any]]:
    if not c.lifecycle.is_cancelled_or_expired(request_id):
        return None
    st = c.lifecycle.get_state(request_id)
    if st == "EXPIRED":
        c.obs.record_error("E06_EXPIRED_REQUEST")
        return {"ok": False, "status_code": 504, "error": build_error_response("E06_EXPIRED_REQUEST", request_id=request_id)}
    c.obs.record_error("E05_CANCELLED_REQUEST")
    return {"ok": False, "status_code": 499, "error": build_error_response("E05_CANCELLED_REQUEST", request_id=request_id)}


def get_cached_isl_index(c: V3Container) -> Dict[str, Any]:
    if c.isl_index_cache is None:
        c.isl_index_cache = get_isl_word_index()
    return c.isl_index_cache


async def execute_text_to_isl_v3(
    c: V3Container,
    request_id: str,
    session_id: str,
    raw_text: str,
    options: Optional[TextOptionsV3] = None,
    enqueue_playback: bool = True,
    publish_to_lifecycle: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    opts = options or TextOptionsV3()

    tp = CasePreservingTextAdapter.process(raw_text)
    if not tp["ok"]:
        c.obs.record_error(tp["error_code"])
        c.lifecycle.mark_failed(request_id, tp["error_code"])
        return {"ok": False, "status_code": 400, "error": build_error_response(tp["error_code"], request_id=request_id, detail=tp["message"])}

    ab = _abort_if_cancelled_or_expired(c, request_id)
    if ab is not None:
        return ab

    t_tr = time.perf_counter()
    try:
        isl_index = get_cached_isl_index(c)
        planned = await asyncio.to_thread(
            plan_isl_sequence,
            tp["case_preserved_text"],
            isl_index=isl_index,
            translation_mode="WORD_BY_WORD_DEMO" if opts.translation_mode == "WORD_BY_WORD_DEMO" else "ASL_GRAMMATICAL",
            fingerspell_oov=opts.fingerspell_oov,
        )
    except Exception as exc:
        c.obs.record_error("E14_TRANSLATION_FAILURE")
        c.lifecycle.mark_failed(request_id, "E14_TRANSLATION_FAILURE")
        return {"ok": False, "status_code": 500, "error": build_error_response("E14_TRANSLATION_FAILURE", request_id=request_id, detail="Translation planner error")}
    tr_ms = (time.perf_counter() - t_tr) * 1000.0
    c.obs.record_metric("translation_ms", tr_ms)

    # Check cancellation AFTER blocking/thread work so late stale outputs NEVER reach queue
    ab = _abort_if_cancelled_or_expired(c, request_id)
    if ab is not None:
        return ab

    gloss_seq = list(planned.get("gloss_tokens", []))[: opts.max_tokens]
    play_tokens = list(planned.get("play_tokens", []))[: opts.max_tokens]
    sign_status = planned.get("sign_status", {})

    direct_signs = [t for t, s in sign_status.items() if s == "verified_isl_include"]
    fs_tokens = [t for t, s in sign_status.items() if "fingerspell" in s]
    unsup_tokens = list(planned.get("unsupported_words", []))

    dataset_provenance: Dict[str, str] = {}
    motion_items: Dict[str, str] = {}
    for tok, st in sign_status.items():
        if st == "verified_isl_include":
            dataset_provenance[tok] = "dataset_derived"
            motion_items[tok] = "dataset_derived_unreviewed"
        elif "fingerspell" in st:
            dataset_provenance[tok] = "reference_based"
            motion_items[tok] = "experimental_fk_unreviewed"
        else:
            dataset_provenance[tok] = "unsupported"
            motion_items[tok] = "unsupported"

    playback_commands: List[Dict[str, Any]] = []
    if enqueue_playback:
        for pt in play_tokens:
            prov = dataset_provenance.get(pt, "unsupported")
            enq = c.queue_mgr.enqueue(
                session_id=session_id,
                request_id=request_id,
                gloss=pt,
                motion_id=f"isl_motion_{pt.lower()}",
                provenance=prov,
                expert_validated=False,  # Strict invariant: dataset/FK takes NEVER marked expert validated
            )
            if enq.get("ok"):
                playback_commands.append(enq["item"])
            else:
                c.obs.record_error(enq["error_code"])

    warnings = list(tp["warnings"])
    warnings.append("Rule-based SVO->SOV / parallel lookup only; requires native ISL expert validation (expert_validated=False).")
    if unsup_tokens:
        warnings.append(f"Unsupported tokens preserved without fabricated motions: {unsup_tokens}")

    total_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    c.obs.record_metric("request_duration_ms", total_ms)

    resp_obj = TextResponseV3(
        request_id=request_id,
        session_id=session_id,
        status="COMPLETED",
        original_text=tp["original_text"],
        normalized_text=tp["normalized_lookup_text"],
        case_preserved_text=tp["case_preserved_text"],
        translation_status="RULE_BASED_UNVALIDATED_SOV",
        gloss_sequence=gloss_seq,
        vocabulary_coverage={
            "total_glosses": len(gloss_seq),
            "direct_include_count": len(direct_signs),
            "fingerspelled_word_count": len(planned.get("fingerspelled_words", [])),
            "unsupported_count": len(unsup_tokens),
            "proper_nouns_preserved": tp["proper_nouns"],
            "technical_terms_preserved": tp["technical_terms"],
            "clause_type": tp["clause_type"],
        },
        motion_availability={"per_token": motion_items, "play_token_count": len(play_tokens)},
        dataset_provenance=dataset_provenance,
        expert_validated=False,
        fingerspelling_fallback=list(planned.get("fingerspelled_words", [])),
        unsupported_tokens=unsup_tokens,
        playback_commands=playback_commands,
        avatar_integration_status="MOCK_CONSUMER_BOUNDARY_REAL_AVATAR_DEFERRED",
        warnings=warnings,
        errors=[],
        processing_duration_ms=total_ms,
    )

    if publish_to_lifecycle:
        pub = c.lifecycle.publish_result(request_id, resp_obj.model_dump())
        if not pub.get("published"):
            c.queue_mgr.cancel_request(session_id, request_id)
            c.obs.record_error(pub.get("error_code", "E05_CANCELLED_REQUEST"))
            return {"ok": False, "status_code": 409, "error": build_error_response(pub.get("error_code", "E05_CANCELLED_REQUEST"), request_id=request_id)}

    c.obs.log("INFO", "v3_text_completed", request_id=request_id, session_id=session_id, data={"gloss_len": len(gloss_seq), "dur_ms": total_ms})
    return {"ok": True, "response": resp_obj}


def decode_validated_audio_to_16k_np(raw_bytes: bytes, file_ext: str) -> Dict[str, Any]:
    """Safely validate actual audio header / decode to 16 kHz mono float32 without keeping temp files."""
    ext = (file_ext or "").lower().strip()
    if ext and not ext.startswith("."):
        ext = f".{ext}"
    if ext not in speech_service.SUPPORTED_AUDIO_EXTENSIONS:
        raise ValueError(f"E10_UNSUPPORTED_AUDIO_ENCODING: '{ext}' not in supported formats")

    if ext == ".wav":
        if len(raw_bytes) < 44 or raw_bytes[:4] != b"RIFF" or raw_bytes[8:12] != b"WAVE":
            raise ValueError("E10_UNSUPPORTED_AUDIO_ENCODING: invalid RIFF/WAVE header")
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            ch = wf.getnchannels()
            sr = wf.getframerate()
            sw = wf.getsampwidth()
            n_frames = wf.getnframes()
        if ch not in (1, 2) or sr < 8000 or sr > 48000 or sw not in (1, 2, 4):
            raise ValueError(f"E10_UNSUPPORTED_AUDIO_ENCODING: unsupported WAV params sr={sr}, ch={ch}, sw={sw}")
        arr = speech_service._wav_bytes_to_np(raw_bytes)
        dur = round(float(n_frames) / float(sr), 4)
        return {"audio_16k": arr, "sample_rate": sr, "channels": ch, "duration_sec": dur}

    # Compressed formats go via isolated D: temp directory & convert_audio_bytes_to_16k_wav
    fd, safe_tmp = tempfile.mkstemp(suffix=ext, dir=str(TMP_UPLOAD_DIR))
    os.close(fd)
    dst_wav = safe_tmp + ".16k.wav"
    try:
        with open(safe_tmp, "wb") as f:
            f.write(raw_bytes)
        wav_bytes = speech_service.convert_audio_bytes_to_16k_wav(raw_bytes, ext)
        arr = speech_service._wav_bytes_to_np(wav_bytes)
        dur = round(float(len(arr)) / 16000.0, 4)
        return {"audio_16k": arr, "sample_rate": 16000, "channels": 1, "duration_sec": dur}
    finally:
        for fp in (safe_tmp, dst_wav):
            if os.path.exists(fp):
                try:
                    os.remove(fp)
                except OSError:
                    pass


async def execute_audio_to_isl_v3(
    c: V3Container,
    request_id: str,
    session_id: str,
    raw_bytes: bytes,
    file_ext: str,
    language: str = "en",
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    lat: Dict[str, float] = {}

    if not raw_bytes or len(raw_bytes) < 44:
        c.obs.record_error("E02_INVALID_UNICODE_OR_PAYLOAD")
        c.lifecycle.mark_failed(request_id, "E02_INVALID_UNICODE_OR_PAYLOAD")
        c.whisper_diag.record(
            request_id=request_id,
            audio_duration_sec=0.0,
            vad_has_speech=False,
            vad_score=0.0,
            whisper_invoked=False,
            result_category="EMPTY_OR_TRUNCATED",
            error_code="E02_INVALID_UNICODE_OR_PAYLOAD",
        )
        return {"ok": False, "status_code": 400, "error": build_error_response("E02_INVALID_UNICODE_OR_PAYLOAD", request_id=request_id, detail="Empty or truncated audio (< 44 bytes)")}

    if len(raw_bytes) > MAX_AUDIO_UPLOAD_BYTES:
        c.obs.record_error("E11_AUDIO_TOO_LARGE")
        c.lifecycle.mark_failed(request_id, "E11_AUDIO_TOO_LARGE")
        c.whisper_diag.record(
            request_id=request_id,
            audio_duration_sec=0.0,
            vad_has_speech=False,
            vad_score=0.0,
            whisper_invoked=False,
            result_category="TOO_LARGE",
            error_code="E11_AUDIO_TOO_LARGE",
        )
        return {"ok": False, "status_code": 413, "error": build_error_response("E11_AUDIO_TOO_LARGE", request_id=request_id, detail=f"Audio exceeds {MAX_AUDIO_UPLOAD_BYTES} byte cap")}

    t_dec = time.perf_counter()
    try:
        dec = await asyncio.to_thread(decode_validated_audio_to_16k_np, raw_bytes, file_ext)
    except Exception as exc:
        c.obs.record_error("E10_UNSUPPORTED_AUDIO_ENCODING")
        c.lifecycle.mark_failed(request_id, "E10_UNSUPPORTED_AUDIO_ENCODING")
        c.whisper_diag.record(
            request_id=request_id,
            audio_duration_sec=0.0,
            vad_has_speech=False,
            vad_score=0.0,
            whisper_invoked=False,
            result_category="INVALID_AUDIO",
            error_code="E10_UNSUPPORTED_AUDIO_ENCODING",
        )
        return {"ok": False, "status_code": 400, "error": build_error_response("E10_UNSUPPORTED_AUDIO_ENCODING", request_id=request_id, detail=str(exc)[:180])}
    lat["decode_ms"] = round((time.perf_counter() - t_dec) * 1000.0, 3)

    # Stage 2A pure-NumPy VAD gate
    t_vad = time.perf_counter()
    vad_res = detect_speech_segments(dec["audio_16k"], VADConfig(sample_rate=16000))
    lat["vad_ms"] = round((time.perf_counter() - t_vad) * 1000.0, 3)
    vad_score = float(vad_res.get("vad_score", 0.0))
    vad_noise_floor = float(vad_res.get("noise_floor", 0.0))

    if not vad_res.get("has_speech", False):
        lat["asr_cold_load_ms"] = 0.0
        lat["asr_warm_ms"] = 0.0
        lat["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        c.whisper_diag.record(
            request_id=request_id,
            audio_duration_sec=dec["duration_sec"],
            vad_has_speech=False,
            vad_score=vad_score,
            vad_noise_floor=vad_noise_floor,
            whisper_invoked=False,
            whisper_duration_ms=0.0,
            result_category="SILENCE_NO_SPEECH",
        )
        resp = AudioProcessResponseV3(
            request_id=request_id,
            session_id=session_id,
            status="SILENCE_NO_SPEECH",
            audio_format=file_ext,
            sample_rate_hz=dec["sample_rate"],
            channels=dec["channels"],
            audio_duration_sec=dec["duration_sec"],
            vad_has_speech=False,
            vad_speech_ratio=float(vad_res.get("speech_ratio", 0.0)),
            vad_score=vad_score,
            vad_noise_floor=vad_noise_floor,
            whisper_invoked=False,
            result_category="SILENCE_NO_SPEECH",
            raw_transcript="",
            text_pipeline=None,
            latencies_ms=lat,
            warnings=["VAD detected silence/non-speech; Whisper decode skipped cleanly."],
        )
        c.lifecycle.publish_result(request_id, resp.model_dump())
        return {"ok": True, "response": resp}

    # Serialized cached Whisper decode (8 GB RAM protection)
    async with c.whisper_lock:
        ab = _abort_if_cancelled_or_expired(c, request_id)
        if ab is not None:
            err_code = ab["error"].get("error_code")
            cat = "EXPIRED" if err_code == "E06_EXPIRED_REQUEST" else "CANCELLED"
            c.whisper_diag.record(
                request_id=request_id,
                audio_duration_sec=dec["duration_sec"],
                vad_has_speech=True,
                vad_score=vad_score,
                vad_noise_floor=vad_noise_floor,
                whisper_invoked=False,
                result_category=cat,
                error_code=err_code,
            )
            return ab

        try:
            t_load = time.perf_counter()
            was_loaded = speech_service._model is not None
            model = await asyncio.to_thread(speech_service.get_whisper_model)
            lat["asr_cold_load_ms"] = 0.0 if was_loaded else round((time.perf_counter() - t_load) * 1000.0, 3)
        except Exception:
            c.obs.record_error("E13_WHISPER_UNAVAILABLE")
            c.lifecycle.mark_failed(request_id, "E13_WHISPER_UNAVAILABLE")
            c.whisper_diag.record(
                request_id=request_id,
                audio_duration_sec=dec["duration_sec"],
                vad_has_speech=True,
                vad_score=vad_score,
                vad_noise_floor=vad_noise_floor,
                whisper_invoked=False,
                result_category="WHISPER_UNAVAILABLE",
                error_code="E13_WHISPER_UNAVAILABLE",
            )
            return {"ok": False, "status_code": 503, "error": build_error_response("E13_WHISPER_UNAVAILABLE", request_id=request_id)}

        t_asr = time.perf_counter()
        def _transcribe_sync() -> str:
            gc.collect()
            res = model.transcribe(dec["audio_16k"], fp16=False, beam_size=1, best_of=1, language=language[:2] or "en")
            return str(res.get("text", "")).strip() if isinstance(res, dict) else ""

        transcript = await asyncio.to_thread(_transcribe_sync)
        lat["asr_warm_ms"] = round((time.perf_counter() - t_asr) * 1000.0, 3)

    ab = _abort_if_cancelled_or_expired(c, request_id)
    if ab is not None:
        err_code = ab["error"].get("error_code")
        cat = "EXPIRED" if err_code == "E06_EXPIRED_REQUEST" else "CANCELLED"
        c.whisper_diag.record(
            request_id=request_id,
            audio_duration_sec=dec["duration_sec"],
            vad_has_speech=True,
            vad_score=vad_score,
            vad_noise_floor=vad_noise_floor,
            whisper_invoked=True,
            whisper_duration_ms=lat["asr_warm_ms"],
            result_category=cat,
            error_code=err_code,
        )
        return ab

    if not transcript.strip():
        lat["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        c.whisper_diag.record(
            request_id=request_id,
            audio_duration_sec=dec["duration_sec"],
            vad_has_speech=True,
            vad_score=vad_score,
            vad_noise_floor=vad_noise_floor,
            whisper_invoked=True,
            whisper_duration_ms=lat["asr_warm_ms"],
            result_category="TRANSCRIPTION_EMPTY",
        )
        resp = AudioProcessResponseV3(
            request_id=request_id,
            session_id=session_id,
            status="SILENCE_NO_SPEECH",
            audio_format=file_ext,
            sample_rate_hz=dec["sample_rate"],
            channels=dec["channels"],
            audio_duration_sec=dec["duration_sec"],
            vad_has_speech=True,
            vad_speech_ratio=float(vad_res.get("speech_ratio", 0.0)),
            vad_score=vad_score,
            vad_noise_floor=vad_noise_floor,
            whisper_invoked=True,
            result_category="TRANSCRIPTION_EMPTY",
            raw_transcript="",
            text_pipeline=None,
            latencies_ms=lat,
            warnings=["Whisper returned empty transcript."],
        )
        c.lifecycle.publish_result(request_id, resp.model_dump())
        return {"ok": True, "response": resp}

    t_plan = time.perf_counter()
    txt_res = await execute_text_to_isl_v3(
        c,
        request_id=request_id,
        session_id=session_id,
        raw_text=transcript,
        publish_to_lifecycle=False,
    )
    lat["planning_ms"] = round((time.perf_counter() - t_plan) * 1000.0, 3)
    if not txt_res["ok"]:
        c.whisper_diag.record(
            request_id=request_id,
            audio_duration_sec=dec["duration_sec"],
            vad_has_speech=True,
            vad_score=vad_score,
            vad_noise_floor=vad_noise_floor,
            whisper_invoked=True,
            whisper_duration_ms=lat["asr_warm_ms"],
            result_category="PLANNING_ERROR",
            error_code=txt_res.get("error", {}).get("error_code"),
        )
        return txt_res

    lat["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    aud_resp = AudioProcessResponseV3(
        request_id=request_id,
        session_id=session_id,
        status="COMPLETED",
        audio_format=file_ext,
        sample_rate_hz=dec["sample_rate"],
        channels=dec["channels"],
        audio_duration_sec=dec["duration_sec"],
        vad_has_speech=True,
        vad_speech_ratio=float(vad_res.get("speech_ratio", 0.0)),
        vad_score=vad_score,
        vad_noise_floor=vad_noise_floor,
        whisper_invoked=True,
        result_category="SPEECH_TRANSCRIBED",
        raw_transcript=transcript,
        text_pipeline=txt_res["response"],
        latencies_ms=lat,
        warnings=txt_res["response"].warnings,
    )
    pub = c.lifecycle.publish_result(request_id, aud_resp.model_dump())
    if not pub.get("published"):
        c.queue_mgr.cancel_request(session_id, request_id)
        err_code = pub.get("error_code", "E05_CANCELLED_REQUEST")
        c.obs.record_error(err_code)
        c.whisper_diag.record(
            request_id=request_id,
            audio_duration_sec=dec["duration_sec"],
            vad_has_speech=True,
            vad_score=vad_score,
            vad_noise_floor=vad_noise_floor,
            whisper_invoked=True,
            whisper_duration_ms=lat["asr_warm_ms"],
            result_category="CANCELLED",
            error_code=err_code,
        )
        return {"ok": False, "status_code": 409, "error": build_error_response(err_code, request_id=request_id)}

    c.whisper_diag.record(
        request_id=request_id,
        audio_duration_sec=dec["duration_sec"],
        vad_has_speech=True,
        vad_score=vad_score,
        vad_noise_floor=vad_noise_floor,
        whisper_invoked=True,
        whisper_duration_ms=lat["asr_warm_ms"],
        result_category="SPEECH_TRANSCRIBED",
    )
    return {"ok": True, "response": aud_resp}
