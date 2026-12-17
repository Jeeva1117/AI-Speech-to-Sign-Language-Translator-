"""
Stage 3D Shared Dependency Container for /v3 Endpoints.
Directly reuses audited Stage 3C and Stage 2A modules on D:\\ISL_Research_2026 without duplicating code.
Avoids duplicate Whisper / INCLUDE index loads on 8 GB RAM hardware.
"""
import asyncio
from collections import deque
import sys
from pathlib import Path
from typing import Any, Deque, Dict, Optional

STAGE_3C_DIR = Path(r"D:\ISL_Research_2026\experiments\stage_3C")
STAGE_2A_DIR = Path(r"D:\ISL_Research_2026\experiments\stage_2A")
TMP_UPLOAD_DIR = Path(r"D:\ISL_Research_2026\experiments\stage_3D\_tmp_audio")

for ext_path in (STAGE_3C_DIR, STAGE_2A_DIR):
    if ext_path.exists() and str(ext_path) not in sys.path:
        sys.path.insert(0, str(ext_path))

from audio_stream_manager import AudioStreamManager  # noqa: E402
from observability import ObservabilityTracker, build_error_response  # noqa: E402
from playback_queue_manager import PlaybackQueueManager  # noqa: E402
from request_lifecycle import RequestLifecycleManager  # noqa: E402
from text_processing_adapter import CasePreservingTextAdapter  # noqa: E402
from websocket_protocol import WebSocketProtocolManager  # noqa: E402
from numpy_vad import VADConfig, detect_speech_segments  # noqa: E402


class WhisperDiagnosticsTracker:
    """Bounded privacy-safe Whisper & VAD invocation telemetry (never stores raw audio or full transcripts)."""

    def __init__(self, max_records: int = 100) -> None:
        self.total_audio_requests: int = 0
        self.whisper_invocations: int = 0
        self.vad_rejections: int = 0
        self.invalid_audio_rejections: int = 0
        self.cancelled_or_expired: int = 0
        self.records: Deque[Dict[str, Any]] = deque(maxlen=max_records)

    def record(
        self,
        *,
        request_id: str,
        audio_duration_sec: float,
        vad_has_speech: bool,
        vad_score: float,
        vad_noise_floor: float = 0.0,
        whisper_invoked: bool,
        whisper_duration_ms: float = 0.0,
        result_category: str,
        error_code: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.total_audio_requests += 1
        if whisper_invoked:
            self.whisper_invocations += 1
        elif result_category == "SILENCE_NO_SPEECH":
            self.vad_rejections += 1
        elif result_category in ("EMPTY_OR_TRUNCATED", "INVALID_AUDIO", "TOO_LARGE"):
            self.invalid_audio_rejections += 1
        elif result_category in ("CANCELLED", "EXPIRED"):
            self.cancelled_or_expired += 1

        entry = {
            "request_id": request_id,
            "audio_duration_sec": round(float(audio_duration_sec), 4),
            "vad_has_speech": bool(vad_has_speech),
            "vad_score": round(float(vad_score), 4),
            "vad_noise_floor": round(float(vad_noise_floor), 6),
            "whisper_invoked": bool(whisper_invoked),
            "whisper_duration_ms": round(float(whisper_duration_ms), 3),
            "result_category": result_category,
            "error_code": error_code,
        }
        self.records.append(entry)
        return entry

    def snapshot(self) -> Dict[str, Any]:
        return {
            "total_audio_requests": self.total_audio_requests,
            "whisper_invocations": self.whisper_invocations,
            "vad_rejections": self.vad_rejections,
            "invalid_audio_rejections": self.invalid_audio_rejections,
            "cancelled_or_expired": self.cancelled_or_expired,
            "recent_records": list(self.records),
        }


class V3Container:
    """Single-instance dependency container holding lifecycle, WS, queue, audio, observability, and locks."""

    def __init__(self) -> None:
        self.lifecycle = RequestLifecycleManager(max_entries=512, default_timeout_s=20.0)
        self.ws_proto = WebSocketProtocolManager(max_message_bytes=65536, max_queue_len=64, idle_timeout_s=30.0)
        self.audio_mgr = AudioStreamManager(max_chunk_bytes=65536, max_utterance_duration_s=15.0)
        self.queue_mgr = PlaybackQueueManager(self.lifecycle, max_capacity_per_session=32)
        self.obs = ObservabilityTracker(max_logs=1000)
        self.whisper_diag = WhisperDiagnosticsTracker(max_records=100)
        self.whisper_lock = asyncio.Lock()
        self.isl_index_cache: Optional[Dict[str, Any]] = None
        self.whisper_cold_loaded: bool = False
        TMP_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


_CONTAINER: Optional[V3Container] = None


def get_v3_container() -> V3Container:
    global _CONTAINER
    if _CONTAINER is None:
        _CONTAINER = V3Container()
    return _CONTAINER


def reset_v3_container_for_tests() -> V3Container:
    global _CONTAINER
    _CONTAINER = V3Container()
    return _CONTAINER


def require_v3_auth_stub() -> Dict[str, str]:
    """
    Preserves explicit FastAPI dependency slot matching production auth (currently open local dev).
    Production hardening must replace this hook with real bearer/JWT verification before internet exposure.
    """
    return {"auth_policy": "INHERITS_PRODUCTION_LOCAL_DEV_OPEN"}


def build_idempotent_replay_payload(cached_result: Dict[str, Any]) -> Dict[str, Any]:
    """Return a shallow copy of a completed request result without re-triggering avatar playback."""
    payload = dict(cached_result or {})
    warnings = list(payload.get("warnings") or [])
    note = "Idempotent replay of completed request; duplicate inference and playback skipped."
    if note not in warnings:
        warnings.append(note)
    payload["warnings"] = warnings
    if "playback_commands" in payload:
        payload["playback_commands"] = []
    if isinstance(payload.get("text_pipeline"), dict):
        tp = dict(payload["text_pipeline"])
        tp["playback_commands"] = []
        tp["warnings"] = list(tp.get("warnings") or [])
        if note not in tp["warnings"]:
            tp["warnings"].append(note)
        payload["text_pipeline"] = tp
    return payload


__all__ = [
    "CasePreservingTextAdapter",
    "TMP_UPLOAD_DIR",
    "VADConfig",
    "V3Container",
    "build_error_response",
    "build_idempotent_replay_payload",
    "detect_speech_segments",
    "get_v3_container",
    "require_v3_auth_stub",
    "reset_v3_container_for_tests",
]
