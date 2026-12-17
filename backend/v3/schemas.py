"""Pydantic v2 Contracts for Additive /v3 API Endpoints (Stage 3D)."""
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class StrictV3Model(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)


class TextOptionsV3(StrictV3Model):
    target_language: Literal["ISL"] = "ISL"
    translation_mode: Literal["ISL_GRAMMATICAL", "WORD_BY_WORD_DEMO"] = "ISL_GRAMMATICAL"
    fingerspell_oov: bool = True
    preserve_case_for_oov: bool = True
    max_tokens: int = Field(default=64, ge=1, le=256)


class TextRequestV3(StrictV3Model):
    schema_version: str = Field(default="3C.1.0", pattern=r"^3C\.\d+\.\d+$")
    request_id: str = Field(..., pattern=r"^[A-Za-z0-9_-]{8,64}$")
    session_id: str = Field(..., pattern=r"^[A-Za-z0-9_-]{4,64}$")
    text: str = Field(..., min_length=1, max_length=2000)
    language: str = Field(default="en-IN", min_length=2, max_length=16)
    timestamp: str = Field(default_factory=utc_now_iso)
    options: TextOptionsV3 = Field(default_factory=TextOptionsV3)

    @field_validator("text")
    @classmethod
    def check_non_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Text payload cannot be empty or whitespace-only.")
        v.encode("utf-8", errors="strict")
        return v


class TextResponseV3(StrictV3Model):
    schema_version: str = "3C.1.0"
    request_id: str
    session_id: str
    status: Literal["COMPLETED", "CANCELLED", "FAILED", "EXPIRED"]
    original_text: str
    normalized_text: str
    case_preserved_text: str
    translation_status: str
    gloss_sequence: List[str]
    vocabulary_coverage: Dict[str, Any]
    motion_availability: Dict[str, Any]
    dataset_provenance: Dict[str, str]
    expert_validated: bool = False
    fingerspelling_fallback: List[str]
    unsupported_tokens: List[str]
    playback_commands: List[Dict[str, Any]]
    avatar_integration_status: str = "MOCK_CONSUMER_BOUNDARY_REAL_AVATAR_DEFERRED"
    warnings: List[str] = Field(default_factory=list)
    errors: List[Dict[str, Any]] = Field(default_factory=list)
    processing_duration_ms: float


class AudioProcessResponseV3(StrictV3Model):
    schema_version: str = "3C.1.0"
    request_id: str
    session_id: str
    status: Literal["COMPLETED", "SILENCE_NO_SPEECH", "CANCELLED", "FAILED", "EXPIRED"]
    asr_mode: str = "BATCH_NON_STREAMING_UTTERANCE"
    audio_format: str
    sample_rate_hz: int
    channels: int
    audio_duration_sec: float
    vad_has_speech: bool
    vad_speech_ratio: float
    vad_score: float = 0.0
    vad_noise_floor: float = 0.0
    whisper_invoked: bool = False
    result_category: str = ""
    raw_transcript: str
    text_pipeline: Optional[TextResponseV3] = None
    latencies_ms: Dict[str, float]
    warnings: List[str] = Field(default_factory=list)
    errors: List[Dict[str, Any]] = Field(default_factory=list)


class RequestStatusResponseV3(StrictV3Model):
    schema_version: str = "3C.1.0"
    request_id: str
    session_id: str
    state: str
    published: bool
    error_code: Optional[str] = None
    playback_queue: Dict[str, Any]
    timestamp: str = Field(default_factory=utc_now_iso)


class RequestCancelRequestV3(StrictV3Model):
    schema_version: str = "3C.1.0"
    session_id: str = Field(..., pattern=r"^[A-Za-z0-9_-]{4,64}$")
    reason: str = Field(default="client_requested_cancel", max_length=120)


class RequestCancelResponseV3(StrictV3Model):
    schema_version: str = "3C.1.0"
    request_id: str
    session_id: str
    ok: bool
    state: str
    idempotent: bool = False
    removed_pending_playback: int = 0
    stopped_active_playback: bool = False
    neutral_reset_emitted: bool = False
    detail: str = ""
    timestamp: str = Field(default_factory=utc_now_iso)


class V3HealthResponse(StrictV3Model):
    schema_version: str = "3C.1.0"
    status: str
    stage3c_reused: bool
    avatar_integration_status: str
    whisper_lock_initialized: bool
    route_prefix: str = "/v3"
    timestamp: str = Field(default_factory=utc_now_iso)
