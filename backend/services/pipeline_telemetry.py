"""
Microsoft Research-Style Pipeline Observability & Structured Telemetry
======================================================================
Provides fine-grained stage-by-stage tracing and structured telemetry across:
  Stage 1: AUDIO_CAPTURED
  Stage 2: SPEECH_RECOGNITION (ASR)
  Stage 3: TRUETEXT_NORMALIZATION (NLP)
  Stage 4: CONTEXT_TRANSLATION (Sign Planning)
  Stage 5: ASSET_VERIFICATION (Dataset & Rig Audit)
  Stage 6: AVATAR_DISPATCH (Playback Controller)
"""

import time
import json
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_VIDEOS_DIR = PROJECT_ROOT / "dataset" / "raw_videos"
LANDMARKS_DIR = PROJECT_ROOT / "dataset" / "WLASL" / "landmarks"


@dataclass
class StageTelemetry:
    stage_id: str
    stage_name: str
    status: str  # "success", "warning", "error", "skipped"
    latency_ms: float
    timestamp: float = field(default_factory=time.time)
    details: Dict[str, Any] = field(default_factory=dict)


class PipelineTelemetryTracker:
    def __init__(self, trace_id: Optional[str] = None):
        self.trace_id = trace_id or f"trace_{int(time.time()*1000)}"
        self.start_time = time.perf_counter()
        self.stages: List[StageTelemetry] = []

    def record_stage(
        self,
        stage_id: str,
        stage_name: str,
        status: str,
        latency_ms: float,
        details: Dict[str, Any]
    ) -> StageTelemetry:
        st = StageTelemetry(
            stage_id=stage_id,
            stage_name=stage_name,
            status=status,
            latency_ms=round(latency_ms, 2),
            timestamp=time.time(),
            details=details
        )
        self.stages.append(st)
        return st

    def record_audio_captured(self, size_bytes: int, format_ext: str, sample_rate: int = 16000) -> StageTelemetry:
        est_duration = round(size_bytes / (sample_rate * 2), 2) if sample_rate > 0 else 0.0
        return self.record_stage(
            stage_id="STAGE_1_AUDIO_CAPTURED",
            stage_name="Audio Microphone Capture",
            status="success" if size_bytes > 0 else "empty",
            latency_ms=0.0,
            details={
                "size_bytes": size_bytes,
                "format": format_ext,
                "sample_rate_hz": sample_rate,
                "channels": 1,
                "estimated_duration_sec": est_duration,
            }
        )

    def record_speech_recognition(
        self,
        provider: str,
        raw_transcript: str,
        latency_ms: float,
        language: str = "en",
        confidence: float = 1.0,
        status: str = "success",
        error_msg: Optional[str] = None
    ) -> StageTelemetry:
        return self.record_stage(
            stage_id="STAGE_2_SPEECH_RECOGNITION",
            stage_name="Speech-to-Text Recognition (ASR)",
            status=status,
            latency_ms=latency_ms,
            details={
                "provider": provider,
                "raw_transcript": raw_transcript,
                "language": language,
                "confidence": confidence,
                "error_message": error_msg,
            }
        )

    def record_truetext_normalization(
        self,
        raw_text: str,
        cleaned_text: str,
        disfluencies_removed: List[str],
        repetitions_removed: List[str],
        latency_ms: float = 0.5
    ) -> StageTelemetry:
        return self.record_stage(
            stage_id="STAGE_3_TRUETEXT_NORMALIZATION",
            stage_name="Microsoft TrueText Conversational Cleaning",
            status="success",
            latency_ms=latency_ms,
            details={
                "raw_input": raw_text,
                "cleaned_text": cleaned_text,
                "disfluencies_removed": disfluencies_removed,
                "repetitions_removed": repetitions_removed,
                "corrections_count": len(disfluencies_removed) + len(repetitions_removed),
            }
        )

    def record_context_translation(
        self,
        mode: str,
        gloss_sequence: str,
        tokens: List[str],
        rules_applied: List[str],
        latency_ms: float = 0.5
    ) -> StageTelemetry:
        return self.record_stage(
            stage_id="STAGE_4_CONTEXT_TRANSLATION",
            stage_name="Context-Aware ASL Translation Planning",
            status="success" if tokens else "empty",
            latency_ms=latency_ms,
            details={
                "mode": mode,
                "gloss_sequence": gloss_sequence,
                "tokens": tokens,
                "token_count": len(tokens),
                "rules_applied": rules_applied,
            }
        )

    def record_asset_verification(
        self,
        tokens: List[str],
        sign_status_map: Dict[str, str],
        latency_ms: float = 1.0
    ) -> StageTelemetry:
        verified_assets = []
        for tok in tokens:
            tok_low = tok.lower().replace(".glb", "")
            
            # Find raw video reference
            vids = list(RAW_VIDEOS_DIR.glob(f"{tok_low}_*.mp4"))
            ref_vid = str(vids[0].name) if vids else (f"{tok_low}.mp4" if (RAW_VIDEOS_DIR / f"{tok_low}.mp4").exists() else None)
            
            # Find landmark reference
            lm_file = LANDMARKS_DIR / f"{tok_low}.json"
            if not lm_file.exists():
                lms = [m for m in LANDMARKS_DIR.glob(f"{tok_low}_*.json") if not m.name.endswith("_interpolated.json")]
                lm_name = lms[0].name if lms else None
            else:
                lm_name = lm_file.name

            status = sign_status_map.get(tok_low, "unsupported")

            verified_assets.append({
                "token": tok_low,
                "status": status,
                "reference_video": ref_vid,
                "motion_file": lm_name,
                "signing_space": "verified_front_space_z_positive" if status in ("verified_wlasl", "verified_procedural") else "unvalidated",
                "dominant_hand_masking": True
            })

        all_ok = all(a["status"] != "unsupported" for a in verified_assets)
        return self.record_stage(
            stage_id="STAGE_5_ASSET_VERIFICATION",
            stage_name="Dataset & Motion Asset Verification",
            status="success" if all_ok else "warning",
            latency_ms=latency_ms,
            details={
                "assets": verified_assets,
                "all_verified": all_ok,
                "unsupported_count": sum(1 for a in verified_assets if a["status"] == "unsupported"),
            }
        )

    def record_avatar_dispatch(
        self,
        animations: List[str],
        urls: List[str],
        latency_ms: float = 0.5
    ) -> StageTelemetry:
        est_duration_ms = len(animations) * 1600  # avg 1.6s per sign
        return self.record_stage(
            stage_id="STAGE_6_AVATAR_DISPATCH",
            stage_name="Avatar Playback Controller Dispatch",
            status="success" if animations else "idle",
            latency_ms=latency_ms,
            details={
                "animations": animations,
                "animation_count": len(animations),
                "urls": urls,
                "estimated_playback_ms": est_duration_ms,
                "front_facing_enforced": True,
                "coordinate_frame": "Frontal Z-positive [+0.15m to +0.70m]"
            }
        )

    def to_dict(self) -> Dict[str, Any]:
        total_latency = (time.perf_counter() - self.start_time) * 1000.0
        return {
            "trace_id": self.trace_id,
            "total_latency_ms": round(total_latency, 2),
            "stages_completed": len(self.stages),
            "stages": [asdict(s) for s in self.stages],
        }
