"""
Speech Recognition Provider Abstraction (Microsoft Cognitive Services & Local Whisper)
====================================================================================
Implements a configurable provider interface for Speech Recognition:
  - LocalWhisperProvider: Offline, pure-Python 16kHz WAV decoding + Whisper (Free, default).
  - AzureSpeechProvider: Microsoft Azure Cognitive Services Speech SDK.
  - SpeechProviderFactory: Dynamically selects provider with automatic fallback.

Credentials:
  Azure keys are read strictly from environment variables:
    AZURE_SPEECH_KEY, AZURE_SPEECH_REGION
  Never hardcode or expose keys in source code or frontend.
"""

import os
import time
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any

from .speech_service import transcribe_audio_bytes

logger = logging.getLogger("speech_provider")


@dataclass
class SpeechRecognitionResult:
    text: str
    language: str
    provider: str
    latency_ms: float
    confidence: float = 1.0
    status: str = "success"
    error_message: Optional[str] = None
    raw_details: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SpeechRecognitionProvider(ABC):
    """Abstract base class for all speech recognition providers."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Name of the provider (e.g. 'local_whisper', 'azure_speech')."""
        pass

    @abstractmethod
    def transcribe(self, audio_bytes: bytes, file_ext: str = ".wav", language: str = "en-US") -> SpeechRecognitionResult:
        """Transcribe raw audio bytes into text with structured telemetry."""
        pass


class LocalWhisperProvider(SpeechRecognitionProvider):
    """
    Local Whisper provider. Runs completely offline without internet or cloud keys.
    Uses pure-Python PCM WAV decoding to eliminate external FFmpeg dependencies on Windows.
    """

    @property
    def provider_name(self) -> str:
        return "local_whisper"

    def transcribe(self, audio_bytes: bytes, file_ext: str = ".wav", language: str = "en-US") -> SpeechRecognitionResult:
        t0 = time.perf_counter()
        if not audio_bytes or len(audio_bytes) < 44:
            return SpeechRecognitionResult(
                text="",
                language=language[:2] if language else "en",
                provider=self.provider_name,
                latency_ms=0.0,
                confidence=0.0,
                status="empty_audio",
                error_message="Audio input is empty or truncated (< 44 bytes header)"
            )

        try:
            res = transcribe_audio_bytes(audio_bytes, file_ext=file_ext)
            latency = (time.perf_counter() - t0) * 1000.0
            text = res.get("text", "").strip()
            detected_lang = res.get("language", "en")
            whisper_skipped = bool(res.get("whisper_skipped", False))
            vad_has_speech = bool(res.get("vad_has_speech", bool(text)))

            if whisper_skipped:
                return SpeechRecognitionResult(
                    text="",
                    language=detected_lang,
                    provider=self.provider_name,
                    latency_ms=round(latency, 2),
                    confidence=0.0,
                    status="silence",
                    raw_details={
                        "model": "whisper-base",
                        "mode": "local_offline",
                        "vad_has_speech": vad_has_speech,
                        "vad_speech_ratio": float(res.get("vad_speech_ratio", 0.0)),
                        "whisper_skipped": True,
                    },
                )

            return SpeechRecognitionResult(
                text=text,
                language=detected_lang,
                provider=self.provider_name,
                latency_ms=round(latency, 2),
                confidence=0.95 if text else 0.0,
                status="success" if text else "silence",
                raw_details={
                    "model": "whisper-base",
                    "mode": "local_offline",
                    "vad_has_speech": vad_has_speech,
                    "vad_speech_ratio": float(res.get("vad_speech_ratio", 0.0)),
                    "whisper_skipped": False,
                },
            )
        except Exception as e:
            latency = (time.perf_counter() - t0) * 1000.0
            logger.error(f"Local Whisper transcription error: {e}", exc_info=True)
            return SpeechRecognitionResult(
                text="",
                language=language[:2] if language else "en",
                provider=self.provider_name,
                latency_ms=round(latency, 2),
                confidence=0.0,
                status="error",
                error_message=str(e)
            )


class AzureSpeechProvider(SpeechRecognitionProvider):
    """
    Microsoft Azure Cognitive Services Speech SDK Provider.
    Requires AZURE_SPEECH_KEY and AZURE_SPEECH_REGION environment variables.
    If credentials are missing or network/authentication fails, falls back gracefully
    to LocalWhisperProvider.
    """

    def __init__(self, speech_key: Optional[str] = None, speech_region: Optional[str] = None):
        self.speech_key = speech_key or os.getenv("AZURE_SPEECH_KEY", "").strip()
        self.speech_region = speech_region or os.getenv("AZURE_SPEECH_REGION", "").strip()
        self._fallback_provider = LocalWhisperProvider()

    @property
    def provider_name(self) -> str:
        return "azure_speech"

    def is_configured(self) -> bool:
        return bool(self.speech_key and self.speech_region)

    def transcribe(self, audio_bytes: bytes, file_ext: str = ".wav", language: str = "en-US") -> SpeechRecognitionResult:
        t0 = time.perf_counter()

        # Handle empty/short audio immediately
        if not audio_bytes or len(audio_bytes) < 44:
            return SpeechRecognitionResult(
                text="",
                language=language,
                provider=self.provider_name,
                latency_ms=0.0,
                confidence=0.0,
                status="empty_audio",
                error_message="Audio input is empty or truncated (< 44 bytes header)"
            )

        # Check configuration
        if not self.is_configured():
            logger.info("Azure Speech credentials not configured (AZURE_SPEECH_KEY/AZURE_SPEECH_REGION missing). Gracefully falling back to Local Whisper.")
            fallback_res = self._fallback_provider.transcribe(audio_bytes, file_ext=file_ext, language=language)
            fallback_res.raw_details = {
                "fallback_from": "azure_speech",
                "reason": "AZURE_SPEECH_KEY or AZURE_SPEECH_REGION not set in environment",
                "local_details": fallback_res.raw_details
            }
            return fallback_res

        try:
            import azure.cognitiveservices.speech as speechsdk

            speech_config = speechsdk.SpeechConfig(
                subscription=self.speech_key,
                region=self.speech_region
            )
            speech_config.speech_recognition_language = language

            # Use push stream or temp WAV file
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name

            try:
                audio_config = speechsdk.audio.AudioConfig(filename=tmp_path)
                recognizer = speechsdk.SpeechRecognizer(speech_config=speech_config, audio_config=audio_config)
                
                result = recognizer.recognize_once_async().get()
                latency = (time.perf_counter() - t0) * 1000.0

                if result.reason == speechsdk.ResultReason.RecognizedSpeech:
                    return SpeechRecognitionResult(
                        text=result.text.strip(),
                        language=language,
                        provider=self.provider_name,
                        latency_ms=round(latency, 2),
                        confidence=0.98,
                        status="success",
                        raw_details={
                            "recognition_id": result.result_id,
                            "reason": "RecognizedSpeech"
                        }
                    )
                elif result.reason == speechsdk.ResultReason.NoMatch:
                    return SpeechRecognitionResult(
                        text="",
                        language=language,
                        provider=self.provider_name,
                        latency_ms=round(latency, 2),
                        confidence=0.0,
                        status="no_match",
                        error_message="No speech could be recognized (silence or noise)"
                    )
                elif result.reason == speechsdk.ResultReason.Canceled:
                    cancellation_details = result.cancellation_details
                    logger.warning(f"Azure Speech canceled: {cancellation_details.reason}. Error details: {cancellation_details.error_details}. Falling back to Local Whisper.")
                    fallback_res = self._fallback_provider.transcribe(audio_bytes, file_ext=file_ext, language=language)
                    fallback_res.raw_details = {
                        "fallback_from": "azure_speech",
                        "azure_cancellation_reason": str(cancellation_details.reason),
                        "azure_error_details": str(cancellation_details.error_details)
                    }
                    return fallback_res
                else:
                    return self._fallback_provider.transcribe(audio_bytes, file_ext=file_ext, language=language)
            finally:
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except Exception:
                        pass

        except Exception as e:
            logger.warning(f"Azure Speech SDK error: {e}. Falling back to Local Whisper.", exc_info=True)
            fallback_res = self._fallback_provider.transcribe(audio_bytes, file_ext=file_ext, language=language)
            fallback_res.raw_details = {
                "fallback_from": "azure_speech",
                "exception": str(e)
            }
            return fallback_res


def get_speech_provider(provider_type: Optional[str] = None) -> SpeechRecognitionProvider:
    """
    Factory to obtain the configured Speech Recognition Provider.
    Options:
      - 'azure' or 'azure_speech': Azure Cognitive Services Speech SDK
      - 'local_whisper' or 'whisper': Local offline Whisper model
      - 'auto' or None: Uses Azure if AZURE_SPEECH_KEY is set, else Local Whisper.
    """
    mode = (provider_type or os.getenv("SPEECH_PROVIDER", "auto")).lower().strip()

    if mode in ("azure", "azure_speech"):
        return AzureSpeechProvider()
    elif mode in ("local_whisper", "whisper", "local"):
        return LocalWhisperProvider()
    else:
        # Auto mode: if Azure key configured, use AzureSpeechProvider, else LocalWhisperProvider
        if os.getenv("AZURE_SPEECH_KEY"):
            return AzureSpeechProvider()
        return LocalWhisperProvider()
