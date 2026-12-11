import os
import io
import wave
import tempfile
import shutil
import subprocess
from pathlib import Path
import numpy as np

_model = None
SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".webm", ".ogg", ".flac", ".aac", ".mp4"}


def _get_temp_dir() -> str:
    d_tmp = Path(r"D:\ISL_Experiments_V2\_tmp")
    if d_tmp.exists():
        return str(d_tmp)
    return tempfile.gettempdir()


def get_ffmpeg_executable() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        cand = imageio_ffmpeg.get_ffmpeg_exe()
        if cand and os.path.exists(cand):
            return cand
    except Exception:
        pass
    return None


def get_audio_support_status() -> dict:
    ffmpeg_exe = get_ffmpeg_executable()
    return {
        "wav_native_python": True,
        "ffmpeg_available": bool(ffmpeg_exe),
        "ffmpeg_path": ffmpeg_exe or "",
        "supported_formats": sorted(SUPPORTED_AUDIO_EXTENSIONS) if ffmpeg_exe else [".wav"],
    }


def convert_audio_bytes_to_16k_wav(audio_bytes: bytes, file_ext: str) -> bytes:
    """Transcode compressed audio (.mp3, .m4a, .webm, .ogg, .flac, etc.) to 16kHz mono PCM WAV."""
    ext = (file_ext or "").lower().strip()
    if ext and not ext.startswith("."):
        ext = f".{ext}"
    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        raise ValueError(
            f"Unsupported audio format '{ext}'. Supported formats: {', '.join(sorted(SUPPORTED_AUDIO_EXTENSIONS))}."
        )

    ffmpeg_exe = get_ffmpeg_executable()
    if not ffmpeg_exe:
        raise RuntimeError(
            f"FFmpeg is not available to decode '{ext}' audio. Please install FFmpeg/imageio-ffmpeg or upload 16kHz PCM .wav."
        )

    tmp_dir = _get_temp_dir()
    with tempfile.NamedTemporaryFile(suffix=ext or ".bin", dir=tmp_dir, delete=False) as src_tmp:
        src_tmp.write(audio_bytes)
        src_path = src_tmp.name
    dst_path = src_path + ".16k.wav"

    try:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            src_path,
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            dst_path,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
        if proc.returncode != 0 or not os.path.exists(dst_path) or os.path.getsize(dst_path) < 44:
            err_msg = (proc.stderr or "").strip() or "FFmpeg failed to decode audio stream"
            raise RuntimeError(f"Could not decode '{ext}' audio: {err_msg}")
        with open(dst_path, "rb") as f:
            return f.read()
    finally:
        for p in (src_path, dst_path):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass


def get_whisper_model():
    global _model
    if _model is None:
        import whisper
        _model = whisper.load_model("base")
    return _model


def _wav_bytes_to_np(audio_bytes: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

        if sampwidth == 2:
            data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 1:
            data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sampwidth == 4:
            data = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sampwidth}")

        if channels > 1:
            data = data.reshape(-1, channels).mean(axis=1)

        if framerate != 16000 and len(data) > 0:
            target_len = int(len(data) * 16000 / framerate)
            data = np.interp(
                np.linspace(0, len(data), target_len, endpoint=False),
                np.arange(len(data)),
                data
            ).astype(np.float32)

        return data


def transcribe_audio_bytes(audio_bytes: bytes, file_ext: str = ".wav") -> dict:
    if not audio_bytes or len(audio_bytes) < 44:
        return {"text": "", "language": "en"}

    ext = (file_ext or ".wav").lower().strip()
    if ext and not ext.startswith("."):
        ext = f".{ext}"

    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        raise ValueError(
            f"Unsupported audio format '{ext}'. Supported formats: {', '.join(sorted(SUPPORTED_AUDIO_EXTENSIONS))}."
        )

    audio_arr = None
    if ext == ".wav":
        try:
            audio_arr = _wav_bytes_to_np(audio_bytes)
        except Exception:
            audio_arr = None

    if audio_arr is None:
        wav_bytes = convert_audio_bytes_to_16k_wav(audio_bytes, ext)
        audio_arr = _wav_bytes_to_np(wav_bytes)

    if len(audio_arr) == 0:
        return {"text": "", "language": "en"}

    model = get_whisper_model()
    import gc
    gc.collect()
    result = model.transcribe(audio_arr, fp16=False)
    text = str(result.get("text", "")).strip() if isinstance(result, dict) else ""
    lang = str(result.get("language", "en")) if isinstance(result, dict) else "en"
    return {"text": text, "language": lang}
