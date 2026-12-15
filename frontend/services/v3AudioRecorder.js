/**
 * Stage 3E — Experiment D: Click-Gated Browser Microphone Recorder & Safe Uploader
 * - Requests permission ONLY upon explicit user interaction
 * - Releases MediaStream tracks immediately on stop/error
 * - Validates format & size (<= 5 MB)
 * - Labels ASR clearly as batch completed-utterance Whisper (never fake streaming)
 */

import { mapBackendError } from './v3ErrorMap.js';

export const MAX_UPLOAD_BYTES = 5 * 1024 * 1024;

export class V3AudioRecorder {
  constructor(options = {}) {
    this.onStatusChange = options.onStatusChange || (() => {});
    this.onDuration = options.onDuration || (() => {});
    this.stream = null;
    this.recorder = null;
    this.chunks = [];
    this.recording = false;
    this.uploading = false;
    this.startedAt = 0;
    this._timer = null;
    this.mimeType = 'audio/webm';
  }

  async startRecording() {
    if (this.recording || this.uploading) {
      return { ok: false, mappedError: mapBackendError('E04_DUPLICATE_REQUEST', 'Recording or upload already active') };
    }
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== 'function') {
      return { ok: false, mappedError: mapBackendError('MIC_UNAVAILABLE', 'MediaDevices API unavailable') };
    }

    try {
      this.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (err) {
      const code = (err?.name === 'NotAllowedError' || err?.name === 'PermissionDeniedError')
        ? 'MIC_PERMISSION_DENIED'
        : 'MIC_UNAVAILABLE';
      return { ok: false, mappedError: mapBackendError(code, err?.message || err?.name) };
    }

    try {
      const cands = ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg', ''];
      const chosen = cands.find(m => !m || (typeof MediaRecorder !== 'undefined' && MediaRecorder.isTypeSupported(m))) || '';
      this.mimeType = chosen || 'audio/webm';
      this.chunks = [];
      this.recorder = chosen ? new MediaRecorder(this.stream, { mimeType: chosen }) : new MediaRecorder(this.stream);
      this.recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) this.chunks.push(ev.data);
      };
      this.startedAt = Date.now();
      this.recording = true;
      this.recorder.start(250);
      this.onStatusChange('RECORDING');
      this._timer = setInterval(() => {
        this.onDuration(((Date.now() - this.startedAt) / 1000).toFixed(1));
      }, 200);
      return { ok: true, mimeType: this.mimeType };
    } catch (err) {
      this._releaseStream();
      return { ok: false, mappedError: mapBackendError('MIC_UNAVAILABLE', err?.message || 'MediaRecorder failed') };
    }
  }

  _releaseStream() {
    clearInterval(this._timer);
    this._timer = null;
    this.recording = false;
    if (this.stream) {
      try {
        this.stream.getTracks().forEach(t => t.stop());
      } catch { /* ignore */ }
      this.stream = null;
    }
  }

  async stopRecording() {
    if (!this.recording || !this.recorder) {
      this._releaseStream();
      return { ok: false, mappedError: mapBackendError('E02_INVALID_UNICODE_OR_PAYLOAD', 'No active recording') };
    }
    const durationSec = (Date.now() - this.startedAt) / 1000;
    const stoppedBlob = await new Promise((resolve) => {
      this.recorder.onstop = () => {
        resolve(new Blob(this.chunks, { type: this.mimeType || 'audio/webm' }));
      };
      try {
        this.recorder.stop();
      } catch {
        resolve(new Blob([]));
      }
    });
    this._releaseStream();
    this.onStatusChange('PROCESSING_COMPLETED_AUDIO');

    if (!stoppedBlob || stoppedBlob.size < 44) {
      return { ok: false, mappedError: mapBackendError('E02_INVALID_UNICODE_OR_PAYLOAD', 'Empty recording captured') };
    }
    if (stoppedBlob.size > MAX_UPLOAD_BYTES) {
      return { ok: false, mappedError: mapBackendError('E11_AUDIO_TOO_LARGE', 'Recording exceeds 5 MB upload cap') };
    }
    return { ok: true, blob: stoppedBlob, durationSec: Number(durationSec.toFixed(2)), filename: 'mic_utterance.webm' };
  }
}
