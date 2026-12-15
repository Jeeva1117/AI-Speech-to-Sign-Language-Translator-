/**
 * Stage 3E — Experiment H: Safe Error Catalog Mapping & Local Debug Telemetry
 * Never renders stack traces or internal server exceptions to DOM.
 */

export const ERROR_UI_MAP = {
  E01_EMPTY_TEXT: { title: 'Empty Input', message: 'Please enter an English word or sentence before translating.', severity: 'warning', retryable: true },
  E02_INVALID_UNICODE_OR_PAYLOAD: { title: 'Invalid Input Format', message: 'Input exceeds size limits (max 2,000 chars) or contains invalid characters.', severity: 'warning', retryable: true },
  E03_INVALID_REQUEST_ID: { title: 'Session / Request Mismatch', message: 'Request reference was invalid or belongs to a different session.', severity: 'error', retryable: false },
  E04_DUPLICATE_REQUEST: { title: 'Duplicate Request Ignored', message: 'A matching request is already active or recently suppressed.', severity: 'warning', retryable: false },
  E05_CANCELLED_REQUEST: { title: 'Request Cancelled', message: 'Translation or audio request was cancelled safely.', severity: 'info', retryable: true },
  E06_EXPIRED_REQUEST: { title: 'Request Timed Out', message: 'The request exceeded its processing window. Please retry cleanly.', severity: 'warning', retryable: true },
  E07_MISSING_AUDIO_CHUNK: { title: 'Audio Stream Gap', message: 'Audio stream lost a packet chunk; please re-record.', severity: 'error', retryable: true },
  E08_DUPLICATE_AUDIO_CHUNK: { title: 'Duplicate Audio Chunk', message: 'Duplicate audio packet ignored safely.', severity: 'warning', retryable: false },
  E09_OUT_OF_ORDER_AUDIO_CHUNK: { title: 'Out-of-Order Event', message: 'Message sequence order mismatch detected safely.', severity: 'warning', retryable: false },
  E10_UNSUPPORTED_AUDIO_ENCODING: { title: 'Unsupported Audio Format', message: 'Please use valid WAV, MP3, M4A, WebM, OGG, or FLAC audio.', severity: 'error', retryable: true },
  E11_AUDIO_TOO_LARGE: { title: 'Audio Too Large', message: 'Audio file exceeds the 5 MB / 15-second safe laptop limit.', severity: 'error', retryable: true },
  E12_AUDIO_TIMEOUT: { title: 'Audio Timed Out', message: 'Recording stream idle timeout expired.', severity: 'warning', retryable: true },
  E13_WHISPER_UNAVAILABLE: { title: 'Offline Speech Model Unavailable', message: 'Offline Whisper ASR service is unavailable right now. You can use text input instead.', severity: 'error', retryable: false },
  E14_TRANSLATION_FAILURE: { title: 'Translation Unavailable', message: 'Unable to plan ISL gloss sequence for this request.', severity: 'error', retryable: true },
  E15_UNKNOWN_GLOSS: { title: 'Unsupported Vocabulary', message: 'One or more words have no direct ISL dictionary match.', severity: 'warning', retryable: false },
  E16_MISSING_MOTION: { title: 'Motion Unavailable', message: 'Avatar animation data is unavailable for this sign.', severity: 'warning', retryable: false },
  E17_INVALID_PLAYBACK_COMMAND: { title: 'Invalid Playback Command', message: 'Rejected malformed or unvalidated avatar playback instruction.', severity: 'error', retryable: false },
  E18_WEBSOCKET_DISCONNECT: { title: 'Real-Time Connection Lost', message: 'WebSocket disconnected. Reconnect to resume real-time messaging.', severity: 'warning', retryable: true },
  E19_QUEUE_FULL: { title: 'Playback Queue Full', message: 'Too many queued signs (max 32). Stop or wait for playback to finish.', severity: 'warning', retryable: true },
  E20_INTERNAL_SERVER_ERROR: { title: 'Server Processing Error', message: 'Backend encountered an unexpected error. Please retry later.', severity: 'error', retryable: true },
  MIC_PERMISSION_DENIED: { title: 'Microphone Permission Denied', message: 'Microphone access was denied by browser settings. Use text or file upload instead.', severity: 'error', retryable: false },
  MIC_UNAVAILABLE: { title: 'No Microphone Found', message: 'No audio capture device was detected on this system.', severity: 'error', retryable: false },
  NETWORK_UNAVAILABLE: { title: 'Server Unavailable', message: 'Cannot reach backend V3 API. Check whether the local server is running.', severity: 'error', retryable: true },
  PLAYBACK_REJECTED: { title: 'Unsafe Playback Blocked', message: 'Avatar blocked an invalid, stale, or NaN joint command safely.', severity: 'error', retryable: false },
};

const _localDebugLog = [];
let _lastShownKey = '';
let _lastShownAt = 0;

export function mapBackendError(errCodeOrHttp, fallbackDetail = '') {
  const code = String(errCodeOrHttp || 'E20_INTERNAL_SERVER_ERROR');
  const spec = ERROR_UI_MAP[code] || ERROR_UI_MAP.E20_INTERNAL_SERVER_ERROR;

  if (_localDebugLog.length >= 100) _localDebugLog.shift();
  _localDebugLog.push({
    ts: new Date().toISOString(),
    code,
    detail: String(fallbackDetail || '').slice(0, 180),
  });

  const nowMs = Date.now();
  const dedupKey = `${code}:${spec.title}`;
  const isDuplicateToast = (dedupKey === _lastShownKey) && (nowMs - _lastShownAt < 1800);
  if (!isDuplicateToast) {
    _lastShownKey = dedupKey;
    _lastShownAt = nowMs;
  }

  return {
    code,
    title: spec.title,
    message: spec.message,
    severity: spec.severity,
    retryable: spec.retryable,
    isDuplicateNotification: isDuplicateToast,
  };
}

export function getLocalDebugLogs() {
  return [..._localDebugLog];
}
