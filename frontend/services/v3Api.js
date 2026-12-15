/**
 * Stage 3E — Experiment B: Centralized V3 HTTP API Client
 * Uses Stage 3D strict /v3 endpoints with duplicate prevention, request IDs,
 * session ownership, timeouts, and cooperative cancellation.
 * Zero secrets stored in browser JS; legacy routes remain untouched.
 */

import { mapBackendError } from './v3ErrorMap.js';

export function resolveApiBase() {
  if (typeof window !== 'undefined') {
    if (window.SIGNAI_API_BASE) return String(window.SIGNAI_API_BASE).replace(/\/$/, '');
    if (window.location?.protocol?.startsWith('http') && !['5500', '5173', '3000'].includes(String(window.location.port || ''))) {
      return window.location.origin;
    }
  }
  return 'http://127.0.0.1:8010';
}

export function makeUniqueId(prefix = 'req_v3') {
  const rand = Math.random().toString(36).slice(2, 8);
  return `${prefix}_${Date.now().toString(36)}_${rand}`.slice(0, 60);
}

export class V3ApiClient {
  constructor(options = {}) {
    this.baseUrl = options.baseUrl || resolveApiBase();
    this.sessionId = options.sessionId || makeUniqueId('sess_v3');
    this.timeoutMs = Number(options.timeoutMs) || 12000;
    this.audioTimeoutMs = Number(options.audioTimeoutMs) || 60000;
    this._inFlight = new Map(); // request_id -> AbortController
    this._recentTextSig = '';
    this._recentTextAt = 0;
  }

  _normalizeUrl(path) {
    return `${this.baseUrl}${path.startsWith('/') ? path : '/' + path}`;
  }

  async checkHealth() {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 5000);
    try {
      const res = await fetch(this._normalizeUrl('/v3/health'), { signal: ctrl.signal });
      const data = await res.json().catch(() => ({}));
      return { ok: res.ok, status: res.status, data };
    } catch (err) {
      return { ok: false, status: 0, mappedError: mapBackendError('NETWORK_UNAVAILABLE', err.message) };
    } finally {
      clearTimeout(timer);
    }
  }

  async processText(rawText, options = {}) {
    const textStr = typeof rawText === 'string' ? rawText : '';
    if (!textStr.trim()) {
      return { ok: false, mappedError: mapBackendError('E01_EMPTY_TEXT', 'Client empty text blocked') };
    }
    if (textStr.length > 2000) {
      return { ok: false, mappedError: mapBackendError('E02_INVALID_UNICODE_OR_PAYLOAD', 'Text exceeds 2000 characters') };
    }

    // Prevent rapid duplicate submit within 1200ms
    const sig = `${this.sessionId}:${options.translation_mode || 'ISL_GRAMMATICAL'}:${textStr}`;
    const now = Date.now();
    if (!options.allowDuplicate && sig === this._recentTextSig && (now - this._recentTextAt) < 1200) {
      return { ok: false, mappedError: mapBackendError('E04_DUPLICATE_REQUEST', 'Duplicate text submit prevented client-side') };
    }
    this._recentTextSig = sig;
    this._recentTextAt = now;

    const requestId = options.request_id || makeUniqueId('req_txt');
    const payload = {
      schema_version: '3C.1.0',
      request_id: requestId,
      session_id: this.sessionId,
      text: textStr,
      language: options.language || 'en-IN',
      timestamp: new Date().toISOString(),
      options: {
        target_language: 'ISL',
        translation_mode: options.translation_mode === 'WORD_BY_WORD_DEMO' ? 'WORD_BY_WORD_DEMO' : 'ISL_GRAMMATICAL',
        fingerspell_oov: options.fingerspell_oov !== false,
        preserve_case_for_oov: true,
        max_tokens: Number(options.max_tokens) || 64,
      },
    };

    const ctrl = new AbortController();
    this._inFlight.set(requestId, ctrl);
    const timer = setTimeout(() => ctrl.abort('timeout'), options.timeoutMs || this.timeoutMs);

    try {
      const res = await fetch(this._normalizeUrl('/v3/process-text'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal: ctrl.signal,
      });
      const body = await res.json().catch(() => null);
      if (!res.ok || !body || typeof body !== 'object') {
        const errCode = body?.error_code || (res.status === 403 ? 'E03_INVALID_REQUEST_ID' : 'E20_INTERNAL_SERVER_ERROR');
        return { ok: false, httpStatus: res.status, requestId, mappedError: mapBackendError(errCode, body?.message || `HTTP ${res.status}`) };
      }
      return { ok: true, httpStatus: res.status, requestId, data: body };
    } catch (err) {
      if (err?.name === 'AbortError' || ctrl.signal.aborted) {
        const isTimeout = ctrl.signal.reason === 'timeout';
        return {
          ok: false,
          requestId,
          mappedError: mapBackendError(isTimeout ? 'E06_EXPIRED_REQUEST' : 'E05_CANCELLED_REQUEST', String(ctrl.signal.reason || 'aborted')),
        };
      }
      return { ok: false, requestId, mappedError: mapBackendError('NETWORK_UNAVAILABLE', err?.message || 'fetch failed') };
    } finally {
      clearTimeout(timer);
      this._inFlight.delete(requestId);
    }
  }

  async processAudio(blobOrFile, options = {}) {
    if (!blobOrFile || blobOrFile.size < 44) {
      return { ok: false, mappedError: mapBackendError('E02_INVALID_UNICODE_OR_PAYLOAD', 'Empty audio blob (< 44 bytes)') };
    }
    if (blobOrFile.size > 5 * 1024 * 1024) {
      return { ok: false, mappedError: mapBackendError('E11_AUDIO_TOO_LARGE', 'File exceeds 5 MB safe bound') };
    }

    const requestId = options.request_id || makeUniqueId('req_aud');
    const fd = new FormData();
    const fname = options.filename || blobOrFile.name || 'utterance.webm';
    fd.append('file', blobOrFile, fname);
    fd.append('request_id', requestId);
    fd.append('session_id', this.sessionId);
    fd.append('language', options.language || 'en');

    const ctrl = new AbortController();
    this._inFlight.set(requestId, ctrl);
    const timer = setTimeout(() => ctrl.abort('timeout'), options.timeoutMs || this.audioTimeoutMs);

    try {
      const res = await fetch(this._normalizeUrl('/v3/process-audio'), {
        method: 'POST',
        body: fd,
        signal: ctrl.signal,
      });
      const body = await res.json().catch(() => null);
      if (!res.ok || !body) {
        const errCode = body?.error_code || (res.status === 413 ? 'E11_AUDIO_TOO_LARGE' : res.status === 503 ? 'E13_WHISPER_UNAVAILABLE' : 'E10_UNSUPPORTED_AUDIO_ENCODING');
        return { ok: false, httpStatus: res.status, requestId, mappedError: mapBackendError(errCode, body?.message || `HTTP ${res.status}`) };
      }
      return { ok: true, httpStatus: res.status, requestId, data: body };
    } catch (err) {
      if (err?.name === 'AbortError' || ctrl.signal.aborted) {
        const isTimeout = ctrl.signal.reason === 'timeout';
        return { ok: false, requestId, mappedError: mapBackendError(isTimeout ? 'E06_EXPIRED_REQUEST' : 'E05_CANCELLED_REQUEST', String(ctrl.signal.reason || 'aborted')) };
      }
      return { ok: false, requestId, mappedError: mapBackendError('NETWORK_UNAVAILABLE', err?.message || 'upload failed') };
    } finally {
      clearTimeout(timer);
      this._inFlight.delete(requestId);
    }
  }

  async cancelRequest(requestId, reason = 'user_cancelled') {
    if (!requestId) return { ok: false, mappedError: mapBackendError('E03_INVALID_REQUEST_ID') };
    const ctrl = this._inFlight.get(requestId);
    if (ctrl) ctrl.abort('user_cancelled');

    try {
      const res = await fetch(this._normalizeUrl(`/v3/requests/${encodeURIComponent(requestId)}/cancel`), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ schema_version: '3C.1.0', session_id: this.sessionId, reason }),
      });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) {
        const errCode = res.status === 403 || res.status === 404 ? 'E03_INVALID_REQUEST_ID' : 'E20_INTERNAL_SERVER_ERROR';
        return { ok: false, httpStatus: res.status, mappedError: mapBackendError(errCode, body?.message) };
      }
      return { ok: true, httpStatus: res.status, data: body };
    } catch (err) {
      return { ok: false, mappedError: mapBackendError('NETWORK_UNAVAILABLE', err?.message) };
    }
  }

  async getRequestStatus(requestId, sessionOverride = null) {
    const sid = sessionOverride || this.sessionId;
    try {
      const res = await fetch(this._normalizeUrl(`/v3/requests/${encodeURIComponent(requestId)}?session_id=${encodeURIComponent(sid)}`));
      const body = await res.json().catch(() => ({}));
      if (!res.ok) {
        return { ok: false, httpStatus: res.status, mappedError: mapBackendError(body?.error_code || 'E03_INVALID_REQUEST_ID', body?.message) };
      }
      return { ok: true, httpStatus: res.status, data: body };
    } catch (err) {
      return { ok: false, mappedError: mapBackendError('NETWORK_UNAVAILABLE', err?.message) };
    }
  }
}
