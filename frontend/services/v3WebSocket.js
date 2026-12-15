/**
 * Stage 3E — Experiment E: Versioned Real-Time V3 WebSocket Client
 * Implements explicit 8-state machine, strict 3C.1.0 envelope validation,
 * monotonic sequencing, duplicate event suppression, reconnect stale purge,
 * and cross-session leak blocking.
 */

import { makeUniqueId, resolveApiBase } from './v3Api.js';
import { mapBackendError } from './v3ErrorMap.js';

export const WS_STATES = Object.freeze([
  'DISCONNECTED',
  'CONNECTING',
  'CONNECTED',
  'PROCESSING',
  'PLAYBACK_QUEUED',
  'PLAYING',
  'CANCELLING',
  'ERROR',
]);

export class V3WebSocketClient {
  constructor(options = {}) {
    this.baseUrl = (options.baseUrl || resolveApiBase()).replace(/^http/i, 'ws');
    this.sessionId = options.sessionId || makeUniqueId('sess_ws');
    this.state = 'DISCONNECTED';
    this.ws = null;
    this.clientSeq = 0;
    this.lastServerSeq = -1;
    this.seenServerEvents = new Set();
    this.onStateChange = options.onStateChange || (() => {});
    this.onEvent = options.onEvent || (() => {});
    this.onError = options.onError || (() => {});
  }

  _setState(next) {
    this.state = next;
    this.onStateChange(next);
  }

  connect(reconnect = false) {
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    this._setState('CONNECTING');
    if (reconnect) {
      this.clientSeq = 0;
      this.lastServerSeq = -1;
      this.seenServerEvents.clear();
    }
    const url = `${this.baseUrl}/v3/ws/realtime?session_id=${encodeURIComponent(this.sessionId)}&reconnect=${reconnect ? 'true' : 'false'}`;
    try {
      this.ws = new WebSocket(url);
      this.ws.onopen = () => {
        this._setState('CONNECTED');
        this.sendEnvelope('session.start', { client: 'signai_web_v3' });
      };
      this.ws.onmessage = (ev) => this._handleIncomingRaw(ev.data);
      this.ws.onerror = () => {
        this._setState('ERROR');
        this.onError(mapBackendError('E18_WEBSOCKET_DISCONNECT', 'WebSocket transport error'));
      };
      this.ws.onclose = () => {
        if (this.state !== 'ERROR') this._setState('DISCONNECTED');
      };
    } catch (err) {
      this._setState('ERROR');
      this.onError(mapBackendError('NETWORK_UNAVAILABLE', err.message));
    }
  }

  sendEnvelope(type, payload = {}, requestId = null) {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      this.onError(mapBackendError('E18_WEBSOCKET_DISCONNECT', 'Cannot send while WebSocket disconnected'));
      return null;
    }
    const ALLOWED_TYPES = new Set([
      'session.start', 'audio.chunk', 'audio.end',
      'translation.started', 'request.cancel', 'session.end',
    ]);
    if (!ALLOWED_TYPES.has(type)) {
      this.onError(mapBackendError('E02_INVALID_UNICODE_OR_PAYLOAD', `Unsupported outgoing WS type: ${type}`));
      return null;
    }

    const evtId = makeUniqueId('evt_c');
    const env = {
      schema_version: '3C.1.0',
      type,
      event_id: evtId,
      session_id: this.sessionId,
      request_id: requestId,
      sequence_number: this.clientSeq++,
      timestamp: new Date().toISOString(),
      payload,
    };
    if (type === 'translation.started' || type === 'audio.end') this._setState('PROCESSING');
    if (type === 'request.cancel') this._setState('CANCELLING');
    this.ws.send(JSON.stringify(env));
    return env;
  }

  sendTextTranslation(text, requestId = makeUniqueId('req_wst')) {
    if (!String(text || '').trim()) {
      this.onError(mapBackendError('E01_EMPTY_TEXT'));
      return null;
    }
    return this.sendEnvelope('translation.started', { text }, requestId);
  }

  cancelActive(requestId) {
    return this.sendEnvelope('request.cancel', { target_request_id: requestId }, requestId);
  }

  closeGracefully() {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.sendEnvelope('session.end', { reason: 'user_disconnect' });
    }
    this._setState('DISCONNECTED');
  }

  /** Exposed for automated validation of server messages, duplicates, sequence gaps, and session isolation */
  validateServerEnvelope(rawData) {
    let msg;
    try {
      msg = typeof rawData === 'string' ? JSON.parse(rawData) : rawData;
    } catch {
      return { ok: false, mappedError: mapBackendError('E02_INVALID_UNICODE_OR_PAYLOAD', 'Malformed JSON from server') };
    }
    if (!msg || typeof msg !== 'object' || !msg.type || !msg.event_id || !msg.session_id || typeof msg.sequence_number !== 'number') {
      return { ok: false, mappedError: mapBackendError('E02_INVALID_UNICODE_OR_PAYLOAD', 'Missing required 3C envelope fields') };
    }
    if (msg.session_id !== this.sessionId) {
      return { ok: false, mappedError: mapBackendError('E03_INVALID_REQUEST_ID', `Cross-session WS packet blocked (${msg.session_id})`) };
    }
    if (this.seenServerEvents.has(msg.event_id)) {
      return { ok: false, mappedError: mapBackendError('E04_DUPLICATE_REQUEST', `Duplicate server event ${msg.event_id} ignored`) };
    }
    if (msg.sequence_number <= this.lastServerSeq) {
      return { ok: false, mappedError: mapBackendError('E09_OUT_OF_ORDER_AUDIO_CHUNK', `Out-of-order server seq ${msg.sequence_number} <= ${this.lastServerSeq}`) };
    }
    this.seenServerEvents.add(msg.event_id);
    if (this.seenServerEvents.size > 1000) {
      this.seenServerEvents = new Set([...this.seenServerEvents].slice(-500));
    }
    this.lastServerSeq = msg.sequence_number;
    return { ok: true, msg };
  }

  _handleIncomingRaw(rawData) {
    const chk = this.validateServerEnvelope(rawData);
    if (!chk.ok) {
      this.onError(chk.mappedError);
      return;
    }
    const { msg } = chk;
    if (msg.type === 'playback.queued') this._setState('PLAYBACK_QUEUED');
    else if (msg.type === 'playback.started') this._setState('PLAYING');
    else if (msg.type === 'playback.completed' || msg.type === 'request.cancelled' || msg.type === 'session.start') this._setState('CONNECTED');
    else if (msg.type === 'session.end') this._setState('DISCONNECTED');
    else if (msg.type === 'error') {
      this._setState('ERROR');
      this.onError(mapBackendError(msg.payload?.error_code || 'E20_INTERNAL_SERVER_ERROR', msg.payload?.message));
    }
    this.onEvent(msg);
  }
}
