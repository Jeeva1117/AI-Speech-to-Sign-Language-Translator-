/**
 * Stage 3E — Experiments C, D, E, G, H, I: V3 Frontend UI Controller & Wiring
 * Runs alongside untouched SignAIApp (window._signAI), rendering the accessible "V3 Beta" workspace.
 */

import { V3ApiClient } from './v3Api.js';
import { V3AudioRecorder } from './v3AudioRecorder.js';
import { V3AvatarPlaybackAdapter } from './v3AvatarAdapter.js';
import { getLocalDebugLogs, mapBackendError } from './v3ErrorMap.js';
import { V3WebSocketClient } from './v3WebSocket.js';

const $v = (id) => document.getElementById(id);

export class V3WorkspaceController {
  constructor() {
    this.api = new V3ApiClient();
    this.ws = new V3WebSocketClient({
      sessionId: this.api.sessionId,
      onStateChange: (st) => this._updateWsBadge(st),
      onEvent: (ev) => this._handleWsEvent(ev),
      onError: (err) => this._showAlert(err),
    });
    this.mic = new V3AudioRecorder({
      onStatusChange: (st) => this._updateMicStatus(st),
      onDuration: (sec) => {
        const el = $v('v3-mic-dur');
        if (el) el.textContent = `${sec}s`;
      },
    });
    this.avatar = new V3AvatarPlaybackAdapter({
      onQueueUpdate: (q) => this._renderQueueState(q),
      onPlaybackEvent: (ev) => this._handlePlaybackEvt(ev),
      onError: (err) => this._showAlert(err),
    });
    this.activeRequestId = null;
    this._bindDom();
    window._v3Controller = this;
  }

  _bindDom() {
    const navV3 = $v('nav-v3');
    const panel = $v('v3-panel');
    if (navV3 && panel) {
      navV3.addEventListener('click', () => {
        const opening = panel.hidden;
        panel.hidden = !opening;
        navV3.classList.toggle('active', opening);
        if (opening) this._refreshRigAndHealth();
      });
      navV3.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); navV3.click(); }
      });
    }
    $v('v3-close-btn')?.addEventListener('click', () => {
      if (panel) panel.hidden = true;
      $v('nav-v3')?.classList.remove('active');
    });

    const ta = $v('v3-text-input');
    const charCount = $v('v3-char-count');
    ta?.addEventListener('input', () => {
      if (charCount) charCount.textContent = `${ta.value.length} / 2000`;
    });
    ta?.addEventListener('keydown', (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        e.preventDefault();
        this.submitText();
      }
    });

    $v('v3-btn-translate')?.addEventListener('click', () => this.submitText());
    $v('v3-btn-clear')?.addEventListener('click', () => this.clearText());
    $v('v3-btn-cancel')?.addEventListener('click', () => this.cancelActive());
    $v('v3-btn-mic')?.addEventListener('click', () => this.toggleMic());
    $v('v3-btn-ws-toggle')?.addEventListener('click', () => this.toggleWs());

    $v('v3-pb-play')?.addEventListener('click', () => this.avatar.play());
    $v('v3-pb-pause')?.addEventListener('click', () => this.avatar.pause());
    $v('v3-pb-resume')?.addEventListener('click', () => this.avatar.resume());
    $v('v3-pb-stop')?.addEventListener('click', () => this.avatar.stop('user_stop'));
    $v('v3-pb-replay')?.addEventListener('click', () => this.avatar.replay());
  }

  async _refreshRigAndHealth() {
    const h = await this.api.checkHealth();
    const hEl = $v('v3-health-badge');
    if (hEl) {
      hEl.textContent = h.ok ? `V3 API OK (${h.data?.route_prefix || '/v3'})` : 'V3 API Offline';
      hEl.className = `v3-badge ${h.ok ? 'v3-badge-info' : 'v3-badge-err'}`;
    }
    const rig = this.avatar.inspectLoadedTahinRig();
    const rEl = $v('v3-rig-summary');
    if (rEl) {
      rEl.textContent = rig.loaded
        ? `Tahin GLTF: ${rig.bones} joints (${rig.fingerBones} fingers, ${rig.morphTargets} morphs) | Consumer: ${rig.playbackConsumerMode}`
        : `Avatar state: ${rig.mode} (Validated queue boundary active)`;
    }
  }

  async submitText() {
    const ta = $v('v3-text-input');
    const txt = ta?.value || '';
    const mode = $v('v3-mode-select')?.value || 'ISL_GRAMMATICAL';
    this._clearAlert();

    const btn = $v('v3-btn-translate');
    const cBtn = $v('v3-btn-cancel');
    if (btn) { btn.disabled = true; btn.textContent = 'Translating...'; }
    if (cBtn) cBtn.disabled = false;

    const res = await this.api.processText(txt, { translation_mode: mode });
    this.activeRequestId = res.requestId || this.activeRequestId;

    if (btn) { btn.disabled = false; btn.textContent = 'Translate (V3)'; }

    if (!res.ok) {
      this._showAlert(res.mappedError);
      return;
    }
    this._renderTextResponse(res.data);
  }

  clearText() {
    const ta = $v('v3-text-input');
    if (ta) ta.value = '';
    if ($v('v3-char-count')) $v('v3-char-count').textContent = '0 / 2000';
    if ($v('v3-result-card')) $v('v3-result-card').hidden = true;
    this._clearAlert();
  }

  async cancelActive() {
    if (!this.activeRequestId) {
      this._showAlert(mapBackendError('E03_INVALID_REQUEST_ID', 'No active request_id to cancel'));
      return;
    }
    this.avatar.cancelRequest(this.activeRequestId);
    const res = await this.api.cancelRequest(this.activeRequestId, 'user_clicked_cancel');
    if (this.ws.state === 'CONNECTED' || this.ws.state === 'PROCESSING') {
      this.ws.cancelActive(this.activeRequestId);
    }
    if (!res.ok) {
      this._showAlert(res.mappedError);
      return;
    }
    this._showAlert({ title: 'Cancelled', message: `Request ${this.activeRequestId} state: ${res.data.state}`, severity: 'info', isDuplicateNotification: false });
  }

  async toggleMic() {
    const btn = $v('v3-btn-mic');
    if (!this.mic.recording) {
      const start = await this.mic.startRecording();
      if (!start.ok) {
        this._showAlert(start.mappedError);
        return;
      }
      if (btn) { btn.textContent = 'Stop Recording'; btn.setAttribute('aria-pressed', 'true'); }
      return;
    }

    if (btn) { btn.disabled = true; btn.textContent = 'Processing completed audio...'; btn.setAttribute('aria-pressed', 'false'); }
    const stop = await this.mic.stopRecording();
    if (!stop.ok) {
      if (btn) { btn.disabled = false; btn.textContent = 'Record Speech (V3)'; }
      this._showAlert(stop.mappedError);
      return;
    }

    this.mic.uploading = true;
    const up = await this.api.processAudio(stop.blob, { filename: stop.filename });
    this.mic.uploading = false;
    this.activeRequestId = up.requestId || this.activeRequestId;
    if (btn) { btn.disabled = false; btn.textContent = 'Record Speech (V3)'; }
    this._updateMicStatus('IDLE');

    if (!up.ok) {
      this._showAlert(up.mappedError);
      return;
    }
    if ($v('v3-mic-transcript')) {
      $v('v3-mic-transcript').textContent = up.data.raw_transcript || '(Silence / no speech detected)';
    }
    if (up.data.text_pipeline) {
      this._renderTextResponse(up.data.text_pipeline);
    } else if (up.data.warnings?.length) {
      this._showAlert({ title: 'Audio Notice', message: up.data.warnings.join(' '), severity: 'warning', isDuplicateNotification: false });
    }
  }

  toggleWs() {
    if (this.ws.state === 'DISCONNECTED' || this.ws.state === 'ERROR') {
      this.ws.connect(false);
    } else {
      this.ws.closeGracefully();
    }
  }

  _updateWsBadge(st) {
    const b = $v('v3-ws-badge');
    const btn = $v('v3-btn-ws-toggle');
    if (b) b.textContent = `WS: ${st}`;
    if (btn) btn.textContent = (st === 'CONNECTED' || st === 'PROCESSING' || st === 'PLAYING' || st === 'PLAYBACK_QUEUED') ? 'Disconnect WS' : 'Connect V3 WS';
  }

  _updateMicStatus(st) {
    const el = $v('v3-mic-status');
    if (el) el.textContent = st === 'PROCESSING_COMPLETED_AUDIO' ? 'Processing completed audio' : st;
  }

  _handleWsEvent(ev) {
    const log = $v('v3-ws-log');
    if (log) {
      log.textContent = `[#${ev.sequence_number}] ${ev.type} ${ev.request_id ? `(${ev.request_id})` : ''}\n${log.textContent}`.slice(0, 800);
    }
    if (ev.type === 'playback.queued' && ev.payload) {
      this.avatar.enqueueBatch([ev.payload]);
    }
  }

  _handlePlaybackEvt(ev) {
    const nowEl = $v('v3-pb-now');
    if (nowEl) {
      nowEl.textContent = ev.type === 'started'
        ? `${ev.item.gloss} [${ev.item.displayLabel}]`
        : (ev.type === 'neutral_reset' ? 'Neutral Reset Safe State' : 'Idle');
    }
  }

  _renderQueueState(q) {
    const stEl = $v('v3-pb-state');
    if (stEl) stEl.textContent = `Queue: ${q.state} (${q.pendingCount} pending)`;
    const hasItems = q.pendingCount > 0 || Boolean(q.activeItem) || this.avatar.lastBatch.length > 0;
    ['v3-pb-play', 'v3-pb-replay'].forEach((id) => { if ($v(id)) $v(id).disabled = !hasItems; });
    ['v3-pb-pause', 'v3-pb-stop'].forEach((id) => { if ($v(id)) $v(id).disabled = q.state === 'IDLE' || q.state === 'STOPPED'; });
    if ($v('v3-pb-resume')) $v('v3-pb-resume').disabled = q.state !== 'PAUSED';
  }

  _renderTextResponse(data) {
    const card = $v('v3-result-card');
    if (card) card.hidden = false;

    if ($v('v3-out-original')) $v('v3-out-original').textContent = data.original_text;
    if ($v('v3-out-normalized')) $v('v3-out-normalized').textContent = data.normalized_text;
    if ($v('v3-out-status')) $v('v3-out-status').textContent = `${data.translation_status} | Expert Validated: ${data.expert_validated} | ${data.processing_duration_ms} ms`;

    const glossBox = $v('v3-out-glosses');
    if (glossBox) {
      glossBox.innerHTML = '';
      (data.gloss_sequence || []).forEach((g) => {
        const sp = document.createElement('span');
        sp.className = 'v3-gloss-chip';
        sp.textContent = g;
        glossBox.appendChild(sp);
      });
    }

    const cov = data.vocabulary_coverage || {};
    if ($v('v3-out-coverage')) {
      $v('v3-out-coverage').textContent = `Direct INCLUDE: ${cov.direct_include_count || 0}/${cov.total_glosses || 0} | Fingerspelled Words: ${cov.fingerspelled_word_count || 0} | Unsupported: ${cov.unsupported_count || 0}`;
    }

    const provBadge = $v('v3-out-provenance-badge');
    if (provBadge) {
      const hasUnsup = (data.unsupported_tokens || []).length > 0;
      const isFingerspelled = (data.fingerspelling_fallback || []).length > 0;
      provBadge.className = 'v3-badge v3-badge-warn'; // Honest: NEVER green for unreviewed SOV/dataset
      provBadge.textContent = data.expert_validated
        ? 'Expert-validated ISL'
        : `Dataset-derived — Expert review pending${hasUnsup ? ' (+ unsupported tokens)' : (isFingerspelled ? ' (+ fingerspelling fallback)' : '')}`;
    }

    if ($v('v3-out-fallback')) {
      $v('v3-out-fallback').textContent = (data.fingerspelling_fallback || []).length ? data.fingerspelling_fallback.join(', ') : 'None';
    }
    if ($v('v3-out-unsupported')) {
      $v('v3-out-unsupported').textContent = (data.unsupported_tokens || []).length ? data.unsupported_tokens.join(', ') : 'None';
    }
    if ($v('v3-out-warnings')) {
      $v('v3-out-warnings').textContent = (data.warnings || []).join(' | ') || 'None';
    }

    const qRes = this.avatar.enqueueBatch(data.playback_commands || []);
    if ($v('v3-out-playback-summary')) {
      $v('v3-out-playback-summary').textContent = `${qRes.accepted} queued, ${qRes.rejected.length} blocked/unsupported | ${data.avatar_integration_status}`;
    }
  }

  _showAlert(mapped) {
    const box = $v('v3-alert-box');
    if (!box || !mapped || mapped.isDuplicateNotification) return;
    box.hidden = false;
    box.className = `v3-alert v3-alert-${mapped.severity || 'info'}`;
    box.textContent = `${mapped.title}: ${mapped.message}`;
  }

  _clearAlert() {
    const box = $v('v3-alert-box');
    if (box) { box.hidden = true; box.textContent = ''; }
  }

  getDebugLogs() {
    return getLocalDebugLogs();
  }
}

window.addEventListener('DOMContentLoaded', () => {
  new V3WorkspaceController();
});
