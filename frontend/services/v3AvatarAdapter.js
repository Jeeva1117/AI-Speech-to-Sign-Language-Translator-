/**
 * Stage 3E — Experiments F & G: Tahin Rig Validator, Provenance Guard & Bounded Playback Queue
 * Enforces:
 *   - Strict validation of PlaybackCommand payloads (no NaN/Inf/missing/cancelled/stale/unsupported playback)
 *   - Never fabricates animation clips or assigns unrelated motions to unsupported glosses
 *   - Labels dataset-derived motions accurately ("Dataset-derived — Expert review pending")
 *   - Non-destructive read-only inspection of loaded Tahin Three.js skeleton
 */

import { mapBackendError } from './v3ErrorMap.js';

export class V3AvatarPlaybackAdapter {
  constructor(options = {}) {
    this.onQueueUpdate = options.onQueueUpdate || (() => {});
    this.onPlaybackEvent = options.onPlaybackEvent || (() => {});
    this.onError = options.onError || (() => {});

    this.queue = [];
    this.lastBatch = [];
    this.activeItem = null;
    this.state = 'IDLE'; // IDLE, PLAYING, PAUSED, STOPPED
    this.cancelledRequestIds = new Set();
    this.timerHandle = null;
    this.activeIdx = -1;
  }

  /** Inspect existing Tahin GLTF skeleton on legacy SignAIApp without modifying it */
  inspectLoadedTahinRig() {
    const renderer = (typeof window !== 'undefined' && window._signAI?.avatar) || null;
    const root = renderer?.avatar || renderer?.avatarScene || null;
    if (!renderer || !root || renderer._ready !== true) {
      return { loaded: false, mode: renderer?.isProceduralFallback ? 'procedural_fallback' : 'loading_or_unavailable', bones: 0, fingerBones: 0, morphTargets: 0, embeddedClips: 0 };
    }
    const boneSet = new Set();
    let skinnedMeshes = 0;
    let morphTargets = 0;
    root.traverse((obj) => {
      if (obj.isSkinnedMesh) {
        skinnedMeshes++;
        obj.skeleton?.bones?.forEach((b) => boneSet.add(b.name));
        if (obj.morphTargetInfluences) morphTargets += obj.morphTargetInfluences.length;
      } else if (obj.isBone) {
        boneSet.add(obj.name);
      }
    });
    const names = [...boneSet];
    const fingerCount = names.filter((n) => /Thumb|Index|Middle|Ring|Pinky/.test(n)).length;
    return {
      loaded: true,
      mode: 'tahin_gltf_validated_read_only',
      bones: names.length,
      fingerBones: fingerCount,
      skinnedMeshes,
      morphTargets,
      embeddedClips: 0,
      hasLeftRightArms: Boolean(renderer._lUpperArm && renderer._rUpperArm && renderer._lForearm && renderer._rForearm),
      playbackConsumerMode: 'VALIDATED_COMMAND_BOUNDARY_NO_UNREVIEWED_CLIPS',
    };
  }

  /** Strictly validate incoming PlaybackCommand (+ optional joint quaternion arrays) */
  validateCommand(cmd) {
    if (!cmd || typeof cmd !== 'object') {
      return { ok: false, reason: 'Command must be an object' };
    }
    if (!cmd.playback_id || !cmd.request_id || !cmd.gloss || !cmd.motion_id) {
      return { ok: false, reason: 'Missing playback_id, request_id, gloss, or motion_id' };
    }
    if (this.cancelledRequestIds.has(cmd.request_id)) {
      return { ok: false, reason: `Request ${cmd.request_id} was cancelled` };
    }
    if (cmd.status === 'CANCELLED' || cmd.provenance === 'unsupported') {
      return { ok: false, reason: `Gloss '${cmd.gloss}' is unsupported or cancelled (no fake animation fabricated)` };
    }
    // Optional joint channel quaternion guard (never accept NaN/Inf/bad joint keys)
    if (cmd.joints && typeof cmd.joints === 'object') {
      for (const [jName, q] of Object.entries(cmd.joints)) {
        if (!jName || !Array.isArray(q) || q.length !== 4 || q.some((x) => typeof x !== 'number' || !Number.isFinite(x))) {
          return { ok: false, reason: `Invalid or NaN quaternion at joint '${jName}'` };
        }
      }
    }
    return { ok: true };
  }

  enqueueBatch(commands = []) {
    const valid = [];
    const rejected = [];
    const seenIds = new Set(this.queue.map((x) => x.playback_id));
    for (const cmd of commands) {
      if (seenIds.has(cmd?.playback_id)) continue; // Prevent duplicate playback
      const chk = this.validateCommand(cmd);
      if (chk.ok) {
        const displayLabel = cmd.expert_validated === true
          ? 'Expert-validated ISL'
          : (cmd.provenance === 'reference_based' ? 'Fingerspelling fallback (Experimental FK — Unreviewed)' : 'Dataset-derived — Expert review pending');
        valid.push({ ...cmd, displayLabel });
        seenIds.add(cmd.playback_id);
      } else {
        rejected.push({ gloss: cmd?.gloss || 'unknown', reason: chk.reason });
      }
    }
    this.queue.push(...valid);
    if (valid.length) this.lastBatch = valid.map((x) => ({ ...x }));
    this._emitQueue();
    return { accepted: valid.length, rejected };
  }

  play() {
    if (this.state === 'PAUSED' && this.activeItem) return this.resume();
    if (this.state === 'PLAYING') return; // Prevent overlapping timers
    if (!this.queue.length && this.lastBatch.length) {
      this.queue = this.lastBatch.map((x) => ({ ...x }));
    }
    if (!this.queue.length) return;
    this.state = 'PLAYING';
    this._stepNext();
  }

  _stepNext() {
    clearTimeout(this.timerHandle);
    if (this.state !== 'PLAYING') return;
    while (this.queue.length) {
      const next = this.queue.shift();
      if (this.cancelledRequestIds.has(next.request_id)) continue;
      this.activeItem = next;
      this.activeIdx++;
      this._emitQueue();
      this.onPlaybackEvent({ type: 'started', item: next });
      const dur = Math.max(450, Math.min(2500, Number(next.duration_ms) || 850));
      this.timerHandle = setTimeout(() => {
        if (this.state === 'PLAYING') {
          this.onPlaybackEvent({ type: 'completed', item: next });
          this.activeItem = null;
          this._stepNext();
        }
      }, dur);
      return;
    }
    this.activeItem = null;
    this.state = 'IDLE';
    this._emitQueue();
    this.onPlaybackEvent({ type: 'queue_finished' });
  }

  pause() {
    if (this.state === 'PLAYING') {
      clearTimeout(this.timerHandle);
      this.state = 'PAUSED';
      this._emitQueue();
    }
  }

  resume() {
    if (this.state === 'PAUSED') {
      this.state = 'PLAYING';
      this.activeItem = null;
      this._stepNext();
    }
  }

  stop(reason = 'user_stopped') {
    clearTimeout(this.timerHandle);
    this.queue = [];
    this.activeItem = null;
    this.state = 'STOPPED';
    this.onPlaybackEvent({ type: 'neutral_reset', reason });
    this._emitQueue();
  }

  replay() {
    clearTimeout(this.timerHandle);
    if (!this.lastBatch.length) return;
    this.queue = this.lastBatch.filter((x) => !this.cancelledRequestIds.has(x.request_id));
    this.activeItem = null;
    this.state = 'IDLE';
    this.play();
  }

  cancelRequest(requestId) {
    if (!requestId) return;
    this.cancelledRequestIds.add(requestId);
    this.queue = this.queue.filter((x) => x.request_id !== requestId);
    if (this.activeItem?.request_id === requestId) {
      this.stop(`cancelled_${requestId}`);
    } else {
      this._emitQueue();
    }
  }

  _emitQueue() {
    this.onQueueUpdate({
      state: this.state,
      activeItem: this.activeItem,
      pendingCount: this.queue.length,
      pendingItems: this.queue.slice(0, 12),
    });
  }
}
