/**
 * SignAI v3 – Real-Time Speech-to-Sign Language Avatar
 * =====================================================
 *
 * Fixed version:
 *  - Avatar placeholder correctly hidden after load/build
 *  - Token case-insensitive matching (T5 outputs uppercase)
 *  - WebSocket auto-reconnect with cleaner status reporting
 *  - Robust procedural avatar fallback
 *  - No silent failures in avatar/animation pipeline
 */

import * as THREE from 'three';
import { GLTFLoader }    from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

/* ════════════════════════════════════════════════════════════
   CONFIG
════════════════════════════════════════════════════════════ */
const _DEFAULT_ORIGIN = (typeof window !== 'undefined' && window.location &&
  window.location.protocol.startsWith('http') &&
  !['5500', '5173', '3000'].includes(String(window.location.port || '')))
  ? window.location.origin
  : 'http://127.0.0.1:8000';
const _API_BASE = (typeof window !== 'undefined' && window.SIGNAI_API_BASE) || _DEFAULT_ORIGIN;
const _WS_BASE  = _API_BASE.replace(/^http/i, 'ws');

const CFG = {
  API_BASE:             _API_BASE,
  WS_URL:               `${_WS_BASE}/ws/realtime`,
  AVATAR_PATH:          '/assets/tahin_avatar/scene.gltf',
  FALLBACK_AVATAR_PATH: '/assets/avatar.glb',
  ANIM_BASE:            '/assets/animations/',
  DEFAULT_ANIM:         'default.glb',
  SIGN_DURATION:        2200,
  CROSSFADE:            0.3,
  SILENCE_MS:           1200,
  PRELOAD_AHEAD:        2,
};

/* ════════════════════════════════════════════════════════════
   UTILITY
════════════════════════════════════════════════════════════ */
const $ = id => document.getElementById(id);
function showToast(msg, type = 'info', ms = 3000) {
  const t = $('toast');
  if (!t) return;
  t.textContent = msg;
  t.className = `toast show ${type}`;
  clearTimeout(t._t);
  t._t = setTimeout(() => t.classList.remove('show'), ms);
}
function now() { return performance.now(); }
function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }
const smooth = t => Math.max(0, Math.min(1, t)) ** 2 * (3 - 2 * Math.max(0, Math.min(1, t)));

/**
 * Authoritative frontend provenance display resolver.
 * Prioritizes explicit provenance fields over legacy status values and never
 * labels dataset-derived or BANZSL-reference signs as expert-validated ISL.
 */
function resolveSignProvenanceDisplay(token, opts = {}) {
  const tok = String(token || '').toLowerCase();
  const isFS = tok.startsWith('fs:');
  const prov = opts.provenance || null;
  const srcLang = opts.sourceLanguage || (isFS ? 'BANZSL_REFERENCE' : null);
  const expertVal = opts.expertValidated === true;
  const reviewRec = opts.reviewRecord || null;
  const hasGenuineReview = Boolean(
    reviewRec && (reviewRec.reviewer_id || reviewRec.review_id || reviewRec.verified_review_ref)
  );
  const legacy = opts.legacyStatus || null;
  const lang = String(opts.targetLanguage || 'ISL').toUpperCase();

  if (prov === 'EXPERT_REVIEWED') {
    if (expertVal && hasGenuineReview) {
      return {
        label: 'Expert Reviewed',
        tooltip: 'Reviewed and approved by a qualified ISL expert.',
        badgeClass: 'prov-expert-reviewed',
        icon: '✓ ',
      };
    }
    return {
      label: 'Dataset-derived · Unreviewed',
      tooltip: 'INCLUDE dataset-derived sign; not validated by a qualified ISL expert.',
      badgeClass: 'prov-dataset-unreviewed',
      icon: '',
    };
  }

  if (prov === 'FINGERSPELLING_REFERENCE_ONLY' || srcLang === 'BANZSL_REFERENCE' || legacy === 'verified_isl_fingerspell' || legacy === 'fingerspell') {
    return {
      label: 'BANZSL Reference · Experimental',
      tooltip: 'Experimental two-handed fingerspelling reference based on BANZSL; not verified as ISL.',
      badgeClass: 'prov-banzsl-ref',
      icon: '🔤 ',
    };
  }

  if (prov === 'AMBIGUOUS' || legacy === 'ambiguous') {
    return {
      label: 'Ambiguous · Review Required',
      tooltip: 'Ambiguous term; context is insufficient and no verified ISL sign is selected.',
      badgeClass: 'prov-ambiguous',
      icon: '⚠️ ',
    };
  }

  if (prov === 'UNSUPPORTED' || legacy === 'unsupported') {
    return {
      label: 'Unsupported · No Verified Sign',
      tooltip: 'No verified ISL sign available in the current vocabulary.',
      badgeClass: 'prov-unsupported',
      icon: '⚠️ ',
    };
  }

  if (prov === 'ISL_BRIDGECONN_SOURCE_BACKED' || legacy === 'bridgeconn_isl_unreviewed') {
    return {
      label: 'BridgeConn · Unreviewed',
      tooltip: 'BridgeConn ISL (CC BY-SA 4.0) dataset-derived sign; not validated by a qualified ISL expert.',
      badgeClass: 'prov-dataset-unreviewed',
      icon: '',
    };
  }

  if (prov === 'ISL_SOURCE_BACKED' || legacy === 'verified_isl_include') {
    if (expertVal && hasGenuineReview) {
      return {
        label: 'Expert Reviewed',
        tooltip: 'Reviewed and approved by a qualified ISL expert.',
        badgeClass: 'prov-expert-reviewed',
        icon: '✓ ',
      };
    }
    return {
      label: 'Dataset-derived · Unreviewed',
      tooltip: 'INCLUDE dataset-derived sign; not validated by a qualified ISL expert.',
      badgeClass: 'prov-dataset-unreviewed',
      icon: '',
    };
  }

  if (lang === 'ASL' && legacy === 'verified_wlasl') {
    return {
      label: 'Verified WLASL Sign',
      tooltip: 'Verified WLASL Sign',
      badgeClass: 'verified_wlasl',
      icon: '✓ ',
    };
  }

  return {
    label: 'Provenance Unknown',
    tooltip: 'Provenance metadata is missing or unverified; cannot be treated as a verified ISL sign.',
    badgeClass: 'prov-unknown',
    icon: '',
  };
}
if (typeof window !== 'undefined') window.resolveSignProvenanceDisplay = resolveSignProvenanceDisplay;

/* ════════════════════════════════════════════════════════════
   PARTICLE BACKGROUND
════════════════════════════════════════════════════════════ */
class ParticleSystem {
  constructor(id) {
    this.cvs = $(id);
    if (!this.cvs) return;
    this.ctx = this.cvs.getContext('2d');
    this.pts = [];
    this._resize(); this._init(); this._loop();
    window.addEventListener('resize', () => this._resize());
  }
  _resize() { this.w = this.cvs.width = window.innerWidth; this.h = this.cvs.height = window.innerHeight; }
  _init() {
    for (let i = 0; i < 80; i++)
      this.pts.push({
        x: Math.random() * this.w, y: Math.random() * this.h,
        r: Math.random() * 1.6 + 0.3,
        dx: (Math.random() - .5) * .35, dy: (Math.random() - .5) * .35,
        a: Math.random() * .45 + .1
      });
  }
  _loop() {
    const { ctx, w, h } = this;
    ctx.clearRect(0, 0, w, h);
    for (const p of this.pts) {
      ctx.beginPath(); ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(99,179,237,${p.a})`; ctx.fill();
      p.x += p.dx; p.y += p.dy;
      if (p.x < 0 || p.x > w) p.dx *= -1;
      if (p.y < 0 || p.y > h) p.dy *= -1;
    }
    requestAnimationFrame(() => this._loop());
  }
}

/* ════════════════════════════════════════════════════════════
   ASL PROCEDURAL SIGN KINEMATICS DICTIONARY
   Authentic poses based on ASL linguistics (Lifeprint/Stokoe)
   Indices: [lUZ, rUZ, lFX, rFX, lHX, rHX, lUX, rUX, spX, spY]
════════════════════════════════════════════════════════════ */
const ASL_SIGNS = {
  // HELLO / HI: Right hand at temple, sweeps outward in salute
  hello: { attack: [0.25, -0.25, -0.1, -2.1, 0.0, 0.4, 0.0, -1.0, 0.0, 0.04], repeats: 1 },
  bye:   { attack: [0.25, -0.3, -0.1, -1.8, 0.0, 0.5, 0.0, -0.9, 0.0, 0.04], repeats: 2 },
  // ME / I: Right index finger points to center of chest
  me:    { attack: [0.2, -0.2, -0.1, -1.9, 0.0, 0.4, 0.0, -0.5, 0.02, -0.05], repeats: 1 },
  i:     { attack: [0.2, -0.2, -0.1, -1.9, 0.0, 0.4, 0.0, -0.5, 0.02, -0.05], repeats: 1 },
  my:    { attack: [0.2, -0.2, -0.1, -1.8, 0.0, 0.3, 0.0, -0.5, 0.02, -0.05], repeats: 1 },
  // YOU / YOUR: Right arm points forward towards viewer
  you:   { attack: [0.2, -0.25, -0.1, -0.5, 0.0, 0.3, 0.0, -0.85, 0.02, 0.0], repeats: 1 },
  your:  { attack: [0.2, -0.25, -0.1, -0.6, 0.0, 0.2, 0.0, -0.8, 0.02, 0.0], repeats: 1 },
  // GO: Both arms point forward and flick outward
  go:    { attack: [0.35, -0.35, -0.8, -0.8, 0.3, -0.3, -0.7, -0.7, 0.05, 0.0], repeats: 2 },
  come:  { attack: [0.3, -0.3, -1.4, -1.4, 0.4, -0.4, -0.5, -0.5, 0.03, 0.0], repeats: 2 },
  // SCHOOL: Both hands at chest, right hand claps down onto left palm
  school:{ attack: [0.4, -0.4, -1.6, -1.8, 0.2, -0.2, -0.7, -0.6, 0.04, 0.0], repeats: 2 },
  // EAT / FOOD: Right hand fingers brought to mouth
  eat:   { attack: [0.2, -0.2, -0.1, -2.3, 0.0, 0.5, 0.0, -0.9, -0.04, 0.0], repeats: 2 },
  food:  { attack: [0.2, -0.2, -0.1, -2.3, 0.0, 0.5, 0.0, -0.9, -0.04, 0.0], repeats: 2 },
  // DRINK / WATER: Right hand tilts cup to mouth
  drink: { attack: [0.2, -0.2, -0.1, -2.2, 0.0, 0.6, 0.0, -0.85, -0.03, 0.0], repeats: 2 },
  water: { attack: [0.2, -0.2, -0.1, -2.2, 0.0, 0.5, 0.0, -0.8, -0.02, 0.0], repeats: 2 },
  // WANT: Hands extended forward, palms up, pulling in to body
  want:  { attack: [0.4, -0.4, -0.8, -0.8, 0.3, -0.3, -0.8, -0.8, 0.05, 0.0], repeats: 1 },
  need:  { attack: [0.2, -0.25, -0.1, -1.5, 0.0, 0.5, 0.0, -0.6, 0.02, 0.0], repeats: 2 },
  // HELP: Left flat palm up, right fist placed on top and lifted
  help:  { attack: [0.35, -0.35, -1.6, -1.7, 0.2, -0.2, -0.6, -0.6, 0.03, 0.0], repeats: 2 },
  // THANK YOU / THANKS: Hand starts at chin and moves forward
  thankyou: { attack: [0.2, -0.2, -0.1, -2.2, 0.0, 0.4, 0.0, -0.8, 0.0, 0.0], repeats: 1 },
  thanks:   { attack: [0.2, -0.2, -0.1, -2.2, 0.0, 0.4, 0.0, -0.8, 0.0, 0.0], repeats: 1 },
  // PLEASE / SORRY: Circular rub on chest
  please: { attack: [0.25, -0.25, -0.1, -1.8, 0.0, 0.3, 0.0, -0.5, 0.02, 0.0], repeats: 2 },
  sorry:  { attack: [0.25, -0.25, -0.1, -1.8, 0.0, 0.3, 0.0, -0.5, 0.02, 0.0], repeats: 2 },
  // EMOTIONS
  happy: { attack: [0.35, -0.35, -1.7, -1.7, 0.3, -0.3, -0.5, -0.5, 0.03, 0.0], repeats: 2 },
  sad:   { attack: [0.3, -0.3, -1.5, -1.5, 0.2, -0.2, -0.4, -0.4, -0.06, 0.0], repeats: 1 },
  love:  { attack: [0.3, -0.3, -1.9, -1.9, 0.3, -0.3, -0.6, -0.6, 0.04, 0.0], repeats: 1 },
  like:  { attack: [0.2, -0.25, -0.1, -1.6, 0.0, 0.3, 0.0, -0.6, 0.02, 0.0], repeats: 1 },
  // AFFIRMATION & NEGATION
  yes:   { attack: [0.25, -0.25, -0.1, -1.5, 0.0, 0.5, 0.0, -0.6, 0.02, 0.0], repeats: 2 },
  no:    { attack: [0.25, -0.25, -0.1, -1.4, 0.0, 0.3, 0.0, -0.7, 0.02, 0.0], repeats: 2 },
  not:   { attack: [0.25, -0.25, -0.1, -2.0, 0.0, 0.4, 0.0, -0.7, 0.0, 0.0], repeats: 1 },
  // QUESTIONS
  what:  { attack: [0.5, -0.5, -1.2, -1.2, 0.4, -0.4, -0.6, -0.6, 0.04, 0.0], repeats: 2 },
  where: { attack: [0.3, -0.25, -0.1, -1.5, 0.0, 0.4, 0.0, -0.7, 0.03, 0.0], repeats: 2 },
  hospital: { attack: [0.35, -0.2, -0.8, -1.8, 0.1, 0.3, -0.4, -0.6, 0.02, 0.0], repeats: 2 },
  doctor:   { attack: [0.3, -0.3, -1.6, -1.7, 0.1, -0.1, -0.5, -0.5, 0.02, 0.0], repeats: 2 },
  work:     { attack: [0.35, -0.35, -1.6, -1.6, 0.2, -0.2, -0.6, -0.6, 0.03, 0.0], repeats: 2 },
  learn:    { attack: [0.35, -0.25, -1.5, -1.9, 0.2, 0.4, -0.5, -0.9, 0.03, 0.0], repeats: 2 },
  study:    { attack: [0.35, -0.25, -1.5, -1.8, 0.2, 0.3, -0.5, -0.8, 0.03, 0.0], repeats: 2 },
  time:     { attack: [0.3, -0.3, -1.5, -1.6, 0.1, -0.1, -0.5, -0.5, 0.02, 0.0], repeats: 2 },
  good:     { attack: [0.25, -0.3, -0.2, -1.9, 0.0, 0.3, 0.0, -0.7, 0.02, 0.0], repeats: 1 },
  morning:  { attack: [0.3, -0.35, -1.3, -1.5, 0.2, -0.2, -0.5, -0.6, 0.03, 0.0], repeats: 1 },
  coffee:   { attack: [0.35, -0.35, -1.7, -1.7, 0.2, -0.2, -0.6, -0.6, 0.03, 0.0], repeats: 2 },
  tea:      { attack: [0.35, -0.3, -1.6, -1.8, 0.2, 0.1, -0.5, -0.6, 0.02, 0.0], repeats: 2 },
};

/* ════════════════════════════════════════════════════════════
   SIGNING SPACE CONSTRAINT & KINEMATIC SOLVER
   Enforces front-facing ASL volume: Hands never cross behind back
════════════════════════════════════════════════════════════ */
class SigningSpaceConstraint {
  constructor() {
    this.bounds = {
      xMin: -0.50, xMax: 0.50, // Shoulder span + safety margin
      yMin:  0.85, yMax: 1.85, // Waist to crown of head
      zMin:  0.10, zMax: 0.75  // Visibly in front of chest (Z >= +0.10)
    };
  }

  /**
   * Validate and enforce front-facing signing space constraints.
   * Clamps and inverts any angles that would swing arms behind torso.
   */
  validateAngles(side, angles, weight = 1.0) {
    let { ux, uy, uz, fx, fy, fz } = angles;

    if (side === 'right') {
      // Right upper arm:
      // Negative Z rotates arm forward into front signing volume (+Z world).
      // If uz > 0, it is swinging BEHIND the back! Clamp/invert so it stays forward.
      if (uz > 0.0) uz = -Math.abs(uz);
      uz = THREE.MathUtils.clamp(uz, -1.35, 0.0);
      ux = THREE.MathUtils.clamp(ux, 0.10, 1.45);

      // Right forearm:
      // FZ negative bends elbow inward towards center of chest.
      if (fz > 0.05) fz = -Math.abs(fz);
      fz = THREE.MathUtils.clamp(fz, -1.25, 0.05);
      fx = THREE.MathUtils.clamp(fx, -0.85, 0.25);
    } else {
      // Left upper arm:
      // Positive Z rotates arm forward into front signing volume (+Z world).
      // If uz < 0, it is swinging BEHIND the back! Clamp/invert so it stays forward.
      if (uz < 0.0) uz = Math.abs(uz);
      uz = THREE.MathUtils.clamp(uz, 0.0, 1.35);
      ux = THREE.MathUtils.clamp(ux, 0.10, 1.45);

      // Left forearm:
      // FZ positive bends elbow inward towards center of chest.
      if (fz < -0.05) fz = Math.abs(fz);
      fz = THREE.MathUtils.clamp(fz, -0.05, 1.25);
      fx = THREE.MathUtils.clamp(fx, -0.85, 0.25);
    }

    return { ux, uy: uy || 0, uz, fx, fy: fy || 0, fz };
  }
}

/* ════════════════════════════════════════════════════════════
   STAGE 3A / 3B ANALYTIC TWO-BONE IK SOLVER FOR TAHIN RIG
   Law-of-Cosines Shoulder->Elbow->Wrist solver with pole
   continuity, elbow flexion bounds [4°, 148°], torso
   clearance guard, and parent-relative quaternion SLERP.
════════════════════════════════════════════════════════════ */
class TahinAnalyticTwoBoneIK {
  constructor(avatarRoot, bonesMap) {
    this.root = avatarRoot;
    this.bones = bonesMap; // { lClav, lArm, lFore, lHand, rClav, rArm, rFore, rHand }
    this.prevPolePlane = { left: null, right: null };
    this.lastDiagnostics = { left: null, right: null };
    this.limits = {
      elbowFlexMinDeg: 4.0,
      elbowFlexMaxDeg: 148.0,
      reachMarginM: 0.015,
      torsoCenter: new THREE.Vector3(0.0, 1.286351, 0.019602),
      torsoRadiusM: 0.14,
    };
    this.chains = {};
    this._initChains();
  }

  _initChains() {
    this.root.updateMatrixWorld(true);
    const sides = [
      ['left', this.bones.lClav, this.bones.lArm, this.bones.lFore, this.bones.lHand, new THREE.Vector3(0.25, -0.55, -0.80)],
      ['right', this.bones.rClav, this.bones.rArm, this.bones.rFore, this.bones.rHand, new THREE.Vector3(-0.25, -0.55, -0.80)],
    ];
    for (const [side, clav, arm, fore, hand, defPole] of sides) {
      if (!arm || !fore || !hand) continue;
      const pArm = new THREE.Vector3(); arm.getWorldPosition(pArm);
      const pFore = new THREE.Vector3(); fore.getWorldPosition(pFore);
      const pHand = new THREE.Vector3(); hand.getWorldPosition(pHand);

      const qArmWorld = new THREE.Quaternion(); arm.getWorldQuaternion(qArmWorld);
      const qForeWorld = new THREE.Quaternion(); fore.getWorldQuaternion(qForeWorld);
      const qParentWorld = new THREE.Quaternion();
      if (arm.parent) arm.parent.getWorldQuaternion(qParentWorld);

      const L1 = pArm.distanceTo(pFore);
      const L2 = pFore.distanceTo(pHand);
      const d1Rest = pFore.clone().sub(pArm).normalize();
      const vArmToForeLocal = pFore.clone().sub(pArm).applyQuaternion(qArmWorld.clone().invert());
      const vForeToHandLocal = pHand.clone().sub(pFore).applyQuaternion(qForeWorld.clone().invert());

      this.chains[side] = {
        clav, arm, fore, hand,
        L1, L2,
        shoulderBindWorld: pArm.clone(),
        qParentBindWorld: qParentWorld.clone(),
        qArmBindWorld: qArmWorld.clone(),
        qArmBindLocal: arm.quaternion.clone(),
        qForeBindLocal: fore.quaternion.clone(),
        qHandBindLocal: hand.quaternion.clone(),
        d1RestWorld: d1Rest,
        restPerpWorld: new THREE.Vector3(0.0, -0.5, -0.866),
        vArmToForeLocal,
        vForeToHandLocal,
        defaultPole: defPole.clone().normalize(),
      };
    }
  }

  _triadAlign(dRest, pRest, dTgt, pTgt) {
    const uRest = dRest.clone().normalize();
    let nRest = pRest.clone().addScaledVector(uRest, -pRest.dot(uRest));
    if (nRest.lengthSq() < 1e-8) nRest.set(0, 0, -1);
    nRest.normalize();
    const bRest = new THREE.Vector3().crossVectors(uRest, nRest).normalize();

    const uTgt = dTgt.clone().normalize();
    let nTgt = pTgt.clone().addScaledVector(uTgt, -pTgt.dot(uTgt));
    if (nTgt.lengthSq() < 1e-8) nTgt.set(0, 0, -1);
    nTgt.normalize();
    const bTgt = new THREE.Vector3().crossVectors(uTgt, nTgt).normalize();

    const mRest = new THREE.Matrix4().makeBasis(uRest, nRest, bRest);
    const mTgt = new THREE.Matrix4().makeBasis(uTgt, nTgt, bTgt);
    const mRot = new THREE.Matrix4().multiplyMatrices(mTgt, mRest.transpose());
    return new THREE.Quaternion().setFromRotationMatrix(mRot).normalize();
  }

  _stabilizePole(side, armAxis) {
    const ch = this.chains[side];
    const cand = ch.defaultPole.clone();
    let perp = cand.clone().addScaledVector(armAxis, -cand.dot(armAxis));
    if (perp.lengthSq() < 1e-6 && this.prevPolePlane[side]) {
      const prev = this.prevPolePlane[side];
      perp = prev.clone().addScaledVector(armAxis, -prev.dot(armAxis));
    }
    if (perp.lengthSq() < 1e-6) {
      const alt = new THREE.Vector3(side === 'left' ? 1.0 : -1.0, -1.0, 0.0);
      perp = alt.clone().addScaledVector(armAxis, -alt.dot(armAxis));
    }
    perp.normalize();
    this.prevPolePlane[side] = perp.clone();
    return perp;
  }

  solve(side, targetWristWorld) {
    const ch = this.chains[side];
    if (!ch) return null;

    const pS = new THREE.Vector3();
    ch.arm.getWorldPosition(pS);
    const qParentW = new THREE.Quaternion();
    if (ch.arm.parent) ch.arm.parent.getWorldQuaternion(qParentW);
    else qParentW.copy(ch.qParentBindWorld);

    const L1 = ch.L1;
    const L2 = ch.L2;
    const minReach = Math.abs(L1 - L2) + this.limits.reachMarginM;
    const maxReach = (L1 + L2) - this.limits.reachMarginM;

    const toTgt = targetWristWorld.clone().sub(pS);
    let D = toTgt.length();
    const armAxis = D > 1e-4 ? toTgt.clone().divideScalar(D) : new THREE.Vector3(side === 'left' ? 0.05 : -0.05, -0.95, 0.30).normalize();

    const minIntRad = THREE.MathUtils.degToRad(Math.max(5.0, 180.0 - this.limits.elbowFlexMaxDeg));
    const maxIntRad = THREE.MathUtils.degToRad(Math.min(176.0, 180.0 - this.limits.elbowFlexMinDeg));
    const dMinAnat = Math.sqrt(Math.max(1e-8, L1 * L1 + L2 * L2 - 2.0 * L1 * L2 * Math.cos(minIntRad)));
    const dMaxAnat = Math.sqrt(Math.max(1e-8, L1 * L1 + L2 * L2 - 2.0 * L1 * L2 * Math.cos(maxIntRad)));

    const dLo = Math.max(minReach, dMinAnat);
    const dHi = Math.min(maxReach, dMaxAnat);
    const dClamped = THREE.MathUtils.clamp(D, dLo, dHi);
    const clamped = Math.abs(dClamped - D) > 1e-5;
    D = dClamped;

    let clampedTarget = pS.clone().addScaledVector(armAxis, D);
    const a = (L1 * L1 - L2 * L2 + D * D) / (2.0 * D);
    const h = Math.sqrt(Math.max(0.0, L1 * L1 - a * a));
    const perp = this._stabilizePole(side, armAxis);
    let pE = pS.clone().addScaledVector(armAxis, a).addScaledVector(perp, h);

    // Torso clearance guard (prevents elbows clipping through chest or behind torso)
    const vec = pE.clone().sub(this.limits.torsoCenter);
    const horiz = new THREE.Vector3(vec.x, vec.y * 0.35, vec.z);
    const distC = horiz.length();
    let torsoPushed = false;
    if (distC < this.limits.torsoRadiusM) {
      const nDir = distC > 1e-5 ? horiz.clone().divideScalar(distC) : new THREE.Vector3(side === 'left' ? 1.0 : -1.0, 0.0, -1.0).normalize();
      pE.addScaledVector(nDir, this.limits.torsoRadiusM - distC + 0.01);
      const eDir = pE.clone().sub(pS).normalize();
      pE = pS.clone().addScaledVector(eDir, L1);
      const wDir = clampedTarget.clone().sub(pE).normalize();
      clampedTarget = pE.clone().addScaledVector(wDir, L2);
      torsoPushed = true;
    }

    const u1 = pE.clone().sub(pS).normalize();
    const u2 = clampedTarget.clone().sub(pE).normalize();

    const qAlign1 = this._triadAlign(ch.d1RestWorld, ch.restPerpWorld, u1, perp);
    const qArmWorldTgt = qAlign1.clone().multiply(ch.qArmBindWorld).normalize();
    const qArmLocal = qParentW.clone().invert().multiply(qArmWorldTgt).normalize();

    const qArmWorldActual = qParentW.clone().multiply(qArmLocal).normalize();
    const qForeWorldBefore = qArmWorldActual.clone().multiply(ch.qForeBindLocal).normalize();
    const d2Curr = ch.vForeToHandLocal.clone().applyQuaternion(qForeWorldBefore).normalize();
    const qDelta2 = new THREE.Quaternion().setFromUnitVectors(d2Curr, u2);
    const qForeWorldTgt = qDelta2.multiply(qForeWorldBefore).normalize();
    const qForeLocal = qArmWorldActual.clone().invert().multiply(qForeWorldTgt).normalize();

    // FK residual verification
    const pElbowFK = pS.clone().add(ch.vArmToForeLocal.clone().applyQuaternion(qArmWorldActual));
    const qForeWorldActual = qArmWorldActual.clone().multiply(qForeLocal).normalize();
    const pWristFK = pElbowFK.clone().add(ch.vForeToHandLocal.clone().applyQuaternion(qForeWorldActual));
    const wristErrMm = pWristFK.distanceTo(clampedTarget) * 1000.0;

    const wristToTorsoVec = pWristFK.clone().sub(this.limits.torsoCenter);
    const wristToTorsoDistM = Math.hypot(wristToTorsoVec.x, wristToTorsoVec.z);
    const torsoClipped = wristToTorsoDistM < 0.13 && pWristFK.z < 0.14;
    const handsVisibleFront = pWristFK.z >= 0.05 && pElbowFK.z >= 0.01;

    this.lastDiagnostics[side] = {
      wristErrMm: +wristErrMm.toFixed(4),
      elbowWorldZ: +pElbowFK.z.toFixed(4),
      wristWorldPos: [+pWristFK.x.toFixed(4), +pWristFK.y.toFixed(4), +pWristFK.z.toFixed(4)],
      wristToTorsoDistM: +wristToTorsoDistM.toFixed(4),
      torsoClipped,
      handsVisibleFront,
      clamped,
      torsoPushed,
      quatNormOk: Math.abs(qArmLocal.length() - 1.0) < 1e-4 && Math.abs(qForeLocal.length() - 1.0) < 1e-4,
    };

    return { qArmLocal, qForeLocal, qParentW, qForeWorldActual, pElbowFK, pWristFK };
  }
}

/**
 * Reusable anatomical hand-pose & wrist SLERP controller for Tahin's 40 finger joints.
 */
class TahinHandPoseController {
  constructor() {
    this._tmpEuler = new THREE.Euler(0, 0, 0, 'XYZ');
    this._tmpQuat = new THREE.Quaternion();
    this.limits = {
      flexMin: -0.05,
      flexMax: 1.55,
      spreadMax: 0.30,
      thumbAbdMax: 0.80,
      thumbOppMax: 0.65,
    };
  }

  applyWristSlerp(handBone, pitch, yaw, roll, alpha = 0.45) {
    if (!handBone) return;
    this._tmpEuler.set(
      THREE.MathUtils.clamp(pitch || 0, -0.85, 0.85),
      THREE.MathUtils.clamp(yaw || 0, -0.75, 0.75),
      THREE.MathUtils.clamp(roll || 0, -0.85, 0.85),
      'XYZ'
    );
    this._tmpQuat.setFromEuler(this._tmpEuler);
    handBone.quaternion.slerp(this._tmpQuat, alpha);
  }

  /**
   * Apply world-space palm/finger orientation compensated for the actual forearm world rotation.
   * Tahin hand bone convention: +Y_local = finger_dir, +Z_local = palm_normal, +X_local = Y x Z.
   */
  applyWorldCompensatedWrist(handBone, qHandBindLocal, qForeWorldNow, dir0, dir1, palm0, palm1, frac, poseMix, alpha = 0.55, wristState = null, deterministic = true) {
    if (!handBone || !qForeWorldNow || !Array.isArray(dir0) || !Array.isArray(palm0)) return false;
    const d1 = Array.isArray(dir1) ? dir1 : dir0;
    const p1 = Array.isArray(palm1) ? palm1 : palm0;
    const yAxis = new THREE.Vector3(
      dir0[0] * (1 - frac) + d1[0] * frac,
      dir0[1] * (1 - frac) + d1[1] * frac,
      dir0[2] * (1 - frac) + d1[2] * frac
    );
    if (!Number.isFinite(yAxis.lengthSq()) || yAxis.lengthSq() < 1e-8) return false;
    yAxis.normalize();

    const pVec = new THREE.Vector3(
      palm0[0] * (1 - frac) + p1[0] * frac,
      palm0[1] * (1 - frac) + p1[1] * frac,
      palm0[2] * (1 - frac) + p1[2] * frac
    );
    let zAxis = pVec.clone().addScaledVector(yAxis, -pVec.dot(yAxis));
    if (!Number.isFinite(zAxis.lengthSq()) || zAxis.lengthSq() < 1e-8) return false;
    zAxis.normalize();

    const mix = THREE.MathUtils.clamp(poseMix ?? 1.0, 0, 1);
    const buildBlended = (zVec) => {
      const xVec = new THREE.Vector3().crossVectors(yAxis, zVec).normalize();
      const basisMat = new THREE.Matrix4().makeBasis(xVec, yAxis, zVec);
      const qWorld = new THREE.Quaternion().setFromRotationMatrix(basisMat).normalize();
      const qLocal = qForeWorldNow.clone().invert().multiply(qWorld).normalize();
      return qHandBindLocal ? qHandBindLocal.clone().slerp(qLocal, mix) : qLocal;
    };

    let qBlended = buildBlended(zAxis);
    // Guard against 1-frame MediaPipe palm_normal cross-product sign flips (>100 deg)
    // across signing frames using previous frame target (never neutral bind pose).
    const refQuat = wristState?.prevTarget || null;
    if (refQuat) {
      const angDirect = refQuat.angleTo(qBlended);
      if (angDirect > 1.75) {
        const qFlipped = buildBlended(zAxis.clone().negate());
        if (refQuat.angleTo(qFlipped) < angDirect * 0.55) {
          qBlended = qFlipped;
        }
      }
    }
    if (wristState) wristState.prevTarget = qBlended.clone();
    if (deterministic) {
      handBone.quaternion.copy(qBlended);
    } else {
      handBone.quaternion.slerp(qBlended, alpha);
    }
    return true;
  }

  _getRelaxedDeltaQuat(digit, bIdx, side) {
    if (digit === 'thumb') {
      const rx = bIdx === 0 ? 0.06 : (bIdx === 1 ? 0.10 : (bIdx === 2 ? 0.08 : 0));
      return new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, 0, 0, 'XYZ'));
    }
    const rx = bIdx === 0 ? 0.12 : (bIdx === 1 ? 0.24 : (bIdx === 2 ? 0.16 : 0));
    return new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, 0, 0, 'XYZ'));
  }

  applyRelaxedPose(fingerMap, alpha = 0.35, side = 'left') {
    if (!fingerMap) return;
    for (const [digit, bones] of Object.entries(fingerMap)) {
      if (!bones) continue;
      bones.forEach((b, bIdx) => {
        const qBase = b.userData?.bindQuat || new THREE.Quaternion();
        const qDelta = this._getRelaxedDeltaQuat(digit, bIdx, side);
        const qTarget = qBase.clone().multiply(qDelta);
        b.quaternion.slerp(qTarget, alpha);
      });
    }
  }

  applyHandPose(side, fingerMap, fin0, fin1, det0, det1, frac, poseMix, deterministic = true) {
    if (!fingerMap) return;
    const lerpVal = (a, b) => (a || 0) * (1 - frac) + (b || 0) * frac;
    const clamp = THREE.MathUtils.clamp;
    const mix = clamp(poseMix ?? 1.0, 0, 1);
    const thumbAbd = clamp(lerpVal(det0?.thumb_abduction, det1?.thumb_abduction) * mix, 0, this.limits.thumbAbdMax);
    const thumbOpp = clamp(lerpVal(det0?.thumb_opposition, det1?.thumb_opposition) * mix, 0, this.limits.thumbOppMax);
    const fingerSpread = clamp(lerpVal(det0?.finger_spread, det1?.finger_spread) * mix, -this.limits.spreadMax, this.limits.spreadMax);
    const signMul = side === 'right' ? -1 : 1;
    const spreadBase = { index: 0.14, middle: 0.0, ring: -0.10, pinky: -0.20 };

    for (const [digit, bones] of Object.entries(fingerMap)) {
      if (!bones || bones.length === 0) continue;
      const avgCurl = lerpVal(fin0?.[digit], fin1?.[digit]) * mix;
      const mcpCurl = det0?.mcp_curls?.[digit] !== undefined
        ? lerpVal(det0.mcp_curls[digit], det1?.mcp_curls[digit]) * mix
        : avgCurl * 0.65;
      const pipCurl = det0?.pip_curls?.[digit] !== undefined
        ? lerpVal(det0.pip_curls[digit], det1?.pip_curls[digit]) * mix
        : avgCurl;
      const dSpread = det0?.spreads?.[digit] !== undefined
        ? clamp(lerpVal(det0.spreads[digit], det1?.spreads[digit]) * mix, -this.limits.spreadMax, this.limits.spreadMax)
        : fingerSpread * (spreadBase[digit] || 0);

      bones.forEach((b, bIdx) => {
        const rawX = bIdx === 0 ? mcpCurl * 0.65 : (bIdx <= 2 ? pipCurl : pipCurl * 0.6);
        const targetX = clamp(rawX, this.limits.flexMin, this.limits.flexMax);
        let targetY = 0;
        let targetZ = 0;
        if (digit === 'thumb' && bIdx === 0) {
          targetZ = signMul * thumbAbd;
          targetY = signMul * (thumbOpp || mcpCurl * 0.35);
        } else if (bIdx === 0 && digit !== 'thumb') {
          targetZ = signMul * dSpread;
        }
        const qBase = b.userData?.bindQuat || new THREE.Quaternion();
        const qRelaxed = this._getRelaxedDeltaQuat(digit, bIdx, side);
        this._tmpEuler.set(targetX, targetY, targetZ, 'XYZ');
        const qSignDelta = this._tmpQuat.clone().setFromEuler(this._tmpEuler);
        const qDelta = qRelaxed.slerp(qSignDelta, mix);
        const qTarget = qBase.clone().multiply(qDelta);
        if (deterministic) {
          b.quaternion.copy(qTarget);
        } else {
          // Motion-dependent SLERP only during cross-sign coarticulation blend-in
          const angDelta = b.quaternion.angleTo(qTarget);
          const dynAlpha = 0.42 + 0.26 * clamp((angDelta - 0.15) / 0.65, 0, 1);
          b.quaternion.slerp(qTarget, dynAlpha);
        }
      });
    }
  }
}

/* ════════════════════════════════════════════════════════════
   AVATAR RENDERER
════════════════════════════════════════════════════════════ */
class AvatarRenderer {
  constructor(canvasId) {
    this.cvs    = $(canvasId);
    this.mixer  = null;
    this.avatar = null;
    this.clock  = new THREE.Clock();
    this._ready = false;
    this._clips = {};
    this._landmarkCache = {};
    this._currentAction = null;
    this._crossfadeMs   = CFG.CROSSFADE;
    this._proceduralActive = false;

    // Front-facing signing space constraint solver + Stage 3A/3B Analytic 2-Bone IK + Stage 4D Hand Controller
    this._signingSpace = new SigningSpaceConstraint();
    this._analyticIK = null;
    this._handController = new TahinHandPoseController();

    // Procedural bone refs
    this._lUpperArm = null; this._rUpperArm = null;
    this._lForearm  = null; this._rForearm  = null;
    this._lHand     = null; this._rHand     = null;
    this.headGroup  = null; this.spine      = null;

    // Cancellation token – increment to instantly kill any in-flight rAF loop
    this._animToken = 0;
    // Expression animation token – increments to cancel any in-flight expression
    this._exprToken = 0;
    // Base avatar yaw orientation
    this._baseRotY  = 0;

    // Debug helpers
    this._debugActive = false;
    this._skeletonHelper = null;
    this._signingSpaceBox = null;

    this._initScene();
    this._initLights();
    this._initControls();
    this._loader = new GLTFLoader();
    this._loadAvatar();
    this._animate();


    // Attach ResizeObserver to canvas parent to prevent stretching/growing during voice input
    const wrapper = this.cvs.parentElement;
    if (wrapper && window.ResizeObserver) {
      this._ro = new ResizeObserver(() => this._onResize());
      this._ro.observe(wrapper);
    }
    window.addEventListener('resize', () => this._onResize());
  }

  _initScene() {
    const wrapper = this.cvs.parentElement;
    const w = wrapper ? wrapper.clientWidth : (this.cvs.clientWidth || 600);
    const h = wrapper ? wrapper.clientHeight : (this.cvs.clientHeight || 450);
    this.renderer = new THREE.WebGLRenderer({ canvas: this.cvs, antialias: true, alpha: true });
    this.renderer.setSize(w, h, false);
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type    = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping       = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.3;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0xeff4fa);
    this.scene.fog = new THREE.FogExp2(0xeff4fa, 0.015);

    const floorGeo = new THREE.PlaneGeometry(12, 12);
    const floorMat = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.92, metalness: 0.02 });
    const floor    = new THREE.Mesh(floorGeo, floorMat);
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    this.scene.add(floor);

    this.camera = new THREE.PerspectiveCamera(36, w / h, 0.05, 50);
    this.camera.position.set(0, 1.25, 2.75);
    const initDist = (w / h) < 0.95 ? 2.45 : 1.98;
    this.camera.position.set(0, 1.18, initDist);
  }

  _initLights() {
    this.scene.add(new THREE.AmbientLight(0xfff4e0, 0.55));
    const key = new THREE.SpotLight(0xfff6d9, 3.8, 12, 0.45, 0.4);
    key.position.set(1.8, 4.5, 3.0);
    key.target.position.set(0, 1.1, 0);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.bias = -0.001;
    this.scene.add(key); this.scene.add(key.target);
    const fill = new THREE.DirectionalLight(0x89b4e8, 1.2);
    fill.position.set(-2.5, 3.5, 1.5);
    this.scene.add(fill);
    const rim = new THREE.DirectionalLight(0x6ec6ff, 1.5);
    rim.position.set(0, 2.0, -3.5);
    this.scene.add(rim);
    const hair = new THREE.PointLight(0xffe8cc, 1.2, 4.5);
    hair.position.set(0, 3.2, -1.0);
    this.scene.add(hair);
    const bounce = new THREE.PointLight(0xff9966, 0.4, 3);
    bounce.position.set(0, 0.1, 0.6);
    this.scene.add(bounce);
    this.scene.add(new THREE.HemisphereLight(0xf8fafc, 0xcbd5e1, 0.65));
  }

  _initControls() {
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enabled        = false;
    this.controls.enableRotate   = false;
    this.controls.enableZoom     = false;
    this.controls.enablePan      = false;
    this.controls.enableDamping  = false;
    this.controls.target.set(0, 1.15, 0);
    this.controls.target.set(0, 1.13, 0);
    this.controls.update();
  }


  _loadAvatar(overrideUrl = null) {
    const localUrl = overrideUrl || `${CFG.API_BASE}${CFG.AVATAR_PATH}`;
    console.log('[SignAI] Loading 3D avatar from:', localUrl);
    this._loader.load(
      localUrl,
      gltf => {
        try {
          // Check if GLTF has animation clips or a rigged humanoid skeleton
          const hasSkeleton = (() => {
            let found = false;
            gltf.scene.traverse(n => {
              if ((n.isSkinnedMesh && n.skeleton?.bones?.length > 10) || n.isBone) {
                found = true;
              }
            });
            return found;
          })();

          if ((gltf.animations && gltf.animations.length > 0) || hasSkeleton) {
            console.log('[SignAI] Rigged 3D avatar loaded successfully');
            this._onGLTFLoaded(gltf);
            showToast('Tahin 3D Avatar Ready! ✨', 'success');
          } else {
            console.log('[SignAI] Avatar has no skeleton or clips. Activating procedural avatar.');
            this._buildProceduralAvatar();
            showToast('SignAI 3D Avatar Ready ✨', 'success');
          }
        } catch (err) {
          console.error('[SignAI] Error setting up avatar:', err);
          this._buildProceduralAvatar();
        }
      },
      xhr => {
        if (xhr.lengthComputable) {
          const pct = Math.round((xhr.loaded / xhr.total) * 100);
          console.log(`[SignAI] Avatar load progress: ${pct}%`);
        }
      },
      err => {
        console.warn(`[SignAI] Failed loading avatar from ${localUrl}:`, err.message || err);
        if (!overrideUrl && CFG.FALLBACK_AVATAR_PATH) {
          console.log('[SignAI] Trying fallback avatar:', CFG.FALLBACK_AVATAR_PATH);
          this._loadAvatar(`${CFG.API_BASE}${CFG.FALLBACK_AVATAR_PATH}`);
        } else {
          this._buildProceduralAvatar();
        }
      }
    );
  }

  _onGLTFLoaded(gltf) {
    try {
      const root = gltf.scene;

      // Auto-scale to ~1.75m
      const box  = new THREE.Box3().setFromObject(root);
      const size = box.getSize(new THREE.Vector3());
      const s    = 1.75 / Math.max(size.y, 0.001);
      root.scale.setScalar(s);

      // Place feet on floor
      const boxS = new THREE.Box3().setFromObject(root);
      root.position.y -= boxS.min.y;

      // Center horizontally
      const c = new THREE.Box3().setFromObject(root).getCenter(new THREE.Vector3());
      root.position.x -= c.x;
      root.position.z -= c.z;

      root.traverse(n => {
        if (n.isMesh) {
          n.castShadow    = true;
          n.receiveShadow = true;
          if (n.material) {
            n.material.envMapIntensity = 1.0;
            n.material.roughness = Math.max(n.material.roughness || 0.4, 0.35);
            if (n.material.map) n.material.map.anisotropy = 8;
          }
        }
      });

      this.scene.add(root);
      this.avatar = root;
      this.mixer = new THREE.AnimationMixer(root);

      if (gltf.animations?.length) {
        gltf.animations.forEach(clip => {
          this._clips[clip.name.toLowerCase()] = clip;
        });
        console.log('[SignAI] GLB embedded clips:', Object.keys(this._clips));
        const idle = this._clips['idle'] || Object.values(this._clips)[0];
        if (idle) {
          const a = this.mixer.clipAction(idle);
          a.setLoop(THREE.LoopRepeat).play();
          this._currentAction = a;
        }
      } else {
        console.log('[SignAI] Humanoid skeleton loaded without clips – using ASL skeletal kinematics');
      }

      // Map skeleton bones so procedural signs drive the avatar
      this._mapSkeletonBones(root);

      if (this._isRiggedGLB) {
        // Natural relaxed human standing posture (arms beside torso with clearance, slight elbow bend, inward palms)
        this._bindPose.lUX = 1.42;
        this._bindPose.rUX = 1.42;
        this._bindPose.lUZ = 0.05;
        this._bindPose.rUZ = -0.05;
        this._bindPose.lUY = -0.05;
        this._bindPose.rUY = 0.05;
        this._bindPose.lFX = 0.02;
        this._bindPose.rFX = 0.02;
        this._bindPose.lFY = 0.0;
        this._bindPose.rFY = 0.0;
        this._bindPose.lFZ = 0.22;
        this._bindPose.rFZ = -0.22;
        this._bindPose.lHX = 0.0;
        this._bindPose.rHX = 0.0;
        this._bindPose.lHY = 0.0;
        this._bindPose.rHY = 0.0;
        this._bindPose.lHZ = -0.08;
        this._bindPose.rHZ = 0.08;
        this.resetPose(true);
      }


      this._ready = true;
      this._hidePlaceholder();
    } catch (err) {
      console.error('[SignAI] _onGLTFLoaded error:', err);
      this._buildProceduralAvatar();
    }
  }

  /**
   * Scan the loaded GLB/GLTF for humanoid skeleton bones and bind them to
   * procedural kinematics. Works with ReadyPlayerMe, Sketchfab, Mixamo, VRM.
   */
  _mapSkeletonBones(root) {
    const boneSet = new Set();
    root.traverse(n => {
      if (n.isSkinnedMesh && n.skeleton?.bones) {
        n.skeleton.bones.forEach(b => boneSet.add(b));
      }
      if (n.isBone) boneSet.add(n);
    });

    this._lUpperArm = null; this._rUpperArm = null;
    this._lForearm  = null; this._rForearm  = null;
    this._lForearmTwist = null; this._rForearmTwist = null;
    this._lClavicle = null; this._rClavicle = null;
    this._lHand     = null; this._rHand     = null;
    this.spine      = null; this.headGroup  = null;
    this._neck      = null;
    this._lEye      = null; this._rEye      = null;

    const bones = [...boneSet];
    console.log('[SignAI] Skeleton scan – total bones found:', bones.length);

    // Name-pattern matching (case-insensitive, strips separators)
    const nm = s => s.toLowerCase().replace(/[\s_.\-]/g, '');

    for (const bone of bones) {
      const n = nm(bone.name);

      // Clavicle / shoulder collar
      if (!this._lClavicle && (n.includes('leftshoulder') || n.includes('leftclavicle'))) {
        this._lClavicle = bone;
        console.log('[SignAI] 🦴 L.Clavicle →', bone.name);
      }
      if (!this._rClavicle && (n.includes('rightshoulder') || n.includes('rightclavicle'))) {
        this._rClavicle = bone;
        console.log('[SignAI] 🦴 R.Clavicle →', bone.name);
      }

      // Left upper arm: LeftArm_013, LeftUpperArm, mixamorig:LeftArm
      if (!this._lUpperArm &&
          ((n.includes('leftarm') || n.includes('leftupperarm') || n === 'larm' || n.includes('l_upperarm')) &&
           !n.includes('forearm') && !n.includes('lower') && !n.includes('shoulder'))) {
        this._lUpperArm = bone;
        console.log('[SignAI] 🦾 L.UpperArm →', bone.name);
      }
      // Right upper arm
      if (!this._rUpperArm &&
          ((n.includes('rightarm') || n.includes('rightupperarm') || n === 'rarm' || n.includes('r_upperarm')) &&
           !n.includes('forearm') && !n.includes('lower') && !n.includes('shoulder'))) {
        this._rUpperArm = bone;
        console.log('[SignAI] 🦾 R.UpperArm →', bone.name);
      }
      // Left forearm + twist bone
      if (!this._lForearm &&
          (n.includes('leftforearm') || n.includes('lforearm') || n.includes('leftlowerarm') || n.includes('leftelbow')) &&
          !n.endsWith('1015') && !n.endsWith('2016')) {
        this._lForearm = bone;
        console.log('[SignAI] 💪 L.Forearm →', bone.name);
      }
      if (!this._lForearmTwist && (n.includes('leftforearm1') || n.endsWith('leftforearm1015'))) {
        this._lForearmTwist = bone;
      }
      // Right forearm + twist bone
      if (!this._rForearm &&
          (n.includes('rightforearm') || n.includes('rforearm') || n.includes('rightlowerarm') || n.includes('rightelbow')) &&
          !n.endsWith('1041') && !n.endsWith('2042')) {
        this._rForearm = bone;
        console.log('[SignAI] 💪 R.Forearm →', bone.name);
      }
      if (!this._rForearmTwist && (n.includes('rightforearm1') || n.endsWith('rightforearm1041'))) {
        this._rForearmTwist = bone;
      }
      // Left hand / wrist
      if (!this._lHand &&
          (n.includes('lefthand') || n.includes('leftwrist') || n === 'lhand') &&
          !n.includes('thumb') && !n.includes('index') && !n.includes('middle') && !n.includes('ring') && !n.includes('pinky')) {
        this._lHand = bone;
        console.log('[SignAI] ✋ L.Hand →', bone.name);
      }
      // Right hand / wrist
      if (!this._rHand &&
          (n.includes('righthand') || n.includes('rightwrist') || n === 'rhand') &&
          !n.includes('thumb') && !n.includes('index') && !n.includes('middle') && !n.includes('ring') && !n.includes('pinky')) {
        this._rHand = bone;
        console.log('[SignAI] 🤚 R.Hand →', bone.name);
      }
      // Spine / chest / hips
      if (!this.spine && (n.includes('spine') || n.includes('chest') || n.includes('torso'))) {
        this.spine = bone;
        console.log('[SignAI] 🫀 Spine →', bone.name);
      }
      // Neck
      if (!this._neck && n.includes('neck') && !n.includes('neck1') && !n.includes('neck2')) {
        this._neck = bone;
      }
      // Head
      if (!this.headGroup && (n.includes('head') || n.includes('headjnt') || n.includes('bip001head')) &&
          !n.includes('top') && !n.includes('end')) {
        this.headGroup = bone;
        console.log('[SignAI] 👤 Head →', bone.name);
      }
      // Eyes for subtle non-manual gaze alignment
      if (!this._lEye && n.includes('lefteye')) this._lEye = bone;
      if (!this._rEye && n.includes('righteye')) this._rEye = bone;
    }

    // Finger mapping for detailed 5-digit sign articulation
    this._fingers = {
      left: { thumb: [], index: [], middle: [], ring: [], pinky: [] },
      right: { thumb: [], index: [], middle: [], ring: [], pinky: [] }
    };

    // Helper: Explicit, reliable determination of left/right hand side
    // Never classify a bone based solely on single-character prefix (e.g. 'r' matching 'ring')
    const detectBoneSide = (bone) => {
      const checkName = (str) => {
        if (!str || typeof str !== 'string') return null;
        const raw = str.toLowerCase();

        // Explicit Left indicators:
        // 1. Full word 'left' (e.g. 'lefthand', 'leftarm', 'leftring')
        const hasLeftWord = raw.includes('left');
        // 2. Explicit prefix with separator: 'l_', 'l.', 'l-', 'mixamorig:left'
        const hasLeftPrefix = /^l[_\.\-:]/.test(raw) || /^mixamorig:?left/i.test(str);
        // 3. Explicit suffix with separator: '_l', '.l', '-l', ':l'
        const hasLeftSuffix = /[_\.\-:]l$/.test(raw);
        // 4. Word-boundary or delimited token: '_l_', '.l.', '-l-'
        const hasLeftDelim = /[_\.\-:]l[_\.\-:]/.test(raw);

        // Explicit Right indicators (do NOT match bare startsWith('r') which catches 'ring'!):
        // 1. Full word 'right' (e.g. 'righthand', 'rightarm', 'rightring')
        const hasRightWord = raw.includes('right');
        // 2. Explicit prefix with separator: 'r_', 'r.', 'r-', 'mixamorig:right'
        const hasRightPrefix = /^r[_\.\-:]/.test(raw) || /^mixamorig:?right/i.test(str);
        // 3. Explicit suffix with separator: '_r', '.r', '-r', ':r'
        const hasRightSuffix = /[_\.\-:]r$/.test(raw);
        // 4. Word-boundary or delimited token: '_r_', '.r.', '-r-'
        const hasRightDelim = /[_\.\-:]r[_\.\-:]/.test(raw);

        const isLeft = hasLeftWord || hasLeftPrefix || hasLeftSuffix || hasLeftDelim;
        const isRight = hasRightWord || hasRightPrefix || hasRightSuffix || hasRightDelim;

        if (isLeft && !isRight) return 'left';
        if (isRight && !isLeft) return 'right';
        return null;
      };

      // 1. Test direct bone name
      let side = checkName(bone.name);
      if (side) return side;

      // 2. Fall back to parent/ancestor hierarchy if the bone has a neutral name (e.g. 'Ring1')
      let curr = bone.parent;
      while (curr && (curr.isBone || curr.type === 'Bone')) {
        side = checkName(curr.name);
        if (side) return side;
        curr = curr.parent;
      }
      return null;
    };

    // Helper: Identify finger digit type
    const detectDigit = (boneName) => {
      const n = nm(boneName);
      if (n.includes('thumb')) return 'thumb';
      if (n.includes('index') || n.includes('pointer')) return 'index';
      if (n.includes('middle') || n.includes('mid')) return 'middle';
      if (n.includes('ring')) return 'ring';
      if (n.includes('pinky') || n.includes('pinkie') || n.includes('little')) return 'pinky';
      // Numbered finger conventions: finger0=thumb, finger1=index, finger2=middle, finger3=ring, finger4=pinky
      if (/finger_?0/i.test(boneName)) return 'thumb';
      if (/finger_?1/i.test(boneName)) return 'index';
      if (/finger_?2/i.test(boneName)) return 'middle';
      if (/finger_?3/i.test(boneName)) return 'ring';
      if (/finger_?4/i.test(boneName)) return 'pinky';
      return null;
    };

    // Helper: Sort finger bones in correct anatomical order (knuckle/base -> tip)
    const sortFingerBones = (boneList) => {
      if (boneList.length <= 1) return boneList;

      // 1. Try hierarchical traversal from base to tip
      const sorted = [];
      const rootBone = boneList.find(b => !boneList.includes(b.parent));
      if (rootBone) {
        let curr = rootBone;
        while (curr && boneList.includes(curr) && !sorted.includes(curr)) {
          sorted.push(curr);
          curr = boneList.find(b => b.parent === curr);
        }
      }
      if (sorted.length === boneList.length) {
        return sorted;
      }

      // 2. Numerical or anatomical keyword order fallback
      const getRank = (name) => {
        const raw = name.toLowerCase();
        const num = raw.match(/(\d+)/);
        if (num) return parseInt(num[1], 10);
        if (raw.includes('meta') || raw.includes('proximal') || raw.includes('base') || raw.includes('mcp')) return 1;
        if (raw.includes('inter') || raw.includes('pip') || raw.includes('mid')) return 2;
        if (raw.includes('distal') || raw.includes('dip')) return 3;
        if (raw.includes('tip') || raw.includes('end')) return 4;
        return 99;
      };
      return [...boneList].sort((a, b) => getRank(a.name) - getRank(b.name));
    };

    for (const bone of bones) {
      const digit = detectDigit(bone.name);
      if (digit) {
        const side = detectBoneSide(bone);
        if (side && this._fingers[side] && this._fingers[side][digit]) {
          this._fingers[side][digit].push(bone);
        }
      }
    }

    // Sort every digit's bones in anatomical order (base to tip) and preserve GLTF bind quaternions
    for (const side of ['left', 'right']) {
      for (const digit of ['thumb', 'index', 'middle', 'ring', 'pinky']) {
        this._fingers[side][digit] = sortFingerBones(this._fingers[side][digit]);
        this._fingers[side][digit].forEach(b => {
          if (!b.userData.bindQuat) {
            b.userData.bindQuat = b.quaternion.clone();
          }
        });
      }
    }

    // Console Diagnostics for Finger-Bone Mapping
    console.log('[SignAI] 🖐️ Hand & Finger Bone Mapping Diagnostics:');
    for (const side of ['left', 'right']) {
      const counts = {};
      let total = 0;
      const missing = [];
      for (const [digit, dbones] of Object.entries(this._fingers[side])) {
        counts[digit] = dbones.length;
        total += dbones.length;
        if (dbones.length === 0) missing.push(digit);
      }
      const icon = side === 'left' ? '✋ Left' : '🤚 Right';
      console.log(`  ${icon}: ${total} finger bones mapped:`, counts);
      if (missing.length > 0) {
        console.warn(`  ⚠️ Missing ${side} finger mappings:`, missing.join(', '));
      } else {
        console.log(`  ✅ All 5 ${side} digits successfully mapped in anatomical order.`);
      }
    }

    // Fallbacks if arm bones not matched by name
    if (!this._lUpperArm && bones.length > 0) {
      console.warn('[SignAI] ⚠️ Arm bones not matched by name – trying partial fallbacks');
      const armBones = bones.filter(b => nm(b.name).includes('arm'));
      const lArm = armBones.find(b => nm(b.name).startsWith('l') || nm(b.name).includes('left'));
      const rArm = armBones.find(b => nm(b.name).startsWith('r') || nm(b.name).includes('right'));
      if (lArm) { this._lUpperArm = lArm; console.log('[SignAI] Fallback L.Arm →', lArm.name); }
      if (rArm) { this._rUpperArm = rArm; console.log('[SignAI] Fallback R.Arm →', rArm.name); }
    }

    // Last resort virtual animation groups if no skeleton present
    if (!this._lUpperArm) {
      console.warn('[SignAI] ❌ No arm bones found. Attaching virtual animation groups.');
      const makeVirtual = (name, parent) => {
        const g = new THREE.Group(); g.name = name; parent.add(g); return g;
      };
      this._lUpperArm = makeVirtual('virtual_lUpperArm', root);
      this._rUpperArm = makeVirtual('virtual_rUpperArm', root);
      this._lForearm  = makeVirtual('virtual_lForearm',  this._lUpperArm);
      this._rForearm  = makeVirtual('virtual_rForearm',  this._rUpperArm);
      this._lHand     = makeVirtual('virtual_lHand',     this._lForearm);
      this._rHand     = makeVirtual('virtual_rHand',     this._rForearm);
      if (!this.spine)     this.spine     = makeVirtual('virtual_spine', root);
      if (!this.headGroup) this.headGroup = makeVirtual('virtual_head',  root);
    }

    if (!this._lForearm)  this._lForearm  = this._lUpperArm;
    if (!this._rForearm)  this._rForearm  = this._rUpperArm;
    if (!this.spine)      this.spine      = root;
    if (!this.headGroup)  this.headGroup  = null;

    this._isRiggedGLB = !(this._lUpperArm.name?.startsWith('virtual'));

    // Record resting bind pose rotations
    this._bindPose = {
      lUZ: this._lUpperArm.rotation.z,
      rUZ: this._rUpperArm.rotation.z,
      lUX: this._lUpperArm.rotation.x,
      rUX: this._rUpperArm.rotation.x,
      lUY: this._lUpperArm.rotation.y,
      rUY: this._rUpperArm.rotation.y,
      lFX: this._lForearm ? this._lForearm.rotation.x : 0,
      rFX: this._rForearm ? this._rForearm.rotation.x : 0,
      lFY: this._lForearm ? this._lForearm.rotation.y : 0,
      rFY: this._rForearm ? this._rForearm.rotation.y : 0,
      lFZ: this._lForearm ? this._lForearm.rotation.z : 0,
      rFZ: this._rForearm ? this._rForearm.rotation.z : 0,
      lFTY: this._lForearmTwist ? this._lForearmTwist.rotation.y : 0,
      rFTY: this._rForearmTwist ? this._rForearmTwist.rotation.y : 0,
      lCLX: this._lClavicle ? this._lClavicle.rotation.x : 0,
      lCLY: this._lClavicle ? this._lClavicle.rotation.y : 0,
      lCLZ: this._lClavicle ? this._lClavicle.rotation.z : 0,
      rCLX: this._rClavicle ? this._rClavicle.rotation.x : 0,
      rCLY: this._rClavicle ? this._rClavicle.rotation.y : 0,
      rCLZ: this._rClavicle ? this._rClavicle.rotation.z : 0,
      lHX: this._lHand ? this._lHand.rotation.x : 0,
      rHX: this._rHand ? this._rHand.rotation.x : 0,
      lHY: this._lHand ? this._lHand.rotation.y : 0,
      rHY: this._rHand ? this._rHand.rotation.y : 0,
      lHZ: this._lHand ? this._lHand.rotation.z : 0,
      rHZ: this._rHand ? this._rHand.rotation.z : 0,
      spX: this.spine ? this.spine.rotation.x : 0,
      spY: this.spine ? this.spine.rotation.y : 0,
      spZ: this.spine ? this.spine.rotation.z : 0,
      nkX: this._neck ? this._neck.rotation.x : 0,
      nkY: this._neck ? this._neck.rotation.y : 0,
      nkZ: this._neck ? this._neck.rotation.z : 0,
      hdX: this.headGroup ? this.headGroup.rotation.x : 0,
      hdY: this.headGroup ? this.headGroup.rotation.y : 0,
      hdZ: this.headGroup ? this.headGroup.rotation.z : 0,
      lEyeX: this._lEye ? this._lEye.rotation.x : 0,
      lEyeY: this._lEye ? this._lEye.rotation.y : 0,
      rEyeX: this._rEye ? this._rEye.rotation.x : 0,
      rEyeY: this._rEye ? this._rEye.rotation.y : 0,
    };

    if (this._isRiggedGLB) {
      this._analyticIK = new TahinAnalyticTwoBoneIK(this.avatar || this._lUpperArm.parent, {
        lClav: this._lClavicle, lArm: this._lUpperArm, lFore: this._lForearm, lHand: this._lHand,
        rClav: this._rClavicle, rArm: this._rUpperArm, rFore: this._rForearm, rHand: this._rHand,
      });
    }

    console.log(this._isRiggedGLB
      ? `[SignAI] ✅ 3D Avatar skeleton fully mapped (${bones.length} bones, fingers+wrist+clavicle+head+AnalyticIK active)`
      : '[SignAI] ⚠️ Virtual animation groups in use');
  }

  getIKDiagnostics() {
    if (!this._analyticIK) return { active: false };
    const l = this._analyticIK.lastDiagnostics.left;
    const r = this._analyticIK.lastDiagnostics.right;
    let handSeparationM = null;
    if (l?.wristWorldPos && r?.wristWorldPos) {
      const dx = l.wristWorldPos[0] - r.wristWorldPos[0];
      const dy = l.wristWorldPos[1] - r.wristWorldPos[1];
      const dz = l.wristWorldPos[2] - r.wristWorldPos[2];
      handSeparationM = +Math.hypot(dx, dy, dz).toFixed(4);
    }
    return {
      active: true,
      left: l,
      right: r,
      handSeparationM,
    };
  }

  getSigningSpaceDiagnostics() {
    const ik = this.getIKDiagnostics();
    return {
      active: ik.active,
      handSeparationM: ik.handSeparationM ?? null,
      leftVisibleFront: ik.left?.handsVisibleFront ?? null,
      rightVisibleFront: ik.right?.handsVisibleFront ?? null,
      leftTorsoClipped: ik.left?.torsoClipped ?? false,
      rightTorsoClipped: ik.right?.torsoClipped ?? false,
      leftWristToTorsoDistM: ik.left?.wristToTorsoDistM ?? null,
      rightWristToTorsoDistM: ik.right?.wristToTorsoDistM ?? null,
    };
  }

  getFacialCapability() {
    return {
      morphTargetCount: 0,
      facialBlendshapesSupported: false,
      availableControls: [
        this._neck ? 'Neck' : null,
        this.headGroup ? 'Head' : null,
        this._lEye ? 'LeftEye' : null,
        this._rEye ? 'RightEye' : null,
      ].filter(Boolean),
      headNeckEyeActive: Boolean(this._neck || this.headGroup || this._lEye || this._rEye),
    };
  }

  _captureCurrentPose() {
    const r = this._bindPose || {};
    return {
      lUX: this._lUpperArm ? this._lUpperArm.rotation.x : (r.lUX || 0),
      lUY: this._lUpperArm ? this._lUpperArm.rotation.y : (r.lUY || 0),
      lUZ: this._lUpperArm ? this._lUpperArm.rotation.z : (r.lUZ || 0),
      rUX: this._rUpperArm ? this._rUpperArm.rotation.x : (r.rUX || 0),
      rUY: this._rUpperArm ? this._rUpperArm.rotation.y : (r.rUY || 0),
      rUZ: this._rUpperArm ? this._rUpperArm.rotation.z : (r.rUZ || 0),
      lFX: this._lForearm ? this._lForearm.rotation.x : (r.lFX || 0),
      lFY: this._lForearm ? this._lForearm.rotation.y : (r.lFY || 0),
      lFZ: this._lForearm ? this._lForearm.rotation.z : (r.lFZ || 0),
      rFX: this._rForearm ? this._rForearm.rotation.x : (r.rFX || 0),
      rFY: this._rForearm ? this._rForearm.rotation.y : (r.rFY || 0),
      rFZ: this._rForearm ? this._rForearm.rotation.z : (r.rFZ || 0),
      lHX: this._lHand ? this._lHand.rotation.x : (r.lHX || 0),
      lHY: this._lHand ? this._lHand.rotation.y : (r.lHY || 0),
      lHZ: this._lHand ? this._lHand.rotation.z : (r.lHZ || 0),
      rHX: this._rHand ? this._rHand.rotation.x : (r.rHX || 0),
      rHY: this._rHand ? this._rHand.rotation.y : (r.rHY || 0),
      rHZ: this._rHand ? this._rHand.rotation.z : (r.rHZ || 0),
      lFTY: this._lForearmTwist ? this._lForearmTwist.rotation.y : (r.lFTY || 0),
      rFTY: this._rForearmTwist ? this._rForearmTwist.rotation.y : (r.rFTY || 0),
      lCLX: this._lClavicle ? this._lClavicle.rotation.x : (r.lCLX || 0),
      lCLZ: this._lClavicle ? this._lClavicle.rotation.z : (r.lCLZ || 0),
      rCLX: this._rClavicle ? this._rClavicle.rotation.x : (r.rCLX || 0),
      rCLZ: this._rClavicle ? this._rClavicle.rotation.z : (r.rCLZ || 0),
      spX: this.spine ? this.spine.rotation.x : (r.spX || 0),
      spY: this.spine ? this.spine.rotation.y : (r.spY || 0),
      spZ: this.spine ? this.spine.rotation.z : (r.spZ || 0),
      nkX: this._neck ? this._neck.rotation.x : (r.nkX || 0),
      nkY: this._neck ? this._neck.rotation.y : (r.nkY || 0),
      nkZ: this._neck ? this._neck.rotation.z : (r.nkZ || 0),
      hdX: this.headGroup ? this.headGroup.rotation.x : (r.hdX || 0),
      hdY: this.headGroup ? this.headGroup.rotation.y : (r.hdY || 0),
      hdZ: this.headGroup ? this.headGroup.rotation.z : (r.hdZ || 0),
    };
  }

  _buildProceduralAvatar() {
    console.log('[SignAI] Building procedural avatar…');
    try {
      const root = new THREE.Group();
      this.spine  = new THREE.Group();
      root.add(this.spine);

      const S  = (c, r = 0.5, m = 0) => new THREE.MeshStandardMaterial({ color: c, roughness: r, metalness: m });
      const SP = (c, r = 0.3, m = 0, op = 1) => new THREE.MeshPhysicalMaterial({ color: c, roughness: r, metalness: m, opacity: op, transparent: op < 1 });

      const skin      = S(0xf5c5a3, 0.55);
      const skinDark  = S(0xe8aa82, 0.58);
      const skinBlush = S(0xf0a898, 0.50);
      const eyeWhite  = S(0xfafafa, 0.4);
      const eyeIris   = S(0x2e8fa8, 0.3);
      const eyePupil  = S(0x070a10, 0.9);
      const eyeHL     = S(0xffffff, 0.1, 0.3);
      const hairBase  = S(0xd4a843, 0.75);
      const hairLight = S(0xe8c265, 0.70);
      const hairDark  = S(0xa87d2a, 0.80);
      const jacket    = S(0x2c5dcd, 0.65, 0.05);
      const jacketDk  = S(0x1e3f9a, 0.70, 0.05);
      const collar    = S(0x0a1230, 0.70);
      const legging   = S(0x1a1a2a, 0.40, 0.35);
      const leggingHi = S(0x2a2a3e, 0.35, 0.40);
      const shoe      = S(0x0c0c0c, 0.50, 0.20);
      const soleMat   = S(0x1a1a1a, 0.70, 0.05);
      const nail      = SP(0xf0d8c8, 0.25, 0.1);

      const mesh = (geo, mat, px = 0, py = 0, pz = 0, rx = 0, ry = 0, rz = 0, sx = 1, sy = 1, sz = 1, parent = this.spine) => {
        const m = new THREE.Mesh(geo, mat);
        m.position.set(px, py, pz); m.rotation.set(rx, ry, rz); m.scale.set(sx, sy, sz);
        m.castShadow = m.receiveShadow = true;
        parent.add(m); return m;
      };
      const grp = (px = 0, py = 0, pz = 0, parent = this.spine) => {
        const g = new THREE.Group(); g.position.set(px, py, pz); parent.add(g); return g;
      };

      // Shoes
      [[-0.09], [0.09]].forEach(([x]) => {
        mesh(new THREE.BoxGeometry(0.11, 0.04, 0.26), soleMat, x, 0.02, 0.03, 0, 0, 0, 1, 1, 1, root);
        mesh(new THREE.CapsuleGeometry(0.055, 0.12, 8, 12), shoe, x, 0.075, 0.03, Math.PI / 2, 0, 0, 1, 1, 1, root);
        mesh(new THREE.BoxGeometry(0.07, 0.06, 0.06), shoe, x, 0.03, -0.09, 0, 0, 0, 1, 1, 1, root);
      });

      // Legs
      mesh(new THREE.CapsuleGeometry(0.048, 0.36, 12, 16), legging, -0.09, 0.28, 0, 0, 0, 0, 1, 1, 1, root);
      mesh(new THREE.CapsuleGeometry(0.048, 0.36, 12, 16), legging, 0.09, 0.28, 0, 0, 0, 0, 1, 1, 1, root);
      mesh(new THREE.SphereGeometry(0.052, 12, 10), leggingHi, -0.09, 0.48, 0.01, 0, 0, 0, 1, 1, 1, root);
      mesh(new THREE.SphereGeometry(0.052, 12, 10), leggingHi, 0.09, 0.48, 0.01, 0, 0, 0, 1, 1, 1, root);
      mesh(new THREE.CapsuleGeometry(0.068, 0.34, 12, 16), legging, -0.09, 0.65, 0, 0, 0, 0, 1, 1, 1, root);
      mesh(new THREE.CapsuleGeometry(0.068, 0.34, 12, 16), legging, 0.09, 0.65, 0, 0, 0, 0, 1, 1, 1, root);
      mesh(new THREE.SphereGeometry(0.125, 16, 12), legging, 0, 0.82, 0, 0, 0, 0, 1, 0.65, 1, root);

      // Pelvis & Torso
      mesh(new THREE.CylinderGeometry(0.155, 0.135, 0.24, 24), legging, 0, 0.96, 0, 0, 0, 0, 1, 1, 1, root);
      mesh(new THREE.CapsuleGeometry(0.155, 0.18, 16, 24), skin, 0, 1.08, 0);
      mesh(new THREE.CapsuleGeometry(0.175, 0.20, 16, 24), jacket, 0, 1.27, 0, 0, 0, 0, 1, 0.88, 1);
      mesh(new THREE.CapsuleGeometry(0.185, 0.22, 20, 24), jacket, 0, 1.43, 0, 0, 0, 0, 1, 0.82, 1);
      mesh(new THREE.CylinderGeometry(0.105, 0.175, 0.10, 20), collar, 0, 1.52, 0);
      mesh(new THREE.TorusGeometry(0.170, 0.012, 8, 32), jacketDk, 0, 1.05, 0, Math.PI / 2);
      mesh(new THREE.BoxGeometry(0.022, 0.46, 0.008), jacketDk, 0, 1.32, 0.19);
      mesh(new THREE.CapsuleGeometry(0.030, 0.40, 8, 12), jacketDk, -0.16, 1.28, 0.12, 0, 0, -0.15);
      mesh(new THREE.CapsuleGeometry(0.030, 0.40, 8, 12), jacketDk, 0.16, 1.28, 0.12, 0, 0, 0.15);

      // Shoulders
      mesh(new THREE.SphereGeometry(0.092, 16, 12), jacket, -0.27, 1.50, 0, 0, 0, 0, 1, 0.90, 1);
      mesh(new THREE.SphereGeometry(0.092, 16, 12), jacket, 0.27, 1.50, 0, 0, 0, 0, 1, 0.90, 1);

      // Neck
      mesh(new THREE.CylinderGeometry(0.058, 0.072, 0.18, 20), skin, 0, 1.62, 0);

      // Head
      this.headGroup = grp(0, 1.70, 0, this.spine);
      const hM = (geo, mat, px, py, pz, rx = 0, ry = 0, rz = 0, sx = 1, sy = 1, sz = 1) => {
        const m = new THREE.Mesh(geo, mat);
        m.position.set(px, py, pz); m.rotation.set(rx, ry, rz); m.scale.set(sx, sy, sz);
        m.castShadow = m.receiveShadow = true;
        this.headGroup.add(m); return m;
      };

      hM(new THREE.SphereGeometry(0.168, 48, 48), skin, 0, 0.168, 0, 0, 0, 0, 1, 1.10, 0.92);
      hM(new THREE.SphereGeometry(0.135, 32, 24), skinDark, 0, 0.01, 0.02, 0, 0, 0, 1, 0.55, 0.82);
      hM(new THREE.SphereGeometry(0.068, 12, 10), skinBlush, -0.108, 0.11, 0.12, 0, 0, 0, 0.65, 0.45, 0.55);
      hM(new THREE.SphereGeometry(0.068, 12, 10), skinBlush, 0.108, 0.11, 0.12, 0, 0, 0, 0.65, 0.45, 0.55);

      // Eyebrows
      hM(new THREE.CapsuleGeometry(0.016, 0.062, 8, 8), skinDark, -0.060, 0.205, 0.170, 0, 0, Math.PI / 2);
      hM(new THREE.CapsuleGeometry(0.016, 0.062, 8, 8), skinDark, 0.060, 0.205, 0.170, 0, 0, Math.PI / 2);

      // Eyes
      [-0.062, 0.062].forEach(ex => {
        hM(new THREE.SphereGeometry(0.028, 16, 12), eyeWhite, ex, 0.168, 0.165);
        hM(new THREE.SphereGeometry(0.018, 14, 12), eyeIris, ex, 0.168, 0.180);
        hM(new THREE.SphereGeometry(0.010, 10, 10), eyePupil, ex, 0.168, 0.185);
        hM(new THREE.SphereGeometry(0.005, 6, 6), eyeHL, ex + 0.006, 0.174, 0.188);
        hM(new THREE.CapsuleGeometry(0.005, 0.048, 6, 6), S(0x0a0a0a, 0.9), ex, 0.184, 0.175, 0, 0, Math.PI / 2);
      });

      // Nose
      hM(new THREE.CapsuleGeometry(0.012, 0.044, 8, 8), skinDark, 0, 0.105, 0.190, 0.28, 0, 0);
      hM(new THREE.SphereGeometry(0.016, 10, 8), skinDark, 0, 0.086, 0.195);

      // Mouth / Lips
      hM(new THREE.CapsuleGeometry(0.011, 0.052, 8, 8), skinBlush, 0, 0.040, 0.188, 0.12, 0, 0);
      hM(new THREE.CapsuleGeometry(0.008, 0.046, 8, 8), skinBlush, 0, 0.024, 0.185, -0.10, 0, 0);

      // Ears
      hM(new THREE.SphereGeometry(0.034, 10, 10), skinDark, -0.170, 0.148, 0.008, 0, 0, 0, 0.48, 0.78, 0.32);
      hM(new THREE.SphereGeometry(0.034, 10, 10), skinDark, 0.170, 0.148, 0.008, 0, 0, 0, 0.48, 0.78, 0.32);
      hM(new THREE.SphereGeometry(0.010, 8, 8), S(0xd4af37, 0.1, 0.9), -0.178, 0.130, 0.012);
      hM(new THREE.SphereGeometry(0.010, 8, 8), S(0xd4af37, 0.1, 0.9), 0.178, 0.130, 0.012);

      // Hair (styled above forehead so eyes and face are visible)
      hM(new THREE.SphereGeometry(0.172, 40, 32, 0, Math.PI * 2, 0, Math.PI * 0.44), hairBase, 0, 0.175, 0);
      hM(new THREE.SphereGeometry(0.155, 24, 18), hairLight, 0, 0.310, -0.02, 0, 0, 0, 1, 0.85, 1);
      hM(new THREE.CapsuleGeometry(0.090, 0.32, 12, 16), hairBase, 0, 0.24, -0.16, 0.15, 0, 0);
      hM(new THREE.CapsuleGeometry(0.075, 0.28, 12, 14), hairLight, -0.06, 0.20, -0.20, 0.20, 0, 0.08);
      hM(new THREE.CapsuleGeometry(0.075, 0.28, 12, 14), hairLight, 0.06, 0.20, -0.20, 0.20, 0, -0.08);
      hM(new THREE.CapsuleGeometry(0.048, 0.24, 8, 10), hairBase, -0.155, 0.24, 0.00, 0.10, 0, -0.28);
      hM(new THREE.CapsuleGeometry(0.048, 0.24, 8, 10), hairBase, 0.155, 0.24, 0.00, 0.10, 0, 0.28);
      hM(new THREE.CapsuleGeometry(0.038, 0.14, 8, 10), hairDark, -0.065, 0.325, 0.10, -0.30, 0, -0.05);
      hM(new THREE.CapsuleGeometry(0.038, 0.14, 8, 10), hairDark, 0.065, 0.325, 0.10, -0.30, 0, 0.05);
      hM(new THREE.CapsuleGeometry(0.032, 0.10, 8, 10), hairDark, 0.000, 0.330, 0.125, -0.35, 0, 0.00);

      // Arms
      const mkArm = (x, rz) => {
        const p = grp(x, 1.50, 0, this.spine);
        mesh(new THREE.CapsuleGeometry(0.066, 0.28, 12, 16), jacket, 0, -0.15, 0, 0, 0, 0, 1, 1, 1, p);
        p.rotation.z = rz;
        return p;
      };
      this._lUpperArm = mkArm(-0.275, 0.20);
      this._rUpperArm = mkArm(0.275, -0.20);

      const mkFore = (parent) => {
        const p = grp(0, -0.34, 0, parent);
        mesh(new THREE.CapsuleGeometry(0.050, 0.26, 12, 16), jacket, 0, -0.13, 0, 0, 0, 0, 1, 1, 1, p);
        mesh(new THREE.TorusGeometry(0.058, 0.012, 8, 20), S(0x222244, 0.4, 0.6), 0, -0.28, 0, Math.PI / 2, 0, 0, 1, 1, 1, p);
        mesh(new THREE.CylinderGeometry(0.036, 0.044, 0.06, 16), skin, 0, -0.30, 0, 0, 0, 0, 1, 1, 1, p);
        const hGroup = grp(0, -0.37, 0, p);
        return { fore: p, hand: hGroup };
      };
      const lF = mkFore(this._lUpperArm); this._lForearm = lF.fore; this._lHand = lF.hand;
      const rF = mkFore(this._rUpperArm); this._rForearm = rF.fore; this._rHand = rF.hand;

      this._buildHand(this._lHand, skin, skinDark, nail, -1);
      this._buildHand(this._rHand, skin, skinDark, nail, 1);

      root.position.y = 0.0;
      this._baseRotY  = 0;
      root.rotation.y = 0;
      this.scene.add(root);
      this.avatar = root;
      this._ready = true;
      this._hidePlaceholder();
      console.log('[SignAI] Procedural avatar built successfully');
      showToast('Avatar ready ✨', 'success');
    } catch (err) {
      console.error('[SignAI] Procedural avatar build error:', err);
      // Still hide placeholder even on error
      this._hidePlaceholder();
    }
  }

  _buildHand(hg, skin, skinDark, nail, side) {
    const palm = new THREE.Mesh(new THREE.BoxGeometry(0.078, 0.072, 0.020), skin);
    palm.castShadow = true; hg.add(palm);

    [[-0.026, -0.044, 0.062, 0.013], [-0.008, -0.041, 0.075, 0.014],
     [0.009, -0.042, 0.068, 0.013], [0.028, -0.048, 0.052, 0.011]
    ].forEach(([fx, fy, len, w]) => {
      const fg = new THREE.Group(); fg.position.set(fx, fy, 0); hg.add(fg);
      [[len * 0.42, -len * 0.22], [len * 0.32, -len * 0.60], [len * 0.22, -len * 0.84]].forEach(([sl, py2]) => {
        const ph = new THREE.Mesh(new THREE.CapsuleGeometry(w * (sl < len * 0.35 ? 1 : 0.85), sl, 6, 8), skin);
        ph.position.y = py2; ph.castShadow = true; fg.add(ph);
      });
      const kn = new THREE.Mesh(new THREE.SphereGeometry(w * 1.05, 8, 6), skinDark);
      kn.position.y = -len * 0.44; fg.add(kn);
      const nl = new THREE.Mesh(new THREE.BoxGeometry(w * 1.3, 0.005, w * 1.4), nail);
      nl.position.set(0, -len * 0.96, 0.007); nl.rotation.x = -0.12; fg.add(nl);
    });

    const tg = new THREE.Group();
    tg.position.set(side * -0.040, -0.012, 0.004);
    tg.rotation.set(0.22, 0, side * 0.52);
    hg.add(tg);
    [[0.040, -0.020], [0.034, -0.056]].forEach(([sl, py2]) => {
      const th = new THREE.Mesh(new THREE.CapsuleGeometry(0.015, sl, 6, 8), skin);
      th.position.y = py2; th.castShadow = true; tg.add(th);
    });
    const tnl = new THREE.Mesh(new THREE.BoxGeometry(0.017, 0.004, 0.018), nail);
    tnl.position.set(0, -0.075, 0.006); tg.add(tnl);
  }

  _hidePlaceholder() {
    const el = $('avatar-placeholder');
    if (!el) return;
    // Use both hidden attribute AND CSS class for compatibility
    el.classList.add('hidden');
    el.setAttribute('hidden', '');
    // Force hide via style as failsafe
    el.style.display   = 'none';
    el.style.opacity   = '0';
    el.style.pointerEvents = 'none';
  }

  playSign(signName, url, speed = 1.0, durationMs = CFG.SIGN_DURATION, targetLanguage = 'ASL', opts = {}) {
    return new Promise(async resolve => {
      const rawName = (signName || '').trim();
      const lang = (targetLanguage || 'ASL').toUpperCase();
      const isFingerspellToken = rawName.toLowerCase().startsWith('fs:') || (url && String(url).includes('/api/isl/fingerspell/'));
      const key = isFingerspellToken
        ? rawName.toLowerCase().replace(/^fs:/, '').replace(/[^a-z0-9]/g, '')
        : rawName.toLowerCase().replace(/[^a-z0-9]/g, '');

      // 1. Try real landmark motion sequence (strictly separated ISL vs ASL, including two-handed ISL fingerspelling)
      if (this._isRiggedGLB && this._fingers) {
        const landmarkOk = await this._playLandmarkSign(
          isFingerspellToken && lang === 'ISL' ? `fs:${key}` : key,
          speed,
          durationMs,
          lang,
          url,
          opts
        );
        if (landmarkOk === 'preempted') {
          resolve(false);
          return;
        }
        if (landmarkOk) {
          console.log(`[SignAI] ✅ Verified ${lang} sign played: '${isFingerspellToken ? `fs:${key}` : key}'`);
          resolve(true);
          return;
        }
      }

      // 2. Try pre-baked GLB animation clip if real clip exists
      if (this.mixer && Object.keys(this._clips).length > 0 && this._clips[key]) {
        const glbOk = await new Promise(r => this._playGLBSign(key, url, speed, durationMs, r));
        if (glbOk) {
          resolve(true);
          return;
        }
      }

      // 3. In ASL mode only: if single character (letters a-z, digits 0-9), play verified manual ASL fingerspelling
      // (Never substitute 1-handed ASL fingerspelling silently in ISL mode!)
      if (lang !== 'ISL' && key.length === 1 && this._playFingerspellSign) {
        const spellOk = await this._playFingerspellSign(key, speed, durationMs);
        if (spellOk) {
          resolve(true);
          return;
        }
      }

      // 4. Fallback for authenticated procedural ASL dictionary (ASL mode only)
      if (lang !== 'ISL' && ASL_SIGNS[key]) {
        this._playProceduralSign(key, durationMs, resolve);
        return;
      }

      // 5. Word has no verified motion sequence in dataset:
      // DO NOT invent a random flailing gesture!
      console.warn(`[SignAI] ⚠️ Sign '${key}' is unsupported in verified ${lang} dataset. Avatar maintained in neutral pose.`);
      showToast(`Sign '${key}' not in verified ${lang} dataset`, 'warning', 2500);
      this.resetPose(false);
      await sleep(Math.min(durationMs, 450));
      resolve(false);
    });
  }

  /**
   * Play INCLUDE/WLASL/ISL holistic kinematics-driven upper body, wrist, finger, posture, and head animation.
   */
  async _playLandmarkSign(signName, speed = 1.0, durationMs = CFG.SIGN_DURATION, targetLanguage = 'ASL', customUrl = null, opts = {}) {
    if (!this._isRiggedGLB || !this._fingers) return false;
    const entryAnimToken = this._animToken;
    const rawStr = (signName || '').trim().toLowerCase();
    const isFS = rawStr.startsWith('fs:') || (customUrl && String(customUrl).includes('/api/isl/fingerspell/'));
    const cleanKey = rawStr.replace(/^fs:/, '').replace(/[^a-z0-9]/g, '');
    if (!cleanKey) return false;

    const lang = (targetLanguage || 'ASL').toUpperCase();
    const cacheKey = isFS ? `${lang}:fs:${cleanKey}` : `${lang}:${cleanKey}`;
    const resolvedCustomUrl = customUrl
      ? (String(customUrl).startsWith('http') ? String(customUrl) : `${CFG.API_BASE}${customUrl}`)
      : null;

    // 1. Fetch / Cache Landmark Sequence (strictly partitioned by language)
    let motionData = this._landmarkCache[cacheKey];
    if (!motionData) {
      let candidatePaths;
      if (lang === 'ISL') {
        if (isFS) {
          candidatePaths = [`${CFG.API_BASE}/api/isl/fingerspell/${cleanKey}`];
        } else if (resolvedCustomUrl && resolvedCustomUrl.includes('/api/isl/')) {
          candidatePaths = [resolvedCustomUrl, `${CFG.API_BASE}/api/isl/sign-motion/${cleanKey}`];
        } else {
          candidatePaths = [`${CFG.API_BASE}/api/isl/sign-motion/${cleanKey}`];
        }
      } else {
        candidatePaths = [
          `${CFG.API_BASE}/api/sign-motion/${cleanKey}`,
          `${CFG.API_BASE}/dataset/WLASL/landmarks/${cleanKey}.json`,
          `${CFG.API_BASE}/dataset/WLASL/landmarks/${cleanKey}_69455.json`,
          `${CFG.API_BASE}/dataset/WLASL/landmarks/${cleanKey}_27173.json`
        ];
      }

      for (const path of candidatePaths) {
        try {
          const resp = await fetch(path);
          if (resp.ok) {
            const data = await resp.json();
            if (data && data.status !== 'unsupported' && (Array.isArray(data.frames) || Array.isArray(data))) {
              motionData = data;
              this._landmarkCache[cacheKey] = data;
              console.log(`[SignAI] 🎯 ${lang} motion data loaded for '${isFS ? `fs:${cleanKey}` : cleanKey}' from ${path}`);
              break;
            }
          }
        } catch (_) {}
      }
    }

    if (this._animToken !== entryAnimToken) return 'preempted';
    if (!motionData) return false;

    const rawFrames = Array.isArray(motionData.frames) ? motionData.frames : (Array.isArray(motionData) ? motionData : []);
    if (!rawFrames || rawFrames.length === 0) return false;

    const coarticulateFromPrev = Boolean(opts?.coarticulateFromPrev);
    const holdIntoNext = Boolean(opts?.holdIntoNext);

    // 2. Play Holistic Kinematics Retargeting Animation with Front Signing Space Enforcement & Smooth Coarticulation
    if (!coarticulateFromPrev) {
      this.resetPose(true);
    }
    return new Promise(resolve => {
      this._proceduralActive = true;
      const myToken = ++this._animToken;
      const wristState = { left: { prevTarget: null }, right: { prevTarget: null } };

      const REST = this._bindPose || {
        lUX: 1.35, rUX: 1.35, lUZ: 0.0, rUZ: 0.0,
        lUY: 0.0, rUY: 0.0, lFX: 0.05, rFX: 0.05,
        lFY: 0.0, rFY: 0.0, lFZ: 0.0, rFZ: 0.0,
        lFTY: 0.0, rFTY: 0.0,
        lCLX: 0.0, lCLZ: 0.0, rCLX: 0.0, rCLZ: 0.0,
        lHX: 0, rHX: 0, lHY: 0, rHY: 0, lHZ: 0, rHZ: 0,
        spX: 0, spY: 0, spZ: 0,
        nkX: 0, nkY: 0, nkZ: 0,
        hdX: 0, hdY: 0, hdZ: 0
      };
      const START = coarticulateFromPrev ? this._captureCurrentPose() : REST;
      const qRArmRest = new THREE.Quaternion().setFromEuler(new THREE.Euler(REST.rUX ?? 1.35, REST.rUY ?? 0, REST.rUZ ?? 0, 'XYZ'));
      const qRForeRest = new THREE.Quaternion().setFromEuler(new THREE.Euler(REST.rFX ?? 0.05, REST.rFY ?? 0, REST.rFZ ?? 0, 'XYZ'));
      const qRHandRest = new THREE.Quaternion().setFromEuler(new THREE.Euler(REST.rHX ?? 0, REST.rHY ?? 0, REST.rHZ ?? 0, 'XYZ'));
      const qLArmRest = new THREE.Quaternion().setFromEuler(new THREE.Euler(REST.lUX ?? 1.35, REST.lUY ?? 0, REST.lUZ ?? 0, 'XYZ'));
      const qLForeRest = new THREE.Quaternion().setFromEuler(new THREE.Euler(REST.lFX ?? 0.05, REST.lFY ?? 0, REST.lFZ ?? 0, 'XYZ'));
      const qLHandRest = new THREE.Quaternion().setFromEuler(new THREE.Euler(REST.lHX ?? 0, REST.lHY ?? 0, REST.lHZ ?? 0, 'XYZ'));

      const totalFrames = rawFrames.length;
      const motionDur = motionData.duration_ms || (totalFrames * 33.3);
      const totalDur = Math.max(isFS ? 650 : 1200, Math.min(3500, motionDur / Math.max(0.2, speed)));
      const transitionMs = Math.min(totalDur * 0.35, motionData.transition_ms || 220);
      const blendInFrac = Math.max(0.08, Math.min(0.32, transitionMs / totalDur));
      const t0 = now();

      const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v || 0));

      const tick = () => {
        if (this._animToken !== myToken) {
          resolve('preempted');
          return;
        }
        const el = (now() - t0) * speed;
        const progress = Math.min(1.0, el / totalDur);

        // Smooth coarticulation envelope:
        // - Ease into sign from START (prev pose or REST) over blendInFrac
        // - If another sign follows, hold active pose into transition; otherwise ease smoothly back to REST
        const inEase = progress < blendInFrac ? smooth(progress / blendInFrac) : 1.0;
        const outEase = (!holdIntoNext && progress > 0.86) ? smooth((1.0 - progress) / 0.14) : 1.0;
        const armWeight = Math.max(0, Math.min(1, inEase * outEase));
        const poseMix = armWeight;

        // Sample frame
        const frameFloat = progress * (totalFrames - 1);
        const idx0 = Math.floor(frameFloat);
        const idx1 = Math.min(totalFrames - 1, idx0 + 1);
        const frac = frameFloat - idx0;

        const f0 = rawFrames[idx0];
        const f1 = rawFrames[idx1];

        const getRetarget = (f) => f.retargeting || {
          right_arm: { elevation: 0.4, abduction: 0.2, elbow_flex: 1.0 },
          left_arm: { elevation: 0.0, abduction: 0.0, elbow_flex: 0.0 },
          right_fingers: {}, left_fingers: {},
          body_posture: {}, head_and_face: {}
        };

        const r0 = getRetarget(f0);
        const r1 = getRetarget(f1);

        const lerpVal = (a, b) => (a || 0) * (1 - frac) + (b || 0) * frac;

        const rElev = lerpVal(r0.right_arm?.elevation, r1.right_arm?.elevation);
        const rAbd  = lerpVal(r0.right_arm?.abduction, r1.right_arm?.abduction);
        const rFlex = lerpVal(r0.right_arm?.elbow_flex, r1.right_arm?.elbow_flex);

        const lElev = lerpVal(r0.left_arm?.elevation, r1.left_arm?.elevation);
        const lAbd  = lerpVal(r0.left_arm?.abduction, r1.left_arm?.abduction);
        const lFlex = lerpVal(r0.left_arm?.elbow_flex, r1.left_arm?.elbow_flex);

        const key = cleanKey;
        const singleHandHint = !isFS && [
          'hello', 'hi', 'hey', 'you', 'your', 'me', 'i', 'my', 'bye', 'goodbye',
          'drink', 'water', 'eat', 'food', 'please', 'sorry', 'yes', 'no', '1', '2', '3', '4', '5'
        ].includes(key);
        const requiresBoth = motionData.requires_both_hands;

        const hasLeftHand = (requiresBoth === true)
          || (!singleHandHint && (Boolean(f0.has_left_hand) || Boolean(f1.has_left_hand) || lElev > -0.75));
        const hasRightHand = Boolean(f0.has_right_hand) || Boolean(f1.has_right_hand) || rElev > -0.75 || singleHandHint;

        const rLift = Math.max(0.0, Math.min(1.5, (rElev + 1.25) / 1.1));
        const lLift = Math.max(0.0, Math.min(1.5, (lElev + 1.25) / 1.1));

        // Base arm angles blended from START (prev pose when coarticulating, else REST)
        const base = progress < blendInFrac && coarticulateFromPrev
          ? START
          : REST;
        const startBlend = progress < blendInFrac && coarticulateFromPrev
          ? (1 - inEase)
          : 0;

        let tgtRUX = REST.rUX, tgtRUY = REST.rUY || 0, tgtRUZ = REST.rUZ;
        let tgtRFX = REST.rFX, tgtRFY = REST.rFY || 0, tgtRFZ = REST.rFZ || 0;
        let tgtRFTY = REST.rFTY || 0;
        let tgtRCLX = REST.rCLX || 0, tgtRCLZ = REST.rCLZ || 0;
        let tgtRHX = REST.rHX || 0, tgtRHY = REST.rHY || 0, tgtRHZ = REST.rHZ || 0;

        if (hasRightHand) {
          const rWrNoseY = lerpVal(r0.right_arm?.wrist_rel_nose_y, r1.right_arm?.wrist_rel_nose_y);
          const rWrShX   = lerpVal(r0.right_arm?.wrist_rel_sh_x, r1.right_arm?.wrist_rel_sh_x);
          const rHeightBoost = rWrNoseY !== 0 ? clamp(-rWrNoseY * 0.28, -0.25, 0.35) : 0;
          const rLatAdjust   = rWrShX !== 0 ? clamp(rWrShX * 0.25, -0.25, 0.25) : 0;

          tgtRUX = REST.rUX - (0.35 + rLift * 0.70 + rHeightBoost) * poseMix;
          tgtRUZ = -(0.42 + Math.max(0, -rAbd) * 0.25 + Math.min(0.4, Math.abs(rFlex || 0) * 0.15) - rLatAdjust) * poseMix;
          tgtRFX = (0.25 + Math.min(2.0, Math.abs(rFlex || 0)) * 0.25) * poseMix;
          tgtRFZ = -(0.35 + Math.min(2.0, Math.abs(rFlex || 0)) * 0.20 + Math.max(0, rHeightBoost * 0.4)) * poseMix;

          // Clavicle lift + forearm supination/pronation twist
          const rShLift = lerpVal(r0.right_arm?.shoulder_lift, r1.right_arm?.shoulder_lift);
          const rTwist  = lerpVal(r0.right_arm?.forearm_twist, r1.right_arm?.forearm_twist);
          tgtRCLZ = (REST.rCLZ || 0) + clamp(rShLift, -0.15, 0.22) * poseMix;
          tgtRCLX = (REST.rCLX || 0) - Math.max(0, rLift * 0.08) * poseMix;
          tgtRFTY = (REST.rFTY || 0) + clamp(rTwist, -0.8, 0.8) * poseMix;

          // Wrist orientation (pitch/yaw/roll) from hand detail / arm retargeting
          const rwP = lerpVal(r0.right_hand_detail?.wrist_pitch ?? r0.right_arm?.wrist_pitch, r1.right_hand_detail?.wrist_pitch ?? r1.right_arm?.wrist_pitch);
          const rwY = lerpVal(r0.right_hand_detail?.wrist_yaw ?? r0.right_arm?.wrist_yaw, r1.right_hand_detail?.wrist_yaw ?? r1.right_arm?.wrist_yaw);
          const rwR = lerpVal(r0.right_hand_detail?.wrist_roll ?? r0.right_arm?.wrist_roll, r1.right_hand_detail?.wrist_roll ?? r1.right_arm?.wrist_roll);
          tgtRHX = (REST.rHX || 0) + clamp(rwP, -0.75, 0.75) * poseMix;
          tgtRHY = (REST.rHY || 0) + clamp(rwY, -0.65, 0.65) * poseMix;
          tgtRHZ = (REST.rHZ || 0) + clamp(rwR, -0.75, 0.75) * poseMix;

          if (lang === 'ASL' && (key === 'hello' || key === 'hi')) {
            tgtRUX = (0.25 + progress * 0.10) * poseMix + REST.rUX * (1 - poseMix);
            tgtRUZ = -(0.65 - progress * 0.15) * poseMix + REST.rUZ * (1 - poseMix);
            tgtRFX = (0.52 - progress * 0.08) * poseMix + REST.rFX * (1 - poseMix);
            tgtRFZ = -(0.72 - progress * 0.20) * poseMix + (REST.rFZ || 0) * (1 - poseMix);
          } else if (lang === 'ASL' && (key === 'you' || key === 'your')) {
            // Point forward directly at interlocutor
            tgtRUX = 0.48 * armWeight + REST.rUX * (1 - armWeight);
            tgtRUZ = -0.45 * armWeight + REST.rUZ * (1 - armWeight);
            tgtRFX = 0.15 * armWeight + REST.rFX * (1 - armWeight);
            tgtRFZ = -0.25 * armWeight + (REST.rFZ || 0) * (1 - armWeight);
          }
        }

        // Left Arm Front Signing Kinematics:
        let tgtLUX = REST.lUX, tgtLUY = REST.lUY || 0, tgtLUZ = REST.lUZ;
        let tgtLFX = REST.lFX, tgtLFY = REST.lFY || 0, tgtLFZ = REST.lFZ || 0;
        let tgtLFTY = REST.lFTY || 0;
        let tgtLCLX = REST.lCLX || 0, tgtLCLZ = REST.lCLZ || 0;
        let tgtLHX = REST.lHX || 0, tgtLHY = REST.lHY || 0, tgtLHZ = REST.lHZ || 0;

        if (hasLeftHand) {
          const lWrNoseY = lerpVal(r0.left_arm?.wrist_rel_nose_y, r1.left_arm?.wrist_rel_nose_y);
          const lWrShX   = lerpVal(r0.left_arm?.wrist_rel_sh_x, r1.left_arm?.wrist_rel_sh_x);
          const lHeightBoost = lWrNoseY !== 0 ? clamp(-lWrNoseY * 0.28, -0.25, 0.35) : 0;
          const lLatAdjust   = lWrShX !== 0 ? clamp(-lWrShX * 0.25, -0.25, 0.25) : 0;

          tgtLUX = REST.lUX - (0.35 + lLift * 0.70 + lHeightBoost) * poseMix;
          tgtLUZ = +(0.42 + Math.max(0, lAbd) * 0.25 + Math.min(0.4, Math.abs(lFlex || 0) * 0.15) - lLatAdjust) * poseMix;
          tgtLFX = (0.25 + Math.min(2.0, Math.abs(lFlex || 0)) * 0.25) * poseMix;
          tgtLFZ = +(0.35 + Math.min(2.0, Math.abs(lFlex || 0)) * 0.20 + Math.max(0, lHeightBoost * 0.4)) * poseMix;

          const lShLift = lerpVal(r0.left_arm?.shoulder_lift, r1.left_arm?.shoulder_lift);
          const lTwist  = lerpVal(r0.left_arm?.forearm_twist, r1.left_arm?.forearm_twist);
          tgtLCLZ = (REST.lCLZ || 0) - clamp(lShLift, -0.15, 0.22) * poseMix;
          tgtLCLX = (REST.lCLX || 0) - Math.max(0, lLift * 0.08) * poseMix;
          tgtLFTY = (REST.lFTY || 0) - clamp(lTwist, -0.8, 0.8) * poseMix;

          const lwP = lerpVal(r0.left_hand_detail?.wrist_pitch ?? r0.left_arm?.wrist_pitch, r1.left_hand_detail?.wrist_pitch ?? r1.left_arm?.wrist_pitch);
          const lwY = lerpVal(r0.left_hand_detail?.wrist_yaw ?? r0.left_arm?.wrist_yaw, r1.left_hand_detail?.wrist_yaw ?? r1.left_arm?.wrist_yaw);
          const lwR = lerpVal(r0.left_hand_detail?.wrist_roll ?? r0.left_arm?.wrist_roll, r1.left_hand_detail?.wrist_roll ?? r1.left_arm?.wrist_roll);
          tgtLHX = (REST.lHX || 0) + clamp(lwP, -0.75, 0.75) * poseMix;
          tgtLHY = (REST.lHY || 0) - clamp(lwY, -0.65, 0.65) * poseMix;
          tgtLHZ = (REST.lHZ || 0) - clamp(lwR, -0.75, 0.75) * poseMix;
        }

        // Smooth coarticulation blend from previous sign posture across blendInFrac
        const blendPrev = (tgt, prev) => startBlend > 0 ? prev * startBlend + tgt * (1 - startBlend) : tgt;

        if (this._analyticIK && this._analyticIK.chains.right && this._analyticIK.chains.left) {
          const rCh = this._analyticIK.chains.right;
          const lCh = this._analyticIK.chains.left;

          const rWrNoseY = lerpVal(r0.right_arm?.wrist_rel_nose_y, r1.right_arm?.wrist_rel_nose_y);
          const rWrShX   = lerpVal(r0.right_arm?.wrist_rel_sh_x, r1.right_arm?.wrist_rel_sh_x);
          const rWrShZ   = lerpVal(r0.right_arm?.wrist_rel_sh_z, r1.right_arm?.wrist_rel_sh_z);
          const hasRWrZ  = (r0.right_arm?.wrist_rel_sh_z !== undefined || r1.right_arm?.wrist_rel_sh_z !== undefined);

          const lWrNoseY = lerpVal(r0.left_arm?.wrist_rel_nose_y, r1.left_arm?.wrist_rel_nose_y);
          const lWrShX   = lerpVal(r0.left_arm?.wrist_rel_sh_x, r1.left_arm?.wrist_rel_sh_x);
          const lWrShZ   = lerpVal(r0.left_arm?.wrist_rel_sh_z, r1.left_arm?.wrist_rel_sh_z);
          const hasLWrZ  = (r0.left_arm?.wrist_rel_sh_z !== undefined || r1.left_arm?.wrist_rel_sh_z !== undefined);

          // Tahin calibrated shoulder width = 0.336 m, nose/cheek height = 1.57 m
          let rxTgt = clamp(rWrShX !== 0 ? (rWrShX * 0.336) : (-0.18 - clamp(rAbd, -0.3, 0.5) * 0.12), -0.38, 0.12);
          let ryTgt = clamp(rWrNoseY !== 0 ? (1.57 - rWrNoseY * 0.26) : (1.22 + rLift * 0.22), 1.04, 1.66);
          let rzTgt = hasRWrZ
            ? clamp(0.18 + clamp(rWrShZ, 0.0, 2.0) * 0.13, 0.18, 0.44)
            : clamp(0.24 + Math.min(0.18, Math.abs(rFlex || 0) * 0.08 + Math.max(0, rLift) * 0.06), 0.20, 0.44);

          let lxTgt = clamp(lWrShX !== 0 ? (lWrShX * 0.336) : (0.18 + clamp(lAbd, -0.3, 0.5) * 0.12), -0.12, 0.38);
          let lyTgt = clamp(lWrNoseY !== 0 ? (1.57 - lWrNoseY * 0.26) : (1.22 + lLift * 0.22), 1.04, 1.66);
          let lzTgt = hasLWrZ
            ? clamp(0.18 + clamp(lWrShZ, 0.0, 2.0) * 0.13, 0.18, 0.44)
            : clamp(0.24 + Math.min(0.18, Math.abs(lFlex || 0) * 0.08 + Math.max(0, lLift) * 0.06), 0.20, 0.44);

          // Maintain minimum left/right wrist separation in two-handed signs
          if (hasRightHand && hasLeftHand && Math.abs(lxTgt - rxTgt) < 0.09) {
            const midX = 0.5 * (lxTgt + rxTgt);
            rxTgt = midX - 0.045;
            lxTgt = midX + 0.045;
          }

          const detArm = !coarticulateFromPrev || progress >= blendInFrac;
          if (this._rClavicle) this._rClavicle.rotation.set(blendPrev(tgtRCLX, base.rCLX), REST.rCLY || 0, blendPrev(tgtRCLZ, base.rCLZ));
          if (this._lClavicle) this._lClavicle.rotation.set(blendPrev(tgtLCLX, base.lCLX), REST.lCLY || 0, blendPrev(tgtLCLZ, base.lCLZ));
          if (this._rForearmTwist) this._rForearmTwist.rotation.y = blendPrev(tgtRFTY, base.rFTY);
          if (this._lForearmTwist) this._lForearmTwist.rotation.y = blendPrev(tgtLFTY, base.lFTY);

          let ikR = null;
          if (hasRightHand) {
            ikR = this._analyticIK.solve('right', new THREE.Vector3(rxTgt, ryTgt, rzTgt));
            if (ikR) {
              const qArmTarget = qRArmRest.clone().slerp(ikR.qArmLocal, poseMix);
              const qForeTarget = qRForeRest.clone().slerp(ikR.qForeLocal, poseMix);
              if (detArm) {
                this._rUpperArm.quaternion.copy(qArmTarget);
                if (this._rForearm) this._rForearm.quaternion.copy(qForeTarget);
              } else {
                this._rUpperArm.quaternion.slerp(qArmTarget, 1 - startBlend * 0.5);
                if (this._rForearm) this._rForearm.quaternion.slerp(qForeTarget, 1 - startBlend * 0.5);
              }
            }
          } else {
            this._rUpperArm.quaternion.slerp(qRArmRest, 0.25);
            if (this._rForearm) this._rForearm.quaternion.slerp(qRForeRest, 0.25);
          }

          let ikL = null;
          if (hasLeftHand) {
            ikL = this._analyticIK.solve('left', new THREE.Vector3(lxTgt, lyTgt, lzTgt));
            if (ikL) {
              const qArmTarget = qLArmRest.clone().slerp(ikL.qArmLocal, poseMix);
              const qForeTarget = qLForeRest.clone().slerp(ikL.qForeLocal, poseMix);
              if (detArm) {
                this._lUpperArm.quaternion.copy(qArmTarget);
                if (this._lForearm) this._lForearm.quaternion.copy(qForeTarget);
              } else {
                this._lUpperArm.quaternion.slerp(qArmTarget, 1 - startBlend * 0.5);
                if (this._lForearm) this._lForearm.quaternion.slerp(qForeTarget, 1 - startBlend * 0.5);
              }
            }
          } else {
            this._lUpperArm.quaternion.slerp(qLArmRest, 0.25);
            if (this._lForearm) this._lForearm.quaternion.slerp(qLForeRest, 0.25);
          }

          if (hasRightHand && ikR && this._rHand) {
            const qForeWorldNowR = ikR.qParentW.clone()
              .multiply(this._rUpperArm.quaternion)
              .multiply(this._rForearm ? this._rForearm.quaternion : qRForeRest)
              .normalize();
            const appliedWorldR = this._handController.applyWorldCompensatedWrist(
              this._rHand,
              qRHandRest,
              qForeWorldNowR,
              r0.right_hand_detail?.finger_dir,
              r1.right_hand_detail?.finger_dir,
              r0.right_hand_detail?.palm_normal,
              r1.right_hand_detail?.palm_normal,
              frac,
              poseMix,
              0.55,
              wristState.right,
              detArm
            );
            if (!appliedWorldR) {
              this._handController.applyWristSlerp(this._rHand, blendPrev(tgtRHX, base.rHX), blendPrev(tgtRHY, base.rHY), blendPrev(tgtRHZ, base.rHZ), 0.45);
            }
          } else if (this._rHand) {
            this._rHand.quaternion.slerp(qRHandRest, 0.25);
          }

          if (hasLeftHand && ikL && this._lHand) {
            const qForeWorldNowL = ikL.qParentW.clone()
              .multiply(this._lUpperArm.quaternion)
              .multiply(this._lForearm ? this._lForearm.quaternion : qLForeRest)
              .normalize();
            const appliedWorldL = this._handController.applyWorldCompensatedWrist(
              this._lHand,
              qLHandRest,
              qForeWorldNowL,
              r0.left_hand_detail?.finger_dir,
              r1.left_hand_detail?.finger_dir,
              r0.left_hand_detail?.palm_normal,
              r1.left_hand_detail?.palm_normal,
              frac,
              poseMix,
              0.55,
              wristState.left,
              detArm
            );
            if (!appliedWorldL) {
              this._handController.applyWristSlerp(this._lHand, blendPrev(tgtLHX, base.lHX), blendPrev(tgtLHY, base.lHY), blendPrev(tgtLHZ, base.lHZ), 0.45);
            }
          } else if (this._lHand) {
            this._lHand.quaternion.slerp(qLHandRest, 0.25);
          }
        } else {
          tgtRUX = blendPrev(tgtRUX, base.rUX); tgtRUZ = blendPrev(tgtRUZ, base.rUZ);
          tgtRFX = blendPrev(tgtRFX, base.rFX); tgtRFZ = blendPrev(tgtRFZ, base.rFZ);
          tgtLUX = blendPrev(tgtLUX, base.lUX); tgtLUZ = blendPrev(tgtLUZ, base.lUZ);
          tgtLFX = blendPrev(tgtLFX, base.lFX); tgtLFZ = blendPrev(tgtLFZ, base.lFZ);

          // Guard with SigningSpaceConstraint solver
          const rChecked = this._signingSpace.validateAngles('right', { ux: tgtRUX, uy: tgtRUY, uz: tgtRUZ, fx: tgtRFX, fy: tgtRFY, fz: tgtRFZ }, poseMix);
          const lChecked = this._signingSpace.validateAngles('left',  { ux: tgtLUX, uy: tgtLUY, uz: tgtLUZ, fx: tgtLFX, fy: tgtLFY, fz: tgtLFZ }, poseMix);

          this._rUpperArm.rotation.set(rChecked.ux, rChecked.uy, rChecked.uz);
          if (this._rForearm) this._rForearm.rotation.set(rChecked.fx, rChecked.fy, rChecked.fz);
          if (this._rForearmTwist) this._rForearmTwist.rotation.y = blendPrev(tgtRFTY, base.rFTY);
          if (this._rClavicle) this._rClavicle.rotation.set(blendPrev(tgtRCLX, base.rCLX), REST.rCLY || 0, blendPrev(tgtRCLZ, base.rCLZ));
          if (this._rHand) this._rHand.rotation.set(blendPrev(tgtRHX, base.rHX), blendPrev(tgtRHY, base.rHY), blendPrev(tgtRHZ, base.rHZ));

          this._lUpperArm.rotation.set(lChecked.ux, lChecked.uy, lChecked.uz);
          if (this._lForearm) this._lForearm.rotation.set(lChecked.fx, lChecked.fy, lChecked.fz);
          if (this._lForearmTwist) this._lForearmTwist.rotation.y = blendPrev(tgtLFTY, base.lFTY);
          if (this._lClavicle) this._lClavicle.rotation.set(blendPrev(tgtLCLX, base.lCLX), REST.lCLY || 0, blendPrev(tgtLCLZ, base.lCLZ));
          if (this._lHand) this._lHand.rotation.set(blendPrev(tgtLHX, base.lHX), blendPrev(tgtLHY, base.lHY), blendPrev(tgtLHZ, base.lHZ));
        }

        // Upper-body posture (Spine) & Non-manual Head / Neck / Eye gaze
        const spPitch = clamp(lerpVal(r0.body_posture?.spine_pitch, r1.body_posture?.spine_pitch), -0.18, 0.22) * poseMix;
        const spYaw   = clamp(lerpVal(r0.body_posture?.spine_yaw,   r1.body_posture?.spine_yaw),   -0.22, 0.22) * poseMix;
        const spRoll  = clamp(lerpVal(r0.body_posture?.spine_roll,  r1.body_posture?.spine_roll),  -0.15, 0.15) * poseMix;
        if (this.spine) {
          this.spine.rotation.set(
            blendPrev((REST.spX || 0) + spPitch, base.spX),
            blendPrev((REST.spY || 0) + spYaw,   base.spY),
            blendPrev((REST.spZ || 0) + spRoll,  base.spZ)
          );
        }

        const hdPitch = clamp(lerpVal(r0.head_and_face?.head_pitch, r1.head_and_face?.head_pitch), -0.30, 0.30) * poseMix;
        const hdYaw   = clamp(lerpVal(r0.head_and_face?.head_yaw,   r1.head_and_face?.head_yaw),   -0.38, 0.38) * poseMix;
        const hdRoll  = clamp(lerpVal(r0.head_and_face?.head_roll,  r1.head_and_face?.head_roll),  -0.25, 0.25) * poseMix;
        if (this._neck) {
          this._neck.rotation.set(
            blendPrev((REST.nkX || 0) + hdPitch * 0.35, base.nkX),
            blendPrev((REST.nkY || 0) + hdYaw * 0.35,   base.nkY),
            blendPrev((REST.nkZ || 0) + hdRoll * 0.35,  base.nkZ)
          );
        }
        if (this.headGroup) {
          this.headGroup.rotation.set(
            blendPrev((REST.hdX || 0) + hdPitch * 0.65, base.hdX),
            blendPrev((REST.hdY || 0) + hdYaw * 0.65,   base.hdY),
            blendPrev((REST.hdZ || 0) + hdRoll * 0.65,  base.hdZ)
          );
        }
        if (this._lEye) this._lEye.rotation.set((REST.lEyeX || 0) + hdPitch * 0.2, (REST.lEyeY || 0) + hdYaw * 0.25, 0);
        if (this._rEye) this._rEye.rotation.set((REST.rEyeX || 0) + hdPitch * 0.2, (REST.rEyeY || 0) + hdYaw * 0.25, 0);

        // Stage 4D Two-Stage Finger Articulation + Spread + Thumb Opposition via TahinHandPoseController
        for (const side of ['left', 'right']) {
          const fingerMap = this._fingers[side];
          if (!fingerMap) continue;
          const handActive = side === 'left' ? hasLeftHand : hasRightHand;
          if (!handActive) {
            this._handController.applyRelaxedPose(fingerMap, 0.35, side);
            continue;
          }
          const fin0 = side === 'right' ? r0.right_fingers : r0.left_fingers;
          const fin1 = side === 'right' ? r1.right_fingers : r1.left_fingers;
          const det0 = side === 'right' ? r0.right_hand_detail : r0.left_hand_detail;
          const det1 = side === 'right' ? r1.right_hand_detail : r1.left_hand_detail;
          const detFingers = !coarticulateFromPrev || progress >= blendInFrac;
          this._handController.applyHandPose(side, fingerMap, fin0, fin1, det0, det1, frac, poseMix, detFingers);
        }

        if (progress < 1.0) {
          requestAnimationFrame(tick);
        } else {
          if (!holdIntoNext) {
            this._proceduralActive = false;
            this.resetPose(true);
          }
          resolve(true);
        }
      };

      requestAnimationFrame(tick);
    });
  }

  /**
   * Verified ASL fingerspelling for single characters (A-Z, 0-9)

   */
  async _playFingerspellSign(letter, speed = 1.0, durationMs = 1200) {
    if (!this._isRiggedGLB || !this._fingers) return false;
    const ch = (letter || '').toLowerCase();

    const ASL_LETTERS = {
      a: [0.1, 1.4, 1.4, 1.4, 1.4],
      b: [1.3, 0.0, 0.0, 0.0, 0.0],
      c: [0.4, 0.5, 0.5, 0.5, 0.5],
      d: [0.8, 0.0, 1.3, 1.3, 1.3],
      e: [1.3, 1.4, 1.4, 1.4, 1.4],
      f: [0.9, 0.9, 0.0, 0.0, 0.0],
      g: [0.2, 0.1, 1.4, 1.4, 1.4],
      h: [0.2, 0.0, 0.0, 1.4, 1.4],
      i: [1.3, 1.4, 1.4, 1.4, 0.0],
      j: [1.3, 1.4, 1.4, 1.4, 0.0],
      k: [0.2, 0.0, 0.4, 1.4, 1.4],
      l: [0.0, 0.0, 1.4, 1.4, 1.4],
      m: [1.3, 1.3, 1.3, 1.3, 1.3],
      n: [1.3, 1.3, 1.3, 1.4, 1.4],
      o: [0.8, 0.8, 0.8, 0.8, 0.8],
      p: [0.2, 0.0, 0.5, 1.4, 1.4],
      q: [0.2, 0.2, 1.4, 1.4, 1.4],
      r: [1.3, 0.0, 0.0, 1.4, 1.4],
      s: [1.4, 1.4, 1.4, 1.4, 1.4],
      t: [0.9, 1.4, 1.4, 1.4, 1.4],
      u: [1.3, 0.0, 0.0, 1.4, 1.4],
      v: [1.3, 0.0, 0.0, 1.4, 1.4],
      w: [1.3, 0.0, 0.0, 0.0, 1.4],
      x: [1.3, 0.7, 1.4, 1.4, 1.4],
      y: [0.0, 1.4, 1.4, 1.4, 0.0],
      z: [1.3, 0.0, 1.4, 1.4, 1.4],
      '1': [1.3, 0.0, 1.4, 1.4, 1.4],
      '2': [1.3, 0.0, 0.0, 1.4, 1.4],
      '3': [0.0, 0.0, 0.0, 1.4, 1.4],
      '4': [1.3, 0.0, 0.0, 0.0, 0.0],
      '5': [0.0, 0.0, 0.0, 0.0, 0.0],
      '6': [0.0, 0.0, 0.0, 0.0, 1.4],
      '7': [0.0, 0.0, 0.0, 1.4, 0.0],
      '8': [0.0, 0.0, 1.4, 0.0, 0.0],
      '9': [0.0, 1.4, 0.0, 0.0, 0.0],
      '0': [0.8, 0.8, 0.8, 0.8, 0.8],
    };

    const curls = ASL_LETTERS[ch];
    if (!curls) return false;

    return new Promise(resolve => {
      this._proceduralActive = true;
      const myToken = ++this._animToken;
      const REST = this._bindPose || { rUX: 1.35, rUZ: 0.0, rFX: 0.05, rFZ: 0.0 };

      // Front signing space for fingerspelling: in front of right chest/shoulder (Z > +0.20m)
      const tgtRUX = 0.45;
      const tgtRUZ = -0.55;
      const tgtRFX = 0.30;
      const tgtRFZ = -0.40;

      const totalDur = Math.max(900, durationMs / Math.max(0.3, speed));
      const t0 = now();
      const digits = ['thumb', 'index', 'middle', 'ring', 'pinky'];

      const tick = () => {
        if (this._animToken !== myToken) {
          resolve('preempted');
          return;
        }
        const el = (now() - t0) * speed;
        const progress = Math.min(1.0, el / totalDur);
        const w = Math.sin(progress * Math.PI) ** 0.7;

        const curRUX = REST.rUX * (1 - w) + tgtRUX * w;
        const curRUZ = REST.rUZ * (1 - w) + tgtRUZ * w;
        const curRFX = REST.rFX * (1 - w) + tgtRFX * w;
        const curRFZ = REST.rFZ * (1 - w) + tgtRFZ * w;

        this._rUpperArm.rotation.set(curRUX, REST.rUY || 0, curRUZ);
        if (this._rForearm) this._rForearm.rotation.set(curRFX, REST.rFY || 0, curRFZ);

        const rFingers = this._fingers.right;
        if (rFingers) {
          digits.forEach((d, idx) => {
            const bones = rFingers[d];
            if (bones) {
              const targetCurl = curls[idx] * w;
              bones.forEach((b, bIdx) => {
                if (bIdx > 0) b.rotation.x = THREE.MathUtils.lerp(b.rotation.x, targetCurl, 0.35);
              });
            }
          });
        }

        if (progress < 1.0) {
          requestAnimationFrame(tick);
        } else {
          this._proceduralActive = false;
          this.resetPose(false);
          resolve(true);
        }
      };

      requestAnimationFrame(tick);
    });
  }

  async _playGLBSign(name, url, speed, dur, done) {
    name = name.toLowerCase();
    if (!this._clips[name] && url) {
      try {
        const gltf = await this._loader.loadAsync(url);
        if (gltf.animations?.length) {
          const clip = gltf.animations[0];
          clip.name = name;
          this._clips[name] = clip;
        }
      } catch (e) {
        // Animation GLB not available
      }
    }

    const clip = this._clips[name] || this._clips['default'];
    if (!clip) { done(false); return; }

    if (this._currentAction) this._currentAction.fadeOut(this._crossfadeMs);
    const action = this.mixer.clipAction(clip);
    action.reset().setLoop(THREE.LoopOnce, 1).fadeIn(this._crossfadeMs).play();
    action.clampWhenFinished = true;
    action.timeScale = speed;
    this._currentAction = action;
    const playMs = clip.duration > 0 ? (clip.duration * 1000 / Math.max(0.1, speed)) : dur;
    setTimeout(() => done(true), playMs);
  }

  _playProceduralSign(name, dur, done) {
    if (!this._lUpperArm) {
      setTimeout(done, dur);
      return;
    }

    const key = (name || '').toLowerCase().replace(/[^a-z0-9]/g, '');
    const signDef = ASL_SIGNS[key];

    // If not in verified ASL dictionary, DO NOT invent random poses
    if (!signDef) {
      console.warn(`[SignAI] ⚠️ Unsupported sign '${key}' in procedural dictionary – skipping to maintain accuracy.`);
      this.resetPose(false);
      setTimeout(done, Math.min(dur, 400));
      return;
    }

    this._proceduralActive = true;
    const myToken = ++this._animToken;
    const [lUZ, rUZ, lFX, rFX, lHX, rHX, lUX, rUX, spX, spY] = signDef.attack;
    const repeats = signDef.repeats || 1;

    const REST = this._bindPose || { lUZ: 0.20, rUZ: -0.20, lFX: -0.1, rFX: -0.1, lUX: 0, rUX: 0, lHX: 0, rHX: 0, spX: 0, spY: 0 };

    // For rigged GLTF skeletons, map attack poses to natural skeletal kinematic coordinates
    let tgtLUZ = lUZ;
    let tgtRUZ = rUZ;
    let tgtLUX = lUX;
    let tgtRUX = rUX;
    let tgtLFX = lFX;
    let tgtRFX = rFX;
    let tgtLFZ = 0;
    let tgtRFZ = 0;

    if (this._isRiggedGLB) {
      // In rigged skeleton:
      // Elevate upper arms from resting A-pose (1.35) into forward signing space (0.35 - 0.45)
      tgtRUX = 0.38 - Math.min(0.20, Math.abs(rUX) * 0.15);
      tgtLUX = 0.38 - Math.min(0.20, Math.abs(lUX) * 0.15);

      // CRITICAL AXIS CONVENTION (Tahin GLTF Rig):
      // RightArm_039: Local Z points -Y. Negative Z swings arm FORWARD into front signing volume (+Z world)!
      // LeftArm_013: Local Z points -Y. Positive Z swings arm FORWARD into front signing volume (+Z world)!
      tgtRUZ = -0.55 - Math.abs(rUZ || 0) * 0.20;
      tgtLUZ = 0.55 + Math.abs(lUZ || 0) * 0.20;

      // Forearm flexion (elbow bend up to chest level)
      tgtRFX = 0.30 + Math.min(0.35, Math.abs(rFX) * 0.15);
      tgtLFX = 0.30 + Math.min(0.35, Math.abs(lFX) * 0.15);
      tgtRFZ = -0.35;
      tgtLFZ = 0.35;

      // Single-arm signs vs two-arm signs
      const isRightDominant = [
        'hello', 'bye', 'goodbye', 'me', 'i', 'my', 'you', 'your',
        'drink', 'water', 'eat', 'food', 'please', 'sorry', 'yes', 'no',
        'thanks', 'thankyou', 'like', '1', '2', '3', '4', '5'
      ].includes(key);

      if (isRightDominant) {
        // Keep left arm resting relaxed at side
        tgtLUX = REST.lUX;
        tgtLUZ = REST.lUZ;
        tgtLFX = REST.lFX;
        tgtLFZ = REST.lFZ;
      }

      // Nuances for specific signs (strictly front-facing signing volume Z in [+0.15, +0.75]):
      if (key === 'hello' || key === 'bye' || key === 'goodbye') {
        tgtRUX = 0.20;
        tgtRUZ = -0.70; // Swing forward towards face/temple (Z ≈ +0.70)
        tgtRFX = 0.55;
        tgtRFZ = -0.75; // Salute at temple (X=-0.36, Y=1.55, Z=+0.70)
      } else if (key === 'me' || key === 'i' || key === 'my') {
        tgtRUX = 0.38;
        tgtRUZ = -0.55;
        tgtRFX = 0.25;
        tgtRFZ = -0.65; // Point to center of chest (X=-0.28, Y=1.31, Z=+0.71)
      } else if (key === 'you' || key === 'your') {
        tgtRUX = 0.50;
        tgtRUZ = -0.45;
        tgtRFX = 0.10;
        tgtRFZ = -0.20; // Pointing outward towards viewer (X=-0.58, Y=1.11, Z=+0.59)
      } else if (key === 'eat' || key === 'food' || key === 'drink' || key === 'water') {
        tgtRUX = 0.25;
        tgtRUZ = -0.65;
        tgtRFX = 0.45;
        tgtRFZ = -0.65; // Hand brought up to mouth (X=-0.37, Y=1.48, Z=+0.71)
      } else if (key === 'please' || key === 'sorry') {
        tgtRUX = 0.35;
        tgtRUZ = -0.55;
        tgtRFX = 0.20;
        tgtRFZ = -0.55; // Flat hand circular rub over chest
      } else if (key === 'yes') {
        tgtRUX = 0.40;
        tgtRUZ = -0.50;
        tgtRFX = 0.25;
        tgtRFZ = -0.35; // Fist nodding at chest/shoulder level
      } else if (key === 'no') {
        tgtRUX = 0.40;
        tgtRUZ = -0.55;
        tgtRFX = 0.30;
        tgtRFZ = -0.40; // Quick snap of index+middle to thumb
      } else if (key === 'thanks' || key === 'thankyou') {
        tgtRUX = 0.30;
        tgtRUZ = -0.60;
        tgtRFX = 0.40;
        tgtRFZ = -0.55; // From chin/lips forward
      } else if (key === 'love') {
        // Crossed arms over chest
        tgtRUX = 0.35; tgtRUZ = -0.50; tgtRFX = 0.20; tgtRFZ = -0.60;
        tgtLUX = 0.35; tgtLUZ = 0.50;  tgtLFX = 0.20; tgtLFZ = 0.60;
      } else if (key === 'happy') {
        // Both hands fluttering upwards in front of chest
        tgtRUX = 0.40; tgtRUZ = -0.45; tgtRFX = 0.15; tgtRFZ = -0.45;
        tgtLUX = 0.40; tgtLUZ = 0.45;  tgtLFX = 0.15; tgtLFZ = 0.45;
      } else if (key === 'school') {
        // Both hands at chest, right clapping down onto left
        tgtRUX = 0.42; tgtRUZ = -0.52; tgtRFX = 0.25; tgtRFZ = -0.55;
        tgtLUX = 0.45; tgtLUZ = 0.48;  tgtLFX = 0.20; tgtLFZ = 0.50;
      } else if (key === 'help') {
        // Left hand flat palm up, right hand thumbs up on top
        tgtRUX = 0.42; tgtRUZ = -0.50; tgtRFX = 0.25; tgtRFZ = -0.55;
        tgtLUX = 0.45; tgtLUZ = 0.48;  tgtLFX = 0.20; tgtLFZ = 0.50;
      } else if (key === 'want') {
        // Both palms facing up, reaching forward and pulling in
        tgtRUX = 0.48; tgtRUZ = -0.48; tgtRFX = 0.15; tgtRFZ = -0.35;
        tgtLUX = 0.48; tgtLUZ = 0.48;  tgtLFX = 0.15; tgtLFZ = 0.35;
      } else if (key === 'morning' || key === 'goodmorning') {
        // Left arm horizontal across chest, right arm rising up like sun
        tgtRUX = 0.30; tgtRUZ = -0.60; tgtRFX = 0.35; tgtRFZ = -0.45;
        tgtLUX = 0.45; tgtLUZ = 0.48;  tgtLFX = 0.20; tgtLFZ = 0.50;
      }
    }

    const t0 = now();
    const ATTACK = Math.min(dur * 0.32, 550);
    const RELEASE = Math.min(dur * 0.26, 450);
    const HOLD = Math.max(0, dur - ATTACK - RELEASE);

    const initPose = {
      lUZ: this._lUpperArm.rotation.z, rUZ: this._rUpperArm.rotation.z,
      lUX: this._lUpperArm.rotation.x, rUX: this._rUpperArm.rotation.x,
      lFX: this._lForearm ? this._lForearm.rotation.x : -0.1,
      rFX: this._rForearm ? this._rForearm.rotation.x : -0.1,
      lFZ: this._lForearm ? this._lForearm.rotation.z : 0,
      rFZ: this._rForearm ? this._rForearm.rotation.z : 0,
      lHX: this._lHand?.rotation.x || 0, rHX: this._rHand?.rotation.x || 0,
      spX: this.spine?.rotation.x || 0, spY: this.spine?.rotation.y || 0,
    };

    const tick = () => {
      if (this._animToken !== myToken) {
        this._proceduralActive = false;
        done();
        return;
      }
      const el = now() - t0;
      if (el < ATTACK) {
        const t = smooth(el / ATTACK);
        this._lUpperArm.rotation.set(
          initPose.lUX + (tgtLUX - initPose.lUX) * t,
          REST.lUY || 0,
          initPose.lUZ + (tgtLUZ - initPose.lUZ) * t
        );
        this._rUpperArm.rotation.set(
          initPose.rUX + (tgtRUX - initPose.rUX) * t,
          REST.rUY || 0,
          initPose.rUZ + (tgtRUZ - initPose.rUZ) * t
        );
        if (this._lForearm) {
          this._lForearm.rotation.set(
            initPose.lFX + (tgtLFX - initPose.lFX) * t,
            REST.lFY || 0,
            initPose.lFZ + (tgtLFZ - initPose.lFZ) * t
          );
        }
        if (this._rForearm) {
          this._rForearm.rotation.set(
            initPose.rFX + (tgtRFX - initPose.rFX) * t,
            REST.rFY || 0,
            initPose.rFZ + (tgtRFZ - initPose.rFZ) * t
          );
        }
        if (this._lHand) this._lHand.rotation.x = initPose.lHX + (lHX - initPose.lHX) * t;
        if (this._rHand) this._rHand.rotation.x = initPose.rHX + (rHX - initPose.rHX) * t;
        if (this.spine) this.spine.rotation.set(initPose.spX + (spX - initPose.spX) * t, initPose.spY + (spY - initPose.spY) * t, 0);
        if (this.headGroup && this.spine) this.headGroup.rotation.y = this.spine.rotation.y * -0.5;

        // Animate rigged fingers with authentic handshape articulation
        if (this._isRiggedGLB && this._fingers) {
          const curl = t * 0.55;
          for (const side of ['left', 'right']) {
            for (const [digit, dbones] of Object.entries(this._fingers[side])) {
              dbones.forEach((b, idx) => {
                if (idx > 0) b.rotation.x = curl;
              });
            }
          }
        }
        requestAnimationFrame(tick);
      } else if (el < ATTACK + HOLD) {
        const holdT = (el - ATTACK) / Math.max(HOLD, 1);
        let w = 0;
        if (repeats > 1) {
          w = Math.sin(holdT * Math.PI * 2 * repeats) * 0.12;
        } else {
          w = Math.sin(holdT * Math.PI) * 0.04;
        }
        if (this._isRiggedGLB) {
          this._lUpperArm.rotation.set(tgtLUX + w * 0.12, REST.lUY || 0, tgtLUZ + w * 0.12);
          this._rUpperArm.rotation.set(tgtRUX + w * 0.12, REST.rUY || 0, tgtRUZ + w * 0.12);
          if (this._lForearm) this._lForearm.rotation.set(tgtLFX + w * 0.25, REST.lFY || 0, tgtLFZ + w * 0.2);
          if (this._rForearm) this._rForearm.rotation.set(tgtRFX + w * 0.25, REST.rFY || 0, tgtRFZ + w * 0.2);
        } else {
          this._lUpperArm.rotation.z = tgtLUZ + w * 0.4;
          this._rUpperArm.rotation.z = tgtRUZ - w * 0.4;
          if (this._lForearm) this._lForearm.rotation.x = tgtLFX + w * 0.7;
          if (this._rForearm) this._rForearm.rotation.x = tgtRFX + w * 0.7;
        }
        requestAnimationFrame(tick);
      } else if (el < dur) {
        const t = smooth((el - ATTACK - HOLD) / Math.max(RELEASE, 1));
        this._lUpperArm.rotation.set(
          tgtLUX * (1 - t) + REST.lUX * t,
          REST.lUY || 0,
          tgtLUZ * (1 - t) + (REST.lUZ || 0) * t
        );
        this._rUpperArm.rotation.set(
          tgtRUX * (1 - t) + REST.rUX * t,
          REST.rUY || 0,
          tgtRUZ * (1 - t) + (REST.rUZ || 0) * t
        );
        if (this._lForearm) {
          this._lForearm.rotation.set(
            tgtLFX * (1 - t) + (REST.lFX || 0) * t,
            REST.lFY || 0,
            tgtLFZ * (1 - t) + (REST.lFZ || 0) * t
          );
        }
        if (this._rForearm) {
          this._rForearm.rotation.set(
            tgtRFX * (1 - t) + (REST.rFX || 0) * t,
            REST.rFY || 0,
            tgtRFZ * (1 - t) + (REST.rFZ || 0) * t
          );
        }
        if (this._lHand) this._lHand.rotation.x = lHX * (1 - t) + (REST.lHX || 0) * t;
        if (this._rHand) this._rHand.rotation.x = rHX * (1 - t) + (REST.rHX || 0) * t;
        if (this.spine) this.spine.rotation.set(spX * (1 - t) + (REST.spX || 0) * t, spY * (1 - t) + (REST.spY || 0) * t, 0);
        if (this.headGroup && this.spine) this.headGroup.rotation.y = this.spine.rotation.y * -0.5;

        // Relax fingers
        if (this._isRiggedGLB && this._fingers) {
          const curl = (1 - t) * 0.55;
          for (const side of ['left', 'right']) {
            for (const [digit, dbones] of Object.entries(this._fingers[side])) {
              dbones.forEach((b, idx) => {
                if (idx > 0) b.rotation.x = curl;
              });
            }
          }
        }
        requestAnimationFrame(tick);
      } else {
        this._proceduralActive = false;
        done();
      }
    };
    requestAnimationFrame(tick);
  }

  setCrossfade(s) { this._crossfadeMs = Math.max(0, Math.min(0.6, s)); }

  resetPose(instant = false) {
    if (!this._lUpperArm) return;
    const myToken = ++this._animToken;
    this._proceduralActive = false;
    const REST = this._bindPose || { lUZ: 0.20, rUZ: -0.20, lFX: -0.1, rFX: -0.1, lUX: 0, rUX: 0, spX: 0, spY: 0 };

    if (instant) {
      this._lUpperArm.rotation.set(REST.lUX || 0, REST.lUY || 0, REST.lUZ || 0);
      this._rUpperArm.rotation.set(REST.rUX || 0, REST.rUY || 0, REST.rUZ || 0);
      if (this._lForearm) this._lForearm.rotation.set(REST.lFX || 0, REST.lFY || 0, REST.lFZ || 0);
      if (this._rForearm) this._rForearm.rotation.set(REST.rFX || 0, REST.rFY || 0, REST.rFZ || 0);
      if (this._lForearmTwist) this._lForearmTwist.rotation.y = REST.lFTY || 0;
      if (this._rForearmTwist) this._rForearmTwist.rotation.y = REST.rFTY || 0;
      if (this._lClavicle) this._lClavicle.rotation.set(REST.lCLX || 0, REST.lCLY || 0, REST.lCLZ || 0);
      if (this._rClavicle) this._rClavicle.rotation.set(REST.rCLX || 0, REST.rCLY || 0, REST.rCLZ || 0);
      if (this._lHand) this._lHand.rotation.set(REST.lHX || 0, REST.lHY || 0, REST.lHZ || 0);
      if (this._rHand) this._rHand.rotation.set(REST.rHX || 0, REST.rHY || 0, REST.rHZ || 0);
      if (this.spine) this.spine.rotation.set(REST.spX || 0, REST.spY || 0, REST.spZ || 0);
      if (this._neck) this._neck.rotation.set(REST.nkX || 0, REST.nkY || 0, REST.nkZ || 0);
      if (this.headGroup) this.headGroup.rotation.set(REST.hdX || 0, REST.hdY || 0, REST.hdZ || 0);
      if (this._lEye) this._lEye.rotation.set(REST.lEyeX || 0, REST.lEyeY || 0, 0);
      if (this._rEye) this._rEye.rotation.set(REST.rEyeX || 0, REST.rEyeY || 0, 0);
      if (this._fingers) {
        for (const side of ['left', 'right']) {
          this._handController.applyRelaxedPose(this._fingers[side], 1.0, side);
        }
      }
      return;
    }

    const dur = 280;
    const t0  = now();
    const curr = this._captureCurrentPose();
    const tick = () => {
      if (this._animToken !== myToken) return;
      const el = now() - t0;
      if (el >= dur) {
        this._lUpperArm.rotation.set(REST.lUX || 0, REST.lUY || 0, REST.lUZ || 0);
        this._rUpperArm.rotation.set(REST.rUX || 0, REST.rUY || 0, REST.rUZ || 0);
        if (this._lForearm) this._lForearm.rotation.set(REST.lFX || 0, REST.lFY || 0, REST.lFZ || 0);
        if (this._rForearm) this._rForearm.rotation.set(REST.rFX || 0, REST.rFY || 0, REST.rFZ || 0);
        if (this._lForearmTwist) this._lForearmTwist.rotation.y = REST.lFTY || 0;
        if (this._rForearmTwist) this._rForearmTwist.rotation.y = REST.rFTY || 0;
        if (this._lClavicle) this._lClavicle.rotation.set(REST.lCLX || 0, REST.lCLY || 0, REST.lCLZ || 0);
        if (this._rClavicle) this._rClavicle.rotation.set(REST.rCLX || 0, REST.rCLY || 0, REST.rCLZ || 0);
        if (this._lHand) this._lHand.rotation.set(REST.lHX || 0, REST.lHY || 0, REST.lHZ || 0);
        if (this._rHand) this._rHand.rotation.set(REST.rHX || 0, REST.rHY || 0, REST.rHZ || 0);
        if (this.spine) this.spine.rotation.set(REST.spX || 0, REST.spY || 0, REST.spZ || 0);
        if (this._neck) this._neck.rotation.set(REST.nkX || 0, REST.nkY || 0, REST.nkZ || 0);
        if (this.headGroup) this.headGroup.rotation.set(REST.hdX || 0, REST.hdY || 0, REST.hdZ || 0);
        if (this._lEye) this._lEye.rotation.set(REST.lEyeX || 0, REST.lEyeY || 0, 0);
        if (this._rEye) this._rEye.rotation.set(REST.rEyeX || 0, REST.rEyeY || 0, 0);
        if (this._fingers) {
          for (const side of ['left', 'right']) {
            this._handController.applyRelaxedPose(this._fingers[side], 1.0, side);
          }
        }
        return;
      }
      const t = smooth(el / dur);
      this._lUpperArm.rotation.set(
        curr.lUX * (1 - t) + (REST.lUX || 0) * t,
        curr.lUY * (1 - t) + (REST.lUY || 0) * t,
        curr.lUZ * (1 - t) + (REST.lUZ || 0) * t
      );
      this._rUpperArm.rotation.set(
        curr.rUX * (1 - t) + (REST.rUX || 0) * t,
        curr.rUY * (1 - t) + (REST.rUY || 0) * t,
        curr.rUZ * (1 - t) + (REST.rUZ || 0) * t
      );
      if (this._lForearm) {
        this._lForearm.rotation.set(
          curr.lFX * (1 - t) + (REST.lFX || 0) * t,
          curr.lFY * (1 - t) + (REST.lFY || 0) * t,
          curr.lFZ * (1 - t) + (REST.lFZ || 0) * t
        );
      }
      if (this._rForearm) {
        this._rForearm.rotation.set(
          curr.rFX * (1 - t) + (REST.rFX || 0) * t,
          curr.rFY * (1 - t) + (REST.rFY || 0) * t,
          curr.rFZ * (1 - t) + (REST.rFZ || 0) * t
        );
      }
      if (this._lHand) this._lHand.rotation.set(curr.lHX * (1 - t) + (REST.lHX || 0) * t, curr.lHY * (1 - t) + (REST.lHY || 0) * t, curr.lHZ * (1 - t) + (REST.lHZ || 0) * t);
      if (this._rHand) this._rHand.rotation.set(curr.rHX * (1 - t) + (REST.rHX || 0) * t, curr.rHY * (1 - t) + (REST.rHY || 0) * t, curr.rHZ * (1 - t) + (REST.rHZ || 0) * t);
      if (this._lClavicle) this._lClavicle.rotation.set(curr.lCLX * (1 - t) + (REST.lCLX || 0) * t, REST.lCLY || 0, curr.lCLZ * (1 - t) + (REST.lCLZ || 0) * t);
      if (this._rClavicle) this._rClavicle.rotation.set(curr.rCLX * (1 - t) + (REST.rCLX || 0) * t, REST.rCLY || 0, curr.rCLZ * (1 - t) + (REST.rCLZ || 0) * t);
      if (this._lForearmTwist) this._lForearmTwist.rotation.y = curr.lFTY * (1 - t) + (REST.lFTY || 0) * t;
      if (this._rForearmTwist) this._rForearmTwist.rotation.y = curr.rFTY * (1 - t) + (REST.rFTY || 0) * t;
      if (this._fingers) {
        for (const side of ['left', 'right']) {
          this._handController.applyRelaxedPose(this._fingers[side], t, side);
        }
      }
      if (this.spine) {
        this.spine.rotation.set(curr.spX * (1 - t) + (REST.spX || 0) * t, curr.spY * (1 - t) + (REST.spY || 0) * t, curr.spZ * (1 - t) + (REST.spZ || 0) * t);
      }
      if (this._neck) {
        this._neck.rotation.set(curr.nkX * (1 - t) + (REST.nkX || 0) * t, curr.nkY * (1 - t) + (REST.nkY || 0) * t, curr.nkZ * (1 - t) + (REST.nkZ || 0) * t);
      }
      if (this.headGroup) {
        this.headGroup.rotation.set(curr.hdX * (1 - t) + (REST.hdX || 0) * t, curr.hdY * (1 - t) + (REST.hdY || 0) * t, curr.hdZ * (1 - t) + (REST.hdZ || 0) * t);
      }
      if (this._fingers) {
        for (const side of ['left', 'right']) {
          this._handController.applyRelaxedPose(this._fingers[side], 0.22, side);
        }
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  _onResize() {
    const wrapper = this.cvs.parentElement;
    const w = wrapper ? wrapper.clientWidth : (this.cvs.clientWidth || 600);
    const h = wrapper ? wrapper.clientHeight : (this.cvs.clientHeight || 450);
    if (!w || !h) return;
    const aspect = w / h;
    this.camera.aspect = aspect;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
    if (this.controls && !this._userOrbited) {
      const targetZ = aspect < 0.95 ? 2.45 : 1.98;
      if (Math.abs(this.camera.position.x) < 0.05 && Math.abs(this.camera.position.z - targetZ) > 0.05) {
        this.camera.position.set(0, 1.18, targetZ);
        this.controls.target.set(0, 1.13, 0);
        this.controls.update();
      }
    }
  }

  _animate() {
    requestAnimationFrame(() => this._animate());
    const delta = this.clock.getDelta();
    const t = this.clock.elapsedTime;

    // Fixed front-facing neutral posture (no idle yaw sway or head tilt)
    const hasProceduralBones = !!this._lUpperArm;
    if (this.avatar && (!this.mixer || Object.keys(this._clips).length === 0)) {
      if (!this._proceduralActive) {
        this.avatar.rotation.y = this._baseRotY || 0;
        if (this.headGroup && !this.headGroup.name?.startsWith('virtual')) {
          this.headGroup.rotation.x = this._bindPose ? this._bindPose.hdX : 0;
          this.headGroup.rotation.z = this._bindPose ? this._bindPose.hdZ : 0;
        }
        if (hasProceduralBones && !this._proceduralActive) {
          if (this._isRiggedGLB) {
            this._lUpperArm.rotation.x = this._bindPose ? this._bindPose.lUX : 1.30;
            this._rUpperArm.rotation.x = this._bindPose ? this._bindPose.rUX : 1.30;
            this._lUpperArm.rotation.z = this._bindPose ? this._bindPose.lUZ : -0.05;
            this._rUpperArm.rotation.z = this._bindPose ? this._bindPose.rUZ : 0.05;
          } else {
            this._lUpperArm.rotation.z = this._bindPose ? this._bindPose.lUZ : 0.22;
            this._rUpperArm.rotation.z = this._bindPose ? this._bindPose.rUZ : -0.22;
          }
        }
      }
    } else if (this.avatar && this.mixer && Object.keys(this._clips).length === 0) {
      if (!this._proceduralActive) {
        this.avatar.rotation.y = this._baseRotY || 0;
      }
    }

    if (this._skeletonHelper && this._debugActive) {
      this._skeletonHelper.updateMatrixWorld(true);
    }
    if (this.mixer && !this._proceduralActive) this.mixer.update(delta);
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  get isReady() { return this._ready; }

  toggleDebugMode() {
    this._debugActive = !this._debugActive;
    if (this._debugActive) {
      if (!this._skeletonHelper && this.avatar) {
        this._skeletonHelper = new THREE.SkeletonHelper(this.avatar);
        this._skeletonHelper.material.depthTest = false;
        this._skeletonHelper.material.transparent = true;
        this._skeletonHelper.material.opacity = 0.9;
        this._skeletonHelper.renderOrder = 999;
        this.scene.add(this._skeletonHelper);
      }
      if (!this._signingSpaceBox) {
        // Wireframe box for ASL front signing space:
        // Center: x=0, y=1.35, z=0.42
        // Size: dx=0.90, dy=0.85, dz=0.60 (Z in [+0.12, +0.72])
        const boxGeo = new THREE.BoxGeometry(0.90, 0.85, 0.60);
        const wireGeo = new THREE.WireframeGeometry(boxGeo);
        const lineMat = new THREE.LineBasicMaterial({
          color: 0x00ffcc,
          transparent: true,
          opacity: 0.9,
          depthTest: false
        });
        this._signingSpaceBox = new THREE.LineSegments(wireGeo, lineMat);
        this._signingSpaceBox.position.set(0, 1.35, 0.42);
        this._signingSpaceBox.renderOrder = 998;
        this.scene.add(this._signingSpaceBox);
      }
      if (this._skeletonHelper) this._skeletonHelper.visible = true;
      if (this._signingSpaceBox) this._signingSpaceBox.visible = true;
      showToast('Debug Rig & Front Signing Space Active 📐', 'info');
    } else {
      if (this._skeletonHelper) this._skeletonHelper.visible = false;
      if (this._signingSpaceBox) this._signingSpaceBox.visible = false;
      showToast('Debug Rig Hidden', 'info');
    }
    return this._debugActive;
  }

  /* ─── Facial Expression System ──────────────────────────────────────────── */

  /**
   * Apply an ASL non-manual signal (NMS) to the avatar via procedural bone motion.
   * Supports: nod, shake, tilt_forward, tilt_back, and eyebrow simulation.
   *
   * @param {Object} expr - facial expression object from facial_service
   */
  applyFacialExpression(expr) {
    if (!expr || !this._ready || !this.headGroup) return;
    const { expression, eyebrows, head_movement,
            intensity = 0.5, duration_ms = 600 } = expr;

    const myToken = ++this._exprToken;

    // Special animated movements handled separately
    if (head_movement === 'nod') {
      this._doHeadNod(intensity, myToken); return;
    }
    if (head_movement === 'shake') {
      this._doHeadShake(intensity, myToken); return;
    }

    // Static target rotation:
    // eyebrow 'raised'   → slight backward tilt (looks like brows up)
    // eyebrow 'furrowed' → slight forward tilt  (looks like brows down)
    // head tilt overrides eyebrow effect
    let targetX = 0;
    if      (eyebrows === 'raised')   targetX = -0.10 * intensity;
    else if (eyebrows === 'furrowed') targetX =  0.06 * intensity;
    if      (head_movement === 'tilt_forward') targetX =  0.18 * intensity;
    else if (head_movement === 'tilt_back')    targetX = -0.15 * intensity;

    const t0 = now();
    const blendDur = 250;
    const startX = this.headGroup.rotation.x;
    const holdMs = Math.max(duration_ms - blendDur, 200);

    const tick = () => {
      if (this._exprToken !== myToken) return;
      const el = now() - t0;
      if (el < blendDur) {
        this.headGroup.rotation.x = startX + (targetX - startX) * smooth(el / blendDur);
        requestAnimationFrame(tick);
      } else {
        this.headGroup.rotation.x = targetX;
        setTimeout(() => { if (this._exprToken === myToken) this._returnExprNeutral(myToken); }, holdMs);
      }
    };
    requestAnimationFrame(tick);
  }

  _doHeadNod(intensity, myToken) {
    if (!this.headGroup) return;
    const t0 = now();
    const phaseDur = 180;   // ms per half-nod
    const cycles   = 2;     // number of nod repetitions
    const tick = () => {
      if (this._exprToken !== myToken) return;
      const el = now() - t0;
      if (el < phaseDur * cycles * 2) {
        const phase = el % (phaseDur * 2);
        const t = phase < phaseDur ? phase / phaseDur : 1 - (phase - phaseDur) / phaseDur;
        this.headGroup.rotation.x = -0.22 * intensity * smooth(t);
        requestAnimationFrame(tick);
      } else {
        this._returnExprNeutral(myToken);
      }
    };
    requestAnimationFrame(tick);
  }

  _doHeadShake(intensity, myToken) {
    if (!this.headGroup) return;
    const t0 = now();
    const totalDur = 600;   // ms of shaking
    const freq = 0.018;     // angular frequency
    const tick = () => {
      if (this._exprToken !== myToken) return;
      const el = now() - t0;
      if (el < totalDur) {
        this.headGroup.rotation.y = Math.sin(el * freq) * 0.28 * intensity;
        requestAnimationFrame(tick);
      } else {
        this._returnExprNeutral(myToken);
      }
    };
    requestAnimationFrame(tick);
  }

  _returnExprNeutral(myToken) {
    if (!this.headGroup || this._exprToken !== myToken) return;
    const t0  = now();
    const dur = 300;
    const sx  = this.headGroup.rotation.x;
    const sy  = this.headGroup.rotation.y;
    const tick = () => {
      if (this._exprToken !== myToken) return;
      const el = now() - t0;
      if (el < dur) {
        const t = smooth(el / dur);
        this.headGroup.rotation.x = sx * (1 - t);
        this.headGroup.rotation.y = sy * (1 - t);
        requestAnimationFrame(tick);
      } else {
        this.headGroup.rotation.x = 0;
        this.headGroup.rotation.y = 0;
      }
    };
    requestAnimationFrame(tick);
  }
}

/* ════════════════════════════════════════════════════════════
   REALTIME ANIMATION ENGINE
════════════════════════════════════════════════════════════ */
class RealtimeEngine {
  constructor(avatar) {
    this.avatar     = avatar;
    this._queue     = [];
    this._playing   = false;
    this._stop      = false;
    this._paused    = false;
    this._speed     = 1.0;
    this._cur       = -1;
    this._runToken  = 0;
    this._startTimer = null;
    this._onUpdate  = null;
  }

  _clearPendingStart() {
    if (this._startTimer) {
      clearTimeout(this._startTimer);
      this._startTimer = null;
    }
  }

  load(items, autoPlay = true) {
    this._clearPendingStart();
    this._runToken++;
    this._stop    = true;
    this._playing = false;
    this._paused  = false;
    this._queue   = items.slice();
    this._cur     = -1;
    this.avatar.resetPose(false); // smooth reset for manual translate
    if (autoPlay && items.length) {
      const token = this._runToken;
      this._startTimer = setTimeout(() => {
        this._startTimer = null;
        if (token !== this._runToken) return;
        this._stop = false;
        this._run();
      }, 30);
    } else {
      this._fireUpdate();
    }
  }

  interrupt(items) {
    this._clearPendingStart();
    this._runToken++;
    this._stop    = true;
    this._playing = false;
    this._paused  = false;
    this._queue   = items.slice();
    this._cur     = -1;
    this.avatar.resetPose(true);
    const token = this._runToken;
    this._startTimer = setTimeout(() => {
      this._startTimer = null;
      if (token !== this._runToken) return;
      this._stop = false;
      this._run();
    }, 20);
  }

  append(items) {
    // If not playing and reached end, clear the finished queue first
    if (!this._playing && !this._paused && this._cur >= this._queue.length) {
      this._queue = [];
      this._cur = -1;
    }
    this._queue.push(...items);

    if (!this._playing && !this._paused) {
      this._stop = false;
      this._run();
    } else {
      this._fireUpdate();
    }
  }

  play() {
    if (this._playing) return;
    if (!this._queue.length) return;
    this._clearPendingStart();
    if (!this._paused && this._cur >= this._queue.length - 1) {
      this._cur = -1;
    }
    this._stop = false;
    this._run();
  }
  pause() {
    this._clearPendingStart();
    this._runToken++;
    this._stop = true;
    this._playing = false;
    this._paused = true;
    if (this.avatar) {
      this.avatar._animToken++;
      this.avatar._proceduralActive = false;
    }
    this._fireUpdate();
  }
  replay() {
    if (!this._queue.length) return;
    this._clearPendingStart();
    this._runToken++;
    this._stop = true;
    this._playing = false;
    this._paused = false;
    this._cur = -1;
    this.avatar.resetPose(true);
    const token = this._runToken;
    this._startTimer = setTimeout(() => {
      this._startTimer = null;
      if (token !== this._runToken) return;
      this._stop = false;
      this._run();
    }, 25);
  }
  stop() {
    this._clearPendingStart();
    this._runToken++;
    this._stop = true;
    this._playing = false;
    this._paused = false;
    this._cur = -1;
    this.avatar.resetPose();
    this._fireUpdate();
  }
  setSpeed(s) { this._speed = Math.max(0.25, Math.min(4, s)); }
  onUpdate(cb) { this._onUpdate = cb; }

  get total()    { return this._queue.length; }
  get current()  { return this._cur; }
  get isPlaying(){ return this._playing; }
  get isPaused() { return this._paused; }

  async _run() {
    if (this._playing) return;
    const myRun = ++this._runToken;
    this._playing = true;
    const resuming = this._paused && this._cur >= 0 && this._cur < this._queue.length;
    this._paused = false;
    this._fireUpdate();

    let firstIteration = true;
    while (!this._stop && myRun === this._runToken) {
      if (!(firstIteration && resuming)) {
        this._cur++;
      }
      firstIteration = false;
      if (this._cur >= this._queue.length) break;
      if (this._stop || myRun !== this._runToken) break;
      this._fireUpdate();
      const item = this._queue[this._cur];
      const dur  = Math.round(CFG.SIGN_DURATION / this._speed);
      const hasNext = this._cur < this._queue.length - 1;
      console.log(`[SignAI] Engine playing [${this._cur}/${this._queue.length - 1}]: '${item.name}' (${item.targetLanguage || 'ASL'})`);
      await this.avatar.playSign(item.name, item.url, this._speed, dur, item.targetLanguage || 'ASL', {
        coarticulateFromPrev: this._cur > 0,
        holdIntoNext: hasNext
      });
      if (!this._stop && myRun === this._runToken && hasNext) await sleep(Math.round(50 / this._speed));
    }
    if (myRun === this._runToken) {
      this._playing = false;
      if (!this._paused && this._cur >= this._queue.length) this._cur = this._queue.length;
      this._fireUpdate();
    }
  }

  _fireUpdate() {
    this._onUpdate?.(this._cur, this._queue.length, this._queue[this._cur]);
  }
}

/* ════════════════════════════════════════════════════════════
   WEBSOCKET CLIENT
════════════════════════════════════════════════════════════ */
class WSClient {
  constructor(url, onMessage, onStatus) {
    this.url       = url;
    this.onMessage = onMessage;
    this.onStatus  = onStatus;
    this._ws       = null;
    this._alive    = false;
    this._retries  = 0;
    this._keepAlive = null;
    this._connecting = false;
    this.connect();
  }

  connect() {
    if (this._connecting) return;
    this._connecting = true;
    try {
      this._ws = new WebSocket(this.url);
      this._ws.onopen = () => {
        this._alive      = true;
        this._retries    = 0;
        this._connecting = false;
        this.onStatus('ws');
        this._startPing();
        console.log('[SignAI] WebSocket connected');
      };
      this._ws.onclose = (e) => {
        this._alive      = false;
        this._connecting = false;
        this._stopPing();
        this.onStatus('offline');
        console.log('[SignAI] WebSocket closed, code:', e.code);
        if (this._retries < 10) {
          const delay = Math.min(1000 * Math.pow(1.5, this._retries), 20000);
          this._retries++;
          setTimeout(() => this.connect(), delay);
        }
      };
      this._ws.onerror = () => {
        this._alive      = false;
        this._connecting = false;
      };
      this._ws.onmessage = e => {
        try { this.onMessage(JSON.parse(e.data)); } catch { /* ignore */ }
      };
    } catch (err) {
      this._connecting = false;
      console.warn('[SignAI] WebSocket constructor failed:', err);
    }
  }

  send(type, payload = {}) {
    if (!this._alive || this._ws?.readyState !== WebSocket.OPEN) return false;
    this._ws.send(JSON.stringify({ type, ...payload }));
    return true;
  }

  sendText(text, mode = 'ASL_GRAMMATICAL', targetLanguage = 'ISL') {
    const experimentalBanzsl = Boolean(document.getElementById('experimental-banzsl-toggle')?.checked);
    return this.send('text', { text, translation_mode: mode, target_language: targetLanguage, experimental_banzsl_fallback: experimentalBanzsl });
  }

  _startPing() { this._keepAlive = setInterval(() => { this.send('ping'); }, 20000); }
  _stopPing()  { clearInterval(this._keepAlive); }

  get connected() { return this._alive; }
}

function _pcmToWav(samples, sampleRate = 16000) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  function writeStr(offset, str) {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  }
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeStr(36, 'data');
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

/* ════════════════════════════════════════════════════════════
   REALTIME SPEECH (Dual-Mode: Web Speech API + Whisper WAV)
════════════════════════════════════════════════════════════ */
class RealtimeSpeech {
  constructor({ onInterim, onFinal, onStart, onStop }) {
    this.onInterim = onInterim;
    this.onFinal   = onFinal;
    this.onStart   = onStart;
    this.onStop    = onStop;
    this._rec          = null;
    this._active       = false;
    this._silenceTimer = null;
    this._lastFinal    = '';
    this._lastSubmittedNorm = '';
    this._lastSubmittedAt = 0;
    this._isLive       = false;
    this._transitioning = false;
    this._webSpeechHeard = false;
    this._audioContext = null;
    this._mediaStream  = null;
    this._processor    = null;
    this._pcmChunks    = [];
    this._v3SessionId  = `sess_live_${Math.random().toString(36).slice(2, 10)}`;
    this._activeAudioReqId = null;
    this._activeAudioAbort = null;
    this._userCancelledAudio = false;
    this._supported    = Boolean(window.SpeechRecognition || window.webkitSpeechRecognition || navigator.mediaDevices?.getUserMedia);
    this._init();
  }

  setLiveMode(on) {
    this._isLive = on;
    if (on && this._lastFinal.trim()) {
      clearTimeout(this._silenceTimer);
      this.onFinal?.(this._lastFinal.trim(), true);
      this._lastFinal = '';
    }
  }

  _init() {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) {
      console.warn('[SignAI] Web Speech API unavailable; falling back to backend Whisper audio recorder');
      return;
    }
    const r           = new SR();
    r.continuous      = true;
    r.interimResults  = true;
    r.lang            = 'en-US';
    r.maxAlternatives = 1;

    r.onstart = () => {
      this._active = true;
      this._webSpeechHeard = false;
      this.onStart?.();
    };

    r.onresult = event => {
      let interim = '', finalPart = '';
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const res = event.results[i];
        if (res.isFinal) finalPart += res[0].transcript + ' ';
        else             interim   += res[0].transcript;
      }
      if (finalPart) {
        this._webSpeechHeard = true;
        this._lastFinal += finalPart;

        if (this._isLive) {
          clearTimeout(this._silenceTimer);
          const chunk = finalPart.trim();
          if (chunk) {
            this._emitFinal(chunk, true);
            this._lastFinal = '';
          }
          this._silenceTimer = setTimeout(() => {
            if (this._lastFinal.trim()) {
              this._emitFinal(this._lastFinal.trim(), true);
              this._lastFinal = '';
            }
          }, 200);
        } else {
          this._emitFinal(this._lastFinal.trim(), false);
          clearTimeout(this._silenceTimer);
          this._silenceTimer = setTimeout(() => {
            if (this._lastFinal.trim()) {
              this._emitFinal(this._lastFinal.trim(), true);
              this._lastFinal = '';
            }
          }, 500);
        }
      }
      if (interim) this.onInterim?.(interim);
    };

    r.onend = () => {
      if (this._active) {
        try { r.start(); } catch { setTimeout(() => { try { r.start(); } catch {} }, 300); }
      } else {
        this.onStop?.();
      }
    };

    r.onerror = e => {
      console.warn('[SignAI] SpeechRecognition error:', e.error);
      if (e.error === 'not-allowed' || e.error === 'service-not-allowed') {
        showToast('Microphone permission denied — allow mic access or upload audio', 'error', 4000);
        this._active = false;
        this.onStop?.();
      } else if (e.error === 'audio-capture') {
        showToast('Microphone unavailable or busy — check device or upload audio', 'error', 4000);
        this._active = false;
        this.onStop?.();
      } else if (e.error === 'no-speech' && !this._isLive) {
        console.log('[SignAI] No speech detected yet in Web Speech window');
      }
    };

    this._rec = r;
  }

  _emitFinal(rawText, commit = false) {
    const clean = (rawText || '').trim();
    if (!clean) return;
    if (commit) {
      const norm = clean.toLowerCase().replace(/\s+/g, ' ');
      const elapsed = now() - (this._lastSubmittedAt || 0);
      if (norm === this._lastSubmittedNorm && elapsed < 1500) {
        console.log('[SignAI] Suppressed duplicate speech submission:', clean);
        return;
      }
      this._lastSubmittedNorm = norm;
      this._lastSubmittedAt = now();
    }
    this.onFinal?.(clean, commit);
  }

  async _startAudioRecorder() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      return { ok: false, reason: 'unavailable', message: 'Microphone capture unsupported in this browser context' };
    }
    try {
      const preferredConstraints = {
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: false,
        },
      };
      const gumPromise = navigator.mediaDevices.getUserMedia(preferredConstraints).catch(err => {
        if (err?.name === 'OverconstrainedError' || err?.name === 'ConstraintNotSatisfiedError' || err?.name === 'TypeError') {
          return navigator.mediaDevices.getUserMedia({ audio: true });
        }
        throw err;
      });
      const timeoutPromise = new Promise((_, rej) =>
        setTimeout(() => rej(Object.assign(new Error('Microphone permission request timed out'), { name: 'TimeoutError' })), 6000)
      );
      this._mediaStream = await Promise.race([gumPromise, timeoutPromise]);
      const micTrack = this._mediaStream?.getAudioTracks?.()[0];
      this._audioTrackSettings = micTrack?.getSettings?.() || null;
      if (this._audioTrackSettings) {
        console.log('[SignAI] Mic track settings:', {
          autoGainControl: this._audioTrackSettings.autoGainControl,
          echoCancellation: this._audioTrackSettings.echoCancellation,
          noiseSuppression: this._audioTrackSettings.noiseSuppression,
          sampleRate: this._audioTrackSettings.sampleRate,
        });
      }
      if (this._startCancelled || !this._active) {
        this._mediaStream?.getTracks().forEach(t => t.stop());
        this._mediaStream = null;
        return { ok: false, reason: 'cancelled', message: 'Microphone cancelled' };
      }
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return { ok: true };
      this._audioContext = new AudioCtx({ sampleRate: 16000 });
      const source = this._audioContext.createMediaStreamSource(this._mediaStream);
      this._processor = this._audioContext.createScriptProcessor(4096, 1, 1);
      this._pcmChunks = [];
      this._processor.onaudioprocess = e => {
        if (!this._active) return;
        const inputData = e.inputBuffer.getChannelData(0);
        this._pcmChunks.push(new Float32Array(inputData));
      };
      source.connect(this._processor);
      this._processor.connect(this._audioContext.destination);
      return { ok: true };
    } catch (err) {
      console.warn('[SignAI] AudioRecorder setup error:', err.name, err.message);
      const name = err?.name || '';
      if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
        return { ok: false, reason: 'denied', message: 'Microphone permission denied — allow mic access or use Upload Speech Audio' };
      }
      if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
        return { ok: false, reason: 'unavailable', message: 'No microphone device found — connect a mic or upload an audio file' };
      }
      if (name === 'TimeoutError') {
        return { ok: false, reason: 'timeout', message: 'Microphone did not respond (permission pending or no mic). Use Upload Speech Audio.' };
      }
      return { ok: false, reason: 'error', message: `Microphone error: ${err.message || name || 'unavailable'}` };
    }
  }

  cancelPendingAudio() {
    this._userCancelledAudio = true;
    this._pcmChunks = [];
    if (this._activeAudioAbort) {
      try { this._activeAudioAbort.abort('user_cancelled'); } catch {}
      this._activeAudioAbort = null;
    }
    const reqId = this._activeAudioReqId;
    this._activeAudioReqId = null;
    if (reqId) {
      fetch(`${CFG.API_BASE}/v3/requests/${encodeURIComponent(reqId)}/cancel`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          schema_version: '3C.1.0',
          session_id: this._v3SessionId,
          reason: 'user_cancelled',
        }),
      }).catch(() => {});
    }
  }

  async _stopAudioRecorderAndTranscribe() {
    try {
      // If Web Speech already delivered a recognized utterance during this mic session, do not duplicate via Whisper
      if (this._webSpeechHeard || this._userCancelledAudio) {
        this._pcmChunks = [];
        return;
      }
      if (!this._pcmChunks || this._pcmChunks.length === 0) return;

      const totalLen = this._pcmChunks.reduce((acc, c) => acc + c.length, 0);
      const merged = new Float32Array(totalLen);
      let offset = 0;
      for (const c of this._pcmChunks) {
        merged.set(c, offset);
        offset += c.length;
      }
      this._pcmChunks = [];

      if (totalLen <= 4800) {
        showToast('No speech captured — hold mic longer or use Upload Speech Audio', 'warning', 2800);
        return;
      }

      const wavBlob = _pcmToWav(merged, 16000);
      if (!wavBlob || wavBlob.size < 44) {
        showToast('Recorded audio buffer was empty', 'warning', 2800);
        return;
      }

      const requestId = `req_mic_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
      const abortCtrl = new AbortController();
      this._activeAudioReqId = requestId;
      this._activeAudioAbort = abortCtrl;

      const fd = new FormData();
      fd.append('file', wavBlob, 'microphone.wav');
      fd.append('request_id', requestId);
      fd.append('session_id', this._v3SessionId);
      fd.append('language', 'en');
      console.log(`[SignAI] 🎙️ Sending audio (${(totalLen / 16000).toFixed(2)}s) to /v3/process-audio (${requestId})...`);
      const res = await fetch(`${CFG.API_BASE}/v3/process-audio`, {
        method: 'POST',
        body: fd,
        signal: abortCtrl.signal,
      });
      if (this._userCancelledAudio) return;

      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        showToast(data.message || data.detail || `Speech recognition failed (HTTP ${res.status})`, 'error', 3500);
        return;
      }
      if (data.status === 'SILENCE_NO_SPEECH' || data.vad_has_speech === false) {
        showToast('Microphone audio had no recognizable speech (silence detected)', 'warning', 2800);
        return;
      }
      const transcript = (data?.raw_transcript || '').trim();
      if (data.status === 'COMPLETED' && transcript) {
        console.log(`[SignAI] ✅ V3 VAD + Whisper transcribed: "${transcript}"`);
        this._emitFinal(transcript, true);
      } else {
        showToast('Microphone audio had no recognizable speech', 'warning', 2800);
      }
    } catch (err) {
      if (err?.name === 'AbortError' || this._userCancelledAudio) {
        console.log('[SignAI] Microphone transcription cancelled by user');
        return;
      }
      console.warn('[SignAI] /v3/process-audio transcription error:', err.message);
      showToast(`Speech transcription error: ${err.message}`, 'error', 3200);
    } finally {
      this._activeAudioAbort = null;
      this._activeAudioReqId = null;
      if (this._mediaStream) {
        this._mediaStream.getTracks().forEach(t => t.stop());
        this._mediaStream = null;
      }
      if (this._audioContext) {
        this._audioContext.close().catch(() => {});
        this._audioContext = null;
      }
    }
  }

  async start() {
    if (!this._supported) {
      showToast('Speech capture not supported in this browser — use Upload Speech Audio or text', 'error', 3500);
      return false;
    }
    if (this._active || this._transitioning) return false;
    this._transitioning = true;
    this._startCancelled = false;
    this._userCancelledAudio = false;

    try {
      this._lastFinal = '';
      this._webSpeechHeard = false;
      this._active = true;
      this.onStart?.();

      // Acquire microphone stream cleanly; fail explicitly if permission denied, timed out, or device missing
      const recInit = await this._startAudioRecorder();
      if (!recInit.ok || this._startCancelled || !this._active) {
        this._active = false;
        this.onStop?.();
        if (recInit.reason !== 'cancelled') {
          const mh = $('mic-hint');
          if (mh) mh.textContent = recInit.reason === 'denied' ? 'Microphone permission required' : 'Microphone unavailable';
          const usb = $('user-state-badge');
          if (usb) {
            usb.textContent = recInit.reason === 'denied' ? 'Microphone permission required' : 'Unavailable';
            usb.className = 'user-state-badge state-warn';
          }
          const eb = $('error-banner');
          const et = $('error-banner-text');
          if (et) et.textContent = recInit.message;
          if (eb) eb.hidden = false;
          showToast(recInit.message, recInit.reason === 'denied' ? 'error' : 'warning', 4000);
        }
        return false;
      }

      if (this._rec) {
        try {
          this._rec.start();
        } catch (e) {
          console.warn('[SignAI] WebSpeech start notice:', e.message);
        }
      }
      return true;
    } finally {
      this._transitioning = false;
    }
  }

  async stop() {
    this._startCancelled = true;
    this._active = false;
    clearTimeout(this._silenceTimer);
    this.onStop?.();

    if (this._transitioning) {
      if (this._mediaStream) {
        this._mediaStream.getTracks().forEach(t => t.stop());
        this._mediaStream = null;
      }
      return;
    }
    this._transitioning = true;
    try {
      if (this._lastFinal.trim()) {
        this._emitFinal(this._lastFinal.trim(), true);
        this._lastFinal = '';
      }

      try { this._rec?.stop(); } catch {}
      await this._stopAudioRecorderAndTranscribe();
    } finally {
      this._transitioning = false;
    }
  }

  toggle() { this._active ? this.stop() : this.start(); }
  get isActive()    { return this._active; }
  get isSupported() { return this._supported; }
}

/* ════════════════════════════════════════════════════════════
   SESSION LOG
════════════════════════════════════════════════════════════ */
class SessionLog {
  constructor(listId) {
    this.el     = $(listId);
    this._empty = this.el?.querySelector('.log-empty');
  }
  add(text, gloss) {
    if (!this.el) return;
    if (this._empty) { this._empty.remove(); this._empty = null; }
    const d = document.createElement('div');
    d.className = 'log-item';
    d.innerHTML = `
      <div class="log-original">${this._esc(text)}</div>
      <div class="log-gloss">${this._esc(gloss)}</div>
      <div class="log-time">${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</div>`;
    this.el.prepend(d);
  }
  _esc(s) { return (s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }
}

/* ════════════════════════════════════════════════════════════
   DEMO MODE (offline fallback)
════════════════════════════════════════════════════════════ */
function demoProcess(sentence) {
  const STOP = new Set(['is','am','are','a','an','the','to','of','in','on','at',
    'for','with','and','or','but','if','do','does','have','will','would',
    'could','should','very','really','so','just']);
  const LEMMA = { going:'go',coming:'come',eating:'eat',drinking:'drink',
    running:'run',talking:'talk',helping:'help',learning:'learn',
    loving:'love',liking:'like',sleeping:'sleep' };
  const SPLIT = new Set(['and','but','or','then','because','so']);

  const words = sentence.toLowerCase().replace(/[^\w\s]/g,' ').split(/\s+/);
  let cur = [], chunks = [];
  for (const w of words) {
    if (SPLIT.has(w)) { if (cur.length) chunks.push(cur); cur = []; continue; }
    if (STOP.has(w)) continue;
    cur.push(LEMMA[w] || w);
  }
  if (cur.length) chunks.push(cur);
  if (!chunks.length) chunks = [['hello']];

  const all = chunks.flat();
  return {
    chunks:     chunks.map(c => c.join(' ')),
    all_tokens: all,
    animations: all.map(t => `${t}.glb`),
    urls:       all.map(t => `${CFG.API_BASE}/assets/animations/${t}.glb`),
  };
}

/* ════════════════════════════════════════════════════════════
   SIGN AI APP — Main orchestrator
════════════════════════════════════════════════════════════ */
class SignAIApp {
  constructor() {
    this.avatar   = null;
    this.engine   = null;
    this.speech   = null;
    this.ws       = null;
    this.log      = new SessionLog('log-list');
    this.demoMode = false;
    this._liveMode    = false;
    this._pendingText = '';
    this._wsLatency   = 0;
    this._wsSendTime  = 0;
    this._boot();
  }

  async _boot() {
    if ($('bg-canvas') && !$('bg-canvas').hidden) {
      new ParticleSystem('bg-canvas');
    }
    this.avatar = new AvatarRenderer('avatar-canvas');
    requestAnimationFrame(() => this.avatar?._onResize());
    this.engine = new RealtimeEngine(this.avatar);
    this.engine.onUpdate((cur, total, item) => this._onEngineUpdate(cur, total, item));
    this._setupWS();
    this._setupSpeech();
    this._wireUI();
    // Check API health after a moment
    setTimeout(() => this._checkAPI(), 2000);

    // Auto-translate query parameter if provided (e.g. ?text=hello)
    const urlParams = new URLSearchParams(window.location.search);
    const queryText = urlParams.get('text');
    if (queryText) {
      const tryAuto = () => {
        if (this.avatar?.isReady) {
          const mi = $('manual-input');
          if (mi) mi.value = queryText;
          this._translate(queryText, false);
        } else {
          setTimeout(tryAuto, 400);
        }
      };
      setTimeout(tryAuto, 1000);
    }
  }

  // ── WebSocket ─────────────────────────────────────────────
  _setupWS() {
    this.ws = new WSClient(
      CFG.WS_URL,
      msg  => this._onWSMessage(msg),
      stat => this._onWSStatus(stat)
    );
  }

  _onWSMessage(msg) {
    if (msg.type === 'pong') return;
    if (msg.type === 'error') { showToast(`Server: ${msg.detail}`, 'error'); return; }
    if (msg.type === 'animations') {
      this._wsLatency = Math.round(now() - this._wsSendTime);
      const el = $('latency-val');
      if (el) el.textContent = `${this._wsLatency} ms`;
      const row = $('latency-row');
      if (row) row.hidden = false;
      if (msg.telemetry) {
        this._updateTelemetry(msg.telemetry, msg.truetext, msg.sign_status, msg.translation_mode);
      }
      this._applyAnimations(msg);
    }
  }

  _onWSStatus(stat) {
    const usb = $('user-state-badge');
    if (usb && !this.speech?.isActive) {
      if (stat === 'ws' || stat === 'online') {
        usb.textContent = 'Ready';
        usb.className = 'user-state-badge state-ready';
      } else if (!this.demoMode) {
        usb.textContent = 'Connection unavailable';
        usb.className = 'user-state-badge state-warn';
      }
    }
    const el  = $('api-status');
    if (!el) return;
    const lbl = el.querySelector('.status-label');
    el.className = `status-dot ${stat}`;
    if (lbl) {
      if (stat === 'ws')         lbl.textContent = 'WebSocket Live';
      else if (stat === 'online') lbl.textContent = 'API Online';
      else                        lbl.textContent = 'Reconnecting…';
    }
  }

  // ── Speech ────────────────────────────────────────────────
  _setupSpeech() {
    this.speech = new RealtimeSpeech({
      onInterim: text => this._onInterim(text),
      onFinal:   (text, commit) => this._onFinal(text, commit),
      onStart:   () => this._onSpeechStart(),
      onStop:    () => this._onSpeechStop(),
    });
  }

  _onInterim(text) {
    const si = $('subtitle-interim');
    if (si) si.textContent = ' ' + text;
    const ib = $('interim-badge');
    if (ib) ib.hidden = false;
    const sb = $('subtitle-box');
    if (sb) sb.classList.add('active');
    const cb = $('cursor-blink');
    if (cb) cb.hidden = false;
  }

  _onFinal(text, commit = false) {
    const sf = $('subtitle-final');
    const si = $('subtitle-interim');
    const ib = $('interim-badge');
    if (!commit) {
      // Non-committed partial result — show in subtitle but don't translate yet
      if (sf) sf.textContent = text + ' ';
      if (si) si.textContent = '';
      if (ib) ib.hidden = true;
      // Store as pending so Translate button can pick it up
      this._pendingText = text.trim();
    } else {
      // Committed speech result — ALWAYS translate (live mode or not)
      const finalText = text.trim();
      if (sf) {
        // Append or replace the final text and keep it visible
        if (this._liveMode) {
           sf.textContent = sf.textContent ? sf.textContent.trim() + ' ' + finalText : finalText;
        } else {
           sf.textContent = finalText;
        }
      }
      if (si) si.textContent = '';
      if (ib) ib.hidden = true;
      this._pendingText = '';
      if (finalText) {
        const mi = $('manual-input');
        if (mi && document.activeElement !== mi) mi.value = finalText;
        // In live mode use interrupt for snappier response; otherwise use load
        this._translate(finalText, this._liveMode);
        showToast(`Signing: "${finalText}"`, 'info', 2000);
      }
      
      // Clear subtitle box after 4 seconds of silence
      clearTimeout(this._subtitleClearTimer);
      this._subtitleClearTimer = setTimeout(() => {
        if (sf) sf.textContent = '';
      }, 4000);
    }
  }

  _onSpeechStart() {
    if (this._recTimer) { clearInterval(this._recTimer); this._recTimer = null; }
    const rd = $('rec-duration');
    if (rd) {
      let sec = 0;
      rd.textContent = '00:00';
      rd.hidden = false;
      this._recTimer = setInterval(() => {
        sec += 1;
        const mm = String(Math.floor(sec / 60)).padStart(2, '0');
        const ss = String(sec % 60).padStart(2, '0');
        rd.textContent = `${mm}:${ss}`;
      }, 1000);
    }
    const mb = $('btn-mic');
    if (mb) mb.classList.add('recording');
    const mh = $('mic-hint');
    if (mh) mh.textContent = 'Listening… click to stop';
    const usb = $('user-state-badge');
    if (usb) { usb.textContent = 'Listening'; usb.className = 'user-state-badge state-listening'; }
    const lb = $('listening-bar');
    if (lb) lb.hidden = false;
    const cb = $('cursor-blink');
    if (cb) cb.hidden = false;
  }

  _onSpeechStop() {
    if (this._recTimer) { clearInterval(this._recTimer); this._recTimer = null; }
    const rd = $('rec-duration');
    if (rd) rd.hidden = true;
    const mb = $('btn-mic');
    if (mb) mb.classList.remove('recording');
    const mh = $('mic-hint');
    if (mh) mh.textContent = 'Click the microphone to start speaking';
    const usb = $('user-state-badge');
    if (usb) { usb.textContent = 'Ready'; usb.className = 'user-state-badge state-ready'; }
    const lb = $('listening-bar');
    if (lb) lb.hidden = true;
    const cb = $('cursor-blink');
    if (cb) cb.hidden = true;
    const sb = $('subtitle-box');
    if (sb) sb.classList.remove('active');
    const ib = $('interim-badge');
    if (ib) ib.hidden = true;
  }

  _showErrorBanner(msg) {
    const eb = $('error-banner');
    const et = $('error-banner-text');
    if (et) et.textContent = msg || 'An unexpected error occurred.';
    if (eb) eb.hidden = false;
  }

  _hideErrorBanner() {
    const eb = $('error-banner');
    if (eb) eb.hidden = true;
  }

  _setPlaybackStatus(label, isWarn = false) {
    const pill = $('playback-status-pill');
    if (!pill) return;
    pill.textContent = label;
    pill.className = `status-pill ${isWarn ? 'prov-chip-warn' : 'prov-chip-info'}`;
  }

  // ── Translation ───────────────────────────────────────────
  /**
   * 3-Tier translation strategy (mirrors backend hybrid_service.py):
   *   1. WebSocket (lowest latency – hybrid result from server)
   *   2. POST /process-text (hybrid: phrase → word → fingerspell)
   *   3. POST /t5-gloss/chunks + /get-animations (T5 transformer fallback)
   *   4. demoProcess() (offline demo with no backend)
   */
  async _translate(text, isLive = false) {
    text = text.trim();
    if (!text) return;

    this._hideErrorBanner();
    const recDisp = $('recognized-text-display');
    if (recDisp) recDisp.textContent = text;
    const resEmpty = $('results-empty-state');
    if (resEmpty) resEmpty.hidden = true;
    const usb = $('user-state-badge');
    if (usb && !this.speech?.isActive) {
      usb.textContent = 'Translating';
      usb.className = 'user-state-badge state-processing';
    }
    const ldEl = $('translation-loading');
    if (ldEl) ldEl.hidden = false;
    this._setPlaybackStatus('Translating…');
    this._wsSendTime = now();
    const mode = $('translation-mode-select')?.value || 'ASL_GRAMMATICAL';
    const targetLanguage = $('target-language-select')?.value || 'ISL';
    let data;

    try {
      // ── Tier 1: WebSocket (already connected → hybrid result from server) ────
      if (!this.demoMode && this.ws?.connected) {
        this.ws.sendText(text, mode, targetLanguage);
        return;
      }

      if (!this.demoMode) {
        // ── Tier 2: POST /process-text  (hybrid dataset: phrase→word→spell) ───
        try {
          const experimentalBanzsl = Boolean($('experimental-banzsl-toggle')?.checked);
          const res = await fetch(`${CFG.API_BASE}/process-text`, {
            method:  'POST',
            headers: { 'Content-Type': 'application/json' },
            body:    JSON.stringify({ text, translation_mode: mode, target_language: targetLanguage, experimental_banzsl_fallback: experimentalBanzsl }),
          });
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          const body = await res.json();

          const animations = body.animations || [];
          const urls       = body.urls       || [];
          const all_tokens = body.play_tokens || body.all_tokens || body.tokens || animations.map(f => f.replace(/\.glb$/i, ''));

          data = {
            sentence:           text,
            normalized_text:    body.normalized_text || body.truetext?.cleaned_text || text,
            target_language:    body.target_language || targetLanguage,
            chunks:             body.chunks || [all_tokens.join(' ')],
            all_tokens,
            gloss_tokens:       body.gloss_tokens || all_tokens,
            animations,
            urls,
            sign_status:        body.sign_status || {},
            vocabulary_resolution: body.vocabulary_resolution || [],
            bridgeconn_supported_concepts: body.bridgeconn_supported_concepts || [],
            bridgeconn_motions: body.bridgeconn_motions || {},
            expert_validated:   Boolean(body.expert_validated),
            unsupported_words:  body.unsupported_words || [],
            fingerspelled_words: body.fingerspelled_words || [],
            facial:             body.facial || null,
            question_markers:   body.question_markers || null,
            negation:           body.negation || null,
            sentence_type:      body.sentence_type || null,
            non_manual_markers: body.non_manual_markers || null,
            _source: 'hybrid',
          };

          if (body.telemetry) {
            this._updateTelemetry(body.telemetry, body.truetext, body.sign_status, mode);
          }

          console.log(`[SignAI] ✅ Hybrid /process-text → ${animations.length} animations`);

        } catch (hybridErr) {
          console.warn('[SignAI] /process-text failed, trying T5 fallback:', hybridErr.message);
          this._showErrorBanner(`Translation error: ${hybridErr.message}. Check backend connection.`);

        // ── Tier 3: T5 gloss + animation mapping (original pipeline) ────────
        try {
          const t5Res = await fetch(`${CFG.API_BASE}/t5-gloss/chunks`, {
            method:  'POST',
            headers: { 'Content-Type': 'application/json' },
            body:    JSON.stringify({ sentence: text }),
          });
          if (!t5Res.ok) throw new Error(`T5 HTTP ${t5Res.status}`);
          const t5Body = await t5Res.json();

          // T5 returns upper-case tokens; normalize for animation lookup
          const all_tokens = (t5Body.all_tokens || []).map(t => t.toLowerCase());

          const animRes = await fetch(`${CFG.API_BASE}/get-animations`, {
            method:  'POST',
            headers: { 'Content-Type': 'application/json' },
            body:    JSON.stringify({ gloss: all_tokens.join(' ') }),
          });
          if (!animRes.ok) throw new Error(`Anim HTTP ${animRes.status}`);
          const animBody = await animRes.json();

          data = {
            sentence:   text,
            chunks:     (t5Body.chunks || []).map(c => c.gloss || c),
            all_tokens,
            animations: animBody.animations || [],
            urls:       (animBody.urls || []).map(u => `${CFG.API_BASE}${u}`),
            _source: 't5',
          };

          console.log(`[SignAI] ⚙️  T5 fallback → ${data.animations.length} animations`);

        } catch (t5Err) {
          console.warn('[SignAI] T5 API also failed:', t5Err.message);
          showToast('API unreachable – Demo Mode active', 'info');
          this.demoMode = true;
          this._onWSStatus('offline');
        }
      }
    }

    // ── Tier 4: Offline demo mode ─────────────────────────────────────────────
    if (this.demoMode) {
      data = { sentence: text, ...demoProcess(text), _source: 'demo' };
    }

    if (!data) return;

    this._wsLatency = Math.round(now() - this._wsSendTime);
    const lv = $('latency-val'); if (lv) lv.textContent = `${this._wsLatency} ms`;
    const lr = $('latency-row'); if (lr) lr.hidden = false;

    // Show which tier was used
    const src = data._source;
    if (src === 'hybrid') showToast(`✅ Hybrid match (${data.animations?.length} signs)`, 'success', 2500);
    else if (src === 't5') showToast(`⚙️ T5 pipeline (${data.animations?.length} signs)`, 'info', 2000);

    this._applyAnimations({ ...data, sentence: text, isLive });
    } finally {
      if (ldEl) ldEl.hidden = true;
    }
  }

  _applyAnimations(data) {
    const {
      sentence, chunks, play_tokens, all_tokens, animations, urls, isLive, facial, sign_status, target_language,
      unsupported_words = [], fingerspelled_words = []
    } = data;
    const activeLang = (target_language || $('target-language-select')?.value || 'ASL').toUpperCase();

    // Normalize tokens to lowercase (prefer expanded play_tokens for two-handed ISL fingerspelling)
    const tokens = (play_tokens || all_tokens || []).map(t => String(t).toLowerCase());

    const vocabResMap = {};
    if (Array.isArray(data.vocabulary_resolution)) {
      data.vocabulary_resolution.forEach(item => {
        if (item?.gloss) vocabResMap[String(item.gloss).toLowerCase()] = item;
      });
    }

    const bcMotions = (activeLang === 'ISL' && data.bridgeconn_motions && typeof data.bridgeconn_motions === 'object')
      ? data.bridgeconn_motions
      : null;
    const hasNonAmbBc = Boolean(bcMotions && Object.values(bcMotions).some(m => m && !m.ambiguous));
    const canUseBcQueue = hasNonAmbBc && Array.isArray(data.gloss_tokens) && data.gloss_tokens.length > 0;

    if (!tokens.length && !canUseBcQueue) {
      if (unsupported_words.length) {
        const gs = $('gloss-section'); if (gs) gs.hidden = false;
        this._renderChunks([], [], sign_status, unsupported_words, fingerspelled_words, activeLang);
        showToast(`Unsupported words in ${activeLang}: ${unsupported_words.join(', ')}`, 'warning', 3500);
      } else {
        showToast('No signable words found.', 'warning');
      }
      this._setPlaybackStatus('No Motion', true);
      return;
    }

    let effectiveTokens = tokens;
    let effectiveStatus = sign_status || {};
    let effectiveFingerspelled = fingerspelled_words;
    let effectiveUnsupported = unsupported_words || [];
    let queue;

    if (canUseBcQueue) {
      effectiveTokens = [];
      effectiveStatus = { ...(sign_status || {}) };
      effectiveFingerspelled = [];
      const resolvedByBc = new Set();
      queue = [];

      data.gloss_tokens.forEach(rawG => {
        const g = String(rawG).toLowerCase();
        const vr = vocabResMap[g] || null;
        const bc = bcMotions[g] || null;

        // Priority 1: Verified INCLUDE motion
        if (effectiveStatus[g] === 'verified_isl_include') {
          effectiveTokens.push(g);
          queue.push({
            name: g,
            file: `${g}.glb`,
            url: `${CFG.API_BASE}/api/isl/sign-motion/${g}`,
            status: 'verified_isl_include',
            provenance: vr?.provenance || 'ISL_SOURCE_BACKED',
            sourceLanguage: 'ISL_SOURCE_BACKED',
            expertValidated: Boolean(data.expert_validated && vr?.expert_validated),
            reviewRecord: vr?.review_record || null,
            targetLanguage: activeLang,
          });
          return;
        }

        // Priority 2: BridgeConn dataset-derived motion (skip ambiguous GLASS for auto-playback)
        if (bc && bc.url && !bc.ambiguous) {
          resolvedByBc.add(g);
          effectiveTokens.push(g);
          effectiveStatus[g] = 'bridgeconn_isl_unreviewed';
          vocabResMap[g] = {
            ...(vr || {}),
            gloss: g,
            provenance: bc.provenance || 'ISL_BRIDGECONN_SOURCE_BACKED',
            expert_validated: false,
          };
          queue.push({
            name: g,
            file: `${g}.glb`,
            url: bc.url.startsWith('http') ? bc.url : `${CFG.API_BASE}${bc.url}`,
            status: 'bridgeconn_isl_unreviewed',
            provenance: bc.provenance || 'ISL_BRIDGECONN_SOURCE_BACKED',
            sourceLanguage: 'ISL_SOURCE_BACKED',
            expertValidated: false,
            reviewRecord: null,
            targetLanguage: activeLang,
          });
          return;
        }

        // Skip grammatical metadata markers that have no dataset-backed ISL sign (never fake-fingerspell CAN/WILL/SHOULD/MUST)
        if (vr?.provenance === 'GRAMMATICAL_MARKER_NO_MOTION' || effectiveStatus[g] === 'grammatical_marker_no_motion') {
          return;
        }

        // Priority 3: Experimental BANZSL fingerspelling ONLY when explicitly opted in; otherwise mark unsupported
        const expBanzslEnabled = Boolean($('experimental-banzsl-toggle')?.checked);
        if (expBanzslEnabled && /^[a-z0-9 ]+$/.test(g)) {
          effectiveFingerspelled.push(g);
          for (const ch of g.replace(/\s+/g, '')) {
            const fsTok = `fs:${ch}`;
            effectiveTokens.push(fsTok);
            effectiveStatus[fsTok] = 'fingerspell';
            queue.push({
              name: fsTok,
              file: `${fsTok}.glb`,
              url: `${CFG.API_BASE}/api/isl/fingerspell/${ch}`,
              status: 'fingerspell',
              provenance: 'FINGERSPELLING_REFERENCE_ONLY',
              sourceLanguage: 'BANZSL_REFERENCE',
              expertValidated: false,
              reviewRecord: null,
              targetLanguage: activeLang,
            });
          }
        } else {
          effectiveTokens.push(g);
          queue.push({
            name: g,
            file: `${g}.glb`,
            url: `${CFG.API_BASE}/api/isl/sign-motion/${g}`,
            status: 'unsupported',
            provenance: 'UNSUPPORTED',
            sourceLanguage: null,
            expertValidated: false,
            reviewRecord: null,
            targetLanguage: activeLang,
          });
        }
      });
      effectiveUnsupported = (unsupported_words || []).filter(w => !resolvedByBc.has(String(w).toLowerCase()));
    } else {
      queue = tokens.map((name, i) => {
        const animFile = animations?.[i] || `${name}.glb`;
        const animUrl  = urls?.[i]
          ? (urls[i].startsWith('http') ? urls[i] : `${CFG.API_BASE}${urls[i]}`)
          : `${CFG.API_BASE}${CFG.ANIM_BASE}${animFile}`;
        const isFS = name.startsWith('fs:');
        const vr = vocabResMap[name] || null;
        const legacyStatus = sign_status?.[name] || null;
        const provenance = vr?.provenance || (isFS ? 'FINGERSPELLING_REFERENCE_ONLY' : (legacyStatus === 'verified_isl_include' ? 'ISL_SOURCE_BACKED' : (legacyStatus === 'unsupported' ? 'UNSUPPORTED' : null)));
        const sourceLanguage = isFS ? 'BANZSL_REFERENCE' : (provenance === 'ISL_SOURCE_BACKED' ? 'ISL_SOURCE_BACKED' : null);
        return {
          name,
          file: animFile,
          url: animUrl,
          status: legacyStatus || (isFS ? 'fingerspell' : 'unknown'),
          provenance,
          sourceLanguage,
          expertValidated: Boolean(data.expert_validated && vr?.expert_validated),
          reviewRecord: vr?.review_record || null,
          targetLanguage: activeLang,
        };
      });
    }

    // Render gloss chunks in UI with honest provenance badges and unsupported warning
    const chunkStrs = Array.isArray(chunks)
      ? chunks.map(c => (typeof c === 'string' ? c : (c.gloss || '')))
      : [];
    this._renderChunks(chunkStrs, effectiveTokens, effectiveStatus, effectiveUnsupported, effectiveFingerspelled, activeLang, {
      vocabResMap,
      expertValidated: Boolean(data.expert_validated),
    });

    // Hide empty hint & loading, update normalized English & provenance bar
    const emptyHint = $('avatar-empty-hint');
    if (emptyHint) emptyHint.hidden = true;
    const ldEl = $('translation-loading');
    if (ldEl) ldEl.hidden = true;
    const recDisp = $('recognized-text-display');
    if (recDisp && sentence) recDisp.textContent = sentence;
    const resEmpty = $('results-empty-state');
    if (resEmpty) resEmpty.hidden = true;
    const usb = $('user-state-badge');
    if (usb) {
      if (this.speech?.isActive) {
        usb.textContent = 'Listening';
        usb.className = 'user-state-badge state-listening';
      } else {
        usb.textContent = 'Ready';
        usb.className = 'user-state-badge state-ready';
      }
    }
    const normRow = $('normalized-text-row');
    const normVal = $('normalized-text-val');
    if (normVal && (data.normalized_text || sentence)) {
      normVal.textContent = data.normalized_text || sentence;
      if (normRow) normRow.hidden = false;
    }
    const expChip = $('prov-expert-status');
    if (expChip) {
      expChip.textContent = data.expert_validated ? 'Expert Validated: Yes' : 'Expert Validated: No (Unreviewed)';
    }
    this._setPlaybackStatus(queue.length ? 'Playing' : 'No Motion', queue.length === 0);

    if (isLive) {
      this.engine.append(queue);
    } else {
      this.engine.load(queue);
    }

    this._setPlaybackEnabled(true);
    if (sentence && chunkStrs.length) this.log.add(sentence, chunkStrs.join(' | '));

    // ── Facial expression / NMM grammatical metadata HUD ──────
    const resolvedNmm = this._resolveNmmExpression(data);
    this._lastNmmExpr = resolvedNmm;
    if (resolvedNmm) {
      this.avatar.applyFacialExpression(resolvedNmm);
      this._renderExpression(resolvedNmm);
    }

    // Avatar subtitle ribbon
    const subtitleEl  = $('avatar-subtitle');
    const subtitleTxt = $('avatar-subtitle-text');
    if (subtitleTxt) subtitleTxt.textContent = chunkStrs.join(' → ');
    if (subtitleEl) subtitleEl.hidden = false;
    clearTimeout(this._subtitleTimer);
    this._subtitleTimer = setTimeout(() => { if (subtitleEl) subtitleEl.hidden = true; }, 6000);
  }

  _resolveNmmExpression(data) {
    const qm = data?.question_markers || {};
    const neg = data?.negation || {};
    const stype = String(data?.sentence_type || '').toLowerCase();
    const qType = String(qm.question_type || '').toLowerCase();
    const base = data?.facial || {};
    if (qType === 'wh' || stype === 'wh_question') {
      return { ...base, expression: 'wh_question', display_label: 'WH QUESTION', icon: '❓', intensity: base.intensity ?? 0.75 };
    }
    if (qType === 'yes_no' || stype === 'yes_no_question') {
      return { ...base, expression: 'yes_no_question', display_label: 'YES/NO QUESTION', icon: '🤨', intensity: base.intensity ?? 0.7 };
    }
    if (neg.has_negation) {
      return { ...base, expression: 'negation', display_label: 'NEGATION', icon: '🙅', intensity: base.intensity ?? 0.7 };
    }
    if (stype === 'imperative') {
      return { ...base, expression: 'imperative', display_label: 'IMPERATIVE', icon: '👉', intensity: base.intensity ?? 0.6 };
    }
    return { ...base, expression: 'neutral', display_label: 'NEUTRAL', icon: '😐', intensity: base.intensity ?? 0.3 };
  }

  _resetNmmHud() {
    this._renderExpression({ expression: 'neutral', display_label: 'NEUTRAL', icon: '😐', intensity: 0.3 }, false);
  }

  /**
   * Update the NMM grammatical metadata HUD badge on the avatar canvas.
   * Note: Tahin GLTF has 0 facial morph targets; HUD reflects grammatical metadata only.
   * @param {Object} expr - expression object
   */
  _renderExpression(expr, autoHide = false) {
    if (!expr) return;
    const hud  = $('expr-hud');
    const icon = $('expr-icon');
    const lbl  = $('expr-label');
    const fill = $('expr-bar-fill');
    if (!hud) return;

    const label = expr.display_label || (expr.expression || 'neutral').replace(/_/g, ' ').toUpperCase();
    if (icon) icon.textContent  = expr.icon || '😐';
    if (lbl)  lbl.textContent   = label;
    if (fill) fill.style.width  = `${Math.round((expr.intensity || 0.3) * 100)}%`;

    // Colour-code the HUD border by expression type
    hud.dataset.expr = expr.expression || 'neutral';
    hud.hidden = false;

    // Re-trigger the pop animation
    if (icon) { icon.classList.remove('expr-icon'); void icon.offsetWidth; icon.classList.add('expr-icon'); }

    clearTimeout(this._exprHudTimer);
    if (autoHide) {
      const hideAfterMs = (expr.duration_ms || 600) + 2500;
      this._exprHudTimer = setTimeout(() => { if (hud) hud.hidden = true; }, hideAfterMs);
    }
  }

  // ── UI Rendering ──────────────────────────────────────────
  _renderChunks(chunks, tokens, signStatus = {}, unsupportedWords = [], fingerspelledWords = [], activeLang = 'ISL', provOpts = {}) {
    const section = $('gloss-section');
    if (section) section.hidden = false;

    const lbl = $('gloss-section-label');
    if (lbl) lbl.textContent = `${activeLang} Gloss Chunks`;

    const list = $('chunks-list');
    if (list) {
      list.innerHTML = '';
      chunks.forEach((ch, i) => {
        const row = document.createElement('div');
        row.className = 'chunk-row';
        row.innerHTML = `<span class="chunk-num">#${i + 1}</span>${String(ch).toUpperCase()}`;
        list.appendChild(row);
      });
    }

    const warnEl = $('unsupported-warning');
    if (warnEl) {
      const msgs = [];
      if (fingerspelledWords && fingerspelledWords.length) {
        const fsPrefix = activeLang === 'ISL'
          ? '🔤 OOV words — BANZSL Reference · Experimental fingerspelling fallback (not verified ISL)'
          : `🔤 OOV words fingerspelled (${activeLang} reference)`;
        msgs.push(`${fsPrefix}: ${fingerspelledWords.map(w => w.toUpperCase()).join(', ')}`);
      }
      if (unsupportedWords && unsupportedWords.length) {
        msgs.push(`Sign unavailable — this concept needs a verified ISL motion. (${unsupportedWords.map(w => w.toUpperCase()).join(', ')})`);
      }
      if (msgs.length) {
        warnEl.innerHTML = msgs.join('<br/>');
        warnEl.hidden = false;
      } else {
        warnEl.innerHTML = '';
        warnEl.hidden = true;
      }
    }

    const chips = $('queue-chips');
    if (chips) {
      chips.innerHTML = '';
      tokens.forEach((tok, i) => {
        const c = document.createElement('span');
        const isFS = tok.startsWith('fs:');
        const vr = provOpts.vocabResMap?.[tok] || null;
        const legacySt = signStatus?.[tok] || null;
        const dispInfo = resolveSignProvenanceDisplay(tok, {
          provenance: vr?.provenance || (isFS ? 'FINGERSPELLING_REFERENCE_ONLY' : (legacySt === 'verified_isl_include' ? 'ISL_SOURCE_BACKED' : (legacySt === 'unsupported' ? 'UNSUPPORTED' : null))),
          sourceLanguage: isFS ? 'BANZSL_REFERENCE' : null,
          expertValidated: Boolean(provOpts.expertValidated && vr?.expert_validated),
          reviewRecord: vr?.review_record || null,
          legacyStatus: legacySt,
          targetLanguage: activeLang,
        });
        c.className = `chip ${dispInfo.badgeClass}`;
        const disp = isFS ? tok.slice(3).toUpperCase() : tok.toUpperCase();
        c.innerHTML = `<span class="chip-status-icon">${dispInfo.icon}</span>${disp}`;
        c.title = `${dispInfo.label}: ${dispInfo.tooltip}`;
        c.id = `chip-${i}`;
        chips.appendChild(c);
      });
    }
  }

  _onEngineUpdate(cur, total, item) {
    const bar  = $('anim-progress');
    const fill = $('anim-progress-fill');
    if (bar)  bar.hidden = (total === 0);
    if (fill && total > 0) {
      const pct = this.engine.isPaused && cur >= 0 ? ((cur + 0.5) / total) * 100 : ((cur + 1) / total) * 100;
      fill.style.width = `${Math.max(0, Math.min(pct, 100))}%`;
    }

    const ac = $('anim-current'); if (ac) ac.textContent = cur >= 0 ? Math.min(cur + 1, total) : 0;
    const at = $('anim-total');   if (at) at.textContent = total;

    const pauseBtn = $('pb-pause');
    if (pauseBtn) pauseBtn.classList.toggle('active', Boolean(this.engine.isPaused));

    const np    = $('now-playing');
    const npTxt = $('np-text');
    const formatBadgeSign = (raw) => {
      const clean = raw.startsWith('fs:') ? raw.slice(3).toUpperCase() : raw.toUpperCase();
      const spaced = {
        GOODMORNING: 'GOOD MORNING',
        THANKYOU: 'THANK YOU',
        HOWAREYOU: 'HOW ARE YOU',
        NICETOMEETYOU: 'NICE TO MEET YOU',
      };
      return spaced[clean] || clean;
    };
    if (np) {
      np.hidden = false;
      if (cur >= 0 && cur < total && item) {
        const dispInfo = resolveSignProvenanceDisplay(item.name, {
          provenance: item.provenance,
          sourceLanguage: item.sourceLanguage,
          expertValidated: item.expertValidated,
          reviewRecord: item.reviewRecord,
          legacyStatus: item.status,
          targetLanguage: item.targetLanguage,
        });
        const cleanDisp = formatBadgeSign(item.name);
        const isUnsuppItem = item.provenance === 'UNSUPPORTED' || item.status === 'unsupported';
        if (this.engine.isPaused) {
          if (npTxt) npTxt.textContent = 'Paused';
          np.className = 'now-playing status-paused';
        } else if (isUnsuppItem) {
          if (npTxt) npTxt.textContent = `Unsupported: ${cleanDisp}`;
          np.className = 'now-playing status-paused';
        } else {
          if (npTxt) npTxt.textContent = `Signing: ${cleanDisp}`;
          np.className = 'now-playing status-signing';
        }
        np.title = dispInfo.label;
      } else if (total > 0 && cur >= total && !this.engine.isPlaying) {
        if (npTxt) npTxt.textContent = 'Completed';
        np.className = 'now-playing status-completed';
        np.title = '';
      } else {
        if (npTxt) npTxt.textContent = 'Ready';
        np.className = 'now-playing';
        np.title = '';
      }
    }

    document.querySelectorAll('.chip').forEach((ch, i) => {
      ch.classList.toggle('active', i === cur);
      ch.classList.toggle('done',   i < cur);
    });

    if (this.engine.isPaused) {
      this._setPlaybackStatus('Paused', true);
    } else if (this.engine.isPlaying && cur >= 0 && cur < total) {
      this._setPlaybackStatus('Playing');
    } else if (total > 0 && cur >= total && !this.engine.isPlaying) {
      this._setPlaybackStatus('Completed');
      this._resetNmmHud();
    }
  }

  // ── API health check ──────────────────────────────────────
  async _checkAPI() {
    try {
      const r = await fetch(`${CFG.API_BASE}/`, { signal: AbortSignal.timeout(3000) });
      if (r.ok) {
        this.demoMode = false;
        if (!this.ws?.connected) this._onWSStatus('online');
        console.log('[SignAI] Backend API reachable');
      } else {
        throw new Error(`HTTP ${r.status}`);
      }
    } catch {
      this.demoMode = true;
      this._onWSStatus('offline');
      showToast('Backend offline – Demo Mode active', 'info', 5000);
      console.warn('[SignAI] Backend unreachable, using Demo Mode');
    }
  }

  // ── UI wiring ─────────────────────────────────────────────
  _wireUI() {
    // Mic button
    $('btn-mic')?.addEventListener('click', () => {
      if (!this.speech.isSupported) { showToast('Mic not supported — use Chrome/Edge', 'error'); return; }
      this.speech.toggle();
    });

    // Live mode toggle
    const liveToggle = $('live-toggle');
    liveToggle?.addEventListener('click', () => {
      this._liveMode = !this._liveMode;
      liveToggle.classList.toggle('active', this._liveMode);
      liveToggle.setAttribute('aria-pressed', String(this._liveMode));
      const ll  = $('live-label');
      const rtb = $('rt-badge');
      if (ll) ll.textContent = this._liveMode ? 'Live Mode ON' : 'Live Mode OFF';
      if (rtb) rtb.hidden = !this._liveMode;

      // Sync speech recogniser timing
      this.speech.setLiveMode(this._liveMode);

      if (this._liveMode) {
        // Turn ON: start mic, flush any pending text right away
        showToast('🎤 Live Mode ON – speak and avatar signs instantly!', 'live', 3000);
        this.speech.start();
        $('btn-mic')?.classList.add('recording');
        $('mic-hint') && ($('mic-hint').textContent = 'Listening…');
        const lb = $('listening-bar'); if (lb) lb.hidden = false;
        console.log('[SignAI] Live Mode ON – silence timer: 200ms per word');
      } else {
        // Turn OFF: stop mic, stop avatar animation queue
        showToast('Live Mode OFF', 'info', 2000);
        this.speech.stop();
        this.engine.stop();
        $('btn-mic')?.classList.remove('recording');
        console.log('[SignAI] Live Mode OFF');
      }
    });

    // Translate button
    $('btn-translate')?.addEventListener('click', () => {
      const manualVal   = ($('manual-input')?.value || '').trim();
      const subtitleVal = ($('subtitle-final')?.textContent || '').trim();
      const interimVal  = ($('subtitle-interim')?.textContent || '').trim();
      // Prefer manual input, then committed subtitle, then pending speech, then interim
      const text = manualVal || subtitleVal || this._pendingText || interimVal;
      if (!text) { showToast('Type or speak something first', 'error'); return; }
      this._translate(text, false);
      const mi = $('manual-input'); if (mi) mi.value = '';
      const sf = $('subtitle-final');   if (sf) sf.textContent = '';
      const si = $('subtitle-interim'); if (si) si.textContent = '';
      this._pendingText = '';
    });

    // Clear button
    $('btn-clear')?.addEventListener('click', () => {
      const mi = $('manual-input'); if (mi) mi.value = '';
      const sf = $('subtitle-final'); if (sf) sf.textContent = '';
      const si = $('subtitle-interim'); if (si) si.textContent = '';
      const gs = $('gloss-section'); if (gs) gs.hidden = true;
      const uw = $('unsupported-warning'); if (uw) { uw.innerHTML = ''; uw.hidden = true; }
      const as = $('avatar-subtitle'); if (as) as.hidden = true;
      const aus = $('audio-upload-status'); if (aus) { aus.textContent = ''; aus.hidden = true; }
      const recDisp = $('recognized-text-display');
      if (recDisp) recDisp.innerHTML = '<span class="muted-placeholder">No input translated yet.</span>';
      const normRow = $('normalized-text-row');
      if (normRow) normRow.hidden = true;
      const resEmpty = $('results-empty-state');
      if (resEmpty) resEmpty.hidden = false;
      this._setPlaybackStatus('Ready');
      const np = $('now-playing'); const npTxt = $('np-text');
      if (np) np.className = 'now-playing';
      if (npTxt) npTxt.textContent = 'Ready';
      const usb = $('user-state-badge');
      if (usb && !this.speech?.isActive) { usb.textContent = 'Ready'; usb.className = 'user-state-badge state-ready'; }
      this.speech.cancelPendingAudio?.();
      this.engine.stop();
      this._setPlaybackEnabled(false);
    });

    // Audio Upload (WAV, MP3, M4A, WebM, OGG, FLAC -> Speech-to-Text -> ISL Avatar)
    $('btn-upload-audio')?.addEventListener('click', () => $('audio-file-input')?.click());
    $('audio-file-input')?.addEventListener('change', async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      await this._handleAudioUpload(file);
      e.target.value = '';
    });

    // Enter → translate (Shift+Enter allows newline)
    $('manual-input')?.addEventListener('keydown', e => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        $('btn-translate')?.click();
      }
    });

    // Playback controls
    $('pb-play')?.addEventListener('click',   () => { this._setPlaybackStatus('Playing'); this.engine.play(); });
    $('pb-pause')?.addEventListener('click',  () => {
      if (this.engine.isPlaying) { this.engine.pause(); this._setPlaybackStatus('Paused', true); }
      else { this.engine.play(); this._setPlaybackStatus('Playing'); }
    });
    $('pb-stop')?.addEventListener('click',   () => { this.speech.cancelPendingAudio?.(); this.engine.stop(); this._setPlaybackStatus('Stopped / Cancelled', true); this._resetNmmHud(); const np = $('now-playing'); const npTxt = $('np-text'); if (np) np.className = 'now-playing'; if (npTxt) npTxt.textContent = 'Ready'; });
    $('pb-replay')?.addEventListener('click', () => { this._setPlaybackStatus('Replaying'); if (this._lastNmmExpr) this._renderExpression(this._lastNmmExpr); this.engine.replay(); });

    // Error banner dismiss, Theme toggle, How It Works & About modals
    $('error-dismiss')?.addEventListener('click', () => this._hideErrorBanner());
    const savedTheme = localStorage.getItem('signai_theme');
    if (savedTheme === 'slate') document.body.classList.add('theme-slate');
    $('btn-theme')?.addEventListener('click', () => {
      const isSlate = document.body.classList.toggle('theme-slate');
      localStorage.setItem('signai_theme', isSlate ? 'slate' : 'navy');
    });
    // Primary view switching (Translator / How It Works / About)
    const switchView = (viewName) => {
      const views = {
        translator: $('view-translator'),
        'how-it-works': $('view-how-it-works'),
        about: $('view-about'),
      };
      Object.entries(views).forEach(([k, el]) => {
        if (el) el.hidden = k !== viewName;
      });
      document.querySelectorAll('.nav-link, .mobile-nav-link').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.view === viewName);
      });
      const drawer = $('mobile-nav-drawer');
      if (drawer) drawer.hidden = true;
      $('mobile-menu-btn')?.setAttribute('aria-expanded', 'false');
      if (viewName === 'translator') {
        requestAnimationFrame(() => window.dispatchEvent(new Event('resize')));
      }
      window.scrollTo({ top: 0, behavior: 'smooth' });
    };

    $('nav-home')?.addEventListener('click', () => switchView('translator'));
    $('nav-how-it-works')?.addEventListener('click', () => switchView('how-it-works'));
    $('nav-about')?.addEventListener('click', () => switchView('about'));
    $('brand-logo')?.addEventListener('click', (e) => { e.preventDefault(); switchView('translator'); });
    $('btn-go-translator-from-how')?.addEventListener('click', () => switchView('translator'));
    $('btn-go-translator-from-about')?.addEventListener('click', () => switchView('translator'));
    document.querySelectorAll('.mobile-nav-link').forEach(btn => {
      btn.addEventListener('click', () => switchView(btn.dataset.view || 'translator'));
    });

    // Mobile menu drawer
    $('mobile-menu-btn')?.addEventListener('click', () => {
      const drawer = $('mobile-nav-drawer');
      if (!drawer) return;
      const open = drawer.hidden;
      drawer.hidden = !open;
      $('mobile-menu-btn')?.setAttribute('aria-expanded', String(open));
    });

    // Settings popover
    const settingsBtn = $('btn-settings');
    const settingsPop = $('settings-popover');
    const closeSettings = () => {
      if (settingsPop) settingsPop.hidden = true;
      settingsBtn?.setAttribute('aria-expanded', 'false');
    };
    settingsBtn?.addEventListener('click', (e) => {
      e.stopPropagation();
      if (!settingsPop) return;
      const open = settingsPop.hidden;
      settingsPop.hidden = !open;
      settingsBtn.setAttribute('aria-expanded', String(open));
    });
    $('settings-close')?.addEventListener('click', closeSettings);
    document.addEventListener('click', (e) => {
      if (settingsPop && !settingsPop.hidden && !settingsPop.contains(e.target) && !settingsBtn?.contains(e.target)) {
        closeSettings();
      }
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') closeSettings();
    });

    // Speed slider
    $('speed-slider')?.addEventListener('input', e => {
      const v = parseFloat(e.target.value);
      const sv = $('speed-val'); if (sv) sv.textContent = `${v}×`;
      this.engine.setSpeed(v);
    });

    // Crossfade slider
    $('blend-slider')?.addEventListener('input', e => {
      const v = parseFloat(e.target.value);
      const bv = $('blend-val'); if (bv) bv.textContent = `${v}s`;
      this.avatar.setCrossfade(v);
    });

    // Nav pills
    $('nav-demo')?.addEventListener('click', () => {
      this.demoMode = true;
      $('nav-demo')?.classList.add('active');
      $('nav-live')?.classList.remove('active');
      $('nav-dataset')?.classList.remove('active');
      showToast('Demo Mode ON (no backend required)', 'info');
    });
    $('nav-live')?.addEventListener('click', () => {
      this.demoMode = false;
      $('nav-live')?.classList.add('active');
      $('nav-demo')?.classList.remove('active');
      $('nav-dataset')?.classList.remove('active');
      this._checkAPI();
    });
    $('nav-dataset')?.addEventListener('click', () => {
      const modal = $('dataset-modal');
      if (modal) {
        modal.hidden = false;
        this._loadDatasetDashboard();
      }
    });

    $('nav-recognizer')?.addEventListener('click', () => {
      const modal = $('recognizer-modal');
      if (modal) {
        modal.hidden = false;
        this._loadISLStatus();
      }
    });
    $('recognizer-modal-close')?.addEventListener('click', () => {
      this._stopWebcamRecognizer();
      const modal = $('recognizer-modal');
      if (modal) modal.hidden = true;
    });
    $('recognizer-modal')?.addEventListener('click', e => {
      if (e.target.id === 'recognizer-modal') {
        this._stopWebcamRecognizer();
        $('recognizer-modal').hidden = true;
      }
    });
    $('btn-tab-webcam')?.addEventListener('click', () => this._setRecognizerTab('webcam'));
    $('btn-tab-upload')?.addEventListener('click', () => this._setRecognizerTab('upload'));
    $('rec-model-version-select')?.addEventListener('change', e => this._switchISLModel(e.target.value));
    $('rec-conf-threshold')?.addEventListener('input', e => {
      const lbl = $('rec-conf-threshold-val');
      if (lbl) lbl.textContent = `${e.target.value}%`;
    });
    $('btn-webcam-start')?.addEventListener('click', () => this._startWebcamRecognizer());
    $('btn-webcam-stop')?.addEventListener('click', () => this._stopWebcamRecognizer());
    $('btn-webcam-clear')?.addEventListener('click', () => {
      this._webcamTranscriptTokens = [];
      const tEl = $('rec-sign-transcript');
      if (tEl) tEl.textContent = 'Transcript cleared…';
      const sendBtn = $('btn-send-transcript-avatar');
      if (sendBtn) sendBtn.hidden = true;
      if (this._webcamWS && this._webcamWS.readyState === WebSocket.OPEN) {
        this._webcamWS.send(JSON.stringify({ type: 'reset' }));
      }
    });
    $('btn-send-transcript-avatar')?.addEventListener('click', () => {
      const words = (this._webcamTranscriptTokens || []).join(' ').trim();
      if (words) {
        this._stopWebcamRecognizer();
        const modal = $('recognizer-modal');
        if (modal) modal.hidden = true;
        if ($('target-language-select')) $('target-language-select').value = 'ISL';
        this._translate(words, false);
      }
    });
    $('btn-run-recognize')?.addEventListener('click', () => this._runSignRecognition());
    $('btn-play-recognized')?.addEventListener('click', () => {
      if (this._lastRecognizedSign && this._lastRecognizedSign !== 'UNKNOWN') {
        const modal = $('recognizer-modal');
        if (modal) modal.hidden = true;
        if ($('target-language-select')) $('target-language-select').value = 'ISL';
        this._translate(this._lastRecognizedSign, false);
      }
    });

    $('nav-debug')?.addEventListener('click', () => {
      const active = this.avatar?.toggleDebugMode();
      $('nav-debug')?.classList.toggle('active', !!active);
    });

    $('nav-telemetry')?.addEventListener('click', () => {
      const modal = $('telemetry-modal');
      if (modal) modal.hidden = false;
    });
    $('telemetry-modal-close')?.addEventListener('click', () => {
      const modal = $('telemetry-modal');
      if (modal) modal.hidden = true;
    });
    $('telemetry-modal')?.addEventListener('click', e => {
      if (e.target.id === 'telemetry-modal') $('telemetry-modal').hidden = true;
    });

    $('modal-close')?.addEventListener('click', () => {
      const modal = $('dataset-modal');
      if (modal) modal.hidden = true;
    });
    $('dataset-modal')?.addEventListener('click', e => {
      if (e.target.id === 'dataset-modal') $('dataset-modal').hidden = true;
    });
    window.addEventListener('keydown', e => {
      if (e.key === 'Escape') {
        const modal = $('dataset-modal');
        if (modal && !modal.hidden) modal.hidden = true;
        const telemModal = $('telemetry-modal');
        if (telemModal && !telemModal.hidden) telemModal.hidden = true;
        const recModal = $('recognizer-modal');
        if (recModal && !recModal.hidden) {
          this._stopWebcamRecognizer();
          recModal.hidden = true;
        }
      }
    });


    // Quick reference chips -> click to trigger sign immediately
    document.querySelectorAll('.ref-item').forEach(item => {
      item.style.cursor = 'pointer';
      item.addEventListener('click', () => {
        const word = item.querySelector('.ref-word')?.textContent?.trim() || '';
        const cleanWord = word.split('/')[0].trim().toLowerCase();
        if (cleanWord) {
          const mi = $('manual-input');
          if (mi) mi.value = cleanWord;
          this._translate(cleanWord, false);
        }
      });
    });
  }

    _updateTelemetry(telemetry, truetext, signStatus, mode = 'ASL_GRAMMATICAL', provider = 'local_whisper') {
    if (!telemetry) return;
    this.lastTelemetry = telemetry;

    const latTotal = $('telem-latency-total');
    if (latTotal) latTotal.textContent = `${telemetry.total_latency_ms || '0'} ms`;

    const provBadge = $('telem-provider-badge');
    if (provBadge) {
      provBadge.textContent = provider === 'azure_speech' ? 'Azure Speech SDK' : 'Local Whisper (Offline)';
    }

    const ttBadge = $('telem-truetext-badge');
    if (ttBadge) {
      if (truetext?.has_corrections) {
        ttBadge.textContent = `Cleaned (${truetext.disfluencies_removed?.length || 0} fillers, ${truetext.repetitions_removed?.length || 0} repeats)`;
        ttBadge.className = 'tsb-val text-amber';
      } else {
        ttBadge.textContent = 'Active & Ready';
        ttBadge.className = 'tsb-val text-success';
      }
    }

    // Populate each stage card in timeline
    if (Array.isArray(telemetry.stages)) {
      for (const stg of telemetry.stages) {
        if (stg.stage_id === 'STAGE_1_AUDIO_CAPTURED') {
          const chip = $('stg-1-status'); if (chip) { chip.textContent = stg.status.toUpperCase(); chip.className = 'stage-status-chip chip-success'; }
          const det = $('stg-1-details');
          if (det) det.textContent = `Format: ${stg.details?.format || '.wav'} | Size: ${stg.details?.size_bytes || 0} bytes | Duration: ~${stg.details?.estimated_duration_sec || 0}s @ ${stg.details?.sample_rate_hz || 16000}Hz`;
        } else if (stg.stage_id === 'STAGE_2_SPEECH_RECOGNITION') {
          const chip = $('stg-2-status'); if (chip) { chip.textContent = stg.status.toUpperCase(); chip.className = 'stage-status-chip chip-success'; }
          const det = $('stg-2-details');
          if (det) det.textContent = `Provider: ${stg.details?.provider || 'local_whisper'} (${stg.latency_ms}ms, conf: ${stg.details?.confidence || 1.0})\nRaw: "${stg.details?.raw_transcript || ''}"`;
        } else if (stg.stage_id === 'STAGE_3_TRUETEXT_NORMALIZATION') {
          const chip = $('stg-3-status'); if (chip) { chip.textContent = stg.status.toUpperCase(); chip.className = 'stage-status-chip chip-success'; }
          const det = $('stg-3-details');
          if (det) {
            const fillers = stg.details?.disfluencies_removed?.length ? `Removed Fillers: [${stg.details.disfluencies_removed.join(', ')}]\n` : '';
            const reps = stg.details?.repetitions_removed?.length ? `Removed Repeats: [${stg.details.repetitions_removed.join(', ')}]\n` : '';
            det.textContent = `${fillers}${reps}Normalized Transcript: "${stg.details?.cleaned_text || ''}"`;
          }
        } else if (stg.stage_id === 'STAGE_4_CONTEXT_TRANSLATION') {
          const chip = $('stg-4-status'); if (chip) { chip.textContent = stg.status.toUpperCase(); chip.className = 'stage-status-chip chip-success'; }
          const det = $('stg-4-details');
          if (det) det.textContent = `Mode: ${stg.details?.mode || mode}\nGloss Sequence: ${stg.details?.gloss_sequence || ''}\nTokens: [${(stg.details?.tokens || []).join(', ')}]`;
        } else if (stg.stage_id === 'STAGE_5_ASSET_VERIFICATION') {
          const chip = $('stg-5-status'); if (chip) {
            chip.textContent = stg.status.toUpperCase();
            chip.className = stg.status === 'success' ? 'stage-status-chip chip-success' : 'stage-status-chip chip-warning';
          }
          const det = $('stg-5-details');
          if (det && Array.isArray(stg.details?.assets)) {
            const lines = stg.details.assets.map(a => `• ${a.token.toUpperCase()}: ${a.status} (Vid: ${a.reference_video || 'none'}, Space: ${a.signing_space})`);
            det.textContent = lines.join('\n');
          }
        } else if (stg.stage_id === 'STAGE_6_AVATAR_DISPATCH') {
          const chip = $('stg-6-status'); if (chip) { chip.textContent = stg.status.toUpperCase(); chip.className = 'stage-status-chip chip-success'; }
          const det = $('stg-6-details');
          if (det) det.textContent = `Animations Queued: ${(stg.details?.animations || []).join(', ')}\nEst. Playback: ${stg.details?.estimated_playback_ms || 0}ms | Frontal Z > +0.15m enforced`;
        }
      }
    }
  }

  async _handleAudioUpload(file) {
    const statusEl = $('audio-upload-status');
    const provider = $('speech-provider-select')?.value || 'local_whisper';
    const setStatus = (msg, isError = false) => {
      if (!statusEl) return;
      statusEl.hidden = false;
      statusEl.textContent = msg;
      statusEl.classList.toggle('error', isError);
    };

    if (!file || file.size < 44) {
      setStatus('Audio file is empty or too short (< 44 bytes).', true);
      showToast('Empty or invalid audio file', 'warning', 3000);
      return;
    }
    setStatus(`Transcribing "${file.name}" (${(file.size / 1024).toFixed(1)} KB)...`, false);
    const fd = new FormData();
    fd.append('file', file);
    try {
      const resp = await fetch(`${CFG.API_BASE}/speech-to-text?provider=${encodeURIComponent(provider)}`, {
        method: 'POST',
        body: fd,
      });
      const body = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        const msg = body.detail || `Audio error (HTTP ${resp.status})`;
        setStatus(msg, true);
        showToast(msg, 'error', 4000);
        return;
      }
      const transcript = (body.text || '').trim();
      if (!transcript) {
        setStatus('Audio decoded, but no speech detected.', true);
        showToast('No speech detected in uploaded audio', 'warning', 3000);
        return;
      }
      setStatus(`✓ "${file.name}" → "${transcript}" (${body.conversion_backend || body.source_format || 'decoded'})`, false);
      const sf = $('subtitle-final'); if (sf) sf.textContent = transcript;
      const mi = $('manual-input'); if (mi) mi.value = transcript;
      await this._translate(transcript, false);
    } catch (err) {
      const msg = `Upload failed: ${err.message}`;
      setStatus(msg, true);
      showToast(msg, 'error', 3500);
    }
  }

  _setPlaybackEnabled(on) {
    ['pb-play', 'pb-pause', 'pb-stop', 'pb-replay'].forEach(id => {
      const el = $(id); if (el) el.disabled = !on;
    });
  }

  async _loadDatasetDashboard() {
    const loading = $('dash-loading');
    const content = $('dash-content');
    if (loading) loading.hidden = false;
    if (content) content.hidden = true;

    try {
      const resp = await fetch(`${CFG.API_BASE}/api/dataset-dashboard`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();

      if ($('dash-total-vids')) $('dash-total-vids').textContent = data.total_verified_videos || 74;
      if ($('dash-unique-signs')) $('dash-unique-signs').textContent = data.unique_vocabulary_labels || 61;
      if ($('dash-categories-count')) $('dash-categories-count').textContent = data.total_categories || 14;
      if ($('dash-duplicates')) $('dash-duplicates').textContent = data.duplicate_count ?? 0;
      if ($('dash-missing-count')) $('dash-missing-count').textContent = data.missing_vocabulary_count || 105;

      const splits = data.signer_disjoint_splits || {};
      if ($('dash-train-samples')) $('dash-train-samples').textContent = splits.train_samples || 17;
      if ($('dash-val-samples')) $('dash-val-samples').textContent = splits.validation_samples || 7;
      if ($('dash-test-samples')) $('dash-test-samples').textContent = splits.test_samples || 50;

      const readiness = data.training_readiness || {};
      if ($('dash-model-classes')) $('dash-model-classes').textContent = readiness.num_classes || 61;

      // Category breakdown
      const catContainer = $('category-bars');
      if (catContainer && data.videos_per_category) {
        catContainer.innerHTML = '';
        const cats = data.videos_per_category;
        const maxVal = Math.max(...Object.values(cats), 1);
        for (const [cat, count] of Object.entries(cats)) {
          const pct = Math.round((count / maxVal) * 100);
          const cleanName = cat.replace(/^[A-Z]_/, '').replace(/_/g, ' ');
          const row = document.createElement('div');
          row.className = 'cat-row';
          row.innerHTML = `
            <div class="cat-row-header">
              <span>${cat.split('_')[0]}. ${cleanName}</span>
              <strong>${count} videos</strong>
            </div>
            <div class="cat-bar-bg">
              <div class="cat-bar-fill" style="width: ${pct}%"></div>
            </div>
          `;
          catContainer.appendChild(row);
        }
      }

      // Licenses
      const licContainer = $('dash-licenses-list');
      if (licContainer && data.licenses) {
        licContainer.innerHTML = '';
        data.licenses.forEach(lic => {
          const item = document.createElement('div');
          item.className = 'lic-item';
          item.innerHTML = `
            <div><strong>${lic.dataset_name || 'Dataset'}</strong> &bull; <code>${lic.license_type || 'License'}</code></div>
            <div class="lic-terms">${lic.terms_summary || ''}</div>
          `;
          licContainer.appendChild(item);
        });
      }

      if (loading) loading.hidden = true;
      if (content) content.hidden = false;
    } catch (err) {
      console.warn('[SignAI] Failed to fetch dataset dashboard:', err);
      if (loading) {
        loading.innerHTML = `<p style="color:var(--clr-amber)">Unable to load live metrics: ${err.message}. Showing cached view.</p>`;
      }
      if (content) content.hidden = false;
    }
  }

  async _loadISLStatus() {
    const infoEl = $('rec-model-info');
    if (!infoEl) return;
    try {
      const resp = await fetch(`${CFG.API_BASE}/api/isl/status`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const d = await resp.json();
      const bm = d.best_model || {};
      const sel = $('rec-model-version-select');
      if (sel && d.active_model_version) sel.value = d.active_model_version;
      if (d.classifier_ready && bm.experiment) {
        const ver = (d.active_model_version || 'v2').toUpperCase();
        infoEl.textContent =
          `Active ISL Model [${ver}]: ${bm.experiment} (${bm.input_dim || 360}-dim ${bm.feature_set || 'hands_pose'}) | ` +
          `Vocab: ${d.vocab_count} | Held-Out Test Top-1: ${(bm.test_top1_acc * 100).toFixed(2)}% ` +
          `(Top-5: ${(bm.test_top5_acc * 100).toFixed(2)}%) | Macro-F1: ${(bm.macro_f1 * 100).toFixed(2)}% | ` +
          `Model Latency: ${bm.single_sample_latency_ms}ms`;
      } else {
        infoEl.textContent = `ISL Status: ${d.status} | Classes: ${d.vocab_count || 0} | Classifier ready: ${d.classifier_ready}`;
      }
    } catch (err) {
      infoEl.textContent = `Unable to query /api/isl/status: ${err.message}`;
    }
  }

  _setRecognizerTab(tab) {
    const isWebcam = tab === 'webcam';
    const wPanel = $('rec-webcam-panel');
    const uPanel = $('rec-upload-panel');
    const wBtn = $('btn-tab-webcam');
    const uBtn = $('btn-tab-upload');
    if (wPanel) wPanel.hidden = !isWebcam;
    if (uPanel) uPanel.hidden = isWebcam;
    if (wBtn) wBtn.className = isWebcam ? 'btn btn-primary' : 'btn btn-ghost';
    if (uBtn) uBtn.className = isWebcam ? 'btn btn-ghost' : 'btn btn-primary';
    if (!isWebcam) this._stopWebcamRecognizer();
  }

  async _switchISLModel(version) {
    try {
      const resp = await fetch(`${CFG.API_BASE}/api/isl/select-model`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_version: version }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      await this._loadISLStatus();
      showToast(`Switched ISL model to ${data.active_version?.toUpperCase()}`, 'success');
    } catch (err) {
      showToast(`Model switch failed: ${err.message}`, 'error');
    }
  }

  async _startWebcamRecognizer() {
    if (this._webcamRunning) return;
    const videoEl = $('rec-webcam-video');
    const canvasEl = $('rec-webcam-canvas');
    const statusEl = $('rec-webcam-status');
    const startBtn = $('btn-webcam-start');
    const stopBtn = $('btn-webcam-stop');
    if (!videoEl || !canvasEl) return;

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      if (statusEl) statusEl.textContent = 'Camera API Unsupported';
      showToast('Webcam capture is not supported in this browser', 'error');
      return;
    }

    try {
      if (statusEl) statusEl.textContent = 'Starting Camera…';
      if (startBtn) startBtn.disabled = true;
      if (stopBtn) stopBtn.disabled = false;
      const gumPromise = navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 320 }, height: { ideal: 240 }, facingMode: 'user' },
        audio: false,
      });
      const timeoutPromise = new Promise((_, rej) =>
        setTimeout(() => rej(Object.assign(new Error('Camera permission/device timed out'), { name: 'TimeoutError' })), 6000)
      );
      this._webcamStream = await Promise.race([gumPromise, timeoutPromise]);
      videoEl.srcObject = this._webcamStream;
      await videoEl.play();

      const wsUrl = `${_WS_BASE}/ws/isl-webcam`;
      this._webcamWS = new WebSocket(wsUrl);
      this._webcamInFlight = false;
      this._webcamRunning = true;
      this._webcamTranscriptTokens = this._webcamTranscriptTokens || [];
      if (startBtn) startBtn.disabled = true;
      if (stopBtn) stopBtn.disabled = false;
      if (statusEl) statusEl.textContent = 'Connecting WS…';

      this._webcamWS.onopen = () => {
        if (statusEl) statusEl.textContent = 'LIVE';
        const ctx = canvasEl.getContext('2d');
        const sendNextFrame = () => {
          if (!this._webcamRunning || !this._webcamWS || this._webcamWS.readyState !== WebSocket.OPEN) return;
          if (!this._webcamInFlight && videoEl.readyState >= 2) {
            ctx.drawImage(videoEl, 0, 0, canvasEl.width, canvasEl.height);
            const dataUrl = canvasEl.toDataURL('image/jpeg', 0.75);
            const thr = Number($('rec-conf-threshold')?.value || 45) / 100.0;
            const mv = $('rec-model-version-select')?.value || 'v2';
            this._webcamInFlight = true;
            this._webcamWS.send(JSON.stringify({
              type: 'frame',
              image: dataUrl,
              confidence_threshold: thr,
              model_version: mv,
            }));
          }
          if (this._webcamRunning) {
            this._webcamTimer = setTimeout(sendNextFrame, 60);
          }
        };
        sendNextFrame();
      };

      this._webcamWS.onmessage = evt => {
        this._webcamInFlight = false;
        try {
          const d = JSON.parse(evt.data);
          if (d.type === 'error') {
            if (statusEl) statusEl.textContent = `Error: ${d.detail}`;
            return;
          }
          if (d.type !== 'prediction') return;

          const handBadge = $('rec-webcam-hand-badge');
          if (handBadge) {
            handBadge.textContent = d.hand_detected ? 'Hands: Detected' : 'Hands: None';
            handBadge.style.color = d.hand_detected ? 'var(--clr-green)' : 'var(--clr-amber)';
          }
          const metricsEl = $('rec-webcam-metrics');
          if (metricsEl) {
            metricsEl.textContent =
              `Buffer: ${d.buffer_frames || 0}/${d.max_frames || 64} | ` +
              `FPS: ${(d.effective_fps || 0).toFixed(1)} | ` +
              `Pipeline: ${d.pipeline_latency_ms || 0}ms ` +
              `(MP: ${d.extract_latency_ms || 0}ms, Model: ${d.model_latency_ms || 0}ms)`;
          }

          const stableEl = $('rec-webcam-stable-sign');
          const stableSign = (d.stabilized_sign || 'UNKNOWN').toUpperCase();
          const stableConf = ((d.stabilized_confidence || 0) * 100).toFixed(1);
          if (stableEl) {
            stableEl.textContent = stableSign === 'UNKNOWN' ? 'UNKNOWN (Uncertain)' : `${stableSign} (${stableConf}%)`;
            stableEl.style.color = stableSign === 'UNKNOWN' ? 'var(--clr-amber)' : 'var(--clr-green)';
          }
          const rawEl = $('rec-webcam-raw-info');
          if (rawEl) {
            rawEl.textContent = `Raw window: ${(d.raw_top_sign || '–').toUpperCase()} | Conf: ${((d.confidence || 0) * 100).toFixed(1)}% | ${d.status || ''}`;
          }

          const top5El = $('rec-webcam-top5');
          if (top5El && Array.isArray(d.top_5)) {
            top5El.innerHTML = '';
            d.top_5.forEach(item => {
              const span = document.createElement('span');
              span.className = 'chip prov-dataset-unreviewed';
              span.textContent = `${item.sign.toUpperCase()} (${(item.confidence * 100).toFixed(1)}%)`;
              top5El.appendChild(span);
            });
          }

          if (stableSign !== 'UNKNOWN') {
            const last = this._webcamTranscriptTokens[this._webcamTranscriptTokens.length - 1];
            if (last !== stableSign) {
              this._webcamTranscriptTokens.push(stableSign);
              const tEl = $('rec-sign-transcript');
              if (tEl) tEl.textContent = this._webcamTranscriptTokens.join(' ');
              const sendBtn = $('btn-send-transcript-avatar');
              if (sendBtn) sendBtn.hidden = false;
            }
          }
        } catch (_) {}
      };

      this._webcamWS.onerror = () => {
        this._webcamInFlight = false;
        if (statusEl) statusEl.textContent = 'WS Error';
        showToast('Webcam WebSocket connection error', 'error');
      };

      this._webcamWS.onclose = () => {
        this._webcamInFlight = false;
        if (this._webcamRunning && statusEl) statusEl.textContent = 'Disconnected';
      };
    } catch (err) {
      const name = err?.name || '';
      const errLabel = (name === 'NotAllowedError' || name === 'PermissionDeniedError')
        ? 'Permission Denied'
        : ((name === 'NotFoundError' || name === 'DevicesNotFoundError')
            ? 'No Camera Found'
            : (name === 'TimeoutError' ? 'Camera Timed Out' : 'Camera Error'));
      if (statusEl) statusEl.textContent = errLabel;
      showToast(`${errLabel}: ${err.message}`, 'error', 4000);
      this._stopWebcamRecognizer(true);
    }
  }

  _stopWebcamRecognizer(preserveStatus = false) {
    this._webcamRunning = false;
    this._webcamInFlight = false;
    if (this._webcamTimer) {
      clearTimeout(this._webcamTimer);
      this._webcamTimer = null;
    }
    if (this._webcamWS) {
      try { this._webcamWS.close(); } catch (_) {}
      this._webcamWS = null;
    }
    if (this._webcamStream) {
      this._webcamStream.getTracks().forEach(t => t.stop());
      this._webcamStream = null;
    }
    const videoEl = $('rec-webcam-video');
    if (videoEl) videoEl.srcObject = null;
    const statusEl = $('rec-webcam-status');
    if (statusEl && !preserveStatus) statusEl.textContent = 'Camera OFF';
    const startBtn = $('btn-webcam-start');
    const stopBtn = $('btn-webcam-stop');
    if (startBtn) startBtn.disabled = false;
    if (stopBtn) stopBtn.disabled = true;
  }

  async _runSignRecognition() {
    const fileInput = $('rec-file-input');
    const file = fileInput?.files?.[0];
    if (!file) {
      showToast('Please select a .mp4 or .parquet ISL sign file first', 'error');
      return;
    }

    const btn = $('btn-run-recognize');
    if (btn) { btn.disabled = true; btn.textContent = 'Recognizing…'; }

    try {
      const fd = new FormData();
      fd.append('file', file);
      const thr = Number($('rec-conf-threshold')?.value || 45) / 100.0;
      const mv = $('rec-model-version-select')?.value || 'v2';
      const resp = await fetch(`${CFG.API_BASE}/api/isl/recognize?confidence_threshold=${thr}&model_version=${encodeURIComponent(mv)}`, { method: 'POST', body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);

      const box = $('rec-result-box');
      if (box) box.hidden = false;
      const predEl = $('rec-pred-sign');
      if (predEl) {
        predEl.textContent = (data.predicted_sign || 'UNKNOWN').toUpperCase();
        predEl.style.color = data.is_uncertain ? 'var(--clr-amber)' : 'var(--clr-green)';
      }
      const confEl = $('rec-pred-conf');
      if (confEl) {
        confEl.textContent = `${((data.confidence || 0) * 100).toFixed(1)}% | ${data.latency_ms || 0} ms`;
      }
      const reasonEl = $('rec-pred-reason');
      if (reasonEl) reasonEl.textContent = data.reason || '';

      const top5El = $('rec-top5-list');
      if (top5El && Array.isArray(data.top_5)) {
        top5El.innerHTML = '';
        data.top_5.forEach(item => {
          const span = document.createElement('span');
          span.className = 'chip prov-dataset-unreviewed';
          span.textContent = `${item.sign.toUpperCase()} (${(item.confidence * 100).toFixed(1)}%)`;
          top5El.appendChild(span);
        });
      }

      const playBtn = $('btn-play-recognized');
      this._lastRecognizedSign = data.predicted_sign;
      if (playBtn) playBtn.hidden = Boolean(data.is_uncertain || !data.predicted_sign || data.predicted_sign === 'UNKNOWN');

      showToast(`Predicted: ${data.predicted_sign?.toUpperCase()} (${((data.confidence || 0) * 100).toFixed(1)}%)`, data.is_uncertain ? 'warning' : 'success');
    } catch (err) {
      const box = $('rec-result-box');
      if (box) box.hidden = false;
      const predEl = $('rec-pred-sign');
      if (predEl) { predEl.textContent = 'ERROR'; predEl.style.color = 'var(--clr-red)'; }
      const confEl = $('rec-pred-conf');
      if (confEl) confEl.textContent = '–';
      const reasonEl = $('rec-pred-reason');
      if (reasonEl) reasonEl.textContent = err.message || 'Recognition failed';
      const playBtn = $('btn-play-recognized');
      if (playBtn) playBtn.hidden = true;
      showToast(`Recognition error: ${err.message}`, 'error');
    } finally {
      if (btn) { btn.disabled = false; btn.textContent = 'Recognize Sign'; }
    }
  }
}


/* ── Bootstrap ── */
window.addEventListener('DOMContentLoaded', () => {
  console.log('[SignAI] Booting application…');
  window._signAI = new SignAIApp();
});
