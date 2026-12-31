/* ============================================================
   AirDraw Studio — Stage 3: J.A.R.V.I.S. Optics Edition
   by Ayan Mansuri
   On-device MediaPipe Hand Landmarker (pinned v0.10.18)
   Hands-free controls:
     1) Pinch = draw / auto-shapes
     2) Peace (✌️, 0.48s) = mid-air holographic radial wheel
     3) 3 Fingers (0.55s) = cycle chroma color
     4) Shaka (🤙) + twist wrist = live beam size dial
     5) Thumbs Up / Down (0.5s) = beam weight up / down
     6) Open palm (1s) = purge canvas
     7) Fist = hold / dismiss radial wheel
     8) Voice commands (opt-in Mic toggle)
   ============================================================ */

const MEDIAPIPE_VERSION = '0.10.18';
const MEDIAPIPE_CDN = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}`;
const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

const PALETTE = [
  { id: 'cyan', name: 'Arc Cyan', hex: '#38e8ff' },
  { id: 'gold', name: 'Stark Gold', hex: '#f5b841' },
  { id: 'pink', name: 'Hot Pink', hex: '#ff4d9e' },
  { id: 'mint', name: 'Mint Green', hex: '#3ce39c' },
  { id: 'orange', name: 'Tangerine', hex: '#ff8c38' },
  { id: 'white', name: 'Pure White', hex: '#ffffff' },
  { id: 'violet', name: 'Deep Violet', hex: '#9b6dff' },
  { id: 'red', name: 'Coral Red', hex: '#ff5252' },
];

const BRUSHES = [
  { id: 'neon', label: 'Neon' },
  { id: 'hard', label: 'Hard' },
  { id: 'rainbow', label: 'Rainbow' },
  { id: 'sparkle', label: 'Sparkle' },
  { id: 'dotted', label: 'Dotted' },
  { id: 'chalk', label: 'Chalk' },
  { id: 'spray', label: 'Spray' },
  { id: 'ribbon', label: 'Ribbon' },
];

const SIZES = [
  { id: 'fine', label: 'Fine', px: 4, dot: 5 },
  { id: 'medium', label: 'Med', px: 7, dot: 8 },
  { id: 'bold', label: 'Bold', px: 12, dot: 11 },
  { id: 'heavy', label: 'Hard+', px: 19, dot: 14 },
];

const CONFIG = {
  maxDpr: 1.5, // Keeps memory & fill-rate smooth on 4 GB RAM Android phones
  cameraIdealWidth: 640,
  cameraIdealHeight: 480,
  ringCircumference: 213.63, // 2 * pi * 34
  miniRingCircumference: 122.52, // 2 * pi * 19.5

  // Dwell & gesture hold times (ms)
  buttonDwellMs: 1000,
  buttonCooldownMs: 650,
  palmClearHoldMs: 1000,
  palmClearStartDelayMs: 160,
  palmClearCooldownMs: 1300,
  radialOpenHoldMs: 480,
  radialSliceDwellMs: 420,
  radialTabDwellMs: 320,
  radialCooldownMs: 650,
  cycleColorHoldMs: 550,
  thumbSizeHoldMs: 500,
  gestureCooldownMs: 800,
  dialEnterFrames: 4,

  // Gesture thresholds (normalized to palm size: wrist->middleMCP)
  pinchStartRatio: 0.34,
  pinchReleaseRatio: 0.49,
  pinchConfirmFrames: 2,
  pinchConfirmMs: 55,
  pinchDropGraceFrames: 2,
  fistEnterFrames: 4,
  fistExitFrames: 3,

  // Stroke stability
  maxJumpRatio: 0.19,
  minPointDistPx: 2.2,

  // Hints
  noHandDelayMs: 1100,
  lightCheckIntervalMs: 450,
  lowLightEnterLuma: 54,
  lowLightExitLuma: 68,

  // Smoothing (One-Euro Filter)
  filterMinCutoff: 1.35,
  filterBeta: 0.045,
  filterDCutoff: 1.0,
};

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

/* ============================================================
   One-Euro Adaptive Low-Pass Filter (Jitter-free & low-lag)
   ============================================================ */
class LowPassFilter {
  constructor() {
    this.initialized = false;
    this.s = 0;
  }
  filter(value, alpha) {
    if (!this.initialized) {
      this.s = value;
      this.initialized = true;
    } else {
      this.s = alpha * value + (1 - alpha) * this.s;
    }
    return this.s;
  }
  reset() {
    this.initialized = false;
    this.s = 0;
  }
}

class OneEuroFilter {
  constructor(minCutoff = 1.35, beta = 0.045, dCutoff = 1.0) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this.xFilter = new LowPassFilter();
    this.dxFilter = new LowPassFilter();
    this.lastTime = null;
    this.lastRaw = 0;
  }
  alpha(cutoff, dt) {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / dt);
  }
  filter(value, timestampSec) {
    if (this.lastTime === null) {
      this.lastTime = timestampSec;
      this.lastRaw = value;
      return this.xFilter.filter(value, 1);
    }
    const dt = Math.max(1 / 120, Math.min(0.2, timestampSec - this.lastTime));
    this.lastTime = timestampSec;
    const dx = (value - this.lastRaw) / dt;
    this.lastRaw = value;
    const edx = this.dxFilter.filter(dx, this.alpha(this.dCutoff, dt));
    const cutoff = this.minCutoff + this.beta * Math.abs(edx);
    return this.xFilter.filter(value, this.alpha(cutoff, dt));
  }
  reset() {
    this.xFilter.reset();
    this.dxFilter.reset();
    this.lastTime = null;
    this.lastRaw = 0;
  }
}

/* ============================================================
   DOM References
   ============================================================ */
const el = {
  video: document.getElementById('camera-video'),
  inkCanvas: document.getElementById('ink-canvas'),
  hudCanvas: document.getElementById('hud-canvas'),
  clearFlash: document.getElementById('clear-flash'),
  studioHud: document.getElementById('studio-hud'),
  bootBanner: document.getElementById('boot-banner'),
  bootTitle: document.getElementById('boot-title'),

  hudMetaTl: document.getElementById('hud-meta-tl'),
  hudMetaBl: document.getElementById('hud-meta-bl'),
  hudMetaBr: document.getElementById('hud-meta-br'),

  statusPill: document.getElementById('status-pill'),
  statusText: document.getElementById('status-text'),
  fpsValue: document.getElementById('fps-value'),
  btnVoice: document.getElementById('btn-voice'),
  btnSfx: document.getElementById('btn-sfx'),
  sfxOnIcon: document.getElementById('sfx-on-icon'),
  sfxOffIcon: document.getElementById('sfx-off-icon'),
  btnRadial: document.getElementById('btn-radial'),
  btnPause: document.getElementById('btn-pause'),
  pauseIcon: document.getElementById('pause-icon'),
  playIcon: document.getElementById('play-icon'),
  btnSkeleton: document.getElementById('btn-skeleton'),
  btnGuide: document.getElementById('btn-guide'),
  btnExit: document.getElementById('btn-exit'),

  voicePill: document.getElementById('voice-pill'),
  voicePillText: document.getElementById('voice-pill-text'),
  hintLowLight: document.getElementById('hint-low-light'),
  hintNoHand: document.getElementById('hint-no-hand'),
  hintPaused: document.getElementById('hint-paused'),
  hintPausedText: document.getElementById('hint-paused-text'),
  hintClear: document.getElementById('hint-clear'),
  hintToast: document.getElementById('hint-toast'),
  hintToastText: document.getElementById('hint-toast-text'),

  styleTray: document.getElementById('style-tray'),
  paletteGrid: document.getElementById('palette-grid'),
  brushGrid: document.getElementById('brush-grid'),
  sizeGrid: document.getElementById('size-grid'),

  btnUndo: document.getElementById('btn-undo'),
  btnRedo: document.getElementById('btn-redo'),
  btnStyle: document.getElementById('btn-style'),
  styleSwatchDot: document.getElementById('style-swatch-dot'),
  styleBtnLabel: document.getElementById('style-btn-label'),
  btnEraser: document.getElementById('btn-eraser'),
  btnShapes: document.getElementById('btn-shapes'),
  btnClear: document.getElementById('btn-clear'),

  startScreen: document.getElementById('start-screen'),
  btnStart: document.getElementById('btn-start'),
  btnTouchPreview: document.getElementById('btn-touch-preview'),

  loadingOverlay: document.getElementById('loading-overlay'),
  loadingTitle: document.getElementById('loading-title'),
  loadingDetail: document.getElementById('loading-detail'),
  loadingBar: document.getElementById('loading-bar'),
  stepCamera: document.getElementById('step-camera'),
  stepModel: document.getElementById('step-model'),
  stepReady: document.getElementById('step-ready'),

  errorOverlay: document.getElementById('error-overlay'),
  errorTitle: document.getElementById('error-title'),
  errorMessage: document.getElementById('error-message'),
  errorSteps: document.getElementById('error-steps'),
  btnRetry: document.getElementById('btn-retry'),
  btnErrorTouch: document.getElementById('btn-error-touch'),
  btnErrorHome: document.getElementById('btn-error-home'),

  guideModal: document.getElementById('guide-modal'),
  btnCloseGuide: document.getElementById('btn-close-guide'),
  btnGuideGotit: document.getElementById('btn-guide-gotit'),
};

const inkCtx = el.inkCanvas.getContext('2d');
const hudCtx = el.hudCanvas.getContext('2d');

// Offscreen static ink cache (completed strokes) for 60fps on 4 GB RAM devices
const staticInkCanvas = document.createElement('canvas');
const staticInkCtx = staticInkCanvas.getContext('2d');

// Tiny offscreen canvas for low-light luminance estimation
const lightCanvas = document.createElement('canvas');
lightCanvas.width = 48;
lightCanvas.height = 36;
const lightCtx = lightCanvas.getContext('2d', { willReadFrequently: true });

/* ============================================================
   Application State
   ============================================================ */
const state = {
  mode: 'idle', // 'idle' | 'loading' | 'camera' | 'touch' | 'error'
  mirrored: true,
  manualPause: false,
  fistPaused: false,
  showSkeleton: true,
  guideOpen: false,
  styleOpen: false,
  sfxEnabled: true,

  // Drawing settings
  color: PALETTE[0].hex,
  brush: 'neon', // 'neon' | 'hard' | 'rainbow' | 'sparkle' | 'dotted' | 'chalk' | 'spray' | 'ribbon'
  sizeId: 'medium',
  strokeWidth: 7,
  eraserActive: false,
  autoShapes: true,

  // MediaPipe & Camera
  stream: null,
  handLandmarker: null,
  delegateUsed: 'GPU',
  rafId: null,
  hudAnimRafId: null,
  videoFrameCallbackId: null,
  lastVideoTime: -1,
  lastMpTimestamp: 0,

  // Canvas logical CSS dimensions
  viewW: window.innerWidth,
  viewH: window.innerHeight,
  dpr: 1,

  // Drawing strokes (stored normalized 0..1)
  strokes: [],
  redoStack: [],
  activeStroke: null,
  activeSource: null, // 'hand' | 'pointer'

  // Gesture tracking
  filterX: new OneEuroFilter(CONFIG.filterMinCutoff, CONFIG.filterBeta, CONFIG.filterDCutoff),
  filterY: new OneEuroFilter(CONFIG.filterMinCutoff, CONFIG.filterBeta, CONFIG.filterDCutoff),
  lastHandSeenAt: 0,
  hasHand: false,
  lastLandmarks: null,
  lastGestureName: 'idle',
  cursor: { x: 0, y: 0, visible: false },
  pinchRatio: 1,
  pinchRawFrames: 0,
  pinchCandidateSince: 0,
  isPinching: false,
  pinchDropFrames: 0,
  fistRawFrames: 0,
  nonFistRawFrames: 0,
  palmHoldStartAt: 0,
  palmClearProgress: 0,
  palmClearCooldownUntil: 0,
  palmCenter: { x: 0, y: 0 },

  // Stage 3: Hands-free gesture charge (Peace / 3-finger / Thumbs)
  chargeType: null, // null | 'radial' | 'color' | 'sizeUp' | 'sizeDown'
  chargeStartAt: 0,
  chargeProgress: 0,
  gestureCooldownUntil: 0,

  // Stage 3: Mid-air holographic radial menu
  radial: {
    open: false,
    cx: 0,
    cy: 0,
    radius: 122,
    tab: 'brush', // 'brush' | 'color' | 'tools'
    hoverKind: null, // 'slice' | 'tab' | null
    hoverIdx: -1,
    hoverStartAt: 0,
    hoverProgress: 0,
    openedAt: 0,
    cooldownUntil: 0,
  },

  // Stage 3: Wrist-twist holographic size dial (Shaka gesture)
  dial: {
    active: false,
    rawFrames: 0,
    baseAngle: 0,
    currentAngle: 0,
    startSizeIdx: 1,
    activeSizeIdx: 1,
  },

  // Stage 3: Clear shockwave pulse
  clearWave: {
    active: false,
    startAt: 0,
    cx: 0,
    cy: 0,
    durationMs: 520,
  },

  // Stage 3: Voice commands
  voiceActive: false,
  voiceRecognition: null,
  voiceCooldownUntil: 0,
  voiceFlashTimer: null,

  // Air-button dwell state
  hoverBtn: null,
  hoverStartAt: 0,
  buttonCooldownUntil: 0,

  // Low light check
  lastLightCheckAt: 0,
  smoothedLuma: 140,
  isLowLight: false,

  // FPS telemetry
  fpsFrames: 0,
  fpsLastReport: performance.now(),
  fpsDisplay: 0,

  // Timers
  toastTimer: null,
  bootTimer: null,
};

/* ============================================================
   Synthesized Web Audio SFX (Zero external audio files)
   ============================================================ */
let audioCtx = null;

function ensureAudioContext() {
  if (!state.sfxEnabled) return null;
  if (typeof window === 'undefined') return null;
  const AC = window.AudioContext || window.webkitAudioContext;
  if (!AC) return null;
  if (!audioCtx) {
    try {
      audioCtx = new AC();
    } catch (_) {
      return null;
    }
  }
  if (audioCtx.state === 'suspended') {
    audioCtx.resume().catch(() => {});
  }
  return audioCtx;
}

function playTone(freqStart, freqEnd, durationSec, gainPeak = 0.035, type = 'sine', delaySec = 0) {
  const ctx = ensureAudioContext();
  if (!ctx) return;
  try {
    const now = ctx.currentTime + delaySec;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freqStart, now);
    if (freqEnd !== freqStart) {
      osc.frequency.exponentialRampToValueAtTime(Math.max(40, freqEnd), now + durationSec);
    }
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(gainPeak, now + 0.012);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + durationSec);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + durationSec + 0.02);
  } catch (_) {
    // Ignore autoplay/device audio issues
  }
}

function sfxTick() {
  playTone(1040, 760, 0.045, 0.025, 'sine');
}

function sfxLock() {
  playTone(620, 620, 0.055, 0.03, 'sine', 0);
  playTone(930, 990, 0.085, 0.032, 'sine', 0.045);
}

function sfxChime() {
  playTone(880, 880, 0.14, 0.028, 'sine', 0);
  playTone(1174.66, 1174.66, 0.16, 0.025, 'sine', 0.04);
  playTone(1318.51, 1318.51, 0.22, 0.022, 'sine', 0.08);
}

function sfxMenuOpen() {
  playTone(300, 780, 0.14, 0.03, 'triangle');
}

function sfxMenuClose() {
  playTone(680, 260, 0.12, 0.024, 'triangle');
}

function sfxClear() {
  playTone(340, 78, 0.3, 0.045, 'sine');
  playTone(620, 180, 0.18, 0.02, 'triangle', 0.02);
}

function sfxBoot() {
  playTone(220, 440, 0.38, 0.028, 'sine', 0);
  playTone(440, 660, 0.36, 0.024, 'sine', 0.12);
}

/* ============================================================
   Utilities
   ============================================================ */
function clamp(v, min, max) {
  return Math.max(min, Math.min(max, v));
}

function dist2D(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

// Fast deterministic PRNG per point so textures never flicker on redraw
function hash01(seed) {
  const x = Math.sin(seed * 12.9898 + 78.233) * 43758.5453;
  return x - Math.floor(x);
}

function vibrate(ms = 24) {
  if (typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function') {
    try {
      navigator.vibrate(ms);
    } catch (_) {
      // Ignore unsupported devices
    }
  }
}

function showToast(message, durationMs = 1500) {
  el.hintToastText.textContent = message;
  el.hintToast.classList.remove('is-hidden');
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => {
    el.hintToast.classList.add('is-hidden');
  }, durationMs);
}

function triggerBootSequence(title = 'OPTICS ONLINE') {
  el.bootTitle.textContent = title;
  el.bootBanner.classList.remove('is-hidden');
  clearTimeout(state.bootTimer);
  sfxBoot();
  state.bootTimer = setTimeout(() => {
    el.bootBanner.classList.add('is-hidden');
  }, 1250);
}

function updateHudMeta() {
  if (!el.hudMetaBl || !el.hudMetaBr || !el.hudMetaTl) return;
  el.hudMetaTl.textContent =
    state.mode === 'touch' ? 'TOUCH · SIM' : `OPTICS · ${state.delegateUsed}`;
  const count = String(state.strokes.length).padStart(2, '0');
  el.hudMetaBl.textContent = `INK · ${count}`;
  const brush = BRUSHES.find((b) => b.id === state.brush);
  const size = SIZES.find((s) => s.id === state.sizeId);
  el.hudMetaBr.textContent = state.eraserActive
    ? `ERASER · ${size ? size.label.toUpperCase() : 'MED'}`
    : `${brush ? brush.label.toUpperCase() : 'NEON'} · ${size ? size.label.toUpperCase() : 'MED'}`;
}

/* ============================================================
   Style Tray Builder (Colors, Brushes & Textures, Weights)
   ============================================================ */
function initStyleTrayUI() {
  el.paletteGrid.innerHTML = '';
  PALETTE.forEach((c) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'swatch-btn';
    btn.style.setProperty('--swatch-color', c.hex);
    btn.dataset.airAction = `color:${c.hex}`;
    btn.dataset.colorHex = c.hex;
    btn.setAttribute('aria-label', c.name);
    btn.title = c.name;
    btn.addEventListener('click', () => triggerButtonAction(`color:${c.hex}`));
    el.paletteGrid.appendChild(btn);
  });

  el.brushGrid.innerHTML = '';
  BRUSHES.forEach((b) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'tray-chip';
    btn.dataset.airAction = `brush:${b.id}`;
    btn.dataset.brushId = b.id;
    btn.innerHTML = `<span>${b.label}</span>`;
    btn.addEventListener('click', () => triggerButtonAction(`brush:${b.id}`));
    el.brushGrid.appendChild(btn);
  });

  el.sizeGrid.innerHTML = '';
  SIZES.forEach((s) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'tray-chip';
    btn.dataset.airAction = `size:${s.id}`;
    btn.dataset.sizeId = s.id;
    btn.innerHTML = `<span class="size-dot" style="width:${s.dot}px;height:${s.dot}px"></span><span>${s.label}</span>`;
    btn.addEventListener('click', () => triggerButtonAction(`size:${s.id}`));
    el.sizeGrid.appendChild(btn);
  });

  syncStyleUI();
}

function syncStyleUI() {
  el.paletteGrid.querySelectorAll('.swatch-btn').forEach((btn) => {
    btn.classList.toggle('is-selected', !state.eraserActive && btn.dataset.colorHex === state.color);
  });

  el.brushGrid.querySelectorAll('.tray-chip').forEach((btn) => {
    btn.classList.toggle('is-selected', !state.eraserActive && btn.dataset.brushId === state.brush);
  });

  el.sizeGrid.querySelectorAll('.tray-chip').forEach((btn) => {
    btn.classList.toggle('is-selected', btn.dataset.sizeId === state.sizeId);
  });

  const activeBrush = BRUSHES.find((b) => b.id === state.brush);
  el.styleBtnLabel.textContent = activeBrush ? activeBrush.label : 'Style';

  if (state.brush === 'rainbow') {
    el.styleSwatchDot.style.background =
      'conic-gradient(#ff4d4d, #ffe033, #3ce39c, #38e8ff, #9b6dff, #ff4d9e, #ff4d4d)';
    el.styleSwatchDot.style.boxShadow = '0 0 10px rgba(255, 255, 255, 0.45)';
  } else {
    el.styleSwatchDot.style.background = state.color;
    el.styleSwatchDot.style.boxShadow = `0 0 10px ${state.color}88`;
  }

  el.btnEraser.setAttribute('aria-pressed', String(state.eraserActive));
  el.btnShapes.setAttribute('aria-pressed', String(state.autoShapes));
  el.btnStyle.setAttribute('aria-expanded', String(state.styleOpen));
  el.styleTray.classList.toggle('is-hidden', !state.styleOpen);
  if (el.btnSfx) {
    el.btnSfx.setAttribute('aria-pressed', String(state.sfxEnabled));
    el.sfxOnIcon.classList.toggle('is-hidden', !state.sfxEnabled);
    el.sfxOffIcon.classList.toggle('is-hidden', state.sfxEnabled);
  }
  if (el.btnRadial) {
    el.btnRadial.setAttribute('aria-pressed', String(state.radial.open));
  }
  if (el.btnVoice) {
    el.btnVoice.setAttribute('aria-pressed', String(state.voiceActive));
  }
  updateHudMeta();
}

/* ============================================================
   Canvas Sizing & Ink Cache
   ============================================================ */
function resizeCanvases() {
  const rect = el.inkCanvas.parentElement.getBoundingClientRect();
  state.viewW = Math.max(1, Math.round(rect.width));
  state.viewH = Math.max(1, Math.round(rect.height));
  state.dpr = Math.min(window.devicePixelRatio || 1, CONFIG.maxDpr);

  const pxW = Math.round(state.viewW * state.dpr);
  const pxH = Math.round(state.viewH * state.dpr);

  el.inkCanvas.width = pxW;
  el.inkCanvas.height = pxH;
  el.hudCanvas.width = pxW;
  el.hudCanvas.height = pxH;
  staticInkCanvas.width = pxW;
  staticInkCanvas.height = pxH;

  inkCtx.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);
  hudCtx.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);
  staticInkCtx.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);

  rebuildStaticInkCache();
  renderLiveInkLayer();
}

window.addEventListener('resize', resizeCanvases);
window.addEventListener('orientationchange', () => setTimeout(resizeCanvases, 160));

/* ============================================================
   Exact object-fit: cover Coordinate Projection
   ============================================================ */
function mapNormalizedToScreen(normX, normY) {
  const mx = state.mirrored ? 1 - normX : normX;
  const vw = el.video.videoWidth;
  const vh = el.video.videoHeight;
  if (!vw || !vh) {
    return { x: mx * state.viewW, y: normY * state.viewH };
  }

  const videoAspect = vw / vh;
  const viewAspect = state.viewW / state.viewH;
  let renderW, renderH, offsetX, offsetY;

  if (videoAspect > viewAspect) {
    renderH = state.viewH;
    renderW = renderH * videoAspect;
    offsetX = (renderW - state.viewW) * 0.5;
    offsetY = 0;
  } else {
    renderW = state.viewW;
    renderH = renderW / videoAspect;
    offsetX = 0;
    offsetY = (renderH - state.viewH) * 0.5;
  }

  return {
    x: mx * renderW - offsetX,
    y: normY * renderH - offsetY,
  };
}

/* ============================================================
   Stage 2 Brush & Texture Renderer
   ============================================================ */
function traceSmoothCurve(ctx, pts, w, h) {
  ctx.beginPath();
  ctx.moveTo(pts[0].nx * w, pts[0].ny * h);
  for (let i = 1; i < pts.length - 1; i++) {
    const cx = pts[i].nx * w;
    const cy = pts[i].ny * h;
    const nextX = pts[i + 1].nx * w;
    const nextY = pts[i + 1].ny * h;
    ctx.quadraticCurveTo(cx, cy, (cx + nextX) * 0.5, (cy + nextY) * 0.5);
  }
  const last = pts[pts.length - 1];
  ctx.lineTo(last.nx * w, last.ny * h);
}

function drawFourPointStar(ctx, cx, cy, r, color) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.fillStyle = color;
  ctx.beginPath();
  for (let i = 0; i < 8; i++) {
    const rad = i % 2 === 0 ? r : r * 0.34;
    const ang = (i * Math.PI) / 4;
    const px = Math.cos(ang) * rad;
    const py = Math.sin(ang) * rad;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawStroke(ctx, stroke) {
  const pts = stroke.points;
  if (!pts || pts.length === 0) return;

  const w = state.viewW;
  const h = state.viewH;
  const seedBase = stroke.seed || 1;
  const bw = stroke.width;

  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  // Eraser
  if (stroke.tool === 'eraser') {
    ctx.globalCompositeOperation = 'destination-out';
    ctx.strokeStyle = 'rgba(0,0,0,1)';
    ctx.fillStyle = 'rgba(0,0,0,1)';
    ctx.lineWidth = bw * 2.4;
    if (pts.length === 1) {
      ctx.beginPath();
      ctx.arc(pts[0].nx * w, pts[0].ny * h, bw * 1.2, 0, Math.PI * 2);
      ctx.fill();
    } else {
      traceSmoothCurve(ctx, pts, w, h);
      ctx.stroke();
    }
    ctx.restore();
    return;
  }

  // Single-dot tap
  if (pts.length === 1) {
    const x = pts[0].nx * w;
    const y = pts[0].ny * h;
    ctx.fillStyle = stroke.brush === 'rainbow' ? '#ffe033' : stroke.color;
    if (stroke.brush === 'neon' || stroke.brush === 'sparkle') {
      ctx.shadowColor = stroke.color;
      ctx.shadowBlur = bw * 1.6;
    }
    ctx.beginPath();
    ctx.arc(x, y, bw * 0.55, 0, Math.PI * 2);
    ctx.fill();
    if (stroke.brush === 'sparkle') {
      drawFourPointStar(ctx, x, y, bw * 1.15, '#ffffff');
    }
    ctx.restore();
    return;
  }

  switch (stroke.brush) {
    case 'hard': {
      // Crisp, solid, high-contrast ink line
      ctx.strokeStyle = stroke.color;
      ctx.lineWidth = bw * 1.15;
      ctx.shadowBlur = 0;
      traceSmoothCurve(ctx, pts, w, h);
      ctx.stroke();
      break;
    }

    case 'rainbow': {
      ctx.shadowBlur = 8;
      for (let i = 1; i < pts.length; i++) {
        const p0 = pts[i - 1];
        const p1 = pts[i];
        const hue = (i * 9 + seedBase * 37) % 360;
        const col = `hsl(${hue}, 96%, 60%)`;
        ctx.strokeStyle = col;
        ctx.shadowColor = col;
        ctx.lineWidth = bw * 1.05;
        ctx.beginPath();
        ctx.moveTo(p0.nx * w, p0.ny * h);
        ctx.lineTo(p1.nx * w, p1.ny * h);
        ctx.stroke();
      }
      break;
    }

    case 'dotted': {
      const spacing = Math.max(bw * 1.65, 10);
      let acc = spacing; // Draw first dot immediately
      ctx.fillStyle = stroke.color;
      ctx.shadowColor = stroke.color;
      ctx.shadowBlur = 5;
      for (let i = 0; i < pts.length; i++) {
        const x = pts[i].nx * w;
        const y = pts[i].ny * h;
        if (i === 0) {
          ctx.beginPath();
          ctx.arc(x, y, bw * 0.52, 0, Math.PI * 2);
          ctx.fill();
          acc = 0;
          continue;
        }
        const px = pts[i - 1].nx * w;
        const py = pts[i - 1].ny * h;
        const seg = Math.hypot(x - px, y - py);
        if (seg < 0.01) continue;
        let d = spacing - acc;
        while (d <= seg) {
          const t = d / seg;
          const bx = px + (x - px) * t;
          const by = py + (y - py) * t;
          ctx.beginPath();
          ctx.arc(bx, by, bw * 0.52, 0, Math.PI * 2);
          ctx.fill();
          d += spacing;
        }
        acc = seg - (d - spacing);
      }
      break;
    }

    case 'chalk': {
      // Textured grainy pastel/chalk stipple
      const grainsPerStep = Math.max(6, Math.round(bw * 1.15));
      const spread = bw * 0.9;
      ctx.fillStyle = stroke.color;
      for (let i = 1; i < pts.length; i++) {
        const x0 = pts[i - 1].nx * w;
        const y0 = pts[i - 1].ny * h;
        const x1 = pts[i].nx * w;
        const y1 = pts[i].ny * h;
        const seg = Math.hypot(x1 - x0, y1 - y0);
        const steps = Math.max(1, Math.ceil(seg / 4));
        for (let s = 0; s < steps; s++) {
          const t = s / steps;
          const cx = x0 + (x1 - x0) * t;
          const cy = y0 + (y1 - y0) * t;
          for (let g = 0; g < grainsPerStep; g++) {
            const k = seedBase + i * 97 + s * 19 + g * 7;
            const ang = hash01(k) * Math.PI * 2;
            const rad = Math.sqrt(hash01(k + 1.3)) * spread;
            const alpha = 0.22 + hash01(k + 2.7) * 0.48;
            const gr = 0.9 + hash01(k + 3.9) * (bw * 0.16);
            ctx.globalAlpha = alpha;
            ctx.fillRect(cx + Math.cos(ang) * rad - gr * 0.5, cy + Math.sin(ang) * rad - gr * 0.5, gr, gr);
          }
        }
      }
      ctx.globalAlpha = 1;
      break;
    }

    case 'spray': {
      // Airbrush splatter mist texture
      const mistCount = Math.max(9, Math.round(bw * 1.6));
      const radius = bw * 1.85;
      ctx.fillStyle = stroke.color;
      for (let i = 0; i < pts.length; i++) {
        const cx = pts[i].nx * w;
        const cy = pts[i].ny * h;
        for (let g = 0; g < mistCount; g++) {
          const k = seedBase + i * 131 + g * 11;
          const ang = hash01(k) * Math.PI * 2;
          const rNorm = Math.pow(hash01(k + 1.7), 1.45);
          const rad = rNorm * radius;
          const dotR = 0.7 + hash01(k + 3.1) * (bw * 0.14);
          ctx.globalAlpha = (1 - rNorm * 0.65) * 0.62;
          ctx.beginPath();
          ctx.arc(cx + Math.cos(ang) * rad, cy + Math.sin(ang) * rad, dotR, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.globalAlpha = 1;
      break;
    }

    case 'ribbon': {
      // Velocity-reactive calligraphy / chisel stroke
      ctx.fillStyle = stroke.color;
      ctx.strokeStyle = stroke.color;
      for (let i = 1; i < pts.length; i++) {
        const p0 = pts[i - 1];
        const p1 = pts[i];
        const x0 = p0.nx * w;
        const y0 = p0.ny * h;
        const x1 = p1.nx * w;
        const y1 = p1.ny * h;
        const seg = Math.hypot(x1 - x0, y1 - y0);
        const dt = Math.max(8, (p1.t || 0) - (p0.t || 0));
        const speed = seg / dt; // px per ms
        const factor = clamp(1.45 - speed * 0.45, 0.45, 1.55);
        ctx.lineWidth = bw * factor;
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        ctx.stroke();
      }
      break;
    }

    case 'sparkle': {
      // Glowing core + deterministic twinkling 4-point stars
      ctx.strokeStyle = stroke.color;
      ctx.lineWidth = bw * 0.9;
      ctx.shadowColor = stroke.color;
      ctx.shadowBlur = bw * 1.4;
      traceSmoothCurve(ctx, pts, w, h);
      ctx.stroke();

      ctx.shadowBlur = 6;
      ctx.shadowColor = '#ffffff';
      for (let i = 0; i < pts.length; i += 2) {
        const cx = pts[i].nx * w;
        const cy = pts[i].ny * h;
        const k = seedBase + i * 53;
        const ang = hash01(k) * Math.PI * 2;
        const off = (0.6 + hash01(k + 1.1) * 1.45) * bw;
        const sx = cx + Math.cos(ang) * off;
        const sy = cy + Math.sin(ang) * off;
        const starR = 2.5 + hash01(k + 2.3) * (bw * 0.65);
        const col = hash01(k + 4.1) > 0.45 ? '#ffffff' : stroke.color;
        drawFourPointStar(ctx, sx, sy, starR, col);
      }
      break;
    }

    case 'neon':
    default: {
      // Outer colored glow + crisp bright inner core
      ctx.strokeStyle = stroke.color;
      ctx.lineWidth = bw * 1.15;
      ctx.shadowColor = stroke.color;
      ctx.shadowBlur = Math.max(10, bw * 1.9);
      traceSmoothCurve(ctx, pts, w, h);
      ctx.stroke();

      ctx.shadowBlur = 0;
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.78)';
      ctx.lineWidth = Math.max(1.8, bw * 0.36);
      traceSmoothCurve(ctx, pts, w, h);
      ctx.stroke();
      break;
    }
  }

  ctx.restore();
}

function rebuildStaticInkCache() {
  staticInkCtx.clearRect(0, 0, state.viewW, state.viewH);
  for (let i = 0; i < state.strokes.length; i++) {
    drawStroke(staticInkCtx, state.strokes[i]);
  }
  updateHistoryButtons();
}

function renderLiveInkLayer() {
  inkCtx.clearRect(0, 0, state.viewW, state.viewH);
  inkCtx.drawImage(staticInkCanvas, 0, 0, state.viewW, state.viewH);
  if (state.activeStroke) {
    drawStroke(inkCtx, state.activeStroke);
  }
}

/* ============================================================
   Auto-Correct Shapes (Circle, Rectangle, Triangle, Heart)
   ============================================================ */
function resamplePath(ptsPx, n = 40) {
  let totalLen = 0;
  for (let i = 1; i < ptsPx.length; i++) {
    totalLen += Math.hypot(ptsPx[i].x - ptsPx[i - 1].x, ptsPx[i].y - ptsPx[i - 1].y);
  }
  if (totalLen < 1) return ptsPx.slice();

  const step = totalLen / (n - 1);
  const out = [{ x: ptsPx[0].x, y: ptsPx[0].y }];
  let D = 0;
  const src = ptsPx.map((p) => ({ x: p.x, y: p.y }));

  for (let i = 1; i < src.length; i++) {
    let d = Math.hypot(src[i].x - src[i - 1].x, src[i].y - src[i - 1].y);
    if (D + d >= step) {
      const qx = src[i - 1].x + ((step - D) / d) * (src[i].x - src[i - 1].x);
      const qy = src[i - 1].y + ((step - D) / d) * (src[i].y - src[i - 1].y);
      const q = { x: qx, y: qy };
      out.push(q);
      src.splice(i, 0, q);
      D = 0;
    } else {
      D += d;
    }
  }
  while (out.length < n) {
    out.push({ x: ptsPx[ptsPx.length - 1].x, y: ptsPx[ptsPx.length - 1].y });
  }
  return out.slice(0, n);
}

function getBBox(pts) {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const p of pts) {
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  }
  return {
    minX,
    minY,
    maxX,
    maxY,
    w: maxX - minX,
    h: maxY - minY,
    cx: (minX + maxX) * 0.5,
    cy: (minY + maxY) * 0.5,
    diag: Math.hypot(maxX - minX, maxY - minY),
  };
}

function polygonArea(pts) {
  let area = 0;
  for (let i = 0; i < pts.length; i++) {
    const j = (i + 1) % pts.length;
    area += pts[i].x * pts[j].y - pts[j].x * pts[i].y;
  }
  return Math.abs(area) * 0.5;
}

function rdpSimplify(pts, eps) {
  if (pts.length < 3) return pts;
  let maxDist = 0;
  let idx = 0;
  const a = pts[0];
  const b = pts[pts.length - 1];
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len = Math.hypot(dx, dy) || 1;

  for (let i = 1; i < pts.length - 1; i++) {
    const d = Math.abs(dy * pts[i].x - dx * pts[i].y + b.x * a.y - b.y * a.x) / len;
    if (d > maxDist) {
      maxDist = d;
      idx = i;
    }
  }
  if (maxDist > eps) {
    const left = rdpSimplify(pts.slice(0, idx + 1), eps);
    const right = rdpSimplify(pts.slice(idx), eps);
    return left.slice(0, -1).concat(right);
  }
  return [a, b];
}

function normalizeToUnitBox(pts) {
  const b = getBBox(pts);
  const scale = Math.max(b.w, b.h, 1);
  return pts.map((p) => ({
    x: (p.x - b.cx) / scale,
    y: (p.y - b.cy) / scale,
  }));
}

function buildCanonicalHeart(n = 40) {
  const raw = [];
  for (let i = 0; i < n; i++) {
    const t = (i / (n - 1)) * Math.PI * 2;
    const x = 16 * Math.pow(Math.sin(t), 3);
    const y = -(13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t));
    raw.push({ x, y });
  }
  return normalizeToUnitBox(resamplePath(raw, n));
}

const CANONICAL_HEART = buildCanonicalHeart(40);

function minCircularRmsd(normPts, templatePts) {
  const n = normPts.length;
  let best = Infinity;
  const candidates = [normPts, normPts.slice().reverse()];
  for (const seq of candidates) {
    for (let shift = 0; shift < n; shift += 2) {
      let sum = 0;
      for (let i = 0; i < n; i++) {
        const a = seq[(i + shift) % n];
        const b = templatePts[i];
        const dx = a.x - b.x;
        const dy = a.y - b.y;
        sum += dx * dx + dy * dy;
      }
      const rmsd = Math.sqrt(sum / n);
      if (rmsd < best) best = rmsd;
    }
  }
  return best;
}

function tryRecognizeAndSnapShape(stroke) {
  if (!state.autoShapes || stroke.tool !== 'pen') return null;
  if (stroke.points.length < 10) return null;

  const w = state.viewW;
  const h = state.viewH;
  const rawPx = stroke.points.map((p) => ({ x: p.nx * w, y: p.ny * h }));
  const box = getBBox(rawPx);
  if (box.w < 34 || box.h < 34 || box.diag < 55) return null;

  const startEndDist = dist2D(rawPx[0], rawPx[rawPx.length - 1]);
  if (startEndDist > box.diag * 0.44) return null; // Must be a reasonably closed shape

  const resampled = resamplePath(rawPx, 40);
  const norm = normalizeToUnitBox(resampled);

  // 1) Heart check (parametric template RMSD)
  const heartRmsd = minCircularRmsd(norm, CANONICAL_HEART);
  if (heartRmsd < 0.145) {
    const scale = Math.max(box.w, box.h);
    const heartPts = [];
    const steps = 48;
    for (let i = 0; i <= steps; i++) {
      const t = (i / steps) * Math.PI * 2;
      const hx = 16 * Math.pow(Math.sin(t), 3);
      const hy = -(13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t));
      heartPts.push({ x: hx, y: hy });
    }
    const hb = getBBox(heartPts);
    const s = scale / Math.max(hb.w, hb.h);
    return {
      label: 'Heart',
      points: heartPts.map((p) => ({
        nx: clamp((box.cx + (p.x - hb.cx) * s) / w, 0, 1),
        ny: clamp((box.cy + (p.y - hb.cy) * s) / h, 0, 1),
      })),
    };
  }

  // 2) Circle check (low radial variance + near-1:1 aspect)
  let meanR = 0;
  const radii = resampled.map((p) => Math.hypot(p.x - box.cx, p.y - box.cy));
  for (const r of radii) meanR += r;
  meanR /= radii.length;
  let variance = 0;
  for (const r of radii) variance += (r - meanR) * (r - meanR);
  const cv = Math.sqrt(variance / radii.length) / Math.max(meanR, 1);
  const aspect = box.w / Math.max(box.h, 1);

  if (cv < 0.175 && aspect > 0.68 && aspect < 1.47) {
    const r = (box.w + box.h) * 0.25;
    const circlePts = [];
    const steps = 44;
    for (let i = 0; i <= steps; i++) {
      const a = (i / steps) * Math.PI * 2;
      circlePts.push({
        nx: clamp((box.cx + Math.cos(a) * r) / w, 0, 1),
        ny: clamp((box.cy + Math.sin(a) * r) / h, 0, 1),
      });
    }
    return { label: 'Circle', points: circlePts };
  }

  // 3) Polygon simplification for Triangle & Rectangle
  const closedPx = resampled.concat([{ x: resampled[0].x, y: resampled[0].y }]);
  const simplified = rdpSimplify(closedPx, box.diag * 0.085);
  const vertices = simplified.slice(0, -1); // Drop closing duplicate
  const areaRatio = polygonArea(resampled) / Math.max(box.w * box.h, 1);

  // Triangle: 3 corners or low area fill (~0.40–0.62) with 3-4 simplified vertices
  if (vertices.length === 3 || (vertices.length === 4 && areaRatio < 0.62)) {
    let triVerts = vertices;
    if (vertices.length !== 3) {
      // Pick the 3 most distant vertices around perimeter
      const simpTight = rdpSimplify(closedPx, box.diag * 0.13).slice(0, -1);
      if (simpTight.length === 3) triVerts = simpTight;
    }
    if (triVerts.length === 3) {
      const poly = [...triVerts, triVerts[0]];
      const dense = resamplePath(poly, 36);
      return {
        label: 'Triangle',
        points: dense.map((p) => ({
          nx: clamp(p.x / w, 0, 1),
          ny: clamp(p.y / h, 0, 1),
        })),
      };
    }
  }

  // Rectangle: 4 corners or high rectangularity (> 0.72)
  if ((vertices.length === 4 && areaRatio > 0.64) || areaRatio > 0.76) {
    const rectCorners = [
      { x: box.minX, y: box.minY },
      { x: box.maxX, y: box.minY },
      { x: box.maxX, y: box.maxY },
      { x: box.minX, y: box.maxY },
      { x: box.minX, y: box.minY },
    ];
    const dense = resamplePath(rectCorners, 40);
    return {
      label: 'Rectangle',
      points: dense.map((p) => ({
        nx: clamp(p.x / w, 0, 1),
        ny: clamp(p.y / h, 0, 1),
      })),
    };
  }

  return null;
}

/* ============================================================
   Stroke Lifecycle, Undo, Redo & Clear
   ============================================================ */
function beginStroke(x, y, source) {
  if (state.activeStroke) endStroke();
  if (state.styleOpen) {
    state.styleOpen = false;
    syncStyleUI();
  }
  state.activeSource = source;
  state.activeStroke = {
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    seed: Math.floor(Math.random() * 10000),
    tool: state.eraserActive ? 'eraser' : 'pen',
    brush: state.eraserActive ? 'hard' : state.brush,
    color: state.color,
    width: state.strokeWidth,
    points: [
      {
        nx: clamp(x / state.viewW, 0, 1),
        ny: clamp(y / state.viewH, 0, 1),
        t: performance.now(),
      },
    ],
  };
  state.redoStack = [];
  updateHistoryButtons();
  renderLiveInkLayer();
}

function appendStrokePoint(x, y, allowJumpBreak = true) {
  const stroke = state.activeStroke;
  if (!stroke) return;

  const prev = stroke.points[stroke.points.length - 1];
  const prevX = prev.nx * state.viewW;
  const prevY = prev.ny * state.viewH;
  const dist = Math.hypot(x - prevX, y - prevY);

  if (dist < CONFIG.minPointDistPx) return;

  if (allowJumpBreak && dist > Math.min(state.viewW, state.viewH) * CONFIG.maxJumpRatio) {
    endStroke();
    beginStroke(x, y, state.activeSource);
    return;
  }

  stroke.points.push({
    nx: clamp(x / state.viewW, 0, 1),
    ny: clamp(y / state.viewH, 0, 1),
    t: performance.now(),
  });
  renderLiveInkLayer();
}

function endStroke() {
  if (!state.activeStroke) return;
  const stroke = state.activeStroke;
  state.activeStroke = null;
  state.activeSource = null;

  if (stroke.points.length > 0) {
    const snapped = tryRecognizeAndSnapShape(stroke);
    if (snapped) {
      stroke.points = snapped.points;
      stroke.shapeType = snapped.label.toLowerCase();
      showToast(`Snapped: ${snapped.label}`);
      vibrate(20);
    }
    state.strokes.push(stroke);
    rebuildStaticInkCache();
  }
  renderLiveInkLayer();
}

function undoLastStroke() {
  if (state.activeStroke) {
    state.activeStroke = null;
    state.activeSource = null;
    renderLiveInkLayer();
    updateHistoryButtons();
    showToast('Undid stroke');
    vibrate(18);
    return;
  }
  if (state.strokes.length === 0) {
    showToast('Nothing to undo');
    return;
  }
  state.redoStack.push(state.strokes.pop());
  rebuildStaticInkCache();
  renderLiveInkLayer();
  showToast('Undid stroke');
  vibrate(18);
}

function redoLastStroke() {
  if (state.redoStack.length === 0) {
    showToast('Nothing to redo');
    return;
  }
  state.strokes.push(state.redoStack.pop());
  rebuildStaticInkCache();
  renderLiveInkLayer();
  showToast('Redid stroke');
  vibrate(18);
}

function clearCanvas(reason = 'Cleared') {
  const hadInk = state.strokes.length > 0 || state.activeStroke !== null;
  state.activeStroke = null;
  state.activeSource = null;
  if (hadInk) {
    state.strokes = [];
    state.redoStack = [];
  }
  rebuildStaticInkCache();
  renderLiveInkLayer();
  el.clearFlash.classList.add('is-active');
  setTimeout(() => el.clearFlash.classList.remove('is-active'), 240);
  showToast(hadInk ? reason : 'Canvas is already empty');
  if (hadInk) vibrate(38);
}

function updateHistoryButtons() {
  el.btnUndo.disabled = state.strokes.length === 0 && !state.activeStroke;
  el.btnRedo.disabled = state.redoStack.length === 0;
}

/* ============================================================
   Gesture Classification (Stage 3 Non-Conflicting Set)
   1) Pinch = draw / auto-shapes
   2) Peace (✌️, hold 0.48s) = mid-air radial wheel
   3) 3 Fingers (hold 0.55s) = next chroma color
   4) Shaka (🤙) + wrist twist = beam size dial
   5) Thumbs Up / Down (hold 0.5s) = beam weight + / -
   6) Open Palm (1s) = purge canvas
   7) Fist = pause / dismiss wheel
   ============================================================ */
function isFingerExtended(lm, tipIdx, pipIdx, mcpIdx) {
  const wrist = lm[0];
  const dTip = dist2D(lm[tipIdx], wrist);
  const dPip = dist2D(lm[pipIdx], wrist);
  const dMcp = dist2D(lm[mcpIdx], wrist);
  return dTip > dPip * 1.07 && dTip > dMcp * 1.25;
}

function isFingerCurled(lm, tipIdx, pipIdx) {
  const wrist = lm[0];
  return dist2D(lm[tipIdx], wrist) < dist2D(lm[pipIdx], wrist) * 1.04;
}

function analyzeHandGestures(lm) {
  const wrist = lm[0];
  const thumbTip = lm[4];
  const thumbMcp = lm[2];
  const indexTip = lm[8];
  const middleTip = lm[12];
  const indexMcp = lm[5];
  const middleMcp = lm[9];
  const pinkyMcp = lm[17];

  const palmScale = Math.max(0.06, dist2D(wrist, middleMcp));
  const pinchDist = dist2D(thumbTip, indexTip);
  const pinchRatio = pinchDist / palmScale;

  const indexExt = isFingerExtended(lm, 8, 6, 5);
  const middleExt = isFingerExtended(lm, 12, 10, 9);
  const ringExt = isFingerExtended(lm, 16, 14, 13);
  const pinkyExt = isFingerExtended(lm, 20, 18, 17);

  const indexCurl = isFingerCurled(lm, 8, 6);
  const middleCurl = isFingerCurled(lm, 12, 10);
  const ringCurl = isFingerCurled(lm, 16, 14);
  const pinkyCurl = isFingerCurled(lm, 20, 18);

  const thumbOut =
    dist2D(thumbTip, indexMcp) > palmScale * 0.56 && dist2D(thumbTip, pinkyMcp) > palmScale * 0.85;
  const thumbExt =
    dist2D(thumbTip, indexMcp) > palmScale * 0.52 && dist2D(thumbTip, pinkyMcp) > palmScale * 0.76;
  const thumbClose =
    dist2D(thumbTip, middleMcp) < palmScale * 0.72 || dist2D(thumbTip, thumbMcp) < palmScale * 0.45;

  const isFist =
    indexCurl &&
    middleCurl &&
    ringCurl &&
    pinkyCurl &&
    pinchRatio > 0.22 &&
    (thumbClose || dist2D(thumbTip, indexTip) < palmScale * 0.75);

  const isOpenPalm =
    indexExt && middleExt && ringExt && pinkyExt && thumbOut && pinchRatio > 0.65;

  // Peace (✌️): index & middle extended and split, ring & pinky curled
  const fingerSplit = dist2D(indexTip, middleTip) / palmScale;
  const isPeace =
    indexExt && middleExt && ringCurl && pinkyCurl && pinchRatio > 0.42 && fingerSplit > 0.27;

  // 3 Fingers: index + middle + ring extended, pinky curled
  const isThreeFingers =
    indexExt && middleExt && ringExt && pinkyCurl && pinchRatio > 0.42;

  // Shaka (🤙): thumb + pinky extended, inner 3 curled
  const isShaka =
    thumbExt && pinkyExt && indexCurl && middleCurl && ringCurl && !isFist && !isOpenPalm;

  // Thumbs Up / Down: thumb extended alone, all 4 fingers curled
  const thumbDy = (thumbTip.y - thumbMcp.y) / palmScale;
  const thumbAlone = thumbExt && indexCurl && middleCurl && ringCurl && pinkyCurl && !isFist;
  const isThumbsUp = thumbAlone && thumbDy < -0.34;
  const isThumbsDown = thumbAlone && thumbDy > 0.34;

  // Wrist roll angle (mirrored so clockwise wrist tilt increases angle naturally)
  const dxPalm = (state.mirrored ? -(middleMcp.x - wrist.x) : middleMcp.x - wrist.x);
  const dyPalm = middleMcp.y - wrist.y;
  const rollAngle = Math.atan2(dxPalm, -dyPalm); // 0 when hand points straight up

  return {
    pinchRatio,
    isFist,
    isOpenPalm,
    isPeace,
    isThreeFingers,
    isShaka,
    isThumbsUp,
    isThumbsDown,
    rollAngle,
    palmScale,
  };
}

/* ============================================================
   Stage 3: Hands-Free Cycling, Radial Wheel & Voice Controls
   ============================================================ */
function cycleColor(dir = 1) {
  const idx = PALETTE.findIndex((c) => c.hex === state.color);
  const next = (idx + dir + PALETTE.length) % PALETTE.length;
  state.color = PALETTE[next].hex;
  state.eraserActive = false;
  syncStyleUI();
  showToast(`CHROMA · ${PALETTE[next].name.toUpperCase()}`);
  sfxLock();
  vibrate(18);
}

function cycleBrush(dir = 1) {
  const idx = BRUSHES.findIndex((b) => b.id === state.brush);
  const next = (idx + dir + BRUSHES.length) % BRUSHES.length;
  state.brush = BRUSHES[next].id;
  state.eraserActive = false;
  syncStyleUI();
  showToast(`EMITTER · ${BRUSHES[next].label.toUpperCase()}`);
  sfxLock();
  vibrate(18);
}

function stepSize(delta) {
  const idx = SIZES.findIndex((s) => s.id === state.sizeId);
  const next = clamp(idx + delta, 0, SIZES.length - 1);
  if (next === idx) {
    showToast(`WEIGHT · ${SIZES[next].label.toUpperCase()} (LIMIT)`);
    sfxTick();
    return;
  }
  state.sizeId = SIZES[next].id;
  state.strokeWidth = SIZES[next].px;
  syncStyleUI();
  showToast(`WEIGHT · ${SIZES[next].label.toUpperCase()}`);
  sfxLock();
  vibrate(16);
}

function setSizeByIndex(idx) {
  const safe = clamp(idx, 0, SIZES.length - 1);
  const s = SIZES[safe];
  state.sizeId = s.id;
  state.strokeWidth = s.px;
  syncStyleUI();
  sfxTick();
  vibrate(10);
}

function getRadialItems(tab = state.radial.tab) {
  if (tab === 'color') {
    return PALETTE.map((c) => ({
      label: c.id.toUpperCase(),
      sub: '',
      color: c.hex,
      selected: !state.eraserActive && state.color === c.hex,
      action: `color:${c.hex}`,
    }));
  }
  if (tab === 'tools') {
    return [
      ...SIZES.map((s) => ({
        label: s.label,
        sub: `${s.px}px`,
        color: '#38e8ff',
        selected: state.sizeId === s.id,
        action: `size:${s.id}`,
      })),
      {
        label: 'Erase',
        sub: state.eraserActive ? 'ON' : 'OFF',
        color: '#eef9ff',
        selected: state.eraserActive,
        action: 'eraser',
      },
      {
        label: 'Shapes',
        sub: state.autoShapes ? 'ON' : 'OFF',
        color: '#f5b841',
        selected: state.autoShapes,
        action: 'shapes',
      },
      {
        label: 'Undo',
        sub: '',
        color: '#93b8cc',
        selected: false,
        action: 'undo',
      },
      {
        label: 'Redo',
        sub: '',
        color: '#93b8cc',
        selected: false,
        action: 'redo',
      },
    ];
  }
  return BRUSHES.map((b) => ({
    label: b.label,
    sub: '',
    color: b.id === 'rainbow' ? '#f5b841' : state.color,
    selected: !state.eraserActive && state.brush === b.id,
    action: `brush:${b.id}`,
  }));
}

const RADIAL_TABS = [
  { id: 'brush', label: 'BRUSH' },
  { id: 'color', label: 'CHROMA' },
  { id: 'tools', label: 'TOOLS' },
];

function openRadialMenu(cx = state.viewW * 0.5, cy = state.viewH * 0.48) {
  const r = clamp(Math.min(state.viewW, state.viewH) * 0.25, 102, 134);
  const padX = r + 24;
  const padTop = r + 108;
  const padBottom = r + 114;

  state.radial.radius = r;
  state.radial.cx = clamp(cx, padX, Math.max(padX, state.viewW - padX));
  state.radial.cy = clamp(cy, padTop, Math.max(padTop, state.viewH - padBottom));
  state.radial.open = true;
  state.radial.hoverKind = null;
  state.radial.hoverIdx = -1;
  state.radial.hoverStartAt = 0;
  state.radial.hoverProgress = 0;
  state.radial.openedAt = performance.now();
  state.styleOpen = false;
  state.isPinching = false;
  endStroke();
  clearAirHover();
  syncStyleUI();
  sfxMenuOpen();
  vibrate(24);
  showToast('RADIAL WHEEL · POINT TO SELECT');
  ensureHudAnimLoop();
}

function closeRadialMenu(silent = false) {
  if (!state.radial.open) return;
  state.radial.open = false;
  state.radial.hoverKind = null;
  state.radial.hoverIdx = -1;
  state.radial.hoverStartAt = 0;
  state.radial.hoverProgress = 0;
  state.radial.cooldownUntil = performance.now() + CONFIG.radialCooldownMs;
  syncStyleUI();
  if (!silent) {
    sfxMenuClose();
    vibrate(14);
  }
}

function getRadialTabRects() {
  const { cx, cy, radius } = state.radial;
  const tabW = 68;
  const tabH = 26;
  const gap = 7;
  const totalW = RADIAL_TABS.length * tabW + (RADIAL_TABS.length - 1) * gap;
  const startX = cx - totalW * 0.5;
  const y = cy - radius - 42;
  return RADIAL_TABS.map((t, i) => ({
    id: t.id,
    label: t.label,
    x: startX + i * (tabW + gap),
    y,
    w: tabW,
    h: tabH,
  }));
}

function getRadialHit(x, y) {
  const { cx, cy, radius } = state.radial;
  const tabs = getRadialTabRects();
  for (let i = 0; i < tabs.length; i++) {
    const t = tabs[i];
    if (x >= t.x - 5 && x <= t.x + t.w + 5 && y >= t.y - 6 && y <= t.y + t.h + 6) {
      return { kind: 'tab', idx: i, id: t.id };
    }
  }
  const dx = x - cx;
  const dy = y - cy;
  const dist = Math.hypot(dx, dy);
  const innerR = radius * 0.36;
  const outerR = radius * 1.12;
  if (dist > outerR + 68) {
    return { kind: 'outside', idx: -1 };
  }
  if (dist >= innerR && dist <= outerR) {
    const items = getRadialItems();
    const ang = (Math.atan2(dy, dx) + Math.PI / 2 + Math.PI * 2) % (Math.PI * 2);
    const sliceIdx = Math.floor((ang / (Math.PI * 2)) * items.length) % items.length;
    return { kind: 'slice', idx: sliceIdx, item: items[sliceIdx] };
  }
  return { kind: 'hub', idx: -1 };
}

function applyRadialHit(hit) {
  if (hit.kind === 'tab') {
    state.radial.tab = hit.id;
    state.radial.hoverStartAt = 0;
    state.radial.hoverProgress = 0;
    sfxTick();
    vibrate(12);
    return;
  }
  if (hit.kind === 'slice' && hit.item) {
    triggerButtonAction(hit.item.action);
    const stayOpen = hit.item.action === 'undo' || hit.item.action === 'redo';
    if (!stayOpen) {
      closeRadialMenu(true);
    } else {
      state.radial.hoverStartAt = 0;
      state.radial.hoverProgress = 0;
    }
  }
}

function updateRadialDwell(x, y, now, instantPinch) {
  if (!state.radial.open) return;
  const hit = getRadialHit(x, y);

  if (hit.kind === 'outside' && now - state.radial.openedAt > 650) {
    closeRadialMenu();
    return;
  }

  if (hit.kind !== 'slice' && hit.kind !== 'tab') {
    state.radial.hoverKind = null;
    state.radial.hoverIdx = -1;
    state.radial.hoverStartAt = 0;
    state.radial.hoverProgress = 0;
    return;
  }

  if (instantPinch && now - state.radial.openedAt > 250) {
    applyRadialHit(hit);
    return;
  }

  if (state.radial.hoverKind !== hit.kind || state.radial.hoverIdx !== hit.idx) {
    state.radial.hoverKind = hit.kind;
    state.radial.hoverIdx = hit.idx;
    state.radial.hoverStartAt = now;
    state.radial.hoverProgress = 0;
    return;
  }

  const dwellMs = hit.kind === 'tab' ? CONFIG.radialTabDwellMs : CONFIG.radialSliceDwellMs;
  state.radial.hoverProgress = clamp((now - state.radial.hoverStartAt) / dwellMs, 0, 1);
  if (state.radial.hoverProgress >= 1) {
    applyRadialHit(hit);
  }
}

/* ============================================================
   Stage 3: Voice Command Engine (Web Speech API, opt-in)
   ============================================================ */
function setVoicePill(text, durationFlashMs = 0) {
  if (!el.voicePill || !el.voicePillText) return;
  el.voicePillText.textContent = text;
  el.voicePill.classList.toggle('is-hidden', !state.voiceActive && !durationFlashMs);
  clearTimeout(state.voiceFlashTimer);
  if (durationFlashMs > 0) {
    state.voiceFlashTimer = setTimeout(() => {
      if (state.voiceActive) {
        el.voicePillText.textContent = 'VOICE · LISTENING';
      } else {
        el.voicePill.classList.add('is-hidden');
      }
    }, durationFlashMs);
  }
}

function handleVoiceTranscript(raw) {
  const now = performance.now();
  if (now < state.voiceCooldownUntil) return;
  const t = raw.toLowerCase().trim();
  if (!t) return;

  const exec = (label, fn) => {
    state.voiceCooldownUntil = now + 520;
    setVoicePill(`CMD · ${label}`, 1300);
    fn();
    return true;
  };

  // Brushes
  if (t.includes('rainbow')) return exec('RAINBOW', () => triggerButtonAction('brush:rainbow'));
  if (t.includes('sparkle') || t.includes('star')) return exec('SPARKLE', () => triggerButtonAction('brush:sparkle'));
  if (t.includes('dotted') || t.includes('dots') || t.includes('dot')) return exec('DOTTED', () => triggerButtonAction('brush:dotted'));
  if (t.includes('chalk')) return exec('CHALK', () => triggerButtonAction('brush:chalk'));
  if (t.includes('spray') || t.includes('airbrush')) return exec('SPRAY', () => triggerButtonAction('brush:spray'));
  if (t.includes('ribbon') || t.includes('calligraphy')) return exec('RIBBON', () => triggerButtonAction('brush:ribbon'));
  if (t.includes('neon') || t.includes('glow')) return exec('NEON', () => triggerButtonAction('brush:neon'));
  if (t.includes('hard plus') || t.includes('heavy') || t.includes('huge')) return exec('HARD+', () => triggerButtonAction('size:heavy'));
  if (t.includes('hard') || t.includes('solid')) return exec('HARD', () => triggerButtonAction('brush:hard'));

  // Colors
  if (t.includes('cyan') || t.includes('blue') || t.includes('arc') || t.includes('jarvis')) return exec('ARC CYAN', () => triggerButtonAction('color:#38e8ff'));
  if (t.includes('gold') || t.includes('yellow') || t.includes('sun')) return exec('STARK GOLD', () => triggerButtonAction('color:#f5b841'));
  if (t.includes('pink') || t.includes('magenta')) return exec('HOT PINK', () => triggerButtonAction('color:#ff4d9e'));
  if (t.includes('mint') || t.includes('green')) return exec('MINT', () => triggerButtonAction('color:#3ce39c'));
  if (t.includes('orange')) return exec('ORANGE', () => triggerButtonAction('color:#ff8c38'));
  if (t.includes('white')) return exec('WHITE', () => triggerButtonAction('color:#ffffff'));
  if (t.includes('violet') || t.includes('purple')) return exec('VIOLET', () => triggerButtonAction('color:#9b6dff'));
  if (t.includes('red') || t.includes('coral')) return exec('CORAL RED', () => triggerButtonAction('color:#ff5252'));

  // Sizes
  if (t.includes('bigger') || t.includes('larger') || t.includes('thicker') || t.includes('size up') || t.includes('increase')) return exec('SIZE UP', () => stepSize(1));
  if (t.includes('smaller') || t.includes('thinner') || t.includes('size down') || t.includes('decrease')) return exec('SIZE DOWN', () => stepSize(-1));
  if (t.includes('fine') || t.includes('thin')) return exec('FINE', () => triggerButtonAction('size:fine'));
  if (t.includes('medium') || t.includes('normal')) return exec('MEDIUM', () => triggerButtonAction('size:medium'));
  if (t.includes('bold') || t.includes('thick')) return exec('BOLD', () => triggerButtonAction('size:bold'));

  // Tools & actions
  if (t.includes('eraser') || t.includes('erase')) {
    return exec('ERASER', () => {
      state.eraserActive = true;
      state.styleOpen = false;
      syncStyleUI();
      showToast('ERASER ON');
      sfxLock();
    });
  }
  if (t.includes('pen') || t.includes('draw mode')) {
    return exec('DRAW MODE', () => {
      state.eraserActive = false;
      syncStyleUI();
      showToast('DRAW MODE');
      sfxLock();
    });
  }
  if (t.includes('undo')) return exec('UNDO', undoLastStroke);
  if (t.includes('redo')) return exec('REDO', redoLastStroke);
  if (t.includes('clear') || t.includes('purge') || t.includes('wipe') || t.includes('reset')) return exec('PURGE', () => clearCanvas('PURGED BY VOICE'));
  if (t.includes('shape')) return exec('SHAPES', () => triggerButtonAction('shapes'));
  if (t.includes('menu') || t.includes('wheel') || t.includes('radial')) return exec('RADIAL WHEEL', () => openRadialMenu());
  if (t.includes('close') || t.includes('dismiss')) return exec('CLOSE', () => closeRadialMenu());
  if (t.includes('pause') || t.includes('freeze')) return exec('HOLD', () => { if (!state.manualPause) toggleManualPause(); });
  if (t.includes('resume') || t.includes('continue')) return exec('RESUME', () => { if (state.manualPause) toggleManualPause(); });
  if (t.includes('skeleton') || t.includes('hud') || t.includes('dots')) return exec('HUD TOGGLE', () => triggerButtonAction('skeleton'));
  if (t.includes('unmute') || t.includes('sound on')) return exec('SFX ON', () => { state.sfxEnabled = true; syncStyleUI(); sfxLock(); });
  if (t.includes('mute') || t.includes('quiet') || t.includes('sound off')) return exec('SFX OFF', () => { state.sfxEnabled = false; syncStyleUI(); });
  return false;
}

function stopVoiceCommands() {
  state.voiceActive = false;
  if (state.voiceRecognition) {
    try {
      state.voiceRecognition.onend = null;
      state.voiceRecognition.stop();
    } catch (_) {
      // Ignore stop errors
    }
    state.voiceRecognition = null;
  }
  setVoicePill('VOICE · OFF');
  syncStyleUI();
}

function toggleVoiceCommands() {
  if (state.voiceActive) {
    stopVoiceCommands();
    showToast('VOICE · STANDBY');
    sfxTick();
    return;
  }

  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) {
    showToast('VOICE NOT SUPPORTED IN THIS BROWSER', 2400);
    return;
  }

  try {
    const rec = new SR();
    rec.continuous = true;
    rec.interimResults = true;
    rec.lang = 'en-US';

    rec.onstart = () => {
      state.voiceActive = true;
      setVoicePill('VOICE · LISTENING');
      syncStyleUI();
    };

    rec.onresult = (event) => {
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const res = event.results[i];
        const transcript = res[0]?.transcript || '';
        if (handleVoiceTranscript(transcript)) {
          break;
        }
      }
    };

    rec.onerror = (err) => {
      const code = err?.error || '';
      if (code === 'not-allowed' || code === 'service-not-allowed') {
        stopVoiceCommands();
        showToast('MIC PERMISSION BLOCKED', 2400);
      } else if (code === 'network') {
        stopVoiceCommands();
        showToast('VOICE NEEDS INTERNET', 2400);
      }
    };

    rec.onend = () => {
      if (state.voiceActive && (state.mode === 'camera' || state.mode === 'touch')) {
        setTimeout(() => {
          if (!state.voiceActive) return;
          try {
            rec.start();
          } catch (_) {
            stopVoiceCommands();
          }
        }, 250);
      }
    };

    state.voiceRecognition = rec;
    state.voiceActive = true;
    setVoicePill('VOICE · LISTENING');
    syncStyleUI();
    sfxLock();
    showToast('VOICE ONLINE · SAY "SPARKLE" OR "CYAN"');
    rec.start();
  } catch (err) {
    console.warn('Voice start failed:', err);
    stopVoiceCommands();
    showToast('COULD NOT START VOICE MIC', 2200);
  }
}

/* ============================================================
   Air Buttons (Hold fingertip 1s OR real tap)
   ============================================================ */
function getAirButtons() {
  if (state.guideOpen) {
    return [el.btnCloseGuide];
  }
  const list = [
    el.btnUndo,
    el.btnRedo,
    el.btnStyle,
    el.btnEraser,
    el.btnShapes,
    el.btnClear,
    el.btnVoice,
    el.btnSfx,
    el.btnRadial,
    el.btnPause,
    el.btnSkeleton,
    el.btnGuide,
  ];
  if (state.styleOpen) {
    el.paletteGrid.querySelectorAll('.swatch-btn').forEach((b) => list.push(b));
    el.brushGrid.querySelectorAll('.tray-chip').forEach((b) => list.push(b));
    el.sizeGrid.querySelectorAll('.tray-chip').forEach((b) => list.push(b));
  }
  return list;
}

function setButtonDwellProgress(btn, progress) {
  const p = clamp(progress, 0, 1);
  const ring = btn.querySelector('.ring-fill');
  if (ring) {
    ring.style.strokeDashoffset = String(CONFIG.ringCircumference * (1 - p));
  }
  const miniRing = btn.querySelector('.mini-ring-fill');
  if (miniRing) {
    miniRing.style.strokeDashoffset = String(CONFIG.miniRingCircumference * (1 - p));
  }
  btn.style.setProperty('--dwell', p.toFixed(3));
}

function clearAirHover() {
  if (state.hoverBtn) {
    state.hoverBtn.classList.remove('is-hovering');
    setButtonDwellProgress(state.hoverBtn, 0);
    state.hoverBtn = null;
  }
  state.hoverStartAt = 0;
}

function updateAirButtonsDwell(x, y, now, active) {
  if (!active || now < state.buttonCooldownUntil || state.isPinching || state.radial.open) {
    clearAirHover();
    return false;
  }

  const buttons = getAirButtons();
  let hitBtn = null;

  for (const btn of buttons) {
    if (btn.disabled) continue;
    const rect = btn.getBoundingClientRect();
    const pad = btn.classList.contains('tray-chip') || btn.classList.contains('swatch-btn') ? 4 : 8;
    if (x >= rect.left - pad && x <= rect.right + pad && y >= rect.top - pad && y <= rect.bottom + pad) {
      hitBtn = btn;
      break;
    }
  }

  if (!hitBtn) {
    clearAirHover();
    return false;
  }

  if (state.hoverBtn !== hitBtn) {
    clearAirHover();
    state.hoverBtn = hitBtn;
    state.hoverStartAt = now;
    hitBtn.classList.add('is-hovering');
  }

  const elapsed = now - state.hoverStartAt;
  const progress = clamp(elapsed / CONFIG.buttonDwellMs, 0, 1);
  setButtonDwellProgress(hitBtn, progress);

  if (progress >= 1) {
    const action = hitBtn.dataset.airAction;
    hitBtn.classList.add('is-triggered');
    setTimeout(() => hitBtn.classList.remove('is-triggered'), 220);
    clearAirHover();
    state.buttonCooldownUntil = now + CONFIG.buttonCooldownMs;
    triggerButtonAction(action);
  }

  return true;
}

function isPointOverAirZone(x, y) {
  const buttons = getAirButtons();
  for (const btn of buttons) {
    const rect = btn.getBoundingClientRect();
    const pad = 8;
    if (x >= rect.left - pad && x <= rect.right + pad && y >= rect.top - pad && y <= rect.bottom + pad) {
      return true;
    }
  }
  return false;
}

function triggerButtonAction(action) {
  if (!action) return;

  if (action.startsWith('color:')) {
    const hex = action.slice(6);
    const found = PALETTE.find((c) => c.hex === hex);
    state.color = hex;
    state.eraserActive = false;
    syncStyleUI();
    showToast(`CHROMA · ${(found ? found.name : 'COLOR').toUpperCase()}`);
    sfxLock();
    vibrate(14);
    return;
  }

  if (action.startsWith('brush:')) {
    const id = action.slice(6);
    const found = BRUSHES.find((b) => b.id === id);
    state.brush = id;
    state.eraserActive = false;
    syncStyleUI();
    showToast(`EMITTER · ${(found ? found.label : id).toUpperCase()}`);
    sfxLock();
    vibrate(14);
    return;
  }

  if (action.startsWith('size:')) {
    const id = action.slice(5);
    const found = SIZES.find((s) => s.id === id);
    if (found) {
      state.sizeId = found.id;
      state.strokeWidth = found.px;
      syncStyleUI();
      showToast(`WEIGHT · ${found.label.toUpperCase()}`);
      sfxLock();
      vibrate(14);
    }
    return;
  }

  switch (action) {
    case 'undo':
      undoLastStroke();
      break;
    case 'redo':
      redoLastStroke();
      break;
    case 'style':
      state.styleOpen = !state.styleOpen;
      if (state.styleOpen) closeRadialMenu(true);
      syncStyleUI();
      sfxTick();
      vibrate(14);
      break;
    case 'eraser':
      state.eraserActive = !state.eraserActive;
      if (state.eraserActive) state.styleOpen = false;
      syncStyleUI();
      showToast(state.eraserActive ? 'ERASER ENGAGED' : 'EMITTER ENGAGED');
      sfxLock();
      vibrate(16);
      break;
    case 'shapes':
      state.autoShapes = !state.autoShapes;
      syncStyleUI();
      showToast(state.autoShapes ? 'AUTO-SHAPES · ON' : 'FREEHAND ONLY');
      sfxTick();
      vibrate(16);
      break;
    case 'clear':
      clearCanvas('CANVAS PURGED');
      break;
    case 'voice':
      toggleVoiceCommands();
      break;
    case 'sfx':
      state.sfxEnabled = !state.sfxEnabled;
      syncStyleUI();
      if (state.sfxEnabled) sfxLock();
      showToast(state.sfxEnabled ? 'SFX · ONLINE' : 'SFX · MUTED');
      vibrate(12);
      break;
    case 'radial':
      if (state.radial.open) {
        closeRadialMenu();
      } else {
        openRadialMenu(state.viewW * 0.5, state.viewH * 0.48);
      }
      break;
    case 'pause':
      toggleManualPause();
      break;
    case 'skeleton':
      state.showSkeleton = !state.showSkeleton;
      el.btnSkeleton.setAttribute('aria-pressed', String(state.showSkeleton));
      showToast(state.showSkeleton ? 'BIOMETRICS · ON' : 'BIOMETRICS · OFF');
      sfxTick();
      vibrate(16);
      break;
    case 'guide':
      openGuide(true);
      sfxTick();
      vibrate(16);
      break;
    case 'close-guide':
      openGuide(false);
      sfxTick();
      vibrate(16);
      break;
  }
}

function toggleManualPause() {
  state.manualPause = !state.manualPause;
  if (state.manualPause) {
    endStroke();
    closeRadialMenu(true);
    state.isPinching = false;
    state.palmHoldStartAt = 0;
    state.palmClearProgress = 0;
    state.chargeType = null;
    state.chargeProgress = 0;
  }
  el.btnPause.setAttribute('aria-pressed', String(state.manualPause));
  el.pauseIcon.classList.toggle('is-hidden', state.manualPause);
  el.playIcon.classList.toggle('is-hidden', !state.manualPause);
  showToast(state.manualPause ? 'HOLD · ENGAGED' : 'OPTICS · RESUMED');
  sfxLock();
  vibrate(20);
  updateStatusAndHints();
}

function openGuide(open) {
  state.guideOpen = open;
  el.guideModal.classList.toggle('is-hidden', !open);
  if (open) {
    state.styleOpen = false;
    closeRadialMenu(true);
    syncStyleUI();
    endStroke();
    state.isPinching = false;
    clearAirHover();
  }
}

/* ============================================================
   Low-Light Luminance Sampler (tiny 48×36 canvas)
   ============================================================ */
function sampleLowLight(now) {
  if (state.mode !== 'camera' || el.video.readyState < 2) return;
  if (now - state.lastLightCheckAt < CONFIG.lightCheckIntervalMs) return;
  state.lastLightCheckAt = now;

  try {
    lightCtx.drawImage(el.video, 0, 0, lightCanvas.width, lightCanvas.height);
    const data = lightCtx.getImageData(0, 0, lightCanvas.width, lightCanvas.height).data;
    let sum = 0;
    let count = 0;
    for (let i = 0; i < data.length; i += 16) {
      sum += data[i] * 0.299 + data[i + 1] * 0.587 + data[i + 2] * 0.114;
      count++;
    }
    const luma = count ? sum / count : 140;
    state.smoothedLuma = state.smoothedLuma * 0.72 + luma * 0.28;

    if (!state.isLowLight && state.smoothedLuma < CONFIG.lowLightEnterLuma) {
      state.isLowLight = true;
    } else if (state.isLowLight && state.smoothedLuma > CONFIG.lowLightExitLuma) {
      state.isLowLight = false;
    }
  } catch (_) {
    // Ignore transient readback issues
  }
}

/* ============================================================
   HUD Overlay Renderer (J.A.R.V.I.S. Optics Suite)
   - Biometric hand skeleton + pinch gauge bar + palm compass
   - Arc-reactor rotating fingertip reticle + mode readout
   - Segmented holographic clear dial + expanding shockwave
   - Gesture charge arc (Peace / 3-Finger / Thumbs)
   - Mid-air holographic radial wheel (Brush / Chroma / Tools)
   - Wrist-twist holographic size dial (Shaka gesture)
   ============================================================ */
function drawClearShockwave(now) {
  if (!state.clearWave.active) return;
  const elapsed = now - state.clearWave.startAt;
  const t = elapsed / state.clearWave.durationMs;
  if (t >= 1) {
    state.clearWave.active = false;
    return;
  }
  const eased = 1 - Math.pow(1 - t, 3);
  const maxR = Math.hypot(state.viewW, state.viewH) * 0.58;
  const r = 24 + eased * maxR;
  const alpha = (1 - t) * 0.72;

  hudCtx.save();
  hudCtx.beginPath();
  hudCtx.arc(state.clearWave.cx, state.clearWave.cy, r, 0, Math.PI * 2);
  hudCtx.strokeStyle = `rgba(56, 232, 255, ${alpha.toFixed(3)})`;
  hudCtx.lineWidth = Math.max(1.5, 8 * (1 - t));
  hudCtx.shadowColor = '#38e8ff';
  hudCtx.shadowBlur = 18 * (1 - t);
  hudCtx.stroke();

  if (r > 40) {
    hudCtx.beginPath();
    hudCtx.arc(state.clearWave.cx, state.clearWave.cy, r * 0.82, 0, Math.PI * 2);
    hudCtx.strokeStyle = `rgba(245, 184, 65, ${(alpha * 0.45).toFixed(3)})`;
    hudCtx.lineWidth = 1.6;
    hudCtx.shadowBlur = 0;
    hudCtx.stroke();
  }
  hudCtx.restore();
}

function drawBiometricSkeleton(now) {
  if (!state.showSkeleton || !state.hasHand || !state.lastLandmarks) return;
  const lm = state.lastLandmarks;
  hudCtx.save();

  // Hairline cyan vector bones
  hudCtx.strokeStyle = 'rgba(56, 232, 255, 0.30)';
  hudCtx.lineWidth = 1.3;
  hudCtx.beginPath();
  for (let i = 0; i < HAND_CONNECTIONS.length; i++) {
    const [a, b] = HAND_CONNECTIONS[i];
    const pa = mapNormalizedToScreen(lm[a].x, lm[a].y);
    const pb = mapNormalizedToScreen(lm[b].x, lm[b].y);
    hudCtx.moveTo(pa.x, pa.y);
    hudCtx.lineTo(pb.x, pb.y);
  }
  hudCtx.stroke();

  // Tiny hollow joint rings
  for (let i = 0; i < lm.length; i++) {
    if (i === 4 || i === 8) continue;
    const p = mapNormalizedToScreen(lm[i].x, lm[i].y);
    hudCtx.beginPath();
    hudCtx.arc(p.x, p.y, i === 0 || i === 9 ? 3.4 : 2.3, 0, Math.PI * 2);
    hudCtx.fillStyle = 'rgba(2, 10, 20, 0.7)';
    hudCtx.fill();
    hudCtx.strokeStyle = i === 0 || i === 9 ? 'rgba(245, 184, 65, 0.72)' : 'rgba(56, 232, 255, 0.58)';
    hudCtx.lineWidth = 1.1;
    hudCtx.stroke();
  }

  // Subtle palm compass node
  const pc = state.palmCenter;
  const rot = (now * 0.0008) % (Math.PI * 2);
  hudCtx.save();
  hudCtx.translate(pc.x, pc.y);
  hudCtx.rotate(rot);
  hudCtx.strokeStyle = 'rgba(56, 232, 255, 0.36)';
  hudCtx.lineWidth = 1.2;
  for (let i = 0; i < 3; i++) {
    const a0 = (i * Math.PI * 2) / 3;
    hudCtx.beginPath();
    hudCtx.arc(0, 0, 14, a0, a0 + 0.9);
    hudCtx.stroke();
  }
  hudCtx.restore();

  // Thumb-index vector + live pinch gauge bar
  const pThumb = mapNormalizedToScreen(lm[4].x, lm[4].y);
  const pIndex = mapNormalizedToScreen(lm[8].x, lm[8].y);
  hudCtx.strokeStyle = state.isPinching
    ? 'rgba(245, 184, 65, 0.95)'
    : 'rgba(245, 184, 65, 0.42)';
  hudCtx.lineWidth = state.isPinching ? 2.4 : 1.25;
  hudCtx.setLineDash(state.isPinching ? [] : [3, 4]);
  hudCtx.beginPath();
  hudCtx.moveTo(pThumb.x, pThumb.y);
  hudCtx.lineTo(pIndex.x, pIndex.y);
  hudCtx.stroke();
  hudCtx.setLineDash([]);

  // Mini gauge near midpoint when not in radial/dial mode
  if (!state.radial.open && !state.dial.active) {
    const mx = (pThumb.x + pIndex.x) * 0.5;
    const my = (pThumb.y + pIndex.y) * 0.5 - 16;
    const gw = 38;
    const gh = 3;
    const fill = clamp(1 - (state.pinchRatio - 0.15) / 0.85, 0, 1);
    const thresh = clamp(1 - (CONFIG.pinchStartRatio - 0.15) / 0.85, 0, 1);

    hudCtx.fillStyle = 'rgba(2, 10, 20, 0.72)';
    hudCtx.fillRect(mx - gw * 0.5, my, gw, gh);
    hudCtx.fillStyle = state.isPinching ? '#f5b841' : '#38e8ff';
    hudCtx.fillRect(mx - gw * 0.5, my, gw * fill, gh);
    // Trigger tick mark
    hudCtx.fillStyle = '#ffffff';
    hudCtx.fillRect(mx - gw * 0.5 + gw * thresh - 0.5, my - 2, 1, gh + 4);
  }

  hudCtx.restore();
}

function drawHolographicClearDial(now) {
  if (state.palmClearProgress <= 0.02) return;
  const cx = state.palmCenter.x;
  const cy = state.palmCenter.y;
  const r = 46;
  const rot = (now * 0.0022) % (Math.PI * 2);
  const pct = Math.round(state.palmClearProgress * 100);

  hudCtx.save();
  // Dark core halo
  hudCtx.beginPath();
  hudCtx.arc(cx, cy, r - 6, 0, Math.PI * 2);
  hudCtx.fillStyle = 'rgba(18, 4, 8, 0.62)';
  hudCtx.fill();

  // Outer rotating tick ring
  hudCtx.save();
  hudCtx.translate(cx, cy);
  hudCtx.rotate(rot);
  hudCtx.strokeStyle = 'rgba(255, 93, 108, 0.48)';
  hudCtx.lineWidth = 1.4;
  for (let i = 0; i < 20; i++) {
    const a = (i / 20) * Math.PI * 2;
    const len = i % 5 === 0 ? 7 : 3.5;
    hudCtx.beginPath();
    hudCtx.moveTo(Math.cos(a) * (r + 5), Math.sin(a) * (r + 5));
    hudCtx.lineTo(Math.cos(a) * (r + 5 + len), Math.sin(a) * (r + 5 + len));
    hudCtx.stroke();
  }
  hudCtx.restore();

  // Track ring
  hudCtx.beginPath();
  hudCtx.arc(cx, cy, r, 0, Math.PI * 2);
  hudCtx.strokeStyle = 'rgba(255, 255, 255, 0.16)';
  hudCtx.lineWidth = 4;
  hudCtx.stroke();

  // Progress sweep
  hudCtx.beginPath();
  hudCtx.arc(cx, cy, r, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * state.palmClearProgress);
  hudCtx.strokeStyle = '#ff5d6c';
  hudCtx.lineWidth = 4.6;
  hudCtx.lineCap = 'round';
  hudCtx.shadowColor = 'rgba(255, 93, 108, 0.85)';
  hudCtx.shadowBlur = 14;
  hudCtx.stroke();

  hudCtx.shadowBlur = 0;
  hudCtx.fillStyle = '#ffffff';
  hudCtx.font = '600 10px "JetBrains Mono", monospace';
  hudCtx.textAlign = 'center';
  hudCtx.textBaseline = 'middle';
  hudCtx.fillText('PURGE', cx, cy - 6);
  hudCtx.fillStyle = '#ff9ea7';
  hudCtx.font = '600 12px "JetBrains Mono", monospace';
  hudCtx.fillText(`${pct}%`, cx, cy + 8);
  hudCtx.restore();
}

function drawGestureChargeRing() {
  if (!state.chargeType || state.chargeProgress <= 0.03 || state.radial.open || state.dial.active) return;
  const cx = state.palmCenter.x;
  const cy = state.palmCenter.y;
  const r = 34;
  const labelMap = {
    radial: 'WHEEL',
    color: 'CHROMA',
    sizeUp: 'SIZE +',
    sizeDown: 'SIZE -',
  };
  const col = state.chargeType === 'radial' ? '#f5b841' : '#38e8ff';

  hudCtx.save();
  hudCtx.beginPath();
  hudCtx.arc(cx, cy, r, 0, Math.PI * 2);
  hudCtx.strokeStyle = 'rgba(56, 232, 255, 0.16)';
  hudCtx.lineWidth = 3;
  hudCtx.stroke();

  hudCtx.beginPath();
  hudCtx.arc(cx, cy, r, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * state.chargeProgress);
  hudCtx.strokeStyle = col;
  hudCtx.lineWidth = 3.5;
  hudCtx.lineCap = 'round';
  hudCtx.shadowColor = col;
  hudCtx.shadowBlur = 12;
  hudCtx.stroke();

  hudCtx.shadowBlur = 0;
  hudCtx.fillStyle = 'rgba(2, 10, 20, 0.72)';
  hudCtx.fillRect(cx - 28, cy + r + 5, 56, 16);
  hudCtx.fillStyle = col;
  hudCtx.font = '600 9px "JetBrains Mono", monospace';
  hudCtx.textAlign = 'center';
  hudCtx.textBaseline = 'middle';
  hudCtx.fillText(labelMap[state.chargeType] || 'HOLD', cx, cy + r + 13);
  hudCtx.restore();
}

function drawWristDial() {
  if (!state.dial.active) return;
  const cx = state.palmCenter.x;
  const cy = state.palmCenter.y;
  const r = 74;
  const startA = Math.PI * 0.78;
  const endA = Math.PI * 2.22;
  const sweep = endA - startA;

  hudCtx.save();
  hudCtx.beginPath();
  hudCtx.arc(cx, cy, r + 10, 0, Math.PI * 2);
  hudCtx.fillStyle = 'rgba(2, 10, 22, 0.62)';
  hudCtx.fill();

  hudCtx.beginPath();
  hudCtx.arc(cx, cy, r, startA, endA);
  hudCtx.strokeStyle = 'rgba(56, 232, 255, 0.24)';
  hudCtx.lineWidth = 10;
  hudCtx.lineCap = 'round';
  hudCtx.stroke();

  // Active sweep notch
  const ratio = state.dial.activeSizeIdx / (SIZES.length - 1);
  const needleA = startA + ratio * sweep;
  hudCtx.beginPath();
  hudCtx.arc(cx, cy, r, startA, needleA);
  hudCtx.strokeStyle = '#38e8ff';
  hudCtx.lineWidth = 10;
  hudCtx.shadowColor = '#38e8ff';
  hudCtx.shadowBlur = 14;
  hudCtx.stroke();
  hudCtx.shadowBlur = 0;

  // 4 detent markers + labels
  SIZES.forEach((s, i) => {
    const a = startA + (i / (SIZES.length - 1)) * sweep;
    const isSel = i === state.dial.activeSizeIdx;
    const lx = cx + Math.cos(a) * (r - 22);
    const ly = cy + Math.sin(a) * (r - 22);
    hudCtx.fillStyle = isSel ? '#f5b841' : 'rgba(200, 236, 255, 0.72)';
    hudCtx.font = `${isSel ? '700' : '600'} 9px "JetBrains Mono", monospace`;
    hudCtx.textAlign = 'center';
    hudCtx.textBaseline = 'middle';
    hudCtx.fillText(s.label.toUpperCase(), lx, ly);
  });

  // Center readout
  const activeSize = SIZES[state.dial.activeSizeIdx];
  hudCtx.beginPath();
  hudCtx.arc(cx, cy, activeSize.px * 0.65, 0, Math.PI * 2);
  hudCtx.fillStyle = state.color;
  hudCtx.shadowColor = state.color;
  hudCtx.shadowBlur = 12;
  hudCtx.fill();
  hudCtx.shadowBlur = 0;

  hudCtx.fillStyle = '#eef9ff';
  hudCtx.font = '600 10px "JetBrains Mono", monospace';
  hudCtx.textAlign = 'center';
  hudCtx.fillText(`TWIST · ${activeSize.label.toUpperCase()}`, cx, cy + r - 4);
  hudCtx.restore();
}

function drawRadialMenu(now) {
  if (!state.radial.open) return;
  const { cx, cy, radius, hoverKind, hoverIdx, hoverProgress } = state.radial;
  const items = getRadialItems();
  const innerR = radius * 0.36;
  const sliceAngle = (Math.PI * 2) / items.length;
  const openScale = clamp((now - state.radial.openedAt) / 180, 0.15, 1);
  const eased = 1 - Math.pow(1 - openScale, 3);

  hudCtx.save();

  // Top category tabs
  const tabs = getRadialTabRects();
  tabs.forEach((t, i) => {
    const isActive = state.radial.tab === t.id;
    const isHover = hoverKind === 'tab' && hoverIdx === i;
    hudCtx.fillStyle = isActive
      ? '#38e8ff'
      : isHover
        ? 'rgba(56, 232, 255, 0.22)'
        : 'rgba(2, 12, 24, 0.86)';
    hudCtx.strokeStyle = isActive || isHover ? '#38e8ff' : 'rgba(56, 232, 255, 0.32)';
    hudCtx.lineWidth = 1.2;
    hudCtx.beginPath();
    if (hudCtx.roundRect) hudCtx.roundRect(t.x, t.y, t.w, t.h, 8);
    else hudCtx.rect(t.x, t.y, t.w, t.h);
    hudCtx.fill();
    hudCtx.stroke();

    if (isHover && hoverProgress > 0) {
      hudCtx.fillStyle = 'rgba(245, 184, 65, 0.45)';
      hudCtx.fillRect(t.x + 2, t.y + t.h - 4, (t.w - 4) * hoverProgress, 2.5);
    }

    hudCtx.fillStyle = isActive ? '#02101c' : '#eef9ff';
    hudCtx.font = '600 9.5px "JetBrains Mono", monospace';
    hudCtx.textAlign = 'center';
    hudCtx.textBaseline = 'middle';
    hudCtx.fillText(t.label, t.x + t.w * 0.5, t.y + t.h * 0.5);
  });

  // Animated wheel body
  hudCtx.translate(cx, cy);
  hudCtx.scale(eased, eased);

  // Subtle backdrop plate
  hudCtx.beginPath();
  hudCtx.arc(0, 0, radius + 8, 0, Math.PI * 2);
  hudCtx.fillStyle = 'rgba(2, 10, 22, 0.72)';
  hudCtx.fill();
  hudCtx.strokeStyle = 'rgba(56, 232, 255, 0.26)';
  hudCtx.lineWidth = 1.2;
  hudCtx.stroke();

  // Pie slices
  items.forEach((item, i) => {
    const a0 = -Math.PI / 2 + i * sliceAngle + 0.03;
    const a1 = -Math.PI / 2 + (i + 1) * sliceAngle - 0.03;
    const aMid = (a0 + a1) * 0.5;
    const isHover = hoverKind === 'slice' && hoverIdx === i;

    hudCtx.beginPath();
    hudCtx.arc(0, 0, isHover ? radius + 5 : radius, a0, a1);
    hudCtx.arc(0, 0, innerR + 3, a1, a0, true);
    hudCtx.closePath();

    hudCtx.fillStyle = isHover
      ? 'rgba(56, 232, 255, 0.28)'
      : item.selected
        ? 'rgba(245, 184, 65, 0.20)'
        : 'rgba(6, 20, 36, 0.78)';
    hudCtx.fill();
    hudCtx.strokeStyle = isHover
      ? '#38e8ff'
      : item.selected
        ? '#f5b841'
        : 'rgba(56, 232, 255, 0.22)';
    hudCtx.lineWidth = isHover ? 2 : 1.1;
    hudCtx.stroke();

    // Dwell fill bar on hovered outer rim
    if (isHover && hoverProgress > 0) {
      hudCtx.beginPath();
      hudCtx.arc(0, 0, radius + 9, a0, a0 + (a1 - a0) * hoverProgress);
      hudCtx.strokeStyle = '#f5b841';
      hudCtx.lineWidth = 3.5;
      hudCtx.shadowColor = '#f5b841';
      hudCtx.shadowBlur = 10;
      hudCtx.stroke();
      hudCtx.shadowBlur = 0;
    }

    // Color swatch dot or indicator
    const labelR = radius * 0.71;
    const lx = Math.cos(aMid) * labelR;
    const ly = Math.sin(aMid) * labelR;

    if (state.radial.tab === 'color') {
      hudCtx.beginPath();
      hudCtx.arc(lx, ly - 6, 9, 0, Math.PI * 2);
      hudCtx.fillStyle = item.color;
      hudCtx.fill();
      hudCtx.strokeStyle = item.selected ? '#ffffff' : 'rgba(255,255,255,0.35)';
      hudCtx.lineWidth = item.selected ? 2 : 1;
      hudCtx.stroke();

      hudCtx.fillStyle = '#eef9ff';
      hudCtx.font = '600 8px "JetBrains Mono", monospace';
      hudCtx.textAlign = 'center';
      hudCtx.textBaseline = 'middle';
      hudCtx.fillText(item.label.toUpperCase(), lx, ly + 10);
    } else {
      hudCtx.fillStyle = isHover ? '#ffffff' : item.selected ? '#f5b841' : '#d8f3ff';
      hudCtx.font = '600 9.5px "JetBrains Mono", monospace';
      hudCtx.textAlign = 'center';
      hudCtx.textBaseline = 'middle';
      hudCtx.fillText(item.label.toUpperCase(), lx, item.sub ? ly - 4 : ly);
      if (item.sub) {
        hudCtx.fillStyle = 'rgba(56, 232, 255, 0.78)';
        hudCtx.font = '600 8px "JetBrains Mono", monospace';
        hudCtx.fillText(item.sub, lx, ly + 8);
      }
    }
  });

  // Rotating inner hub ring
  hudCtx.save();
  hudCtx.rotate((now * 0.0014) % (Math.PI * 2));
  hudCtx.strokeStyle = 'rgba(56, 232, 255, 0.55)';
  hudCtx.lineWidth = 1.6;
  hudCtx.setLineDash([8, 6]);
  hudCtx.beginPath();
  hudCtx.arc(0, 0, innerR - 4, 0, Math.PI * 2);
  hudCtx.stroke();
  hudCtx.setLineDash([]);
  hudCtx.restore();

  hudCtx.fillStyle = '#f5b841';
  hudCtx.font = '600 9px "JetBrains Mono", monospace';
  hudCtx.textAlign = 'center';
  hudCtx.textBaseline = 'middle';
  hudCtx.fillText('STARK', 0, -5);
  hudCtx.fillStyle = '#93b8cc';
  hudCtx.font = '600 7.5px "JetBrains Mono", monospace';
  hudCtx.fillText('WHEEL', 0, 7);

  hudCtx.restore();
}

function drawArcReactorReticle(now) {
  if (!state.cursor.visible || !state.hasHand) return;
  const { x, y } = state.cursor;
  const paused = state.manualPause || state.fistPaused;
  const cursorColor = paused
    ? '#f5b841'
    : state.eraserActive
      ? '#eef9ff'
      : state.brush === 'rainbow'
        ? '#f5b841'
        : state.color;

  const baseR = state.isPinching ? 13 : state.radial.open ? 16 : 20;
  const spin = (now * (state.isPinching ? 0.004 : 0.0016)) % (Math.PI * 2);
  const tag = state.radial.open
    ? 'MENU'
    : state.dial.active
      ? 'DIAL'
      : paused
        ? 'HLD'
        : state.eraserActive
          ? 'ERS'
          : state.isPinching
            ? 'DRW'
            : `${Math.round(x)}·${Math.round(y)}`;

  hudCtx.save();
  hudCtx.translate(x, y);

  // Outer rotating segmented arc
  hudCtx.save();
  hudCtx.rotate(spin);
  hudCtx.strokeStyle = cursorColor;
  hudCtx.lineWidth = state.isPinching ? 2.4 : 1.7;
  hudCtx.shadowColor = cursorColor;
  hudCtx.shadowBlur = state.isPinching ? 14 : 7;
  if (state.eraserActive) hudCtx.setLineDash([4, 4]);
  for (let i = 0; i < 3; i++) {
    const a0 = (i * Math.PI * 2) / 3 + 0.16;
    const a1 = a0 + 1.38;
    hudCtx.beginPath();
    hudCtx.arc(0, 0, baseR, a0, a1);
    hudCtx.stroke();
  }
  hudCtx.setLineDash([]);
  hudCtx.restore();

  // Micro cardinal crosshairs when hovering
  if (!state.isPinching) {
    hudCtx.strokeStyle = `${cursorColor}88`;
    hudCtx.lineWidth = 1.1;
    const c0 = baseR - 4;
    const c1 = baseR + 5;
    hudCtx.beginPath();
    hudCtx.moveTo(-c1, 0); hudCtx.lineTo(-c0, 0);
    hudCtx.moveTo(c0, 0); hudCtx.lineTo(c1, 0);
    hudCtx.moveTo(0, -c1); hudCtx.lineTo(0, -c0);
    hudCtx.moveTo(0, c0); hudCtx.lineTo(0, c1);
    hudCtx.stroke();
  }

  // Core emitter dot
  hudCtx.beginPath();
  hudCtx.arc(0, 0, state.isPinching ? 5.2 : 3.2, 0, Math.PI * 2);
  hudCtx.fillStyle = cursorColor;
  hudCtx.shadowColor = cursorColor;
  hudCtx.shadowBlur = state.isPinching ? 14 : 8;
  hudCtx.fill();

  // Tiny mode / coord telemetry tag
  hudCtx.shadowBlur = 0;
  hudCtx.font = '600 8.5px "JetBrains Mono", monospace';
  hudCtx.textAlign = 'left';
  hudCtx.textBaseline = 'middle';
  const tagX = baseR + 9;
  const tagY = -baseR * 0.45;
  const tw = hudCtx.measureText(tag).width + 8;
  hudCtx.fillStyle = 'rgba(2, 10, 20, 0.72)';
  hudCtx.fillRect(tagX - 3, tagY - 7, tw, 14);
  hudCtx.fillStyle = cursorColor;
  hudCtx.fillText(tag, tagX + 1, tagY);

  hudCtx.restore();
}

function renderHudOverlay(now = performance.now()) {
  hudCtx.clearRect(0, 0, state.viewW, state.viewH);
  if (state.mode !== 'camera' && state.mode !== 'touch') return;

  drawClearShockwave(now);
  if (state.mode === 'camera') {
    drawBiometricSkeleton(now);
    drawHolographicClearDial(now);
    drawGestureChargeRing();
    drawWristDial();
  }
  drawRadialMenu(now);
  if (state.mode === 'camera') {
    drawArcReactorReticle(now);
  }
}

function ensureHudAnimLoop() {
  if (state.mode !== 'touch') return;
  if (state.hudAnimRafId !== null) return;
  const step = () => {
    const now = performance.now();
    renderHudOverlay(now);
    if (state.mode === 'touch' && (state.radial.open || state.clearWave.active)) {
      state.hudAnimRafId = requestAnimationFrame(step);
    } else {
      state.hudAnimRafId = null;
    }
  };
  state.hudAnimRafId = requestAnimationFrame(step);
}

/* ============================================================
   Status Pill & Hint Visibility
   ============================================================ */
function updateStatusAndHints() {
  const now = performance.now();
  el.statusPill.classList.remove('is-tracking', 'is-drawing', 'is-paused', 'is-nohand');

  if (state.mode === 'touch') {
    el.statusPill.classList.add(state.manualPause ? 'is-paused' : 'is-tracking');
    el.statusText.textContent = state.manualPause
      ? 'HOLD'
      : state.radial.open
        ? 'RADIAL WHEEL'
        : state.eraserActive
          ? 'SIM · ERASER'
          : 'TOUCH SIM';
    el.hintLowLight.classList.add('is-hidden');
    el.hintNoHand.classList.add('is-hidden');
    el.hintClear.classList.add('is-hidden');
    el.hintPaused.classList.toggle('is-hidden', !state.manualPause);
    if (state.manualPause) el.hintPausedText.textContent = 'HOLD · Tap Resume to draw';
    return;
  }

  const paused = state.manualPause || state.fistPaused;
  const noHand = !state.hasHand && now - state.lastHandSeenAt > CONFIG.noHandDelayMs;

  if (state.manualPause) {
    el.statusPill.classList.add('is-paused');
    el.statusText.textContent = 'HOLD';
    el.hintPausedText.textContent = 'HOLD · Tap or dwell Resume';
  } else if (state.fistPaused) {
    el.statusPill.classList.add('is-paused');
    el.statusText.textContent = 'HOLD · FIST';
    el.hintPausedText.textContent = 'FIST HOLD · Open hand to resume';
  } else if (state.radial.open) {
    el.statusPill.classList.add('is-tracking');
    el.statusText.textContent = 'RADIAL WHEEL';
  } else if (state.dial.active) {
    el.statusPill.classList.add('is-tracking');
    el.statusText.textContent = 'SIZE DIAL';
  } else if (state.isPinching) {
    el.statusPill.classList.add('is-drawing');
    el.statusText.textContent = state.eraserActive ? 'ERASING' : 'DRAWING';
  } else if (state.hasHand) {
    el.statusPill.classList.add('is-tracking');
    el.statusText.textContent = state.eraserActive ? 'ERASER · READY' : 'TRACK · LOCKED';
  } else {
    el.statusPill.classList.add('is-nohand');
    el.statusText.textContent = 'SCANNING';
  }

  el.hintLowLight.classList.toggle('is-hidden', !state.isLowLight);
  el.hintNoHand.classList.toggle('is-hidden', !noHand || state.manualPause || state.guideOpen);
  el.hintPaused.classList.toggle('is-hidden', !paused || state.guideOpen);
  el.hintClear.classList.toggle('is-hidden', state.palmClearProgress <= 0.04);
}

/* ============================================================
   Per-Frame Hand Processing Pipeline
   ============================================================ */
function resetGestureCharge() {
  state.chargeType = null;
  state.chargeStartAt = 0;
  state.chargeProgress = 0;
}

function handleNoHandDetected() {
  state.hasHand = false;
  state.lastLandmarks = null;
  state.cursor.visible = false;
  state.palmHoldStartAt = 0;
  state.palmClearProgress = 0;
  state.fistRawFrames = 0;
  state.nonFistRawFrames = 0;
  state.fistPaused = false;
  state.dial.active = false;
  state.dial.rawFrames = 0;
  resetGestureCharge();
  clearAirHover();

  if (state.isPinching) {
    state.pinchDropFrames++;
    if (state.pinchDropFrames > CONFIG.pinchDropGraceFrames) {
      state.isPinching = false;
      state.pinchRawFrames = 0;
      endStroke();
      state.filterX.reset();
      state.filterY.reset();
    }
  } else {
    state.pinchRawFrames = 0;
    state.filterX.reset();
    state.filterY.reset();
  }
}

function handleHandLandmarks(lm, now) {
  state.hasHand = true;
  state.lastHandSeenAt = now;
  state.lastLandmarks = lm;
  state.pinchDropFrames = 0;

  const gesture = analyzeHandGestures(lm);
  state.pinchRatio = gesture.pinchRatio;

  const indexPt = mapNormalizedToScreen(lm[8].x, lm[8].y);
  const thumbPt = mapNormalizedToScreen(lm[4].x, lm[4].y);
  state.palmCenter = mapNormalizedToScreen(lm[9].x, lm[9].y);

  const rawX = state.isPinching ? indexPt.x * 0.6 + thumbPt.x * 0.4 : indexPt.x;
  const rawY = state.isPinching ? indexPt.y * 0.6 + thumbPt.y * 0.4 : indexPt.y;

  const tSec = now * 0.001;
  const smoothX = state.filterX.filter(rawX, tSec);
  const smoothY = state.filterY.filter(rawY, tSec);
  state.cursor.x = smoothX;
  state.cursor.y = smoothY;
  state.cursor.visible = true;

  // 1) Air-button dwell check (disabled while radial wheel is open)
  const hoveringAir = updateAirButtonsDwell(indexPt.x, indexPt.y, now, !gesture.isFist);

  if (state.guideOpen || state.manualPause) {
    state.palmHoldStartAt = 0;
    state.palmClearProgress = 0;
    state.dial.active = false;
    state.dial.rawFrames = 0;
    resetGestureCharge();
    state.isPinching = false;
    endStroke();
    return;
  }

  // 2) Active Mid-Air Radial Wheel interaction
  if (state.radial.open) {
    resetGestureCharge();
    state.dial.active = false;
    if (gesture.isFist || gesture.isOpenPalm) {
      closeRadialMenu();
      return;
    }
    const quickPinch = gesture.pinchRatio < CONFIG.pinchStartRatio;
    updateRadialDwell(smoothX, smoothY, now, quickPinch);
    return;
  }

  // 3) Gesture: FIST = PAUSE
  if (gesture.isFist) {
    state.fistRawFrames++;
    state.nonFistRawFrames = 0;
    if (state.fistRawFrames >= CONFIG.fistEnterFrames) {
      state.fistPaused = true;
      state.isPinching = false;
      state.pinchRawFrames = 0;
      endStroke();
    }
    state.palmHoldStartAt = 0;
    state.palmClearProgress = 0;
    state.dial.active = false;
    state.dial.rawFrames = 0;
    resetGestureCharge();
    return;
  } else {
    state.nonFistRawFrames++;
    state.fistRawFrames = 0;
    if (state.fistPaused && state.nonFistRawFrames >= CONFIG.fistExitFrames) {
      state.fistPaused = false;
    }
  }

  if (state.fistPaused) return;

  // 4) Gesture: OPEN PALM held 1s = PURGE CANVAS
  if (gesture.isOpenPalm && !hoveringAir && now >= state.palmClearCooldownUntil) {
    state.isPinching = false;
    state.pinchRawFrames = 0;
    state.dial.active = false;
    resetGestureCharge();
    endStroke();

    if (!state.palmHoldStartAt) {
      state.palmHoldStartAt = now;
    }
    const elapsed = now - state.palmHoldStartAt;
    if (elapsed > CONFIG.palmClearStartDelayMs) {
      const effective = elapsed - CONFIG.palmClearStartDelayMs;
      state.palmClearProgress = clamp(
        effective / (CONFIG.palmClearHoldMs - CONFIG.palmClearStartDelayMs),
        0,
        1
      );
      if (state.palmClearProgress >= 1) {
        state.palmHoldStartAt = 0;
        state.palmClearProgress = 0;
        state.palmClearCooldownUntil = now + CONFIG.palmClearCooldownMs;
        clearCanvas('PURGED BY PALM', state.palmCenter.x, state.palmCenter.y);
      }
    }
    return;
  } else {
    state.palmHoldStartAt = 0;
    state.palmClearProgress = 0;
  }

  // 5) Gesture: SHAKA (🤙) + Wrist Twist = Live Beam Size Dial
  if (gesture.isShaka && !hoveringAir) {
    state.isPinching = false;
    state.pinchRawFrames = 0;
    resetGestureCharge();
    endStroke();

    state.dial.rawFrames++;
    if (!state.dial.active && state.dial.rawFrames >= CONFIG.dialEnterFrames) {
      state.dial.active = true;
      state.dial.baseAngle = gesture.rollAngle;
      state.dial.startSizeIdx = Math.max(0, SIZES.findIndex((s) => s.id === state.sizeId));
      state.dial.activeSizeIdx = state.dial.startSizeIdx;
      sfxMenuOpen();
      vibrate(16);
    }
    if (state.dial.active) {
      const deltaRad = gesture.rollAngle - state.dial.baseAngle;
      const steps = Math.round(deltaRad / 0.28);
      const nextIdx = clamp(state.dial.startSizeIdx + steps, 0, SIZES.length - 1);
      state.dial.currentAngle = gesture.rollAngle;
      if (nextIdx !== state.dial.activeSizeIdx) {
        state.dial.activeSizeIdx = nextIdx;
        setSizeByIndex(nextIdx);
      }
    }
    return;
  } else {
    if (state.dial.active) {
      const picked = SIZES[state.dial.activeSizeIdx];
      showToast(`WEIGHT · ${picked.label.toUpperCase()}`);
      sfxMenuClose();
    }
    state.dial.active = false;
    state.dial.rawFrames = 0;
  }

  // 6) Hands-free Hold Gestures: Peace (Radial), 3-Finger (Color), Thumbs Up/Down (Size)
  if (!state.isPinching && !hoveringAir && now >= state.gestureCooldownUntil && now >= state.radial.cooldownUntil) {
    let targetType = null;
    let holdMs = 500;
    if (gesture.isPeace) {
      targetType = 'radial';
      holdMs = CONFIG.radialOpenHoldMs;
    } else if (gesture.isThreeFingers) {
      targetType = 'color';
      holdMs = CONFIG.cycleColorHoldMs;
    } else if (gesture.isThumbsUp) {
      targetType = 'sizeUp';
      holdMs = CONFIG.thumbSizeHoldMs;
    } else if (gesture.isThumbsDown) {
      targetType = 'sizeDown';
      holdMs = CONFIG.thumbSizeHoldMs;
    }

    if (targetType) {
      if (state.chargeType !== targetType) {
        state.chargeType = targetType;
        state.chargeStartAt = now;
        state.chargeProgress = 0;
      } else {
        state.chargeProgress = clamp((now - state.chargeStartAt) / holdMs, 0, 1);
        if (state.chargeProgress >= 1) {
          const fired = state.chargeType;
          resetGestureCharge();
          state.gestureCooldownUntil = now + CONFIG.gestureCooldownMs;
          if (fired === 'radial') {
            openRadialMenu(state.palmCenter.x, state.palmCenter.y);
          } else if (fired === 'color') {
            cycleColor(1);
          } else if (fired === 'sizeUp') {
            stepSize(1);
          } else if (fired === 'sizeDown') {
            stepSize(-1);
          }
        }
      }
      return;
    } else {
      resetGestureCharge();
    }
  } else {
    resetGestureCharge();
  }

  // 7) Gesture: PINCH = DRAW
  const overButton = isPointOverAirZone(indexPt.x, indexPt.y);
  if (!state.isPinching) {
    if (!overButton && !hoveringAir && gesture.pinchRatio < CONFIG.pinchStartRatio) {
      if (state.pinchRawFrames === 0) {
        state.pinchCandidateSince = now;
      }
      state.pinchRawFrames++;
      if (
        state.pinchRawFrames >= CONFIG.pinchConfirmFrames &&
        now - state.pinchCandidateSince >= CONFIG.pinchConfirmMs
      ) {
        state.isPinching = true;
        beginStroke(smoothX, smoothY, 'hand');
      }
    } else {
      state.pinchRawFrames = 0;
    }
  } else {
    if (gesture.pinchRatio > CONFIG.pinchReleaseRatio || overButton) {
      state.isPinching = false;
      state.pinchRawFrames = 0;
      endStroke();
    } else {
      appendStrokePoint(smoothX, smoothY, true);
    }
  }
}

/* ============================================================
   Main Camera + Inference Loop
   ============================================================ */
function scheduleNextFrame() {
  if (state.mode !== 'camera') return;
  if ('requestVideoFrameCallback' in el.video) {
    state.videoFrameCallbackId = el.video.requestVideoFrameCallback(onVideoFrame);
  } else {
    state.rafId = requestAnimationFrame(onVideoFrame);
  }
}

function onVideoFrame() {
  if (state.mode !== 'camera') return;
  const now = performance.now();

  if (el.video.readyState >= 2 && el.video.currentTime !== state.lastVideoTime) {
    state.lastVideoTime = el.video.currentTime;

    state.fpsFrames++;
    if (now - state.fpsLastReport >= 700) {
      state.fpsDisplay = Math.round((state.fpsFrames * 1000) / (now - state.fpsLastReport));
      el.fpsValue.textContent = String(state.fpsDisplay);
      state.fpsFrames = 0;
      state.fpsLastReport = now;
    }

    sampleLowLight(now);

    if (state.handLandmarker) {
      const mpTs = Math.max(now, state.lastMpTimestamp + 1);
      state.lastMpTimestamp = mpTs;
      try {
        const result = state.handLandmarker.detectForVideo(el.video, mpTs);
        if (result && result.landmarks && result.landmarks.length > 0) {
          handleHandLandmarks(result.landmarks[0], now);
        } else {
          handleNoHandDetected();
        }
      } catch (err) {
        console.warn('Hand detection frame skipped:', err);
      }
    }

    renderHudOverlay();
    updateStatusAndHints();
  }

  scheduleNextFrame();
}

/* ============================================================
   Loading UI & Error Reporting
   ============================================================ */
function setLoadingStage(step, title, detail, percent) {
  el.loadingTitle.textContent = title;
  el.loadingDetail.textContent = detail;
  el.loadingBar.style.width = `${percent}%`;

  const steps = [el.stepCamera, el.stepModel, el.stepReady];
  steps.forEach((node, idx) => {
    node.classList.remove('is-active', 'is-done');
    if (idx < step) node.classList.add('is-done');
    if (idx === step) node.classList.add('is-active');
  });
}

function showError(title, message, steps = []) {
  stopCameraAndLoop();
  state.mode = 'error';
  el.startScreen.classList.add('is-hidden');
  el.loadingOverlay.classList.add('is-hidden');
  el.studioHud.classList.add('is-hidden');

  el.errorTitle.textContent = title;
  el.errorMessage.textContent = message;
  el.errorSteps.innerHTML = steps.map((s) => `<li>${s}</li>`).join('');
  el.errorOverlay.classList.remove('is-hidden');
}

function describeCameraError(err) {
  const name = err?.name || '';
  if (!window.isSecureContext && location.hostname !== 'localhost' && location.hostname !== '127.0.0.1') {
    return {
      title: 'HTTPS required for camera',
      message: 'Android Chrome only allows camera access on a secure HTTPS address (or localhost).',
      steps: [
        'Open AirDraw Studio using your https:// link.',
        'Meanwhile, you can test all brushes and auto-shapes with Touch Preview below.',
      ],
    };
  }
  if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
    return {
      title: 'Camera permission blocked',
      message: 'AirDraw Studio needs your camera to see your hand. Nothing leaves your device.',
      steps: [
        'Tap the lock/tune icon next to the address bar in Chrome.',
        'Open Permissions → Camera → Allow.',
        'Come back and tap Try Again.',
      ],
    };
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return {
      title: 'No camera found',
      message: 'This device did not report a usable camera.',
      steps: [
        'Check that your camera is enabled and connected.',
        'You can still draw right now using Touch Preview.',
      ],
    };
  }
  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return {
      title: 'Camera is busy',
      message: 'Another app or browser tab may already be using the camera.',
      steps: [
        'Close video call apps or other camera tabs.',
        'Wait 2 seconds, then tap Try Again.',
      ],
    };
  }
  if (err?.isModelError) {
    return {
      title: 'Hand AI failed to load',
      message: 'Could not download the on-device MediaPipe hand model (~8 MB).',
      steps: [
        'Check your internet connection for the first load (later loads are cached).',
        'If you are on restricted Wi-Fi or ad-blocker, allow cdn.jsdelivr.net and storage.googleapis.com.',
        'Tap Try Again to retry.',
      ],
    };
  }
  return {
    title: 'Could not start camera',
    message: err?.message || 'An unexpected error occurred while starting AirDraw Studio.',
    steps: [
      'Refresh the page and tap Start Camera again.',
      'Or try Touch Preview to test drawing without a camera.',
    ],
  };
}

/* ============================================================
   Camera + MediaPipe Startup (Requires Real User Tap)
   ============================================================ */
async function ensureHandLandmarker() {
  if (state.handLandmarker) return state.handLandmarker;

  try {
    const visionMod = await import(`${MEDIAPIPE_CDN}/vision_bundle.mjs`);
    const { FilesetResolver, HandLandmarker } = visionMod;
    const fileset = await FilesetResolver.forVisionTasks(`${MEDIAPIPE_CDN}/wasm`);

    try {
      state.handLandmarker = await HandLandmarker.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath: MODEL_URL,
          delegate: 'GPU',
        },
        runningMode: 'VIDEO',
        numHands: 1,
        minHandDetectionConfidence: 0.6,
        minHandPresenceConfidence: 0.6,
        minTrackingConfidence: 0.55,
      });
      state.delegateUsed = 'GPU';
    } catch (gpuErr) {
      console.warn('GPU delegate failed, falling back to CPU:', gpuErr);
      state.handLandmarker = await HandLandmarker.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath: MODEL_URL,
          delegate: 'CPU',
        },
        runningMode: 'VIDEO',
        numHands: 1,
        minHandDetectionConfidence: 0.55,
        minHandPresenceConfidence: 0.55,
        minTrackingConfidence: 0.5,
      });
      state.delegateUsed = 'CPU';
    }

    return state.handLandmarker;
  } catch (err) {
    err.isModelError = true;
    throw err;
  }
}

async function startCameraStudio() {
  stopCameraAndLoop();
  state.mode = 'loading';
  state.manualPause = false;
  state.fistPaused = false;
  el.btnPause.setAttribute('aria-pressed', 'false');
  el.pauseIcon.classList.remove('is-hidden');
  el.playIcon.classList.add('is-hidden');

  el.startScreen.classList.add('is-hidden');
  el.errorOverlay.classList.add('is-hidden');
  el.loadingOverlay.classList.remove('is-hidden');
  setLoadingStage(0, 'Opening camera…', 'Tap Allow if Chrome asks for camera access', 22);

  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('This browser does not support live camera access.');
    }

    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: { ideal: 'user' },
        width: { ideal: CONFIG.cameraIdealWidth, max: 1280 },
        height: { ideal: CONFIG.cameraIdealHeight, max: 720 },
        frameRate: { ideal: 30, max: 30 },
      },
    });

    state.stream = stream;
    el.video.srcObject = stream;
    await el.video.play();
    resizeCanvases();

    setLoadingStage(1, 'Loading Hand AI…', 'Downloading ~8 MB MediaPipe model (cached after first load)', 58);
    await ensureHandLandmarker();

    setLoadingStage(2, 'Almost ready…', `Running on-device (${state.delegateUsed})`, 92);
    await new Promise((r) => setTimeout(r, 220));

    state.mode = 'camera';
    state.lastHandSeenAt = performance.now();
    state.lastVideoTime = -1;
    state.fpsFrames = 0;
    state.fpsLastReport = performance.now();
    el.fpsValue.textContent = '--';
    const fpsUnit = el.fpsValue.nextElementSibling;
    if (fpsUnit) fpsUnit.style.display = '';

    el.loadingOverlay.classList.add('is-hidden');
    el.studioHud.classList.remove('is-hidden');
    updateHudMeta();
    updateStatusAndHints();
    triggerBootSequence('OPTICS ONLINE');
    scheduleNextFrame();
  } catch (err) {
    console.error('Start camera failed:', err);
    const info = describeCameraError(err);
    showError(info.title, info.message, info.steps);
  }
}

function startTouchPreview() {
  stopCameraAndLoop();
  state.mode = 'touch';
  state.manualPause = false;
  state.fistPaused = false;
  el.btnPause.setAttribute('aria-pressed', 'false');
  el.pauseIcon.classList.remove('is-hidden');
  el.playIcon.classList.add('is-hidden');

  el.startScreen.classList.add('is-hidden');
  el.errorOverlay.classList.add('is-hidden');
  el.loadingOverlay.classList.add('is-hidden');
  el.studioHud.classList.remove('is-hidden');
  el.fpsValue.textContent = 'sim';
  const fpsUnit = el.fpsValue.nextElementSibling;
  if (fpsUnit) fpsUnit.style.display = 'none';
  resizeCanvases();
  updateHudMeta();
  updateStatusAndHints();
  triggerBootSequence('SIMULATOR ONLINE');
  showToast('DRAG TO DRAW · TRY WHEEL & VOICE');
}

function stopCameraAndLoop() {
  if (state.rafId !== null) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
  if (state.hudAnimRafId !== null) {
    cancelAnimationFrame(state.hudAnimRafId);
    state.hudAnimRafId = null;
  }
  if (state.videoFrameCallbackId !== null && typeof el.video.cancelVideoFrameCallback === 'function') {
    el.video.cancelVideoFrameCallback(state.videoFrameCallbackId);
    state.videoFrameCallbackId = null;
  }
  if (state.stream) {
    state.stream.getTracks().forEach((track) => track.stop());
    state.stream = null;
  }
  el.video.srcObject = null;
  endStroke();
  clearAirHover();
  closeRadialMenu(true);
  resetGestureCharge();
  state.dial.active = false;
  state.dial.rawFrames = 0;
  state.clearWave.active = false;
  state.hasHand = false;
  state.isPinching = false;
  state.palmClearProgress = 0;
  state.palmHoldStartAt = 0;
  hudCtx.clearRect(0, 0, state.viewW, state.viewH);
}

function returnToStart() {
  stopVoiceCommands();
  stopCameraAndLoop();
  state.mode = 'idle';
  state.styleOpen = false;
  syncStyleUI();
  openGuide(false);
  el.studioHud.classList.add('is-hidden');
  el.loadingOverlay.classList.add('is-hidden');
  el.errorOverlay.classList.add('is-hidden');
  el.startScreen.classList.remove('is-hidden');
}

/* ============================================================
   Direct Touch / Mouse Drawing & Radial Wheel Tap
   ============================================================ */
const pointerFilterX = new OneEuroFilter(2.2, 0.08, 1.0);
const pointerFilterY = new OneEuroFilter(2.2, 0.08, 1.0);
let activePointerId = null;

el.inkCanvas.addEventListener('pointerdown', (e) => {
  if (state.mode !== 'camera' && state.mode !== 'touch') return;
  if (state.manualPause || state.guideOpen) return;

  // Direct tap/click interaction when radial wheel is open
  if (state.radial.open) {
    const hit = getRadialHit(e.clientX, e.clientY);
    if (hit.kind === 'slice' || hit.kind === 'tab') {
      applyRadialHit(hit);
    } else if (hit.kind === 'outside' || hit.kind === 'hub') {
      closeRadialMenu();
    }
    ensureHudAnimLoop();
    return;
  }

  if (activePointerId !== null) return;

  activePointerId = e.pointerId;
  el.inkCanvas.setPointerCapture(e.pointerId);
  pointerFilterX.reset();
  pointerFilterY.reset();
  const tSec = performance.now() * 0.001;
  const x = pointerFilterX.filter(e.clientX, tSec);
  const y = pointerFilterY.filter(e.clientY, tSec);
  beginStroke(x, y, 'pointer');
});

el.inkCanvas.addEventListener('pointermove', (e) => {
  // Subtle hover highlight for radial wheel on mouse/desktop
  if (state.radial.open && activePointerId === null) {
    const hit = getRadialHit(e.clientX, e.clientY);
    state.radial.hoverKind = hit.kind === 'slice' || hit.kind === 'tab' ? hit.kind : null;
    state.radial.hoverIdx = hit.idx;
    state.radial.hoverProgress = 0;
    ensureHudAnimLoop();
    return;
  }
  if (e.pointerId !== activePointerId || state.activeSource !== 'pointer') return;
  const tSec = performance.now() * 0.001;
  const x = pointerFilterX.filter(e.clientX, tSec);
  const y = pointerFilterY.filter(e.clientY, tSec);
  appendStrokePoint(x, y, false);
});

function finishPointerStroke(e) {
  if (e.pointerId !== activePointerId) return;
  activePointerId = null;
  if (state.activeSource === 'pointer') {
    endStroke();
  }
}

el.inkCanvas.addEventListener('pointerup', finishPointerStroke);
el.inkCanvas.addEventListener('pointercancel', finishPointerStroke);

/* ============================================================
   Button & Keyboard Listeners (Real taps work everywhere)
   ============================================================ */
el.btnStart.addEventListener('click', () => {
  ensureAudioContext();
  startCameraStudio();
});
el.btnTouchPreview.addEventListener('click', () => {
  ensureAudioContext();
  startTouchPreview();
});
el.btnRetry.addEventListener('click', startCameraStudio);
el.btnErrorTouch.addEventListener('click', startTouchPreview);
el.btnErrorHome.addEventListener('click', returnToStart);
el.btnExit.addEventListener('click', returnToStart);

el.btnUndo.addEventListener('click', () => triggerButtonAction('undo'));
el.btnRedo.addEventListener('click', () => triggerButtonAction('redo'));
el.btnStyle.addEventListener('click', () => triggerButtonAction('style'));
el.btnEraser.addEventListener('click', () => triggerButtonAction('eraser'));
el.btnShapes.addEventListener('click', () => triggerButtonAction('shapes'));
el.btnClear.addEventListener('click', () => triggerButtonAction('clear'));
el.btnVoice.addEventListener('click', () => triggerButtonAction('voice'));
el.btnSfx.addEventListener('click', () => triggerButtonAction('sfx'));
el.btnRadial.addEventListener('click', () => triggerButtonAction('radial'));
el.btnPause.addEventListener('click', () => triggerButtonAction('pause'));
el.btnSkeleton.addEventListener('click', () => triggerButtonAction('skeleton'));
el.btnGuide.addEventListener('click', () => triggerButtonAction('guide'));
el.btnCloseGuide.addEventListener('click', () => openGuide(false));
el.btnGuideGotit.addEventListener('click', () => openGuide(false));

window.addEventListener('keydown', (e) => {
  if (state.mode !== 'camera' && state.mode !== 'touch') return;
  if (e.key === 'm' || e.key === 'M') triggerButtonAction('radial');
  else if (e.key === 'v' || e.key === 'V') triggerButtonAction('voice');
  else if (e.key === 'Escape') {
    if (state.radial.open) closeRadialMenu();
    else if (state.guideOpen) openGuide(false);
    else if (state.styleOpen) { state.styleOpen = false; syncStyleUI(); }
  }
});

document.addEventListener('visibilitychange', () => {
  if (document.hidden && state.mode === 'camera') {
    endStroke();
    state.isPinching = false;
  }
});

window.addEventListener('beforeunload', () => {
  stopVoiceCommands();
  stopCameraAndLoop();
  if (state.handLandmarker && typeof state.handLandmarker.close === 'function') {
    try {
      state.handLandmarker.close();
    } catch (_) {
      // Ignore cleanup errors
    }
  }
});

// Initialize UI & Canvas
initStyleTrayUI();
resizeCanvases();
