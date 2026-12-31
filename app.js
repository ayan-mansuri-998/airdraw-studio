/* ============================================================
   AirDraw Studio — Stage 1: Stability
   by Ayan Mansuri
   On-device MediaPipe Hand Landmarker (pinned v0.10.18)
   Only 3 gestures:
     1) Pinch = draw
     2) Open palm (1s) = clear
     3) Fist = pause
   All other controls: large air buttons (1s dwell) or tap.
   ============================================================ */

const MEDIAPIPE_VERSION = '0.10.18';
const MEDIAPIPE_CDN = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}`;
const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

const CONFIG = {
  maxDpr: 1.5, // Keeps memory & fill-rate smooth on 4 GB RAM Android phones
  cameraIdealWidth: 640,
  cameraIdealHeight: 480,
  ringCircumference: 213.63, // 2 * pi * 34

  // Dwell times (ms)
  buttonDwellMs: 1000,
  buttonCooldownMs: 750,
  palmClearHoldMs: 1000,
  palmClearStartDelayMs: 160,
  palmClearCooldownMs: 1300,

  // Gesture thresholds (normalized to palm size: wrist->middleMCP)
  pinchStartRatio: 0.34,
  pinchReleaseRatio: 0.49,
  pinchConfirmFrames: 2,
  pinchConfirmMs: 55,
  pinchDropGraceFrames: 2,
  fistEnterFrames: 4,
  fistExitFrames: 3,

  // Stroke stability
  maxJumpRatio: 0.19, // % of viewport min dimension before breaking a stroke
  minPointDistPx: 2.2,
  baseStrokeWidth: 7,
  strokeColor: '#ffe033',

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

  statusPill: document.getElementById('status-pill'),
  statusText: document.getElementById('status-text'),
  fpsValue: document.getElementById('fps-value'),
  btnExit: document.getElementById('btn-exit'),

  hintLowLight: document.getElementById('hint-low-light'),
  hintNoHand: document.getElementById('hint-no-hand'),
  hintPaused: document.getElementById('hint-paused'),
  hintPausedText: document.getElementById('hint-paused-text'),
  hintClear: document.getElementById('hint-clear'),
  hintToast: document.getElementById('hint-toast'),
  hintToastText: document.getElementById('hint-toast-text'),

  btnUndo: document.getElementById('btn-undo'),
  btnClear: document.getElementById('btn-clear'),
  btnPause: document.getElementById('btn-pause'),
  pauseIcon: document.getElementById('pause-icon'),
  playIcon: document.getElementById('play-icon'),
  pauseLabel: document.getElementById('pause-label'),
  btnSkeleton: document.getElementById('btn-skeleton'),
  btnGuide: document.getElementById('btn-guide'),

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

  // MediaPipe & Camera
  stream: null,
  handLandmarker: null,
  delegateUsed: 'GPU',
  rafId: null,
  videoFrameCallbackId: null,
  lastVideoTime: -1,
  lastMpTimestamp: 0,

  // Canvas logical CSS dimensions
  viewW: window.innerWidth,
  viewH: window.innerHeight,
  dpr: 1,

  // Drawing strokes (stored normalized 0..1 for resize safety & future Stage 2/3/4!)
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

  // Toast timer
  toastTimer: null,
};

/* ============================================================
   Utilities
   ============================================================ */
function clamp(v, min, max) {
  return Math.max(min, Math.min(max, v));
}

function dist2D(a, b) {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return Math.hypot(dx, dy);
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

/* ============================================================
   Canvas Sizing (Safe DPR cap for 4 GB RAM phones)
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

  inkCtx.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);
  hudCtx.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);

  redrawAllStrokes();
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
   Smooth Stroke Rendering (Quadratic Bézier)
   ============================================================ */
function drawStrokePath(ctx, stroke) {
  const pts = stroke.points;
  if (!pts || pts.length === 0) return;

  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.strokeStyle = stroke.color;
  ctx.fillStyle = stroke.color;
  ctx.lineWidth = stroke.width;
  ctx.shadowColor = 'rgba(255, 224, 51, 0.55)';
  ctx.shadowBlur = 10;

  if (pts.length === 1) {
    const p = pts[0];
    ctx.beginPath();
    ctx.arc(p.nx * state.viewW, p.ny * state.viewH, stroke.width * 0.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
    return;
  }

  ctx.beginPath();
  ctx.moveTo(pts[0].nx * state.viewW, pts[0].ny * state.viewH);

  for (let i = 1; i < pts.length - 1; i++) {
    const cx = pts[i].nx * state.viewW;
    const cy = pts[i].ny * state.viewH;
    const nextX = pts[i + 1].nx * state.viewW;
    const nextY = pts[i + 1].ny * state.viewH;
    ctx.quadraticCurveTo(cx, cy, (cx + nextX) * 0.5, (cy + nextY) * 0.5);
  }

  const last = pts[pts.length - 1];
  ctx.lineTo(last.nx * state.viewW, last.ny * state.viewH);
  ctx.stroke();
  ctx.restore();
}

function redrawAllStrokes() {
  inkCtx.clearRect(0, 0, state.viewW, state.viewH);
  for (let i = 0; i < state.strokes.length; i++) {
    drawStrokePath(inkCtx, state.strokes[i]);
  }
  if (state.activeStroke) {
    drawStrokePath(inkCtx, state.activeStroke);
  }
  updateUndoButton();
}

function beginStroke(x, y, source) {
  if (state.activeStroke) endStroke();
  state.activeSource = source;
  state.activeStroke = {
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    tool: 'pen',
    brush: 'glow',
    color: CONFIG.strokeColor,
    width: CONFIG.baseStrokeWidth,
    points: [
      {
        nx: clamp(x / state.viewW, 0, 1),
        ny: clamp(y / state.viewH, 0, 1),
        t: performance.now(),
      },
    ],
  };
  state.redoStack = [];
  redrawAllStrokes();
}

function appendStrokePoint(x, y, allowJumpBreak = true) {
  const stroke = state.activeStroke;
  if (!stroke) return;

  const prev = stroke.points[stroke.points.length - 1];
  const prevX = prev.nx * state.viewW;
  const prevY = prev.ny * state.viewH;
  const dist = Math.hypot(x - prevX, y - prevY);

  if (dist < CONFIG.minPointDistPx) return;

  // Reject impossible single-frame tracking teleports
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
  redrawAllStrokes();
}

function endStroke() {
  if (!state.activeStroke) return;
  if (state.activeStroke.points.length > 0) {
    state.strokes.push(state.activeStroke);
  }
  state.activeStroke = null;
  state.activeSource = null;
  redrawAllStrokes();
}

function undoLastStroke() {
  if (state.activeStroke) {
    state.activeStroke = null;
    state.activeSource = null;
    redrawAllStrokes();
    showToast('Undid stroke');
    vibrate(18);
    return;
  }
  if (state.strokes.length === 0) {
    showToast('Nothing to undo');
    return;
  }
  state.redoStack.push(state.strokes.pop());
  redrawAllStrokes();
  showToast('Undid stroke');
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
  redrawAllStrokes();
  el.clearFlash.classList.add('is-active');
  setTimeout(() => el.clearFlash.classList.remove('is-active'), 240);
  showToast(hadInk ? reason : 'Canvas is already empty');
  if (hadInk) vibrate(38);
}

function updateUndoButton() {
  el.btnUndo.disabled = state.strokes.length === 0 && !state.activeStroke;
}

/* ============================================================
   Gesture Classification (Strictly 3 gestures)
   1) Pinch = draw
   2) Open palm (1s) = clear
   3) Fist = pause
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

  const thumbOut = dist2D(thumbTip, indexMcp) > palmScale * 0.56 && dist2D(thumbTip, pinkyMcp) > palmScale * 0.85;
  const thumbClose = dist2D(thumbTip, middleMcp) < palmScale * 0.72 || dist2D(thumbTip, thumbMcp) < palmScale * 0.45;

  const isFist =
    indexCurl && middleCurl && ringCurl && pinkyCurl && pinchRatio > 0.22 && (thumbClose || dist2D(thumbTip, indexTip) < palmScale * 0.75);

  const isOpenPalm =
    indexExt && middleExt && ringExt && pinkyExt && thumbOut && pinchRatio > 0.65;

  return {
    pinchRatio,
    isFist,
    isOpenPalm,
    palmScale,
  };
}

/* ============================================================
   Air Buttons (Hold fingertip 1s OR real tap)
   ============================================================ */
function getAirButtons() {
  if (state.guideOpen) {
    return [el.btnCloseGuide];
  }
  return [el.btnUndo, el.btnClear, el.btnPause, el.btnSkeleton, el.btnGuide];
}

function setRingProgress(btn, progress) {
  const ring = btn.querySelector('.ring-fill');
  if (!ring) return;
  const offset = CONFIG.ringCircumference * (1 - clamp(progress, 0, 1));
  ring.style.strokeDashoffset = String(offset);
}

function clearAirHover() {
  if (state.hoverBtn) {
    state.hoverBtn.classList.remove('is-hovering');
    setRingProgress(state.hoverBtn, 0);
    state.hoverBtn = null;
  }
  state.hoverStartAt = 0;
}

function updateAirButtonsDwell(x, y, now, active) {
  if (!active || now < state.buttonCooldownUntil || state.isPinching) {
    clearAirHover();
    return false;
  }

  const buttons = getAirButtons();
  let hitBtn = null;

  for (const btn of buttons) {
    if (btn.disabled) continue;
    const rect = btn.getBoundingClientRect();
    const pad = 10; // Forgiving air-touch halo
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
  setRingProgress(hitBtn, progress);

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
    const pad = 12;
    if (x >= rect.left - pad && x <= rect.right + pad && y >= rect.top - pad && y <= rect.bottom + pad) {
      return true;
    }
  }
  return false;
}

function triggerButtonAction(action) {
  switch (action) {
    case 'undo':
      undoLastStroke();
      break;
    case 'clear':
      clearCanvas('Canvas cleared');
      break;
    case 'pause':
      toggleManualPause();
      break;
    case 'skeleton':
      state.showSkeleton = !state.showSkeleton;
      el.btnSkeleton.setAttribute('aria-pressed', String(state.showSkeleton));
      showToast(state.showSkeleton ? 'Hand dots on' : 'Hand dots off');
      vibrate(16);
      break;
    case 'guide':
      openGuide(true);
      vibrate(16);
      break;
    case 'close-guide':
      openGuide(false);
      vibrate(16);
      break;
  }
}

function toggleManualPause() {
  state.manualPause = !state.manualPause;
  if (state.manualPause) {
    endStroke();
    state.isPinching = false;
    state.palmHoldStartAt = 0;
    state.palmClearProgress = 0;
  }
  el.btnPause.setAttribute('aria-pressed', String(state.manualPause));
  el.pauseIcon.classList.toggle('is-hidden', state.manualPause);
  el.playIcon.classList.toggle('is-hidden', !state.manualPause);
  el.pauseLabel.textContent = state.manualPause ? 'Resume' : 'Pause';
  showToast(state.manualPause ? 'Drawing paused' : 'Drawing resumed');
  vibrate(20);
  updateStatusAndHints();
}

function openGuide(open) {
  state.guideOpen = open;
  el.guideModal.classList.toggle('is-hidden', !open);
  if (open) {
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
    // Stride by 16 bytes (every 4th pixel) for ultra-low CPU cost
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
   HUD Overlay Renderer (Cursor, Hand Dots, Open-Palm Ring)
   ============================================================ */
function renderHudOverlay() {
  hudCtx.clearRect(0, 0, state.viewW, state.viewH);
  if (state.mode !== 'camera') return;

  // Optional subtle hand landmarks for easy tracking feedback
  if (state.showSkeleton && state.hasHand && state.lastLandmarks) {
    const lm = state.lastLandmarks;
    hudCtx.save();
    hudCtx.strokeStyle = 'rgba(180, 215, 255, 0.22)';
    hudCtx.lineWidth = 1.6;
    hudCtx.beginPath();
    for (let i = 0; i < HAND_CONNECTIONS.length; i++) {
      const [a, b] = HAND_CONNECTIONS[i];
      const pa = mapNormalizedToScreen(lm[a].x, lm[a].y);
      const pb = mapNormalizedToScreen(lm[b].x, lm[b].y);
      hudCtx.moveTo(pa.x, pa.y);
      hudCtx.lineTo(pb.x, pb.y);
    }
    hudCtx.stroke();

    hudCtx.fillStyle = 'rgba(220, 238, 255, 0.45)';
    for (let i = 0; i < lm.length; i++) {
      if (i === 4 || i === 8) continue;
      const p = mapNormalizedToScreen(lm[i].x, lm[i].y);
      hudCtx.beginPath();
      hudCtx.arc(p.x, p.y, 2.3, 0, Math.PI * 2);
      hudCtx.fill();
    }

    // Pinch connector between thumb tip (4) and index tip (8)
    const pThumb = mapNormalizedToScreen(lm[4].x, lm[4].y);
    const pIndex = mapNormalizedToScreen(lm[8].x, lm[8].y);
    hudCtx.strokeStyle = state.isPinching
      ? 'rgba(255, 224, 51, 0.9)'
      : 'rgba(255, 224, 51, 0.35)';
    hudCtx.lineWidth = state.isPinching ? 3 : 1.5;
    hudCtx.setLineDash(state.isPinching ? [] : [4, 4]);
    hudCtx.beginPath();
    hudCtx.moveTo(pThumb.x, pThumb.y);
    hudCtx.lineTo(pIndex.x, pIndex.y);
    hudCtx.stroke();
    hudCtx.setLineDash([]);
    hudCtx.restore();
  }

  // Open-palm 1s clear progress ring right over the user's palm
  if (state.palmClearProgress > 0.02) {
    const cx = state.palmCenter.x;
    const cy = state.palmCenter.y;
    const r = 42;
    hudCtx.save();
    hudCtx.beginPath();
    hudCtx.arc(cx, cy, r, 0, Math.PI * 2);
    hudCtx.strokeStyle = 'rgba(255, 255, 255, 0.22)';
    hudCtx.lineWidth = 5;
    hudCtx.stroke();

    hudCtx.beginPath();
    hudCtx.arc(cx, cy, r, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * state.palmClearProgress);
    hudCtx.strokeStyle = '#ff6666';
    hudCtx.lineWidth = 5.5;
    hudCtx.lineCap = 'round';
    hudCtx.shadowColor = 'rgba(255, 102, 102, 0.7)';
    hudCtx.shadowBlur = 12;
    hudCtx.stroke();

    hudCtx.fillStyle = '#ffffff';
    hudCtx.font = '600 12px "Inter", system-ui, sans-serif';
    hudCtx.textAlign = 'center';
    hudCtx.textBaseline = 'middle';
    hudCtx.shadowBlur = 4;
    hudCtx.fillText('CLEAR', cx, cy);
    hudCtx.restore();
  }

  // Fingertip cursor
  if (state.cursor.visible && state.hasHand) {
    const { x, y } = state.cursor;
    const paused = state.manualPause || state.fistPaused;
    hudCtx.save();
    hudCtx.beginPath();
    hudCtx.arc(x, y, state.isPinching ? 10 : 13, 0, Math.PI * 2);
    hudCtx.fillStyle = paused
      ? 'rgba(255, 186, 66, 0.22)'
      : state.isPinching
        ? 'rgba(255, 224, 51, 0.92)'
        : 'rgba(255, 224, 51, 0.16)';
    hudCtx.strokeStyle = paused ? '#ffba42' : '#ffe033';
    hudCtx.lineWidth = state.isPinching ? 2.5 : 2.2;
    hudCtx.shadowColor = paused ? 'rgba(255, 186, 66, 0.6)' : 'rgba(255, 224, 51, 0.65)';
    hudCtx.shadowBlur = state.isPinching ? 16 : 8;
    hudCtx.fill();
    hudCtx.stroke();

    if (!state.isPinching) {
      hudCtx.beginPath();
      hudCtx.arc(x, y, 3, 0, Math.PI * 2);
      hudCtx.fillStyle = paused ? '#ffba42' : '#ffe033';
      hudCtx.fill();
    }
    hudCtx.restore();
  }
}

/* ============================================================
   Status Pill & Hint Visibility
   ============================================================ */
function updateStatusAndHints() {
  const now = performance.now();
  el.statusPill.classList.remove('is-tracking', 'is-drawing', 'is-paused', 'is-nohand');

  if (state.mode === 'touch') {
    el.statusPill.classList.add('is-tracking');
    el.statusText.textContent = state.manualPause ? 'Paused' : 'Touch mode';
    el.hintLowLight.classList.add('is-hidden');
    el.hintNoHand.classList.add('is-hidden');
    el.hintClear.classList.add('is-hidden');
    el.hintPaused.classList.toggle('is-hidden', !state.manualPause);
    if (state.manualPause) el.hintPausedText.textContent = 'Paused — tap Resume to draw';
    return;
  }

  const paused = state.manualPause || state.fistPaused;
  const noHand = !state.hasHand && now - state.lastHandSeenAt > CONFIG.noHandDelayMs;

  if (state.manualPause) {
    el.statusPill.classList.add('is-paused');
    el.statusText.textContent = 'Paused';
    el.hintPausedText.textContent = 'Paused — tap or hold Resume';
  } else if (state.fistPaused) {
    el.statusPill.classList.add('is-paused');
    el.statusText.textContent = 'Paused (fist)';
    el.hintPausedText.textContent = 'Fist pause — open hand to resume';
  } else if (state.isPinching) {
    el.statusPill.classList.add('is-drawing');
    el.statusText.textContent = 'Drawing';
  } else if (state.hasHand) {
    el.statusPill.classList.add('is-tracking');
    el.statusText.textContent = 'Ready · Pinch to draw';
  } else {
    el.statusPill.classList.add('is-nohand');
    el.statusText.textContent = 'Show hand';
  }

  el.hintLowLight.classList.toggle('is-hidden', !state.isLowLight);
  el.hintNoHand.classList.toggle('is-hidden', !noHand || state.manualPause || state.guideOpen);
  el.hintPaused.classList.toggle('is-hidden', !paused || state.guideOpen);
  el.hintClear.classList.toggle('is-hidden', state.palmClearProgress <= 0.04);
}

/* ============================================================
   Per-Frame Hand Processing Pipeline
   ============================================================ */
function handleNoHandDetected() {
  state.hasHand = false;
  state.lastLandmarks = null;
  state.cursor.visible = false;
  state.palmHoldStartAt = 0;
  state.palmClearProgress = 0;
  state.fistRawFrames = 0;
  state.nonFistRawFrames = 0;
  state.fistPaused = false;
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

  // Map index fingertip (8) and palm center (9) through exact cover+mirror projection
  const indexPt = mapNormalizedToScreen(lm[8].x, lm[8].y);
  const thumbPt = mapNormalizedToScreen(lm[4].x, lm[4].y);
  state.palmCenter = mapNormalizedToScreen(lm[9].x, lm[9].y);

  // When pinching, blend smoothly toward the thumb-index midpoint for ultra-stable lines
  const rawX = state.isPinching ? (indexPt.x * 0.6 + thumbPt.x * 0.4) : indexPt.x;
  const rawY = state.isPinching ? (indexPt.y * 0.6 + thumbPt.y * 0.4) : indexPt.y;

  const tSec = now * 0.001;
  const smoothX = state.filterX.filter(rawX, tSec);
  const smoothY = state.filterY.filter(rawY, tSec);
  state.cursor.x = smoothX;
  state.cursor.y = smoothY;
  state.cursor.visible = true;

  // 1) Air-button dwell check (works even while paused so Resume/Guide stay reachable!)
  const hoveringAir = updateAirButtonsDwell(indexPt.x, indexPt.y, now, !gesture.isFist);

  if (state.guideOpen || state.manualPause) {
    state.palmHoldStartAt = 0;
    state.palmClearProgress = 0;
    state.isPinching = false;
    endStroke();
    return;
  }

  // 2) Gesture: FIST = PAUSE (with hysteresis)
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
    return;
  } else {
    state.nonFistRawFrames++;
    state.fistRawFrames = 0;
    if (state.fistPaused && state.nonFistRawFrames >= CONFIG.fistExitFrames) {
      state.fistPaused = false;
    }
  }

  if (state.fistPaused) {
    return;
  }

  // 3) Gesture: OPEN PALM held 1 second = CLEAR
  if (gesture.isOpenPalm && !hoveringAir && now >= state.palmClearCooldownUntil) {
    state.isPinching = false;
    state.pinchRawFrames = 0;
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
        clearCanvas('Cleared by open palm');
      }
    }
    return;
  } else {
    state.palmHoldStartAt = 0;
    state.palmClearProgress = 0;
  }

  // 4) Gesture: PINCH = DRAW (with hysteresis + debounce + air-button guard)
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

    // FPS counter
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
        'Open AirDraw Studio using an https:// link (we will deploy one together after Stage 4).',
        'Meanwhile, you can test smoothing and controls with Touch Preview below.',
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
  el.pauseLabel.textContent = 'Pause';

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
    updateStatusAndHints();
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
  el.startScreen.classList.add('is-hidden');
  el.errorOverlay.classList.add('is-hidden');
  el.loadingOverlay.classList.add('is-hidden');
  el.studioHud.classList.remove('is-hidden');
  el.fpsValue.textContent = 'touch';
  const fpsUnit = el.fpsValue.nextElementSibling;
  if (fpsUnit) fpsUnit.style.display = 'none';
  resizeCanvases();
  updateStatusAndHints();
  showToast('Drag anywhere to draw smoothly');
}

function stopCameraAndLoop() {
  if (state.rafId !== null) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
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
  state.hasHand = false;
  state.isPinching = false;
  state.palmClearProgress = 0;
  state.palmHoldStartAt = 0;
  hudCtx.clearRect(0, 0, state.viewW, state.viewH);
}

function returnToStart() {
  stopCameraAndLoop();
  state.mode = 'idle';
  openGuide(false);
  el.studioHud.classList.add('is-hidden');
  el.loadingOverlay.classList.add('is-hidden');
  el.errorOverlay.classList.add('is-hidden');
  el.startScreen.classList.remove('is-hidden');
}

/* ============================================================
   Direct Touch / Mouse Drawing (Works in both Camera & Touch mode)
   ============================================================ */
const pointerFilterX = new OneEuroFilter(2.2, 0.08, 1.0);
const pointerFilterY = new OneEuroFilter(2.2, 0.08, 1.0);
let activePointerId = null;

el.inkCanvas.addEventListener('pointerdown', (e) => {
  if (state.mode !== 'camera' && state.mode !== 'touch') return;
  if (state.manualPause || state.guideOpen) return;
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
   Button Listeners (Real taps work everywhere)
   ============================================================ */
el.btnStart.addEventListener('click', startCameraStudio);
el.btnTouchPreview.addEventListener('click', startTouchPreview);
el.btnRetry.addEventListener('click', startCameraStudio);
el.btnErrorTouch.addEventListener('click', startTouchPreview);
el.btnErrorHome.addEventListener('click', returnToStart);
el.btnExit.addEventListener('click', returnToStart);

el.btnUndo.addEventListener('click', () => triggerButtonAction('undo'));
el.btnClear.addEventListener('click', () => triggerButtonAction('clear'));
el.btnPause.addEventListener('click', () => triggerButtonAction('pause'));
el.btnSkeleton.addEventListener('click', () => triggerButtonAction('skeleton'));
el.btnGuide.addEventListener('click', () => triggerButtonAction('guide'));
el.btnCloseGuide.addEventListener('click', () => openGuide(false));
el.btnGuideGotit.addEventListener('click', () => openGuide(false));

// Graceful cleanup when backgrounding or closing tab
document.addEventListener('visibilitychange', () => {
  if (document.hidden && state.mode === 'camera') {
    endStroke();
    state.isPinching = false;
  }
});

window.addEventListener('beforeunload', () => {
  stopCameraAndLoop();
  if (state.handLandmarker && typeof state.handLandmarker.close === 'function') {
    try {
      state.handLandmarker.close();
    } catch (_) {
      // Ignore cleanup errors
    }
  }
});

// Initial sizing
resizeCanvases();
