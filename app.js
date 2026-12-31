/* ============================================================
   AirDraw Studio — Stage 2: Drawing, Textures & Auto-Shapes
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

const PALETTE = [
  { id: 'yellow', name: 'Sun Yellow', hex: '#ffe033' },
  { id: 'cyan', name: 'Electric Cyan', hex: '#38e8ff' },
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

  // Dwell times (ms)
  buttonDwellMs: 1000,
  buttonCooldownMs: 650,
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

  statusPill: document.getElementById('status-pill'),
  statusText: document.getElementById('status-text'),
  fpsValue: document.getElementById('fps-value'),
  btnPause: document.getElementById('btn-pause'),
  pauseIcon: document.getElementById('pause-icon'),
  playIcon: document.getElementById('play-icon'),
  btnSkeleton: document.getElementById('btn-skeleton'),
  btnGuide: document.getElementById('btn-guide'),
  btnExit: document.getElementById('btn-exit'),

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

  // Stage 2 drawing settings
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

  const thumbOut =
    dist2D(thumbTip, indexMcp) > palmScale * 0.56 && dist2D(thumbTip, pinkyMcp) > palmScale * 0.85;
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
  const list = [
    el.btnUndo,
    el.btnRedo,
    el.btnStyle,
    el.btnEraser,
    el.btnShapes,
    el.btnClear,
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
  if (!active || now < state.buttonCooldownUntil || state.isPinching) {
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
    showToast(found ? found.name : 'Color selected');
    vibrate(14);
    return;
  }

  if (action.startsWith('brush:')) {
    const id = action.slice(6);
    const found = BRUSHES.find((b) => b.id === id);
    state.brush = id;
    state.eraserActive = false;
    syncStyleUI();
    showToast(`${found ? found.label : id} brush`);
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
      showToast(`Weight: ${found.label}`);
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
      syncStyleUI();
      vibrate(14);
      break;
    case 'eraser':
      state.eraserActive = !state.eraserActive;
      if (state.eraserActive) state.styleOpen = false;
      syncStyleUI();
      showToast(state.eraserActive ? 'Eraser on' : 'Eraser off');
      vibrate(16);
      break;
    case 'shapes':
      state.autoShapes = !state.autoShapes;
      syncStyleUI();
      showToast(state.autoShapes ? 'Auto-shapes on' : 'Freehand only');
      vibrate(16);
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
  showToast(state.manualPause ? 'Drawing paused' : 'Drawing resumed');
  vibrate(20);
  updateStatusAndHints();
}

function openGuide(open) {
  state.guideOpen = open;
  el.guideModal.classList.toggle('is-hidden', !open);
  if (open) {
    state.styleOpen = false;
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
   HUD Overlay Renderer (Cursor, Hand Dots, Open-Palm Ring)
   ============================================================ */
function renderHudOverlay() {
  hudCtx.clearRect(0, 0, state.viewW, state.viewH);
  if (state.mode !== 'camera') return;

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

  if (state.cursor.visible && state.hasHand) {
    const { x, y } = state.cursor;
    const paused = state.manualPause || state.fistPaused;
    const cursorColor = paused
      ? '#ffba42'
      : state.eraserActive
        ? '#ffffff'
        : state.brush === 'rainbow'
          ? '#ffe033'
          : state.color;

    hudCtx.save();
    hudCtx.beginPath();
    hudCtx.arc(x, y, state.isPinching ? 10 : 13, 0, Math.PI * 2);
    hudCtx.fillStyle = paused
      ? 'rgba(255, 186, 66, 0.22)'
      : state.isPinching
        ? cursorColor
        : 'rgba(255, 255, 255, 0.14)';
    hudCtx.strokeStyle = cursorColor;
    hudCtx.lineWidth = state.isPinching ? 2.5 : 2.2;
    hudCtx.shadowColor = cursorColor;
    hudCtx.shadowBlur = state.isPinching ? 14 : 7;
    hudCtx.fill();
    hudCtx.stroke();

    if (!state.isPinching) {
      hudCtx.beginPath();
      hudCtx.arc(x, y, 3, 0, Math.PI * 2);
      hudCtx.fillStyle = cursorColor;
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
    el.statusPill.classList.add(state.manualPause ? 'is-paused' : 'is-tracking');
    el.statusText.textContent = state.manualPause
      ? 'Paused'
      : state.eraserActive
        ? 'Touch · Eraser'
        : 'Touch mode';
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
    el.statusText.textContent = state.eraserActive ? 'Erasing' : 'Drawing';
  } else if (state.hasHand) {
    el.statusPill.classList.add('is-tracking');
    el.statusText.textContent = state.eraserActive ? 'Eraser · Pinch' : 'Pinch to draw';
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

  // 1) Air-button dwell check
  const hoveringAir = updateAirButtonsDwell(indexPt.x, indexPt.y, now, !gesture.isFist);

  if (state.guideOpen || state.manualPause) {
    state.palmHoldStartAt = 0;
    state.palmClearProgress = 0;
    state.isPinching = false;
    endStroke();
    return;
  }

  // 2) Gesture: FIST = PAUSE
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

  if (state.fistPaused) return;

  // 3) Gesture: OPEN PALM held 1s = CLEAR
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

  // 4) Gesture: PINCH = DRAW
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
  el.btnPause.setAttribute('aria-pressed', 'false');
  el.pauseIcon.classList.remove('is-hidden');
  el.playIcon.classList.add('is-hidden');

  el.startScreen.classList.add('is-hidden');
  el.errorOverlay.classList.add('is-hidden');
  el.loadingOverlay.classList.add('is-hidden');
  el.studioHud.classList.remove('is-hidden');
  el.fpsValue.textContent = 'touch';
  const fpsUnit = el.fpsValue.nextElementSibling;
  if (fpsUnit) fpsUnit.style.display = 'none';
  resizeCanvases();
  updateStatusAndHints();
  showToast('Drag to draw · Try Style & Shapes');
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
  state.styleOpen = false;
  syncStyleUI();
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
el.btnRedo.addEventListener('click', () => triggerButtonAction('redo'));
el.btnStyle.addEventListener('click', () => triggerButtonAction('style'));
el.btnEraser.addEventListener('click', () => triggerButtonAction('eraser'));
el.btnShapes.addEventListener('click', () => triggerButtonAction('shapes'));
el.btnClear.addEventListener('click', () => triggerButtonAction('clear'));
el.btnPause.addEventListener('click', () => triggerButtonAction('pause'));
el.btnSkeleton.addEventListener('click', () => triggerButtonAction('skeleton'));
el.btnGuide.addEventListener('click', () => triggerButtonAction('guide'));
el.btnCloseGuide.addEventListener('click', () => openGuide(false));
el.btnGuideGotit.addEventListener('click', () => openGuide(false));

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

// Initialize UI & Canvas
initStyleTrayUI();
resizeCanvases();
