/* rftrace shared chain: one synthetic recording for both pages.
   It follows the shapes of rftrace.contracts (RawMeta, FramesMeta, Detection, Track, Vote,
   TrackResult) so a local backend can later fill the same pages.
   Classic script: its top-level names are shared with app.js and play.js. */
'use strict';

// ---------- constants: one recording, cut like configs/stft_512.yaml ----------
const N = 124;                 // frames in 1.0 s: 10 ms frames, 2 ms overlap -> 8 ms step
const FW = 160, FH = 120;      // frame raster: time columns x frequency rows
const STEP_MS = 8, FRAME_MS = 10;
const F_MIN = 2.39e9, F_MAX = 2.49e9, BW = F_MAX - F_MIN;
const GAP = [46, 47, 48];      // frames where the drone signal fades out
const WIFI = [70, 71, 72, 73, 74];
const TRIMS = [5, 17, 29, 38, 55, 66, 68, 77, 86, 93, 101, 109, 115, 120];
const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;

const STAGES = [
  { id: 's-read',   name: 'Запис',     what: 'потік чисел з приймача' },
  { id: 's-frames', name: 'Кадри',     what: 'числа стають картинками' },
  { id: 's-boxes',  name: 'Рамки',     what: 'де в кадрі є сигнал' },
  { id: 's-tracks', name: 'Треки',     what: 'той самий сигнал крізь кадри' },
  { id: 's-votes',  name: 'Голоси',    what: 'яка це модель дрона' },
  { id: 's-print',  name: 'Відбиток',  what: 'друга думка з сирого сигналу' },
  { id: 's-answer', name: 'Відповідь', what: 'одна відповідь на трек' },
];

const SAMPLE = {
  record_id: 'rfuav-dji-mini4pro-s00021-pack1-03',
  label: 'DJI MINI4 PRO',
  sample_rate: 100e6, center_freq: 2.44e9, duration: 1.0, snr_db: 7,
};

const ACCEPT = ['.npy', '.iq', '.bin', '.dat', '.raw', '.cfile', '.sigmf-data'];

// ---------- small helpers ----------
const $ = (s, el = document) => el.querySelector(s);
const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const wait = ms => new Promise(r => setTimeout(r, REDUCED ? 0 : ms));
const num = (v, d = 0) => v.toLocaleString('uk-UA', { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = v => `${Math.round(v * 100)}%`;
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function rng(seed) { // mulberry32
  return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
const hash = k => { let x = Math.sin(k * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); };
const gauss = r => { let u = 0, v = 0; while (!u) u = r(); while (!v) v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
const rowOf = f => (F_MAX - f) / BW * FH;
const tOf = (i, c) => i * STEP_MS + (c + 0.5) * FRAME_MS / FW;
const colOf = (i, t) => (t - i * STEP_MS) / FRAME_MS * FW;

function fitCanvas(cv) {
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(cv.clientWidth * dpr)), h = Math.max(1, Math.round(cv.clientHeight * dpr));
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  const ctx = cv.getContext('2d'); ctx.setTransform(1, 0, 0, 1, 0, 0);
  return { ctx, w, h, dpr };
}

// ---------- the synthetic signal world ----------
const video = { fLo: 2.447e9, fHi: 2.466e9, on: t => ((t - 0.3) % 2.0 + 2.0) % 2.0 < 1.25, fade: t => (t > 366 && t < 396) ? -26 : 0 };
const rc = { slot: t => Math.floor(t / 1.4), on: t => (t % 1.4) < 0.45, f: k => 2.395e9 + hash(k) * 0.09e9 };
const wifi = { fLo: 2.403e9, fHi: 2.421e9, slot: t => Math.floor(t / 0.9), on: t => t >= 560 && t <= 602 && hash(Math.floor(t / 0.9) + 999) < 0.6 && (t % 0.9) < 0.5 };

function band(row, lo, hi) { // soft-edged membership of a row in [lo, hi] rows
  const d = Math.max(lo - row, row - hi, 0);
  return d === 0 ? 1 : Math.max(0, 1 - d / 1.6);
}

function buildFrame(i, r) {
  const db = new Float32Array(FW * FH);
  const vLo = rowOf(video.fHi), vHi = rowOf(video.fLo);
  const wLo = rowOf(wifi.fHi), wHi = rowOf(wifi.fLo);
  for (let c = 0; c < FW; c++) {
    const t = tOf(i, c);
    const vOn = video.on(t), vAtt = video.fade(t);
    const k = rc.slot(t), rcOn = rc.on(t), rcRow = rowOf(rc.f(k));
    const wOn = wifi.on(t);
    for (let y = 0; y < FH; y++) {
      let v = -93 + gauss(r) * 3.2 - y * .03;
      if (vOn) { const m = band(y, vLo, vHi); if (m) v = Math.max(v, -58 + vAtt + Math.sin(y * 1.3 + i * .21) * 3 + gauss(r) * 2.2 - (1 - m) * 30); }
      if (rcOn) { const m = band(y, rcRow - .6, rcRow + .6); if (m) v = Math.max(v, -73 + gauss(r) - (1 - m) * 20); }
      if (wOn) { const m = band(y, wLo, wHi); if (m) v = Math.max(v, -63 + gauss(r) * 1.5 - (1 - m) * 25); }
      db[y * FW + c] = v;
    }
  }
  return db;
}

function rasterize(db) { // dB -> grey film print, vmin -100, vmax -40 as in configs/stft_512.yaml
  const cv = document.createElement('canvas'); cv.width = FW; cv.height = FH;
  const ctx = cv.getContext('2d'); const img = ctx.createImageData(FW, FH);
  for (let p = 0; p < db.length; p++) {
    const g = Math.pow(clamp((db[p] + 100) / 60, 0, 1), 1.15) * 255;
    img.data[p * 4] = g * 1.0; img.data[p * 4 + 1] = g * .97; img.data[p * 4 + 2] = g * .92; img.data[p * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return cv;
}

function detections(i, r) {
  const out = [];
  const vLo = rowOf(video.fHi), vHi = rowOf(video.fLo);
  if (!GAP.includes(i)) out.push({ frame_idx: i, kind: 't1', x: 2, y: vLo - 1.5, w: FW - 4, h: vHi - vLo + 3, confidence: 0.62 + r() * 0.33, f_low: video.fLo, f_high: video.fHi });
  if (WIFI.includes(i)) {
    let c0 = FW, c1 = 0;
    for (let c = 0; c < FW; c++) if (wifi.on(tOf(i, c))) { c0 = Math.min(c0, c); c1 = Math.max(c1, c); }
    if (c1 > c0) out.push({ frame_idx: i, kind: 't2', x: c0 - 1, y: rowOf(wifi.fHi) - 1.5, w: c1 - c0 + 3, h: rowOf(wifi.fLo) - rowOf(wifi.fHi) + 3, confidence: 0.55 + r() * 0.23, f_low: wifi.fLo, f_high: wifi.fHi });
  }
  if (TRIMS.includes(i)) {
    const k = Math.ceil(i * STEP_MS / 1.4) + 1, t0 = k * 1.4, f = rc.f(k);
    const x0 = colOf(i, t0), x1 = colOf(i, t0 + 0.45), y = rowOf(f);
    out.push({ frame_idx: i, kind: 'trim', x: x0 - 1.5, y: y - 2.5, w: x1 - x0 + 3, h: 5, confidence: 0.3 + r() * 0.22, f_low: f - .6e6, f_high: f + .6e6 });
  }
  return out;
}

function shuffled(list, r) { const a = list.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
function expand(counts) { return Object.entries(counts).flatMap(([k, n]) => Array(n).fill(k)); }

function buildRecording(source) {
  const r = rng(20261205);
  const frames = [], dets = [];
  for (let i = 0; i < N; i++) { const db = buildFrame(i, r); frames.push(rasterize(db)); dets.push(...detections(i, r)); }
  const t1 = dets.filter(d => d.kind === 't1'), t2 = dets.filter(d => d.kind === 't2'), trims = dets.filter(d => d.kind === 'trim');
  const votes1 = shuffled(expand({ 'DJI MINI4 PRO': 52, 'DJI MINI3': 33, 'DJI AVATA2': 19, 'DJI MAVIC3 PRO': 11, 'DJI FPV COMBO': 6 }), r)
    .map((type_pred, k) => ({ det_idx: k, frame_idx: t1[k].frame_idx, type_pred, type_conf: 0.3 + r() * 0.5 }));
  const votes2 = ['SIYI MK15', 'Herelink Hx4', 'SIYI MK15', 'FUTABA T14SG', 'DJI MINI3']
    .map((type_pred, k) => ({ det_idx: k, frame_idx: t2[k].frame_idx, type_pred, type_conf: 0.25 + r() * 0.3 }));
  const lstm = { 'DJI MINI4 PRO': .58, 'DJI MINI3': .21, 'DJI AVATA2': .09, 'DJI MAVIC3 PRO': .06, 'DJI FPV COMBO': .03, 'YUNZHUO H16': .01, 'FUTABA T14SG': .01, 'SIYI MK15': .01 };
  return {
    source, meta: SAMPLE, frames, dets,
    tracks: [
      { track_id: 1, n_frames: t1.length, gaps: GAP.length, t_start: 0, t_end: (N - 1) * STEP_MS + FRAME_MS, detections: t1, votes: votes1 },
      { track_id: 2, n_frames: t2.length, gaps: 0, t_start: WIFI[0] * STEP_MS, t_end: WIFI.at(-1) * STEP_MS + FRAME_MS, detections: t2, votes: votes2 },
    ],
    trims, lstm,
  };
}

function tally(votes) {
  const t = {}; for (const v of votes) t[v.type_pred] = (t[v.type_pred] || 0) + 1;
  return Object.entries(t).sort((a, b) => b[1] - a[1]);
}
