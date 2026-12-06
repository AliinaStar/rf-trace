/* rftrace shared chain: the recording both pages show.
   With ui/data/demo.js (scripts/ui_demo.py) it is a real RFUAV record after stages 1-4 on the
   laptop; without it, a synthetic recording in the same shapes of rftrace.contracts (RawMeta,
   FramesMeta, Detection, Track, Vote, TrackResult).
   Classic script: its top-level names are shared with app.js and play.js. */
'use strict';

const DEMO = window.RFTRACE_DEMO || null;   // set by data/demo.js when it was built
const REAL = !!DEMO;
// the real record carries stage 5's verdicts (results/ of the frozen classifier) for its tracks
const VERDICT = REAL && DEMO.tracks.some(t => t.votes?.length);
// who drew the real record's boxes: the frozen YOLO, or the threshold of stage 1 (oracle boxes);
// a demo.js written before scripts/ui_demo.py exported it is the threshold record of #85
const BY_YOLO = REAL && DEMO.meta.boxes_from === 'yolo';
const RAN_ON = BY_YOLO ? 'етапи 1–4 прораховано на Kaggle тими самими вагами' : 'етапи 1–4 прораховано на ноутбуці';

// ---------- constants: one recording, cut like configs/stft_512.yaml ----------
const N = REAL ? DEMO.meta.n_frames : 124;  // 1.0 s: 10 ms frames, 2 ms overlap -> 8 ms step
const FW = REAL ? DEMO.atlas.width : 160;   // frame raster: time columns x frequency rows
const FH = REAL ? DEMO.atlas.height : 120;
const STEP_MS = REAL ? DEMO.meta.step_ms : 8, FRAME_MS = REAL ? DEMO.meta.frame_ms : 10;
const F_MIN = REAL ? DEMO.meta.freq_min : 2.39e9, F_MAX = REAL ? DEMO.meta.freq_max : 2.49e9;
const BW = F_MAX - F_MIN;
const GAP = [46, 47, 48];      // synthetic: frames where the drone signal fades out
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

const SAMPLE = REAL ? DEMO.meta : {
  record_id: 'rfuav-dji-mini4pro-s00021-pack1-03',
  label: 'DJI MINI4 PRO',
  sample_rate: 100e6, center_freq: 2.44e9, duration: 1.0, snr_db: 7, n_samples: 1e8,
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

// A track's majority over its votes: { model, n, total, share }, or null without votes.
function verdictOf(t) {
  if (!t?.votes.length) return null;
  const [model, n] = tally(t.votes)[0];
  return { model, n, total: t.votes.length, share: n / t.votes.length };
}

// The tracks other than track 1 that have votes, and how many of them side with track 1.
function othersAgree(rec) {
  const [T1, ...rest] = rec.tracks, w = verdictOf(T1)?.model;
  const voted = rest.filter(t => t.votes.length);
  return { agree: voted.filter(t => verdictOf(t).model === w).length, total: voted.length, model: w };
}

// Every track's verdict as list items: number, frames, model, share of its votes.
function verdictItems(rec) {
  return rec.tracks.filter(t => t.votes.length).map((t, k) => {
    const v = verdictOf(t), win = v.model === verdictOf(rec.tracks[0]).model;
    return `<li class="verdicts__row${win ? ' verdicts__row--win' : ''}"><span class="verdicts__no">${k + 1}</span><span class="verdicts__len">${nOf(t.n_frames, 'кадр', 'кадри', 'кадрів')}</span><span class="verdicts__model">${v.model}</span><span class="verdicts__n">${pct(v.share)}</span></li>`;
  }).join('');
}

// The tracks' verdicts in one line, for a screen with no room for the list:
// "8 за YUNZHUO H16, по одному за DJI MINI3, SIYI MK15".
function verdictsLine(rec) {
  const t = tally(rec.tracks.filter(x => x.votes.length).map(x => ({ type_pred: verdictOf(x).model })));
  const many = t.filter(([, n]) => n > 1).map(([m, n]) => `${n} за ${m}`), ones = t.filter(([, n]) => n === 1).map(([m]) => m);
  return [...many, ...(ones.length ? [`${ones.length > 1 ? 'по одному' : 'один'} за ${ones.join(', ')}`] : [])].join('; ');
}

function tally(votes) {
  const t = {}; for (const v of votes) t[v.type_pred] = (t[v.type_pred] || 0) + 1;
  return Object.entries(t).sort((a, b) => b[1] - a[1]);
}

// ---------- the real record (data/demo.js) ----------
const ATLAS = REAL ? Object.assign(new Image(), { src: `data:image/png;base64,${DEMO.atlas.png}` }) : null;
const READY = ATLAS ? ATLAS.decode().catch(() => {}) : Promise.resolve();

function tintTile(sx, sy) { // a grey atlas tile -> the same warm film print as rasterize()
  const cv = document.createElement('canvas'); cv.width = FW; cv.height = FH;
  const ctx = cv.getContext('2d'); ctx.drawImage(ATLAS, sx, sy, FW, FH, 0, 0, FW, FH);
  const img = ctx.getImageData(0, 0, FW, FH), d = img.data;
  for (let p = 0; p < d.length; p += 4) { const g = Math.pow(d[p] / 255, 1.15) * 255; d[p] = g; d[p + 1] = g * .97; d[p + 2] = g * .92; }
  ctx.putImageData(img, 0, 0);
  return cv;
}

function loadRecording(source) {
  const cols = DEMO.atlas.cols;
  const frames = Array.from({ length: N }, (_, i) => tintTile((i % cols) * FW, Math.floor(i / cols) * FH));
  const [t1, t2] = DEMO.tracks, size = new Map(DEMO.tracks.map(t => [t.track_id, t.n_frames]));
  const kindOf = id => id === t1?.track_id ? 't1' : id === t2?.track_id ? 't2' : size.get(id) === 1 ? 'trim' : 'other';
  const dets = DEMO.dets.map(([frame_idx, x, y, w, h, track_id, f_low, f_high]) =>
    ({ frame_idx, x, y, w, h, track_id, f_low, f_high, confidence: 1, kind: kindOf(track_id) }));
  const tracks = DEMO.tracks.map(t => ({
    ...t, detections: dets.filter(d => d.track_id === t.track_id),
    votes: (t.votes || []).map(([frame_idx, type_pred, type_conf], det_idx) => ({ det_idx, frame_idx, type_pred, type_conf })),
  }));
  return {
    source, meta: SAMPLE, frames, dets, tracks, trims: dets.filter(d => d.kind === 'trim'),
    lstm: null, real: true, journal: DEMO.journal, env: DEMO.env, iq: DEMO.iq, iq_us: DEMO.iq_us, pins: DEMO.pins,
  };
}

// Frames the scenes zoom into, read off the recording rather than fixed: the gap inside track 1,
// a ten-frame window around track 2, and the frames the loupe stamps just before it.
function withMarks(rec) {
  const [T1, T2] = rec.tracks;
  const on = new Set(T1.detections.map(d => d.frame_idx)), f0 = Math.min(...on), f1 = Math.max(...on);
  rec.gap = [];
  for (let i = f0; i <= f1; i++) if (!on.has(i)) rec.gap.push(i);
  const t2 = T2 ? T2.detections.map(d => d.frame_idx) : [Math.floor(N / 2)];
  rec.win = clamp(Math.round((Math.min(...t2) + Math.max(...t2)) / 2) - 5, 0, N - 10);
  rec.loupe = clamp(rec.win - 5, 0, N - 9);
  return rec;
}

function recording(source) { return withMarks(REAL ? loadRecording(source) : buildRecording(source)); }

// Ukrainian plural: plural(5, 'кадр', 'кадри', 'кадрів') -> 'кадрів'
function plural(n, one, few, many) {
  const a = Math.abs(n) % 100, b = a % 10;
  return a > 10 && a < 20 ? many : b === 1 ? one : b >= 2 && b <= 4 ? few : many;
}
const nOf = (n, one, few, many) => `${num(n)} ${plural(n, one, few, many)}`;

// The stage 5 numbers of the Kaggle journal the real mode quotes (scripts/ui_demo.py): this test
// pack's when the record's SNR names only its own session, else the whole test split.
const NUMS = REAL ? (() => {
  const j = DEMO.journal, p = j.pack, o = p?.oracle ?? j.oracle, y = p?.yolo ?? j.yolo;
  return { pack: !!p, snr: p?.snr_db, frame: o.acc_frame, vote: o.acc_vote, yolo: y?.acc_vote, noise: j.noise?.acc_vote, recall: j.yolo_recall.value };
})() : null;

// ---------- drawing shared by both pages ----------
function drawWave(ctx, w, h, dpr, arr, color, gain) {
  ctx.beginPath(); ctx.strokeStyle = color; ctx.lineWidth = 1.2 * dpr;
  arr.forEach((v, s) => { const x = s / (arr.length - 1) * w, y = h / 2 - v * h * gain; s ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
  ctx.stroke();
}

// One point per frame and track: the centre of that track's boxes in the frame (a frame of the
// real record holds about thirty boxes of track 1, one per burst).
function tapePoints(strip, base) {
  const pts = { t1: [], t2: [] };
  for (const f of strip.querySelectorAll('.frame')) {
    for (const kind of ['t1', 't2']) {
      const rs = [...f.querySelectorAll(`.mini-box[data-kind="${kind}"]`)].map(b => b.getBoundingClientRect());
      if (!rs.length) continue;
      const cx = rs.reduce((a, r) => a + r.left + r.width / 2, 0) / rs.length, cy = rs.reduce((a, r) => a + r.top + r.height / 2, 0) / rs.length;
      pts[kind].push([cx - base.left, cy - base.top]);
    }
  }
  return pts;
}

// Real-mode copy shared by both pages: plain words for a wide audience, no pipeline jargon.
const COPY = REAL ? {
  boxes: BY_YOLO
    ? 'Тут рамки намалювала нейромережа YOLO із замороженими вагами: у кожному кадрі вона обводить усе, що схоже на передавач. Справжніх сплесків вона поки знаходить приблизно половину.'
    : 'Тут рамки намалював простий поріг: обведено все, що помітно гучніше за шум. Нейромережа YOLO мала б знаходити ці сплески сама, але поки знаходить приблизно половину.',
  boxMark: BY_YOLO ? 'рамка YOLO' : 'рамка за порогом',
  boxesDone: n => `У всіх ${N} кадрах ${BY_YOLO ? 'YOLO обвела' : 'поріг обвів'} <b>${num(n)}</b> ${plural(n, 'сплеск', 'сплески', 'сплесків')} сигналу, кожен окремо. Зшити їх у передавачі має наступний крок.`,
  tracks: rec => {
    const [T1] = rec.tracks, rest = rec.dets.length - T1.detections.length, others = rec.tracks.length - 1;
    const aside = others
      ? `Решта ${nOf(rest, 'рамка', 'рамки', 'рамок')} ${plural(rest, 'розійшлася', 'розійшлися', 'розійшлися')} по ${nOf(others, 'коротшому треку', 'коротших треках', 'коротших треках')}.`
      : 'Окремих рамок не лишилося.';
    return `Трекер зшиває рамки на тій самій частоті з кадру в кадр. Так виходить трек: один передавач, простежений крізь час. Найдовший трек тут тягнеться через ${nOf(T1.n_frames, 'кадр', 'кадри', 'кадрів')}. ${aside}`;
  },
  scope: NUMS.pack ? 'інші секунди того самого польоту, яких модель не бачила під час навчання' : 'усі записи, яких модель не бачила під час навчання',
  from: NUMS.pack ? 'Kaggle, цей політ' : 'Kaggle, увесь тест',
  note: () => `Окремий кадр називає модель правильно в ${pct(NUMS.frame)} випадків, а голос усього треку в ${pct(NUMS.vote)}: більшість виправляє помилки окремих кадрів. Цей трек на ноутбуці не класифіковано, бо ваг моделі тут ще немає.`,
  answerTitle: 'Хто в цьому записі насправді',
  doubt: () => `Вище назва дрона з опису запису, а не відповідь, порахована на цій сторінці. Модель на Kaggle правильно називала трек у ${pct(NUMS.vote)} випадків на ${NUMS.pack ? 'інших секундах цього польоту' : 'записах, яких не бачила'}. Коли до записів додали шум, лише в ${pct(NUMS.noise)}.`,
  truth: 'Моделі не бачили цей запис під час навчання, тож перевірка на ньому чесна.',
  // with stage 5's verdicts for this record (VERDICT)
  votesIntro: 'Класифікатор дивиться на вирізку кожної рамки треку і називає модель дрона. Окрема рамка часто помиляється, тому відповідає не рамка, а весь трек: перемагає більшість голосів. Голоси тут справжні: їх дала модель із замороженими вагами, саме для цього запису.',
  votesHint: 'Перші 24 кадри треку 1 і їхні справжні голоси.',
  voteNote: v => `${v.n} з ${v.total} рамок треку 1 голосують за ${v.model}, це ${pct(v.share)}. Один квадратик означає одну рамку.`,
  packHead: () => `Для порівняння, прогін на Kaggle: ${COPY.scope}`,
  verdictDoubt: () => `Цю назву дала модель, а не опис запису. На ${NUMS.pack ? 'інших секундах цього польоту' : 'записах, яких вона не бачила'} модель правильно називала трек у ${pct(NUMS.vote)} випадків${NUMS.noise != null ? `, а коли до записів додали шум, лише в ${pct(NUMS.noise)}` : ''}.`,
  verdictTruth: model => model === SAMPLE.label
    ? `В описі запису стоїть <b>${SAMPLE.label}</b>: відповідь збігається. Моделі не бачили цей запис під час навчання, тож перевірка чесна.`
    : `В описі запису стоїть <b>${SAMPLE.label}</b>, а модель назвала ${model}: відповідь не збігається.`,
  verdictsHead: n => `Усі ${nOf(n, 'трек', 'треки', 'треків')} цього запису`,
} : null;
