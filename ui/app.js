/* rftrace walkthrough: the long-scroll page. Data and helpers come from chain.js. */
'use strict';

// ---------- opening: rail, ruler, tapes ----------
const heroFrames = $('#hero-frames');
const leader = $('#leader');
const statusEl = $('#status');
let REC = null;

function emptyHeroFrames() {
  heroFrames.querySelectorAll('.frame:not(.frame--leader)').forEach(f => f.remove());
  for (let i = 0; i < 22; i++) {
    const f = el('div', 'frame');
    f.append(el('span', 'frame__no', String(i + 1).padStart(2, '0')));
    heroFrames.append(f);
  }
  drawRuler();
}

function drawRuler() {
  const ruler = $('#hero-ruler'); ruler.textContent = '';
  const base = $('#hero-rail').getBoundingClientRect().left;
  heroFrames.querySelectorAll('.frame:not(.frame--leader)').forEach((f, i) => {
    const b = f.getBoundingClientRect();
    const n = i + 1, major = n === 1 || n % 5 === 0;
    const s = el('span', major ? '' : 'minor', major ? String(n).padStart(2, '0') : '');
    s.style.left = `${b.left - base + b.width / 2}px`;
    ruler.append(s);
  });
}

function buildTapes() {
  const list = $('#tapes'); list.textContent = '';
  STAGES.forEach((s, i) => {
    const li = el('li', 'tape');
    li.innerHTML = `<span class="tape__name">${i < 6 ? `${i + 1} ` : ''}${s.name}</span><span class="tape__what">${s.what}</span>`;
    list.append(li);
  });
}

function setTape(i, state) {
  const li = $('#tapes').children[i]; if (!li) return;
  li.classList.toggle('is-done', state === 'done');
  li.classList.toggle('is-active', state === 'active');
  if (state === 'done' && !li.querySelector('a')) {
    const a = el('a'); a.href = `#${STAGES[i].id}`; a.append(...li.childNodes); li.append(a);
  }
}

function say(text, kind = '') { statusEl.textContent = text; statusEl.dataset.kind = kind; }

// ---------- input ----------
const fileInput = $('#file');
const fmtSize = b => b > 1e9 ? `${num(b / 1e9, 1)} ГБ` : b > 1e6 ? `${num(b / 1e6, 1)} МБ` : `${num(b / 1e3, 0)} КБ`;

function acceptFile(file) {
  if (!file) return;
  const name = file.name.toLowerCase();
  if (!ACCEPT.some(ext => name.endsWith(ext))) {
    say(`Файл «${file.name}» не схожий на запис IQ. Потрібен ${ACCEPT.join(', ')}.`, 'error');
    return;
  }
  if (file.size === 0) { say(`Файл «${file.name}» порожній. Обери інший запис.`, 'error'); return; }
  run({ kind: 'file', name: file.name, size: file.size });
}

fileInput.addEventListener('change', () => { acceptFile(fileInput.files[0]); fileInput.value = ''; });
$('#sample').addEventListener('click', () => run({ kind: 'sample', name: `${SAMPLE.record_id}.npy`, size: 8e8 }));
['dragenter', 'dragover'].forEach(ev => leader.addEventListener(ev, e => { e.preventDefault(); if (!REC) leader.classList.add('is-over'); }));
['dragleave', 'drop'].forEach(ev => leader.addEventListener(ev, () => leader.classList.remove('is-over')));
leader.addEventListener('drop', e => { e.preventDefault(); if (!REC) acceptFile(e.dataTransfer.files[0]); });
addEventListener('dragover', e => e.preventDefault());
addEventListener('drop', e => e.preventDefault());

// ---------- the run: one orchestrated threading ----------
let running = false;
async function run(source) {
  if (running) return; running = true;
  $('#sample').disabled = true;
  leader.classList.add('is-loaded');
  $('#leader-title').textContent = source.kind === 'sample' ? 'Приклад з RFUAV' : 'Запис отримано';
  $('#leader-hint').textContent = `${source.name}, ${fmtSize(source.size)}`;
  say('Читаю запис і ріжу на кадри…');
  await wait(60);

  REC = buildRecording(source);

  const slots = [...heroFrames.querySelectorAll('.frame:not(.frame--leader)')];
  setTape(0, 'active');
  for (let i = 0; i < slots.length; i++) {
    const f = slots[i]; f.querySelector('canvas')?.remove();
    const cv = el('canvas'); cv.width = FW; cv.height = FH; cv.getContext('2d').drawImage(REC.frames[i], 0, 0);
    f.prepend(cv); f.classList.add('is-filling');
    if (i === 3) { setTape(0, 'done'); setTape(1, 'active'); }
    await wait(45);
  }
  for (let s = 1; s < 7; s++) {
    setTape(s, 'done'); if (s < 6) setTape(s + 1, 'active');
    say(['', 'Шукаю рамки в кожному кадрі…', 'Зшиваю рамки в треки…', 'Кадри голосують…', 'Вирізаю шматки сирого сигналу…', 'Складаю відповідь…', ''][s] || statusEl.textContent);
    await wait(260);
  }

  renderChain();
  $('#chain').hidden = false;
  $('#minirail').hidden = false;
  buildMinirail();
  onScroll();
  const extra = source.kind === 'file' ? ' Модель ще не підключено до сторінки, тому далі показано синтетичний приклад, а не твій файл.' : '';
  say(`Готово: ${N} кадри, ${REC.dets.length} рамок, 2 треки. Прокрути вниз, щоб пройти весь шлях.${extra}`);
  running = false;
}

$('#again').addEventListener('click', () => {
  REC = null;
  $('#chain').hidden = true; $('#minirail').hidden = true; $('#minirail').classList.remove('is-shown');
  leader.classList.remove('is-loaded');
  $('#leader-title').textContent = 'Кинь запис сюди';
  $('#leader-hint').textContent = ACCEPT.slice(0, 4).join(', ');
  $('#sample').disabled = false;
  buildTapes(); emptyHeroFrames(); say('');
  scrollTo({ top: 0, behavior: REDUCED ? 'auto' : 'smooth' });
  $('#file').focus({ preventScroll: true });
});

// ---------- sections ----------
function frameEl(i, { cls = '', label = true, tag = 'div' } = {}) {
  const f = el(tag, `frame ${cls}`.trim());
  const cv = el('canvas'); cv.width = FW; cv.height = FH; cv.getContext('2d').drawImage(REC.frames[i], 0, 0);
  f.append(cv);
  if (label) f.append(el('span', 'frame__no', String(i + 1).padStart(3, '0')));
  return f;
}

function dl(target, rows) {
  const d = $(target); d.textContent = '';
  for (const [k, v] of rows) { d.append(el('dt', '', k), el('dd', '', v)); }
}

function renderChain() {
  const m = REC.meta, [T1, T2] = REC.tracks;
  // 1 read
  dl('#facts-read', [
    ['Тривалість', `${num(m.duration, 1)} с`],
    ['Пар чисел за секунду', '100 млн'],
    ['Смуга', `${num(F_MIN / 1e9, 2)}–${num(F_MAX / 1e9, 2)} ГГц`],
    ['Сигнал над шумом', `${m.snr_db} дБ`],
    ['Розмір файлу', '≈ 800 МБ'],
  ]);
  // 2 frames
  dl('#facts-frames', [
    ['Довжина кадру', `${FRAME_MS} мс`],
    ['Перекриття сусідніх', '2 мс'],
    ['Кадрів у записі', String(N)],
  ]);
  const strip = $('#strip-frames'); strip.textContent = '';
  for (let i = 20; i < 28; i++) strip.append(frameEl(i));
  // 3 boxes
  dl('#facts-boxes', [
    ['Рамок усього', String(REC.dets.length)],
    ['Певних, від 0,5', String(REC.dets.filter(d => d.confidence >= .5).length)],
    ['Слабких', String(REC.dets.filter(d => d.confidence < .5).length)],
  ]);
  const pick = $('#pick-frames'); pick.textContent = '';
  for (let i = 60; i < 84; i++) {
    const n = REC.dets.filter(d => d.frame_idx === i).length;
    const f = frameEl(i, { tag: 'button' });
    f.type = 'button'; f.setAttribute('role', 'option'); f.dataset.i = i;
    f.setAttribute('aria-label', `Кадр ${i + 1}, рамок: ${n}`);
    f.append(el('span', 'frame__count', String(n)));
    f.addEventListener('click', () => selectFrame(i));
    pick.append(f);
  }
  pick.onkeydown = e => {
    if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
    e.preventDefault();
    const cur = +(pick.querySelector('[aria-selected="true"]')?.dataset.i ?? 68);
    const next = clamp(cur + (e.key === 'ArrowRight' ? 1 : -1), 60, 83);
    selectFrame(next); pick.querySelector(`[data-i="${next}"]`).focus();
  };
  // 4 tracks
  dl('#facts-tracks', [
    ['Трек 1', `${T1.n_frames} кадр, ${T1.gaps} пропуски`],
    ['Трек 2', `${T2.n_frames} кадрів`],
    ['Обрізки', `${REC.trims.length} рамок`],
  ]);
  const tf = $('#track-frames'); tf.textContent = '';
  for (let i = 65; i < 75; i++) {
    const f = frameEl(i, { label: false });
    for (const d of REC.dets.filter(d => d.frame_idx === i)) {
      const b = el('i', `mini-box ${d.kind === 't2' ? 'mini-box--t2' : d.kind === 'trim' ? 'mini-box--trim' : ''}`);
      Object.assign(b.style, { left: `${d.x / FW * 100}%`, top: `${d.y / FH * 100}%`, width: `${d.w / FW * 100}%`, height: `${d.h / FH * 100}%` });
      b.dataset.kind = d.kind; f.append(b);
    }
    tf.append(f);
  }
  renderBin();
  // 5 votes
  const vf = $('#vote-frames'); vf.textContent = '';
  const winner = tally(T1.votes)[0][0];
  T1.votes.slice(0, 24).forEach(v => {
    const f = frameEl(v.frame_idx, { label: false });
    f.title = `Кадр ${v.frame_idx + 1}: ${v.type_pred}`;
    f.setAttribute('aria-label', f.title);
    f.append(el('i', `vote-tape ${v.type_pred === winner ? 'vote-tape--win' : ''}`));
    vf.append(f);
  });
  document.querySelectorAll('.seg button').forEach(b => { b.onclick = () => setMethod(b.dataset.method); });
  setMethod('vote');
  // 6 fingerprint
  renderPins();
  // answer
  renderAnswer();

  requestAnimationFrame(() => { drawAll(); selectFrame(68); });
}

function setMethod(method) {
  document.querySelectorAll('.seg button').forEach(b => b.setAttribute('aria-checked', String(b.dataset.method === method)));
  const box = $('#tally'); box.textContent = '';
  const T1 = REC.tracks[0];
  if (method === 'vote') {
    const rows = tally(T1.votes), total = T1.votes.length;
    rows.forEach(([name, n], k) => {
      const row = el('div', `tally__row ${k === 0 ? 'tally__row--win' : ''}`);
      const cells = el('div', 'tally__cells'); cells.setAttribute('aria-hidden', 'true');
      for (let c = 0; c < n; c++) { const i = el('i'); i.style.animationDelay = REDUCED ? '0ms' : `${c * 12}ms`; cells.append(i); }
      row.append(el('span', 'tally__name', name), cells, el('span', 'tally__n', `${n}`));
      row.setAttribute('aria-label', `${name}: ${n} голосів з ${total}`);
      box.append(row);
    });
    const [w, wn] = rows[0];
    box.append(el('p', 'tally__note', `${wn} з ${total} кадрів голосують за ${w}. Це ${pct(wn / total)}: менше половини, але більше, ніж за будь-яку іншу модель. Один квадратик означає один кадр.`));
  } else {
    const rows = Object.entries(REC.lstm).filter(([, p]) => p >= .03);
    rows.forEach(([name, p], k) => {
      const row = el('div', `tally__row ${k === 0 ? 'tally__row--win' : ''}`);
      const bar = el('div', 'tally__bar'); bar.style.width = '0%';
      const wrap = el('div'); wrap.append(bar); wrap.setAttribute('aria-hidden', 'true');
      row.append(el('span', 'tally__name', name), wrap, el('span', 'tally__n', pct(p)));
      row.setAttribute('aria-label', `${name}: ${pct(p)}`);
      box.append(row);
      requestAnimationFrame(() => requestAnimationFrame(() => { bar.style.width = `${p * 100}%`; }));
    });
    box.append(el('p', 'tally__note', `LSTM читає всі ${T1.n_frames} кадри треку по порядку й видає одну ймовірність на весь трек. Тут вона впевненіша за голосування, бо бачить, як сигнал змінюється від кадру до кадру.`));
  }
}

function renderBin() {
  const bin = $('#bin'); bin.textContent = '';
  const shown = REC.trims.slice(0, 8);
  shown.forEach((d, k) => {
    const t = el('div', 'trim'); t.style.animationDelay = `${k * 70}ms`;
    const cv = el('canvas'); cv.width = 72; cv.height = 72;
    const cx = d.x + d.w / 2, cy = d.y + d.h / 2, s = 14;
    cv.getContext('2d').drawImage(REC.frames[d.frame_idx], clamp(cx - s / 2, 0, FW - s), clamp(cy - s / 2, 0, FH - s), s, s, 0, 0, 72, 72);
    t.append(cv, el('span', '', `кадр ${d.frame_idx + 1}`));
    t.setAttribute('aria-label', `Обрізок з кадру ${d.frame_idx + 1}, впевненість ${num(d.confidence, 2)}`);
    bin.append(t);
  });
  if (REC.trims.length > shown.length) bin.append(el('span', 'bin__more', `і ще ${REC.trims.length - shown.length}`));
}

function renderTimeline() {
  const svg = $('#timeline'), [T1, T2] = REC.tracks;
  const W = Math.max(320, svg.clientWidth || 1000), step = W < 600 ? 200 : 100;
  const X = ms => 64 + ms / 1000 * (W - 80);
  const gap0 = GAP[0] * STEP_MS, gap1 = GAP.at(-1) * STEP_MS + FRAME_MS;
  const ink = css('--punched'), org = css('--orange'), edge = css('--edge'), grease = css('--grease');
  let s = `<g font-family="Fira XC, sans-serif" font-size="13" fill="${edge}">`;
  for (let ms = 0; ms <= 1000; ms += step) s += `<line x1="${X(ms)}" x2="${X(ms)}" y1="84" y2="90" stroke="${edge}"/><text x="${X(ms)}" y="104" text-anchor="middle">${ms === 1000 ? '1 с' : ms}</text>`;
  s += `<text x="0" y="22" fill="${ink}" font-weight="600" font-size="14">Трек 1</text><rect x="${X(0)}" y="10" width="${X(gap0) - X(0)}" height="16" fill="${org}"/><rect x="${X(gap1)}" y="10" width="${X(T1.t_end) - X(gap1)}" height="16" fill="${org}"/>`;
  s += `<text x="${(X(gap0) + X(gap1)) / 2}" y="42" text-anchor="middle" font-size="12">пропуск</text>`;
  s += `<text x="0" y="56" fill="${ink}" font-weight="600" font-size="14">Трек 2</text><rect x="${X(T2.t_start)}" y="44" width="${X(T2.t_end) - X(T2.t_start)}" height="16" fill="${ink}"/>`;
  s += `<text x="0" y="80">Обрізки</text>`;
  for (const d of REC.trims) s += `<line x1="${X(d.frame_idx * STEP_MS + 5)}" x2="${X(d.frame_idx * STEP_MS + 5)}" y1="68" y2="80" stroke="${grease}" stroke-width="2"/>`;
  svg.setAttribute('viewBox', `0 0 ${W} 108`); svg.innerHTML = s + '</g>';
}

function renderPins() {
  const pins = $('#pins'); pins.textContent = '';
  const T1 = REC.tracks[0];
  [0, 15, 30, 45, 60, 75, 90, 105].forEach((k, n) => {
    const d = T1.detections[k];
    const p = el('div', 'pin'); p.style.animationDelay = `${n * 80}ms`;
    p.append(el('canvas'), el('span', '', `кадр ${d.frame_idx + 1}, ${num(T1.detections[k].f_low / 1e9 + 0.0095, 3)} ГГц`));
    p.dataset.seed = String(1000 + d.frame_idx);
    pins.append(p);
  });
}

function renderAnswer() {
  const [T1, T2] = REC.tracks;
  const rows = tally(T1.votes), [w, wn] = rows[0], [r2, r2n] = rows[1];
  $('#answer-model').textContent = w;
  dl('#facts-answer', [
    ['Голоси кадрів', `${wn} з ${T1.votes.length}, ${pct(wn / T1.votes.length)}`],
    ['LSTM', pct(REC.lstm[w])],
    ['Друге місце', `${r2}, ${r2n} голоси`],
    ['Відбиток, крок 6', 'ще не навчено'],
  ]);
  $('#answer-doubt').textContent = 'За переможця менше половини кадрів. На тестових записах із шумом поточна версія вгадує модель приблизно для третини треків (32%). Тож це обґрунтована підказка, а не вирок.';
  const t2 = tally(T2.votes)[0];
  $('#answer-other').textContent = `Трек 2 живе лише ${T2.n_frames} кадрів (${T2.t_start}–${T2.t_end} мс) на частоті ${num(2.412, 3)} ГГц. Голоси: ${t2[0]}, ${t2[1]} з ${T2.n_frames}. Доказів замало, щоб щось стверджувати.`;
  const truth = $('#answer-truth');
  truth.hidden = REC.source.kind !== 'sample';
  truth.innerHTML = `У розмітці цього прикладу записано <b>${REC.meta.label}</b>, тож відповідь для треку 1 збігається.`;
}

// ---------- drawing (resolution dependent) ----------
function drawAll() { drawEnvelope(); drawIQ(); drawWaterfall(); drawTrackTapes(); drawPins(); renderTimeline(); }

function drawEnvelope() {
  const { ctx, w, h, dpr } = fitCanvas($('#cv-envelope'));
  ctx.fillStyle = '#0e0c0a'; ctx.fillRect(0, 0, w, h);
  const r = rng(7), mid = h / 2, bins = Math.floor(w / dpr / 1.5);
  ctx.fillStyle = css('--grease');
  for (let b = 0; b < bins; b++) {
    const t = (b + .5) / bins * 1000;
    let a = .05 + r() * .05;
    if (video.on(t) || r() < .45) a += (video.fade(t) ? .05 : .52) * (.8 + r() * .25);
    if (t >= 560 && t <= 602 && r() < .6) a += .3;
    if (rc.on(t) && r() < .5) a += .1;
    const y = clamp(a, 0, .98) * (h / 2 - 4 * dpr);
    ctx.fillRect(b / bins * w, mid - y, Math.max(1, 1.5 * dpr - .5), y * 2);
  }
  ctx.fillStyle = css('--orange');
  const g0 = GAP[0] * STEP_MS / 1000 * w, g1 = (GAP.at(-1) * STEP_MS + FRAME_MS) / 1000 * w;
  ctx.fillRect(g0, h - 3 * dpr, g1 - g0, 3 * dpr);
}

function drawIQ() {
  const { ctx, w, h, dpr } = fitCanvas($('#cv-iq'));
  ctx.fillStyle = '#0e0c0a'; ctx.fillRect(0, 0, w, h);
  const r = rng(11), tones = Array.from({ length: 7 }, () => [r() * .22 + .02, r() * 6.28, .3 + r() * .7]);
  const n = 400, mid = h / 2, amp = h * .2;
  const draw = (phase, color) => {
    ctx.beginPath(); ctx.strokeStyle = color; ctx.lineWidth = 1.4 * dpr;
    for (let s = 0; s < n; s++) {
      let v = 0; for (const [f, p, a] of tones) v += a * Math.cos(s * f + p + phase);
      v = v / 2.2 + gauss(r) * .12;
      const x = s / (n - 1) * w, y = mid - v * amp;
      s ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    ctx.stroke();
  };
  draw(0, css('--punched')); draw(-Math.PI / 2, css('--orange'));
}

function drawWaterfall() {
  const cv = $('#cv-waterfall'); const { ctx, w, h } = fitCanvas(cv);
  ctx.imageSmoothingEnabled = true;
  const sw = FW * STEP_MS / FRAME_MS, dw = w / N;
  for (let i = 0; i < N; i++) ctx.drawImage(REC.frames[i], 0, 0, sw, FH, i * dw, 0, dw + .5, h);
  const win = $('#cut-window');
  win.style.left = `${20 / N * 100}%`; win.style.width = `${8 / N * 100}%`;
}

function drawTrackTapes() {
  const svg = $('#track-tapes'), rail = svg.parentElement, base = rail.getBoundingClientRect();
  const frames = [...$('#track-frames').children];
  const pts = { t1: [], t2: [] };
  frames.forEach(f => f.querySelectorAll('.mini-box').forEach(b => {
    if (b.dataset.kind === 'trim') return;
    const r = b.getBoundingClientRect();
    pts[b.dataset.kind].push([r.left - base.left + r.width / 2, r.top - base.top + r.height / 2]);
  }));
  const line = (p, color, width) => p.length > 1 ? `<polyline points="${p.map(q => q.join(',')).join(' ')}" fill="none" stroke="${color}" stroke-width="${width}" stroke-linecap="round" stroke-linejoin="round"/>` : '';
  const ink = css('--ink'), org = css('--orange'), white = css('--punched');
  svg.setAttribute('viewBox', `0 0 ${base.width} ${base.height}`);
  svg.innerHTML = line(pts.t1, ink, 9) + line(pts.t1, org, 5) + line(pts.t2, ink, 8) + line(pts.t2, white, 4);
}

function drawPins() {
  document.querySelectorAll('.pin').forEach(p => {
    const { ctx, w, h, dpr } = fitCanvas(p.querySelector('canvas'));
    ctx.fillStyle = '#0e0c0a'; ctx.fillRect(0, 0, w, h);
    const r = rng(+p.dataset.seed), mid = h / 2, n = 120;
    ctx.beginPath(); ctx.strokeStyle = css('--orange'); ctx.lineWidth = 1.2 * dpr;
    for (let s = 0; s < n; s++) {
      const env = Math.sin(Math.PI * s / (n - 1));
      const v = (Math.cos(s * .5 + r() * .6) * .6 + gauss(r) * .35) * env;
      const x = s / (n - 1) * w, y = mid - v * h * .38;
      s ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    ctx.stroke();
  });
}

function selectFrame(i) {
  const pick = $('#pick-frames');
  pick.querySelectorAll('.frame').forEach(f => { const on = +f.dataset.i === i; f.setAttribute('aria-selected', String(on)); f.tabIndex = on ? 0 : -1; });
  const { ctx, w, h } = fitCanvas($('#cv-loupe'));
  ctx.imageSmoothingEnabled = false; ctx.drawImage(REC.frames[i], 0, 0, w, h);
  $('#loupe-no').textContent = `Кадр ${i + 1}`;
  const layer = $('#loupe-boxes'); layer.textContent = '';
  for (const d of REC.dets.filter(d => d.frame_idx === i)) {
    const b = el('div', `box ${d.confidence < .5 ? 'box--weak' : ''} ${d.y < 12 ? 'box--low' : ''}`);
    Object.assign(b.style, { left: `${d.x / FW * 100}%`, top: `${d.y / FH * 100}%`, width: `${d.w / FW * 100}%`, height: `${d.h / FH * 100}%` });
    b.append(el('span', 'box__conf', num(d.confidence, 2)));
    layer.append(b);
  }
}

// ---------- sticky mini rail: the strip pans with scroll, snapping per frame ----------
const miniTrack = $('#minitrack');
const MINI_W = 38, MINI_GAP = 3;

function buildMinirail() {
  miniTrack.textContent = '';
  REC.frames.forEach(fr => { const cv = el('canvas'); cv.width = 64; cv.height = 48; cv.getContext('2d').drawImage(fr, 0, 0, 64, 48); miniTrack.append(cv); });
  const ol = $('#ministages'); ol.textContent = '';
  STAGES.forEach((s, i) => {
    const li = el('li'); const a = el('a'); a.href = `#${s.id}`;
    a.textContent = i < 6 ? String(i + 1) : 'В';
    a.setAttribute('aria-label', `${i < 6 ? `Крок ${i + 1}: ` : ''}${s.name}`);
    li.append(a); ol.append(li);
  });
}

let ticking = false;
function onScroll() {
  if (ticking || !REC || $('#chain').hidden) return;
  ticking = true;
  requestAnimationFrame(() => {
    ticking = false;
    const chain = $('#chain').getBoundingClientRect(), vh = innerHeight;
    $('#minirail').classList.toggle('is-shown', $('#hero-rail').getBoundingClientRect().bottom < 0);
    const p = clamp((vh * .35 - chain.top) / (chain.height - vh * .5), 0, 1);
    const idx = Math.round(p * (N - 1));
    const strip = $('.minirail__strip'), flagX = strip.clientWidth * .3;
    const cw = miniTrack.firstElementChild?.getBoundingClientRect().width || MINI_W;
    miniTrack.style.transform = `translateX(${Math.round(flagX - (idx * (cw + MINI_GAP) + cw / 2))}px)`;
    $('#miniflag').style.left = `${flagX}px`;
    // which stage is under the reading line
    let cur = 0;
    STAGES.forEach((s, i) => { if (document.getElementById(s.id).getBoundingClientRect().top < vh * .45) cur = i; });
    $('#miniflag-label').textContent = `${STAGES[cur].name}, кадр ${idx + 1}`;
    document.querySelectorAll('#ministages a').forEach((a, i) => { if (i === cur) a.setAttribute('aria-current', 'step'); else a.removeAttribute('aria-current'); });
  });
}
addEventListener('scroll', onScroll, { passive: true });

let resizeT;
addEventListener('resize', () => {
  clearTimeout(resizeT);
  resizeT = setTimeout(() => {
    drawRuler();
    if (REC && !$('#chain').hidden) { drawAll(); const s = $('#pick-frames [aria-selected="true"]'); if (s) selectFrame(+s.dataset.i); onScroll(); }
  }, 120);
});

// ---------- boot ----------
buildTapes();
emptyHeroFrames();
document.fonts?.ready.then(drawRuler);
