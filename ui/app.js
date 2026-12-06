/* rftrace walkthrough: the long-scroll page. Data and helpers come from chain.js; the recording
   is real when ui/data/demo.js exists (scripts/ui_demo.py), else synthetic. */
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

  await READY;
  REC = recording(source);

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
  const extra = source.kind === 'file' ? ` Ланцюжок ще не підключено до сторінки, тому далі показано ${REAL ? `запис ${SAMPLE.record_id} з RFUAV` : 'синтетичний приклад'}, а не твій файл.` : '';
  say(`Готово: ${nOf(N, 'кадр', 'кадри', 'кадрів')}, ${nOf(REC.dets.length, 'рамка', 'рамки', 'рамок')}, ${nOf(REC.tracks.length, 'трек', 'треки', 'треків')}. Прокрути вниз, щоб пройти весь шлях.${extra}`);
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
    ['Сигнал над шумом', `${num(m.snr_db)} дБ`],
    ['Розмір файлу', '≈ 800 МБ'],
  ]);
  // 2 frames
  dl('#facts-frames', [
    ['Довжина кадру', `${num(FRAME_MS)} мс`],
    ['Перекриття сусідніх', `${num(FRAME_MS - STEP_MS)} мс`],
    ['Кадрів у записі', String(N)],
  ]);
  const strip = $('#strip-frames'); strip.textContent = '';
  for (let i = 20; i < 28; i++) strip.append(frameEl(i));
  // 3 boxes
  const perFrame = new Array(N).fill(0); REC.dets.forEach(d => perFrame[d.frame_idx]++);
  dl('#facts-boxes', REAL ? [
    ['Рамок усього', num(REC.dets.length)],
    ['На кадр', `від ${Math.min(...perFrame)} до ${Math.max(...perFrame)}`],
    ['YOLO знаходить', pct(NUMS.recall)],
  ] : [
    ['Рамок усього', String(REC.dets.length)],
    ['Певних, від 0,5', String(REC.dets.filter(d => d.confidence >= .5).length)],
    ['Слабких', String(REC.dets.filter(d => d.confidence < .5).length)],
  ]);
  const pick = $('#pick-frames'); pick.textContent = '';
  const p0 = PICK0(), sel = REC.loupe + 8;
  for (let i = p0; i < p0 + 24; i++) {
    const n = REC.dets.filter(d => d.frame_idx === i).length;
    const f = frameEl(i, { tag: 'button' });
    f.type = 'button'; f.setAttribute('role', 'option'); f.dataset.i = i;
    f.setAttribute('aria-label', `Кадр ${i + 1}, ${nOf(n, 'рамка', 'рамки', 'рамок')}`);
    f.append(el('span', 'frame__count', String(n)));
    f.addEventListener('click', () => selectFrame(i));
    pick.append(f);
  }
  pick.onkeydown = e => {
    if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
    e.preventDefault();
    const cur = +(pick.querySelector('[aria-selected="true"]')?.dataset.i ?? sel);
    const next = clamp(cur + (e.key === 'ArrowRight' ? 1 : -1), p0, p0 + 23);
    selectFrame(next); pick.querySelector(`[data-i="${next}"]`).focus();
  };
  // 4 tracks
  if (REAL) $('#s-tracks .window p').textContent = COPY.tracks(REC);
  dl('#facts-tracks', [
    ['Треків', String(REC.tracks.length)],
    ['Трек 1', `${nOf(T1.n_frames, 'кадр', 'кадри', 'кадрів')}, ${REC.gap.length ? nOf(REC.gap.length, 'пропуск', 'пропуски', 'пропусків') : 'без пропусків'}`],
    ['Трек 2', nOf(T2.n_frames, 'кадр', 'кадри', 'кадрів')],
    ['Обрізки', nOf(REC.trims.length, 'рамка', 'рамки', 'рамок')],
  ]);
  const tf = $('#track-frames'); tf.textContent = '';
  for (let i = REC.win; i < REC.win + 10; i++) {
    const f = frameEl(i, { label: false });
    for (const d of REC.dets.filter(d => d.frame_idx === i)) {
      const b = el('i', `mini-box ${d.kind === 't1' ? '' : `mini-box--${d.kind}`}`);
      Object.assign(b.style, { left: `${d.x / FW * 100}%`, top: `${d.y / FH * 100}%`, width: `${d.w / FW * 100}%`, height: `${d.h / FH * 100}%` });
      b.dataset.kind = d.kind; f.append(b);
    }
    tf.append(f);
  }
  renderBin();
  // 5 votes
  const vf = $('#vote-frames'); vf.textContent = '';
  if (REAL) {
    const winner = VERDICT ? verdictOf(T1).model : null;
    [...new Set(T1.detections.map(d => d.frame_idx))].slice(0, 24).forEach(i => {
      const f = frameEl(i, { label: false });
      if (VERDICT) { // the tape shows the frame's majority; a frame holds several boxes of track 1
        const vs = T1.votes.filter(v => v.frame_idx === i), top = tally(vs)[0]?.[0];
        f.title = `Кадр ${i + 1}: ${nOf(vs.length, 'голос', 'голоси', 'голосів')}, більшість за ${top}`;
        f.setAttribute('aria-label', f.title);
        f.append(el('i', `vote-tape ${top === winner ? 'vote-tape--win' : ''}`));
      }
      vf.append(f);
    });
    if (VERDICT) setMethod('vote');
    renderPackNumbers();
    renderPins(); renderAnswer();
    requestAnimationFrame(() => { drawAll(); selectFrame(sel); });
    return;
  }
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

  requestAnimationFrame(() => { drawAll(); selectFrame(sel); });
}

// The first of the 24 frames the reader can pick: twelve before the window of step 4.
const PICK0 = () => clamp(REC.win - 12, 0, N - 24);

// The journal numbers; with verdicts they go under the record's own tally, as context.
function renderPackNumbers() {
  const box = $('#tally');
  if (!VERDICT) box.textContent = '';
  box.append(el('p', 'tally__head', VERDICT ? COPY.packHead() : `Прогін на Kaggle: ${COPY.scope}`));
  [['Один кадр', NUMS.frame, false], ['Голос треку', NUMS.vote, true]].forEach(([name, p, win]) => {
    if (p == null) return;
    const row = el('div', `tally__row ${win ? 'tally__row--win' : ''}`);
    const bar = el('div', 'tally__bar'); bar.style.width = '0%';
    const wrap = el('div'); wrap.append(bar); wrap.setAttribute('aria-hidden', 'true');
    row.append(el('span', 'tally__name', name), wrap, el('span', 'tally__n', pct(p)));
    row.setAttribute('aria-label', `${name}: ${pct(p)}`);
    box.append(row);
    requestAnimationFrame(() => requestAnimationFrame(() => { bar.style.width = `${p * 100}%`; }));
  });
  if (!VERDICT) box.append(el('p', 'tally__note', COPY.note()));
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
    if (REAL) { box.append(el('p', 'tally__note', COPY.voteNote(verdictOf(T1)))); return; }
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
    const cx = d.x + d.w / 2, cy = d.y + d.h / 2, s = Math.round(FW * 14 / 160);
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
  const hasGap = REC.gap.length > 0;
  const gap0 = hasGap ? REC.gap[0] * STEP_MS : T1.t_end, gap1 = hasGap ? REC.gap.at(-1) * STEP_MS + FRAME_MS : T1.t_end;
  const ink = css('--punched'), org = css('--orange'), edge = css('--edge'), grease = css('--grease');
  const bar = (a, b, y, fill) => `<rect x="${X(a)}" y="${y}" width="${Math.max(4, X(b) - X(a))}" height="16" fill="${fill}"/>`;
  let s = `<g font-family="Fira XC, sans-serif" font-size="13" fill="${edge}">`;
  for (let ms = 0; ms <= 1000; ms += step) s += `<line x1="${X(ms)}" x2="${X(ms)}" y1="84" y2="90" stroke="${edge}"/><text x="${X(ms)}" y="104" text-anchor="middle">${ms === 1000 ? '1 с' : ms}</text>`;
  s += `<text x="0" y="22" fill="${ink}" font-weight="600" font-size="14">Трек 1</text>${bar(T1.t_start, gap0, 10, org)}${hasGap ? bar(gap1, T1.t_end, 10, org) : ''}`;
  if (hasGap) s += `<text x="${(X(gap0) + X(gap1)) / 2}" y="42" text-anchor="middle" font-size="12">пропуск</text>`;
  s += `<text x="0" y="56" fill="${ink}" font-weight="600" font-size="14">Трек 2</text>${bar(T2.t_start, T2.t_end, 44, ink)}`;
  s += `<text x="0" y="80">Обрізки</text>`;
  for (const d of REC.trims) s += `<line x1="${X(d.frame_idx * STEP_MS + 5)}" x2="${X(d.frame_idx * STEP_MS + 5)}" y1="68" y2="80" stroke="${grease}" stroke-width="2"/>`;
  svg.setAttribute('viewBox', `0 0 ${W} 108`); svg.innerHTML = s + '</g>';
}

function renderPins() {
  const pins = $('#pins'); pins.textContent = '';
  const T1 = REC.tracks[0];
  const list = REAL ? REC.pins : [0, 15, 30, 45, 60, 75, 90, 105].map(k => ({ frame_idx: T1.detections[k].frame_idx, f_mid: T1.detections[k].f_low + 9.5e6 }));
  list.forEach((d, n) => {
    const p = el('div', 'pin'); p.style.animationDelay = `${n * 80}ms`;
    p.append(el('canvas'), el('span', '', `кадр ${d.frame_idx + 1}, ${num(d.f_mid / 1e9, 3)} ГГц`));
    p.dataset.seed = String(1000 + d.frame_idx);
    p.dataset.n = String(n);
    pins.append(p);
  });
}

function renderAnswer() {
  const [T1, T2] = REC.tracks;
  if (VERDICT) {
    const v = verdictOf(T1), o = othersAgree(REC);
    $('#answer-model').textContent = v.model;
    dl('#facts-answer', [
      ['Голоси рамок', `${v.n} з ${v.total}, ${pct(v.share)}`],
      ...(o.total ? [['Інші треки', `${o.agree} з ${o.total} теж за ${o.model}`]] : []),
      ['Голос треку, Kaggle', `${pct(NUMS.vote)} треків названо правильно`],
      ['Відбиток, крок 6', 'ще не навчено'],
    ]);
    $('#answer-doubt').textContent = COPY.verdictDoubt();
    $('#answer-other').innerHTML = `<p class="verdicts__head">${COPY.verdictsHead(REC.tracks.length)}</p><ol class="verdicts">${verdictItems(REC)}</ol>`;
    const truth = $('#answer-truth'); truth.hidden = false;
    truth.innerHTML = COPY.verdictTruth(v.model);
    return;
  }
  if (REAL) {
    $('#h-answer').textContent = COPY.answerTitle;
    $('#answer-model').textContent = SAMPLE.label;
    dl('#facts-answer', [
      ['Голос треку, Kaggle', `${pct(NUMS.vote)} треків названо правильно`],
      ['Окремий кадр', pct(NUMS.frame)],
      ['Відбиток, крок 6', 'ще не навчено'],
    ]);
    $('#answer-doubt').textContent = COPY.doubt();
    $('#answer-other').textContent = T2 ? `Трек 2 з'являється на ${num(T2.t_start)}-й мс і живе лише ${nOf(T2.n_frames, 'кадр', 'кадри', 'кадрів')}, на частоті ${num((T2.f_low + T2.f_high) / 2e9, 3)} ГГц, біля краю смуги. Доказів замало, щоб щось стверджувати.` : '';
    const truth = $('#answer-truth'); truth.hidden = false;
    truth.textContent = COPY.truth;
    return;
  }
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
  if (REC.env) {
    const n = REC.env.length, bw = Math.max(1, w / n - .6 * dpr);
    REC.env.forEach((v, b) => { const y = v * .98 * (h / 2 - 4 * dpr); ctx.fillRect(b / n * w, mid - y, bw, y * 2); });
  }
  for (let b = 0; b < (REC.env ? 0 : bins); b++) {
    const t = (b + .5) / bins * 1000;
    let a = .05 + r() * .05;
    if (video.on(t) || r() < .45) a += (video.fade(t) ? .05 : .52) * (.8 + r() * .25);
    if (t >= 560 && t <= 602 && r() < .6) a += .3;
    if (rc.on(t) && r() < .5) a += .1;
    const y = clamp(a, 0, .98) * (h / 2 - 4 * dpr);
    ctx.fillRect(b / bins * w, mid - y, Math.max(1, 1.5 * dpr - .5), y * 2);
  }
  if (!REC.gap.length) return;
  ctx.fillStyle = css('--orange');
  const g0 = REC.gap[0] * STEP_MS / 1000 * w, g1 = (REC.gap.at(-1) * STEP_MS + FRAME_MS) / 1000 * w;
  ctx.fillRect(g0, h - 3 * dpr, g1 - g0, 3 * dpr);
}

function drawIQ() {
  const { ctx, w, h, dpr } = fitCanvas($('#cv-iq'));
  ctx.fillStyle = '#0e0c0a'; ctx.fillRect(0, 0, w, h);
  if (REC.iq) { drawWave(ctx, w, h, dpr, REC.iq[0], css('--punched'), .42); drawWave(ctx, w, h, dpr, REC.iq[1], css('--orange'), .42); return; }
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
  win.style.left = `${20 / N * 100}%`; win.style.width = `${8 / N * 100}%`;  // the eight frames of #strip-frames
}

function drawTrackTapes() {
  const svg = $('#track-tapes'), rail = svg.parentElement, base = rail.getBoundingClientRect();
  const pts = tapePoints($('#track-frames'), base);
  const line = (p, color, width) => p.length > 1 ? `<polyline points="${p.map(q => q.join(',')).join(' ')}" fill="none" stroke="${color}" stroke-width="${width}" stroke-linecap="round" stroke-linejoin="round"/>` : '';
  const ink = css('--ink'), org = css('--orange'), white = css('--punched');
  svg.setAttribute('viewBox', `0 0 ${base.width} ${base.height}`);
  svg.innerHTML = line(pts.t1, ink, 9) + line(pts.t1, org, 5) + line(pts.t2, ink, 8) + line(pts.t2, white, 4);
}

function drawPins() {
  document.querySelectorAll('.pin').forEach(p => {
    const { ctx, w, h, dpr } = fitCanvas(p.querySelector('canvas'));
    ctx.fillStyle = '#0e0c0a'; ctx.fillRect(0, 0, w, h);
    if (REAL) { drawWave(ctx, w, h, dpr, REC.pins[+p.dataset.n].iq[0], css('--orange'), .42); return; }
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
    const b = el('div', `box ${d.confidence < .5 ? 'box--weak' : ''} ${d.y < FH * .1 ? 'box--low' : ''}`);
    Object.assign(b.style, { left: `${d.x / FW * 100}%`, top: `${d.y / FH * 100}%`, width: `${d.w / FW * 100}%`, height: `${d.h / FH * 100}%` });
    if (!REAL) b.append(el('span', 'box__conf', num(d.confidence, 2)));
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

// ---------- static copy for the real record ----------
function realCopy() {
  if (!REAL) return;
  $('.lede').textContent = `Справжній запис радіоефіру з відкритого набору RFUAV: секунда польоту дрона. rftrace ріже його на кадри, знаходить у кадрах сигнал і простежує його крізь сотню кадрів. Кожен крок видно нижче.`;
  $('#s-read .window p').innerHTML += ' Це справжній запис з відкритого набору RFUAV.';
  const iq = `${num(DEMO.iq_us)} мкс`;
  $('#cv-iq').setAttribute('aria-label', `${iq} запису: числа I та Q`);
  $('#cv-iq').nextElementSibling.innerHTML = `${iq} крупно: <span class="key key--i"></span>I <span class="key key--q"></span>Q`;
  $('#s-frames .axes').innerHTML = `<span>час: кожен кадр ${num(FRAME_MS)} мс</span><span>частота: ${num(F_MIN / 1e9, 2)}–${num(F_MAX / 1e9, 2)} ГГц</span>`;
  $('#s-boxes .window p').textContent = COPY.boxes;
  $('#s-boxes .loupe__legend').innerHTML = `<span><i class="mark mark--sure"></i>${COPY.boxMark}</span>`;
  $('#s-votes .window p').textContent = VERDICT ? COPY.votesIntro : 'Класифікатор дивиться на вирізку кожної рамки треку і називає модель дрона. Один кадр часто помиляється, тому відповідає не кадр, а весь трек: перемагає більшість голосів. Ваг цієї моделі на ноутбуці ще немає, тож тут цифри її прогону на Kaggle.';
  $('#s-votes .seg').hidden = true;
  $('#s-votes .hint').textContent = VERDICT ? COPY.votesHint : 'Перші 24 кадри треку 1, справжні.';
  $('.bench-foot p').textContent = `Кадри, рамки й треки на цій сторінці справжні: запис ${SAMPLE.record_id} з RFUAV, етапи 1–4 прораховано на ноутбуці. ${VERDICT ? 'Голоси й відповідь кроків 5 і 7 дала модель із замороженими вагами, відсотки взято з журналу прогонів на Kaggle.' : 'Цифри кроків 5–7 взято з журналу прогонів на Kaggle.'}`;
}

// ---------- boot ----------
realCopy();
buildTapes();
emptyHeroFrames();
document.fonts?.ready.then(drawRuler);
