/* rftrace autoplay: the recording of chain.js (real when ui/data/demo.js exists), played as a film.
   One clock drives every wait and tween, so pause freezes the whole page at once.
   Each scene is a frame of film in the gate; changing scene advances the film. */
'use strict';

// ---------- scenes ----------
const SCENES = [
  { key: 'intro' },
  { key: 'read', name: 'Запис', dur: 8000,
    text: () => `Приймач записує ефір як потік пар чисел I та Q: сто мільйонів пар щосекунди. Ні звуку, ні картинки, лише числа.${REAL ? ' Це справжній запис з відкритого набору RFUAV.' : ''}`,
    facts: () => [['Тривалість', `${num(SAMPLE.duration, 1)} с`], ['Смуга', `${num(F_MIN / 1e9, 2)}–${num(F_MAX / 1e9, 2)} ГГц`], ['Сигнал над шумом', `${num(SAMPLE.snr_db)} дБ`]] },
  { key: 'frames', name: 'Кадри', dur: 9500,
    text: 'Секунду ріжемо на шматки по 10 мс і кожен перетворюємо на спектрограму. Час іде зліва направо, частота знизу вгору, а що світліше, то сильніший сигнал.',
    facts: () => [['Довжина кадру', `${num(FRAME_MS)} мс`], ['Перекриття сусідніх', `${num(FRAME_MS - STEP_MS)} мс`], ['Кадрів у записі', String(N)]] },
  { key: 'boxes', name: 'Рамки', dur: 9500,
    text: () => REAL
      ? COPY.boxes
      : 'Детектор YOLO переглядає кожен кадр і обводить усе, що схоже на передавач. Число біля рамки показує, наскільки він певен.',
    facts: () => REAL
      ? [['Рамок усього', num(REC.dets.length)], ['На кадр', `від ${num(perFrame().min)} до ${num(perFrame().max)}`], ['YOLO знаходить', pct(NUMS.recall)]]
      : [['Рамок усього', String(REC.dets.length)], ['Певних, від 0,5', String(REC.dets.filter(d => d.confidence >= .5).length)], ['Слабких', String(REC.dets.filter(d => d.confidence < .5).length)]] },
  { key: 'tracks', name: 'Треки', dur: 9500,
    text: () => REAL ? COPY.tracks(REC) : 'Трекер зшиває рамки на тій самій частоті з кадру в кадр. Так виходить трек: один передавач, простежений крізь час. Решта рамок іде в обрізки.',
    facts: () => { const [T1, T2] = REC.tracks; return [['Треків', String(REC.tracks.length)], ['Трек 1', `${nOf(T1.n_frames, 'кадр', 'кадри', 'кадрів')}, ${REC.gap.length ? nOf(REC.gap.length, 'пропуск', 'пропуски', 'пропусків') : 'без пропусків'}`], ['Трек 2', nOf(T2.n_frames, 'кадр', 'кадри', 'кадрів')], ['Обрізки', nOf(REC.trims.length, 'рамка', 'рамки', 'рамок')]]; } },
  { key: 'votes', name: 'Голоси', dur: 10500,
    text: () => VERDICT
      ? 'Класифікатор називає модель дрона для кожної рамки треку, а трек вирішує більшістю голосів. Голоси справжні: їх дала модель із замороженими вагами, саме для цього запису.'
      : REAL
      ? 'Класифікатор називає модель дрона для кожної рамки треку, а трек вирішує більшістю голосів. Ваг цієї моделі на ноутбуці ще немає, тому тут цифри прогону на Kaggle.'
      : 'Класифікатор називає модель дрона для кожного кадру треку. Окремий кадр часто помиляється, тому вирішує більшість голосів.',
    facts: () => {
      if (VERDICT) { const v = verdictOf(REC.tracks[0]); return [['Голосів', num(v.total)], ['За переможця', `${num(v.n)}, ${pct(v.share)}`], ['Kaggle, голос треку', pct(NUMS.vote)]]; }
      if (REAL) return [['Окремий кадр', pct(NUMS.frame)], ['Голос треку', pct(NUMS.vote)], ['Звідки', COPY.from]]; const T1 = REC.tracks[0], [w, n] = tally(T1.votes)[0]; return [['Голосів', String(T1.votes.length)], ['За переможця', `${n} голоси, ${pct(n / T1.votes.length)}`], ['LSTM', pct(REC.lstm[w])]]; } },
  { key: 'print', name: 'Відбиток', dur: 8000,
    text: 'Друга думка з сирих чисел, без картинок. Якщо обидві відповіді збігаються, їм можна вірити більше. Ця модель ще не навчена.',
    facts: () => [['Шматків сигналу', `${REAL ? REC.pins.length : 8} з ${num(REC.tracks[0].detections.length)}`], ['Стан моделі', 'не навчена']] },
  { key: 'answer', name: 'Відповідь' },
];
const LAST = SCENES.length - 1;

// ---------- the clock ----------
const clock = { t: 0, paused: false, timers: [], tweens: [] };
let lastNow = performance.now();
const ease = {
  out: p => 1 - Math.pow(1 - p, 3),
  inOut: p => p < .5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2,
  lin: p => p,
};

function tick(now) {
  const dt = Math.min(64, now - lastNow); lastNow = now;
  if (!clock.paused) {
    clock.t += dt;
    for (const tw of clock.tweens.slice()) {
      const p = clamp((clock.t - tw.t0) / tw.dur, 0, 1);
      tw.fn(tw.ease(p));
      if (p >= 1) { clock.tweens.splice(clock.tweens.indexOf(tw), 1); tw.done(); }
    }
    clock.timers = clock.timers.filter(tm => { if (clock.t >= tm.at) { tm.done(); return false; } return true; });
  }
  paintProgress();
  requestAnimationFrame(tick);
}
const clockWait = ms => new Promise(done => clock.timers.push({ at: clock.t + ms, done }));

function makeCtx(instant) {
  const skip = instant || REDUCED;
  return {
    instant: skip,
    wait: ms => skip ? Promise.resolve() : clockWait(ms),
    tween: (ms, fn, e = ease.out) => {
      if (skip) { fn(1); return Promise.resolve(); }
      return new Promise(done => clock.tweens.push({ t0: clock.t, dur: ms, fn, ease: e, done }));
    },
  };
}

// ---------- page state ----------
const reel = $('#reel'), stage = $('#stage'), gate = $('#gate');
let REC = null, cur = 0, runId = 0;
let sceneStart = 0, sceneDur = 1;
let held = [], moving = [];
let source = null;

// ---------- the rail: all 124 frames, the flag is the playhead ----------
const ptrack = $('#ptrack');
const PF = [];

function buildRail() {
  ptrack.textContent = '';
  PF.length = 0;
  for (let i = 0; i < N; i++) {
    const pf = el('div', 'pf');
    const f = el('div', 'frame');
    const cv = el('canvas'); cv.width = 80; cv.height = 60;
    f.append(cv, el('span', 'frame__no', String(i + 1).padStart(3, '0')));
    pf.append(f, el('i', 'pf__band'));
    ptrack.append(pf); PF.push(pf);
  }
  railAt(0);
}

function railDevelop(i, animate = true) {
  const pf = PF[i]; if (!pf || pf.classList.contains('is-dev')) return;
  pf.querySelector('canvas').getContext('2d').drawImage(REC.frames[i], 0, 0, 80, 60);
  pf.classList.add('is-dev');
  if (animate && !REDUCED) pf.firstChild.classList.add('is-filling');
}
function railBlank() { PF.forEach(pf => { pf.classList.remove('is-dev', 'is-at', 'is-pick'); pf.firstChild.classList.remove('is-filling'); pf.dataset.band = ''; }); }
function railDevelopAll() { for (let i = 0; i < N; i++) railDevelop(i, false); }
function railBands(kind) {
  PF.forEach(pf => { pf.dataset.band = ''; });
  if (kind === 'tracks') {
    REC.tracks[0].detections.forEach(d => { PF[d.frame_idx].dataset.band = 't1'; });
    REC.tracks[1].detections.forEach(d => { PF[d.frame_idx].dataset.band = 't2'; });
  }
  if (kind === 'votes' && !REC.tracks[0].votes.length) { railBands('tracks'); return; }
  if (kind === 'votes') {
    const w = tally(REC.tracks[0].votes)[0][0];
    REC.tracks[0].votes.forEach(v => { PF[v.frame_idx].dataset.band = v.type_pred === w ? 'win' : 'lose'; });
  }
}
function railMark(cls, list) { PF.forEach((pf, i) => pf.classList.toggle(cls, list.includes(i))); }

let railX = 0;
function railAt(x, glide = false) {
  railX = x;
  const first = PF[0]; if (!first) return;
  const w = first.offsetWidth, g = parseFloat(getComputedStyle(ptrack).columnGap) || 6;
  const railW = $('#prail').clientWidth, flagX = railW * (innerWidth < 860 ? .5 : .3);
  const pos = x * (w + g) + w / 2, total = N * (w + g) - g, edge = 12;
  // the strip never runs off its rail: near either end the flag walks instead
  const tx = Math.round(clamp(flagX - pos, Math.min(edge, railW - total - edge), edge));
  ptrack.classList.toggle('is-glide', glide);
  $('#pflag').classList.toggle('is-glide', glide);
  ptrack.style.transform = `translateX(${tx}px)`;
  const fx = Math.round(tx + pos), fl = $('#pflag');
  fl.style.left = `${fx}px`;
  fl.classList.toggle('is-flip', fx > railW - fl.firstElementChild.offsetWidth - 8);
}
function flag(text) {
  const fl = $('#pflag'); $('#pflag-label').textContent = text;
  fl.classList.toggle('is-flip', parseFloat(fl.style.left) > $('#prail').clientWidth - fl.firstElementChild.offsetWidth - 8);
}
const frameLabel = (name, i) => `${name}, кадр ${i + 1}`;

// ---------- chrome: tapes, window, controls ----------
function buildTapes() {
  const ol = $('#ptapes'); ol.textContent = '';
  SCENES.forEach((s, k) => {
    if (!k) return;
    const li = el('li', 'ptape');
    const b = el('button', 'ptape__btn');
    b.type = 'button';
    b.setAttribute('aria-label', k < LAST ? `Крок ${k}: ${s.name}` : s.name);
    b.innerHTML = `<i class="ptape__fill"></i><span class="ptape__no" aria-hidden="true">${k < LAST ? k : 'В'}</span><span class="ptape__name" aria-hidden="true">${s.name}</span>`;
    b.addEventListener('click', () => { if (!REC) start({ kind: 'sample' }, k); else go(k, { instant: clock.paused }); });
    li.append(b); ol.append(li);
  });
}

function paintProgress() {
  if (!cur) return;
  const p = cur === LAST ? 1 : clamp((clock.t - sceneStart) / sceneDur, 0, 1);
  const fill = $('#ptapes').children[cur - 1]?.querySelector('.ptape__fill');
  if (fill) fill.style.transform = `scaleX(${p})`;
}

function setChrome(k) {
  [...$('#ptapes').children].forEach((li, n) => {
    const s = n + 1;
    li.classList.toggle('is-done', s < k);
    li.classList.toggle('is-active', s === k);
    li.querySelector('.ptape__fill').style.transform = `scaleX(${s < k ? 1 : 0})`;
    const b = li.querySelector('button');
    if (s === k) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current');
  });
  $('#prev').disabled = k <= 1;
  $('#next').disabled = k < 1 || k >= LAST;
  paintToggle();
  stage.classList.toggle('is-wide', k === 0 || k === LAST);
  stage.dataset.scene = SCENES[k].key;
  if (k > 0 && k < LAST) writeWindow(k);
  $('#announce').textContent = k === 0 ? '' : k < LAST ? `Крок ${k} з ${LAST - 1}: ${SCENES[k].name}` : 'Відповідь';
}

function paintToggle() {
  const mode = cur === 0 ? 'play' : cur === LAST ? 'again' : clock.paused ? 'play' : 'pause';
  $('#toggle').dataset.mode = mode;
  const label = cur === 0 ? 'Почати' : { again: 'Ще раз', play: 'Продовжити', pause: 'Пауза' }[mode];
  $('#toggle-label').textContent = label;
  $('#toggle').setAttribute('aria-label', label);
}

function writeWindow(k) {
  const s = SCENES[k], inner = $('#pwin-inner');
  const next = el('div', 'pwin__page');
  next.innerHTML = `<h2 class="step__title"><span class="edge">${k}</span>${s.name}</h2><p>${typeof s.text === 'function' ? s.text() : s.text}</p>`;
  const d = el('dl', 'facts');
  for (const [a, b] of s.facts()) d.append(el('dt', '', a), el('dd', '', b));
  next.append(d);
  inner.textContent = ''; inner.append(next);
  if (!REDUCED) next.animate([{ clipPath: 'inset(0 100% 0 0)' }, { clipPath: 'inset(0 0 0 0)' }], { duration: 900, delay: 250, easing: 'cubic-bezier(.16,1,.3,1)', fill: 'backwards' });
}

// ---------- the film advance ----------
function advance(panel, dir, swap) {
  const old = reel.querySelector('.scene.is-current');
  panel.classList.add('is-current');
  reel.append(panel);
  if (!old) return Promise.resolve();
  old.classList.remove('is-current');
  if (swap || REDUCED) { old.remove(); return Promise.resolve(); }
  const opts = { duration: 1100, easing: 'cubic-bezier(.72,0,.14,1)' };
  const out = old.animate([
    { transform: 'translateX(0)', filter: 'none' },
    { transform: `translateX(calc(${-dir * 50}% - ${dir}rem))`, filter: 'blur(1.5px) brightness(.7)', offset: .5 },
    { transform: `translateX(calc(${-dir * 100}% - ${dir * 2}rem))`, filter: 'brightness(.4)' },
  ], opts);
  const inn = panel.animate([
    { transform: `translateX(calc(${dir * 100}% + ${dir * 2}rem))`, filter: 'brightness(.4)' },
    { transform: `translateX(calc(${dir * 50}% + ${dir}rem))`, filter: 'blur(1.5px) brightness(.8)', offset: .5 },
    { transform: 'translateX(0)', filter: 'none' },
  ], opts);
  moving = [out, inn];
  ptrack.classList.add('is-blur');
  return inn.finished.catch(() => {}).then(() => { old.remove(); ptrack.classList.remove('is-blur'); moving = []; });
}

async function go(k, { instant = false, swap = false } = {}) {
  k = clamp(k, 0, LAST);
  const id = ++runId;
  clock.timers = []; clock.tweens = [];
  moving.forEach(a => a.finish());
  // anything frozen by a pause belongs to the scene being left: settle it at its end state
  held.forEach(a => { try { a.finish(); } catch { a.cancel(); } }); held = [];
  const dir = k >= cur ? 1 : -1;
  cur = k;
  setChrome(k);
  railPrepare(k);
  const panel = buildScene(k);
  sceneStart = clock.t; sceneDur = SCENES[k].dur || 1;
  await advance(panel, dir, swap);
  if (id !== runId) return;
  const ctx = makeCtx(instant || clock.paused);
  sceneStart = clock.t;
  await PLAY[SCENES[k].key](panel, ctx);
  if (id !== runId || k === 0 || k === LAST) return;
  const spent = clock.t - sceneStart;
  const left = ctx.instant ? 4500 : Math.max(1500, SCENES[k].dur - spent);
  sceneDur = spent + left;
  await clockWait(left);
  if (id !== runId) return;
  go(k + 1);
}

function railPrepare(k) {
  if (!REC) return;
  if (k <= 2) { railBlank(); return; }
  railDevelopAll();
  PF.forEach(pf => pf.classList.remove('is-at', 'is-pick'));
  // bands left by the scenes before k: tracks lay tapes (4), votes recolour them (5)
  railBands(k === 5 ? 'tracks' : k > 5 ? 'votes' : '');
}

function setPaused(p) {
  if (clock.paused === p) return;
  clock.paused = p;
  if (p) { held = document.getAnimations().filter(a => a.playState === 'running'); held.forEach(a => a.pause()); }
  else { held.forEach(a => { if (a.playState === 'paused') a.play(); }); held = []; }
  paintToggle();
  $('#announce').textContent = p ? 'Пауза' : 'Перегляд триває';
}

// ---------- input ----------
const fmtSize = b => b > 1e9 ? `${num(b / 1e9, 1)} ГБ` : b > 1e6 ? `${num(b / 1e6, 1)} МБ` : `${num(b / 1e3, 0)} КБ`;

async function start(src, k = 1) {
  source = src;
  if (!REC) { await READY; REC = recording(src); }
  REC.source = src;
  if (src.kind === 'file') {
    $('.pfoot p').innerHTML = `Файл «${src.name}», ${fmtSize(src.size)}, отримано, але ланцюжок ще не підключено до сторінки, тому показано ${REAL ? `запис ${SAMPLE.record_id} з RFUAV` : 'синтетичний приклад'}. <a href="index.html">Покроковий перегляд</a>`;
  }
  setPaused(false);
  go(k);
}

function acceptFile(file) {
  if (!file) return;
  const name = file.name.toLowerCase(), status = $('#intro-status');
  if (!ACCEPT.some(ext => name.endsWith(ext))) { status.textContent = `Файл «${file.name}» не схожий на запис IQ. Потрібен ${ACCEPT.join(', ')}.`; status.dataset.kind = 'error'; return; }
  if (file.size === 0) { status.textContent = `Файл «${file.name}» порожній. Обери інший запис.`; status.dataset.kind = 'error'; return; }
  start({ kind: 'file', name: file.name, size: file.size });
}
$('#file').addEventListener('change', e => { acceptFile(e.target.files[0]); e.target.value = ''; });
addEventListener('dragover', e => { e.preventDefault(); if (cur === 0) gate.classList.add('is-over'); });
addEventListener('dragleave', e => { if (!e.relatedTarget) gate.classList.remove('is-over'); });
addEventListener('drop', e => { e.preventDefault(); gate.classList.remove('is-over'); if (cur === 0) acceptFile(e.dataTransfer.files[0]); });

$('#toggle').addEventListener('click', () => { if (!REC) start({ kind: 'sample', name: `${SAMPLE.record_id}.npy`, size: 8e8 }); else if (cur === LAST) { setPaused(false); go(1); } else setPaused(!clock.paused); });
$('#prev').addEventListener('click', () => go(cur - 1, { instant: clock.paused }));
$('#next').addEventListener('click', () => go(cur + 1, { instant: clock.paused }));
addEventListener('keydown', e => {
  if (!REC || e.target.closest('input, textarea, select') || e.altKey || e.ctrlKey || e.metaKey) return;
  if (e.key === ' ' && e.target === document.body) { e.preventDefault(); $('#toggle').click(); }
  if (e.key === 'ArrowRight' && cur < LAST) { e.preventDefault(); go(cur + 1, { instant: clock.paused }); }
  if (e.key === 'ArrowLeft' && cur > 1) { e.preventDefault(); go(cur - 1, { instant: clock.paused }); }
});

let lastW = innerWidth, resizeT;
addEventListener('resize', () => {
  clearTimeout(resizeT);
  resizeT = setTimeout(() => {
    railAt(railX);
    if (innerWidth === lastW) return;
    lastW = innerWidth;
    if (cur > 0) go(cur, { instant: true, swap: true });
  }, 160);
});

// ---------- scene builders ----------
function scene(key, html) {
  const s = el('section', `scene scene--${key}`);
  s.setAttribute('aria-label', SCENES.find(x => x.key === key).name || 'Початок');
  const body = el('div', 'scene__body', html);
  s.append(body);
  return s;
}

function buildScene(k) {
  const key = SCENES[k].key;
  if (key === 'intro') {
    const s = scene('intro', `
      <h1 class="display">Який дрон<br>у цьому ефірі?</h1>
      <p class="intro__lede">${REAL ? `Справжній запис радіоефіру з RFUAV, ${num(SAMPLE.duration, 0)} секунда польоту, шість кроків.` : 'Один запис радіоефіру, шість кроків, одна відповідь.'} Запусти, і плівка сама пройде крізь увесь ланцюжок. Пауза і стрілки нагорі, якщо треба зупинитись.</p>
      <div class="intro__actions">
        <button class="btn btn--primary" type="button" id="go-sample">Запустити приклад з RFUAV</button>
        <button class="btn btn--ink" type="button" id="go-file">Свій файл</button>
      </div>
      <p class="intro__status" id="intro-status" role="status"></p>
      <p class="intro__drop">або перетягни запис сюди: ${ACCEPT.slice(0, 4).join(', ')}</p>`);
    s.querySelector('#go-sample').addEventListener('click', () => start({ kind: 'sample', name: `${SAMPLE.record_id}.npy`, size: 8e8 }));
    s.querySelector('#go-file').addEventListener('click', () => $('#file').click());
    return s;
  }
  if (key === 'read') return scene('read', `
    <figure class="plate pfig pfig--grow"><canvas class="pcv" data-cv="env" role="img" aria-label="Амплітуда сигналу за всю секунду запису"></canvas>
      <figcaption>Уся секунда запису. Висота показує, наскільки гучно в ефірі. Прочитано <b class="ticker" data-tick>0</b> пар чисел.</figcaption></figure>
    <figure class="plate pfig"><canvas class="pcv pcv--iq" data-cv="iq" role="img" aria-label="${iqCaption()} запису: числа I та Q"></canvas>
      <figcaption>${iqCaption()} крупно: <span class="key key--i"></span>I <span class="key key--q"></span>Q</figcaption></figure>`);
  if (key === 'frames') {
    const s = scene('frames', `
      <figure class="plate pfig pfig--grow"><div class="cutbar"><canvas class="pcv" data-cv="wf" role="img" aria-label="Спектрограма всієї секунди, розрізана на кадри"></canvas><div class="cutbar__window" data-win></div></div>
        <figcaption data-cap>Уся секунда як одна стрічка.</figcaption></figure>
      <div class="rail rail--section"><div class="rail__frames rail__frames--even" data-strip></div></div>
      <div class="axes"><span>час: кожен кадр ${num(FRAME_MS)} мс</span><span>частота: ${num(F_MIN / 1e9, 2)}–${num(F_MAX / 1e9, 2)} ГГц</span></div>`);
    const strip = s.querySelector('[data-strip]');
    for (let i = 20; i < 28; i++) { const f = frameEl(i); f.classList.add('is-hidden'); strip.append(f); }
    return s;
  }
  if (key === 'boxes') return scene('boxes', `
    <div class="ploupe"><div class="loupe__frame"><canvas data-cv="loupe" role="img" aria-label="Кадр з рамками детектора"></canvas><div class="loupe__boxes" data-boxes></div><span class="loupe__no" data-no></span></div></div>
    <div class="pside">
      <p class="pside__line" data-scan>Детектор бере кадри по одному.</p>
      ${REAL ? '<div class="loupe__legend"><span><i class="mark mark--sure"></i>' + COPY.boxMark + '</span></div>' : '<div class="loupe__legend"><span><i class="mark mark--sure"></i>певна рамка</span><span><i class="mark mark--weak"></i>слабка, менше 0,5</span></div>'}
    </div>`);
  if (key === 'tracks') {
    const s = scene('tracks', `
      <div class="rail rail--section rail--tracks"><div class="rail__frames" data-tf></div><svg class="tapes-overlay" data-tapes aria-hidden="true"></svg></div>
      <div class="bin" data-bin aria-label="Обрізки: рамки без треку"></div>
      <figure class="plate"><svg class="timeline" data-tl role="img" aria-label="Треки на шкалі часу всієї секунди"></svg>
        <figcaption>Уся секунда: де живе кожен трек і де лишились обрізки.</figcaption></figure>`);
    const tf = s.querySelector('[data-tf]');
    for (let i = REC.win; i < REC.win + 10; i++) {
      const f = frameEl(i, false);
      f.dataset.i = i;
      for (const d of REC.dets.filter(d => d.frame_idx === i)) {
        const b = el('i', `mini-box ${d.kind === 't1' ? '' : `mini-box--${d.kind}`}`);
        Object.assign(b.style, { left: `${d.x / FW * 100}%`, top: `${d.y / FH * 100}%`, width: `${d.w / FW * 100}%`, height: `${d.h / FH * 100}%` });
        b.dataset.kind = d.kind; f.append(b);
      }
      tf.append(f);
    }
    return s;
  }
  if (key === 'votes' && REAL && !VERDICT) {
    const row = (name, p, win) => `<div class="tally__row ${win ? 'tally__row--win' : ''}"><span class="tally__name">${name}</span><div aria-hidden="true"><div class="tally__bar" data-bar="${p}" style="width:0%"></div></div><span class="tally__n">${pct(p)}</span></div>`;
    const s = scene('votes', `
      <div class="ballot">
        <div class="ballot__frame frame"><canvas data-cv="ballot" width="${FW}" height="${FH}"></canvas><span class="frame__no" data-bno></span></div>
        <p class="ballot__say" data-say>Кадри треку 1 по черзі.</p>
      </div>
      <div class="pvotes">
        <p class="plstm__head">Прогін на Kaggle: ${COPY.scope}</p>
        <div class="tally" data-tally>
          ${row('Один кадр', NUMS.frame, false)}
          ${row('Голос треку', NUMS.vote, true)}
        </div>
        <p class="tally__note" data-note></p>
      </div>`);
    s.classList.add('is-real');
    return s;
  }
  if (key === 'votes') {
    const s = scene('votes', `
      <div class="ballot">
        <div class="ballot__frame frame"><canvas data-cv="ballot" width="${FW}" height="${FH}"></canvas><span class="frame__no" data-bno></span></div>
        <p class="ballot__say" data-say>Кадри треку голосують по черзі.</p>
      </div>
      <div class="pvotes">
        <div class="tally${REAL ? ' tally--dense' : ''}" data-tally aria-live="off"></div>
        <p class="tally__note" data-note></p>
        <div class="plstm" data-lstm hidden></div>
      </div>`);
    const box = s.querySelector('[data-tally]');
    tally(REC.tracks[0].votes).forEach(([name]) => {
      const row = el('div', 'tally__row'); row.dataset.name = name;
      const cells = el('div', 'tally__cells'); cells.setAttribute('aria-hidden', 'true');
      row.append(el('span', 'tally__name', name), cells, el('span', 'tally__n', '0'));
      box.append(row);
    });
    return s;
  }
  if (key === 'print') {
    const s = scene('print', `
      <div class="pins" data-pins aria-label="Шматки сирого сигналу, вирізані за рамками треку"></div>
      <div class="slate slate--punched is-hidden" data-slate>
        <p class="slate__title">Ця модель ще не навчена</p>
        <p>Поки що крок 6 повторює відповідь кроку 5, тому другої думки тут немає.</p>
      </div>`);
    return s;
  }
  // answer
  if (REAL) return answerReal();
  const [T1, T2] = REC.tracks;
  const rows = tally(T1.votes), [w, wn] = rows[0], [r2, r2n] = rows[1];
  const t2 = tally(T2.votes)[0];
  const s = scene('answer', `
    <div class="answer__sheet psheet">
      <h2 class="answer__label">Відповідь для треку 1</h2>
      <p class="answer__model" data-model>${w}</p>
      <div class="answer__grid">
        <dl class="facts facts--answer">
          <dt>Голоси кадрів</dt><dd>${wn} з ${T1.votes.length}, ${pct(wn / T1.votes.length)}</dd>
          <dt>LSTM</dt><dd>${pct(REC.lstm[w])}</dd>
          <dt>Друге місце</dt><dd>${r2}, ${r2n} голоси</dd>
          <dt>Відбиток, крок 6</dt><dd>ще не навчено</dd>
        </dl>
        <div class="answer__doubt">
          <p class="answer__doubt-title">Наскільки цьому вірити</p>
          <p>За переможця менше половини кадрів. На тестових записах із шумом поточна версія вгадує модель приблизно для третини треків (32%). Тож це обґрунтована підказка, а не вирок.</p>
        </div>
      </div>
      <p class="answer__other">Трек 2 живе лише ${T2.n_frames} кадрів (${T2.t_start}–${T2.t_end} мс). Голоси: ${t2[0]}, ${t2[1]} з ${T2.n_frames}. Доказів замало, щоб щось стверджувати.</p>
      ${REC.source.kind === 'sample' ? `<p class="answer__truth">У розмітці цього прикладу записано <b>${REC.meta.label}</b>, тож відповідь для треку 1 збігається.</p>` : `<p class="answer__truth">Це відповідь для синтетичного прикладу, а не для твого файлу: модель ще не підключено.</p>`}
      <div class="answer__actions">
        <button class="btn btn--primary" type="button" data-again>Переглянути ще раз</button>
        <a class="btn btn--ink" href="index.html">Покроково, у своєму темпі</a>
      </div>
    </div>`);
  s.querySelector('[data-again]').addEventListener('click', () => { setPaused(false); go(1); });
  return s;
}

function answerVerdict() {
  const v = verdictOf(REC.tracks[0]);
  const s = scene('answer', `
    <div class="answer__sheet psheet">
      <h2 class="answer__label">Відповідь для треку 1</h2>
      <p class="answer__model" data-model>${v.model}</p>
      <div class="answer__grid">
        <dl class="facts facts--answer">
          <dt>Голоси рамок</dt><dd>${num(v.n)} з ${num(v.total)}, ${pct(v.share)}</dd>
          <dt>Голос треку, Kaggle</dt><dd>${pct(NUMS.vote)} треків названо правильно</dd>
          <dt>Відбиток, крок 6</dt><dd>ще не навчено</dd>
        </dl>
        <div class="answer__doubt">
          <p class="answer__doubt-title">Наскільки цьому вірити</p>
          <p>${COPY.verdictDoubt()}</p>
        </div>
      </div>
      <p class="answer__other">${COPY.verdictsHead(REC.tracks.length)}: ${verdictsLine(REC)}.</p>
      <p class="answer__truth">${COPY.verdictTruth(v.model)}</p>
      <div class="answer__actions">
        <button class="btn btn--primary" type="button" data-again>Переглянути ще раз</button>
        <a class="btn btn--ink" href="index.html">Покроково, у своєму темпі</a>
      </div>
    </div>`);
  s.querySelector('[data-again]').addEventListener('click', () => { setPaused(false); go(1); });
  s.classList.add('is-verdict');
  return s;
}

function answerReal() {
  if (VERDICT) return answerVerdict();
  const [T1, T2] = REC.tracks;
  const s = scene('answer', `
    <div class="answer__sheet psheet">
      <h2 class="answer__label">${COPY.answerTitle}</h2>
      <p class="answer__model" data-model>${SAMPLE.label}</p>
      <div class="answer__grid">
        <dl class="facts facts--answer">
          <dt>Голос треку, Kaggle</dt><dd>${pct(NUMS.vote)} треків названо правильно</dd>
          <dt>Окремий кадр</dt><dd>${pct(NUMS.frame)}</dd>
          <dt>Відбиток, крок 6</dt><dd>ще не навчено</dd>
        </dl>
        <div class="answer__doubt">
          <p class="answer__doubt-title">Наскільки цьому вірити</p>
          <p>${COPY.doubt()}</p>
        </div>
      </div>
      ${T2 ? `<p class="answer__other">Трек 2 з'являється на ${num(T2.t_start)}-й мс і живе лише ${nOf(T2.n_frames, 'кадр', 'кадри', 'кадрів')}, на частоті ${num((T2.f_low + T2.f_high) / 2e9, 3)} ГГц, біля краю смуги. Доказів замало, щоб щось стверджувати.</p>` : ''}
      <p class="answer__truth">${COPY.truth}</p>
      <div class="answer__actions">
        <button class="btn btn--primary" type="button" data-again>Переглянути ще раз</button>
        <a class="btn btn--ink" href="index.html">Покроково, у своєму темпі</a>
      </div>
    </div>`);
  s.querySelector('[data-again]').addEventListener('click', () => { setPaused(false); go(1); });
  return s;
}

function perFrame() {
  const c = new Array(N).fill(0); REC.dets.forEach(d => c[d.frame_idx]++);
  return { min: Math.min(...c), max: Math.max(...c) };
}
const iqCaption = () => REAL ? `${num(REC.iq_us)} мкс` : 'Двадцять мікросекунд';

function frameEl(i, label = true) {
  const f = el('div', 'frame');
  const cv = el('canvas'); cv.width = FW; cv.height = FH; cv.getContext('2d').drawImage(REC.frames[i], 0, 0);
  f.append(cv);
  if (label) f.append(el('span', 'frame__no', String(i + 1).padStart(3, '0')));
  return f;
}

// ---------- drawings with progress ----------
const ENV_SYN = (() => {
  const r = rng(7), n = 520, a = new Float32Array(n);
  for (let b = 0; b < n; b++) {
    const t = (b + .5) / n * 1000;
    let v = .05 + r() * .05;
    if (video.on(t) || r() < .45) v += (video.fade(t) ? .05 : .52) * (.8 + r() * .25);
    if (t >= 560 && t <= 602 && r() < .6) v += .3;
    if (rc.on(t) && r() < .5) v += .1;
    a[b] = clamp(v, 0, .98);
  }
  return a;
})();

function drawEnv(cv, p) {
  const { ctx, w, h, dpr } = fitCanvas(cv);
  ctx.fillStyle = '#0e0c0a'; ctx.fillRect(0, 0, w, h);
  const ENV = REC.env || ENV_SYN, n = ENV.length, upto = Math.floor(p * n), mid = h / 2, bw = Math.max(1, w / n - .6 * dpr);
  ctx.fillStyle = css('--grease');
  for (let b = 0; b < upto; b++) { const y = ENV[b] * (h / 2 - 4 * dpr); ctx.fillRect(b / n * w, mid - y, bw, y * 2); }
  if (p < 1) { ctx.fillStyle = css('--orange'); ctx.fillRect(p * w - dpr, 0, 2 * dpr, h); }
  if (!REC.gap.length) return;
  const g0 = REC.gap[0] * STEP_MS / 1000, g1 = (REC.gap.at(-1) * STEP_MS + FRAME_MS) / 1000;
  if (p > g1) { ctx.fillStyle = css('--orange'); ctx.fillRect(g0 * w, h - 3 * dpr, (g1 - g0) * w, 3 * dpr); }
}

const IQ_SYN = (() => {
  const r = rng(11), tones = Array.from({ length: 7 }, () => [r() * .22 + .02, r() * 6.28, .3 + r() * .7]);
  const make = phase => Float32Array.from({ length: 400 }, (_, s) => { let v = 0; for (const [f, ph, a] of tones) v += a * Math.cos(s * f + ph + phase); return v / 2.2 + gauss(r) * .12; });
  return [make(0), make(-Math.PI / 2)];
})();

function drawIQ(cv, p) {
  const { ctx, w, h, dpr } = fitCanvas(cv);
  ctx.fillStyle = '#0e0c0a'; ctx.fillRect(0, 0, w, h);
  const IQ = REC.iq || IQ_SYN, n = IQ[0].length, upto = Math.max(2, Math.floor(p * n)), mid = h / 2, amp = h * (REC.iq ? .42 : .2);
  [[IQ[0], css('--punched')], [IQ[1], css('--orange')]].forEach(([arr, color]) => {
    ctx.beginPath(); ctx.strokeStyle = color; ctx.lineWidth = 1.4 * dpr;
    for (let s = 0; s < upto; s++) { const x = s / (n - 1) * w, y = mid - arr[s] * amp; s ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
    ctx.stroke();
  });
}

function drawWaterfall(cv, p, cuts) {
  const { ctx, w, h, dpr } = fitCanvas(cv);
  ctx.fillStyle = '#0e0c0a'; ctx.fillRect(0, 0, w, h);
  ctx.imageSmoothingEnabled = true;
  const sw = FW * STEP_MS / FRAME_MS, dw = w / N, upto = Math.floor(p * N);
  for (let i = 0; i < upto; i++) ctx.drawImage(REC.frames[i], 0, 0, sw, FH, i * dw, 0, dw + .5, h);
  if (p < 1) { ctx.fillStyle = css('--orange'); ctx.fillRect(upto * dw - dpr, 0, 2 * dpr, h); }
  if (cuts > 0) {
    ctx.fillStyle = css('--bench');
    const k = Math.floor(cuts * N);
    for (let i = 1; i <= k; i++) ctx.fillRect(i * dw - dpr * .5, 0, Math.max(1, dpr), h);
  }
}

function showLoupe(panel, i, withBoxes) {
  const { ctx, w, h } = fitCanvas(panel.querySelector('[data-cv="loupe"]'));
  ctx.imageSmoothingEnabled = false; ctx.drawImage(REC.frames[i], 0, 0, w, h);
  panel.querySelector('[data-no]').textContent = `Кадр ${i + 1}`;
  const layer = panel.querySelector('[data-boxes]'); layer.textContent = '';
  if (!withBoxes) return;
  for (const d of REC.dets.filter(d => d.frame_idx === i)) {
    const b = el('div', `box is-stamp ${d.confidence < .5 ? 'box--weak' : ''} ${d.y < FH * .1 ? 'box--low' : ''}`);
    Object.assign(b.style, { left: `${d.x / FW * 100}%`, top: `${d.y / FH * 100}%`, width: `${d.w / FW * 100}%`, height: `${d.h / FH * 100}%` });
    if (!REAL) b.append(el('span', 'box__conf', num(d.confidence, 2)));
    layer.append(b);
  }
}

function timelineSVG(svg, p) {
  const [T1, T2] = REC.tracks;
  const W = Math.max(320, svg.clientWidth || 900), step = W < 600 ? 200 : 100;
  const X = ms => 64 + ms / 1000 * (W - 80);
  const cut = ms => Math.min(ms, p * 1000);
  const hasGap = REC.gap.length > 0;
  const gap0 = hasGap ? REC.gap[0] * STEP_MS : T1.t_end, gap1 = hasGap ? REC.gap.at(-1) * STEP_MS + FRAME_MS : T1.t_end;
  const ink = css('--punched'), org = css('--orange'), edge = css('--edge'), grease = css('--grease');
  const rect = (a, b, y, fill) => { const x0 = X(a), x1 = Math.max(X(cut(b)), x0 + 4); return cut(b) >= a ? `<rect x="${x0}" y="${y}" width="${x1 - x0}" height="16" fill="${fill}"/>` : ''; };
  let s = `<g font-family="Fira XC, sans-serif" font-size="13" fill="${edge}">`;
  for (let ms = 0; ms <= 1000; ms += step) s += `<line x1="${X(ms)}" x2="${X(ms)}" y1="84" y2="90" stroke="${edge}"/><text x="${X(ms)}" y="104" text-anchor="middle">${ms === 1000 ? '1 с' : ms}</text>`;
  s += `<text x="0" y="22" fill="${ink}" font-weight="600" font-size="14">Трек 1</text>${rect(T1.t_start, gap0, 10, org)}${hasGap && p * 1000 > gap1 ? rect(gap1, T1.t_end, 10, org) : ''}`;
  if (hasGap && p * 1000 > gap1) s += `<text x="${(X(gap0) + X(gap1)) / 2}" y="42" text-anchor="middle" font-size="12">пропуск</text>`;
  s += `<text x="0" y="56" fill="${ink}" font-weight="600" font-size="14">Трек 2</text>${p * 1000 > T2.t_start ? rect(T2.t_start, T2.t_end, 44, ink) : ''}`;
  s += `<text x="0" y="80">Обрізки</text>`;
  for (const d of REC.trims) { const ms = d.frame_idx * STEP_MS + 5; if (ms <= p * 1000) s += `<line x1="${X(ms)}" x2="${X(ms)}" y1="68" y2="80" stroke="${grease}" stroke-width="2"/>`; }
  svg.setAttribute('viewBox', `0 0 ${W} 108`); svg.innerHTML = s + '</g>';
}

function drawPin(cv, seed) {
  const { ctx, w, h, dpr } = fitCanvas(cv);
  ctx.fillStyle = '#0e0c0a'; ctx.fillRect(0, 0, w, h);
  if (Array.isArray(seed)) { drawWave(ctx, w, h, dpr, seed[0], css('--orange'), .42); return; } // real I samples
  const r = rng(seed), mid = h / 2, n = 120;
  ctx.beginPath(); ctx.strokeStyle = css('--orange'); ctx.lineWidth = 1.2 * dpr;
  for (let s = 0; s < n; s++) {
    const env = Math.sin(Math.PI * s / (n - 1));
    const v = (Math.cos(s * .5 + r() * .6) * .6 + gauss(r) * .35) * env;
    const x = s / (n - 1) * w, y = mid - v * h * .38;
    s ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  }
  ctx.stroke();
}

async function votesReal(panel, { tween, wait, instant }) {
  const T1 = REC.tracks[0], frames = [...new Set(T1.detections.map(d => d.frame_idx))];
  const ballot = panel.querySelector('[data-cv="ballot"]').getContext('2d'), bno = panel.querySelector('[data-bno]'), say = panel.querySelector('[data-say]');
  const show = i => {
    ballot.drawImage(REC.frames[i], 0, 0);
    bno.textContent = String(i + 1).padStart(3, '0');
    const n = T1.detections.filter(d => d.frame_idx === i).length;
    say.innerHTML = `Кадр ${i + 1}: ${nOf(n, 'рамка', 'рамки', 'рамок')} треку 1`;
    railAt(i); flag(frameLabel('Голоси', i));
  };
  railBands('tracks');
  await tween(3600, p => show(frames[Math.min(frames.length - 1, Math.floor(p * frames.length))]), ease.inOut);
  if (instant) show(frames.at(-1));
  say.innerHTML = `Усі ${nOf(frames.length, 'кадр', 'кадри', 'кадрів')} треку пройдено`;
  for (const bar of panel.querySelectorAll('[data-bar]')) {
    bar.style.transition = 'none';
    const to = +bar.dataset.bar;
    await tween(900, p => { bar.style.width = `${p * to * 100}%`; });
    await wait(250);
  }
  panel.querySelector('[data-tally]').classList.add('is-decided');
  panel.querySelector('[data-note]').textContent = COPY.note();
}

// ---------- scene choreography ----------
const PLAY = {
  async intro() { railBlank(); railAt(0); flag('Плівка порожня'); },

  async read(panel, { tween, wait }) {
    const env = panel.querySelector('[data-cv="env"]'), iq = panel.querySelector('[data-cv="iq"]'), tick = panel.querySelector('[data-tick]');
    drawIQ(iq, 0);
    await tween(4600, p => {
      drawEnv(env, p);
      tick.textContent = num(Math.round(p * 1e8 / 1e5) * 1e5);
      railAt(p * (N - 1));
      flag(`Запис, ${Math.round(p * 1000)} мс`);
    }, ease.inOut);
    tick.textContent = '100 000 000';
    await wait(250);
    await tween(1900, p => drawIQ(iq, p), ease.lin);
  },

  async frames(panel, { tween, wait, instant }) {
    const wf = panel.querySelector('[data-cv="wf"]'), cap = panel.querySelector('[data-cap]');
    railAt(0);
    let dev = 0;
    await tween(3400, p => {
      drawWaterfall(wf, p, 0);
      const k = Math.floor(p * N);
      while (dev < k) railDevelop(dev++);
      railAt(p * (N - 1));
      flag(frameLabel('Кадри', Math.min(N - 1, k)));
    }, ease.inOut);
    railDevelopAll();
    cap.textContent = 'Ріжемо на кадри по 10 мс: 124 розрізи.';
    await tween(1100, p => drawWaterfall(wf, 1, p), ease.out);
    await wait(250);
    const win = panel.querySelector('[data-win]');
    Object.assign(win.style, { left: `${20 / N * 100}%`, width: `${8 / N * 100}%` });
    win.classList.add('is-on');
    cap.textContent = 'Помаранчева рамка показує вісім кадрів, збільшених нижче.';
    await tween(900, p => { railAt(clamp(N - 1 - p * (N - 1 - 23.5), 0, N)); flag(frameLabel('Кадри', Math.round(N - 1 - p * (N - 1 - 23.5)))); }, ease.inOut);
    railMark('is-pick', [20, 21, 22, 23, 24, 25, 26, 27]);
    flag('Кадри 21–28');
    for (const f of panel.querySelectorAll('[data-strip] .frame')) {
      f.classList.remove('is-hidden');
      if (!instant) f.classList.add('is-filling');
      await wait(110);
    }
  },

  async boxes(panel, { tween, wait, instant }) {
    const scan = panel.querySelector('[data-scan]');
    const seen = i => REC.dets.filter(d => d.frame_idx <= i).length;
    let last = -1;
    const L = REC.loupe;
    await tween(1500, p => {
      const i = Math.floor(p * (L - 1));
      if (i !== last) { last = i; showLoupe(panel, i, false); railAt(i); flag(frameLabel('Рамки', i)); scan.innerHTML = `Кадр ${i + 1} з ${N}. Знайдено рамок: <b>${num(seen(i))}</b>`; }
    }, ease.inOut);
    for (let i = L; i <= L + 8; i++) {
      showLoupe(panel, i, true);
      PF.forEach(pf => pf.classList.remove('is-at')); PF[i].classList.add('is-at');
      railAt(i, true); flag(frameLabel('Рамки', i));
      const here = REC.dets.filter(d => d.frame_idx === i);
      const weak = here.filter(d => d.confidence < .5).length;
      scan.innerHTML = `Кадр ${i + 1}: ${here.length === 1 ? 'одна рамка' : nOf(here.length, 'рамка', 'рамки', 'рамок')}${weak ? `, з них слабких ${weak}` : ''}. Знайдено рамок: <b>${num(seen(i))}</b>`;
      await wait(i < L + 4 ? 650 : 420);
    }
    if (instant) { showLoupe(panel, L + 8, true); PF[L + 8].classList.add('is-at'); railAt(L + 8); }
    await wait(500);
    scan.innerHTML = REAL
      ? COPY.boxesDone(REC.dets.length)
      : `У всіх ${N} кадрах детектор знайшов <b>${REC.dets.length}</b> рамок. Слабкі він теж показує: їх відсіє наступний крок.`;
  },

  async tracks(panel, { tween, wait }) {
    const tf = panel.querySelector('[data-tf]'), svg = panel.querySelector('[data-tapes]'), tl = panel.querySelector('[data-tl]');
    timelineSVG(tl, 0);
    railAt(REC.win + 4.5, true); flag(`Треки, кадри ${REC.win + 1}–${REC.win + 10}`);
    // the tapes through each frame's centre of the track's boxes
    const rail = svg.parentElement, base = rail.getBoundingClientRect();
    const pts = tapePoints(tf, base);
    const ink = css('--ink'), org = css('--orange'), white = css('--punched');
    const pl = (p, color, width) => `<polyline points="${p.map(q => q.map(v => v.toFixed(1)).join(',')).join(' ')}" fill="none" stroke="${color}" stroke-width="${width}" stroke-linecap="round" stroke-linejoin="round"/>`;
    svg.setAttribute('viewBox', `0 0 ${base.width} ${base.height}`);
    svg.innerHTML = pl(pts.t1, ink, 9) + pl(pts.t1, org, 5) + pl(pts.t2, ink, 8) + pl(pts.t2, white, 4);
    const lines = [...svg.querySelectorAll('polyline')];
    lines.forEach(l => { const len = l.getTotalLength(); l.style.strokeDasharray = len; l.style.strokeDashoffset = len; l.dataset.len = len; });
    await wait(400);
    await tween(1400, p => lines.slice(0, 2).forEach(l => { l.style.strokeDashoffset = l.dataset.len * (1 - p); }), ease.inOut);
    await tween(700, p => lines.slice(2).forEach(l => { l.style.strokeDashoffset = l.dataset.len * (1 - p); }), ease.inOut);
    tf.querySelectorAll('.mini-box--trim').forEach(b => b.classList.add('is-cut'));
    await wait(300);
    const bin = panel.querySelector('[data-bin]');
    for (const d of REC.trims.slice(0, 8)) {
      const t = el('div', 'trim');
      const cv = el('canvas'); cv.width = 72; cv.height = 72;
      const cx = d.x + d.w / 2, cy = d.y + d.h / 2, s = Math.round(FW * 14 / 160);
      cv.getContext('2d').drawImage(REC.frames[d.frame_idx], clamp(cx - s / 2, 0, FW - s), clamp(cy - s / 2, 0, FH - s), s, s, 0, 0, 72, 72);
      t.append(cv, el('span', '', `кадр ${d.frame_idx + 1}`));
      bin.append(t);
      await wait(110);
    }
    if (REC.trims.length > 8) bin.append(el('span', 'bin__more', `і ще ${REC.trims.length - 8}`));
    // the whole second: lay the tapes along the rail
    const T1 = new Set(REC.tracks[0].detections.map(d => d.frame_idx)), T2 = new Set(REC.tracks[1].detections.map(d => d.frame_idx));
    let laid = 0;
    railAt(0, false);
    await tween(2800, p => {
      const k = Math.floor(p * N);
      while (laid < k) { PF[laid].dataset.band = T1.has(laid) ? 't1' : T2.has(laid) ? 't2' : ''; laid++; }
      railAt(p * (N - 1)); flag(frameLabel('Треки', Math.min(N - 1, k)));
      timelineSVG(tl, p);
    }, ease.inOut);
    railBands('tracks'); timelineSVG(tl, 1);
  },

  async votes(panel, ctx) {
    if (REAL && !VERDICT) return votesReal(panel, ctx);
    const { tween, wait, instant } = ctx;
    const T1 = REC.tracks[0], total = T1.votes.length, [w, wn] = tally(T1.votes)[0];
    const rows = Object.fromEntries([...panel.querySelectorAll('.tally__row')].map(r => [r.dataset.name, r]));
    const counts = {};
    const ballot = panel.querySelector('[data-cv="ballot"]').getContext('2d'), bno = panel.querySelector('[data-bno]'), say = panel.querySelector('[data-say]');
    railBands('tracks');
    let k = 0;
    const cast = v => {
      counts[v.type_pred] = (counts[v.type_pred] || 0) + 1;
      const row = rows[v.type_pred], cell = el('i');
      row.querySelector('.tally__cells').append(cell);
      row.querySelector('.tally__n').textContent = counts[v.type_pred];
      PF[v.frame_idx].dataset.band = v.type_pred === w ? 'win' : 'lose';
    };
    const show = v => {
      ballot.drawImage(REC.frames[v.frame_idx], 0, 0);
      bno.textContent = String(v.frame_idx + 1).padStart(3, '0');
      say.innerHTML = REAL ? `Рамка з кадру ${v.frame_idx + 1} голосує за <b>${v.type_pred}</b>` : `Кадр ${v.frame_idx + 1} голосує за <b>${v.type_pred}</b>`;
      railAt(v.frame_idx); flag(frameLabel('Голоси', v.frame_idx));
    };
    // the first few slowly, then the rest of the track pours in
    for (; k < 4; k++) { show(T1.votes[k]); cast(T1.votes[k]); await wait(700); }
    await tween(4200, p => {
      const upto = Math.floor(4 + p * (total - 4));
      while (k < upto) { cast(T1.votes[k]); k++; }
      if (k > 0) show(T1.votes[k - 1]);
    }, ease.inOut);
    while (k < total) cast(T1.votes[k++]);
    if (instant) show(T1.votes[total - 1]);
    railBands('votes');
    await wait(350);
    rows[w].classList.add('tally__row--win');
    panel.querySelector('[data-tally]').classList.add('is-decided');
    say.innerHTML = REAL ? `Усі ${num(total)} рамок треку проголосували` : `Усі ${total} кадрів проголосували`;
    panel.querySelector('[data-note]').textContent = REAL ? COPY.voteNote(verdictOf(T1)) : `${wn} з ${total} кадрів голосують за ${w}. Це ${pct(wn / total)}: менше половини, але більше, ніж за будь-яку іншу модель.`;
    if (!REC.lstm) return;
    await wait(900);
    const lstm = panel.querySelector('[data-lstm]');
    lstm.hidden = false;
    lstm.innerHTML = `<p class="plstm__head">Друга версія, LSTM, читає кадри треку по порядку</p><div class="tally__row tally__row--win"><span class="tally__name">${w}</span><div aria-hidden="true"><div class="tally__bar" data-bar></div></div><span class="tally__n">${pct(REC.lstm[w])}</span></div>`;
    const bar = lstm.querySelector('[data-bar]'); bar.style.transition = 'none';
    await tween(900, p => { bar.style.width = `${p * REC.lstm[w] * 100}%`; });
  },

  async print(panel, { wait, tween }) {
    const T1 = REC.tracks[0], pins = panel.querySelector('[data-pins]');
    const list = REAL ? REC.pins : [0, 15, 30, 45, 60, 75, 90, 105].map(k => ({ frame_idx: T1.detections[k].frame_idx, f_mid: T1.detections[k].f_low + 9.5e6 }));
    for (const [n, d] of list.entries()) {
      const p = el('div', 'pin');
      const cv = el('canvas');
      p.append(cv, el('span', '', `кадр ${d.frame_idx + 1}, ${num(d.f_mid / 1e9, 3)} ГГц`));
      pins.append(p);
      drawPin(cv, d.iq || 1000 + d.frame_idx);
      PF.forEach(pf => pf.classList.remove('is-at')); PF[d.frame_idx].classList.add('is-at');
      railAt(d.frame_idx, true); flag(`Відбиток, кадр ${d.frame_idx + 1}`);
      await wait(n < 2 ? 600 : 360);
    }
    await wait(500);
    const slate = panel.querySelector('[data-slate]');
    slate.classList.remove('is-hidden');
    await tween(700, p => { slate.style.clipPath = `polygon(0 0, calc(${p * 100}% - 2.2rem) 0, ${p * 100}% 2.2rem, ${p * 100}% 100%, 0 100%)`; });
    slate.style.clipPath = '';
  },

  async answer(panel, { wait, tween, instant }) {
    PF.forEach(pf => pf.classList.remove('is-at', 'is-pick'));
    railBands('votes');
    const T1 = REC.tracks[0];
    const from = railX;
    tween(1600, p => { railAt(from + ((N - 1) / 2 - from) * p); }, ease.inOut);
    flag(`Трек 1: ${nOf(T1.n_frames, 'кадр', 'кадри', 'кадрів')}`);
    const sheet = panel.querySelector('.psheet'), model = panel.querySelector('[data-model]');
    if (instant) return;
    sheet.animate([{ transform: 'translateY(2.5rem)', opacity: 0 }, { transform: 'none', opacity: 1 }], { duration: 900, easing: 'cubic-bezier(.16,1,.3,1)', fill: 'backwards' });
    model.style.clipPath = 'inset(0 100% 0 0)';
    await wait(450);
    await tween(1100, p => { model.style.clipPath = `inset(0 ${100 - p * 100}% 0 0)`; });
    model.style.clipPath = '';
  },
};

// ---------- boot ----------
if (REAL) $('.pfoot p').innerHTML = `Кадри, рамки й треки справжні: запис ${SAMPLE.record_id} з RFUAV, етапи 1–4 прораховано на ноутбуці. ${VERDICT ? 'Голоси й відповідь дала модель із замороженими вагами, відсотки з журналу прогонів на Kaggle.' : 'Цифри кроків 5–7 з журналу прогонів на Kaggle.'} <a href="index.html">Покроковий перегляд</a> показує те саме з поясненнями.`;
buildTapes();
buildRail();
go(0);
requestAnimationFrame(tick);
document.fonts?.ready.then(() => railAt(railX));
