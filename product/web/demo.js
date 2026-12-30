import { $, N, NAMES, Encoder, bytes, getArray, getJSON, post } from './common.js';

const VERSION = (await (await fetch('/health')).json()).model_version;
const encoder = await Encoder.load();
const people = await getJSON('replay.json');
const site = await getJSON('site.json');

/* ---------- drawing ---------- */
function fit(canvas) {
  const ratio = Math.min(devicePixelRatio || 1, 2), w = canvas.clientWidth, h = +canvas.dataset.h || (canvas.dataset.h = canvas.height);
  canvas.width = w * ratio; canvas.height = h * ratio; canvas.style.height = h + 'px';
  const c = canvas.getContext('2d'); c.scale(ratio, ratio); return [c, w, +h];
}
const mix = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));
function color(v) { const t = Math.min(Math.abs(v), 1); return `rgb(${mix([35, 41, 54], v < 0 ? [51, 140, 237] : [231, 102, 36], Math.sqrt(t))})`; }
function cells(canvas, values, columns, scale) {
  const [c, w, h] = fit(canvas), rows = Math.ceil(values.length / columns), cw = w / columns, ch = h / rows;
  values.forEach((v, i) => { c.fillStyle = color(v / scale); c.fillRect((i % columns) * cw + .5, Math.floor(i / columns) * ch + .5, cw - 1.2, ch - 1.2); });
}
function trace(acc, k) {
  const [c, w, h] = fit($('#trace')), first = k * 192, y = (g) => h / 2 - g * h / 4.4;
  c.strokeStyle = '#252a35'; c.beginPath(); c.moveTo(0, h / 2); c.lineTo(w, h / 2); c.stroke();
  ['#338ced', '#e76624', '#00a888'].forEach((col, a) => {
    c.strokeStyle = col; c.lineWidth = 2; c.beginPath();
    for (let i = 0; i < 64; i++) c.lineTo(i * (w - 20) / 63, y(acc[first + i * 3 + a] / 1000));
    c.stroke(); c.fillStyle = '#a9adb8'; c.font = '12px system-ui';
    c.fillText('xyz'[a], w - 12, Math.max(12, Math.min(h - 4, y(acc[first + 63 * 3 + a] / 1000) + 4)));
  });
}

/* ---------- replay ---------- */
let person, X, A, k = 0, shown = 0, played = 0,          // k: next window to send, shown: window on screen
  right = 0, playing = false, timer, run = 0;
const who = $('#who'), scores = site.final.f1_per_volunteer;
people.forEach((p) => who.add(new Option(`Volunteer ${p.id} (macro-F1 ${scores[p.id].toFixed(3)})`, p.id)));

async function choose() {
  X = undefined; k = 0; pause(); const mine = ++run;
  person = people.find((p) => p.id === +who.value);
  const files = await Promise.all([getArray(`features_${person.id}.bin`, Float32Array), getArray(`acc_${person.id}.bin`, Int16Array)]);
  if (mine !== run) return;
  [X, A] = files; restart(); $('#guess').textContent = 'Ready';
  $('#conf').textContent = 'Press play to begin'; $('#meter').style.width = 0; $('#verdict').textContent = ''; count(); draw();
}
const features = (i) => X.subarray(i * N, (i + 1) * N);
function restart() { k = shown = played = right = 0; $('#history').replaceChildren(); }
function draw() {
  if (!X) return;
  const x = features(shown), z = encoder.encode(x);
  trace(A, shown); cells($('#full'), Array.from(x), 33, 1); cells($('#small'), z, 6, 3);
  $('#where').textContent = `Window ${shown + 1} of ${person.windows}`; return z;
}
function count() {
  $('#sent').textContent = bytes(played * encoder.d * 4); $('#would').textContent = bytes(played * N * 4);
  $('#score').textContent = played ? `${right} of ${played} correct` : 'Nothing played yet';
}
function show(answer, truth) {
  const ok = answer.activity === truth;
  $('#guess').textContent = NAMES[answer.activity]; $('#meter').style.width = `${answer.confidence * 100}%`;
  $('#conf').textContent = `${(answer.confidence * 100).toFixed(0)}% confidence`;
  $('#verdict').innerHTML = ok ? '<span class="yes">✓ Correct</span>' : `<span class="no">✗ Wrong.</span> The person was ${NAMES[truth].toLowerCase()}.`;
}
function tally(answer, truth) {
  const ok = answer.activity === truth, i = document.createElement('i');
  if (!ok) i.className = 'miss'; $('#history').append(i); played++; right += ok;
}
async function step() {
  const mine = ++run, began = performance.now(); shown = k;
  const z = draw(), truth = person.truth[k];
  try {
    const answer = await post('/predict', { model_version: VERSION, values: z });
    if (mine !== run) return;
    show(answer, truth); tally(answer, truth); count(); k++;
  } catch (e) { if (mine === run) { pause(); $('#verdict').textContent = `Could not reach the server. ${e.message}`; } return; }
  if (k >= person.windows) pause();
  if (playing) timer = setTimeout(step, Math.max(0, 1280 / +$('#speed').value - (performance.now() - began)));
}
function pause() { playing = false; clearTimeout(timer); $('#play').textContent = person && k >= person.windows ? 'Play again' : 'Play'; }
$('#play').onclick = () => {
  if (playing) return pause();
  if (!X) return;
  if (k >= person.windows) restart();
  playing = true; $('#play').textContent = 'Pause'; step();
};
$('#jump').onclick = async () => {           // send the remaining windows in one batch, stop at the first wrong one
  if (!X) return; pause(); const mine = ++run, windows = [];
  for (let i = k; i < person.windows; i++) windows.push(encoder.encode(features(i)));
  if (!windows.length) { $('#verdict').textContent = 'That was the last window. Press play to start again.'; return; }
  try {
    const { predictions } = await post('/predict/batch', { model_version: VERSION, windows });
    if (mine !== run) return;
    const j = predictions.findIndex((p, i) => p.activity !== person.truth[k + i]), last = j < 0 ? predictions.length - 1 : j;
    for (let i = 0; i <= last; i++) tally(predictions[i], person.truth[k + i]);
    shown = k + last; k = shown + 1; draw(); show(predictions[last], person.truth[shown]); count(); pause();
    if (j < 0) $('#verdict').textContent = 'No more mistakes for this person.';
  } catch (e) { if (mine === run) $('#verdict').textContent = e.message; }
};
who.onchange = () => choose().catch((e) => { $('#verdict').textContent = e.message; });
addEventListener('resize', draw);
document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });

/* ---------- upload ---------- */
const message = $('#message'); let coded = [], answers = [];
export function parse(text) {
  const lines = text.replace(/^\uFEFF/, '').split(/\r?\n/).map((t) => t.trim()).filter(Boolean);
  if (!lines.length) throw new Error('The file is empty.');
  let first = 1; const head = lines[0].split(',');
  if (head.some((t) => t.trim() && Number.isNaN(Number(t))) && head.every((t) => Number.isNaN(Number(t)) || !t.trim())) { lines.shift(); first = 2; }
  if (!lines.length) throw new Error('The file has a header but no windows.');
  if (lines.length > 1000) throw new Error(`The file has ${lines.length.toLocaleString('en')} windows. The limit is 1,000.`);
  let outside = 0;
  const rows = lines.map((line, r) => {
    const cell = line.split(',');
    if (cell.length !== N) throw new Error(`Row ${r + first} has ${cell.length} columns. Each row needs ${N}.`);
    return Float32Array.from(cell, (t, c) => {
      const v = t.trim() === '' ? NaN : Number(t);
      if (!Number.isFinite(v)) throw new Error(`Row ${r + first}, column ${c + 1} is ${t.trim() ? `"${t.trim().slice(0, 20)}", not a number` : 'empty'}.`);
      if (Math.abs(v) > 1.0001) outside++;
      return v;
    });
  });
  return { rows, outside };
}
async function handle(text) {
  $('#results').hidden = true; message.className = ''; message.textContent = 'Working…';
  try {
    const { rows, outside } = parse(text);
    coded = rows.map((x) => encoder.encode(x));
    answers = (await post('/predict/batch', { model_version: VERSION, windows: coded })).predictions;
    message.textContent = outside ? `Warning: ${outside.toLocaleString('en')} values lie outside −1 to 1. The model expects the data set's scaling, so these predictions may be meaningless.` : '';
    $('#count').textContent = `${rows.length.toLocaleString('en')} windows, ${bytes(rows.length * N * 4)} down to ${bytes(rows.length * encoder.d * 4)}`;
    $('#rows').replaceChildren(...answers.slice(0, 100).map((a, i) => {
      const tr = document.createElement('tr');
      [i + 1, NAMES[a.activity], `${(a.confidence * 100).toFixed(1)}%`].forEach((t, c) => { const td = tr.insertCell(); td.textContent = t; if (c === 2) td.className = 'num'; });
      return tr;
    }));
    $('#more').textContent = answers.length > 100 ? 'Showing the first 100. The download has all of them.' : '';
    $('#results').hidden = false;
  } catch (e) { message.className = 'no'; message.textContent = e.message; }
}
const read = (file) => file && (file.size > 20e6 ? (message.className = 'no', message.textContent = 'The file is larger than 20 MB.') : file.text().then(handle));
$('#file').onchange = (e) => { read(e.target.files[0]); e.target.value = ''; };
$('#sample').onclick = async () => handle(await (await fetch('/static/data/sample.csv')).text());
const drop = $('#drop');
['dragover', 'dragleave', 'drop'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.toggle('over', t === 'dragover'); if (t === 'drop') read(e.dataTransfer.files[0]); }));
function save(name, text) {
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([text], { type: 'text/csv' })); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
$('#saveSmall').onclick = () => save('minimo-compressed.csv', [coded[0].map((_, i) => `z${i + 1}`).join(','), ...coded.map((z) => z.join(','))].join('\n'));
$('#savePred').onclick = () => save('minimo-predictions.csv', ['window,activity,confidence', ...answers.map((a, i) => `${i + 1},${a.activity},${a.confidence}`)].join('\n'));

await choose(); document.body.dataset.ready = 'yes';
