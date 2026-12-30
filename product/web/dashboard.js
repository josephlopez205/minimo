import { $, N, bytes, getJSON } from './common.js';

const site = await getJSON('site.json');
const curve = site.curve.logreg, base = site.baseline.logreg, D = curve.map((r) => r.d);
const usd = (v) => `${v < 0 ? '−' : ''}$${Math.abs(v).toLocaleString('en', { maximumFractionDigits: Math.abs(v) < 10 ? 2 : 0 })}`;
const FIELDS = Object.keys(site.defaults);

/* Same arithmetic as product/economics.py */
const windowsPerMonth = (hours) => 3600 / 1.28 * hours * 30;
function money(d, loss, p) {
  const gb = (values) => values * 4 * windowsPerMonth(p.hours_per_day) / 1e9;
  const price = p.transfer_price + p.storage_price * p.months_kept;
  const saving = p.users * (gb(N) - gb(d)) * price;
  const wrong = p.users * windowsPerMonth(p.hours_per_day) * Math.max(loss, 0);
  return { saving, wrong, errors: wrong * p.cost_per_wrong_window, net: saving - p.running_cost - wrong * p.cost_per_wrong_window,
    even: wrong > 0 ? (saving - p.running_cost) / wrong : null, price, gb };
}

/* ---------- small SVG helpers ---------- */
const NS = 'http://www.w3.org/2000/svg';
function el(parent, tag, attrs = {}, text) {
  const e = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text; parent.append(e); return e;
}
const chart = (host, w, h, label) => { host.replaceChildren(); return el(host, 'svg', { viewBox: `0 0 ${w} ${h}`, width: '100%', role: 'img', 'aria-label': label }); };
const tip = document.createElement('div'); tip.className = 'tip'; tip.hidden = true; document.body.append(tip);
function hover(node, text) {
  node.addEventListener('pointermove', (e) => { tip.hidden = false; tip.textContent = text; tip.style.left = `${Math.min(e.clientX + 14, innerWidth - 190)}px`; tip.style.top = `${e.clientY + 14}px`; });
  node.addEventListener('pointerleave', () => { tip.hidden = true; });
}

/* ---------- accuracy curve ---------- */
let marker, markerText;
function drawCurve() {
  const W = Math.max(330, $('#curve').clientWidth), H = 300, L = 46, R = W - 14, T = 14, B = H - 38;
  const x = (d) => L + 8 + (Math.log(d) - Math.log(5)) / Math.log(60) * (R - L - 16), y = (v) => B - (v - .74) / .26 * (B - T);
  const s = chart($('#curve'), W, H, 'Macro-F1 rises with the number of values kept and levels off near 150');
  for (const v of [.75, .8, .85, .9, .95, 1]) { el(s, 'line', { x1: L, x2: R, y1: y(v), y2: y(v), stroke: '#252a35' }); el(s, 'text', { x: L - 8, y: y(v) + 4, 'text-anchor': 'end' }, v.toFixed(2)); }
  for (const d of [5, 10, 20, 50, 100, 300]) el(s, 'text', { x: x(d), y: B + 18, 'text-anchor': 'middle' }, d);
  el(s, 'text', { x: (L + R) / 2, y: H - 3, 'text-anchor': 'middle' }, 'values kept (log scale)');
  el(s, 'path', { fill: '#338ced', opacity: .15, d: 'M' + curve.map((r) => `${x(r.d)},${y(r.f1 + r.sd)}`).join('L') + 'L' + [...curve].reverse().map((r) => `${x(r.d)},${y(r.f1 - r.sd)}`).join('L') + 'Z' });
  el(s, 'line', { x1: L, x2: R, y1: y(base.f1), y2: y(base.f1), stroke: '#a9adb8', 'stroke-dasharray': '5 4' });
  el(s, 'text', { x: L + 6, y: y(base.f1) - 7 }, `all 561 features: ${base.f1.toFixed(3)}`);
  el(s, 'path', { fill: 'none', stroke: '#338ced', 'stroke-width': 2, d: 'M' + curve.map((r) => `${x(r.d)},${y(r.f1)}`).join('L') });
  marker = el(s, 'g', { 'pointer-events': 'none' }); el(marker, 'line', { y1: T, y2: B, stroke: '#ffb454' }); el(marker, 'circle', { r: 6, fill: '#ffb454', stroke: '#10131a', 'stroke-width': 2 });
  markerText = el(s, 'text', { class: 'strong', 'pointer-events': 'none' });
  curve.forEach((r, i) => {
    el(s, 'circle', { cx: x(r.d), cy: y(r.f1), r: 4, fill: '#338ced' });
    const hit = el(s, 'circle', { cx: x(r.d), cy: y(r.f1), r: 14, fill: 'transparent', style: 'cursor:pointer' });
    hover(hit, `${r.d} values\nmacro-F1 ${r.f1.toFixed(3)} ± ${r.sd.toFixed(3)}`); hit.addEventListener('click', () => { slider.value = i; update(); });
  });
  s.append(marker, markerText);              // keep the marker above the points
  drawCurve.move = (r) => {
    marker.children[0].setAttribute('x1', x(r.d)); marker.children[0].setAttribute('x2', x(r.d)); marker.children[1].setAttribute('cx', x(r.d)); marker.children[1].setAttribute('cy', y(r.f1));
    const left = x(r.d) > W - 130; markerText.setAttribute('x', x(r.d) + (left ? -10 : 10)); markerText.setAttribute('text-anchor', left ? 'end' : 'start'); markerText.setAttribute('y', B - 10);
    markerText.textContent = `${r.d}: ${r.f1.toFixed(3)}`;
  };
}

/* ---------- controls ---------- */
const slider = $('#d'); slider.max = D.length - 1; slider.value = D.indexOf(site.d);
$('#ticks').append(...D.map((d) => Object.assign(document.createElement('span'), { textContent: d })));
FIELDS.forEach((f) => { $(`#${f}`).value = site.defaults[f]; $(`#${f}`).addEventListener('input', update); });
slider.addEventListener('input', update);
const mark = (ok, yes, no) => `<span class="${ok ? 'yes' : 'no'}">${ok ? '✓ ' + yes : '✗ ' + no}</span>`;

function update() {
  const r = curve[+slider.value], loss = base.f1 - r.f1, cut = 1 - r.d / N;
  const p = Object.fromEntries(FIELDS.map((f) => [f, Math.max(0, Number($(`#${f}`).value) || 0)])); p.hours_per_day = Math.min(24, p.hours_per_day);
  const m = money(r.d, loss, p);
  slider.setAttribute('aria-valuetext', `${r.d} values`);
  $('#dNow').textContent = r.d; $('#f1').textContent = r.f1.toFixed(3); $('#sd').textContent = `± ${r.sd.toFixed(3)} over folds`;
  const shown = Math.abs(loss) < .0005 ? '0.000' : (loss > 0 ? '−' : '+') + Math.abs(loss).toFixed(3);
  $('#change').textContent = shown; $('#limit').innerHTML = mark(loss <= .02, 'within the 0.02 limit', 'over the 0.02 limit');
  $('#cut').textContent = `${(cut * 100).toFixed(0)}%`; $('#cutOk').innerHTML = mark(cut >= .8, 'meets the 80% target', 'below the 80% target');
  $('#gb').textContent = bytes(m.gb(r.d) * 1e9); $('#gbFull').textContent = `instead of ${bytes(m.gb(N) * 1e9)}`;
  $('#net').textContent = usd(m.net); $('#net').className = `big ${m.net > 0 ? 'yes' : 'no'}`;
  $('#saving').textContent = usd(m.saving); $('#running').textContent = usd(-p.running_cost); $('#errors').textContent = usd(-m.errors);
  $('#even').textContent = m.even === null ? 'No measurable loss at this setting, so wrong predictions add no cost here.'
    : m.even <= 0 ? 'The saving does not cover the running cost, whatever a mistake costs.'
      : `Worth it only if a wrong window costs you less than $${(m.even * 1e6).toFixed(0)} per million.`;
  const z = site.compression, line = (name, b, note) => [name, bytes(b / 4 * m.gb(1) * 1e9), usd(p.users * m.gb(1) * b / 4 * m.price), note];
  $('#alternatives').replaceChildren(...[
    line('All 561 features', z.raw_bytes, 'No loss'),
    line('All features, ordinary compression', z.raw_gzip_batch, `No loss. gzip saves only ${(100 - z.raw_gzip_batch / z.raw_bytes * 100).toFixed(0)}% on this data`),
    line(`Minimo, ${r.d} values`, r.d * 4, `Macro-F1 change of ${shown}. The values can be used for retraining`),
    line('Only the activity label', 1, 'No loss and the least data, but nothing to retrain on'),
  ].map((cellsOf) => { const tr = document.createElement('tr'); cellsOf.forEach((t, i) => { const td = tr.insertCell(); td.textContent = t; if (i === 1 || i === 2) td.className = 'num'; }); return tr; }));
  drawCurve.move(r);
}

/* ---------- final model ---------- */
function drawPeople() {
  const rows = Object.entries(site.final.f1_per_volunteer).sort((a, b) => a[1] - b[1]), W = Math.max(300, $('#people').clientWidth), H = rows.length * 28 + 62, L = 96, R = W - 14;
  const x = (v) => L + (v - .78) / .22 * (R - L), s = chart($('#people'), W, H, 'Macro-F1 for each test volunteer with 60 values and with 561');
  el(s, 'rect', { x: L, y: 4, width: 10, height: 10, fill: '#a9adb8' }); el(s, 'text', { x: L + 15, y: 14 }, '561 features'); el(s, 'circle', { cx: L + 107, cy: 9, r: 5.5, fill: '#ffb454' }); el(s, 'text', { x: L + 117, y: 14 }, '60 values');
  for (const v of [.8, .85, .9, .95, 1]) { el(s, 'line', { x1: x(v), x2: x(v), y1: 24, y2: H - 28, stroke: v === .8 ? '#ff7d70' : '#252a35', 'stroke-dasharray': v === .8 ? '4 3' : '' }); el(s, 'text', { x: x(v), y: H - 10, 'text-anchor': 'middle' }, v === .8 ? 'floor 0.80' : v.toFixed(2)); }
  rows.forEach(([id, v], i) => {
    const y = 40 + i * 28, full = site.full.f1_per_volunteer[id];
    el(s, 'text', { x: 0, y: y + 4 }, `Volunteer ${id}`); el(s, 'line', { x1: x(v), x2: x(full), y1: y, y2: y, stroke: '#4a5163', 'stroke-width': 2 });
    el(s, 'rect', { x: x(full) - 5, y: y - 5, width: 10, height: 10, fill: '#a9adb8' }); el(s, 'circle', { cx: x(v), cy: y, r: 5.5, fill: '#ffb454' });
    hover(el(s, 'rect', { x: 0, y: y - 14, width: W, height: 28, fill: 'transparent' }), `Volunteer ${id}\n60 values: ${v.toFixed(3)}\n561 features: ${full.toFixed(3)}`);
  });
}
function drawCalibration() {
  const c = site.calibration, W = Math.max(300, $('#calibration').clientWidth), H = 300, L = 46, R = W - 14, T = 12, B = H - 40, x = (v) => L + v * (R - L), y = (v) => B - v * (B - T);
  const s = chart($('#calibration'), W, H, 'Share correct against stated confidence');
  for (const v of [0, .25, .5, .75, 1]) { el(s, 'line', { x1: L, x2: R, y1: y(v), y2: y(v), stroke: '#252a35' }); el(s, 'text', { x: L - 8, y: y(v) + 4, 'text-anchor': 'end' }, `${v * 100}%`); el(s, 'text', { x: x(v), y: B + 17, 'text-anchor': v === 1 ? 'end' : 'middle' }, `${v * 100}%`); }
  el(s, 'text', { x: (L + R) / 2, y: H - 4, 'text-anchor': 'middle' }, 'stated confidence'); el(s, 'line', { x1: x(0), y1: y(0), x2: x(1), y2: y(1), stroke: '#a9adb8', 'stroke-dasharray': '5 4' }); el(s, 'text', { x: x(.03), y: y(.93) }, 'dashed: perfect match');
  el(s, 'path', { fill: 'none', stroke: '#338ced', 'stroke-width': 2, d: 'M' + c.bins.map((b) => `${x(b.confidence)},${y(b.accuracy)}`).join('L') });
  c.bins.forEach((b) => hover(el(s, 'circle', { cx: x(b.confidence), cy: y(b.accuracy), r: 6, fill: '#338ced', stroke: '#10131a', 'stroke-width': 2 }), `${b.n.toLocaleString('en')} windows\nstated ${(b.confidence * 100).toFixed(0)}%\ncorrect ${(b.accuracy * 100).toFixed(0)}%`));
  $('#calText').textContent = `Measured on training volunteers, each held out in turn. The model is slightly overconfident: it states ${(c.mean_confidence * 100).toFixed(1)}% on average and is right ${(c.accuracy * 100).toFixed(1)}% of the time.`;
}
$('#curveTable').innerHTML = `<table><thead><tr><th>Values</th><th>Macro-F1</th><th>Spread</th><th>Change</th></tr></thead><tbody>${curve.map((r) => `<tr><td>${r.d}</td><td>${r.f1.toFixed(3)}</td><td>${r.sd.toFixed(3)}</td><td>${(r.f1 - base.f1).toFixed(3).replace('-0.000', '0.000').replace('-', '−')}</td></tr>`).join('')}</tbody></table>`;
$('#targets').innerHTML = site.targets.map((t) => `<tr><td>${t.measure}</td><td>${t.target}</td><td>${t.result.replace('-$', '−$')}</td><td>${mark(t.met, 'Yes', 'No')}</td></tr>`).join('');
$('#verdict').innerHTML = `<strong>Verdict: ${site.verdict}.</strong> ${site.targets.filter((t) => t.met).length} of ${site.targets.length} targets are met. One miss with a clear fix would mean "Revise", and more than one means "No-go". The net value uses the starting inputs above.`;
function all() { drawCurve(); drawPeople(); drawCalibration(); update(); }
let wait; addEventListener('resize', () => { clearTimeout(wait); wait = setTimeout(all, 120); });
all(); document.body.dataset.ready = 'yes';
