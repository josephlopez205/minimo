// "Body of light": a figure of exactly 561 points that becomes 60 as the page scrolls.
// The poses are drawn by hand from joint angles. They are an illustration, not recorded motion.
const TOTAL = 561, KEPT = 60;
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
let canvas = document.getElementById('figure'); const count = document.getElementById('count'), acts = [...document.querySelectorAll('#acts li')];
const { sin, cos, PI, max, min } = Math, clamp = (v) => min(1, max(0, v)), ease = (t) => t * t * (3 - 2 * t);

/* ---------- skeleton: x forward, y up, z to the side ---------- */
const J = ['pelvis', 'chest', 'neck', 'head', 'shL', 'elL', 'haL', 'shR', 'elR', 'haR', 'hiL', 'knL', 'anL', 'toL', 'hiR', 'knR', 'anR', 'toR'];
const id = Object.fromEntries(J.map((n, i) => [n, i]));
const BONES = [['pelvis', 'chest', .135, 95], ['chest', 'neck', .125, 52], ['neck', 'head', .05, 10], ['head', 'head', .115, 62], ['shL', 'shR', .06, 28], ['hiL', 'hiR', .085, 22],
  ['shL', 'elL', .043, 27], ['elL', 'haL', .034, 25], ['shR', 'elR', .043, 27], ['elR', 'haR', .034, 25], ['hiL', 'knL', .068, 47], ['knL', 'anL', .046, 36], ['anL', 'toL', .03, 11], ['hiR', 'knR', .068, 47], ['knR', 'anR', .046, 36], ['anR', 'toR', .03, 11]];

function pose(kind, t, out) {
  const w = t * 2 * PI / 1.15, set = (n, x, y, z) => { const i = id[n] * 3; out[i] = x; out[i + 1] = y; out[i + 2] = z; };
  let lean = .05, bob = 0, leg = () => [0, .04, 0], arm = () => [0, .2];
  if (kind === 0) { leg = (p) => [.43 * sin(p) + .05, .1 + .95 * max(0, cos(p - .25)) ** 1.4, .1]; arm = (p) => [-.5 * sin(p), .42]; bob = .015 * cos(2 * w); }
  if (kind === 1) { lean = .2; leg = (p) => [.42 * sin(p) + .42, .3 + 1.05 * max(0, cos(p - .2)), 0]; arm = (p) => [-.5 * sin(p), .75]; }
  if (kind === 2) { lean = -.04; leg = (p) => [.26 * sin(p) + .16, .26 + .8 * max(0, cos(p - .1)), -.25]; arm = (p) => [-.32 * sin(p) + .05, .5]; }
  if (kind === 3) { lean = -.02 + .015 * sin(t); leg = () => [1.5, 1.5, 0]; arm = () => [.5, .95]; }
  if (kind === 4 || kind === 5) { lean = .02 + .012 * sin(t * 1.3); leg = () => [.02, .04, 0]; arm = () => [.03, .14]; }
  const feet = [];
  for (const [s, z, p] of [['L', .095, w], ['R', -.095, w + PI]]) {
    const [h, k, f] = leg(p), kx = .45 * sin(h), ky = -.45 * cos(h), ax = kx + .43 * sin(h - k), ay = ky - .43 * cos(h - k);
    feet.push([s, z, kx, ky, ax, ay, h - k, f]);
  }
  const ground = min(...feet.map((q) => q[5])), py = -ground + .07 + bob;      // the lower foot rests on the floor
  set('pelvis', 0, py, 0);
  for (const [s, z, kx, ky, ax, ay, a, f] of feet) {
    set('hi' + s, 0, py, z); set('kn' + s, kx, py + ky, z); set('an' + s, ax, py + ay, z);
    const lift = min(0, a) * .6 + f * .3; set('to' + s, ax + .17 * cos(lift), py + ay + .17 * sin(lift) - .025, z);
  }
  const at = (l) => [l * sin(lean), py + l * cos(lean)], c = at(.33), n = at(.53), h = at(.71);
  set('chest', c[0], c[1], 0); set('neck', n[0], n[1], 0); set('head', h[0] + .02, h[1], 0);
  for (const [s, z, p] of [['L', .185, w], ['R', -.185, w + PI]]) {
    const [a, e] = arm(p), q = at(.49), ex = q[0] + .29 * sin(a), ey = q[1] - .29 * cos(a);
    set('sh' + s, q[0], q[1], z); set('el' + s, ex, ey, z * 1.12); set('ha' + s, ex + .26 * sin(a + e), ey - .26 * cos(a + e), z * 1.05);
  }
  if (kind === 5) for (let i = 0; i < J.length; i++) { const x = out[i * 3], y = out[i * 3 + 1]; out[i * 3] = .85 - y; out[i * 3 + 1] = .16 + x; }
  return out;
}

/* ---------- which point sits where on the body ---------- */
let seed = 7; const random = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
const points = [], keptPerBone = [8, 5, 1, 6, 3, 2, 3, 3, 3, 3, 5, 4, 2, 5, 5, 2];        // adds up to 60
BONES.forEach(([a, b, r, n], k) => {
  for (let i = 0; i < n; i++) {
    const kept = i < keptPerBone[k], along = kept ? (i + .5) / keptPerBone[k] : random(), v = 2 * random() - 1, a1 = random() * 2 * PI;
    points.push({ a: id[a] * 3, b: id[b] * 3, along, r: r * (.72 + .28 * random()), ball: a === b, kept, x: Math.sqrt(1 - v * v) * cos(a1), y: Math.sqrt(1 - v * v) * sin(a1), z: v,
      ca: cos(a1), sa: sin(a1), wait: random() * .55, dx: random() * 2.6 - 1.7, dy: random() * 1.9 - .35, dz: random() * 2.4 - 1.2, tw: random() * 6.3 });
  }
});
if (points.length !== TOTAL || points.filter((p) => p.kept).length !== KEPT) throw new Error('The figure must have 561 points and keep 60.');

const position = new Float32Array(TOTAL * 3), tint = new Float32Array(TOTAL * 4), size = new Float32Array(TOTAL);
const from = new Float32Array(J.length * 3), to = new Float32Array(J.length * 3), body = new Float32Array(J.length * 3);

function place(t, squeeze, kindA, kindB, blend, dim, age = 9) {      // age: seconds since the page opened
  pose(kindA, t, from); pose(kindB, t, to);
  for (let i = 0; i < body.length; i++) body[i] = from[i] + (to[i] - from[i]) * blend;
  points.forEach((p, i) => {
    const ax = body[p.a], ay = body[p.a + 1], az = body[p.a + 2], ux = body[p.b] - ax, uy = body[p.b + 1] - ay, uz = body[p.b + 2] - az;
    let x, y, z; const tight = p.kept ? 1 - .55 * squeeze : 1, r = p.r * tight;
    if (p.ball) { x = ax + p.x * r; y = ay + p.y * r * 1.18; z = az + p.z * r; } else {
      // A ring around the bone: two directions at right angles to it.
      const l = Math.hypot(ux, uy, uz) || 1, side = Math.abs(uz / l) > .7, nx = side ? 1 : -uy / l, ny = side ? 0 : ux / l, wide = side ? .7 : 1.15;
      x = ax + ux * p.along + nx * p.ca * r; y = ay + uy * p.along + ny * p.ca * r + (side ? p.sa * r : 0); z = az + uz * p.along + (side ? 0 : p.sa * r * wide);
    }
    const flicker = .85 + .15 * sin(t * 2.1 + p.tw); let alpha = .82 * flicker, warm = 0, s = .021;
    if (p.kept) { warm = ease(squeeze); alpha = (.82 + .18 * warm) * flicker; s += .023 * warm; } else {
      const go = ease(clamp((squeeze - p.wait) / .45)); x += p.dx * go; y += p.dy * go; z += p.dz * go; alpha *= 1 - go; s *= 1 + go * .4;
    }
    if (age < 2.4) {                    // the points fly together to form the body
      const away = 1 - ease(clamp((age - p.wait * 1.6) / 1.4)); x += p.dx * 1.5 * away; y += p.dy * 1.5 * away; z += p.dz * 1.5 * away; alpha *= 1 - away;
    }
    position.set([x, y, z], i * 3); tint.set([.86 + .14 * warm, .91 - .19 * warm, 1 - .65 * warm, alpha * dim], i * 4); size[i] = s;
  });
}

/* ---------- scroll ---------- */
const progress = (el) => { const r = el.getBoundingClientRect(); return clamp(-r.top / max(1, r.height - innerHeight)); };
const squeezeEl = document.getElementById('squeeze'), movesEl = document.getElementById('moves'), proofEl = document.getElementById('proof'), closeEl = document.getElementById('close');
function scene() {
  const squeeze = clamp(progress(squeezeEl) * 1.25 - .08), m = progress(movesEl) * 6, k = min(5, Math.floor(m)), into = m - k;
  const kindA = k, kindB = min(5, k + 1), blend = k < 5 ? ease(clamp((into - .72) / .28)) : 0;
  const covered = clamp(1 - proofEl.getBoundingClientRect().top / innerHeight), back = clamp(1 - closeEl.getBoundingClientRect().top / innerHeight);
  return { squeeze, kindA: back > .02 ? 0 : kindA, kindB: back > .02 ? 0 : kindB, blend: back > .02 ? 0 : blend, dim: max(1 - .86 * covered, back), active: blend > .5 ? kindB : kindA };
}
function words(s) {
  count.textContent = Math.round(TOTAL - (TOTAL - KEPT) * s.squeeze); acts.forEach((li, i) => li.classList.toggle('on', i === s.active));
}

/* ---------- drawing without WebGL ---------- */
function flat() {
  place(.3, 0, 0, 0, 0, 1); const c = canvas.getContext('2d'), w = canvas.width = innerWidth, h = canvas.height = innerHeight, narrow = w < 861, u = h * (narrow ? .25 : .42);
  c.fillStyle = '#dce8ff'; for (let i = 0; i < TOTAL; i++) { c.globalAlpha = tint[i * 4 + 3]; c.beginPath(); c.arc(w * (narrow ? .5 : .72) + (position[i * 3] * .85 + position[i * 3 + 2] * .5) * u, h * (narrow ? .5 : .88) - position[i * 3 + 1] * u, h * .0032, 0, 7); c.fill(); }
  addEventListener('scroll', () => { const s = scene(); if (!still) words(s); canvas.style.opacity = s.dim; }, { passive: true });
  document.body.dataset.ready = 'flat';
}

/* ---------- WebGL ---------- */
async function start() {
  const T = await import('./vendor/three.min.js');
  const gl = new T.WebGLRenderer({ canvas, antialias: false, alpha: true, powerPreference: 'low-power' });
  const world = new T.Scene(), camera = new T.PerspectiveCamera(32, 1, .1, 60), rig = new T.Group(); world.add(rig);
  const g = new T.BufferGeometry(), attr = (n, a, k) => { const b = new T.BufferAttribute(a, k); b.setUsage(T.DynamicDrawUsage); g.setAttribute(n, b); return b; };
  const live = [attr('position', position, 3), attr('tint', tint, 4), attr('size', size, 1)];
  const material = new T.ShaderMaterial({ transparent: true, depthWrite: false, blending: T.AdditiveBlending, uniforms: { scale: { value: 1 } },
    vertexShader: 'attribute vec4 tint; attribute float size; uniform float scale; varying vec4 v; void main(){ v=tint; vec4 p=modelViewMatrix*vec4(position,1.); gl_Position=projectionMatrix*p; gl_PointSize=size*scale*3.2/-p.z; }',
    fragmentShader: 'varying vec4 v; void main(){ float d=length(gl_PointCoord-.5)*2.; float core=smoothstep(.42,.24,d); float glow=pow(max(0.,1.-d),2.6)*.55; gl_FragColor=vec4(v.rgb,(core+glow)*v.a); }' });
  const cloud = new T.Points(g, material); cloud.frustumCulled = false; rig.add(cloud);
  // Floor lines slide under the feet, and tilt into a slope for stairs.
  const LINES = 26, floor = new Float32Array(LINES * 6), fg = new T.BufferGeometry(); fg.setAttribute('position', new T.BufferAttribute(floor, 3));
  const fm = new T.LineBasicMaterial({ color: 0x7f8db0, transparent: true, opacity: .2 }), lines = new T.LineSegments(fg, fm); lines.frustumCulled = false; rig.add(lines);
  let slide = 0, slope = 0, speed = 1, aimX = 0, aimY = 0, turnX = 0, turnY = 0, last = 0, clock = .3, shown = null, narrow = false, age = 0, ticket = 0;
  function resize() {
    narrow = innerWidth < 861; gl.setPixelRatio(min(devicePixelRatio || 1, 1.75)); gl.setSize(canvas.clientWidth, canvas.clientHeight, false);
    camera.aspect = canvas.clientWidth / canvas.clientHeight; camera.position.set(0, 1.05, narrow ? 7.4 : 4.55); camera.lookAt(0, narrow ? .35 : .93, 0); camera.updateProjectionMatrix();
    // Move the picture, not the figure, so that the perspective stays centered on it.
    if (narrow) camera.clearViewOffset(); else camera.setViewOffset(innerWidth, canvas.clientHeight, -innerWidth * .2, 0, innerWidth, canvas.clientHeight);
    material.uniforms.scale.value = canvas.height / (2 * Math.tan(16 * PI / 180));
  }
  const MOVE = [1, .7, .7, 0, 0, 0], TILT = [0, .5, -.5, 0, 0, 0];
  function frame(now) {
    const dt = min(.05, (now - last) / 1000 || 0); last = now; clock += dt; age += dt;
    const want = scene(); if (!shown) shown = { ...want };
    const k = 1 - Math.exp(-dt * 9); shown.squeeze += (want.squeeze - shown.squeeze) * k; shown.dim += (want.dim - shown.dim) * k;
    Object.assign(shown, { kindA: want.kindA, kindB: want.kindB, blend: want.blend, active: want.active }); words({ ...shown, squeeze: Math.abs(want.squeeze - shown.squeeze) < .002 ? want.squeeze : shown.squeeze });
    draw(shown, dt);
    ticket = requestAnimationFrame(frame);
  }
  function draw(s, dt) {
    place(clock, s.squeeze, s.kindA, s.kindB, s.blend, s.dim, still ? 9 : age); live.forEach((a) => { a.needsUpdate = true; });
    speed = MOVE[s.kindA] + (MOVE[s.kindB] - MOVE[s.kindA]) * s.blend; slope = TILT[s.kindA] + (TILT[s.kindB] - TILT[s.kindA]) * s.blend;
    slide = (slide + dt * speed * 1.25) % .32;
    for (let i = 0; i < LINES; i++) { const x = (i - LINES / 2) * .32 - slide; const y = x * slope; floor.set([x, y, -.75, x, y, .75], i * 6); }
    fg.attributes.position.needsUpdate = true; fm.opacity = .2 * s.dim;
    turnX += (aimX - turnX) * min(1, dt * 3); turnY += (aimY - turnY) * min(1, dt * 3);
    rig.rotation.set(turnY * .1, -.62 + turnX * .5 + s.squeeze * .25, 0); gl.render(world, camera);
  }
  resize();
  if (still) { // no movement: the figure switches once from 561 points to 60
    const once = () => { const small = squeezeEl.getBoundingClientRect().top < innerHeight / 2; count.textContent = small ? KEPT : TOTAL; draw({ squeeze: +small, kindA: 0, kindB: 0, blend: 0, dim: scene().dim }, 0); };
    once(); addEventListener('resize', () => { resize(); once(); }); addEventListener('scroll', once, { passive: true }); }
  else {
    addEventListener('resize', resize);
    addEventListener('pointermove', (e) => { aimX = e.clientX / innerWidth - .5; aimY = e.clientY / innerHeight - .5; }, { passive: true });
    document.addEventListener('visibilitychange', () => { cancelAnimationFrame(ticket); if (!document.hidden) { last = performance.now(); ticket = requestAnimationFrame(frame); } });
    canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); canvas.style.display = 'none'; });
    ticket = requestAnimationFrame(frame);
  }
  document.body.dataset.ready = 'yes';
}
const probe = document.createElement('canvas');
if (probe.getContext('webgl2')) start().catch((e) => {
  console.error(e); const fresh = canvas.cloneNode(); canvas.replaceWith(fresh); canvas = fresh; flat();      // a used canvas cannot switch to 2D
}); else flat();
if (!still) new IntersectionObserver((seen, watch) => seen.forEach((e) => { if (e.isIntersecting) { e.target.classList.add('grow'); watch.disconnect(); } }), { threshold: .4 }).observe(document.querySelector('.pair'));
