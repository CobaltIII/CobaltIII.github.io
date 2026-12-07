/* Hero portrait: a photo repainted as swirling Starry Night lines that fly in from the frame edge.
   Hover (or drag on touch screens) to reveal the photo; click or tap to repaint in the next palette. */
(() => {
"use strict";
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
const PW = 300; // analysis grid, longest side

/* ---------- small maths ---------- */
function mulberry32(a) { return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
function hash2(x, y, s) { let h = Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(s, 1442695041) | 0; h = Math.imul(h ^ (h >>> 13), 1274126177); return ((h ^ (h >>> 16)) >>> 0) / 4294967296; }
function vnoise(x, y, s) {
  const xi = Math.floor(x), yi = Math.floor(y), xf = x - xi, yf = y - yi, u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf);
  const a = hash2(xi, yi, s), b = hash2(xi + 1, yi, s), c = hash2(xi, yi + 1, s), d = hash2(xi + 1, yi + 1, s);
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}
const fbm = (x, y, s) => 0.6 * vnoise(x, y, s) + 0.3 * vnoise(x * 2.1, y * 2.1, s + 7) + 0.1 * vnoise(x * 4.3, y * 4.3, s + 13);
const clamp01 = (v) => v < 0 ? 0 : v > 1 ? 1 : v;
const smooth = (a, b, v) => { const t = clamp01((v - a) / (b - a)); return t * t * (3 - 2 * t); };
function blur(src, w, h, r, passes = 3) { // box blur x3 ~ gaussian
  let a = Float32Array.from(src), t = new Float32Array(a.length);
  for (let p = 0; p < passes; p++) {
    for (let y = 0; y < h; y++) { let acc = 0; const o = y * w;
      for (let x = -r; x <= r; x++) acc += a[o + Math.min(w - 1, Math.max(0, x))];
      for (let x = 0; x < w; x++) { t[o + x] = acc / (2 * r + 1); acc += a[o + Math.min(w - 1, x + r + 1)] - a[o + Math.max(0, x - r)]; } }
    for (let x = 0; x < w; x++) { let acc = 0;
      for (let y = -r; y <= r; y++) acc += t[Math.min(h - 1, Math.max(0, y)) * w + x];
      for (let y = 0; y < h; y++) { a[y * w + x] = acc / (2 * r + 1); acc += t[Math.min(h - 1, y + r + 1) * w + x] - t[Math.max(0, y - r) * w + x]; } }
  }
  return a;
}
const pct = (arr, q) => { const s = Float32Array.from(arr).sort(); return s[Math.floor((s.length - 1) * q)] || 1; };

/* ---------- 1. read the photo ---------- */
function analyze(img) {
  const W = img.naturalWidth || img.width, H = img.naturalHeight || img.height, sc = PW / Math.max(W, H);
  const gw = Math.max(16, Math.round(W * sc)), gh = Math.max(16, Math.round(H * sc));
  const c = document.createElement('canvas'); c.width = gw; c.height = gh;
  const x = c.getContext('2d', { willReadFrequently: true }); x.drawImage(img, 0, 0, gw, gh);
  const d = x.getImageData(0, 0, gw, gh).data, n = gw * gh;
  const gray = new Float32Array(n), rgb = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const r = d[i * 4] / 255, g = d[i * 4 + 1] / 255, b = d[i * 4 + 2] / 255;
    rgb[i * 3] = r; rgb[i * 3 + 1] = g; rgb[i * 3 + 2] = b; gray[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  }
  return { gw, gh, gray, rgb, ar: W / H };
}

/* ---------- 2. flow field: face contours where there is structure, vortices and wind elsewhere ---------- */
function buildField(base, p, seed) {
  const { gw, gh, gray } = base, n = gw * gh, rng = mulberry32(seed);
  const lo = pct(gray, 0.02), hi = pct(gray, 0.98), span = Math.max(0.02, hi - lo);
  let g = new Float32Array(n);
  for (let i = 0; i < n; i++) g[i] = clamp01(((gray[i] - lo) / span - 0.5) * p.contrast + 0.5);
  g = blur(g, gw, gh, 1);
  const gxA = new Float32Array(n), gyA = new Float32Array(n), mag = new Float32Array(n);
  for (let y = 1; y < gh - 1; y++) for (let x = 1; x < gw - 1; x++) {
    const i = y * gw + x;
    const gx = -g[i - gw - 1] - 2 * g[i - 1] - g[i + gw - 1] + g[i - gw + 1] + 2 * g[i + 1] + g[i + gw + 1];
    const gy = -g[i - gw - 1] - 2 * g[i - gw] - g[i - gw + 1] + g[i + gw - 1] + 2 * g[i + gw] + g[i + gw + 1];
    gxA[i] = gx; gyA[i] = gy; mag[i] = Math.hypot(gx, gy);
  }
  // structure tensor, smoothed, gives a stable contour direction
  const j11 = new Float32Array(n), j12 = new Float32Array(n), j22 = new Float32Array(n);
  for (let i = 0; i < n; i++) { j11[i] = gxA[i] * gxA[i]; j12[i] = gxA[i] * gyA[i]; j22[i] = gyA[i] * gyA[i]; }
  const J11 = blur(j11, gw, gh, 2), J12 = blur(j12, gw, gh, 2), J22 = blur(j22, gw, gh, 2);
  const str = new Float32Array(n); for (let i = 0; i < n; i++) str[i] = J11[i] + J22[i];
  const sMax = pct(str, 0.96), feat0 = new Float32Array(n);
  for (let i = 0; i < n; i++) feat0[i] = clamp01(str[i] / sMax);
  let feat = blur(feat0, gw, gh, 4); const fMax = pct(feat, 0.95); for (let i = 0; i < n; i++) feat[i] = clamp01(feat[i] / fMax);
  const mMax = pct(mag, 0.96), edge = new Float32Array(n); for (let i = 0; i < n; i++) edge[i] = clamp01(mag[i] / mMax);
  // vortices sit where the picture is calm (usually the background)
  const L = Math.max(gw, gh), vort = [], K = 2 + Math.round(p.swirl * 5);
  const cands = Array.from({ length: 400 }, () => { const x = rng() * gw, y = rng() * gh; return { x, y, s: 1 - feat[(y | 0) * gw + (x | 0)] }; });
  for (let k = 0; k < K; k++) {
    let best = null, bs = -1;
    for (const c of cands) {
      let dmin = L; for (const v of vort) dmin = Math.min(dmin, Math.hypot(c.x - v.x, c.y - v.y));
      const sc = c.s * c.s * Math.min(1, dmin / (0.3 * L));
      if (sc > bs) { bs = sc; best = c; }
    }
    if (!best) break;
    vort.push({ x: best.x, y: best.y, R: (0.1 + 0.12 * rng()) * L, dir: rng() < 0.5 ? 1 : -1 });
  }
  const vx = new Float32Array(n), vy = new Float32Array(n), fr = 3.2 / L, ns = (seed * 97) | 0;
  for (let y = 0; y < gh; y++) for (let x = 0; x < gw; x++) {
    const i = y * gw + x;
    const a = Math.PI * 2 * fbm(x * fr, y * fr, ns) * 1.4;
    let sx = Math.cos(a) * 0.5 + 0.35, sy = Math.sin(a) * 0.5; // a gentle sideways wind, like the sky's long rolls
    for (const v of vort) {
      const dx = x - v.x, dy = y - v.y, d = Math.hypot(dx, dy) + 1e-3, f = Math.exp(-((d / v.R) ** 2)) * 2.6 * p.swirl;
      sx += ((-dy / d) * v.dir * 0.94 - (dx / d) * 0.3) * f;   // tangent plus a little inward pull = a spiral
      sy += ((dx / d) * v.dir * 0.94 - (dy / d) * 0.3) * f;
    }
    let sl = Math.hypot(sx, sy) || 1; sx /= sl; sy /= sl;
    const ang = 0.5 * Math.atan2(2 * J12[i], J11[i] - J22[i]);
    let tx = -Math.sin(ang), ty = Math.cos(ang);
    if (tx * sx + ty * sy < 0) { tx = -tx; ty = -ty; }
    const w = smooth(0.1, 0.45, feat[i]);
    let ox = w * tx + (1 - w) * sx, oy = w * ty + (1 - w) * sy; const ol = Math.hypot(ox, oy) || 1;
    vx[i] = ox / ol; vy[i] = oy / ol;
  }
  return { gw, gh, vx, vy, g, gc: blur(g, gw, gh, 3), feat, edge, rgb: base.rgb, vort };
}
function sampleV(F, x, y, out) {
  const gx = Math.min(F.gw - 1.001, Math.max(0, x)), gy = Math.min(F.gh - 1.001, Math.max(0, y));
  const x0 = gx | 0, y0 = gy | 0, fx = gx - x0, fy = gy - y0, i = y0 * F.gw + x0;
  const w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
  // orientations can flip sign between neighbours, so align them to the first before mixing
  let ax = F.vx[i], ay = F.vy[i], sx = ax * w00, sy = ay * w00;
  for (const [j, w] of [[i + 1, w10], [i + F.gw, w01], [i + F.gw + 1, w11]]) {
    let bx = F.vx[j], by = F.vy[j]; if (bx * ax + by * ay < 0) { bx = -bx; by = -by; } sx += bx * w; sy += by * w;
  }
  const l = Math.hypot(sx, sy) || 1; out[0] = sx / l; out[1] = sy / l;
}
const sampleS = (F, arr, x, y) => arr[Math.min(F.gh - 1, Math.max(0, y | 0)) * F.gw + Math.min(F.gw - 1, Math.max(0, x | 0))];

/* ---------- 3. brushstrokes: evenly spaced streamlines, three layers ---------- */
class Occ {
  constructor(w, h, c) { this.c = c; this.cw = Math.ceil(w / c) + 1; this.ch = Math.ceil(h / c) + 1; this.cells = new Map(); }
  near(x, y, d) {
    const cx = (x / this.c) | 0, cy = (y / this.c) | 0, r = Math.ceil(d / this.c), d2 = d * d;
    for (let yy = cy - r; yy <= cy + r; yy++) for (let xx = cx - r; xx <= cx + r; xx++) {
      const cell = this.cells.get(yy * this.cw + xx); if (!cell) continue;
      for (let k = 0; k < cell.length; k += 2) { const dx = cell[k] - x, dy = cell[k + 1] - y; if (dx * dx + dy * dy < d2) return true; }
    }
    return false;
  }
  add(pts) { for (let k = 0; k < pts.length; k += 2) { const key = ((pts[k + 1] / this.c) | 0) * this.cw + ((pts[k] / this.c) | 0); let c = this.cells.get(key); if (!c) this.cells.set(key, c = []); c.push(pts[k], pts[k + 1]); } }
}
function trace(F, k, W, H, x0, y0, L, occ) {
  const v = [0, 0], m = [0, 0], h = L.step, out = [[], []];
  for (let side = 0; side < 2; side++) {
    let x = x0, y = y0; sampleV(F, x * k, y * k, v);
    let px = side ? -v[0] : v[0], py = side ? -v[1] : v[1], len = 0;
    const pts = out[side];
    while (len < L.maxLen / 2) {
      sampleV(F, x * k, y * k, v); if (v[0] * px + v[1] * py < 0) { v[0] = -v[0]; v[1] = -v[1]; }
      sampleV(F, (x + v[0] * h / 2) * k, (y + v[1] * h / 2) * k, m); if (m[0] * v[0] + m[1] * v[1] < 0) { m[0] = -m[0]; m[1] = -m[1]; }
      if (m[0] * px + m[1] * py < 0.55) break; // never kink harder than ~57 degrees in one step
      const nx = x + m[0] * h, ny = y + m[1] * h;
      if (nx < 0 || ny < 0 || nx >= W || ny >= H || occ.near(nx, ny, L.dtest)) break;
      x = nx; y = ny; px = m[0]; py = m[1]; len += h; pts.push(x, y);
    }
  }
  const back = out[1], fwd = out[0], res = [];
  for (let i = back.length - 2; i >= 0; i -= 2) res.push(back[i], back[i + 1]);
  res.push(x0, y0); for (const q of fwd) res.push(q);
  return res;
}

/* ---------- colour ---------- */
const PALETTES = {
  starry: [[0, '#081332'], [0.2, '#122a63'], [0.4, '#1d4b92'], [0.58, '#3570b3'], [0.72, '#6a9bcb'], [0.84, '#a7c3d3'], [0.92, '#e3d07c'], [0.97, '#f2c440'], [1, '#fff1b0']],
  blossom: [[0, '#1e0b1a'], [0.2, '#43153a'], [0.4, '#7a2458'], [0.58, '#b43c78'], [0.72, '#de6f9c'], [0.84, '#f2a8c2'], [0.92, '#fbd3df'], [0.97, '#fff0f4'], [1, '#ffffff']],
  cypress: [[0, '#0b1a17'], [0.18, '#173a2c'], [0.34, '#2c5b3a'], [0.48, '#4f7d45'], [0.6, '#8a9a4a'], [0.72, '#c4a23e'], [0.84, '#e6bf55'], [0.93, '#a8c6d8'], [1, '#f6efc9']],
};
const hexRGB = (h) => [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];
for (const k in PALETTES) PALETTES[k] = PALETTES[k].map(([t, h]) => [t, hexRGB(h)]);
function ramp(name, L) {
  const s = PALETTES[name] || PALETTES.starry; L = clamp01(L);
  for (let i = 1; i < s.length; i++) if (L <= s[i][0]) {
    const [t0, a] = s[i - 1], [t1, b] = s[i], f = (L - t0) / (t1 - t0);
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  }
  return s[s.length - 1][1];
}
function strokeColour(F, p, x, y, L, layer, rng) {
  let l = sampleS(F, layer === 0 ? F.gc : F.g, x, y);
  if (layer === 0) l *= 0.9;
  if (layer === 2) l = l < 0.55 ? l * 0.7 : Math.min(1, l * 1.05);
  // calm background reads as night sky: pull it down into the blues, then let each swirl's core glow like a star
  const calm = 1 - sampleS(F, F.feat, x, y);
  l = l * (1 - 0.35 * calm);
  let glow = 0;
  for (const v of F.vort) glow = Math.max(glow, Math.exp(-((Math.hypot(x - v.x, y - v.y) / (0.42 * v.R)) ** 2)));
  l += glow * calm * 0.75;
  l += (rng() - 0.5) * 0.08;
  let c;
  if (p.palette === 'photo') {
    const i = (Math.min(F.gh - 1, y | 0) * F.gw + Math.min(F.gw - 1, x | 0)) * 3;
    const pr = F.rgb[i] * 255, pg = F.rgb[i + 1] * 255, pb = F.rgb[i + 2] * 255, avg = (pr + pg + pb) / 3;
    const sr = avg + (pr - avg) * 1.6, sg = avg + (pg - avg) * 1.6, sb = avg + (pb - avg) * 1.6; // boost saturation
    const st = ramp('starry', l);
    c = [sr * 0.6 + st[0] * 0.4, sg * 0.6 + st[1] * 0.4, sb * 0.6 + st[2] * 0.4];
    if (layer === 2 && l < 0.5) c = c.map(v => v * 0.75);
  } else c = ramp(p.palette, l);
  const j = (rng() - 0.5) * 18;
  c = [c[0] + j, c[1] + j * 0.6, c[2] - j * 0.4].map(v => Math.max(0, Math.min(255, v)));
  return { fill: `rgb(${c[0] | 0},${c[1] | 0},${c[2] | 0})`, hi: `rgba(${Math.min(255, c[0] + 70) | 0},${Math.min(255, c[1] + 70) | 0},${Math.min(255, c[2] + 60) | 0},0.35)` };
}

function planStrokes(F, p, W, H, seed) {
  const rng = mulberry32(seed + 1), k = F.gw / W, s = W / 1000; // sizes are given for a 1000px-wide canvas
  const b = p.brush, len = p.length, sp = Math.sqrt(b) / p.count; // fewer lines = wider spacing
  const layers = [
    { dsep: 24 * sp * s, width: 3.4 * b * s, maxLen: 170 * len * s, minLen: 18 * s, prob: () => 1 },
    { dsep: 13 * sp * s, width: 2.1 * b * s, maxLen: 100 * len * s, minLen: 12 * s, prob: () => 0.9 },
    { dsep: 6.5 * sp * s, width: 1.3 * b * s, maxLen: 50 * len * s, minLen: 7 * s,
      prob: (x, y) => p.detail * clamp01(sampleS(F, F.edge, x * k, y * k) * 1.6 + sampleS(F, F.feat, x * k, y * k) * 0.35 - 0.12) },
  ];
  const strokes = [];
  layers.forEach((L, li) => {
    L.dtest = L.dsep * 0.55; L.step = Math.max(1.2, L.dsep * 0.32);
    const occ = new Occ(W, H, L.dsep), sp = L.dsep * 0.8, seeds = [];
    for (let y = sp / 2; y < H; y += sp) for (let x = sp / 2; x < W; x += sp) seeds.push(x + (rng() - 0.5) * sp, y + (rng() - 0.5) * sp);
    for (let i = seeds.length / 2 - 1; i > 0; i--) { const j = (rng() * (i + 1)) | 0; [seeds[2 * i], seeds[2 * j]] = [seeds[2 * j], seeds[2 * i]]; [seeds[2 * i + 1], seeds[2 * j + 1]] = [seeds[2 * j + 1], seeds[2 * i + 1]]; }
    for (let i = 0; i < seeds.length; i += 2) {
      const x = seeds[i], y = seeds[i + 1];
      if (rng() > L.prob(x, y)) continue;
      if (occ.near(x, y, L.dsep)) continue;
      const pts = trace(F, k, W, H, x, y, L, occ);
      const n = pts.length / 2; if ((n - 1) * L.step < L.minLen) continue;
      occ.add(pts);
      const mid = ((n / 2) | 0) * 2, col = strokeColour(F, p, pts[mid] * k, pts[mid + 1] * k, L, li, rng);
      strokes.push({ pts, w: L.width * (0.8 + rng() * 0.4), layer: li, ...col });
    }
  });
  return strokes;
}

/* ---------- 4. paint: tapered filled strokes with a faint wet highlight ---------- */
function drawStroke(ctx, s, P = s.pts) {
  const n = P.length / 2; if (n < 2) return;
  const lx = new Float32Array(n), ly = new Float32Array(n), rx = new Float32Array(n), ry = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const a = Math.max(0, i - 1), b = Math.min(n - 1, i + 1);
    let tx = P[b * 2] - P[a * 2], ty = P[b * 2 + 1] - P[a * 2 + 1]; const tl = Math.hypot(tx, ty) || 1; tx /= tl; ty /= tl;
    const t = i / (n - 1), hw = s.w * 0.5 * (0.25 + 0.75 * Math.pow(Math.sin(Math.PI * (0.06 + 0.88 * t)), 0.6));
    lx[i] = P[i * 2] - ty * hw; ly[i] = P[i * 2 + 1] + tx * hw; rx[i] = P[i * 2] + ty * hw; ry[i] = P[i * 2 + 1] - tx * hw;
  }
  ctx.beginPath(); ctx.moveTo(lx[0], ly[0]);
  for (let i = 1; i < n; i++) ctx.lineTo(lx[i], ly[i]);
  for (let i = n - 1; i >= 0; i--) ctx.lineTo(rx[i], ry[i]);
  ctx.closePath(); ctx.fillStyle = s.fill; ctx.fill();
  if (s.w > 2) {
    ctx.beginPath(); ctx.moveTo((P[0] + lx[0]) / 2, (P[1] + ly[0]) / 2);
    for (let i = 1; i < n; i++) ctx.lineTo((P[i * 2] * 2 + lx[i]) / 3, (P[i * 2 + 1] * 2 + ly[i]) / 3);
    ctx.strokeStyle = s.hi; ctx.lineWidth = s.w * 0.18; ctx.lineCap = 'round'; ctx.stroke();
  }
}

/* a line's track: a straight run-up outside the frame, a smooth curve from the nearest edge into the line's tail,
   then the line's own shape. Sliding along it, the line always moves in the direction it points. */
// the frame's edge as one loop: top (left to right), right, bottom (right to left), left
function perimPoint(q, W, H) {
  const T = 2 * (W + H); q = ((q % T) + T) % T;
  if (q < W) return [q, 0, 0, 1]; q -= W;
  if (q < H) return [W, q, -1, 0]; q -= H;
  if (q < W) return [W - q, H, 0, -1]; q -= W;
  return [0, H - q, 1, 0];
}
function perimOf(x, y, W, H) { // where the ray from the centre through (x, y) meets the edge
  const mx = W / 2, my = H / 2; let dx = x - mx, dy = y - my; if (!dx && !dy) dx = 1;
  const tx = dx > 0 ? (W - mx) / dx : dx < 0 ? -mx / dx : Infinity, ty = dy > 0 ? (H - my) / dy : dy < 0 ? -my / dy : Infinity;
  const t = Math.min(tx, ty), bx = mx + dx * t, by = my + dy * t;
  if (ty <= tx) return dy < 0 ? bx : W + H + (W - bx);
  return dx > 0 ? W + by : 2 * W + H + (H - by);
}
// spread entry points evenly along the whole edge, while each line still enters on its own side of the picture
function assignEntries(strokes, W, H, edgeDist, rng) {
  const qs = strokes.map((s, i) => {
    let P = s.pts; const n = P.length / 2;
    if (edgeDist(P[2 * n - 2], P[2 * n - 1]) < edgeDist(P[0], P[1])) { // enter through the end nearer the edge
      const R = new Float32Array(P.length);
      for (let k = 0; k < n; k++) { R[2 * k] = P[2 * (n - 1 - k)]; R[2 * k + 1] = P[2 * (n - 1 - k) + 1]; }
      s.pts = P = R;
    }
    s.lead = state.F ? leadPath(s, W, H, state.F, rng) : [];
    return [perimOf(s.lead.length ? s.lead[0] : P[0], s.lead.length ? s.lead[1] : P[1], W, H), i];
  }).sort((a, b) => a[0] - b[0]);
  const T = 2 * (W + H), N = qs.length, gap = T / N;
  qs.forEach(([, i], r) => buildTrack(strokes[i], W, H, perimPoint((r + 0.5) * gap + (rng() - 0.5) * gap, W, H)));
}
// follow the painting's current backwards from the line's tail: the route a line takes to arrive "with the flow"
function leadPath(s, W, H, F, rng) {
  const P = s.pts, k = F.gw / W, v = [0, 0], out = [], h = 5, maxL = Math.max(W, H) * (0.15 + 0.3 * rng());
  let x = P[0], y = P[1], dx = P[0] - P[2], dy = P[1] - P[3]; const dl = Math.hypot(dx, dy) || 1; dx /= dl; dy /= dl;
  for (let L = 0; L < maxL; L += h) {
    sampleV(F, x * k, y * k, v); if (v[0] * dx + v[1] * dy < 0) { v[0] = -v[0]; v[1] = -v[1]; }
    dx = dx * 0.65 + v[0] * 0.35; dy = dy * 0.65 + v[1] * 0.35; const l = Math.hypot(dx, dy) || 1; dx /= l; dy /= l;
    x += dx * h; y += dy * h;
    if (x < 0 || y < 0 || x > W || y > H) break;
    out.push(x, y);
  }
  const R = []; for (let i = out.length - 2; i >= 0; i -= 2) R.push(out[i], out[i + 1]); // now runs toward the tail
  return R;
}
function buildTrack(s, W, H, entry) {
  const P = s.pts, n = P.length / 2, path = (s.lead || []).concat(Array.from(P));
  const cum = new Float32Array(n);
  for (let i = 1; i < n; i++) cum[i] = cum[i - 1] + Math.hypot(P[2 * i] - P[2 * i - 2], P[2 * i + 1] - P[2 * i - 1]);
  const len = cum[n - 1], x0 = path[0], y0 = path[1];
  const [ex, ey, nx, ny] = entry;
  let tx = path[2] - x0, ty = path[3] - y0; const tl = Math.hypot(tx, ty) || 1; tx /= tl; ty /= tl;
  const D = Math.hypot(x0 - ex, y0 - ey) + 8, h = 4;
  const xs = [ex - nx * (len + 6), ex], ys = [ey - ny * (len + 6), ey];
  const c1x = ex + nx * D * 0.45, c1y = ey + ny * D * 0.45, c2x = x0 - tx * D * 0.45, c2y = y0 - ty * D * 0.45;
  const steps = Math.max(4, Math.ceil(D / h));
  for (let k = 1; k < steps; k++) {
    const t = k / steps, u = 1 - t;
    xs.push(u * u * u * ex + 3 * u * u * t * c1x + 3 * u * t * t * c2x + t * t * t * x0);
    ys.push(u * u * u * ey + 3 * u * u * t * c1y + 3 * u * t * t * c2y + t * t * t * y0);
  }
  for (let i = 0; i < path.length; i += 2) { xs.push(path[i]); ys.push(path[i + 1]); }
  const c = new Float32Array(xs.length);
  for (let i = 1; i < xs.length; i++) c[i] = c[i - 1] + Math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]);
  s.track = { x: Float32Array.from(xs), y: Float32Array.from(ys), c, total: c[c.length - 1] };
  s.cum = cum; s.len = len;
}


/* ---------- hero controller ---------- */
const plate = document.getElementById('plate'), art = document.getElementById('art'), ctx = art.getContext('2d');
const capL = document.getElementById('cap-l'), capR = document.getElementById('cap-r');
const touchy = matchMedia('(hover: none)').matches;
const DURATION = 7000;
const STYLES = [
  { name: 'starry night', palette: 'starry', ground: '#0a1633' },
  { name: 'cypress', palette: 'cypress', ground: '#0b1a17' },
  { name: 'blossom', palette: 'blossom', ground: '#1e0b1a' },
  { name: 'own colours', palette: 'photo', ground: '#14110d' },
];
const P0 = { count: 1, swirl: 0.7, brush: 1, detail: 1, length: 1, contrast: 1.2 };
const state = { F: null, base: null, img: null, job: 0, raf: 0, last: null, pi: 0, seed: 11, settled: document.createElement('canvas') };
const hint = () => (touchy ? 'drag reveals · tap repaints' : 'hover reveals · click repaints');

function canvasSize() {
  const r = plate.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2);
  const W = Math.max(480, Math.min(1100, Math.round(r.width * dpr)));
  return [W, Math.round(W * 1.25)];
}

function paint() {
  if (!state.base) return;
  const job = ++state.job; cancelAnimationFrame(state.raf); RV.on = false;
  const st = STYLES[state.pi];
  capL.textContent = st.name; capR.textContent = 'composing…';
  setPageTheme(st);
  setTimeout(() => {
    if (job !== state.job) return;
    const [W, H] = canvasSize(), p = { ...P0, palette: st.palette };
    art.width = W; art.height = H; ctx.lineJoin = 'round';
    ctx.fillStyle = st.ground; ctx.fillRect(0, 0, W, H);
    const F = buildField(state.base, p, state.seed); state.F = F;
    const strokes = planStrokes(F, p, W, H, state.seed);
    state.last = { strokes, W, H, ground: st.ground };
    play();
  }, 30);
}

/* every line rides its own track in from the edge, head first, along the painting's currents */
function play() {
  const L = state.last; if (!L) return;
  const job = state.job; cancelAnimationFrame(state.raf);
  const { strokes, W, H, ground } = L, total = strokes.length;
  const finish = () => {
    ctx.fillStyle = ground; ctx.fillRect(0, 0, W, H);
    for (const s of strokes) drawStroke(ctx, s);
    capR.textContent = hint();
    startReveal(W, H);
  };
  if (reduceMotion) { finish(); return; }
  const rng = mulberry32(state.seed + 5), edgeDist = (x, y) => Math.min(x, W - x, y, H - y);
  if (strokes.some(s => !s.track)) assignEntries(strokes, W, H, edgeDist, mulberry32(state.seed + 9));
  const Tref = Math.max(W, H) * 1.1; let SPAN = 0;
  for (const s of strokes) {
    s.delay = s.layer * 0.12 + rng() * 0.42;
    s.fly = 0.5 * (0.7 + 0.6 * Math.min(1, s.track.total / Tref));
    s.landed = false;
    SPAN = Math.max(SPAN, s.delay + s.fly);
    if (!s.buf || s.buf.length !== s.pts.length) s.buf = new Float32Array(s.pts.length);
  }
  // landed lines are painted once onto a separate layer, so each frame only redraws the lines still moving
  const S = state.settled; S.width = W; S.height = H; const sctx = S.getContext('2d'); sctx.lineJoin = 'round';
  ctx.fillStyle = ground; ctx.fillRect(0, 0, W, H);
  const start = performance.now();
  const step = (now) => {
    if (job !== state.job) return;
    const u = Math.min(SPAN, (now - start) / DURATION * SPAN);
    ctx.globalAlpha = 0.28; ctx.fillStyle = ground; ctx.fillRect(0, 0, W, H); ctx.globalAlpha = 1; // soft wake behind moving lines
    ctx.drawImage(S, 0, 0);
    let landed = 0;
    for (const s of strokes) {
      if (s.landed) { landed++; continue; }
      let e = (u - s.delay) / s.fly;
      if (e <= 0) continue;
      if (e >= 1) { s.landed = true; drawStroke(sctx, s); drawStroke(ctx, s); landed++; continue; }
      e = 1 - (1 - e) ** 3.4;
      const T = s.track, B = s.buf, cum = s.cum, head = s.len + (T.total - s.len) * e;
      let j = 0;
      for (let i = 0; i < cum.length; i++) {
        const a = head - s.len + cum[i];
        while (j < T.c.length - 2 && T.c[j + 1] < a) j++;
        const seg = T.c[j + 1] - T.c[j], f = seg > 0 ? Math.min(1, Math.max(0, (a - T.c[j]) / seg)) : 0;
        B[2 * i] = T.x[j] + (T.x[j + 1] - T.x[j]) * f; B[2 * i + 1] = T.y[j] + (T.y[j + 1] - T.y[j]) * f;
      }
      drawStroke(ctx, s, B);
    }
    capR.textContent = `${landed.toLocaleString()} / ${total.toLocaleString()} lines`;
    if (u < SPAN) state.raf = requestAnimationFrame(step); else finish();
  };
  state.raf = requestAnimationFrame(step);
}

/* ---------- liquid reveal of the photo beneath the finished painting ---------- */
const mk = () => document.createElement('canvas');
const RV = { on: false, job: -1, W: 0, H: 0, fw: 0, fh: 0, FS: 8, f: null, f2: null, nz: null, fmax: 0, clean: true,
  paint: mk(), photo: mk(), tmp: mk(), mask: mk(), mImg: null, ptr: null, last: null };
function startReveal(W, H) {
  RV.job = state.job; RV.W = W; RV.H = H;
  for (const c of [RV.paint, RV.photo, RV.tmp]) { c.width = W; c.height = H; }
  RV.paint.getContext('2d').drawImage(art, 0, 0);
  RV.photo.getContext('2d').drawImage(state.img, 0, 0, W, H);
  RV.FS = Math.max(4, Math.round(Math.max(W, H) / 200));
  RV.fw = Math.ceil(W / RV.FS); RV.fh = Math.ceil(H / RV.FS);
  const N = RV.fw * RV.fh;
  RV.f = new Float32Array(N); RV.f2 = new Float32Array(N); RV.nz = new Float32Array(N);
  for (let y = 0; y < RV.fh; y++) for (let x = 0; x < RV.fw; x++) RV.nz[y * RV.fw + x] = 0.45 + 0.12 * (fbm(x * 0.07, y * 0.07, 31) - 0.5);
  RV.mask.width = RV.fw; RV.mask.height = RV.fh; RV.mImg = RV.mask.getContext('2d').createImageData(RV.fw, RV.fh);
  RV.ptr = null; RV.last = null; RV.fmax = 0; RV.clean = true;
  RV.on = true; requestAnimationFrame(revealFrame);
}
function rvStamp(cx, cy, sig, amp) {
  const { fw, fh, f } = RV, r = Math.ceil(sig * 3), inv = 1 / (2 * sig * sig);
  const x0 = Math.max(1, Math.floor(cx - r)), x1 = Math.min(fw - 2, Math.ceil(cx + r)), y0 = Math.max(1, Math.floor(cy - r)), y1 = Math.min(fh - 2, Math.ceil(cy + r));
  for (let y = y0; y <= y1; y++) { const dy2 = (y - cy) * (y - cy);
    for (let x = x0; x <= x1; x++) { const i = y * fw + x, v = f[i] + amp * Math.exp(-((x - cx) * (x - cx) + dy2) * inv); f[i] = v > 1.6 ? 1.6 : v; } }
}
function rvTrail(a, b) {
  const ax = a.x / RV.FS, ay = a.y / RV.FS, bx = b.x / RV.FS, by = b.y / RV.FS, dist = Math.hypot(bx - ax, by - ay);
  const base = Math.min(RV.fw, RV.fh) * 0.075, sig = base * (1 + Math.min(1, dist / (base * 4)) * 0.5);
  const n = Math.max(1, Math.ceil(dist / (sig * 0.4)));
  for (let s = 1; s <= n; s++) rvStamp(ax + (bx - ax) * s / n, ay + (by - ay) * s / n, sig, 0.2);
}
function rvStep() { // the liquid spreads, pools together and slowly drains, staying where it was poured
  const { fw, fh } = RV, f = RV.f, g = RV.f2; let mx = 0;
  for (let y = 1; y < fh - 1; y++) { let i = y * fw + 1;
    for (let x = 1; x < fw - 1; x++, i++) { const v = f[i], avg = (f[i - 1] + f[i + 1] + f[i - fw] + f[i + fw]) * 0.25, nv = (v + (avg - v) * 0.24) * 0.986; g[i] = nv; if (nv > mx) mx = nv; } }
  RV.f = g; RV.f2 = f; RV.fmax = mx;
}
function rvMask() { // cut where the liquid rises above a softly uneven level
  const md = RV.mImg.data, f = RV.f, nz = RV.nz, E = 0.06;
  for (let i = 0, n = RV.fw * RV.fh; i < n; i++) {
    let a = (f[i] - (nz[i] - E)) / (2 * E); a = a < 0 ? 0 : a > 1 ? 1 : a * a * (3 - 2 * a);
    md[i * 4 + 3] = a * 255;
  }
  RV.mask.getContext('2d').putImageData(RV.mImg, 0, 0);
}
function revealFrame() {
  if (!RV.on || RV.job !== state.job) { RV.on = false; return; }
  requestAnimationFrame(revealFrame);
  const { W, H } = RV, pt = RV.ptr;
  if (pt) { rvTrail(RV.last || pt, pt); RV.last = pt; } else RV.last = null;
  if (!pt && RV.fmax < 0.02) { if (!RV.clean) { ctx.drawImage(RV.paint, 0, 0); RV.clean = true; } return; } // idle: costs nothing
  RV.clean = false;
  rvStep(); rvMask();
  ctx.drawImage(RV.photo, 0, 0);
  const t = RV.tmp.getContext('2d');
  t.globalCompositeOperation = 'source-over'; t.clearRect(0, 0, W, H); t.drawImage(RV.paint, 0, 0);
  t.globalCompositeOperation = 'destination-out'; t.imageSmoothingEnabled = true; t.imageSmoothingQuality = 'high'; t.drawImage(RV.mask, 0, 0, W, H);
  ctx.drawImage(RV.tmp, 0, 0);
}

/* ---------- input: hover or drag reveals, a click or tap repaints in the next palette ---------- */
const toArt = (e) => { const b = art.getBoundingClientRect(); return { x: (e.clientX - b.left) / b.width * art.width, y: (e.clientY - b.top) / b.height * art.height }; };
let down = null;
art.addEventListener('pointerdown', (e) => {
  down = { x: e.clientX, y: e.clientY, t: performance.now(), moved: false };
  if (e.pointerType !== 'mouse') { try { art.setPointerCapture(e.pointerId); } catch (_) {} }
  if (RV.on && e.pointerType !== 'mouse') { RV.ptr = toArt(e); RV.last = RV.ptr; }
});
art.addEventListener('pointermove', (e) => {
  if (down && Math.hypot(e.clientX - down.x, e.clientY - down.y) > 10) down.moved = true;
  if (!RV.on || (e.pointerType !== 'mouse' && !down)) return;
  const p = toArt(e); if (!RV.ptr) RV.last = p; RV.ptr = p;
});
art.addEventListener('pointerup', (e) => {
  const d = down; down = null;
  if (e.pointerType !== 'mouse') RV.ptr = null;
  if (d && !d.moved && performance.now() - d.t < 450) repaint();
});
art.addEventListener('pointercancel', () => { down = null; RV.ptr = null; });
art.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') RV.ptr = null; });
art.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); repaint(); } });
function repaint() { state.pi = (state.pi + 1) % STYLES.length; paint(); }
// the whole page takes on the painting's palette; the browser bar on phones follows the page colour
function setPageTheme(st) {
  const root = document.documentElement; root.dataset.palette = st.palette;
  document.getElementById('plate').style.background = st.ground;
  requestAnimationFrame(() => {
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.content = getComputedStyle(root).getPropertyValue('--bg').trim();
  });
}

/* ---------- start once the page has drawn its text ---------- */
const img = new Image();
img.onload = () => {
  state.img = img; state.base = analyze(img);
  const go = () => paint();
  ('requestIdleCallback' in window) ? requestIdleCallback(go, { timeout: 600 }) : setTimeout(go, 60);
};
img.onerror = () => { capR.textContent = 'portrait could not load'; };
img.src = art.dataset.src;
})();
