// numpy で書かれた行列・ベクトルの計算を、移植しやすい形で用意する。
// 行列は numpy と同じ「行優先」の 16 要素（m[r*4+c]）。GPU へ送るときは glmat() で列優先にする。

export const clamp = (x, a, b) => Math.min(Math.max(x, a), b);
export const mix = (a, b, t) => (typeof a === 'number' ? a + (b - a) * t : a.map((v, i) => v + (b[i] - v) * t));
export const smoothstep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
export const radians = d => d * Math.PI / 180;
export const degrees = r => r * 180 / Math.PI;

// ---- ベクトル（普通の配列）
export const add = (a, b) => a.map((v, i) => v + (typeof b === 'number' ? b : b[i]));
export const sub = (a, b) => a.map((v, i) => v - (typeof b === 'number' ? b : b[i]));
export const mul = (a, b) => a.map((v, i) => v * (typeof b === 'number' ? b : b[i]));
export const scale = (a, s) => a.map(v => v * s);
export const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const length = a => Math.hypot(...a);
export const norm = a => { const n = Math.hypot(...a); return n > 0 ? a.map(v => v / n) : [...a]; };
export const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
export const dist = (a, b) => Math.hypot(...a.map((v, i) => v - b[i]));

// ---- 4×4 行列（行優先）
export function eye4() { const m = new Float64Array(16); m[0] = m[5] = m[10] = m[15] = 1; return m; }

export function matmul(a, b) {
  const o = new Float64Array(16);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {
    let s = 0;
    for (let k = 0; k < 4; k++) s += a[r * 4 + k] * b[k * 4 + c];
    o[r * 4 + c] = s;
  }
  return o;
}

// 行列 × 4 成分ベクトル
export function matvec(m, v) {
  const o = [0, 0, 0, 0];
  for (let r = 0; r < 4; r++) o[r] = m[r * 4] * v[0] + m[r * 4 + 1] * v[1] + m[r * 4 + 2] * v[2] + m[r * 4 + 3] * v[3];
  return o;
}

export function perspective(fovy, aspect, n, f) {
  const t = 1 / Math.tan(fovy / 2);
  const m = new Float64Array(16);
  m[0] = t / aspect; m[5] = t;
  m[10] = (f + n) / (n - f); m[11] = 2 * f * n / (n - f);
  m[14] = -1;
  return m;
}

export function ortho(l, r, b, t, n, f) {
  const m = eye4();
  m[0] = 2 / (r - l); m[5] = 2 / (t - b); m[10] = -2 / (f - n);
  m[3] = -(r + l) / (r - l); m[7] = -(t + b) / (t - b); m[11] = -(f + n) / (f - n);
  return m;
}

export function look_at(e, c, up) {
  const z = norm(sub(e, c));
  const x = norm(cross(up, z));
  const y = cross(z, x);
  const m = eye4();
  m[0] = x[0]; m[1] = x[1]; m[2] = x[2];
  m[4] = y[0]; m[5] = y[1]; m[6] = y[2];
  m[8] = z[0]; m[9] = z[1]; m[10] = z[2];
  m[3] = -dot(x, e); m[7] = -dot(y, e); m[11] = -dot(z, e);
  return m;
}

export function inv4(m) {
  const a = Array.from(m), o = new Float64Array(16);
  const [a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33] = a;
  const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10, b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12, b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30, b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
  const det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  const d = 1 / det;
  o[0] = (a11 * b11 - a12 * b10 + a13 * b09) * d; o[1] = (a02 * b10 - a01 * b11 - a03 * b09) * d;
  o[2] = (a31 * b05 - a32 * b04 + a33 * b03) * d; o[3] = (a22 * b04 - a21 * b05 - a23 * b03) * d;
  o[4] = (a12 * b08 - a10 * b11 - a13 * b07) * d; o[5] = (a00 * b11 - a02 * b08 + a03 * b07) * d;
  o[6] = (a32 * b02 - a30 * b05 - a33 * b01) * d; o[7] = (a20 * b05 - a22 * b02 + a23 * b01) * d;
  o[8] = (a10 * b10 - a11 * b08 + a13 * b06) * d; o[9] = (a01 * b08 - a00 * b10 - a03 * b06) * d;
  o[10] = (a30 * b04 - a31 * b02 + a33 * b00) * d; o[11] = (a21 * b02 - a20 * b04 - a23 * b00) * d;
  o[12] = (a11 * b07 - a10 * b09 - a12 * b06) * d; o[13] = (a00 * b09 - a01 * b07 + a02 * b06) * d;
  o[14] = (a31 * b01 - a30 * b03 - a32 * b00) * d; o[15] = (a20 * b03 - a21 * b01 + a22 * b00) * d;
  return o;
}

// 行優先の行列 → GPU へ送る列優先の Float32Array（Python の glmat と同じ）
export function glmat(m, rows = 4, cols = 4) {
  const o = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) o[c * rows + r] = m[r * cols + c];
  return o;
}

// 行列の一部の行・列を取り出す（numpy の m[[0,1,3], :3] など）→ 行優先の配列
export function take(m, rows, cols, n = 4) {
  const o = new Float64Array(rows.length * cols.length);
  rows.forEach((r, i) => cols.forEach((c, j) => { o[i * cols.length + j] = m[r * n + c]; }));
  return o;
}

export function inv3(m) {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  const k = 1 / det;
  return new Float64Array([A * k, -(b * i - c * h) * k, (b * f - c * e) * k,
    B * k, (a * i - c * g) * k, -(a * f - c * d) * k,
    C * k, -(a * h - b * g) * k, (a * e - b * d) * k]);
}

export function diag4(s) { const m = new Float64Array(16); m[0] = s[0]; m[5] = s[1]; m[10] = s[2]; m[15] = s[3]; return m; }

// 乱数（numpy の default_rng とは値が違う。見た目の揺らぎ用）
export function rng(seed = 1) {
  let s = (seed >>> 0) || 1;
  const next = () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
  return { random: next, uniform: (a, b) => a + (b - a) * next() };
}

// float32 → float16（テクスチャを f2 で作るときに使う）
const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
export function toHalf(v) {
  f32[0] = v;
  const x = u32[0];
  const sign = (x >>> 16) & 0x8000;
  let e = ((x >>> 23) & 0xff) - 127 + 15;
  let m = x & 0x7fffff;
  if (e <= 0) { if (e < -10) return sign; m = (m | 0x800000) >> (1 - e); return sign | ((m + 0x1000) >> 13); }
  if (e >= 31) return sign | 0x7c00 | (((x >>> 23) & 0xff) === 0xff && m ? 0x200 : 0);
  return sign | (e << 10) | ((m + 0x1000) >> 13);
}
export function halfArray(a) { const o = new Uint16Array(a.length); for (let i = 0; i < a.length; i++) o[i] = toHalf(a[i]); return o; }
