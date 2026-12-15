// 写真テクスチャの展開と S3TC（DXT1 / BC1）圧縮（native/bc1.py の encode_mipchain と同じ結果）。
//
// Web Worker（module）として使う:
//   postMessage({id, bytes: ArrayBuffer（JPEG / WebP / PNG）, mode, detail})
//     detail = true: 札幌用の詳しい圧縮（native の encode_mipchain(..., detail=True) = texture_bc1.dll と同じ）
//     mode = 'bc1'  → {id, w, h, comps: 3, data: null, levels: [{w, h, data: Uint8Array}, …], uv_scale: [sx, sy]}
//                     （最大から 1×1 まで。WebGL の制約で最大の段は幅・高さを 4 の倍数に広げてある（端の画素を繰り返す）:
//                       levels[0].w = ceil4(w)。元の画像は u ∈ [0, uv_scale[0]], v ∈ [0, uv_scale[1]] の範囲）
//            'rgb'  → {id, w, h, comps: 3, data: Uint8Array, levels: null}
//            'rgba' → {id, w, h, comps: 4, data, levels: null}
//            'l'    → {id, w, h, comps: 1, data, levels: null}（赤の成分。灰色の PNG 用）
//            'auto' → 長い辺が 2048 未満なら 'rgb'、それ以上なら 'bc1'（native の renderer.prepare と同じ）
//   失敗したら {id, error: 文字列}
//
// 圧縮の本体（MipEncoder / encode_mipchain / box_resize）は DOM を使わない純粋な関数なので node でも動く
// （web/tests/bc1_test.mjs で Python と 1 バイトずつ比べる）。

const LUT = [1, 3, 2, 0];            // 端 c1 からの距離（0～3）→ DXT1 の番号
export const BIG = 2048;             // これ以上の写真を圧縮する（renderer.prepare と同じ）
export const BAND = 256;             // 画像を帯に分けて読むときの行数（4 の倍数）

// ---------------------------------------------------------------- DXT1（bc1._encode_rows と同じ）
const _px = new Int32Array(48);

// 4 行（rows = src の中の各行の始まり）を 1 列分のブロックにする。幅が 4 の倍数でなければ右端の画素を繰り返す
// （np.pad(mode="edge") と同じ）。out[o…] に 8 バイト × ceil(w / 4) を書く。stride = 1 画素のバイト数（3 か 4）
export function encode_block_row(src, rows, stride, w, out, o) {
  const px = _px;
  const nb = (w + 3) >> 2;
  for (let bx = 0; bx < nb; bx++) {
    let mxr = 0, mxg = 0, mxb = 0, mnr = 255, mng = 255, mnb = 255;
    for (let py = 0; py < 4; py++) {
      const ro = rows[py];
      for (let qx = 0; qx < 4; qx++) {
        let x = bx * 4 + qx;
        if (x >= w) x = w - 1;
        const s = ro + x * stride, d = (py * 4 + qx) * 3;
        const r = src[s], g = src[s + 1], b = src[s + 2];
        px[d] = r; px[d + 1] = g; px[d + 2] = b;
        if (r > mxr) mxr = r; if (r < mnr) mnr = r;
        if (g > mxg) mxg = g; if (g < mng) mng = g;
        if (b > mxb) mxb = b; if (b < mnb) mnb = b;
      }
    }
    // 両端を少し内側へ寄せると誤差が減る
    let ins = (mxr - mnr) >> 4; mxr -= ins; mnr += ins;
    ins = (mxg - mng) >> 4; mxg -= ins; mng += ins;
    ins = (mxb - mnb) >> 4; mxb -= ins; mnb += ins;
    const r0 = ((mxr * 31 + 127) / 255) | 0, g0 = ((mxg * 63 + 127) / 255) | 0, b0 = ((mxb * 31 + 127) / 255) | 0;
    const r1 = ((mnr * 31 + 127) / 255) | 0, g1 = ((mng * 63 + 127) / 255) | 0, b1 = ((mnb * 31 + 127) / 255) | 0;
    const c0 = (r0 << 11) | (g0 << 5) | b0;
    const c1 = (r1 << 11) | (g1 << 5) | b1;
    let bits = 0;
    if (c0 !== c1) {
      const e1r = (r1 << 3) | (r1 >> 2), e1g = (g1 << 2) | (g1 >> 4), e1b = (b1 << 3) | (b1 >> 2);
      const dr = ((r0 << 3) | (r0 >> 2)) - e1r, dg = ((g0 << 2) | (g0 >> 4)) - e1g, db = ((b0 << 3) | (b0 >> 2)) - e1b;
      const dd = dr * dr + dg * dg + db * db, dd3 = 3 * dd, dd5 = 5 * dd;
      for (let i = 0; i < 16; i++) {          // 各画素を両端を結ぶ線へ射影する
        const d = i * 3;
        const dot = ((px[d] - e1r) * dr + (px[d + 1] - e1g) * dg + (px[d + 2] - e1b) * db) * 6;
        const q = (dot >= dd ? 1 : 0) + (dot >= dd3 ? 1 : 0) + (dot >= dd5 ? 1 : 0);
        bits |= LUT[q] << (2 * i);
      }
    }
    out[o] = c0 & 255; out[o + 1] = c0 >> 8;
    out[o + 2] = c1 & 255; out[o + 3] = c1 >> 8;
    out[o + 4] = bits & 255; out[o + 5] = (bits >>> 8) & 255; out[o + 6] = (bits >>> 16) & 255; out[o + 7] = bits >>> 24;
    o += 8;
  }
  return o;
}

// ---------------------------------------------------------------- 札幌用の詳しい圧縮（native/texture_bc1.cpp と同じ）
// まず上と同じ範囲の両端を試し、色の相関で選んだ軸の両端・最小二乗法で直した両端も比べて、誤差が減るものだけ採る。
// すべて整数の計算なので、DLL と 1 バイトも違わない。
const D_MAX = 0x7fffffff;
let d_score = D_MAX, d_end0 = 0, d_end1 = 0, d_bits = 0;
const dpx = new Int32Array(48);

const d_pack = (r, g, b) => ((((r * 31 + 127) / 255) | 0) << 11) | ((((g * 63 + 127) / 255) | 0) << 5) | (((b * 31 + 127) / 255) | 0);

function d_fit(a, b) {
  if (a < b) { const t = a; a = b; b = t; }
  if (d_end0 === a && d_end1 === b && d_score < D_MAX) return;
  let r = a >> 11, g = (a >> 5) & 63, bb = a & 31;
  const c0r = (r << 3) | (r >> 2), c0g = (g << 2) | (g >> 4), c0b = (bb << 3) | (bb >> 2);
  r = b >> 11; g = (b >> 5) & 63; bb = b & 31;
  const c1r = (r << 3) | (r >> 2), c1g = (g << 2) | (g >> 4), c1b = (bb << 3) | (bb >> 2);
  const px = dpx;
  let code = 0, error = 0;
  if (a === b) {
    for (let i = 0; i < 48; i += 3) {
      const dr = px[i] - c0r, dg = px[i + 1] - c0g, db = px[i + 2] - c0b;
      error += dr * dr + dg * dg + db * db;
    }
  } else {
    // palette: 0 = c0, 1 = c1, 2 = (2 c0 + c1) / 3, 3 = (2 c1 + c0) / 3
    const p2r = ((2 * c0r + c1r) / 3) | 0, p2g = ((2 * c0g + c1g) / 3) | 0, p2b = ((2 * c0b + c1b) / 3) | 0;
    const p3r = ((2 * c1r + c0r) / 3) | 0, p3g = ((2 * c1g + c0g) / 3) | 0, p3b = ((2 * c1b + c0b) / 3) | 0;
    const lr = c0r - c1r, lg = c0g - c1g, lb = c0b - c1b;
    const span = lr * lr + lg * lg + lb * lb, span3 = 3 * span, span5 = 5 * span;
    for (let i = 0; i < 16; i++) {
      const pr = px[i * 3], pg = px[i * 3 + 1], pb = px[i * 3 + 2];
      const t = 6 * ((pr - c1r) * lr + (pg - c1g) * lg + (pb - c1b) * lb);
      let k, qr, qg, qb;
      if (t < span) { k = 1; qr = c1r; qg = c1g; qb = c1b; }
      else if (t < span3) { k = 3; qr = p3r; qg = p3g; qb = p3b; }
      else if (t < span5) { k = 2; qr = p2r; qg = p2g; qb = p2b; }
      else { k = 0; qr = c0r; qg = c0g; qb = c0b; }
      code |= k << (i * 2);
      const dr = pr - qr, dg = pg - qg, db = pb - qb;
      error += dr * dr + dg * dg + db * db;
    }
  }
  if (error < d_score) { d_end0 = a; d_end1 = b; d_score = error; d_bits = code >>> 0; }
}

const D_W = [3, 0, 2, 1];
function d_refine() {
  let ar = 0, ag = 0, ab_ = 0, br = 0, bg = 0, bb = 0, aa = 0, ab = 0, b2 = 0;
  let code = d_bits;
  const px = dpx;
  for (let i = 0; i < 16; i++) {
    const u = D_W[code & 3], v = 3 - u;
    code >>>= 2;
    aa += u * u; ab += u * v; b2 += v * v;
    ar += px[i * 3] * u; ag += px[i * 3 + 1] * u; ab_ += px[i * 3 + 2] * u;
    br += px[i * 3] * v; bg += px[i * 3 + 1] * v; bb += px[i * 3 + 2] * v;
  }
  const det = aa * b2 - ab * ab;
  if (det <= 0) return;
  const h = (det / 2) | 0;
  const ch = x => { const y = Math.trunc((3 * x + h) / det); return y < 0 ? 0 : y > 255 ? 255 : y; };
  d_fit(d_pack(ch(ar * b2 - br * ab), ch(ag * b2 - bg * ab), ch(ab_ * b2 - bb * ab)),
    d_pack(ch(br * aa - ar * ab), ch(bg * aa - ag * ab), ch(bb * aa - ab_ * ab)));
}

// dpx に 16 画素を入れてから呼ぶ → out[o…] に 8 バイト
function d_encode(out, o, lor, log, lob, hir, hig, hib, sr, sg, sb) {
  d_score = D_MAX; d_end0 = 0; d_end1 = 0; d_bits = 0;
  const rr = hir - lor, rg_ = hig - log, rb_ = hib - lob;
  const ir = rr >> 4, ig = rg_ >> 4, ib = rb_ >> 4;
  d_fit(d_pack(hir - ir, hig - ig, hib - ib), d_pack(lor + ir, log + ig, lob + ib));
  if (d_score > 0 && rr * rr + rg_ * rg_ + rb_ * rb_ > 49) {
    let rg = 0, rb = 0, gb = 0;
    for (let i = 0; i < 48; i += 3) {
      const dr = dpx[i] * 16 - sr, dg = dpx[i + 1] * 16 - sg, db = dpx[i + 2] * 16 - sb;
      rg += dr * dg; rb += dr * db; gb += dg * db;
    }
    let fr = hir - ir, fg = hig - ig, fb = hib - ib, lr = lor + ir, lg = log + ig, lb = lob + ib, t;
    if (rg_ >= rr && rg_ >= rb_) {
      if (rg < 0) { t = fr; fr = lr; lr = t; }
      if (gb < 0) { t = fb; fb = lb; lb = t; }
    } else if (rb_ >= rr) {
      if (rb < 0) { t = fr; fr = lr; lr = t; }
      if (gb < 0) { t = fg; fg = lg; lg = t; }
    } else {
      if (rg < 0) { t = fg; fg = lg; lg = t; }
      if (rb < 0) { t = fb; fb = lb; lb = t; }
    }
    d_fit(d_pack(fr, fg, fb), d_pack(lr, lg, lb));
    const prev = d_score;
    d_refine();
    if (d_score < prev && d_score > 768) d_refine();
  }
  out[o] = d_end0 & 255; out[o + 1] = d_end0 >> 8;
  out[o + 2] = d_end1 & 255; out[o + 3] = d_end1 >> 8;
  const bits = d_bits;
  out[o + 4] = bits & 255; out[o + 5] = (bits >>> 8) & 255; out[o + 6] = (bits >>> 16) & 255; out[o + 7] = bits >>> 24;
}

export function encode_block_row_detail(src, rows, stride, w, out, o) {
  const nb = (w + 3) >> 2;
  for (let bx = 0; bx < nb; bx++) {
    let hir = 0, hig = 0, hib = 0, lor = 255, log = 255, lob = 255, sr = 0, sg = 0, sb = 0;
    for (let py = 0; py < 4; py++) {
      const ro = rows[py];
      for (let qx = 0; qx < 4; qx++) {
        let x = bx * 4 + qx;
        if (x >= w) x = w - 1;
        const s = ro + x * stride, d = (py * 4 + qx) * 3;
        const r = src[s], g = src[s + 1], b = src[s + 2];
        dpx[d] = r; dpx[d + 1] = g; dpx[d + 2] = b;
        sr += r; sg += g; sb += b;
        if (r > hir) hir = r; if (r < lor) lor = r;
        if (g > hig) hig = g; if (g < log) log = g;
        if (b > hib) hib = b; if (b < lob) lob = b;
      }
    }
    d_encode(out, o, lor, log, lob, hir, hig, hib, sr, sg, sb);
    o += 8;
  }
  return o;
}

// 画像全体（src: w×h、stride バイト/画素）→ DXT1。高さが 4 の倍数でなければ下端の行を繰り返す
export function encode_level(src, w, h, stride = 3, detail = false) {
  const enc = detail ? encode_block_row_detail : encode_block_row;
  const out = new Uint8Array(((w + 3) >> 2) * ((h + 3) >> 2) * 8);
  const rows = [0, 0, 0, 0], ls = w * stride;
  let o = 0;
  for (let y = 0; y < h; y += 4) {
    for (let k = 0; k < 4; k++) rows[k] = Math.min(y + k, h - 1) * ls;
    o = enc(src, rows, stride, w, out, o);
  }
  return out;
}

// ---------------------------------------------------------------- PIL の Image.resize(..., Image.BOX)
// Pillow の Resample.c（precompute_coeffs・normalize_coeffs_8bpc・ImagingResampleHorizontal/Vertical_8bpc）と同じ計算。
// 横 → 縦の 2 回に分け、間で 8 bit に丸める。
const PRECISION_BITS = 32 - 8 - 2;
const ONE = 1 << PRECISION_BITS, HALF = 1 << (PRECISION_BITS - 1);
const box_filter = x => (x > -0.5 && x <= 0.5 ? 1.0 : 0.0);

function precompute_coeffs(inSize, in0, in1, outSize) {
  const scale = (in1 - in0) / outSize;
  const filterscale = scale < 1.0 ? 1.0 : scale;
  const support = 0.5 * filterscale;
  const ksize = Math.ceil(support) * 2 + 1;
  const kk = new Int32Array(outSize * ksize);
  const bounds = new Int32Array(outSize * 2);
  const k = new Float64Array(ksize);
  const ss = 1.0 / filterscale;
  for (let xx = 0; xx < outSize; xx++) {
    const center = in0 + (xx + 0.5) * scale;
    let ww = 0.0;
    let xmin = Math.trunc(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5);
    if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    for (let x = 0; x < xmax; x++) {
      const w = box_filter((x + xmin - center + 0.5) * ss);
      k[x] = w;
      ww += w;
    }
    for (let x = 0; x < xmax; x++) {
      let v = ww !== 0.0 ? k[x] / ww : k[x];
      kk[xx * ksize + x] = v < 0 ? Math.trunc(-0.5 + v * ONE) : Math.trunc(0.5 + v * ONE);
    }
    bounds[xx * 2] = xmin;
    bounds[xx * 2 + 1] = xmax;
  }
  return { bounds, kk, ksize };
}

const clip8 = s => { s >>= PRECISION_BITS; return s < 0 ? 0 : s > 255 ? 255 : s; };

// 行を 1 本ずつ受け取って縮める（大きな画像を全部メモリに広げずに済むように）
export class BoxStream {
  constructor(w, h, ow, oh) {
    Object.assign(this, { w, h, ow, oh });
    this.H = precompute_coeffs(w, 0, w, ow);
    this.V = precompute_coeffs(h, 0, h, oh);
    this.needH = ow !== w;
    this.out = new Uint8Array(ow * oh * 3);
    this.rows = new Map();      // 入力の行番号 → 横に縮めた行（RGB）
    this.y = 0;                 // 次に受け取る行
    this.yy = 0;                // 次に作る出力の行
  }

  push(src, off, stride) {
    const y = this.y++;
    const { ow, H } = this;
    const row = new Uint8Array(ow * 3);
    if (this.needH) {
      const { bounds, kk, ksize } = H;
      for (let xx = 0; xx < ow; xx++) {
        const xmin = bounds[xx * 2], xmax = bounds[xx * 2 + 1], kb = xx * ksize;
        let s0 = HALF, s1 = HALF, s2 = HALF;
        for (let x = 0; x < xmax; x++) {
          const p = off + (x + xmin) * stride, c = kk[kb + x];
          s0 += src[p] * c; s1 += src[p + 1] * c; s2 += src[p + 2] * c;
        }
        row[xx * 3] = clip8(s0); row[xx * 3 + 1] = clip8(s1); row[xx * 3 + 2] = clip8(s2);
      }
    } else {
      for (let x = 0; x < ow; x++) {
        row[x * 3] = src[off + x * stride]; row[x * 3 + 1] = src[off + x * stride + 1]; row[x * 3 + 2] = src[off + x * stride + 2];
      }
    }
    this.rows.set(y, row);
    this._emit();
  }

  _emit() {
    const { ow, oh, out } = this;
    const { bounds, kk, ksize } = this.V;
    while (this.yy < oh) {
      const yy = this.yy, ymin = bounds[yy * 2], ycnt = bounds[yy * 2 + 1];
      if (this.y < ymin + ycnt) break;
      const kb = yy * ksize, o = yy * ow * 3;
      const src = [];
      for (let j = 0; j < ycnt; j++) src.push(this.rows.get(ymin + j));
      for (let i = 0; i < ow * 3; i++) {
        let s = HALF;
        for (let j = 0; j < ycnt; j++) s += src[j][i] * kk[kb + j];
        out[o + i] = clip8(s);
      }
      this.yy++;
      const next = this.yy < oh ? bounds[this.yy * 2] : Infinity;
      for (const k of [...this.rows.keys()]) if (k < next) this.rows.delete(k);
    }
  }
}

export function box_resize(src, w, h, ow, oh, stride = 3) {
  const s = new BoxStream(w, h, ow, oh);
  for (let y = 0; y < h; y++) s.push(src, y * w * stride, stride);
  return s.out;
}

// ---------------------------------------------------------------- 全ミップ（bc1.encode_mipchain と同じ）
// 最大の段は行を少しずつ受け取り（push）、その場で DXT1 にしながら 1 段下の画像を作る。
//
// pad = true のときは、幅・高さを 4 の倍数に広げた画像（右端の列・下端の行を繰り返す）として全ミップを作る。
// WebGL（ANGLE）は DXT1 の最大の段の幅・高さが 4 の倍数でないと受け付けないため（下の段は何でもよい）。
// 最大の段のバイト列は native と同じ（native も 4 の倍数まで端を繰り返して圧縮する）。下の段は広げた画像を縮めたもの。
export class MipEncoder {
  constructor(w, h, pad = false, detail = false) {
    this.detail = detail;
    this.enc = detail ? encode_block_row_detail : encode_block_row;
    this.sw = w;                              // 受け取る行の幅
    this.sh = h;
    if (pad) { w = (w + 3) & ~3; h = (h + 3) & ~3; }
    Object.assign(this, { w, h });
    this.top = new Uint8Array(((w + 3) >> 2) * ((h + 3) >> 2) * 8);
    this.o = 0;
    this.buf = new Uint8Array(w * 3 * 4);     // ブロック 1 列分の行（RGB）
    this.n = 0;                               // buf にたまった行数
    this.y = 0;
    this.down = w === 1 && h === 1 ? null : new BoxStream(w, h, Math.max(1, w >> 1), Math.max(1, h >> 1));
  }

  // src の off から始まる 1 行（stride バイト/画素、幅 sw）
  push(src, off, stride) {
    const { w, sw, buf } = this;
    const b = this.n * w * 3;
    if (stride === 3) buf.set(src.subarray(off, off + sw * 3), b);
    else for (let x = 0; x < sw; x++) { buf[b + x * 3] = src[off + x * stride]; buf[b + x * 3 + 1] = src[off + x * stride + 1]; buf[b + x * 3 + 2] = src[off + x * stride + 2]; }
    for (let x = sw; x < w; x++) { buf[b + x * 3] = buf[b + sw * 3 - 3]; buf[b + x * 3 + 1] = buf[b + sw * 3 - 2]; buf[b + x * 3 + 2] = buf[b + sw * 3 - 1]; }
    this._row(b);
  }

  _row(b) {
    if (this.down) this.down.push(this.buf, b, 3);
    this.y++;
    if (++this.n === 4) this._block();
  }

  // 帯（rows 行）をまとめて渡す
  push_rows(src, rows, stride, off = 0) {
    const ls = this.sw * stride;
    for (let y = 0; y < rows; y++) this.push(src, off + y * ls, stride);
  }

  _block() {
    const ls = this.w * 3, n = this.n;
    const rows = [0, 1, 2, 3].map(k => Math.min(k, n - 1) * ls);    // 下端は最後の行を繰り返す
    this.o = this.enc(this.buf, rows, 3, this.w, this.top, this.o);
    this.n = 0;
  }

  // → [{w, h, data}, …]
  finish() {
    if (this.y !== this.sh) throw new Error(`MipEncoder: ${this.y} / ${this.sh} rows`);
    while (this.y < this.h) {                 // 4 の倍数まで下端の行を繰り返す（pad のとき）
      const ls = this.w * 3, last = ((this.n + 3) % 4) * ls;
      const b = this.n * ls;
      this.buf.copyWithin(b, last, last + ls);
      this._row(b);
    }
    if (this.n) this._block();
    const levels = [{ w: this.w, h: this.h, data: this.top }];
    if (!this.down) return levels;
    let { ow: w, oh: h, out: img } = this.down;
    this.down = null;
    for (;;) {
      levels.push({ w, h, data: encode_level(img, w, h, 3, this.detail) });
      if (w === 1 && h === 1) break;
      const nw = Math.max(1, w >> 1), nh = Math.max(1, h >> 1);
      img = box_resize(img, w, h, nw, nh, 3);
      w = nw; h = nh;
    }
    return levels;
  }
}

// RGB（w×h×3）→ [{w, h, data}, …]（最大から 1×1 まで）
// detail = true は bc1.encode_mipchain(..., detail=True)（texture_bc1.dll）と同じ
export function encode_mipchain(w, h, rgb, stride = 3, pad = false, detail = false) {
  const m = new MipEncoder(w, h, pad, detail);
  m.push_rows(rgb, h, stride);
  return m.finish();
}

// ---------------------------------------------------------------- Worker
async function decode(bytes) {
  const blob = new Blob([bytes]);
  try {
    return await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  } catch (e) {
    return await createImageBitmap(blob);
  }
}

// 画像を BAND 行ずつ RGBA で読む → each(rgba, rows, y)
function bands(bmp, each) {
  const w = bmp.width, h = bmp.height;
  const bh = Math.min(BAND, h);
  const cv = new OffscreenCanvas(w, bh);
  const g = cv.getContext('2d', { willReadFrequently: true, alpha: true });
  g.imageSmoothingEnabled = false;
  g.globalCompositeOperation = 'copy';
  for (let y = 0; y < h; y += bh) {
    const n = Math.min(bh, h - y);
    g.clearRect(0, 0, w, bh);
    g.drawImage(bmp, 0, y, w, n, 0, 0, w, n);
    each(g.getImageData(0, 0, w, n).data, n, y);
  }
}

async function work({ id, bytes, mode = 'auto', detail = false }) {
  const bmp = await decode(bytes);
  const w = bmp.width, h = bmp.height;
  try {
    if (mode === 'auto') mode = Math.max(w, h) < BIG ? 'rgb' : 'bc1';
    if (mode === 'bc1') {
      const m = new MipEncoder(w, h, true, !!detail);     // WebGL のため最大の段を 4 の倍数に広げる
      bands(bmp, (px, n) => m.push_rows(px, n, 4));
      bmp.close();
      const levels = m.finish();
      const uv_scale = [w / levels[0].w, h / levels[0].h];
      return [{ id, w, h, comps: 3, data: null, levels, uv_scale }, levels.map(l => l.data.buffer)];
    }
    const comps = { rgb: 3, rgba: 4, l: 1 }[mode];
    if (!comps) throw new Error('bc1_worker: mode ' + mode);
    const data = new Uint8Array(w * h * comps);
    bands(bmp, (px, n, y) => {
      if (comps === 4) { data.set(px, y * w * 4); return; }
      let o = y * w * comps;
      for (let i = 0; i < n * w * 4; i += 4) {
        data[o++] = px[i];
        if (comps === 3) { data[o++] = px[i + 1]; data[o++] = px[i + 2]; }
      }
    });
    bmp.close();
    return [{ id, w, h, comps, data, levels: null }, [data.buffer]];
  } catch (e) {
    bmp.close?.();
    throw e;
  }
}

if (typeof WorkerGlobalScope !== 'undefined' && typeof self !== 'undefined' && self instanceof WorkerGlobalScope) {
  self.onmessage = async ev => {
    const id = ev.data && ev.data.id;
    try {
      const [msg, transfer] = await work(ev.data);
      self.postMessage(msg, transfer);
    } catch (e) {
      self.postMessage({ id, error: String((e && e.message) || e) });
    }
  };
}
