// 写真テクスチャの展開と S3TC（DXT1 / BC1）圧縮（native/bc1.py に当たる）。
//
//   import * as bc1 from './bc1.js'
//   const img = await bc1.encode(id, bytes, mode, {detail})   // bytes: JPEG / WebP / PNG（ArrayBuffer か Uint8Array）
//       detail: true = 札幌用の詳しい圧縮（native の encode_mipchain(..., detail=True)・texture_bc1.dll と同じ結果）
//       mode: 'auto'（既定: 長い辺 2048 以上は DXT1、それ未満は RGB）| 'bc1' | 'rgb' | 'rgba' | 'l'
//       → {id, w, h, comps, data, levels}（native の P.textures の値 (size, comps, data, levels) と同じ中身）
//   const tex = bc1.upload(ctx, img)                 // → mgl の Texture と同じように使える（use / filter / anisotropy / repeat_x …）
//   const tex = bc1.upload(ctx, levels)              // DXT1 の全ミップ [{w, h, data}, …] だけを渡してもよい
//
// 注意: WebGL は DXT1 の最大の段の幅・高さが 4 の倍数でないと受け付けない。そのため worker は幅・高さを
// 4 の倍数に広げて（右端・下端の画素を繰り返して）圧縮する。tex.size は広げた大きさ、tex.image_size は元の大きさ、
// tex.uv_scale = [元の幅 / 広げた幅, 元の高さ / 広げた高さ]（4 の倍数の画像では [1, 1]）。
// 元の画像全体を貼るには、テクスチャ座標に uv_scale を掛ける（9857 px の航空写真なら 0.9997。掛けなくても 3 px 未満のずれ）。
//
// 圧縮は Web Worker（bc1_worker.js）の組で並列に行う。s3tc が使えない環境では、DXT1 を RGB に戻して送る
// （generateMipmap でミップを作る）。最初から s3tc がないと分かっていれば mode = 'rgb' で展開した方が速い。

import { Texture, LINEAR, LINEAR_MIPMAP_LINEAR } from './mgl.js';

export const GL_COMPRESSED_RGB_S3TC_DXT1 = 0x83F0;

// ---------------------------------------------------------------- Worker の組
class Pool {
  constructor(n) {
    this.n = n;
    this.workers = [];      // {w, busy}
    this.queue = [];        // {msg, transfer, resolve, reject}
    this.jobs = new Map();  // 番号 → {resolve, reject, worker}
    this.seq = 0;
  }
  _spawn() {
    const w = new Worker(new URL('./bc1_worker.js', import.meta.url), { type: 'module' });
    const slot = { w, busy: false };
    w.onmessage = ev => {
      const job = this.jobs.get(ev.data.id);
      this.jobs.delete(ev.data.id);
      slot.busy = false;
      if (job) {
        const d = ev.data;
        d.id = job.id;
        if (d.error) job.reject(new Error(d.error)); else job.resolve(d);
      }
      this._next();
    };
    w.onerror = ev => {
      // 壊れた worker は捨てる（仕事は失敗にする）
      for (const [k, job] of this.jobs) if (job.slot === slot) { job.reject(new Error(ev.message || 'bc1 worker error')); this.jobs.delete(k); }
      this.workers = this.workers.filter(s => s !== slot);
      w.terminate();
      this._next();
    };
    this.workers.push(slot);
    return slot;
  }
  run(id, bytes, mode, detail) {
    return new Promise((resolve, reject) => {
      this.queue.push({ id, bytes, mode, detail, resolve, reject });
      this._next();
    });
  }
  _next() {
    while (this.queue.length) {
      let slot = this.workers.find(s => !s.busy);
      if (!slot && this.workers.length < this.n) slot = this._spawn();
      if (!slot) return;
      const job = this.queue.shift();
      const seq = ++this.seq;
      slot.busy = true;
      job.slot = slot;
      this.jobs.set(seq, job);
      let buf = job.bytes;
      // ArrayBuffer はそのまま worker へ移す（呼び出し側では使えなくなる）。Uint8Array など（bake.bytes の戻り値は
      // 読み込んだファイルの一部のことがある）は写してから渡すので、元の配列はそのまま使える
      if (ArrayBuffer.isView(buf)) buf = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength).slice().buffer;
      slot.w.postMessage({ id: seq, bytes: buf, mode: job.mode, detail: !!job.detail }, [buf]);
    }
  }
  terminate() {
    for (const s of this.workers) s.w.terminate();
    this.workers = [];
    for (const job of this.queue) job.reject(new Error('bc1 pool terminated'));
    this.queue = [];
  }
}

const hc = (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) || 4;
export const WORKERS = Math.max(1, Math.min(6, hc - 1));
let pool = null;

// 画像を展開（と圧縮）する。bytes が ArrayBuffer なら worker へ移る（以後、呼び出し側では使えない）。Uint8Array なら写して渡す。
export async function encode(id, bytes, mode = 'auto', { detail = false } = {}) {
  if (!pool) pool = new Pool(WORKERS);
  const r = await pool.run(id, bytes, mode, detail);
  r.id = id;
  return r;
}

// worker を止める（地図を閉じたときなど）
export function shutdown() {
  if (pool) pool.terminate();
  pool = null;
}

// ---------------------------------------------------------------- GPU へ渡す
// DXT1 → RGB（s3tc が使えないときの予備）。4 色モード（c0 > c1）と 3 色モードの両方に対応
export function decode_bc1(w, h, data) {
  const out = new Uint8Array(w * h * 3);
  const nbx = (w + 3) >> 2, nby = (h + 3) >> 2;
  const pal = new Int32Array(12);
  for (let by = 0; by < nby; by++) for (let bx = 0; bx < nbx; bx++) {
    const o = (by * nbx + bx) * 8;
    const c0 = data[o] | (data[o + 1] << 8), c1 = data[o + 2] | (data[o + 3] << 8);
    const bits = (data[o + 4] | (data[o + 5] << 8) | (data[o + 6] << 16) | (data[o + 7] << 24)) >>> 0;
    const ex = c => [((c >> 11) & 31) * 255 / 31, ((c >> 5) & 63) * 255 / 63, (c & 31) * 255 / 31];
    const a = ex(c0), b = ex(c1);
    for (let k = 0; k < 3; k++) {
      pal[k] = Math.round(a[k]); pal[3 + k] = Math.round(b[k]);
      if (c0 > c1) { pal[6 + k] = Math.round((2 * a[k] + b[k]) / 3); pal[9 + k] = Math.round((a[k] + 2 * b[k]) / 3); }
      else { pal[6 + k] = Math.round((a[k] + b[k]) / 2); pal[9 + k] = 0; }
    }
    for (let py = 0; py < 4; py++) {
      const y = by * 4 + py;
      if (y >= h) break;
      for (let px = 0; px < 4; px++) {
        const x = bx * 4 + px;
        if (x >= w) break;
        const s = ((bits >>> (2 * (py * 4 + px))) & 3) * 3, d = (y * w + x) * 3;
        out[d] = pal[s]; out[d + 1] = pal[s + 1]; out[d + 2] = pal[s + 2];
      }
    }
  }
  return out;
}

// DXT1 の全ミップを持つテクスチャ。mgl の Texture のメソッド（use・filter・anisotropy・repeat_x/y・release）をそのまま使う
function compressed(ctx, levels) {
  const gl = ctx.gl;
  const t = Object.create(Texture.prototype);
  const { w, h } = levels[0];
  Object.assign(t, { ctx, target: gl.TEXTURE_2D, size: [w, h], width: w, height: h, components: 3, dtype: 'f1',
    compressed: true, fmt: [GL_COMPRESSED_RGB_S3TC_DXT1, gl.RGB, gl.UNSIGNED_BYTE] });
  t.glo = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t.glo);
  levels.forEach((l, i) => gl.compressedTexImage2D(gl.TEXTURE_2D, i, GL_COMPRESSED_RGB_S3TC_DXT1, l.w, l.h, 0, l.data));
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_BASE_LEVEL, 0);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAX_LEVEL, levels.length - 1);
  // 圧縮テクスチャは書き換え・ミップの作り直しができない（全段そろっている）
  t.build_mipmaps = () => {};
  t.write = () => { throw new Error('compressed texture is read-only'); };
  t.filter = [LINEAR_MIPMAP_LINEAR, LINEAR];
  return t;
}

// img = encode() の結果（または DXT1 のミップの配列）→ テクスチャ。
// renderer._texture と同じ設定にする: mip = true ならミップ付き（LINEAR_MIPMAP_LINEAR, LINEAR）と aniso、
// 端は繰り返さない。
export function upload(ctx, img, { mip = true, aniso = null } = {}) {
  if (Array.isArray(img)) img = { w: img[0].w, h: img[0].h, comps: 3, data: null, levels: img };
  let t;
  if (img.levels) {
    const lw = img.levels[0].w, lh = img.levels[0].h;
    if (ctx.s3tc && lw % 4 === 0 && lh % 4 === 0) {
      t = compressed(ctx, img.levels);
    } else {
      // s3tc がない（または最大の段が 4 の倍数でない）: RGB に戻して送る
      t = ctx.texture([lw, lh], 3, decode_bc1(lw, lh, img.levels[0].data), { alignment: 1 });
      if (mip) t.build_mipmaps();
    }
    // 4 の倍数に広げた分を除いた、元の画像の範囲（テクスチャ座標）
    t.image_size = [img.w, img.h];
    t.uv_scale = img.uv_scale || [img.w / lw, img.h / lh];
  } else {
    t = ctx.texture([img.w, img.h], img.comps, img.data, { alignment: 1 });
    t.image_size = [img.w, img.h];
    t.uv_scale = [1, 1];
    if (mip) t.build_mipmaps();
  }
  if (mip) {
    t.filter = [LINEAR_MIPMAP_LINEAR, LINEAR];
    if (aniso != null) t.anisotropy = aniso;
  } else {
    t.filter = [LINEAR, LINEAR];
  }
  t.repeat_x = false;
  t.repeat_y = false;
  return t;
}
