// 細かい波とうねり（native/wavefield.py の描画時に使う部分）。
// spectrum() の表（FFT と numpy の乱数で作る）は export/bakes/water.py で焼いたものを読む。
// group_surface() は書き出し時に Python で済ませる（結果は各メッシュの Patches の入力になる）。
// GLSL の FIELD / VERTEX は shaders.mainVS / mainFS に連結済み（web/gen/shaders.js）。
import { bake } from './bake.js';

export const LENGTH = 14.;
export const PERIOD = 8.;

const rint = x => { const r = Math.round(x); return (Math.abs(x % 1) === 0.5 && r % 2 !== 0) ? r - 1 : r; };

let _spectrum = null;
/** → [NDArray (frames, side, side, 4) u1, height_scale]（Python の spectrum() と同じ。bake 済みのもの） */
export function spectrum() {
  if (_spectrum === null) _spectrum = [bake.arr('wavefield.spectrum'), bake.json('wavefield.height_scale')];
  return _spectrum;
}

/** 昇順の描画範囲から、近くで水面の詳細版を描く部分だけ引く。
 *  runs: [[start, count], …]、holes: [[a, b], …] → [[start, count], …]（Python のジェネレーターを配列にしたもの） */
export function subtract(runs, holes) {
  const out = [];
  let j = 0;
  for (const run of runs) {
    let start = run[0];
    const end = start + run[1];
    while (j < holes.length && holes[j][1] <= start) j++;
    while (j < holes.length && holes[j][0] < end) {
      const [a, b] = holes[j];
      if (a > start) out.push([start, Math.trunc(a - start)]);
      start = Math.max(start, Math.trunc(b));
      if (b > end) break;          // 次の描画範囲まで続いている場合は同じ区間を残す。
      j++;
    }
    if (start < end) out.push([start, end - start]);
  }
  return out;
}

const flatOf = a => (a && a.data !== undefined && a.shape !== undefined ? a.data : a);

/** カメラ近くの水面にだけ、波の長さより細かな格子を張る。
 *  batches の形（どちらでもよい）:
 *   - 平たい形（推奨）: [ranges NDArray (n,2), vertices NDArray (N,3,4) f4（全区画を連結）, centers NDArray (n,3), offsets NDArray (n+1)]
 *     区画 i の頂点は vertices の三角形 offsets[i] .. offsets[i+1]
 *   - Python と同じ形: [ranges NDArray (n,2), [NDArray (k,3,4), …], centers NDArray (n,3)] */
export class Patches {
  constructor(batches) {
    const [ranges, vertices, centers, offsets] = batches;
    const R = flatOf(ranges);
    const n = ranges.shape ? ranges.shape[0] : Math.floor(R.length / 2);
    this.ranges = [];
    for (let i = 0; i < n; i++) this.ranges.push([R[i * 2], R[i * 2 + 1]]);
    this.centers = Float64Array.from(flatOf(centers));
    if (Array.isArray(vertices)) {
      // 区画ごとの配列 → 連結
      this.offsets = new Int32Array(vertices.length + 1);
      let total = 0;
      vertices.forEach((v, i) => { total += flatOf(v).length; this.offsets[i + 1] = total / 12; });
      this.vertices = new Float32Array(total);
      let o = 0;
      for (const v of vertices) { const d = flatOf(v); this.vertices.set(d, o); o += d.length; }
    } else {
      this.vertices = flatOf(vertices) instanceof Float32Array ? flatOf(vertices) : Float32Array.from(flatOf(vertices));
      this.offsets = Int32Array.from(flatOf(offsets));
    }
    this.key = this.vao = null;
    this.lod = null;
    this.objects = [];
    this.count = 0;
    this.holes = [];
  }

  release() {
    for (const obj of this.objects.slice().reverse()) obj.release();
    this.objects.length = 0;
    this.vao = null;
    this.key = null;
  }

  // r: 描画エンジン（r.quality, r.ctx, r.prog_main を使う）。split = water._split_triangle
  begin(r, eye, part, total, split) {
    // 視点を 4 m 刻みで追跡。区画の対角線の半分と原点の丸め量を含めて余分に描く。
    const radius = [0., 21., 32., 41., 49.][r.quality];
    const key = [r.quality, rint(eye[0] * .25), rint(eye[1] * .25), rint(eye[2] * .25)];
    if (this.key === null || this.key.some((v, i) => v !== key[i])) {
      const cx = key[1] * 4, cy = key[2] * 4, cz = key[3] * 4;
      const lim = (radius + 20.) ** 2;
      const near = [];
      const C = this.centers;
      for (let i = 0; i < this.ranges.length; i++) {
        const dx = C[i * 3] - cx, dy = C[i * 3 + 1] - cy, dz = C[i * 3 + 2] - cz;
        if (dx * dx + dy * dy + dz * dz < lim) near.push(i);
      }
      this.count = 0;
      if (near.length) {
        let len = 0;
        for (const i of near) len += (this.offsets[i + 1] - this.offsets[i]) * 12;
        const items = new Float32Array(len);
        let o = 0;
        for (const i of near) {
          const seg = this.vertices.subarray(this.offsets[i] * 12, this.offsets[i + 1] * 12);
          items.set(seg, o);
          o += seg.length;
        }
        if (this.vao === null || this.lod !== r.quality) {
          this.release();
          this.lod = r.quality;
          const [weights, pattern] = split([1, 12, 16, 20, 24][r.quality]);
          const ctx = r.ctx;
          const v = ctx.buffer(weights), idx = ctx.index_buffer(pattern);
          this.data = ctx.buffer(null, { size: Math.max(items.byteLength, 262144), dynamic: true });
          this.vao = ctx.vertex_array(r.prog_main, [
            [v, '3f', 'aPos'],
            [this.data, '4f 4f 4f /i', 'aWater0', 'aWater1', 'aWater2']], { index_buffer: idx, index_element_size: 4 });
          this.objects.push(v, idx, this.data, this.vao);
        }
        if (this.data.size < items.byteLength) this.data.orphan(items.byteLength);
        this.data.write(items);
        this.count = len / 12;
        this.holes = near.map(i => this.ranges[i].slice());
      }
      this.key = key;
    }
    if (!this.count) return part;
    r.prog_main.set('uWaveEye', [eye[0], eye[1], eye[2], radius]);
    return subtract(part != null ? part : [[0, total]], this.holes);
  }

  draw(p) {
    if (this.count) {
      p.set('uWavePatch', true);
      this.vao.render(4 /* TRIANGLES */, { instances: this.count });
      p.set('uWavePatch', false);
    }
  }
}
