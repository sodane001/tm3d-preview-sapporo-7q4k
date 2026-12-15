// 札幌の水面（native/water.py の描画時に使う部分）。
// 読み込み時の処理（level_terrain, refine_shore, Banks, basins, river_levels, level_grid, shore_distance …）は
// Python の prepare() で済んでいるので移植しない（結果は r.map.water_planes / r.map.footings などで届く）。
import * as mgl from './mgl.js';
import * as np from './np.js';
import * as wavefield from './wavefield.js';

// numpy の rint / Python の round（偶数への丸め）
export function _rint(x) {
  const r = Math.round(x);
  return (Math.abs(x % 1) === 0.5 && r % 2 !== 0) ? r - 1 : r;
}

// NDArray / 型付き配列 / 配列 → 添字で読めるもの
const flatOf = a => (a && a.data !== undefined && a.shape !== undefined ? a.data : a);

/** 各辺を n 分割する重心座標と、元の巻き順にそろえた三角形の表。
 *  → [Float32Array (k*3) 重み, Uint32Array (t*3) 三角形]（Python の (k,3) f4, (t,3) u4 を平たくしたもの） */
export function _split_triangle(n) {
  const weights = [], triangles = [], index = new Map();
  const key = (i, j) => i * 100003 + j;
  for (let j = 0; j <= n; j++) {
    for (let i = 0; i <= n - j; i++) {
      index.set(key(i, j), weights.length / 3);
      weights.push((n - i - j) / n, i / n, j / n);
    }
  }
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n - j; i++) {
      const a = index.get(key(i, j)), b = index.get(key(i + 1, j)), c = index.get(key(i, j + 1));
      triangles.push(a, b, c);
      if (i + j + 1 < n) triangles.push(b, index.get(key(i + 1, j + 1)), c);
    }
  }
  return [new Float32Array(weights), new Uint32Array(triangles)];
}

/** 視野に入る一番近い水域で、鏡像を描く面を決定。遠くの水は地図へのレイで補う。
 *  points: NDArray (n,8)（r.map.water_planes）。→ [a,b,c,d] または null */
export function select_plane(points, cam, ground, fountains, limit) {
  if (points == null) return null;
  const P = flatOf(points);
  const n = points.shape ? points.shape[0] : Math.floor(P.length / 8);
  if (!n) return null;
  const eye = cam.eye, vp = cam.vp;
  // vp[:2,:3] の行ごとの長さ
  const r0 = Math.hypot(vp[0], vp[1], vp[2]), r1 = Math.hypot(vp[4], vp[5], vp[6]);
  const lim2 = limit * limit;
  let best = Infinity, bestIdx = -1, anyKeep = false;
  for (let i = 0; i < n; i++) {
    const o = i * 8;
    const vx = P[o] - eye[0], vy = P[o + 1] - eye[1], vz = P[o + 2] - eye[2];
    const d2 = vx * vx + vy * vy + vz * vz;
    if (!(d2 < lim2 && vy < -.16)) continue;
    if (!ground && !(P[o + 7] === 1)) continue;
    if (!fountains && !(P[o + 7] === 0)) continue;
    anyKeep = true;
    // ndc = v @ vp[[0,1,3], :3].T
    const nx = vx * vp[0] + vy * vp[1] + vz * vp[2];
    const ny = vx * vp[4] + vy * vp[5] + vz * vp[6];
    const nw = vx * vp[12] + vy * vp[13] + vz * vp[14];
    const radius = P[o + 6];
    const inside = (nw > -radius) && (Math.abs(nx) - nw < radius * r0) && (Math.abs(ny) - nw < radius * r1);
    if (!inside) continue;
    const s = Math.max(1, nw);
    const px = nx / s, py = ny / s;
    const score = d2 * (1 + .23 * (px * px + py * py));
    if (score < best) { best = score; bestIdx = i; }
  }
  if (!anyKeep || bestIdx < 0) return null;
  const o = bestIdx * 8;
  let nv = [P[o + 3], P[o + 4], P[o + 5]];
  const len = Math.hypot(nv[0], nv[1], nv[2]);
  nv = nv.map(v => v / len);
  const plane = [nv[0], nv[1], nv[2], -(nv[0] * P[o] + nv[1] * P[o + 1] + nv[2] * P[o + 2])];
  if (nv[0] * eye[0] + nv[1] * eye[1] + nv[2] * eye[2] + plane[3] <= .10) return null;
  return plane;
}

/** 法線が単位長の面でカメラを反転。波で少し画面の外まで見えるので画角も広げる。 */
export function reflected_camera(cam, plane, overscan) {
  const refl = np.eye4();
  for (let r = 0; r < 3; r++) for (let c = 0; c < 4; c++) refl[r * 4 + c] -= 2 * plane[r] * plane[c];
  const vp = np.matmul(cam.vp, refl);
  for (let k = 0; k < 8; k++) vp[k] /= overscan;
  const e = cam.eye;
  const eye = [0, 1, 2].map(r => refl[r * 4] * e[0] + refl[r * 4 + 1] * e[1] + refl[r * 4 + 2] * e[2] + refl[r * 4 + 3]);
  return { ...cam, eye, vp, inv: np.inv4(vp) };
}

/** カメラのそばに水面があるときだけ、空・橋・街路樹・窓の鏡像を描く。 */
export class Mirror {
  static OVERSCAN = 1.21;
  get OVERSCAN() { return Mirror.OVERSCAN; }

  constructor(ctx) {
    this.ctx = ctx;
    this.fbo = this.color = this.depth = this.plane = this.camera = null;
    const [wave, height_scale] = wavefield.spectrum();
    this.height_scale = height_scale;
    // wave: NDArray (frames, side, side, 4) u1 → size [w, h, d]
    this.waves = ctx.texture3d(wave.shape.slice(0, 3).reverse(), 4, wave.data);
    this.waves.build_mipmaps();
    this.waves.filter = [mgl.LINEAR_MIPMAP_LINEAR, mgl.LINEAR];
    this.piers = new Float32Array(12 * 4);
  }

  /** 橋脚の座標系を、同じ位置で生じる白波と後流の描画にも使う。points: NDArray (n,4)（r.map.footings） */
  footings(p, eye, points) {
    const P = flatOf(points);
    const n = points.shape ? points.shape[0] : Math.floor(P.length / 4);
    const near = [];
    const ex = eye[0], ez = eye[2];
    for (let i = 0; i < n; i++) {
      const dx = P[i * 4] - ex, dz = P[i * 4 + 1] - ez;
      const d = dx * dx + dz * dz;
      if (d < 225 * 225) near.push([d, i]);
    }
    if (near.length) {
      near.sort((a, b) => a[0] - b[0]);
      const take = near.slice(0, 12);
      this.piers.fill(0);
      take.forEach(([, i], k) => this.piers.set(P.subarray ? P.subarray(i * 4, i * 4 + 4) : P.slice(i * 4, i * 4 + 4), k * 4));
      p.write('uFootings', this.piers);
      p.set('uFootingCount', take.length);
    } else {
      p.set('uFootingCount', 0);
    }
  }

  _clear() {
    if (this.fbo !== null) {
      this.fbo.release();
      this.depth.release();
      this.color.release();
      this.fbo = this.color = this.depth = null;
    }
  }

  begin(points, cam, size, quality, ground, fountains) {
    this.plane = null;
    if (quality === 0) return false;
    this.plane = select_plane(points, cam, ground, fountains, [0, 80, 156, 210, 300][quality]);
    if (this.plane === null) return false;
    this.camera = reflected_camera(cam, this.plane, this.OVERSCAN);
    const scale = Math.min([0., .48, .68, .83, 1.][quality], 2560. / Math.max(1, Math.max(...size)));
    const res = size.map(w => Math.max(1, _rint(w * scale)));
    if (this.fbo === null || this.fbo.size[0] !== res[0] || this.fbo.size[1] !== res[1]) {
      this._clear();
      this.color = this.ctx.texture(res, 4, null, { dtype: 'f2' });
      this.depth = this.ctx.depth_texture(res);
      this.depth.compare_func = '';
      this.depth.filter = [mgl.NEAREST, mgl.NEAREST];
      this.color.repeat_x = this.color.repeat_y = false;
      this.depth.repeat_x = this.depth.repeat_y = false;
      this.fbo = this.ctx.framebuffer([this.color], this.depth);
    }
    this.fbo.use();
    this.fbo.clear(0, 0, 0, 0, { depth: 1. });
    return true;
  }

  bind(p) {
    p.set('uMirrorPlane', this.plane === null ? [0, 0, 0, 0] : [...this.plane]);
    if (this.plane === null) return;
    this.color.build_mipmaps(0, Math.min(5, Math.trunc(Math.log2(Math.max(...this.color.size)))));
    this.color.use(12);
    this.depth.use(13);
    p.set('uMirror', 12);
    p.set('uMirrorDepth', 13);
    p.write('uMirrorVP', np.glmat(this.camera.vp));
  }

  release() {
    this._clear();
    this.waves.release();
  }
}
