// 札幌の近景用の枝と葉（native/foliage.py）。
// crowns() は prepare() で済んでいる（結果 = r.map.trees: NDArray (n, 16) f4）。
// leaf_arrays() と template(pine) は numpy の乱数で作るので、export/bakes/plants.py で焼いたものを読む。
import * as mgl from './mgl.js';
import * as np from './np.js';
import { bake, NDArray } from './bake.js';
import { SHADERS } from './gen/shaders.js';
import * as shadow_detail from './shadow_detail.js';
import * as night_lights from './night_lights.js';
import * as seasons from './seasons.js';

export const _VERTEX = SHADERS['foliage._VERTEX'];
export const _FRAGMENT = SHADERS['foliage._FRAGMENT'];
export const _DEPTH = SHADERS['foliage._DEPTH'];

// mgl.js の Program は「in vec4 a, b;」のように 1 行に並べた属性を 1 つ目しか拾わない（属性の場所が決まらない）。
// 頂点シェーダーの入力を 1 行ずつに分けてから渡す（宣言の順は変えない）。
export function split_inputs(src) {
  return src.replace(/^([ \t]*)in[ \t]+(\w+)[ \t]+(\w+(?:[ \t]*,[ \t]*\w+)+)[ \t]*;/gm,
    (_, sp, type, names) => names.split(',').map(n => `${sp}in ${type} ${n.trim()};`).join('\n'));
}

const ROW = 16;   // r.map.trees の 1 行（中心・seed・外形・針葉樹・葉色・天空光・枝の付け根・幹の色）

/** 地図の読み込み時（prepare）に Python で済ませる。Web 版では r.map.trees を使うこと。 */
export function crowns(d) {
  throw new Error('foliage.crowns は prepare() で済んでいる（r.map.trees を使う）');
}

/** RGBA の 2D 配列の束 → NDArray (14, 256, 256, 4) u1（Python の leaf_arrays() を焼いたもの） */
export function leaf_arrays() {
  return bake.arr('foliage.leaf_arrays');
}

/** → [頂点 NDArray (n, 15) f4, 添字 NDArray (m,) u2, 区切り [4 ints]]（Python の template(pine) を焼いたもの） */
export function template(pine) {
  const k = 'foliage.template.' + (pine ? 'pine' : 'broadleaf');
  return [bake.arr(k + '.vertices'), bake.arr(k + '.indices'), bake.json(k + '.sizes')];
}

const flatOf = a => (a && a.data !== undefined && a.shape !== undefined ? a.data : a);

/** 視錐台の内側か。vp = 行優先の 4×4、data = 16 成分ずつの行（Float32Array）。
 *  rows を渡すとその行だけ調べる（Python の _frustum(vp, arr[rows])）。→ Uint8Array（1 = 内側） */
export function _frustum(vp, data, rows = null) {
  data = flatOf(data);
  // planes = vstack((vp[3] + vp[:3], vp[3] - vp[:3])).astype("f4")
  const planes = new Float32Array(24);
  for (let s = 0; s < 2; s++) for (let r = 0; r < 3; r++) for (let c = 0; c < 4; c++)
    planes[(s * 3 + r) * 4 + c] = vp[12 + c] + (s ? -1 : 1) * vp[r * 4 + c];
  const norm = new Float32Array(6);
  for (let k = 0; k < 6; k++) norm[k] = Math.hypot(planes[k * 4], planes[k * 4 + 1], planes[k * 4 + 2]);
  const n = rows ? rows.length : Math.floor(data.length / ROW);
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const o = (rows ? rows[i] : i) * ROW;
    const x = data[o], y = data[o + 1], z = data[o + 2];
    const rad = Math.max(data[o + 4], data[o + 5], data[o + 6]) * 1.68;
    let inside = 1;
    for (let k = 0; k < 6; k++) {
      const a = x * planes[k * 4] + y * planes[k * 4 + 1] + z * planes[k * 4 + 2] + planes[k * 4 + 3];
      if (!(a >= -rad * norm[k])) { inside = 0; break; }
    }
    out[i] = inside;
  }
  return out;
}

// 行 ids を詰めて写す（arr[ids]）
function gather(data, ids, count, out) {
  for (let k = 0; k < count; k++) out.set(data.subarray(ids[k] * ROW, ids[k] * ROW + ROW), k * ROW);
  return out.subarray(0, count * ROW);
}

export class Foliage {
  constructor(ctx, items) {
    this.ctx = ctx;
    this.p = ctx.program({ vertex_shader: split_inputs(_VERTEX), fragment_shader: _FRAGMENT, name: 'foliage' });
    this.depth = ctx.program({ vertex_shader: split_inputs(_VERTEX), fragment_shader: _DEPTH, name: 'foliage.depth' });
    const layers = leaf_arrays();
    this.atlas = ctx.texture_array([layers.shape[2], layers.shape[1], layers.shape[0]], 4, layers.data);
    this.atlas.build_mipmaps();
    this.atlas.repeat_x = this.atlas.repeat_y = false;
    this.atlas.filter = [mgl.LINEAR_MIPMAP_LINEAR, mgl.LINEAR];
    this.atlas.anisotropy = Math.min(4., ctx.max_anisotropy);
    this.models = [];
    this.buffers = [];
    const src = flatOf(items);
    const total = Math.floor(src.length / ROW);
    let most = 0;
    for (const pine of [false, true]) {
      const [vertices, indices, sizes] = template(pine);
      const vbo = ctx.buffer(flatOf(vertices)), ibo = ctx.index_buffer(flatOf(indices));
      // arr = items[items[:,7] == float(pine)]
      const keep = [];
      for (let i = 0; i < total; i++) if (src[i * ROW + 7] === (pine ? 1 : 0)) keep.push(i);
      const data = new Float32Array(keep.length * ROW);
      keep.forEach((i, k) => data.set(src.subarray(i * ROW, i * ROW + ROW), k * ROW));
      const arr = new NDArray(data, [keep.length, ROW], 'f4');
      // positions = arr[:,:3].T → (3, n)
      const pd = new Float32Array(3 * keep.length);
      for (let k = 0; k < keep.length; k++) for (let c = 0; c < 3; c++) pd[c * keep.length + k] = data[k * ROW + c];
      const positions = new NDArray(pd, [3, keep.length], 'f4');
      const inst = ctx.buffer(null, { size: Math.max(data.byteLength, 64), dynamic: true });
      const content = [[vbo, '4f 4f 4f 3f', 'aPos', 'aNormal', 'aUv', 'aRoot'],
        [inst, '4f 4f 4f 4f /i', 'iCenter', 'iRadius', 'iLeaf', 'iAnchor']];
      const vao = ctx.vertex_array(this.p, content, { index_buffer: ibo, index_element_size: 2 });
      const shadow = ctx.vertex_array(this.depth, content, { index_buffer: ibo, index_element_size: 2, skip_errors: true });
      this.buffers.push(inst, ibo, vbo, vao, shadow);
      this.models.push([arr, positions, inst, vao, sizes, shadow]);
      most = Math.max(most, keep.length);
    }
    this.casters = {};
    this._ids = new Int32Array(Math.max(most, 1));
    this._near = new Int32Array(Math.max(most, 1));
    this._far = new Int32Array(Math.max(most, 1));
    this._batch = new Float32Array(Math.max(most, 1) * ROW);
  }

  release() {
    for (const obj of [...this.buffers].reverse()) obj.release();
    this.atlas.release();
    this.p.release();
    this.depth.release();
  }

  // 近いものと遠いものに分けて、写して描く
  _draw(vao, data, ids, count, isNear, nearCount, farCount) {
    let nn = 0, nf = 0;
    for (let k = 0; k < count; k++) {
      if (isNear(ids[k])) this._near[nn++] = ids[k]; else this._far[nf++] = ids[k];
    }
    for (const [list, m, c] of [[this._near, nn, nearCount], [this._far, nf, farCount]]) {
      if (!m) continue;
      const batch = gather(data, list, m, this._batch);
      vao.inst.write(batch);
      vao.vao.render(mgl.TRIANGLES, { vertices: c, instances: m });
    }
  }

  /** 近いものは枝葉の実際の切り抜きで影を作る。葉を落とすと冬の枝の影になる。 */
  cast(renderer, vp, eye, tick, winter, force) {
    const p = this.depth;
    p.write('uVP', np.glmat(vp));
    p.set('uCam', [+eye[0], +eye[1], +eye[2]]);
    p.set('uTime', tick);
    p.set('uWind', +renderer.sway * (1. + .8 * renderer.wx.rain));
    p.set('uLeaves', 0);
    p.set('uWinter', winter);
    p.set('uBlooming', seasons.calendar(renderer)[3]);
    const end = Foliage.distance(renderer.quality);
    p.set('uEnd', end);
    this.atlas.use(0);
    this.models.forEach(([arr, pos, inst, _, sizes, shadow], k) => {
      if (force || !(k in this.casters)) {
        // self.casters[k] = arr[_frustum(vp, arr)]
        const mask = _frustum(vp, arr.data);
        let m = 0;
        for (let i = 0; i < mask.length; i++) if (mask[i]) this._ids[m++] = i;
        this.casters[k] = gather(arr.data, this._ids, m, new Float32Array(m * ROW));
      }
      const items = this.casters[k];
      const n = items.length / ROW;
      if (!n) return;
      const lim = (.285 * end) ** 2;
      const ids = this._ids;
      for (let i = 0; i < n; i++) ids[i] = i;
      const isNear = i => {
        const dx = items[i * ROW] - eye[0], dy = items[i * ROW + 1] - eye[1], dz = items[i * ROW + 2] - eye[2];
        return dx * dx + dy * dy + dz * dz < lim;
      };
      this._draw({ inst, vao: shadow }, items, ids, n, isNear, sizes[3], sizes[winter > .22 ? 2 : 1]);
    });
  }

  static distance(quality) {
    return [90., 142., 210., 275., 348.][quality];
  }

  render(renderer, cam, sun, fog, wx, rng, tick, end, shadows) {
    const p = this.p;
    p.write('uVP', np.glmat(cam.vp));
    p.write('uLightVP', np.glmat(renderer.light_vp));
    this.atlas.use(0);
    renderer.atmosphere.bind(p);
    shadow_detail.bind(renderer.detail_shadow, p, shadows);
    p.set('uLeaves', 0);
    p.set('uShadow', 1);
    p.set('uShadowOn', !!shadows);
    p.set('uLightMap', 2);
    night_lights.bind(renderer, p, true);
    p.set('uLightB', renderer.light_b);
    p.set('uShadowBias', +renderer.shadow_bias);
    p.set('uTime', tick);
    p.set('uFog', +fog);
    p.set('uEnd', end);
    p.set('uWind', +renderer.sway * (1. + .8 * wx.rain));
    const season = seasons.calendar(renderer);
    p.set('uSeason', season);
    p.set('uBlooming', season[3]);
    p.set('uWinter', season[2]);
    p.set('uCover', renderer.snow_opts.trees ? +wx.cover : .0);
    p.set('uOvercast', +wx.oc);
    p.set('uWet', +wx.wet);
    p.set('uGrade', +wx.grade);
    p.set('uNight', +renderer.night_t);
    p.set('uCam', [...cam.eye]);
    p.set('uSunDir', [...sun.dir]);
    p.set('uSunCol', [...sun.col]);
    p.set('uAmb', [...sun.amb]);
    p.set('uHorizon', [...sun.horizon]);
    p.set('uClip', wx.clip != null ? [...wx.clip] : [0., 0., 0., 0.]);
    p.set('uRange', rng ? [...rng[0], rng[1]] : [0., 0., 0., 0.]);
    const f = Math.fround;
    const [x, y, z] = [f(cam.eye[0]), f(cam.eye[1]), f(cam.eye[2])];
    const lim = f((end + 18.) ** 2), nearLim = (.282 * end) ** 2;
    const winter = season[2] > .22;
    for (const [arr, pos, inst, vao, sizes] of this.models) {
      const n = arr.shape[0];
      const P = pos.data;
      // d2 = (pos[0]-x)**2 + … （float32 で計算する）
      const d2 = this._d2 && this._d2.length >= n ? this._d2 : (this._d2 = new Float32Array(Math.max(n, 1)));
      const ids = this._ids;
      let m = 0;
      for (let i = 0; i < n; i++) {
        const dx = f(P[i] - x), dy = f(P[n + i] - y), dz = f(P[2 * n + i] - z);
        const d = f(f(f(dx * dx) + f(dy * dy)) + f(dz * dz));
        d2[i] = d;
        if (d < lim) ids[m++] = i;
      }
      if (!m) continue;
      const vis = _frustum(cam.vp, arr.data, ids.subarray(0, m));
      let k = 0;
      for (let i = 0; i < m; i++) if (vis[i]) ids[k++] = ids[i];
      this._draw({ inst, vao }, arr.data, ids, k, i => d2[i] < nearLim, sizes[3], sizes[winter ? 2 : 1]);
    }
  }
}
