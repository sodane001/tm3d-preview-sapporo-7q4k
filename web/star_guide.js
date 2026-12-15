// star_guide.py の移植。札幌の星空ガイド。恒星の番号は data/stars.tsv の等級順（先頭が 0）。
// 線は代表的な星の並びをたどる補助線で、星座の境界を表したものではない。
// 文字は sky_panel.star_labels（Qt）の代わりに、同じ配置で 2D canvas に描く（star_labels）。
import * as mgl from './mgl.js';
import * as np from './np.js';
import * as celestial from './celestial.js';
import { SHADERS } from './gen/shaders.js';

// Python の dict の順（キーの昇順）
const NAME_LIST = [
  [0, 'シリウス'], [2, 'アークトゥルス'], [4, 'ベガ'], [5, 'カペラ'], [6, 'リゲル'],
  [7, 'プロキオン'], [9, 'ベテルギウス'], [11, 'アルタイル'], [13, 'アルデバラン'],
  [15, 'スピカ'], [16, 'アンタレス'], [17, 'ポルックス'], [18, 'フォーマルハウト'],
  [20, 'デネブ'], [22, 'レグルス'], [24, 'カストル'], [47, '北極星'],
  [55, 'アルフェラッツ'], [61, 'アルゴル'], [63, 'デネボラ'], [144, 'すばる'],
];
export const NAMES = Object.fromEntries(NAME_LIST);
// 破線は季節の三角形と四辺形。実線は北斗七星、カシオペヤ座などの特徴的な並び。
export const PATTERNS = [
  ['春の大三角', true, [[2, 15, 63, 2]]],
  ['夏の大三角', true, [[4, 20, 11, 4]]],
  ['秋の四辺形', true, [[55, 88, 93, 138, 55]]],
  ['冬の大三角', true, [[0, 7, 9, 0]]],
  ['北斗七星', false, [[39, 70, 34, 239, 86, 81, 37, 239]]],
  ['カシオペヤ座', false, [[75, 72, 64, 109, 246]]],
  ['オリオン座', false, [[9, 27, 74, 6, 57, 32, 9], [74, 30, 32]]],
  ['はくちょう座', false, [[20, 71, 186], [92, 71, 149]]],
];
export const LABELS = [...celestial.PLANET_NAMES, ...NAME_LIST.map(v => v[1]), ...PATTERNS.map(v => v[0])];
export const STAR_COUNT = Math.max(Math.max(...NAME_LIST.map(v => v[0])),
  Math.max(...PATTERNS.flatMap(([, , paths]) => paths.map(p => Math.max(...p))))) + 1;

// メニュー・追尾カメラ・コマンドラインは同じキーで天体を指定する。
export const TARGETS = {
  sun: '太陽', moon: '月',
  ...Object.fromEntries(['mercury', 'venus', 'mars', 'jupiter', 'saturn'].map((k, i) => [k, celestial.PLANET_NAMES[i]])),
  ...Object.fromEntries(NAME_LIST.map(([i, name]) => [`s${i}`, name])),
  ...Object.fromEntries(PATTERNS.map((g, i) => [`g${i}`, g[0]])),
};
const _GROUPS = PATTERNS.map(([, , paths]) => [...new Set(paths.flat())].sort((a, b) => a - b));

// 描画と同じ座標系で方向を返す。星の並びは構成する星の方向の平均（float32 で平均する numpy と同じ）。
export function sightline(key, day, hour) {
  const [sun, moon, , rotation] = celestial.positions(day, hour);
  if (key === 'sun' || key === 'moon') return key === 'sun' ? sun : moon;
  const name = TARGETS[key];
  let v;
  const pi = celestial.PLANET_NAMES.indexOf(name);
  if (pi >= 0) {
    const pl = celestial.planets(day, hour);
    v = [pl[pi * 5], pl[pi * 5 + 1], pl[pi * 5 + 2]];
  } else if (key.startsWith('s')) {
    const st = celestial.read_stars(), i = +key.slice(1), w = st.shape[1];
    v = [st.data[i * w], st.data[i * w + 1], st.data[i * w + 2]];
  } else {
    const st = celestial.read_stars(), w = st.shape[1];
    const g = _GROUPS[+key.slice(1)];
    v = [0, 1, 2].map(c => {
      let s = 0;
      for (const j of g) s = Math.fround(s + st.data[j * w + c]);
      return Math.fround(s / g.length);
    });
  }
  const R = rotation;
  const d = [0, 1, 2].map(i => R[i * 3] * v[0] + R[i * 3 + 1] * v[1] + R[i * 3 + 2] * v[2]);
  const n = Math.hypot(...d);
  return d.map(x => x / n);
}

export const VERTEX = SHADERS['star_guide.VERTEX'];
export const FRAGMENT = SHADERS['star_guide.FRAGMENT'];

const _CORNERS = [[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]];

// Python の round（偶数への丸め）
function pyround(x) {
  const r = Math.round(x);
  return (Math.abs(x % 1) === .5 && r % 2 !== 0) ? r - 1 : r;
}

// sky_panel.star_labels の移植。→ [[w, h], Uint8Array RGBA（先頭行が上）, {name: [x, y, w, h]}]
export function star_labels(names) {
  const cell = 240, line = 46, cols = 4;
  const rows = Math.floor((names.length + cols - 1) / cols);
  const W = cell * cols, H = line * rows;
  const canvas = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(W, H)
    : Object.assign(document.createElement('canvas'), { width: W, height: H });
  const g = canvas.getContext('2d');
  g.clearRect(0, 0, W, H);
  g.font = '600 30px "Yu Gothic UI", "Meiryo UI", "Segoe UI", sans-serif';
  g.textBaseline = 'alphabetic';
  g.lineJoin = 'round';
  g.lineCap = 'round';
  g.lineWidth = 4;
  g.strokeStyle = 'rgba(0,0,0,0.70588)';
  g.fillStyle = '#fff';
  const m = g.measureText('国Ag');
  const ascent = m.fontBoundingBoxAscent ?? m.actualBoundingBoxAscent ?? 26;
  const descent = m.fontBoundingBoxDescent ?? m.actualBoundingBoxDescent ?? 7;
  const cells = {};
  names.forEach((name, i) => {
    const x = (i % cols) * cell, y = Math.floor(i / cols) * line;
    const by = y + (line + ascent - descent) * .5;
    g.strokeText(name, x + 5., by);
    g.fillText(name, x + 5., by);
    cells[name] = [x, y, Math.min(cell, Math.ceil(g.measureText(name).width) + 10), line];
  });
  const img = g.getImageData(0, 0, W, H);
  return [[W, H], new Uint8Array(img.data.buffer, img.data.byteOffset, img.data.byteLength), cells];
}

export class Guide {
  // catalog: Atmosphere.star_directions（NDArray (N, 3)）。make_labels は省略すると star_labels
  constructor(ctx, catalog, make_labels = star_labels) {
    this.ctx = ctx;
    const w = catalog.shape ? catalog.shape[1] : 3, data = catalog.data || catalog;
    this.catalog = new Float32Array(STAR_COUNT * 3);
    for (let i = 0; i < STAR_COUNT; i++) for (let c = 0; c < 3; c++) this.catalog[i * 3 + c] = data[i * w + c];
    this.program = ctx.program({ vertex_shader: VERTEX, fragment_shader: FRAGMENT, name: 'star_guide' });
    const [size, pixels, cells] = make_labels(LABELS);
    this.cells = cells;
    this.sheet = ctx.texture(size, 4, pixels);
    this.sheet.build_mipmaps();
    this.sheet.filter = [mgl.LINEAR_MIPMAP_LINEAR, mgl.LINEAR];
    // 1 文字列または 1 線分ごとに 2 三角形を 1 回の描画にまとめる。
    const capacity = LABELS.length + PATTERNS.reduce((s, [, , paths]) => s + paths.reduce((t, p) => t + p.length - 1, 0), 0);
    this.capacity = capacity;
    this.data = new Float32Array(capacity * 6 * 7);
    this.buffer = ctx.buffer(null, { size: this.data.byteLength, dynamic: true });
    this.vao = ctx.vertex_array(this.program, [[this.buffer, '2f 2f 2f 1f', 'aXY', 'aUV', 'aPoint', 'aType']]);
    this.key = null;
    this.used = 0;
    this._depth = null;          // 奥行きを比較なしで読むための sampler（WebGL では compare_func を外す必要がある）
  }

  release() {
    for (const o of [this.vao, this.buffer, this.sheet, this.program, this._depth && this._depth[1]]) if (o) o.release();
  }

  _line(a, b, dashed) {
    const dx = b[0] - a[0], dy = b[1] - a[1];
    const length = Math.hypot(dx, dy);
    if (length < 9. * this.scale) return;
    const axis = [dx / length, dy / length];
    const across = [-axis[1] * 1.24 * this.scale, axis[0] * 1.24 * this.scale];
    const q = this.data, base = this.used * 42;
    for (let k = 0; k < 6; k++) {
      const o = base + k * 7;
      const f = Math.fround;   // numpy の float32 の計算順
      const t = f(f(4. * this.scale) + f(_CORNERS[k][0] * f(length - 8. * this.scale)));
      const v = _CORNERS[k][1] * 2. - 1.;
      q[o + 4] = a[0] + t * axis[0];
      q[o + 5] = a[1] + t * axis[1];
      q[o] = q[o + 4] + v * across[0];
      q[o + 1] = q[o + 5] + v * across[1];
      q[o + 2] = f(t / f(this.scale));
      q[o + 3] = v;
      q[o + 6] = dashed ? -2 : -1;
    }
    this.used += 1;
  }

  _label(point, name, style) {
    const [ix, iy, w, h] = this.cells[name];
    const scale = this.scale * (style === 2 ? .466 : .5);
    const width = pyround(w * scale), height = pyround(h * scale);
    const [x, y] = point;
    const gap = 6. * this.scale;
    let offsets;
    if (style === 2) {
      offsets = [-height * .5, -height * 1.41, height * .46].map(dy => [-width * .5, dy]);
      offsets.push([width * .57, -height * .5], [-width * 1.57, -height * .5]);
    } else {
      offsets = [[gap, gap * .4], [gap, -height - gap * .4], [-width - gap, gap * .4],
        [-width - gap, -height - gap * .4], [-width * .5, gap], [-width * .5, -height - gap]];
    }
    const [sw, sh] = this.sheet.size;
    for (const [dx, dy] of offsets) {
      const l = pyround(x + dx), b = pyround(y + dy);
      const r = l + width, t = b + height;
      if (l < 3 || b < 3 || r > this.size[0] - 3 || t > this.size[1] - 3) continue;
      if (this.busy.some(([x0, y0, x1, y1]) => l < x1 && r > x0 && b < y1 && t > y0)) continue;
      const q = this.data, base = this.used * 42;
      for (let k = 0; k < 6; k++) {
        const o = base + k * 7, [cx, cy] = _CORNERS[k];
        q[o] = l + cx * width;
        q[o + 1] = b + cy * height;
        q[o + 2] = (ix + cx * w) / sw;
        q[o + 3] = (iy + h + cy * -h) / sh;
        q[o + 4] = point[0];
        q[o + 5] = point[1];
        q[o + 6] = style;
      }
      this.used += 1;
      this.busy.push([l, b, r, t]);
      return;
    }
  }

  _layout(cam, sun, size) {
    this.size = size;
    this.scale = Math.max(.97, Math.min(2.25, (size[1] / 800.) ** .67));
    this.used = 0;
    // 最初の 247 星に対象の恒星がすべて入る。昼夜の境目で使う惑星位置も同じもの。
    const n = STAR_COUNT, total = n + 5;
    const R = sun.stars, A = np.take(cam.vp, [0, 1, 3], [0, 1, 2]);
    const ok = new Array(total), visible = new Array(total), xy = new Array(total);
    for (let i = 0; i < total; i++) {
      const src = i < n ? this.catalog : sun.planets, o = i < n ? i * 3 : (i - n) * 5;
      const s = [src[o], src[o + 1], src[o + 2]];
      const v = [0, 1, 2].map(r => s[0] * R[r * 3] + s[1] * R[r * 3 + 1] + s[2] * R[r * 3 + 2]);
      const p = [0, 1, 2].map(r => v[0] * A[r * 3] + v[1] * A[r * 3 + 1] + v[2] * A[r * 3 + 2]);
      ok[i] = p[2] > .01 && v[1] > .025;
      const z = Math.max(.01, p[2]);
      xy[i] = [(p[0] / z * .5 + .5) * size[0], (p[1] / z * .5 + .5) * size[1]];
      visible[i] = ok[i] && Math.min(xy[i][0], xy[i][1]) > 0. && Math.max(xy[i][0] - size[0], xy[i][1] - size[1]) < 0.;
    }
    const labels = [], groups = [], anchors = new Set();
    celestial.PLANET_NAMES.forEach((name, j) => { if (visible[n + j]) labels.push([xy[n + j], name, 1]); });
    for (const [j, name] of NAME_LIST) if (visible[j]) labels.push([xy[j], name, 0]);
    for (const [name, dash, paths] of PATTERNS) {
      const members = new Set();
      for (const path of paths) {
        path.forEach(j => members.add(j));
        for (let k = 0; k + 1 < path.length; k++) {
          const i = path[k], j = path[k + 1];
          if (ok[i] && ok[j] && (visible[i] || visible[j])) this._line(xy[i], xy[j], dash);
        }
      }
      const indices = [...members];
      indices.forEach(j => anchors.add(j));
      if (indices.filter(j => visible[j]).length >= indices.length * .75) {
        const c = [0, 0];
        for (const j of indices) { c[0] += xy[j][0]; c[1] += xy[j][1]; }
        groups.push([[c[0] / indices.length, c[1] / indices.length], name, 2]);
      }
    }
    const r = 4.3 * this.scale;
    this.busy = labels.map(([[x, y]]) => [x - r, y - r, x + r, y + r]);
    for (const j of anchors) {
      if (visible[j] && !(j in NAMES)) {
        const [x, y] = xy[j];
        this.busy.push([x - r, y - r, x + r, y + r]);
      }
    }
    for (const args of [...labels, ...groups]) this._label(...args);
    if (this.used) this.buffer.write(this.data.subarray(0, this.used * 42));
  }

  // sky: Atmosphere, depth: 画面の奥行きテクスチャ, size: [w, h]
  draw(cam, sky, depth, size) {
    const sun = sky.sun;
    if (sun.planets == null || sky.star_intensity <= .0 || sky.dome.oc >= .985) return;
    const alpha = Math.min(1., Math.max(.0, (-sun.sun[1] - .059) * 9.)) * Math.min(1., sky.star_intensity * 2.);
    if (alpha < .01) return;
    const key = [size[0], size[1], ...Array.from({ length: 12 }, (_, i) => cam.vp[(i / 3 | 0) * 4 + i % 3]), ...sun.stars].join(',');
    if (this.key !== key) {
      this._layout(cam, sun, size);
      this.key = key;
    }
    if (!this.used) return;
    const p = this.program;
    sky.bind(p);
    this.sheet.use(0);
    if (!this._depth || this._depth[0] !== depth) {
      if (this._depth) this._depth[1].release();
      this._depth = [depth, this.ctx.sampler({ texture: depth, filter: [mgl.NEAREST, mgl.NEAREST], compare_func: '',
        repeat_x: false, repeat_y: false })];
    }
    this._depth[1].use(1);
    p.set('uLabels', 0);
    p.set('uDepth', 1);
    p.set('uSize', size);
    p.set('uOpacity', alpha);
    p.set('uRay', np.glmat(np.inv3(np.take(cam.vp, [0, 1, 3], [0, 1, 2])), 3, 3));
    this.ctx.disable(mgl.DEPTH_TEST);
    this.ctx.enable(mgl.BLEND);
    this.ctx.blend_func = mgl.DEFAULT_BLENDING;
    this.vao.render(mgl.TRIANGLES, { vertices: 6 * this.used });
    this._depth[1].clear(1);
    this.ctx.disable(mgl.BLEND);
    this.ctx.enable(mgl.DEPTH_TEST);
  }
}
