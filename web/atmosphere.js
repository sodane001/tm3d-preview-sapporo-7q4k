// atmosphere.py の移植。札幌の空を GPU 上で生成。雲の積分を分割し、カメラ移動中にも使い回す。
// 雲のノイズ（_volume, _billows）、天の川（milky_way.npz）、月の地図は bake の 'atmosphere.*' から読む。
//
// sun は celestial.lighting() の結果（を renderer が天気で色を変えたもの）。
// sun.stars / sun.lunar は行優先の 3×3（Float64Array(9)）、sun.planets は Float32Array(25) または null。
import * as mgl from './mgl.js';
import * as np from './np.js';
import { bake, NDArray } from './bake.js';
import { SHADERS } from './gen/shaders.js';
import * as celestial from './celestial.js';
import * as eclipses from './eclipses.js';
import * as horizon from './horizon.js';
import * as meteors from './meteors.js';

// 幅・高さ・雲層のステップ数。前後 2 枚と、次の時刻を先読みするための 1 枚を持つ。
export const QUALITY = [[736, 272, 10], [1152, 440, 15], [2112, 784, 23], [2688, 1016, 28], [3456, 1264, 34]];
export const PERIOD = .32;
// 赤道座標（J2000）から銀河座標への回転（行優先）
export const GALACTIC = new Float64Array([-.05487556, -.87343709, -.48383502,
  .49410943, -.44482963, .74698224,
  -.86766615, -.19807637, .45598378]);

const pymod = (a, b) => { const r = a % b; return (r !== 0 && (r < 0) !== (b < 0)) ? r + b : r; };
const same = (a, b) => a === b || (a != null && b != null && a.length === b.length && a.every((v, i) => v === b[i]));

// 背景の暗い星（NASA SVS の銀河座標）。明るい星は独立に描画する。
export function _density(ctx) {
  const rg = bake.arr('atmosphere.milky_way');          // uint8 (h, w, 2)
  const texture = ctx.texture([rg.shape[1], rg.shape[0]], 2, rg.data);
  texture.repeat_y = false;
  texture.build_mipmaps();
  texture.filter = [mgl.LINEAR_MIPMAP_LINEAR, mgl.LINEAR];
  return texture;
}

// 周期境界で連続する大小の雲の濃淡（Python で作ったもの）。uint8 (128, 128, 128, 2)
export function _volume() { return bake.arr('atmosphere.volume'); }
// 雲の盛り上がりと縁のちぎれ方に使う Worley ノイズ 2 種。uint8 (64, 64, 64, 2)
export function _billows() { return bake.arr('atmosphere.billows'); }

// 行優先の 3×3 → GPU へ送る列優先（Python の _write = a.T を書く）
function _write(p, name, a, n = 3) { p.set(name, np.glmat(a, n, n)); }

function mulT3(a, b) {      // a @ b.T
  const o = new Float64Array(9);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++)
    o[r * 3 + c] = a[r * 3] * b[c * 3] + a[r * 3 + 1] * b[c * 3 + 1] + a[r * 3 + 2] * b[c * 3 + 2];
  return o;
}
const viewAxes = vp => np.take(vp, [0, 1, 3], [0, 1, 2]);

// Python の `"uX" in prog`（moderngl はコンパイル後に実際に使われている uniform だけを持つ）。
// mgl の prog.has() はソースの宣言を見るだけなので、#ifdef VIEW_SKY の外にいるプログラム（地図本体など）でも
// true になり、望遠の空（0・1 番）や月（14・15 番）のテクスチャがそのプログラム自身のテクスチャを上書きしてしまう。
// テクスチャを差し込む判定はこちらを使う（コンパイル前は false: そのフレームは描かれないので差し込まない）。
function _active(p, name) {
  if (!p.has(name)) return false;
  if (!p.variants || typeof p._key !== 'function') return true;
  const v = p.variants.get(p._key());
  return !!(v && v.ready && v.uniforms && v.uniforms.has(name));
}

// 昇順の配列で x より小さい要素の数（np.searchsorted の left）
function searchsorted(a, x) {
  let lo = 0, hi = a.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (a[mid] < x) lo = mid + 1; else hi = mid; }
  return lo;
}

export const _DOME = [0., 0., 1., 1.];
export const _DETAIL = [[512, 320], [768, 480], [1152, 720], [1472, 920], [1920, 1200]];

// 望遠で必要な方位・仰角の範囲。真北で天空図の左右をまたぐことがある。
export function _detail_area(cam, previous) {
  // 透視投影の中心、四隅と上下端を球面へ戻す。画面の外に少し余白をとり、
  // わずかなカメラ移動では同じ高精細な空をそのまま利用する。
  const ray = np.inv3(viewAxes(cam.vp));
  const col = j => [ray[j], ray[3 + j], ray[6 + j]];
  const c = col(2), r0 = col(0), r1 = col(1);
  let low = Infinity, high = -Infinity;
  for (const s of [-1., .0, 1.]) for (const t of [-1., 1.]) {
    const v = [0, 1, 2].map(i => c[i] + s * r0[i] + t * r1[i]);
    const el = Math.asin(Math.min(1., Math.max(-1., v[1] / Math.hypot(...v))));
    const y = el < 0. ? .25 * (1. + Math.atan(el * 7.) / Math.atan(3.5 * Math.PI))
      : .25 + .75 * (Math.abs(el) * 2. / Math.PI) ** (1. / 1.21);
    low = Math.min(low, y); high = Math.max(high, y);
  }
  low = Math.max(.0, low); high = Math.min(1., high);
  const az = Math.atan2(c[0], c[2]) / (2. * Math.PI) + .5;
  const away = Math.hypot(c[0], c[2]) - Math.abs(c[1]) * cam.tan[1];
  if (high - low < .003 || away < .001) return null;
  const dx = Math.atan2(cam.tan[0], away) / (2. * Math.PI);
  if (dx > .32) return null;
  if (previous != null) {
    const [x, y, w, h] = previous;
    const u = pymod(az - x, 1.);
    if (dx + .05 * w < u && u < .95 * w - dx && y + .05 * h < low && high < y + .95 * h
        && w < 3.6 * dx && h < 1.8 * (high - low)) return previous;
  }
  const w = dx * 2.52, h = (high - low) * 1.26;
  return [az - .5 * w, .5 * (low + high - h), w, h];
}

// 天空図 1 枚分の遠景。2 枚を補間しつつ、次の雲を画面裏で分けて計算する。
export class _SkyTile {
  constructor(ctx, origin, shared = null) {
    this.ctx = ctx;
    this.hills = new horizon.Hills(ctx, origin, shared);
    this.buffers = []; this.textures = [];
    this.eye = this.key = this.area = this.res = null;
    this.start = this.blend = this.oc = this.snow = this.cover = .0;
    this.old = this.new = this.pending = this.done = 0;
    this.zenith = this.horizon = null;
  }

  release() {
    this.hills.release();
    for (const item of [...this.buffers, ...this.textures]) item.release();
  }

  _resize(res) {
    for (const t of [...this.buffers, ...this.textures]) t.release();
    this.buffers = []; this.textures = [];
    this.res = [...res];
    for (let i = 0; i < 3; i++) {
      const tex = this.ctx.texture(res, 4, null, { dtype: 'f2' });
      tex.repeat_x = same(this.area, _DOME);
      tex.repeat_y = false;
      tex.filter = [mgl.LINEAR, mgl.LINEAR];
      this.textures.push(tex);
      this.buffers.push(this.ctx.framebuffer([tex]));
    }
  }

  _render(sky, target, y, rows, tick) {
    if (rows <= 0) return;
    this.buffers[target].use();
    this.ctx.viewport = [0, y, this.res[0], rows];
    const p = sky.cloud;
    this.hills.bind(p);
    sky.volume.use(0);
    sky.density.use(1);
    sky.cells.use(5);
    p.set('uGroundSnow', this.cover);
    p.set('uRes', this.res);
    p.set('uArea', this.area);
    p.set('uEye', this.eye);
    p.set('uOvercast', this.oc);
    // 同じ時刻のまま雨や雪に切り替わっても、更新済みの空の色を使う。
    p.set('uZenith', this.zenith);
    p.set('uHorizon', this.horizon);
    p.set('uTime', tick);
    sky.cloud_vao.render(mgl.TRIANGLES, { vertices: 3 });
  }

  update(sky, cam, res, area, conditions, wx) {
    this.area = area;
    if (!same(res, this.res)) this._resize(res);
    // WebGL: 雲と地形のプログラムのコンパイルが終わるまで待つ（終わったフレームで描き直す）
    if (!sky.cloud.ready() || !this.hills.ready()) {
      this.key = null;
      return;
    }
    const key = JSON.stringify([res, area, conditions]);
    const h = res[1];
    const tick = sky.tick, oc = wx.oc;
    const cover = wx.cover ?? .0;
    const max_move = same(area, _DOME) ? 91. : Math.max(5., Math.min(23., area[2] * 180.));
    const moved = () => Math.hypot(cam.eye[0] - this.eye[0], (cam.eye[1] - this.eye[1]) * 4., cam.eye[2] - this.eye[2]) > max_move;
    const refresh = (key !== this.key || Math.abs(oc - this.oc) >= .055 || ([0., .92, 1.].includes(oc) && oc !== this.oc)
      || Math.abs(wx.fall - this.snow) > .15 || tick < this.start || tick - this.start > 2. * PERIOD
      || Math.abs(cover - this.cover) > .11 || ([.0, 1.].includes(cover) && cover !== this.cover)
      || ([.0, 1.].includes(wx.fall) && wx.fall !== this.snow)
      || moved());
    if (refresh) {
      this.key = key; this.start = tick; this.oc = oc; this.snow = wx.fall;
      this.zenith = [...sky.sun.zenith];
      this.horizon = [...sky.sun.horizon];
      this.old = 0; this.new = 0; this.pending = 1; this.done = 0;
    }
    if (!this.done) {
      this.eye = [...cam.eye];
      this.cover = wx.cover ?? .0;
      // 全天では下半分だけに地形を描く。望遠の窓では全行を使う。
      const dome = same(area, _DOME);
      const relief = dome ? [0., 0., 1., .5] : area;
      const profile_size = dome ? this.res : [this.res[0], 2 * h];
      this.hills.update(profile_size, this.eye, relief, sky.backdrop);
    }
    if (refresh) {
      this._render(sky, this.new, 0, h, tick);
      this.blend = .0;
      return;
    }
    let elapsed = (tick - this.start) / PERIOD;
    if (this.done < h) {
      const end = Math.min(h, Math.ceil(elapsed * h / 8.) * 8);
      this._render(sky, this.pending, this.done, end - this.done, this.start + PERIOD);
      this.done = end;
    }
    if (elapsed >= 1.) {
      [this.old, this.new] = [this.new, this.pending];
      this.pending = (this.new + 1) % 3; this.done = 0;
      this.start += PERIOD;
      elapsed -= 1.;
    }
    this.blend = Math.min(1., elapsed);
  }

  bind(p, prefix, location) {
    this.textures[this.old].use(location);
    this.textures[this.new].use(location + 1);
    p.set(prefix + 'A', location);
    p.set(prefix + 'B', location + 1);
    p.set(prefix + 'Blend', this.blend);
  }
}

export class Atmosphere {
  // origin: 地図の原点 [緯度, 経度, 標高]（r.map.origin、無ければ null）
  constructor(ctx, origin = null) {
    this.ctx = ctx;
    this.origin = origin;
    this.dome = new _SkyTile(ctx, origin);
    this.detail = null;
    this.shower = null;
    this.conditions = null;
    this.sun = null;
    this.tick = 0.;
    this.trails = 0;
    this.backdrop = .0;
    this.effect = 'none';
    this.cloud = ctx.program({ vertex_shader: SHADERS['shaders.skyVS'], fragment_shader: SHADERS['sky_shaders.CLOUD_FS'], name: 'sky.cloud' });
    this.cloud_vao = ctx.vertex_array(this.cloud, []);
    this.sky = ctx.program({ vertex_shader: SHADERS['shaders.skyVS'], fragment_shader: SHADERS['sky_shaders.SKY_FS'], name: 'sky.sky' });
    this.sky_vao = ctx.vertex_array(this.sky, []);
    this.stars = ctx.program({ vertex_shader: SHADERS['sky_shaders.STAR_VS'], fragment_shader: SHADERS['sky_shaders.STAR_FS'], name: 'sky.stars' });
    this.streaks = ctx.program({ vertex_shader: SHADERS['sky_shaders.TRAIL_VS'], fragment_shader: SHADERS['sky_shaders.TRAIL_FS'], name: 'sky.trails' });
    const catalog = celestial.read_stars();
    const n = catalog.shape[0], cw = catalog.shape[1], cd = catalog.data;
    const dirs = new Float32Array(n * 3);
    this.magnitudes = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      dirs[i * 3] = cd[i * cw]; dirs[i * 3 + 1] = cd[i * cw + 1]; dirs[i * 3 + 2] = cd[i * cw + 2];
      this.magnitudes[i] = cd[i * cw + 3];
    }
    this.star_directions = new NDArray(dirs, [n, 3], 'f4');
    this.planet_count = celestial.PLANET_NAMES.length;
    this.planet_data = null;
    const stars = new Float32Array((this.planet_count + n) * 5);
    stars.set(cd.subarray(0, n * 5), this.planet_count * 5);
    this.star_buffer = ctx.buffer(stars);
    this.star_vao = ctx.vertex_array(this.stars, [[this.star_buffer, '3f 1f 1f', 'aDir', 'aMag', 'aBV']]);
    this.arc_vao = ctx.vertex_array(this.streaks, [[this.star_buffer, '3f 1f 1f /i', 'aDir', 'aMag', 'aBV']]);
    this.density = _density(ctx);
    this.lunar = this._lunar_maps(false);
    this.telephoto = null;            // null = まだ / 'loading' = 読み込み中 / [] = 使えない / [color, height]
    this.zoom_moon = false;
    this.pixel_angle = .001;
    this.star_intensity = 1.;
    const vapour = _volume();
    this.volume = ctx.texture3d(vapour.shape.slice(0, 3).reverse(), 2, vapour.data);
    this.volume.build_mipmaps();
    this.volume.filter = [mgl.LINEAR_MIPMAP_LINEAR, mgl.LINEAR];
    const cells = _billows();
    this.cells = ctx.texture3d(cells.shape.slice(0, 3).reverse(), 2, cells.data);
    this.cells.build_mipmaps();
    this.cells.filter = this.volume.filter;
    this.cloud.set('uVapour', 0);
    this.cloud.set('uBillows', 5);
    this.cloud.set('uDensity', 1);
  }

  // NASA SVS, CGI Moon Kit (LRO/LROC WAC)。北が画像の上。GL の v=0 に先頭行を置き、シェーダ側で緯度を反転する。
  _lunar_maps(detail) {
    const tag = detail ? 'atmosphere.tele.' : 'atmosphere.lunar.';
    const color = bake.arr(tag + 'color'), height = bake.arr(tag + 'lola');
    const lunar = this.ctx.texture([color.shape[1], color.shape[0]], 3, color.data);
    // LOLA の高さ（km、Python と同じ変換を済ませた float16）
    const lola = this.ctx.texture([height.shape[1], height.shape[0]], 1, height.data, { dtype: 'f2' });
    for (const image of [lunar, lola]) {
      image.repeat_y = false;
      image.build_mipmaps();
      image.filter = [mgl.LINEAR_MIPMAP_LINEAR, mgl.LINEAR];
    }
    return [lunar, lola];
  }

  // 望遠を使った時だけ拡大用のテクスチャを展開（Web 版は別グループ 'moon4k' を裏で読み込む）。
  _select_moon(detail) {
    if (detail && this.telephoto === null) {
      let available = false;
      try { available = bake.has('atmosphere.tele.color'); } catch (e) { available = false; }
      if (!available) {
        this.telephoto = [];
      } else {
        this.telephoto = 'loading';
        bake.need('moon4k').then(() => bake.preload('atmosphere.tele.')).then(() => {
          if (this.telephoto === 'loading') this.telephoto = this._lunar_maps(true);
          // GPU へ送ったら手放す（bake.drop はほかのデータまで消すので、このグループのファイルだけ外す）
          bake.forget('atmosphere.tele.color');
          bake.forget('atmosphere.tele.lola');
          for (const f of (bake.index.groups.moon4k || [])) bake.files.delete(f.f);
        }).catch(e => { console.warn('telephoto moon:', e); this.telephoto = []; });
      }
    }
    this.zoom_moon = !!(detail && Array.isArray(this.telephoto) && this.telephoto.length);
  }

  release() {
    if (this.shower != null) this.shower.release();
    if (this.detail != null) this.detail.release();
    this.dome.release();
    const tele = Array.isArray(this.telephoto) ? this.telephoto : [];
    this.telephoto = [];
    for (const item of [this.star_vao, this.arc_vao, this.star_buffer, this.stars, this.streaks,
      this.density, ...this.lunar, ...tele,
      this.cloud_vao, this.cloud, this.volume, this.cells, this.sky_vao, this.sky]) item.release();
  }

  // 全天を保ったまま望遠時だけもう 1 枚、画角に合わせた高精細な雲と山を作る。
  update(cam, sun, wx, quality, shade, tick, cloudiness, star_intensity = 1., lens = 1, trails = 0,
    backdrop = .0, effect = 'none') {
    this.ctx.disable(mgl.DEPTH_TEST | mgl.BLEND | mgl.CULL_FACE);
    let [w, h, steps] = QUALITY[quality];
    if (shade >= 4) steps = Math.min(40, Math.trunc(steps * 1.42));
    this._select_moon(quality >= 1 && lens >= 5 && sun.moon[1] > -.06);
    this.sun = sun;
    this.tick = tick;
    this.star_intensity = Math.min(2.5, Math.max(.0, star_intensity));
    this.trails = Math.min(120, Math.max(0, trails));
    const galaxy_gain = this.star_intensity * (1. - .35 * (this.trails / 120.) ** .5);
    this.backdrop = backdrop;
    this.effect = effect;
    const optics = { rainbow: 1, halo: 2 }[effect] ?? 0;
    const conditions = JSON.stringify([steps, [...sun.sun], cloudiness, galaxy_gain, backdrop, optics]);
    if (this.conditions !== conditions) {
      this.conditions = conditions;
      const p = this.cloud;
      p.set('uStarGain', galaxy_gain);
      _write(p, 'uGalactic', mulT3(GALACTIC, sun.stars));
      p.set('uSteps', steps);
      p.set('uOptics', optics);
      p.set('uCloudiness', cloudiness);
      p.set('uMoonLight', sun.moonlight);
      p.set('uSunLight', sun.eclipse.light);
      p.set('uNight', sun.night);
      p.set('uSun', [...sun.sun]);
      p.set('uMoon', [...sun.moon]);
    }
    this.dome.update(this, cam, [w, h], _DOME, conditions, wx);
    const area = lens > 1 ? _detail_area(cam, this.detail ? this.detail.area : null) : null;
    if (area != null) {
      if (this.detail == null) this.detail = new _SkyTile(this.ctx, this.origin, this.dome.hills);
      this.detail.update(this, cam, _DETAIL[quality], area, conditions, wx);
    } else if (this.detail != null) {
      this.detail.release();
      this.detail = null;
    }
  }

  // すべてのパスで同じ時刻と透過率を使う。
  bind(p) {
    this.dome.bind(p, 'uSky', 10);
    if (_active(p, 'uDetailArea')) {
      if (this.detail != null) {
        this.detail.bind(p, 'uDetail', 0);
        p.set('uDetailArea', this.detail.area);
      } else {
        p.set('uDetailArea', [.0, .0, .0, .0]);
        // WebGL: 使わない sampler も型の合う単位を指しておく（既定の 0 番は別の型のテクスチャと衝突しうる）
        p.set('uDetailA', 10);
        p.set('uDetailB', 11);
      }
    }
    const sun = this.sun;
    const event = sun.eclipse;
    if (p.has('uOccult')) p.set('uOccult', event.disk);
    if (p.has('uSunLight')) p.set('uSunLight', event.light);
    if (p.has('uUmbra')) {
      p.set('uUmbra', event.shadow);
      p.set('uEarthRadius', eclipses.SHADOW);
    }
    if (p.has('uToSun')) p.set('uToSun', [...sun.sun]);
    if (p.has('uSunSize')) p.set('uSunSize', sun.sun_size);
    if (p.has('uToMoon')) {
      p.set('uToMoon', [...sun.moon]);
      p.set('uMoonSize', sun.moon_size);
    }
    if (p.has('uMoonLight')) p.set('uMoonLight', sun.moonlight);
    if (_active(p, 'uLunar')) {
      const [color, height] = this.zoom_moon ? this.telephoto : this.lunar;
      color.use(14);
      height.use(15);
      p.set('uLunar', 14);
      p.set('uLola', 15);
      p.set('uPixelAngle', this.pixel_angle);
      _write(p, 'uLunarFrame', sun.lunar);
    }
  }

  // h: 描画先の高さ（px）, alpha: 書き出す α
  draw(cam, h, alpha) {
    const ctx = this.ctx;
    const rays = np.inv3(viewAxes(cam.vp));
    this.pixel_angle = 2. * Math.hypot(rays[1], rays[4], rays[7]) / h;
    this.bind(this.sky);
    const sun = this.sun;
    this.sky.set('uNight', sun.night);
    this.sky.set('uAlpha', alpha);
    _write(this.sky, 'uViewRay', rays);
    this.sky_vao.render(mgl.TRIANGLES, { vertices: 3 });
    const darkness = -sun.sun[1];
    if (darkness < .001 || this.dome.oc >= .985 || this.star_intensity <= .0) return;
    if (sun.planets != null && this.planet_data !== sun.planets) {
      this.planet_data = sun.planets;
      this.star_buffer.write(this.planet_data);
    }
    const p = this.stars;
    this.bind(p);
    p.set('uTime', this.tick);
    const power = this.star_intensity ** .82 * (1. - .26 * sun.moonlight);
    p.set('uStrength', power * (this.trails ? .27 : 1.));
    p.set('uDark', darkness);
    const cutoff = Math.min(8.1, 5.19 + this.star_intensity * 1.42);
    p.set('uLimit', cutoff);
    p.set('uPlanetCount', this.planet_count);
    p.set('uScale', Math.min(3.5, Math.max(.91, (h / 790.) ** .78)));
    _write(p, 'uRotation', sun.stars);
    _write(p, 'uVP', cam.vp, 4);
    ctx.enable(mgl.BLEND | mgl.PROGRAM_POINT_SIZE);
    ctx.blend_func = [mgl.ONE, mgl.ONE];
    const visible = this.planet_count + searchsorted(this.magnitudes, cutoff + .45);
    this.star_vao.render(mgl.POINTS, { vertices: visible });
    if (this.trails) this._draw_arcs(cam, h, power);
    if (this.effect in meteors.SHOWERS) {
      if (this.shower == null) this.shower = new meteors.Shower(ctx);
      this.shower.draw(this, cam, h, power);
    }
    ctx.disable(mgl.BLEND | mgl.PROGRAM_POINT_SIZE);
    ctx.blend_func = mgl.DEFAULT_BLENDING;
  }

  // 恒星 1 個につき細い帯 1 本。地球の自転角は現在時刻から指定した分だけさかのぼる。
  _draw_arcs(cam, h, power) {
    const p = this.streaks;
    this.bind(p);
    const lat = celestial.LAT * (Math.PI / 180.);
    const arc = (360.985647366 * this.trails / 1440.) * (Math.PI / 180.);
    const segments = Math.min(160, Math.max(10, Math.ceil(arc / Math.sqrt(.080 * this.pixel_angle))));
    const limit = Math.min(6.35, 4.45 + .83 * this.star_intensity);
    p.set('uSegments', segments);
    p.set('uArc', arc);
    p.set('uScale', Math.min(4., Math.max(1.13, (h / 700.) ** .78)));
    p.set('uPole', [.0, Math.sin(lat), -Math.cos(lat)]);
    p.set('uSize', this.ctx.viewport.slice(2));
    p.set('uLimit', limit);
    p.set('uStrength', power * .352);
    p.set('uPlanetCount', this.planet_count);
    _write(p, 'uRotation', this.sun.stars);
    _write(p, 'uProject', viewAxes(cam.vp));
    const count = this.planet_count + searchsorted(this.magnitudes, limit + .19);
    this.arc_vao.render(mgl.TRIANGLE_STRIP, { vertices: 2 * (segments + 1), instances: count });
  }
}
