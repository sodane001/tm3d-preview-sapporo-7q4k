// TM3D の描画エンジン（アプリ版 native/renderer.py の移植）。
// 座標: ファイルは ENU（x 東, y 北, z 上）、描画は GL（x, y 上, -z 北）。
// 名前と処理の順番は Python 版と同じにしてある。違うところには「Web 版:」と書く。

import * as mgl from './mgl.js';
import * as np from './np.js';
import { SHADERS } from './gen/shaders.js';
import * as aerial_light from './aerial_light.js';
import * as atmosphere from './atmosphere.js';
import * as celestial from './celestial.js';
import * as foliage from './foliage.js';
import * as fountains from './fountains.js';
import * as meadow from './meadow.js';
import * as night_lights from './night_lights.js';
import * as precipitation from './precipitation.js';
import * as seasons from './seasons.js';
import * as shadow_detail from './shadow_detail.js';
import * as star_guide from './star_guide.js';
import * as vehicles from './vehicles.js';
import * as water from './water.js';
import * as wavefield from './wavefield.js';

const { glmat, perspective, ortho, look_at, matmul, matvec, inv4, norm } = np;

export const PIN_COLORS = {
  red: [230, 60, 50], orange: [245, 145, 40], yellow: [240, 205, 40], green: [60, 175, 90],
  blue: [50, 120, 230], purple: [150, 80, 210], white: [240, 240, 240],
};
export const LAYER_LABELS = {
  1: '建物', 2: '道路（ベクタ）', 3: '横断歩道', 4: '水域', 5: '街路樹', 6: '高架橋・高架線',
  7: '地形＋航空写真', 8: '路面標示（写真から読取）', 9: '車両（写真から立体化）',
  10: '看板（店名から生成）', 11: '街灯・夜の明かり', 12: '街路（車道・歩道・公園）',
};
export const OVERLAY = [2, 3, 8, 12];
export const DRAW_CELL = 160.0;
export const DRAW_SLACK = 24.0;
export const DRAW_STEPS = [200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000, 0];
export const DRAW_DEFAULT = 0;
export const BRIDGE_NAME = '河川橋の細部';
export const PROP_FINISH = { '噴水の水盤': 1, 'ベンチ': 2, [BRIDGE_NAME]: 3 };

export const QUALITY = [
  { key: 'low', name: '低', scale: 0.8, msaa: 2, shadow: 1024, pcf: 0, ao: false, detail: 0.4, aniso: 2.0, ssr: 14, precip: 0.45 },
  { key: 'mid', name: '中', scale: 1.0, msaa: 2, shadow: 2048, pcf: 1, ao: false, detail: 0.7, aniso: 4.0, ssr: 22, precip: 0.7 },
  { key: 'high', name: '高', scale: 1.0, msaa: 4, shadow: 4096, pcf: 1, ao: true, detail: 1.0, aniso: 16.0, ssr: 32, precip: 1.0 },
  { key: 'ultra', name: '超高', scale: 1.0, msaa: 8, shadow: 6144, pcf: 2, ao: true, detail: 1.25, aniso: 16.0, ssr: 44, precip: 1.3 },
  { key: 'max', name: '最高', scale: 1.5, msaa: 4, shadow: 8192, pcf: 2, ao: true, detail: 1.5, aniso: 16.0, ssr: 56, precip: 1.6 },
];
export const QUALITY_DEFAULT = 2;
export const WEATHERS = ['clear', 'rain', 'snow'];
export const WX_RATE = { oc: [0.7, 0.7], wet: [0.45, 0.10], rain: [1.2, 1.2], fall: [0.8, 0.8], cover: [0.4, 0.4] };
export const SHADERS_LEVELS = [
  { key: 'simple', name: '簡易', title: 'シンプル', note: '太陽の向きによる明暗だけで描く、もっとも軽いシェーダーです。' },
  { key: 'basic', name: '基本', title: 'ベーシック', note: '影と空の映り込みが付く、軽めのシェーダーです。' },
  { key: 'standard', name: '標準', title: 'スタンダード', note: '3.8 までと同じ見た目の、標準のシェーダーです。' },
  { key: 'real', name: 'リアル', title: 'リアル', note: '空・太陽・反射を、光の性質に沿って計算するシェーダーです。' },
  { key: 'photo', name: '写実', title: 'フォトリアル', note: 'カメラで撮ったような光の効果まで加える、もっとも重いシェーダーです。' },
];
export const SHADER_DEFAULT = 3;
export const SNOW_DEFAULT = { amount: 1, road: 1, walk: false, roof: true, trees: true, ice: true, banks: true };
export const SNOW_AMOUNT = [0.6, 1.0, 1.4];
export const BANK_SCALE = [0.55, 1.0, 1.6];
export const BANK_RANGE = 700.0;
// Web 版: 拡大して描くときの上限（ブラウザは VRAM の不足で描画が止まりやすいので、アプリ版より少し控えめ）
export const MAX_SCENE_PIXELS = 14_000_000;

// 大きなシェーダーは、この uniform の値ごとに別々にコンパイルする（Web 版: Direct3D のコンパイラが遅いため）
const MAIN_SPECIALIZE = ['uShade', 'uSapporo', 'uMode', 'uLayer', 'uProp', 'uFacade'];

const tuple = v => Array.from(v, Number);

// ======================================================================= 描画エンジン
export class Renderer {
  constructor(ctx) {
    this.ctx = ctx;
    const P = (vs, fs, name, specialize = []) => ctx.program({ vertex_shader: SHADERS[vs], fragment_shader: SHADERS[fs], name, specialize });
    this.prog_main = P('shaders.mainVS', 'shaders.mainFS', 'main', MAIN_SPECIALIZE);
    this.prog_depth = P('shaders.depthVS', 'shaders.depthFS', 'depth');
    this.prog_sky = P('shaders.skyVS', 'shaders.skyFS', 'sky');
    this.prog_glow = P('shaders.glowVS', 'shaders.glowFS', 'glow');
    this.sky_vao = ctx.vertex_array(this.prog_sky, []);
    this.prog_wet = P('shaders.postVS', 'shaders.wetFS', 'wet', ['uShade']);
    this.wet_vao = ctx.vertex_array(this.prog_wet, []);
    this.prog_gloss = P('shaders.postVS', 'sapporo_shaders.GLOSS', 'gloss');
    this.gloss_vao = ctx.vertex_array(this.prog_gloss, []);
    this.prog_precip = P('shaders.precipVS', 'shaders.precipFS', 'precip');
    this.precip_vao = ctx.vertex_array(this.prog_precip, []);
    this.quality = QUALITY_DEFAULT;
    this.q = { ...QUALITY[this.quality] };
    this.shadow_tex = this.shadow_fbo = null;
    this._make_shadow(this.q.shadow);
    this.prog_down = P('shaders.postVS', 'shaders.downFS', 'down');
    this.prog_up = P('shaders.postVS', 'shaders.upFS', 'up');
    this.prog_comp = P('shaders.postVS', 'shaders.compFS', 'comp');
    this.prog_ao = P('shaders.postVS', 'shaders.aoFS', 'ao');
    this.prog_aoblur = P('shaders.postVS', 'shaders.aoBlurFS', 'aoblur');
    this.prog_rays = P('shaders.postVS', 'shaders.raysFS', 'rays');
    this.prog_meter = P('shaders.postVS', 'sky_shaders.METER_FS', 'meter');
    this.post_vao = {};
    for (const k of ['down', 'up', 'comp', 'ao', 'aoblur', 'rays', 'meter']) this.post_vao[k] = ctx.vertex_array(this['prog_' + k], []);
    this.ao_on = true;
    this.targets = null;
    this.bloom_on = true;
    this.shadow_c = [0, 0, 0]; this.shadow_R = 1.0; this.shadow_bias = 0.0004;
    this.no_light = ctx.texture([1, 1], 4, new Uint8Array([0, 0, 0, 120]));
    this.no_light.filter = [mgl.NEAREST, mgl.NEAREST];
    this.build_pin_geometry();
    this.t0 = performance.now() / 1000;
    this.tick = 0.0;
    this.map = null;
    this.meshes = []; this.grounds = []; this.textures = new Map(); this.clocks = [];
    this.glow = null;
    this.layer_visible = {};
    for (let i = 1; i < 12; i++) this.layer_visible[i] = true;
    Object.assign(this.layer_visible, { 2: false, ground: true, labels: true, bldgLabels: true });
    this.shadows_on = true;
    this.windows_on = true;
    this.draw_dist = DRAW_DEFAULT;
    this.cells = null; this._draw_cache = null;
    this.weather = 'clear';
    this.snow_cover = false;
    this.snow_opts = { ...SNOW_DEFAULT };
    this.shader = SHADER_DEFAULT;
    this.sway = 1.0;
    this.bank_src = null; this.bank = null;
    this.wx = { oc: 0.0, wet: 0.0, rain: 0.0, fall: 0.0, cover: 0.0 };
    this._sun = null;
    this.sapporo = false;
    this.reflection_tex = [];
    this.reflection_grid = [0.0, 0.0, 0.0];
    this.hour = 14.0;
    this.sky_date = celestial.DEFAULT_DATE;
    this.cloudiness = 0.38;
    this.star_intensity = 1.0;
    this.trails = 0;
    this.sky_effect = 'none';
    this.natural_disks = false;
    this.flare_on = true;
    this.tracking = null;
    this._last_aim = null;
    this.star_guide_enabled = false;
    this.guide = this.make_star_labels = null;
    this.fleet = null;
    this.lens = 1;
    this.night_hour = 22.0;
    this.clock_follows_sky = true;
    this.atmosphere = null;
    this.aerial = null;
    this.water = null;
    this.wave_scale = 1.0;
    this.fountains = null;
    this.foliage = null;
    this.meadow = null;
    this.lights = null;
    this.precipitation = null;
    this.detail_shadow = null;
    this._winter_shadow = false;
    this._water_draw_cache = null;
    this._sky_key = null;
    this._sky_hour = this._sky_switch = null;
    this._sky_transition = null;
    this.night = false;
    this.night_t = 0.0;
    this.selected = 0;
    this.shadow_dirty = true;
    this.mode = 'orbit';
    this.orbit = { target: [0.0, 0.0, 0.0], yaw: 0.0, pitch: 0.6, dist: 400.0 };
    this.walk = { pos: [0.0, 1.6, 0.0], yaw: 0.0, pitch: 0.0 };
    this.jump_h = 0.0; this.jump_v = 0.0;
    this.step_lag = 0.0;
    this.coll = null;
    this.collide_on = true;
    this.keys = new Set();
    this.pins = [];
    this.pins_visible = true;
    this.light_vp = np.eye4();
    this.cam = null;
    this.size = [1, 1];
    this.make_clock_texture = null;
    this.fov = 50 * Math.PI / 180;
  }

  // ---------------------------------------------------------------- 補助
  _set(prog, name, value) { prog.set(name, value); }

  _mask(fbo, full) {
    if (this.targets && fbo === this.targets.scene_ms) fbo.color_mask = [[true, true, true, full], [full, full, full, full]];
    else fbo.color_mask = [true, true, true, full];
  }

  _make_shadow(size) {
    const ctx = this.ctx;
    for (const o of [this.shadow_fbo, this.shadow_tex]) if (o) o.release();
    size = Math.min(size, ctx.max_texture_size);
    for (;;) {
      try {
        this.shadow_tex = ctx.depth_texture([size, size]);
        this.shadow_fbo = ctx.framebuffer([], this.shadow_tex);
        break;
      } catch (e) {
        if (size <= 1024) throw e;
        size = Math.floor(size / 2);
      }
    }
    this.shadow_size = size;
    this.shadow_tex.compare_func = '<=';
    this.shadow_tex.repeat_x = this.shadow_tex.repeat_y = false;
    this.shadow_tex.filter = [mgl.LINEAR, mgl.LINEAR];
    this.shadow_dirty = true;
  }

  set_quality(level) {
    level = Math.min(Math.max(level | 0, 0), QUALITY.length - 1);
    this.quality = level;
    this.q = { ...QUALITY[level] };
    if (this.q.shadow !== this.shadow_size) this._make_shadow(this.q.shadow);
    this._release_targets();
    this.bloom_on = true;
    for (const [tid, t] of this.textures) if (tid !== this.mat_id) t.anisotropy = this.q.aniso;
  }

  set_shader(level) {
    level = Math.min(Math.max(level | 0, 0), SHADERS_LEVELS.length - 1);
    if (level !== this.shader) { this.shader = level; this.shadow_dirty = true; }
  }

  render_size(w, h) {
    let s = this.q.scale;
    if (s > 1.0) s = Math.max(1.0, Math.min(s, Math.sqrt(MAX_SCENE_PIXELS / Math.max(w * h, 1))));
    return [Math.max(Math.round(w * s), 1), Math.max(Math.round(h * s), 1)];
  }

  // ---------------------------------------------------------------- 地図を GPU へ
  // Web 版: P は data.js の load_map() が組み立てる（Python の Prepared と同じ属性）。
  // テクスチャは data.js が作って P.gpu_textures に入れておく。
  // メッシュを 1 つ GPU へ送る（Web 版: 読み込みながら 1 つずつ。Python の load の中のループ）
  add_mesh(d) {
    const ctx = this.ctx;
      if (!d.n || !d.count) return;
      const bufs = [], content = [];
      const attr = (arr, fmt, name) => { const b = ctx.buffer(arr); bufs.push(b); content.push([b, fmt, name]); };
      attr(d.pos, '3f', 'aPos');
      if (d.nor) attr(d.nor, '3f', 'aNor');
      if (d.col) attr(d.col, '4f1', 'aCol');
      if (d.uv) attr(d.uv, '2f', 'aUv');
      if (d.feat) attr(d.feat, '1f', 'aFeat');
      if (d.smat) attr(d.smat, '4f1', 'aMat');
      if (d.slit) attr(d.slit, '4f1', 'aSky');
      const ib = ctx.index_buffer(d.idx);
      bufs.push(ib);
      const used = content.filter(c => this.prog_main.has(c[2]));
      const vao = ctx.vertex_array(this.prog_main, used, { index_buffer: ib, index_element_size: 4 });
      const casters = used.filter(c => c[2] === 'aPos' || (c[2] === 'aCol' && d.layer === 5) || (c[2] === 'aUv' && d.fleet));
      const dvao = ctx.vertex_array(this.prog_depth, casters, { index_buffer: ib, index_element_size: 4, skip_errors: true });
      this.meshes.push({
        name: d.name, layer: d.layer, vao, dvao, bufs,
        patch: [ib, used.filter(c => ['aPos', 'aCol', 'aSky'].includes(c[2]))],
        waves: d.waves ? new wavefield.Patches(d.waves) : null,
        tex_id: d.texture || 0, tex: null,
        has: [+!!d.nor, +!!d.col, +!!d.uv, +!!d.feat],
        surf: [+!!d.smat, +!!d.slit],
        ray: d,
      });
      // Web 版: GPU へ送った配列はメモリを空ける（レイキャストに要るのは位置と番号と地物番号だけ）
      d.nor = d.col = d.uv = d.feat = d.smat = d.slit = null;
      }

  load(P) {
    this.begin_load(P);
    for (const d of P.meshes || []) this.add_mesh(d);
    this.finish_load(P);
  }

  begin_load(P) {
    const ctx = this.ctx;
    this.sapporo = P.sky;
    if (P.sapporo) celestial.set_location(...celestial.SAPPORO);
    else if (P.sky) celestial.set_location(...P.origin.slice(0, 3));
    this.selected = 0;
    const nm = P.meta.night || {};
    const light_id = nm.lightmap;
    const st = P.meta.style || {};
    this.styled = st.buildings ? 1.0 : 0.0;
    this.ground_model = st.ground ? (st.outer_buildings ? 2.0 : 1.0) : 0.0;
    this.grid_rot = +(st.grid_rot || 0.0);
    this.mat_id = st.ground_mat;
    this.mat_b = (st.ground_bounds || [0, 0, 1, 1]).map(Number);
    this.flow_id = st.water_flow;
    this.shore_id = st.water_shore;
    this.textures = P.gpu_textures;
  }

  finish_load(P) {
    const ctx = this.ctx;
    const nm = P.meta.night || {};
    // 地表（v1.0 形式）… 札幌の地図にはないが、形だけ残す
    for (const g of P.grounds || []) {
      const tex = this.textures.get(g.texture_id);
      if (!tex) continue;
      const [x0, y0, x1, y1] = g.bounds, e = g.elevation;
      const pos = new Float32Array([x0, e, -y1, x1, e, -y1, x1, e, -y0, x0, e, -y0]);
      const uv = new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]);
      const bp = ctx.buffer(pos), bu = ctx.buffer(uv), bi = ctx.index_buffer(new Uint32Array([0, 2, 1, 0, 3, 2]));
      const vao = ctx.vertex_array(this.prog_main, [[bp, '3f', 'aPos'], [bu, '2f', 'aUv']], { index_buffer: bi, index_element_size: 4 });
      this.grounds.push({ vao, bufs: [bp, bu, bi], tex, size: Math.max(x1 - x0, y1 - y0) });
    }
    // 夜
    this.light_id = nm ? nm.lightmap : null;
    this.light_b = nm ? (nm.bounds || [0, 0, 1, 1]) : [0, 0, 1, 1];
    this.light_g = nm ? [nm.ground_offset ?? 30, nm.ground_scale ?? 4] : [30, 4];
    this.no_win = [...(nm.no_windows || [])];
    // 幅・形式の同じ 2 枚を縦につなぐ（窓割りの表 → 建物ごとの情報）
    const fac = P.fac_tex, feat = P.feat_tex;
    const fw = fac.shape[1];
    this.feature_row = fac.shape[0];
    const both = new Float32Array(fac.data.length + feat.data.length);
    both.set(fac.data); both.set(feat.data, fac.data.length);
    this.fac_tex = ctx.texture([fw, fac.shape[0] + feat.shape[0]], 4, both, { dtype: 'f4' });
    this.fac_tex.filter = [mgl.NEAREST, mgl.NEAREST];
    if (P.glow || P.bridge_lamps) {
      const parts = [P.glow, P.bridge_lamps].filter(Boolean);
      const glow = new Float32Array(parts.reduce((s, a) => s + a.data.length, 0));
      let o = 0;
      for (const a of parts) { glow.set(a.data, o); o += a.data.length; }
      const b = ctx.buffer(glow);
      const vao = ctx.vertex_array(this.prog_glow, [[b, '3f 3f 2f', 'aPos', 'aCol', 'aSB']]);
      this.glow = { vao, buf: b, count: P.glow ? P.glow.shape[0] : 0, all: glow.length / 8 };
    }
    for (const mk of nm.marks || []) if (mk.type === 'clock') this.clocks.push(this.make_clock(mk));
    this._build_cells();
    this.bank_src = P.banks || null;
    this.heightfields = P.heightfields;
    this.coll = P.coll || null;
    const bmin = P.bmin, bmax = P.bmax;
    const cx = (bmin[0] + bmax[0]) / 2, cz = (bmin[2] + bmax[2]) / 2;
    this.scene_center = [cx, this.height_at(cx, -cz), cz];
    this.scene_radius = Math.hypot(bmax[0] - bmin[0], bmax[2] - bmin[2]) / 2 + 40;
    this.ground_extent = Math.max(this.scene_radius, P.terrain_extent, ...this.grounds.map(g => g.size / 2));
    this.shadow_dirty = true;
    this.map = P;
    this.home();
  }

  // 地図に要るシェーダーの変種を、先に裏でコンパイルしておく（Web 版）
  prepare_programs() {
    const shade = this.shader;
    const high = this.sapporo && shade >= 3;
    const seen = new Set();
    const want = (mode, layer, prop, facade) => {
      const key = [mode, layer, prop, facade].join();
      if (seen.has(key)) return;
      seen.add(key);
      this.prog_main.prepare({ uShade: shade, uSapporo: high ? 1 : 0, uMode: mode, uLayer: layer, uProp: prop, uFacade: facade });
    };
    for (const m of this.meshes) {
      const L = m.layer;
      want(m.tex ? (L === 7 ? 1 : L === 10 ? 3 : L === 12 ? 4 : 2) : 0, L, PROP_FINISH[m.name] || 0,
        (L === 1 && !m.tex && m.has[2] > 0.5) ? 1 : 0);
    }
    want(0, 13, 0, 0);       // 雪山
    want(3, 0, 0, 0);        // 時計
    want(0, 0, 0, 0);        // ピン
    this.prog_wet.prepare({ uShade: shade });
  }

  // 夜の明かりの写真（Web 版: テクスチャは読み込みと並行して作るので、その都度引く）
  get light_tex() { return this.light_id != null ? (this.textures.get(this.light_id) || null) : null; }

  _reflection_uniforms(p, sun) {
    const use = this.sapporo && this.shader >= 3;
    this._set(p, 'uSapporo', use);
    if (!use) return;
    this.atmosphere.bind(p);
    this.water.bind(p);
    const trace = this.quality >= 1;
    if (trace && this.map.reflection) {
      const [grid, refs, faces, bounds] = this.map.reflection;
      this.map.reflection = null;
      try {
        for (const a of [grid, refs, faces]) {
          const [h, w, c] = a.shape;
          const t = this.ctx.texture([w, h], c, a.data, { dtype: 'f4' });
          this.reflection_tex.push(t);
          t.filter = [mgl.NEAREST, mgl.NEAREST];
          t.repeat_x = t.repeat_y = false;
        }
        this.reflection_grid = tuple(bounds);
      } catch (e) {
        console.warn('reflection', e);
        for (const t of this.reflection_tex) t.release();
        this.reflection_tex = [];
        this.reflection_grid = [0.0, 0.0, 0.0];
      }
    }
    this._set(p, 'uCityGrid', trace ? this.reflection_grid : [0.0, 0.0, 0.0]);
    this._set(p, 'uViewRay', glmat(np.inv3(np.take(this.cam.vp, [0, 1, 3], [0, 1, 2])), 3, 3));
    this._set(p, 'uCityAmb', tuple(sun.amb));
    this._set(p, 'uCityCars', !!(this.layer_visible[9] ?? true));
    this._set(p, 'uCityRow', this.feature_row);
    this._set(p, 'uCityLayers', [+(this.layer_visible[1] ?? true), +(this.layer_visible[5] ?? true),
      +this.windows_on, +(this.layer_visible.ground ?? true)]);
    this._set(p, 'uCitySnow', [this.wx.cover, +this.snow_opts.trees, +this.snow_opts.roof]);
    this._set(p, 'uSeason', seasons.calendar(this));
    this._set(p, 'uCityBounds', this.light_b);
    this._set(p, 'uCityGround', this.light_g);
    const rng = this.draw_range();
    this._set(p, 'uCityRange', rng ? [...rng[0], rng[1]] : [0, 0, 0, 0]);
    this._set(p, 'uCityLightVP', glmat(this.light_vp));
    this._set(p, 'uCityBias', this.shadows_on ? this.shadow_bias : -1.0);
    const texs = (this.reflection_tex.length ? this.reflection_tex : [this.no_light, this.no_light, this.no_light])
      .concat([this.fac_tex, this.light_tex || this.no_light]);
    ['uCells', 'uRefs', 'uFaces', 'uCityFac', 'uCityLight'].forEach((name, i) => {
      texs[i].use(3 + i);
      this._set(p, name, 3 + i);
    });
  }

  // ---------------------------------------------------------------- 描画距離
  _build_cells() {
    const first = [], count = [], mn = [], mx = [], mesh = [];
    this.meshes.forEach((m, i) => {
      const c = m.ray.cells;
      m.celled = !!c;
      if (!c) return;
      first.push(c.first); count.push(c.count); mn.push(c.min); mx.push(c.max);
      mesh.push(new Int32Array(c.first.length).fill(i));
    });
    this._draw_cache = null;
    if (!first.length) { this.cells = null; return; }
    const cat = (arrs, C) => { const n = arrs.reduce((s, a) => s + a.length, 0); const o = new C(n); let k = 0; for (const a of arrs) { o.set(a, k); k += a.length; } return o; };
    const C = {
      first: cat(first, Float64Array), count: cat(count, Float64Array),
      min: cat(mn, Float64Array), max: cat(mx, Float64Array), mesh: cat(mesh, Int32Array),
    };
    const n = C.first.length;
    C.n = n;
    C.same = new Uint8Array(Math.max(n - 1, 0));
    for (let i = 0; i < n - 1; i++) C.same[i] = C.mesh[i + 1] === C.mesh[i] ? 1 : 0;
    C.center = new Float64Array(n * 3); C.extent = new Float64Array(n * 3); C.radius = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let r2 = 0;
      for (let k = 0; k < 3; k++) {
        C.center[i * 3 + k] = 0.5 * (C.min[i * 3 + k] + C.max[i * 3 + k]);
        const e = 0.5 * (C.max[i * 3 + k] - C.min[i * 3 + k]);
        C.extent[i * 3 + k] = e;
        r2 += e * e;
      }
      C.radius[i] = Math.sqrt(r2);
    }
    this.cells = C;
  }

  draw_range() {
    const s = +this.draw_dist;
    if (s <= 0 || !this.map || !this.cam) return null;
    const fade = Math.max(s * 0.28, 60.0);
    if (this.mode === 'orbit') return [[...this.orbit.target], s + this.orbit.dist, fade];
    return [[...this.cam.eye], s, fade];
  }

  in_draw(enu, inner = 0.0) {
    const rng = this.draw_range();
    if (!rng) return true;
    return np.dist([enu[0], enu[2], -enu[1]], rng[0]) <= rng[1] - rng[2] * inner;
  }

  _draw_runs(rng, cam = null) {
    const C = this.cells;
    if (!C || (!rng && !cam)) return null;
    const [c, R] = rng ? [rng[0], rng[1]] : [[0, 0, 0], -1.0];
    let eye = null, planes = null;
    const move = 12.0, turn = 0.04;
    if (cam) {
      const vp = cam.vp;
      eye = cam.eye;
      planes = [];
      for (const s of [1, -1]) for (let r = 0; r < 2; r++) {
        const p = [vp[12] + s * vp[r * 4], vp[13] + s * vp[r * 4 + 1], vp[14] + s * vp[r * 4 + 2]];
        const l = Math.hypot(...p);
        planes.push(p.map(v => v / l));
      }
    }
    const k = this._draw_cache;
    if (k && (R < 0) === (k[1] < 0) && (eye === null) === (k[2] === null)
      && np.dist(c, k[0]) + Math.abs(R - k[1]) <= DRAW_SLACK
      && (eye === null || (np.dist(eye, k[2]) <= move && Math.max(...planes.map((p, i) => np.dist(p, k[3][i]))) <= turn))) {
      return k[4];
    }
    const n = C.n;
    const vis = new Uint8Array(n);
    if (!rng) vis.fill(1);
    else {
      const R2 = (R + DRAW_SLACK) ** 2;
      for (let i = 0; i < n; i++) {
        let d2 = 0;
        for (let a = 0; a < 3; a++) {
          const d = Math.max(C.min[i * 3 + a] - c[a], c[a] - C.max[i * 3 + a], 0);
          d2 += d * d;
        }
        vis[i] = d2 <= R2 ? 1 : 0;
      }
    }
    if (eye) {
      for (let i = 0; i < n; i++) {
        if (!vis[i]) continue;
        const ox = C.center[i * 3] - eye[0], oy = C.center[i * 3 + 1] - eye[1], oz = C.center[i * 3 + 2] - eye[2];
        const distance = Math.sqrt(ox * ox + oy * oy + oz * oz);
        const pad = 1 + move + turn * (distance + C.radius[i]);
        let ok = true;
        for (const p of planes) {
          const side = ox * p[0] + oy * p[1] + oz * p[2]
            + C.extent[i * 3] * Math.abs(p[0]) + C.extent[i * 3 + 1] * Math.abs(p[1]) + C.extent[i * 3 + 2] * Math.abs(p[2]);
          if (side < -pad) { ok = false; break; }
        }
        vis[i] = ok ? 1 : 0;
      }
    }
    const runs = Renderer._runs(C, vis);
    this._draw_cache = [[...c], R, eye ? [...eye] : null, planes, runs];
    return runs;
  }

  static _runs(C, vis) {
    const n = vis.length;
    const runs = new Map();
    let a = -1;
    for (let i = 0; i < n; i++) {
      if (!vis[i]) continue;
      const start = !(i > 0 && vis[i - 1] && C.same[i - 1]);
      if (start) a = i;
      const end = !(i < n - 1 && vis[i + 1] && C.same[i]);
      if (end) {
        const m = C.mesh[a];
        if (!runs.has(m)) runs.set(m, []);
        runs.get(m).push([C.first[a], C.first[i] + C.count[i] - C.first[a]]);
      }
    }
    return runs;
  }

  height_at(x, y) {
    const hfs = this.heightfields || [];
    for (const [b, h] of hfs) {
      const [x0, y0, x1, y1] = b;
      if (x < x0 || x > x1 || y < y0 || y > y1) continue;
      const [ny, nx] = h.shape;
      const fx = Math.min((x - x0) / (x1 - x0) * (nx - 1), nx - 1.001);
      const fy = Math.min((y - y0) / (y1 - y0) * (ny - 1), ny - 1.001);
      const c = Math.floor(fx), r = Math.floor(fy);
      const tx = fx - c, ty = fy - r;
      const H = h.data;
      return H[r * nx + c] * (1 - tx) * (1 - ty) + H[r * nx + c + 1] * tx * (1 - ty)
        + H[(r + 1) * nx + c] * (1 - tx) * ty + H[(r + 1) * nx + c + 1] * tx * ty;
    }
    if (!hfs.length) return 0.0;
    const [x0, y0, x1, y1] = hfs[0][0];
    return this.height_at(Math.min(Math.max(x, x0), x1), Math.min(Math.max(y, y0), y1));
  }

  home() {
    this.tracking = null;
    this.lens = 1;
    const c = (this.map && this.map.meta.camera) || {};
    const t = c.target || [0, 0, 0];
    this.orbit = { target: [+t[0], +(t.length > 2 ? t[2] : 0), -t[1]],
      yaw: np.radians(c.yaw ?? -35), pitch: np.radians(c.pitch ?? 40), dist: +(c.distance ?? 450) };
    this.mode = 'orbit';
  }

  set_mode(mode) {
    this.tracking = null;
    this.lens = 1;
    if (mode === 'walk' && this.mode !== 'walk') {
      const t = this.orbit.target;
      this.walk = { pos: [t[0], 1.6, t[2]], yaw: this.orbit.yaw, pitch: 0.05 };
      this.jump_h = 0.0; this.jump_v = 0.0;
    } else if (mode === 'orbit' && this.mode === 'walk') {
      const w = this.walk;
      const f = [-Math.sin(w.yaw), -Math.cos(w.yaw)];
      Object.assign(this.orbit, { target: [w.pos[0] + f[0] * 60, 0.0, w.pos[2] + f[1] * 60], yaw: w.yaw, pitch: 0.5, dist: 160.0, level: null, sight: false });
    }
    this.mode = mode;
  }

  fly_to(enu, dist = 140.0) {
    this.set_mode('orbit');
    this.orbit.level = null;
    this.orbit.sight = false;
    this.orbit.target = [enu[0], 0.0, -enu[1]];
    this.orbit.dist = dist;
    this.orbit.pitch = Math.max(this.orbit.pitch, 0.45);
  }

  get magnification() { return this.sapporo && this.shader >= 3 ? this.lens : 1; }

  track(key) {
    this.tracking = (this.sapporo && this.shader >= 3 && star_guide.TARGETS && key in star_guide.TARGETS) ? key : null;
    this._last_aim = null;
    if (this.tracking && this.mode === 'orbit') this._track_eye = [...this.camera().eye];
  }

  _aim() {
    const k0 = this._last_aim;
    if (k0 && k0[0] === this.tracking && k0[1] === this._sky_key) return;
    const key = this.tracking;
    this._last_aim = [key, this._sky_key];
    const direction = star_guide.sightline(key, ...this._sky_key);
    if (direction[1] < 0 || (!['sun', 'moon'].includes(key) && !celestial.is_night(...this._sky_key))) { this.tracking = null; return; }
    const yaw = Math.atan2(-direction[0], -direction[2]);
    const pitch = Math.min(1.5706, Math.asin(Math.min(1, direction[1])));
    if (this.mode === 'walk') Object.assign(this.walk, { yaw, pitch });
    else {
      const dist = Math.min(this.orbit.dist, 48.0);
      const center = this._track_eye.map((v, i) => v + dist * direction[i]);
      Object.assign(this.orbit, { yaw, pitch: -pitch, dist, level: center[1], target: center, sight: true });
    }
  }

  camera(pixel_offset = null) {
    const [w, h] = this.size;
    const aspect = w / Math.max(h, 1);
    const o = this.orbit, wk = this.walk;
    const ground = this.height_at(o.target[0], -o.target[2]);
    o.target[1] = o.sight ? o.level : (o.level == null ? ground : Math.max(ground, o.level));
    wk.pos[1] = this.height_at(wk.pos[0], -wk.pos[2]) + 1.6 + this.jump_h - this.step_lag;
    let eye, center, fov, near;
    if (this.mode === 'orbit') {
      if (o.level != null && !(o.sight && this.tracking)) o.pitch = Math.max(o.pitch, this._orbit_floor());
      const back = [Math.sin(o.yaw) * Math.cos(o.pitch), Math.sin(o.pitch), Math.cos(o.yaw) * Math.cos(o.pitch)];
      eye = o.target.map((v, i) => v + back[i] * o.dist);
      center = [...o.target]; fov = 50.0; near = Math.max(0.5, o.dist * 0.01);
    } else {
      const look = [-Math.sin(wk.yaw) * Math.cos(wk.pitch), Math.sin(wk.pitch), -Math.cos(wk.yaw) * Math.cos(wk.pitch)];
      eye = [...wk.pos];
      center = eye.map((v, i) => v + look[i]); fov = 72.0; near = 0.15;
    }
    const far = Math.max(6000.0, (this.ground_extent ?? 1000) * 4);
    const th = Math.tan(np.radians(fov) / 2) / this.magnification;
    this.fov = 2 * Math.atan(th);
    const vp = matmul(perspective(this.fov, aspect, near, far), look_at(eye, center, [0, 1, 0]));
    if (pixel_offset) {
      for (let r = 0; r < 2; r++) for (let c = 0; c < 4; c++) vp[r * 4 + c] += vp[12 + c] * (2 * pixel_offset[r] / [w, h][r]);
    }
    this.cam = { eye, vp, inv: inv4(vp), near, far, tan: [th * aspect, th] };
    return this.cam;
  }

  sun_day() {
    const t = (this.hour - 6) / 12;
    const el = Math.max(Math.sin(Math.PI * t), 0.02) * np.radians(72);
    const az = np.radians(90 + 180 * t);
    const e = Math.sin(az) * Math.cos(el), n = Math.cos(az) * Math.cos(el), u = Math.sin(el);
    const warm = 1 - Math.min(u * 2.2, 1);
    return {
      dir: norm([e, u, -n]),
      col: [0.95, (0.93 - warm * 0.25) * 0.95, (0.85 - warm * 0.45) * 0.95],
      amb: [0.42 + warm * 0.05, 0.45 - warm * 0.03, 0.52 - warm * 0.1],
      zenith: [0.22 - warm * 0.08, 0.45 - warm * 0.15, 0.80 - warm * 0.2],
      horizon: [0.72 + warm * 0.2, 0.80 - warm * 0.05, 0.88 - warm * 0.25],
    };
  }

  set_sky(day, hour, animate = false) {
    this.sky_date = day;
    this.night = celestial.is_night(day, hour);
    if (this.night) this.night_hour = hour; else this.hour = hour;
    if (!animate) { this._sky_switch = this.night; this._sky_transition = null; }
  }

  _update_sky_time(dt) {
    let hour = this.night ? this.night_hour : this.hour;
    if (dt <= 0 || this._sky_hour == null) this._sky_transition = null;
    else if (this._sky_switch !== this.night) this._sky_transition = [this._sky_hour, hour, 0.0];
    this._sky_switch = this.night;
    if (this._sky_transition) {
      let [start, end, t] = this._sky_transition;
      t += dt / 1.45;
      if (t >= 1 || end !== hour) this._sky_transition = null;
      else { this._sky_transition = [start, end, t]; hour = start + (end - start) * t * t * (3 - 2 * t); }
    }
    const k = this._sky_key;
    if (!k || k[0] !== this.sky_date || k[1] !== hour) this.shadow_dirty = true;
    this._sky_hour = hour;
    if (!k || k[0] !== this.sky_date || k[1] !== hour) this._sky_key = [this.sky_date, hour];
  }

  sun() {
    if (this.sapporo && this.shader >= 3) {
      const sky = celestial.lighting(this.sky_date, this._sky_hour != null ? this._sky_hour : (this.night ? this.night_hour : this.hour), this.natural_disks);
      this.night_t = sky.night;
      return this._weather_light(sky);
    }
    const day = this.sun_day();
    const k = this.night_t;
    if (k <= 0) return this._weather_light(day);
    const el = np.radians(38), az = np.radians(205);
    const moon = { dir: norm([Math.sin(az) * Math.cos(el), Math.sin(el), -Math.cos(az) * Math.cos(el)]),
      col: [0.55, 0.6, 0.75], amb: [0.05, 0.06, 0.1], zenith: [0.01, 0.015, 0.045], horizon: [0.09, 0.085, 0.11] };
    const out = {};
    for (const key of ['col', 'amb', 'zenith', 'horizon']) out[key] = day[key].map((v, i) => v + (moon[key][i] - v) * k);
    out.dir = k > 0.5 ? moon.dir : day.dir;
    return this._weather_light(out);
  }

  // ---------------------------------------------------------------- 天気
  weather_goal() {
    const w = this.weather;
    const after = this.sapporo && this.shader >= 3 && this.sky_effect === 'rainbow' && w === 'clear';
    return { oc: { rain: 1.0, snow: 0.92 }[w] ?? 0.0, wet: w === 'rain' ? 1.0 : after ? 0.78 : 0.0,
      rain: w === 'rain' ? 1.0 : 0.0, fall: w === 'snow' ? 1.0 : 0.0, cover: this.snow_cover ? 1.0 : 0.0 };
  }

  step_weather(dt) {
    for (const [k, goal] of Object.entries(this.weather_goal())) {
      const v = this.wx[k];
      if (v !== goal) {
        const [up, down] = WX_RATE[k];
        this.wx[k] = goal > v ? Math.min(goal, v + up * dt) : Math.max(goal, v - down * dt);
      }
    }
  }

  snap_weather() { Object.assign(this.wx, this.weather_goal()); }

  snowiness() {
    const tot = this.wx.rain + this.wx.fall;
    return tot > 1e-6 ? this.wx.fall / tot : (this.weather === 'snow' ? 1.0 : 0.0);
  }

  weather_grade() { return 1.0 - 0.10 * this.wx.oc * (1.0 - 0.8 * this.snowiness()); }

  _weather_light(s) {
    const oc = this.wx.oc, cov = this.wx.cover;
    if (oc <= 0 && cov <= 0) return s;
    const k = +this.night_t, sn = this.snowiness();
    const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
    const lum = 0.5 + 0.5 * Math.min(Math.max(s.dir[1], 0.0) * 2.2, 1.0);
    const zen = mix(mix([0.42, 0.45, 0.50], [0.72, 0.74, 0.78], sn).map(v => v * lum), mix([0.030, 0.030, 0.036], [0.085, 0.066, 0.062], sn), k);
    const hor = mix(mix([0.62, 0.65, 0.69], [0.85, 0.86, 0.89], sn).map(v => v * lum), mix([0.085, 0.080, 0.085], [0.17, 0.13, 0.115], sn), k);
    const out = { ...s };
    out.zenith = mix(s.zenith, zen, oc);
    out.horizon = mix(s.horizon, hor, oc);
    out.col = s.col.map(v => v * (1.0 - 0.5 * oc));
    let amb = [...s.amb];
    const m = np.mean(amb);
    amb = mix(amb, [m, m, m], 0.8 * oc).map(v => v * (1.0 + (0.42 - 0.14 * sn) * oc));
    out.amb = amb.map(v => v * (1.0 + 0.22 * cov));
    return out;
  }

  // ---------------------------------------------------------------- 入力
  _orbit_floor() {
    const o = this.orbit;
    if (o.level == null) return 0.05;
    if (o.sight) {
      const back = o.dist * Math.cos(o.pitch);
      const x = o.target[0] + Math.sin(o.yaw) * back;
      const z = o.target[2] + Math.cos(o.yaw) * back;
      const slope = (this.height_at(x, -z) + 1.5 - o.level) / Math.max(1, o.dist);
      return Math.asin(Math.max(-0.99999999, Math.min(0.99999999, slope)));
    }
    const height = o.level - this.height_at(o.target[0], -o.target[2]);
    return Math.max(-0.4, Math.min(0.05, (1.6 - height) / Math.max(1, o.dist)));
  }

  rotate(dx, dy) {
    this.tracking = null;
    dx /= this.magnification; dy /= this.magnification;
    if (this.mode === 'orbit') {
      this.orbit.yaw -= dx * 0.005;
      this.orbit.pitch = Math.min(Math.max(this.orbit.pitch + dy * 0.005, this._orbit_floor()), 1.55);
    } else {
      this.walk.yaw += dx * 0.004;
      this.walk.pitch = Math.min(Math.max(this.walk.pitch + dy * 0.004, -1.45), this.sapporo ? 1.5706 : 1.45);
    }
  }

  look(dx, dy, sens = 0.0022) {
    if (this.mode !== 'walk') return;
    this.tracking = null;
    sens /= this.magnification;
    this.walk.yaw -= dx * sens;
    this.walk.pitch = Math.min(Math.max(this.walk.pitch - dy * sens, -1.45), this.sapporo ? 1.5706 : 1.45);
  }

  pan(dx, dy) {
    if (this.mode !== 'orbit') return;
    this.tracking = null;
    const o = this.orbit;
    const s = o.dist * 0.0016 / this.magnification;
    const rt = [Math.cos(o.yaw), -Math.sin(o.yaw)];
    const fw = [-Math.sin(o.yaw), -Math.cos(o.yaw)];
    o.target[0] += (-rt[0] * dx + fw[0] * dy) * s;
    o.target[2] += (-rt[1] * dx + fw[1] * dy) * s;
  }

  zoom(delta) {
    if (this.mode === 'orbit') {
      this.tracking = null;
      this.orbit.dist = Math.min(Math.max(this.orbit.dist * Math.exp(delta * 0.0012), 15), (this.ground_extent ?? 1000) * 2.5);
    } else {
      const y = this.walk.yaw, d = -delta * 0.02;
      this._walk_move(-Math.sin(y) * d, -Math.cos(y) * d);
    }
  }

  _coll() {
    const c = (this.collide_on && this.mode === 'walk') ? this.coll : null;
    if (c) {
      const k = +this.wx.cover;
      const on = k > 0.01 && this.snow_opts.banks && this.bank_src;
      c.bank_scale = on ? BANK_SCALE[this.snow_opts.amount | 0] * k * k * (3 - 2 * k) : 0.0;
      c.water_block = !(k > 0.5 && this.snow_opts.ice);
    }
    return c;
  }

  _walk_move(dx, dz) {
    const w = this.walk.pos;
    const c = this._coll();
    if (!c) { w[0] += dx; w[2] += dz; return; }
    const n = Math.min(Math.max(1, Math.ceil(Math.hypot(dx, dz) / 0.1)), 40);
    for (let i = 0; i < n; i++) {
      const feet = this.height_at(w[0], -w[2]) + this.jump_h;
      [w[0], w[2]] = c.move(w[0], w[2], w[0] + dx / n, w[2] + dz / n, feet, this.jump_h > 0.05);
    }
  }

  update_walk(dt) {
    if (this.mode !== 'walk') return;
    const k = this.keys;
    const w = this.walk.pos;
    const c = this._coll();
    let fl = 0.0;
    if (c) {
      const g = this.height_at(w[0], -w[2]);
      const top = c.floor(w[0], w[2], g + this.jump_h + (c.STEP ?? 0.32));
      if (top != null) fl = Math.max(0.0, top - g);
    }
    this.step_lag *= Math.exp(-Math.min(dt, 0.1) * 14.0);
    if (this.jump_v <= 0.0 && this.jump_h <= fl + 1e-3) {
      if (fl - this.jump_h > 0.02) this.step_lag = Math.min(this.step_lag + fl - this.jump_h, 0.4);
      this.jump_h = fl;
      if (k.has('Space')) this.jump_v = k.has('Shift') ? 5.6 : 4.7;
    }
    if (this.jump_h > fl || this.jump_v > 0.0) {
      const t = Math.min(dt, 0.05);
      this.jump_h += this.jump_v * t - 0.5 * 9.8 * t * t;
      this.jump_v -= 9.8 * t;
      if (this.jump_h <= fl && this.jump_v <= 0.0) { this.jump_h = fl; this.jump_v = 0.0; }
    }
    const f = (+(k.has('W') || k.has('Up'))) - (+(k.has('S') || k.has('Down')));
    const s = (+(k.has('D') || k.has('Right'))) - (+(k.has('A') || k.has('Left')));
    if (!f && !s) return;
    const speed = (k.has('Shift') ? 16 : 5) * Math.min(dt, 0.1);
    const y = this.walk.yaw;
    const fw = [-Math.sin(y), -Math.cos(y)], rt = [Math.cos(y), -Math.sin(y)];
    const ln = Math.hypot(f, s);
    this._walk_move((fw[0] * f + rt[0] * s) / ln * speed, (fw[1] * f + rt[1] * s) / ln * speed);
  }

  project(enu) {
    const p = matvec(this.cam.vp, [enu[0], enu[2], -enu[1], 1.0]);
    if (p[3] <= 1e-6) return null;
    const [w, h] = this.size;
    return [(p[0] / p[3] * 0.5 + 0.5) * w, (0.5 - p[1] / p[3] * 0.5) * h, p[3]];
  }

  // 画面座標 → {t, point(ENU), fid} または null
  raycast(px, py) {
    if (!this.cam || !this.map) return null;
    const [w, h] = this.size;
    const nx = px / w * 2 - 1, ny = 1 - py / h * 2;
    const a = matvec(this.cam.inv, [nx, ny, -1, 1.0]);
    const b = matvec(this.cam.inv, [nx, ny, 1, 1.0]);
    const o = a.slice(0, 3).map(v => v / a[3]);
    const d = norm(b.slice(0, 3).map((v, i) => v / b[3] - o[i]));
    const inv = d.map(v => 1 / (Math.abs(v) < 1e-12 ? 1e-12 : v));
    let best = Infinity, hit = 0;
    const box = (mn, mx, tmax) => {
      let t0 = 0, t1 = tmax;
      for (let k = 0; k < 3; k++) {
        const ta = (mn[k] - o[k]) * inv[k], tb = (mx[k] - o[k]) * inv[k];
        t0 = Math.max(t0, Math.min(ta, tb)); t1 = Math.min(t1, Math.max(ta, tb));
      }
      return t0 <= t1;
    };
    for (const m of this.meshes) {
      const L = m.layer;
      if (m.name === BRIDGE_NAME && this.shader < 3) continue;
      if (!(this.layer_visible[L] ?? true) || (L === 7 && !this.layer_visible.ground)) continue;
      const r = m.ray;
      if (!box(r.bmin, r.bmax, best)) continue;
      if (!r.chunks) r.chunks = ray_chunks(r.pos, r.idx);
      const P = r.pos, T = r.idx;
      for (const [s, e, mn, mx] of r.chunks) {
        if (!box(mn, mx, best)) continue;
        for (let t = s; t < e; t++) {
          const i0 = T[t * 3] * 3, i1 = T[t * 3 + 1] * 3, i2 = T[t * 3 + 2] * 3;
          const e1 = [P[i1] - P[i0], P[i1 + 1] - P[i0 + 1], P[i1 + 2] - P[i0 + 2]];
          const e2 = [P[i2] - P[i0], P[i2 + 1] - P[i0 + 1], P[i2 + 2] - P[i0 + 2]];
          const pv = np.cross(d, e2);
          const det = np.dot(e1, pv);
          if (Math.abs(det) <= 1e-9) continue;
          const idet = 1 / det;
          const tv = [o[0] - P[i0], o[1] - P[i0 + 1], o[2] - P[i0 + 2]];
          const u = np.dot(tv, pv) * idet;
          if (u < 0 || u > 1) continue;
          const qv = np.cross(tv, e1);
          const v = np.dot(qv, d) * idet;
          if (v < 0 || u + v > 1) continue;
          const tt = np.dot(e2, qv) * idet;
          if (tt > 0 && tt < best) { best = tt; hit = r.feat_u ? r.feat_u[T[t * 3]] : 0; }
        }
      }
    }
    if (!isFinite(best)) return null;
    const g = o.map((v, i) => v + d[i] * best);
    const rng = this.draw_range();
    if (rng && np.dist(g, rng[0]) > rng[1]) return null;
    return { t: best, point: [g[0], -g[2], g[1]], fid: hit };
  }

  pin_scale(enu) {
    if (!this.cam) return 6.0;
    const e = this.cam.eye;
    const dist = Math.hypot(enu[0] - e[0], enu[2] - e[1], -enu[1] - e[2]);
    return Math.min(Math.max(dist * 0.05, 3), 60);
  }

  enu_to_latlon(x, y) {
    const lat0 = this.map.origin[0], lon0 = this.map.origin[1];
    const R = 6378137;
    return [lat0 + y / (R * Math.PI / 180), lon0 + x / (Math.cos(np.radians(lat0)) * R * Math.PI / 180)];
  }

  // ---------------------------------------------------------------- 時計・ピンの形
  make_clock(mk) {
    const ctx = this.ctx;
    const [cx, cy, cz] = mk.center;
    const [nx, ny] = mk.normal;
    const w = mk.width / 2, h = mk.height / 2;
    const rx = -ny, ry = nx;
    const P = [[cx - rx * w, cy - ry * w, cz - h], [cx + rx * w, cy + ry * w, cz - h],
      [cx + rx * w, cy + ry * w, cz + h], [cx - rx * w, cy - ry * w, cz + h]];
    const pos = new Float32Array(P.flatMap(p => [p[0], p[2], -p[1]]));
    const nor = new Float32Array([nx, 0, -ny, nx, 0, -ny, nx, 0, -ny, nx, 0, -ny]);
    const uv = new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]);
    const bufs = [ctx.buffer(pos), ctx.buffer(nor), ctx.buffer(uv), ctx.index_buffer(new Uint32Array([0, 1, 2, 0, 2, 3]))];
    const vao = ctx.vertex_array(this.prog_main, [[bufs[0], '3f', 'aPos'], [bufs[1], '3f', 'aNor'], [bufs[2], '2f', 'aUv']],
      { index_buffer: bufs[3], index_element_size: 4 });
    const W = 512, H = Math.max(16, Math.round(512 * mk.height / mk.width));
    const tex = ctx.texture([W, H], 3);
    tex.filter = [mgl.LINEAR, mgl.LINEAR];
    tex.repeat_x = tex.repeat_y = false;
    return { vao, bufs, tex, size: [W, H], shown: '', style: mk.style };
  }

  update_clock(c) {
    let txt;
    if (this.sapporo && this.shader >= 3 && this.clock_follows_sky && this._sky_hour != null) {
      const total = ((Math.round(this._sky_hour * 60) % 1440) + 1440) % 1440;
      txt = `${String(Math.floor(total / 60)).padStart(2, '0')}:${String(total % 60).padStart(2, '0')}`;
    } else {
      const d = new Date();
      txt = `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
    }
    if (c.shown === txt || !this.make_clock_texture) return;
    c.shown = txt;
    c.tex.write(this.make_clock_texture(txt, ...c.size, c.style));
  }

  build_pin_geometry() {
    const pos = [], nor = [], idx = [];
    const add = (p, n) => { pos.push(...p); nor.push(...n); return pos.length / 3 - 1; };
    const r = 0.035;
    for (let k = 0; k < 6; k++) {
      const a1 = k * Math.PI / 3, a2 = (k + 1) * Math.PI / 3, am = (a1 + a2) / 2;
      const n = [Math.cos(am), 0, Math.sin(am)];
      const v = [[r * Math.cos(a1), 0, r * Math.sin(a1)], [r * Math.cos(a2), 0, r * Math.sin(a2)],
        [r * Math.cos(a2), 0.72, r * Math.sin(a2)], [r * Math.cos(a1), 0.72, r * Math.sin(a1)]].map(p => add(p, n));
      idx.push(v[0], v[1], v[2], v[0], v[2], v[3]);
    }
    const R = 0.16, cy = 0.84, S = 12, T = 8;
    const base = pos.length / 3;
    for (let i = 0; i <= T; i++) for (let j = 0; j <= S; j++) {
      const th = i / T * Math.PI, ph = j / S * Math.PI * 2;
      const n = [Math.sin(th) * Math.cos(ph), Math.cos(th), Math.sin(th) * Math.sin(ph)];
      add([n[0] * R, cy + n[1] * R, n[2] * R], n);
    }
    for (let i = 0; i < T; i++) for (let j = 0; j < S; j++) {
      const a = base + i * (S + 1) + j, b = a + S + 1;
      idx.push(a, b, a + 1, a + 1, b, b + 1);
    }
    const ctx = this.ctx;
    const bp = ctx.buffer(new Float32Array(pos)), bn = ctx.buffer(new Float32Array(nor));
    const bi = ctx.index_buffer(new Uint32Array(idx));
    this.pin_vao = ctx.vertex_array(this.prog_main, [[bp, '3f', 'aPos'], [bn, '3f', 'aNor']], { index_buffer: bi, index_element_size: 4 });
  }

  // ---------------------------------------------------------------- 描画
  shadow_focus() {
    let c, R;
    if (this.mode === 'walk') {
      const w = this.walk;
      c = [w.pos[0] - Math.sin(w.yaw) * 60, w.pos[1], w.pos[2] - Math.cos(w.yaw) * 60];
      R = 240.0;
    } else {
      c = [...this.orbit.target];
      R = Math.max(this.orbit.dist * 1.2, 150.0);
    }
    if (R >= this.scene_radius * 0.8) return [[...this.scene_center], this.scene_radius];
    return [c, R];
  }

  render_shadow(sun) {
    const [c, R] = this.shadow_focus();
    this.shadow_c = c; this.shadow_R = R;
    const back = Math.min(Math.max(R * 2, 900.0, 260.0 / Math.max(sun.dir[1], 0.05)), this.scene_radius * 4);
    const eye = c.map((v, i) => v + sun.dir[i] * back);
    const far = back + R + 300.0;
    const up = Math.abs(sun.dir[1]) > 0.99 ? [0, 0, 1] : [0, 1, 0];
    this.light_vp = matmul(ortho(-R, R, -R, R, 1, far), look_at(eye, c, up));
    this.shadow_bias = Math.max(0.25, 2 * R / this.shadow_size * 2.0) / far;
    const detail = this.sapporo && this.shader >= 3;
    if (detail) {
      this.light_vp = shadow_detail.snapped(this.light_vp, this.shadow_size);
      this.shadow_bias = Math.max(0.038, 2 * R / this.shadow_size * 1.13) / far;
    }
    const winter = detail && this._winter_shadow && this.map.trees;
    const ok = this._draw_shadow(this.light_vp, this.shadow_fbo, winter ? 2 : 0, detail);
    // Web 版: シェーダーのコンパイルが終わるまでは描き直しを続ける
    this.shadow_dirty = !ok;
  }

  _draw_shadow(vp, fbo, tree_mode, cull, roof = false) {
    const ctx = this.ctx;
    fbo.use();
    fbo.clear(0, 0, 0, 0, { depth: 1.0 });
    ctx.enable(mgl.DEPTH_TEST);
    ctx.disable(mgl.CULL_FACE | mgl.BLEND);
    ctx.polygon_offset = cull ? [1.24, 2.0] : [1.5, 3.0];
    this._set(this.prog_depth, 'uLightVP', glmat(vp));
    let runs = null;
    if (cull && this.cells) runs = Renderer._runs(this.cells, shadow_detail.visible_cells(this.cells, vp));
    let ok = this.prog_depth.ready();
    this.meshes.forEach((m, i) => {
      const L = m.layer;
      if (m.name === BRIDGE_NAME && this.shader < 3) return;
      if (!(this.layer_visible[L] ?? true) || [2, 3, 8, 12].includes(L)) return;
      if ((!roof && L === 7) || (roof && L === 5)) return;
      this._set(this.prog_depth, 'uTreeDepth', L === 5 ? tree_mode : 0);
      const close_cars = cull && this.fleet && this.fleet.active && m.ray.fleet;
      if (close_cars) this.fleet.begin(this.prog_depth);
      if (runs && m.celled) {
        for (const [first, count] of runs.get(i) || []) m.dvao.render(mgl.TRIANGLES, { vertices: count, first });
      } else m.dvao.render(mgl.TRIANGLES);
      if (close_cars) this.fleet.finish(this.prog_depth, true);
    });
    ctx.polygon_offset = [0.0, 0.0];
    return ok;
  }

  _near_shadows(cam, sun, tick, force) {
    const [c, R, fade] = shadow_detail.Detail.focus(this, cam);
    if (this.detail_shadow && this.detail_shadow.level !== this.quality) {
      this.detail_shadow.release();
      this.detail_shadow = null;
    }
    if (!this.detail_shadow) {
      if (fade <= 0) return;
      this.detail_shadow = new shadow_detail.Detail(this.ctx, this.quality);
    }
    const near = this.detail_shadow;
    force = force || near.fade <= 0 || near.changed(c, R);
    near.fade = fade;
    if (near.fade <= 0) return;
    if (force) {
      near.center = c; near.radius = R;
      const ray = sun.dir;
      const back = Math.min(Math.max(700.0, 260.0 / Math.max(ray[1], 0.05)), this.scene_radius * 4.0);
      const far = back + 280.0 + R;
      const up = Math.abs(ray[1]) > 0.99 ? [0, 0, 1] : [0, 1, 0];
      const vp = matmul(ortho(-R, R, -R, R, 1.0, far), look_at(c.map((v, i) => v + ray[i] * back), c, up));
      near.vp = shadow_detail.snapped(vp, near.size);
      near.span = far - 1.0;
      this._draw_shadow(near.vp, near.static, this.foliage ? 1 : 0, true);
    }
    near.animate(this, cam.eye, tick, force);
  }

  _scene(cam, sun, night_t, shadows, fog, sel = 0.0, rng = null, wx = null) {
    const ctx = this.ctx;
    const p = this.prog_main;
    const S = (k, v) => p.set(k, v);
    S('uVP', glmat(cam.vp));
    S('uLightVP', glmat(this.light_vp));
    const high = !!(this.sapporo && wx && this.shader >= 3);
    S('uNormalBias', high ? Math.max(0.035, this.shadow_R * 1.6 / this.shadow_size) : 0.35);
    shadow_detail.bind(this.detail_shadow, p, high && shadows);
    night_lights.bind(this, p, high);
    S('uModel', glmat(np.eye4()));
    S('uTint', [0, 0, 0, 0]);
    S('uColDef', [0.8, 0.8, 0.8, 1.0]);
    S('uSunDir', tuple(sun.dir)); S('uSunCol', tuple(sun.col)); S('uAmb', tuple(sun.amb));
    S('uNight', +night_t);
    S('uStyled', this.styled ?? 0.0);
    S('uGroundModel', this.ground_model ?? 0.0);
    S('uGridRot', this.grid_rot ?? 0.0);
    (this.textures.get(this.mat_id) || this.no_light).use(4);
    S('uMatMap', 4);
    S('uMatB', this.mat_b || [0, 0, 1, 1]);
    const flow_t = this.textures.get(this.flow_id);
    (flow_t || this.no_light).use(9);
    S('uFlowMap', 9);
    S('uHasFlow', flow_t ? 1.0 : 0.0);
    const shore = this.textures.get(this.shore_id);
    S('uShore', 7);
    S('uHasShore', !!shore);
    (shore || this.no_light).use(7);
    S('uNoWin', [...this.no_win, -9, -9, -9, -9].slice(0, 4));
    (this.light_tex || this.no_light).use(2);
    S('uLightMap', 2);
    precipitation.bind(this, p, high);
    this.fac_tex.use(5);
    S('uFacTex', 5);
    S('uFeatureRow', this.feature_row);
    S('uFacade', 0.0);
    const tick = wx ? +wx.time : this.tick;
    S('uTime', tick);
    S('uSway', this.sway * (1.0 + 0.8 * ((wx && wx.rain) || 0.0)));
    S('uLightB', tuple(this.light_b));
    S('uGround', tuple(this.light_g));
    S('uHorizon', tuple(sun.horizon));
    S('uCam', tuple(cam.eye));
    S('uShadowOn', !!shadows);
    S('uWindows', !!this.windows_on);
    S('uSel', +sel);
    S('uFog', +fog);
    S('uShadowBias', +this.shadow_bias);
    S('uPcf', this.q.pcf | 0);
    S('uDetail', +this.q.detail);
    S('uZenith', tuple(sun.zenith));
    S('uDrawC', rng ? tuple(rng[0]) : [0, 0, 0]);
    S('uDraw', rng ? +rng[1] : 0.0);
    S('uDrawW', rng ? +rng[2] : 1.0);
    S('uOvercast', wx ? +wx.oc : 0.0);
    S('uWet', wx ? +wx.wet : 0.0);
    S('uRain', wx ? +wx.rain : 0.0);
    S('uFall', wx ? +wx.fall : 0.0);
    S('uSnow', wx ? +wx.cover : 0.0);
    S('uSeason', high ? seasons.calendar(this) : [0, 0, 0, 0]);
    S('uGrade', wx ? +wx.grade : 1.0);
    S('uSSR', (wx && wx.ssr) ? 1.0 : 0.0);
    S('uShade', wx ? this.shader | 0 : Math.min(this.shader | 0, 2));
    S('uSapporo', high);
    S('uTownFade', (high && this.atmosphere.backdrop > 0) ? (this.atmosphere.detail ? 2 : 1) : 0);
    S('uPlaneClip', (wx && wx.clip) ? tuple(wx.clip) : [0, 0, 0, 0]);
    S('uBasinCount', 0);
    S('uFootingCount', 0);
    S('uWaves', 6);
    const contact = (high && this.fleet && (this.layer_visible[9] ?? true)) ? this.fleet.contacts : 0;
    S('uUnderCount', contact);
    if (contact) p.write('uUnderCar', this.fleet.occluders);
    let trees = 0.0;
    if (high) {
      this.atmosphere.bind(p);
      if ((this.layer_visible[5] ?? true) && this.foliage) trees = foliage.Foliage.distance(this.quality);
      this.water.waves.use(6);
      const plane = this.water.plane;
      S('uWaterLevel', plane ? tuple(plane) : [0, 0, 0, 0]);
      S('uHeightScale', this.water.height_scale);
      S('uWaveGain', this.wave_scale);
      if (this.map.footings && (this.layer_visible[6] ?? true)) this.water.footings(p, cam.eye, this.map.footings);
      if (this.fountains && this.layer_visible[4]) this.fountains.set_basins(p, cam, rng);
    }
    S('uTreeRange', trees);
    const so = this.snow_opts;
    S('uSnowOpt', [SNOW_AMOUNT[so.amount | 0], +so.road, so.walk ? 1.0 : 0.0, 0.0]);
    S('uSnowOpt2', [so.roof ? 1.0 : 0.0, so.trees ? 1.0 : 0.0, so.ice ? 1.0 : 0.0, 0.0]);
    S('uBank', [0.0, 0.0, 1.0, 0.0]);
    const runs = this._draw_runs(rng, high ? cam : null);
    S('uLayer', 0);
    S('uHasSurf', [0.0, 0.0]);
    this.shadow_tex.use(1);
    S('uShadow', 1);
    S('uTex', 0);
    if (this.layer_visible.ground && this.grounds.length) {
      S('uMode', 1);
      S('uHas', [0, 0, 1, 0]);
      S('uColDef', [1, 1, 1, 1]);
      for (const g of this.grounds) { g.tex.use(0); g.vao.render(mgl.TRIANGLES); }
      S('uColDef', [0.8, 0.8, 0.8, 1.0]);
    }
    this.meshes.forEach((m, i) => {
      const L = m.layer;
      if (m.name === BRIDGE_NAME && !high) return;
      if (!(this.layer_visible[L] ?? true)) return;
      if (L === 7 && !this.layer_visible.ground) return;
      let part = (runs && m.celled) ? runs.get(i) : null;
      if (runs && m.celled && !part) return;
      if (m.name === 'ライトアップ' && night_t < 0.05) return;
      if (m.tex_id && !m.tex) { m.tex = this.textures.get(m.tex_id) || null; if (!m.tex) return; }   // Web 版: 写真がまだ届いていない
      const overlay = OVERLAY.includes(L);
      if (overlay) ctx.polygon_offset = [-1.0, [2, 12].includes(L) ? -4.0 : -8.0];
      S('uHas', m.has);
      S('uHasSurf', m.surf || [0, 0]);
      S('uLayer', L | 0);
      S('uProp', PROP_FINISH[m.name] || 0);
      S('uMode', m.tex ? (L === 7 ? 1 : L === 10 ? 3 : L === 12 ? 4 : 2) : 0);
      S('uFacade', (L === 1 && !m.tex && m.has[2] > 0.5) ? 1.0 : 0.0);
      if (m.tex) m.tex.use(0);
      const close_cars = high && this.fleet && this.fleet.active && m.ray.fleet;
      if (close_cars) this.fleet.begin(p);
      const waves = (high && this.quality > 0 && !(wx && wx.clip)) ? m.waves : null;
      if (waves) part = waves.begin(this, cam.eye, part, m.ray.count, water._split_triangle);
      if (part == null) m.vao.render(mgl.TRIANGLES);
      else for (const [f0, n] of part) m.vao.render(mgl.TRIANGLES, { vertices: n, first: f0 });
      if (close_cars) this.fleet.finish(p);
      if (waves) waves.draw(p);
      if (overlay) ctx.polygon_offset = [0.0, 0.0];
    });
    S('uHasSurf', [0, 0]);
    S('uProp', 0);
    if (wx && wx.cover > 0.01 && this.snow_opts.banks && this.bank_src) this._draw_banks(wx, rng);
    if (trees > 0) this.foliage.render(this, cam, sun, fog, wx, rng, tick, trees, shadows);
    if (high && this.meadow && this.quality > 0) this.meadow.render(this, cam, sun, wx, tick, shadows);
    if (this.detail_shadow) this.detail_shadow.raw.clear(14);
    S('uLayer', 0);
  }

  _draw_banks(wx, rng) {
    const ctx = this.ctx, src = this.bank_src;
    if (!this.bank) {
      const bufs = [ctx.buffer(src.pos.data), ctx.buffer(src.nor.data), ctx.buffer(src.col.data), ctx.buffer(src.uv.data), ctx.index_buffer(src.idx.data)];
      const vao = ctx.vertex_array(this.prog_main, [[bufs[0], '3f', 'aPos'], [bufs[1], '3f', 'aNor'], [bufs[2], '4f1', 'aCol'], [bufs[3], '2f', 'aUv']],
        { index_buffer: bufs[4], index_element_size: 4 });
      this.bank = { vao, bufs };
    }
    let c, R;
    if (this.mode === 'orbit') {
      if (this.orbit.dist > 3200) return;
      c = [...this.orbit.target]; R = BANK_RANGE + this.orbit.dist * 0.8;
    } else { c = [...this.walk.pos]; R = BANK_RANGE; }
    if (rng) { c = rng[0]; R = Math.min(R, rng[1]); }
    const p = this.prog_main;
    const S = (k, v) => p.set(k, v);
    const k = +wx.cover;
    S('uBank', [1.0, BANK_SCALE[this.snow_opts.amount | 0] * k * k * (3 - 2 * k), R, 0.0]);
    S('uBankC', tuple(c));
    S('uMode', 0);
    S('uLayer', 13);
    S('uHas', [1, 1, 1, 0]);
    S('uFacade', 0.0);
    S('uProp', 0);
    const cells = src.cells;
    if (!cells) this.bank.vao.render(mgl.TRIANGLES);
    else {
      const [first, count, mn, mx] = cells;
      const vis = [];
      for (let i = 0; i < first.length; i++) {
        const dx = Math.max(mn.data[i * 3] - c[0], c[0] - mx.data[i * 3], 0);
        const dz = Math.max(mn.data[i * 3 + 2] - c[2], c[2] - mx.data[i * 3 + 2], 0);
        if (dx * dx + dz * dz <= R * R) vis.push(i);
      }
      const F = first.data || first, N = count.data || count;
      let a = 0;
      while (a < vis.length) {
        let b = a;
        while (b + 1 < vis.length && vis[b + 1] === vis[b] + 1) b++;
        const f0 = F[vis[a]];
        this.bank.vao.render(mgl.TRIANGLES, { vertices: F[vis[b]] + N[vis[b]] - f0, first: f0 });
        a = b + 1;
      }
    }
    S('uBank', [0.0, 0.0, 1.0, 0.0]);
  }

  _draw_fountains(cam, sun, fbo, rng, clip = null) {
    if (!this.fountains || !this.layer_visible[4] || (this.wx.cover > 0.5 && this.snow_opts.ice)) return;
    fbo.depth_mask = false;
    this._mask(fbo, false);
    const scale = 0.5 / Math.tan(0.5 * this.fov) / (clip ? this.water.OVERSCAN : 1.0);
    this.fountains.render(cam, sun, this.tick, fbo.size, scale, this.quality, rng, this.atmosphere, clip);
    this._mask(fbo, true);
    fbo.depth_mask = true;
  }

  _draw_glow(cam, fbo, rng, clip = null) {
    if (!this.glow || this.night_t <= 0.01 || !(this.layer_visible[11] ?? true)) return;
    const ctx = this.ctx, g = this.prog_glow;
    const high = this.sapporo && this.shader >= 3;
    const scale = clip ? this.water.OVERSCAN : 1.0;
    g.set('uVP', glmat(cam.vp));
    g.set('uPx', fbo.size[1] / (2 * Math.tan(this.fov / 2) * scale));
    g.set('uTime', this.tick);
    g.set('uNight', +this.night_t);
    g.set('uDrawC', rng ? tuple(rng[0]) : [0, 0, 0]);
    g.set('uDraw', rng ? +rng[1] : 0.0);
    g.set('uDrawW', rng ? +rng[2] : 1.0);
    g.set('uSapporo', high);
    if (high) {
      g.set('uEye', tuple(cam.eye));
      g.set('uGlowClip', clip ? tuple(clip) : [0, 0, 0, 0]);
      g.set('uHaze', Math.max(this.wx.rain, this.wx.fall));
      const liquid = this.layer_visible[4] && !(this.wx.cover > 0.5 && this.snow_opts.ice);
      g.set('uGlowLayers', [+this.layer_visible[9], +liquid, +this.layer_visible[1]]);
    }
    ctx.enable(mgl.BLEND | mgl.PROGRAM_POINT_SIZE);
    ctx.blend_func = [mgl.ONE, mgl.ONE];
    fbo.depth_mask = false;
    this._mask(fbo, false);
    const count = this.glow[(high && this.layer_visible[6]) ? 'all' : 'count'];
    if (count) this.glow.vao.render(mgl.POINTS, { vertices: count });
    this._mask(fbo, true);
    fbo.depth_mask = true;
    ctx.disable(mgl.BLEND);
    ctx.blend_func = mgl.DEFAULT_BLENDING;
  }

  _water_view(cam, sun, size, fog, wx) {
    const ctx = this.ctx;
    if (!this.water) this.water = new water.Mirror(ctx);
    if (!this.fountains && this.map && this.map.fountains && this.map.fountains.length) this.fountains = new fountains.Fountains(ctx, this.map.fountains);
    const m = this.water;
    if (!this.targets || !this.map) { m.plane = null; return; }
    if (!m.begin(this.map.water_planes, cam, size, this.quality, this.layer_visible.ground && this.layer_visible[7], this.layer_visible[4])) return;
    ctx.disable(mgl.CULL_FACE | mgl.BLEND | mgl.DEPTH_TEST);
    this.atmosphere.draw(m.camera, m.fbo.size[1], 0.0);
    ctx.enable(mgl.DEPTH_TEST);
    const radius = [0.0, 360.0, 640.0, 900.0, 1200.0][this.quality];
    let bounds = this.draw_range();
    if (!bounds || radius < bounds[1]) bounds = [cam.eye, radius, radius * 0.23];
    const main_cache = this._draw_cache;
    this._draw_cache = this._water_draw_cache;
    this._scene(m.camera, sun, +this.night_t, this.shadows_on, fog, 0.0, bounds, { ...wx, clip: m.plane, ssr: false });
    this._draw_fountains(m.camera, sun, m.fbo, bounds, m.plane);
    this._draw_glow(m.camera, m.fbo, bounds, m.plane);
    this._water_draw_cache = this._draw_cache;
    this._draw_cache = main_cache;
  }

  frame(fbo, w, h, dt, { time_s = null, pixel_offset = null } = {}) {
    const ctx = this.ctx;
    this.size = [w, h];
    this.update_walk(dt);
    const goal = this.night ? 1.0 : 0.0;
    const sky_active = this.sapporo && this.shader >= 3;
    if (sky_active) {
      this._update_sky_time(dt);
      if (this.tracking) this._aim();
    } else if (this._sky_key != null) {
      this.tracking = null;
      this._sky_key = this._sky_hour = this._sky_switch = this._sky_transition = null;
      this.night_t = goal;
    } else if (this.night_t !== goal) {
      const before = this.night_t > 0.5;
      this.night_t = Math.abs(goal - this.night_t) < 0.02 ? goal : this.night_t + (goal - this.night_t) * Math.min(dt * 4, 1);
      if ((this.night_t > 0.5) !== before) this.shadow_dirty = true;
    }
    this.step_weather(dt);
    const sun = this._sun = this.sun();
    const cam = this.camera(pixel_offset);
    const tick = this.tick = time_s == null ? performance.now() / 1000 - this.t0 : time_s;
    if (this.map) {
      if (sky_active) {
        if (this.map.cars && (this.layer_visible[9] ?? true)) {
          if (!this.fleet) this.fleet = new vehicles.Fleet(this, this.map.cars);
          this.fleet.update(cam.eye, this.quality, this.magnification);
        }
        if (!this.foliage && this.map.trees && (this.layer_visible[5] ?? true)) this.foliage = new foliage.Foliage(ctx, this.map.trees);
        const leafless = seasons.calendar(this)[2] > 0.56;
        if (this._winter_shadow !== leafless) { this._winter_shadow = leafless; this.shadow_dirty = true; }
        if (precipitation.active(this.wx) && this.quality > 0) {
          if (!this.precipitation) this.precipitation = new precipitation.Weather(ctx);
          this.precipitation.update(this, cam.eye);
        }
      }
      const [c, R] = this.shadow_focus();
      if (Math.abs(R / this.shadow_R - 1) > 0.3 || Math.hypot(c[0] - this.shadow_c[0], c[2] - this.shadow_c[2]) > this.shadow_R * 0.3) this.shadow_dirty = true;
      if (this.shadows_on && this.shader >= 1) {
        const force = this.shadow_dirty;
        if (force) this.render_shadow(sun);
        if (sky_active) this._near_shadows(cam, sun, tick, force);
      }
      if (sky_active && this.night_t > 0 && (this.layer_visible[11] ?? true)) {
        if (!this.lights) this.lights = new night_lights.Lights(this);
        this.lights.update(this, cam.eye, perspective, look_at);
      }
      if (sky_active && this.quality > 0 && this.textures.has(this.mat_id)) {
        if (!this.meadow) this.meadow = new meadow.Meadow(this);
        this.meadow.update(this, cam);
      }
    }
    const out_fbo = fbo;
    let sw = w, sh = h;
    if (this.bloom_on) this._ensure_targets(...this.render_size(w, h));
    if (this.targets) {
      fbo = this.targets.scene_ms;
      [sw, sh] = this.targets.size;
    }
    const fog = Math.max(1 / ((this.ground_extent ?? 1000) * 1.6), this.wx.rain / 2400.0, this.wx.fall / 1500.0);
    const wx = { ...this.wx, grade: this.weather_grade(), ssr: !!this.targets && this.shader >= 2, time: tick };
    if (sky_active) {
      if (!this.atmosphere) this.atmosphere = new atmosphere.Atmosphere(ctx, this.map ? this.map.origin : null);
      let backdrop = 0.0;
      if (this.map && (this.layer_visible[1] ?? true) && this.quality >= 1) backdrop = this.draw_dist > 0 ? Math.max(0.91, 0.00087 * this.draw_dist) : 39.0;
      this.atmosphere.update(cam, sun, this.wx, this.quality, this.shader, wx.time, this.cloudiness, this.star_intensity,
        this.magnification, this.trails, backdrop, this.sky_effect);
      this._water_view(cam, sun, [sw, sh], fog, wx);
    }
    fbo.use();
    ctx.viewport = [0, 0, sw, sh];
    fbo.clear(...sun.horizon, this.targets ? 0.0 : 1.0, { depth: 1.0 });
    ctx.disable(mgl.CULL_FACE | mgl.BLEND);
    ctx.disable(mgl.DEPTH_TEST);
    if (sky_active) this.atmosphere.draw(cam, sh, this.targets ? 0.0 : 1.0);
    else {
      const ps = this.prog_sky;
      ps.set('uInvVP', glmat(cam.inv));
      for (const [k, v] of [['uCam', cam.eye], ['uSunDir', sun.dir], ['uZenith', sun.zenith], ['uHorizon', sun.horizon], ['uSunCol', sun.col]]) ps.set(k, tuple(v));
      ps.set('uNight', +this.night_t);
      ps.set('uTime', this.tick);
      ps.set('uOvercast', +this.wx.oc);
      ps.set('uAlpha', this.targets ? 0.0 : 1.0);
      ps.set('uShade', this.shader | 0);
      this.sky_vao.render(mgl.TRIANGLES, { vertices: 3 });
    }
    ctx.enable(mgl.DEPTH_TEST);
    if (!this.map) {
      if (this.targets) this._post(out_fbo, w, h);
      return cam;
    }
    const p = this.prog_main;
    const S = (k, v) => p.set(k, v);
    const rng = this.draw_range();
    this._scene(cam, sun, +this.night_t, !!this.shadows_on && this.shader >= 1, fog, +this.selected, rng, wx);
    if (sky_active) this._draw_fountains(cam, sun, fbo, rng);
    if (this.clocks.length && (this.layer_visible[11] ?? true)) {
      S('uMode', 3); S('uLayer', 0); S('uProp', 0); S('uFacade', 0.0);
      S('uHas', [1, 0, 1, 0]);
      S('uColDef', [1, 1, 1, 1]);
      for (const c of this.clocks) { this.update_clock(c); c.tex.use(0); c.vao.render(mgl.TRIANGLES); }
      S('uColDef', [0.8, 0.8, 0.8, 1.0]);
    }
    if (this.pins_visible && this.pins.length) {
      S('uMode', 0); S('uLayer', 0); S('uProp', 0); S('uFacade', 0.0);
      S('uDraw', 0.0);
      S('uSel', 0.0);
      S('uHas', [1, 0, 0, 0]);
      for (const pin of this.pins) {
        const s = this.pin_scale(pin.pos);
        const M = np.diag4([s, s, s, 1.0]);
        M[3] = pin.pos[0]; M[7] = pin.pos[2]; M[11] = -pin.pos[1];
        S('uModel', glmat(M));
        const c = PIN_COLORS[pin.color] || PIN_COLORS.red;
        S('uTint', [c[0] / 255, c[1] / 255, c[2] / 255, 1.0]);
        this.pin_vao.render(mgl.TRIANGLES);
      }
      S('uModel', glmat(np.eye4()));
      S('uTint', [0, 0, 0, 0]);
    }
    this._draw_glow(cam, fbo, rng);
    this._precip(cam, sun, fbo, sh);
    if (this.targets) this._post(out_fbo, w, h);
    return cam;
  }

  _precip(cam, sun, fbo, sh) {
    const rain = this.wx.rain, fall = this.wx.fall;
    if (rain <= 0.01 && fall <= 0.01) return;
    const ctx = this.ctx, g = this.prog_precip;
    const eye = cam.eye;
    const p = matvec(cam.inv, [0.0, 0.0, 1.0, 1.0]);
    const fwd = norm([p[0] / p[3] - eye[0], p[1] / p[3] - eye[1], p[2] / p[3] - eye[2]]);
    let right = np.cross(fwd, [0.0, 1.0, 0.0]);
    right = Math.hypot(...right) > 1e-4 ? norm(right) : [1.0, 0.0, 0.0];
    const up = np.cross(right, fwd);
    const k = +this.night_t;
    const hor = sun.horizon, amb = sun.amb;
    const col_rain = hor.map((v, i) => v * 1.08 * (1 - k) + [0.36, 0.35, 0.36][i] * k);
    const col_snow = [0.97, 0.98, 1.0].map((v, i) => v * Math.min(1.0, np.mean(amb) * 2.1) * (1 - k) + [0.52, 0.48, 0.46][i] * k);
    g.set('uVP', glmat(cam.vp));
    g.set('uCam', tuple(eye));
    g.set('uRight', tuple(right));
    g.set('uUp', tuple(up));
    g.set('uTime', this.tick);
    g.set('uPxAng', 2 * Math.tan(this.fov / 2) / Math.max(sh, 1));
    ctx.enable(mgl.BLEND);
    ctx.blend_func = [mgl.SRC_ALPHA, mgl.ONE_MINUS_SRC_ALPHA];
    fbo.depth_mask = false;
    this._mask(fbo, false);
    for (const [kind, amt, n, box, col, wind] of [[0.0, rain, 18000, 34.0, col_rain, [1.7, 0.0, 0.8]], [1.0, fall, 16000, 38.0, col_snow, [1.3, 0.0, 0.6]]]) {
      if (amt <= 0.01) continue;
      if (this.sapporo && this.shader >= 3 && this.quality > 0 && this.precipitation) {
        this.precipitation.draw(this, cam, right, up, sh, kind, amt, col);
        continue;
      }
      g.set('uKind', kind);
      g.set('uAmt', Math.min(amt * 1.5, 1.0));
      g.set('uBox', box);
      g.set('uCol', tuple(col));
      g.set('uWind', wind);
      this.precip_vao.render(mgl.TRIANGLES, { vertices: Math.floor(n * this.q.precip * amt) * 6 });
    }
    this._mask(fbo, true);
    fbo.depth_mask = true;
    ctx.disable(mgl.BLEND);
    ctx.blend_func = mgl.DEFAULT_BLENDING;
  }

  // ---------------------------------------------------------------- 仕上げ（光のにじみ・色の調整）
  _ensure_targets(w, h) {
    if (this.targets && this.targets.size[0] === w && this.targets.size[1] === h) return;
    const ctx = this.ctx;
    this._release_targets();
    try {
      const t = { size: [w, h] };
      let ms = Math.min(this.q.msaa, ctx.max_samples);
      for (;;) {
        try {
          t.rb = [ctx.renderbuffer([w, h], 4, { samples: ms, dtype: 'f2' }), ctx.depth_renderbuffer([w, h], { samples: ms }),
            ctx.renderbuffer([w, h], 4, { samples: ms, dtype: 'f2' })];
          break;
        } catch (e) {
          if (ms <= 0) throw e;
          ms = ms > 2 ? ms >> 1 : 0;
        }
      }
      t.msaa = ms;
      t.scene_ms = ctx.framebuffer([t.rb[0], t.rb[2]], t.rb[1]);
      t.scene_tex = ctx.texture([w, h], 4, null, { dtype: 'f2' });
      t.depth_tex = ctx.depth_texture([w, h]);
      t.depth_tex.compare_func = '';
      t.depth_tex.filter = [mgl.NEAREST, mgl.NEAREST];
      t.depth_tex.repeat_x = t.depth_tex.repeat_y = false;
      t.norm_tex = ctx.texture([w, h], 4, null, { dtype: 'f2' });
      t.norm_tex.filter = [mgl.NEAREST, mgl.NEAREST];
      t.norm_tex.repeat_x = t.norm_tex.repeat_y = false;
      t.scene = ctx.framebuffer([t.scene_tex, t.norm_tex], t.depth_tex);
      t.finish = ctx.framebuffer([t.scene_tex]);
      t.wet_tex = ctx.texture([w, h], 4, null, { dtype: 'f2' });
      t.wet = ctx.framebuffer([t.wet_tex]);
      const aw = Math.max(w >> 1, 1), ah = Math.max(h >> 1, 1);
      t.ao = [];
      for (let k = 0; k < 2; k++) {
        const tex = ctx.texture([aw, ah], 2, null, { dtype: 'f2' });
        tex.filter = k === 0 ? [mgl.NEAREST, mgl.NEAREST] : [mgl.LINEAR, mgl.LINEAR];
        tex.repeat_x = tex.repeat_y = false;
        t.ao.push([tex, ctx.framebuffer([tex]), [aw, ah]]);
      }
      const rt = ctx.texture([aw, ah], 4, null, { dtype: 'f2' });
      rt.filter = [mgl.LINEAR, mgl.LINEAR];
      rt.repeat_x = rt.repeat_y = false;
      t.rays = [rt, ctx.framebuffer([rt]), [aw, ah]];
      const meter = ctx.texture([32, 32], 4, null, { dtype: 'f2' });
      t.meter = [meter, ctx.framebuffer([meter])];
      t.bloom = [];
      let bw = Math.max(w >> 1, 1), bh = Math.max(h >> 1, 1);
      for (let i = 0; i < 6; i++) {
        const tex = ctx.texture([bw, bh], 4, null, { dtype: 'f2' });
        t.bloom.push([tex, ctx.framebuffer([tex]), [bw, bh]]);
        if (Math.min(bw, bh) <= 8) break;
        bw = Math.max(bw >> 1, 1); bh = Math.max(bh >> 1, 1);
      }
      for (const tex of [t.scene_tex, t.wet_tex, ...t.bloom.map(b => b[0])]) {
        tex.filter = [mgl.LINEAR, mgl.LINEAR];
        tex.repeat_x = tex.repeat_y = false;
      }
      this.targets = t;
    } catch (e) {
      console.error('targets', e);
      this.targets = null;
      this.bloom_on = false;
    }
  }

  _release_targets() {
    const t = this.targets;
    if (!t) return;
    for (const o of [t.scene_ms, t.scene, t.finish, t.scene_tex, t.norm_tex, t.depth_tex, t.wet, t.wet_tex, ...t.rb,
      ...[...t.bloom, ...t.ao, t.rays, t.meter].flatMap(b => b.slice(0, 2))]) o.release();
    this.targets = null;
  }

  _finish_reflection(targets) {
    const ctx = this.ctx, p = this.prog_gloss;
    targets.finish.use();
    [['wet_tex', 'uLight'], ['depth_tex', 'uDepth'], ['norm_tex', 'uNormals']].forEach(([key, sampler], i) => {
      targets[key].use(i);
      p.set(sampler, i);
    });
    const projection = np.take(this.cam.vp, [0, 1, 3], [0, 1, 2]);
    p.set('uViewRay', glmat(np.inv3(projection), 3, 3));
    p.set('uVertical', [projection[1], projection[4], projection[7]]);
    p.set('uNF', [this.cam.near, this.cam.far]);
    p.set('uQuality', this.quality | 0);
    ctx.enable(mgl.BLEND);
    ctx.blend_func = [mgl.ONE, mgl.ONE];
    this.gloss_vao.render(mgl.TRIANGLES, { vertices: 3 });
    ctx.disable(mgl.BLEND);
    ctx.blend_func = mgl.DEFAULT_BLENDING;
  }

  _meter_sun(t) {
    const [tex, fb] = t.meter;
    fb.use();
    this.atmosphere.bind(this.prog_meter);
    t.depth_tex.use(2);
    this.prog_meter.set('uDepth', 2);
    this.prog_meter.set('uProject', glmat(np.take(this.cam.vp, [0, 1, 3], [0, 1, 2]), 3, 3));
    this.post_vao.meter.render(mgl.TRIANGLES, { vertices: 3 });
    tex.build_mipmaps();
  }

  _post(out_fbo, w, h) {
    const ctx = this.ctx, t = this.targets;
    ctx.copy_framebuffer(t.scene, t.scene_ms);
    ctx.disable(mgl.DEPTH_TEST | mgl.BLEND | mgl.CULL_FACE);
    const night = +this.night_t;
    const shade = this.shader | 0;
    const ao_on = this.ao_on && this.q.ao && shade >= 2;
    const [tw, th] = t.size;
    let scene = t.scene_tex;
    const sun = this._sun || this.sun();
    if (this.map && this.cam && shade >= 2 && (shade >= 3 || this.wx.wet > 0.01 || this.wx.cover > 0.01)) {
      scene.filter = [mgl.LINEAR_MIPMAP_LINEAR, mgl.LINEAR];
      scene.build_mipmaps();
      t.wet.use();
      scene.use(0);
      t.depth_tex.use(1);
      t.norm_tex.use(2);
      const pw = this.prog_wet;
      pw.set('uScene', 0); pw.set('uDepth', 1); pw.set('uNorm', 2);
      pw.set('uVP', glmat(this.cam.vp));
      pw.set('uInvVP', glmat(this.cam.inv));
      pw.set('uCam', tuple(this.cam.eye));
      pw.set('uHorizon', tuple(sun.horizon));
      pw.set('uZenith', tuple(sun.zenith));
      pw.set('uNF', [this.cam.near, this.cam.far]);
      pw.set('uTime', this.tick);
      pw.set('uNight', night);
      pw.set('uRain', +this.wx.rain);
      pw.set('uSteps', Math.floor(this.q.ssr * (shade >= 4 ? 1.5 : 1.0)));
      pw.set('uShade', shade);
      pw.set('uSunDir', tuple(sun.dir));
      pw.set('uSunCol', tuple(sun.col));
      pw.set('uOvercast', +this.wx.oc);
      this.shadow_tex.use(9);
      pw.set('uCityShadow', 9);
      this._reflection_uniforms(pw, sun);
      const drawn = this.wet_vao.render(mgl.TRIANGLES, { vertices: 3 });
      scene.filter = [mgl.LINEAR, mgl.LINEAR];
      // Web 版: 映り込みのシェーダーができあがるまでは、元の絵をそのまま使う
      if (drawn) {
        if (this.sapporo && shade >= 3) this._finish_reflection(t);
        else scene = t.wet_tex;
      }
    }
    if (ao_on) {
      const [[a_tex, a_fb, a_size], [b_tex, b_fb]] = t.ao;
      a_fb.use();
      t.depth_tex.use(0);
      this.prog_ao.set('uDepth', 0);
      this.prog_ao.set('uTan', this.cam.tan);
      this.prog_ao.set('uNF', [this.cam.near, this.cam.far]);
      this.prog_ao.set('uPx', [1.0 / a_size[0], 1.0 / a_size[1]]);
      this.post_vao.ao.render(mgl.TRIANGLES, { vertices: 3 });
      b_fb.use();
      a_tex.use(0);
      this.prog_aoblur.set('uSrc', 0);
      this.prog_aoblur.set('uTexel', [1.0 / a_size[0], 1.0 / a_size[1]]);
      this.post_vao.aoblur.render(mgl.TRIANGLES, { vertices: 3 });
    }
    let ray_amt = 0.0, sun_uv = [0.5, 0.5, 0.0];
    if (shade >= 3 && this.map && this.cam && night < 0.5 && this.wx.oc < 0.98) {
      const direction = this.sapporo ? sun.sun : sun.dir;
      const q = matvec(this.cam.vp, [...direction, 0.0]);
      if (q[3] > 0) {
        const u = q[0] / q[3] * 0.5 + 0.5, v = q[1] / q[3] * 0.5 + 0.5;
        if (u > -0.4 && u < 1.4 && v > -0.4 && v < 1.4) {
          sun_uv = [u, v, (u >= 0 && u <= 1 && v >= 0 && v <= 1) ? 1.0 : 0.0];
          ray_amt = (1.0 - this.wx.oc) * (1.0 - 2.0 * night) * Math.min(Math.max(sun.dir[1] * 6.0, 0.0), 1.0);
        }
      }
    }
    let beams = false;
    let flare = (shade >= 4 ? 1.0 : 0.75) * ray_amt * sun_uv[2];
    if (this.sapporo && this.map && shade >= 3) {
      const radius = 0.5 * sun.sun_size / this.cam.tan[1];
      const margin = Math.min(sun_uv[0], 1 - sun_uv[0], sun_uv[1], 1 - sun_uv[1]);
      flare = (this.flare_on && margin > -radius) ? (shade >= 4 ? 1.0 : 0.75) * ray_amt : 0.0;
      if (flare > 0) {
        this._meter_sun(t);
        this.prog_comp.set('uDiskHeight', radius);
      }
      if (this.quality > 0 && this.shadows_on) {
        if (!this.aerial) this.aerial = new aerial_light.Aerial(ctx);
        beams = this.aerial.draw(this, sun);
      }
    } else if (ray_amt > 0 && shade >= 4) {
      const [r_tex, r_fb] = t.rays;
      r_fb.use();
      t.depth_tex.use(0);
      this.prog_rays.set('uDepth', 0);
      this.prog_rays.set('uSunUv', sun_uv);
      this.prog_rays.set('uAspect', tw / Math.max(th, 1));
      this.post_vao.rays.render(mgl.TRIANGLES, { vertices: 3 });
    }
    let src = scene, ssw = tw, ssh = th;
    (shade >= 1 ? t.bloom : []).forEach(([tex, fb, size], i) => {
      fb.use();
      src.use(0);
      this.prog_down.set('uSrc', 0);
      this.prog_down.set('uTexel', [1.0 / ssw, 1.0 / ssh]);
      this.prog_down.set('uThreshold', i === 0 ? 1.0 - 0.3 * night : -1.0);
      this.post_vao.down.render(mgl.TRIANGLES, { vertices: 3 });
      src = tex; [ssw, ssh] = size;
    });
    ctx.enable(mgl.BLEND);
    ctx.blend_func = [mgl.ONE, mgl.ONE];
    for (let i = shade >= 1 ? t.bloom.length - 1 : 0; i > 0; i--) {
      const [tex, , size] = t.bloom[i];
      t.bloom[i - 1][1].use();
      tex.use(0);
      this.prog_up.set('uSrc', 0);
      this.prog_up.set('uTexel', [1.0 / size[0], 1.0 / size[1]]);
      this.prog_up.set('uGain', 0.85);
      this.post_vao.up.render(mgl.TRIANGLES, { vertices: 3 });
    }
    ctx.disable(mgl.BLEND);
    ctx.blend_func = mgl.DEFAULT_BLENDING;
    out_fbo.use();
    ctx.viewport = [0, 0, w, h];
    scene.use(0);
    t.bloom[0][0].use(1);
    const pc = this.prog_comp;
    pc.set('uScene', 0);
    pc.set('uBloom', 1);
    pc.set('uBloomAmt', shade >= 1 ? 0.14 + 0.2 * night : 0.0);
    pc.set('uShade', shade);
    pc.set('uSapporo', !!(this.sapporo && shade >= 3));
    t.meter[0].use(5);
    pc.set('uMeter', 5);
    t.rays[0].use(3);
    pc.set('uRays', 3);
    pc.set('uRayAmt', (shade >= 4 && !this.sapporo) ? 0.75 * ray_amt : 0.0);
    pc.set('uBeams', !!beams);
    if (beams) pc.set('uBeamNF', [this.cam.near, this.cam.far]);
    pc.set('uFlare', flare);
    t.depth_tex.use(4);
    pc.set('uDepthF', 4);
    pc.set('uAspect', tw / Math.max(th, 1));
    pc.set('uSunUv', sun_uv);
    pc.set('uSunCol', tuple(sun.col));
    pc.set('uNight', night);
    t.ao[1][0].use(2);
    pc.set('uAO', 2);
    const ao_strength = (this.sapporo && shade >= 3) ? 0.37 - 0.13 * night : 0.85 - 0.3 * night;
    pc.set('uAOAmt', ao_on ? ao_strength : 0.0);
    this.post_vao.comp.render(mgl.TRIANGLES, { vertices: 3 });
    ctx.enable(mgl.DEPTH_TEST);
    if (this.sapporo && shade >= 3 && this.star_guide_enabled && this.make_star_labels && night > 0) {
      if (!this.guide) this.guide = new star_guide.Guide(ctx, this.atmosphere.star_directions, this.make_star_labels);
      this.guide.draw(this.cam, this.atmosphere, t.depth_tex, [w, h]);
    }
  }
}

// レイキャスト用: 三角形 2048 個ずつのまとまりと、その境界箱（Python の sort_cells の chunks と同じ）
function ray_chunks(pos, idx) {
  const n = idx.length / 3, out = [];
  for (let s = 0; s < n; s += 2048) {
    const e = Math.min(s + 2048, n);
    const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
    for (let t = s * 3; t < e * 3; t++) {
      const v = idx[t] * 3;
      for (let k = 0; k < 3; k++) { const x = pos[v + k]; if (x < mn[k]) mn[k] = x; if (x > mx[k]) mx[k] = x; }
    }
    out.push([s, e, mn, mx]);
  }
  return out;
}
