// horizon.py の移植。札幌市街の先を囲む遠景（山の稜線と遠くの建物を天空図に投影する）。
// 標高（sapporo_hills.npz）と遠景の建物（sapporo_skyline.npz）は bake の 'horizon.*' から読む。
import * as mgl from './mgl.js';
import { bake } from './bake.js';
import { SHADERS } from './gen/shaders.js';

export const PROFILE_VS = SHADERS['horizon.PROFILE_VS'];
export const PROFILE_FS = SHADERS['horizon.PROFILE_FS'];
export const BLOCK_VS = SHADERS['horizon.BLOCK_VS'];
export const BLOCK_FS = SHADERS['horizon.BLOCK_FS'];

const SHARED = ['program', 'vao', 'town', 'blocks', 'density', 'count', 'dem', 'alt', 'offset'];

function _origin(o) {
  if (o == null) return null;
  return Array.from(o.data ?? o, Number);
}

export class Hills {
  // origin: 地図の原点 [緯度, 経度, 標高]（r.map.origin）。shared: 全天用の Hills（望遠用はプログラムなどを共用）
  constructor(ctx, origin = null, shared = null) {
    this.ctx = ctx;
    this.eye = null;
    this.fbo = this.profile = this.depth = null;
    this.area = null;
    this.cutoff = .0;
    this.shared = shared;
    if (shared) {
      // 望遠用に領域と深度を分ける。固定の地形・建物とプログラムは全天用を共用。
      for (const name of SHARED) this[name] = shared[name];
      return;
    }
    origin = _origin(origin);
    this.program = ctx.program({ vertex_shader: PROFILE_VS, fragment_shader: PROFILE_FS, name: 'horizon.profile' });
    this.vao = ctx.vertex_array(this.program, []);
    this.town = ctx.program({ vertex_shader: BLOCK_VS, fragment_shader: BLOCK_FS, name: 'horizon.town' });
    this.dem = [];
    const [lat, lon, height] = bake.json('horizon.origin');
    this.alt = .001 * (origin == null ? height : origin[2]);
    this.offset = [0, 0, 0];
    if (origin != null) {
      this.offset[0] = 81.33 * (origin[1] - lon);
      this.offset[2] = 111.32 * (lat - origin[0]);
    }
    for (const tag of ['near', 'far']) {
      const grid = bake.arr('horizon.' + tag);           // float16 (h, w) = data * 0.5
      const tex = ctx.texture([grid.shape[1], grid.shape[0]], 1, grid.data, { dtype: 'f2' });
      tex.repeat_x = tex.repeat_y = false;
      tex.filter = [mgl.LINEAR, mgl.LINEAR];
      this.dem.push(tex);
    }
    // records = blocks / scale（int16 / float32 → float32）, angle → cos, sin
    const blocks = bake.arr('horizon.blocks'), scale = bake.json('horizon.scale').map(Math.fround);
    const n = blocks.shape[0], src = blocks.data;
    this.count = n;
    const parameters = new Float32Array(n * 8);
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < 6; c++) parameters[i * 8 + c] = src[i * 7 + c] / scale[c];
      const angle = Math.fround(src[i * 7 + 6] / scale[6]);
      parameters[i * 8 + 6] = Math.cos(angle);
      parameters[i * 8 + 7] = Math.sin(angle);
    }
    this.geometry = ctx.buffer(parameters);
    this.blocks = ctx.vertex_array(this.town, [[this.geometry, '4f 4f /i', 'aBlock', 'aSides']]);
    const urban = bake.arr('horizon.density');
    this.density = ctx.texture([urban.shape[1], urban.shape[0]], 1, urban.data);
    this.density.repeat_x = this.density.repeat_y = false;
  }

  release() {
    let objects = [this.fbo, this.profile, this.depth];
    if (!this.shared) objects = objects.concat(this.dem, [this.vao, this.program, this.blocks, this.geometry, this.town, this.density]);
    for (const item of objects) if (item != null) item.release();
  }

  // 地形のプログラムのコンパイルが終わっているか（WebGL では裏でコンパイルする）
  ready() { return this.program.ready() && this.town.ready(); }

  _terrain(p) {
    ['uHillsNear', 'uHillsFar'].forEach((key, i) => {
      p.set(key, 2 + i);
      this.dem[i].use(2 + i);
    });
    p.set('uReliefEye', this.eye);
    p.set('uCoverage', this.area);
  }

  bind(p) {
    this._terrain(p);
    this.profile.use(4);
    p.set('uRelief', 4);
    this.density.use(6);
    p.set('uDistrict', 6);
    p.set('uTown', this.cutoff);
  }

  // res: [w, h], pos: 視点 [x, y, z]（m）, area: 天空図の範囲, cutoff: 地図の描く距離（0 = 建物なし）
  update(res, pos, area = [0., 0., 1., .5], cutoff = .0) {
    if (this.profile == null || res[0] !== this.profile.size[0] || res[1] !== this.profile.size[1]) {
      if (this.fbo != null) {
        this.fbo.release();
        this.profile.release();
        this.depth.release();
      }
      this.profile = this.ctx.texture(res, 4, null, { dtype: 'f2' });
      this.depth = this.ctx.depth_renderbuffer(res);
      this.profile.repeat_x = area[2] === 1.;
      this.profile.repeat_y = false;
      this.profile.filter = [mgl.NEAREST, mgl.NEAREST];
      this.fbo = this.ctx.framebuffer([this.profile], this.depth);
      this.eye = null;
    }
    const eye = [0, 1, 2].map(i => pos[i] * .001 + this.offset[i]);
    const same = this.area != null && area.every((v, i) => v === this.area[i]);
    if (this.eye != null && same && this.cutoff === cutoff
        && Math.max(Math.abs(eye[0] - this.eye[0]), Math.abs((eye[1] - this.eye[1]) * 6.), Math.abs(eye[2] - this.eye[2]))
          < Math.min(.014, .046 * area[2])) return;
    // コンパイルが終わるまでは描かずに、次のフレームでやり直す（eye を覚えない）
    const ready = this.ready();
    if (ready) { this.eye = eye; this.area = [...area]; this.cutoff = cutoff; }
    this.fbo.use();
    this.ctx.viewport = [0, 0, res[0], res[1]];
    this.fbo.clear(0, 0, 0, 0, { depth: 1. });
    if (!ready) return;
    if (Math.max(Math.abs(eye[0]), Math.abs(eye[2])) >= 5. || eye[1] > 3.52 || area[1] >= .5) return;
    let p = this.program;
    this._terrain(p);
    p.set('uOriginHeight', this.alt);
    p.set('uStart', cutoff ? cutoff * .88 : 39.);
    let rings = Math.min(464, Math.max(224, Math.floor(res[0] / 5)));
    if (area[2] < .42) rings = Math.max(rings, 680);
    p.set('uCols', res[0]);
    p.set('uRings', rings);
    this.ctx.enable(mgl.DEPTH_TEST);
    this.vao.render(mgl.TRIANGLE_STRIP, { vertices: (res[0] + 1) * 2, instances: rings + 1 });
    if (cutoff && area[1] < .39) {
      p = this.town;
      this._terrain(p);
      p.set('uOriginHeight', this.alt);
      p.set('uStart', cutoff);
      this.blocks.render(mgl.TRIANGLE_STRIP, { vertices: 4, instances: this.count });
    }
    this.ctx.disable(mgl.DEPTH_TEST);
  }
}
