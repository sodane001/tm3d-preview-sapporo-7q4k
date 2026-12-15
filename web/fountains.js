// 噴水の近景（native/fountains.py の描画部分）。
// emitters() は prepare() で済んでいる（結果 = r.map.fountains: [[b NDArray(8), top NDArray(8), r, m, phase], …]）。
// particles() は numpy の乱数を使うので、export/bakes/water.py で噴水ごとに焼いたもの（fountains.particles.<i>）を読む。
import * as mgl from './mgl.js';
import * as np from './np.js';
import { bake } from './bake.js';
import { SHADERS } from './gen/shaders.js';

export const GRAVITY = 9.80665;
export const MAX_VISIBLE = 8;

export const STREAM_VS = SHADERS['fountains.STREAM_VS'];
export const STREAM_FS = SHADERS['fountains.STREAM_FS'];
export const VS = SHADERS['fountains.VS'];
export const FS = SHADERS['fountains.FS'];

const flatOf = a => (a && a.data !== undefined && a.shape !== undefined ? a.data : a);
const dist3 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const clip = (x, a, b) => Math.min(Math.max(x, a), b);

/** 初速と寿命（Python の particles(source, seed)）。乱数を使うので焼いた表を返す。
 *  i = 噴水の番号（seed = 30 + i）。→ NDArray (n, 10) f4 */
export function particles(i) {
  return bake.arr('fountains.particles.' + i);
}

export class Fountains {
  constructor(ctx, sources) {
    this.ctx = ctx;
    // b, top は NDArray でも配列でもよい（添字で読めるものにそろえる）
    this.sources = sources.map(([b, top, r, m, phase]) => [flatOf(b), flatOf(top), +r, +m, +phase]);
    this.prog = ctx.program({ vertex_shader: VS, fragment_shader: FS, name: 'fountains' });
    this.stream = ctx.program({ vertex_shader: STREAM_VS, fragment_shader: STREAM_FS, name: 'fountains.stream' });
    this.stream_vao = ctx.vertex_array(this.stream, []);
    this.items = [];
    this.sources.forEach((source, i) => {
      const data = particles(i);
      const buf = ctx.buffer(data.data);
      const vao = ctx.vertex_array(this.prog, [[buf, '3f 3f 4f /i', 'aPosition', 'aVelocity', 'aLife']]);
      this.items.push([buf, vao, data.shape[0]]);
    });
  }

  // rng: 描画範囲 [中心, 半径, …] または null → [[dist, i], …]（近い順に MAX_VISIBLE まで）
  visible(cam, rng) {
    const eye = cam.eye, vp = cam.vp;
    const visible = [];
    this.sources.forEach(([b, top, r], i) => {
      if (rng != null && dist3(b, rng[0]) > rng[1]) return;
      const dist = dist3(b, eye);
      if (dist > 176.) return;
      const q = np.matvec(vp, [b[0], b[1], b[2], 1]);
      const radius = r + 7.;
      if (q[3] < -radius || Math.abs(q[0]) - q[3] > radius * 4. || Math.abs(q[1]) - q[3] > radius * 4.) return;
      visible.push([dist, i]);
    });
    visible.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    return visible.slice(0, MAX_VISIBLE);
  }

  set_basins(prog, cam, rng) {
    const data = new Float32Array(MAX_VISIBLE * 4);
    const visible = this.visible(cam, rng);
    visible.forEach(([, i], k) => {
      const b = this.sources[i][0];
      data.set([b[0], b[1], b[2], b[6]], k * 4);
    });
    prog.write('uBasins', data);
    prog.set('uBasinCount', visible.length);
  }

  // sun: {night, col, amb, dir}、size: [w, h]、atmosphere: atmosphere.bind(prog) を持つもの、clip: 面 [a,b,c,d] または null
  render(cam, sun, time, size, scale, quality, rng, atmosphere, clip_plane = null) {
    const visible = this.visible(cam, rng);
    if (!visible.length) return;
    const ctx = this.ctx, p = this.prog;
    const vp = np.glmat(cam.vp);
    const plane = clip_plane != null ? [...clip_plane] : [0, 0, 0, 0];
    p.write('uVP', vp);
    p.set('uTime', time);
    p.set('uNight', +sun.night);
    p.set('uSize', [size[0], size[1]]);
    p.set('uPx', size[1] * scale);
    p.set('uPlane', plane);
    p.set('uSunCol', [...sun.col]);
    p.set('uSky', [...sun.amb]);
    p.set('uSunDir', [...sun.dir]);
    ctx.enable(mgl.BLEND);
    ctx.blend_func = mgl.DEFAULT_BLENDING;
    const core = this.stream;
    atmosphere.bind(core);
    core.write('uVP', vp);
    core.set('uEye', [...cam.eye]);
    core.set('uSunDir', [...sun.dir]);
    core.set('uSunCol', [...sun.col]);
    core.set('uNight', +sun.night);
    core.set('uTime', time);
    core.set('uPlane', plane);
    for (const [dist, i] of visible) {
      const [b, top, r, m, phase] = this.sources[i];
      const fade = clip((162. - dist) / 26., 0., 1.);
      core.set('uIntensity', fade);
      core.set('uCenter', [b[0], b[1], b[2], r]);
      core.set('uHeight', [top[1], b[3], b[5], phase]);
      core.set('uCount', m);
      core.set('uCurtain', false);
      this.stream_vao.render(mgl.TRIANGLES, { vertices: 6 * 6 * 36, instances: m });
      if (top[1] > b[1] + .2) {
        core.set('uCurtain', true);
        this.stream_vao.render(mgl.TRIANGLES, { vertices: 6 * 96 * 12 });
      }
      const [, vao, count] = this.items[i];
      const density = (quality >= 2 ? 1. : .65) * clip(1.50 - dist / 72., .29, 1.);
      p.set('uStrength', fade / Math.sqrt(density));
      vao.render(mgl.TRIANGLES, { vertices: 6, instances: Math.trunc(count * density) });
    }
    ctx.disable(mgl.BLEND);
  }

  release() {
    for (const [buf, vao] of this.items) {
      vao.release();
      buf.release();
    }
    this.prog.release();
    this.stream_vao.release();
    this.stream.release();
  }
}
