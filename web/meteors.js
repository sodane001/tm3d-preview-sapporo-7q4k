// meteors.py の移植。札幌の空の流星群（放射点と地心速度は IMO 2026 の極大時。発光位置などは演出）。
// 流星の表（numpy の乱数で作る）は bake の 'meteors.events' から読む。
import * as mgl from './mgl.js';
import * as np from './np.js';
import { bake } from './bake.js';
import { SHADERS } from './gen/shaders.js';

// 赤経、赤緯（度）、速さ（km/s）
export const SHOWERS = { perseid: [48., 58., 59.], geminid: [112., 33., 35.] };
export const PERIOD = 149.;
export const RADIUS = 6371.;
const RAD = Math.PI / 180.;
const pymod = (a, b) => { const r = a % b; return (r !== 0 && (r < 0) !== (b < 0)) ? r + b : r; };

// 恒星と同じ座標変換（rotation: 行優先 3×3）。飛行方向は放射点の反対向き。
export function velocity(name, rotation) {
  const [ra, dec, speed] = SHOWERS[name];
  const a = ra * RAD, d = dec * RAD;
  const s = [Math.cos(d) * Math.cos(a), Math.cos(d) * Math.sin(a), Math.sin(d)];
  const out = [0, 0, 0];
  for (let i = 0; i < 3; i++) out[i] = -speed * (rotation[i * 3] * s[0] + rotation[i * 3 + 1] * s[1] + rotation[i * 3 + 2] * s[2]);
  return out;
}

let _events = null;
// NDArray (301, 7) float32
export function events() {
  if (!_events) _events = bake.arr('meteors.events');
  return _events;
}

export const VERTEX = SHADERS['meteors.VERTEX'];
export const FRAGMENT = SHADERS['meteors.FRAGMENT'];

export class Shower {
  constructor(ctx) {
    this.program = ctx.program({ vertex_shader: VERTEX, fragment_shader: FRAGMENT, name: 'meteors' });
    const ev = events();
    this.count = ev.shape[0];
    this.buffer = ctx.buffer(ev.data);
    this.vao = ctx.vertex_array(this.program, [[this.buffer, '3f 4f /i', 'aPos', 'aFlight']]);
  }

  // sky: Atmosphere
  draw(sky, cam, h, strength) {
    const sun = sky.sun;
    const v = velocity(sky.effect, sun.stars);
    if (v[1] >= .0) return;
    const dark = Math.min(1., Math.max(.0, (-sun.sun[1] - .032) * 9.));
    if (!dark) return;
    const p = this.program;
    sky.bind(p);
    p.set('uVelocity', v);
    p.set('uTime', pymod(sky.tick, PERIOD));
    p.set('uScale', Math.min(4.2, Math.max(.968, (h / 726.) ** .86)));
    p.set('uSize', sky.ctx.viewport.slice(2));
    p.set('uStrength', strength * dark * Math.min(1., -v[1] * .25));
    const axes = np.take(cam.vp, [0, 1, 3], [0, 1, 2]);
    p.set('uProject', np.glmat(axes, 3, 3));
    p.set('uInverse', np.glmat(np.inv3(axes), 3, 3));
    this.vao.render(mgl.TRIANGLE_STRIP, { vertices: 4, instances: this.count });
  }

  release() {
    this.vao.release();
    this.buffer.release();
    this.program.release();
  }
}
