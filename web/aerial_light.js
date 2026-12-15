// 札幌の空気中の散乱光（native/aerial_light.py の移植）。平行光と近くの灯具の影を半解像度で積分する。
import * as mgl from './mgl.js';
import * as np from './np.js';
import { SHADERS } from './gen/shaders.js';

export class Aerial {
  constructor(ctx) {
    this.p = ctx.program({ vertex_shader: SHADERS['shaders.postVS'], fragment_shader: SHADERS['aerial_light.BEAMS'],
      name: 'aerial_light' });
    this.vao = ctx.vertex_array(this.p, []);
    this.lamps = new Float32Array(16 * 12);
  }

  release() {
    this.vao.release();
    this.p.release();
  }

  // 解決済みの深度まで。半分の解像度で描き、合成時に奥行きも参照して縁を保つ。描いたら true
  draw(r, sun) {
    const p = this.p;
    const shade = r.shader;
    const eye = r.cam.eye;
    const wx = r.wx;
    const night = +r.night_t;
    const occ = wx.oc;
    let scatter = .00331 * (1. - occ) ** 1.4 * Math.max(0., Math.min(1., (.06 + +sun.dir[1]) * 9.));
    scatter *= Math.min(1., Math.max(0., (328. - +eye[1]) / 166.));
    scatter *= (1. - .61 * night);
    if (scatter < .00008 || Math.max(...sun.col) < .012) scatter = 0.;
    const lamps = r.lights;
    let count = 0;
    if (night > 0. && (r.layer_visible?.[11] ?? true) && lamps != null && lamps.fbo != null) {
      const ids = Array.from(lamps.shadows).filter(i => i >= 0);
      count = ids.length;
      ids.forEach((id, k) => this.lamps.set(lamps.points.subarray(id * 12, id * 12 + 12), k * 12));
    }
    if (scatter === 0. && count === 0) return false;

    p.set('uDepth', 0);
    p.set('uShadow', 1);
    p.set('uNear', 2);
    p.set('uLights', 3);
    r.targets.rays[1].use();
    r.targets.depth_tex.use(0);
    r.shadow_tex.use(1);
    r.atmosphere.bind(p);
    p.write('uShadowVP', np.glmat(r.light_vp));
    const near = r.detail_shadow;
    p.set('uNearFade', near != null ? near.fade : 0.);
    if (near != null) {
      p.write('uNearVP', np.glmat(near.vp));
      near.tex.use(2);
    }
    p.set('uCount', count);
    if (count) {
      lamps.depth.use(3);
      p.write('uLampVP', lamps.vp);
      p.write('uLamp', this.lamps);
    }
    const inv = np.inv3(np.take(r.cam.vp, [0, 1, 3], [0, 1, 2]));
    p.write('uViewRay', np.glmat(inv, 3, 3));
    p.set('uCam', [...eye]);
    p.set('uNF', [r.cam.near, r.cam.far]);
    p.set('uKey', [...sun.dir]);
    p.set('uKeyCol', [...sun.col]);
    p.set('uLocal', night * (.00123 + .00431 * wx.rain + .00504 * wx.fall));
    p.set('uScatter', scatter * (shade === 4 ? 1. : .86));
    p.set('uSteps', [14, 18, 26, 32, 39][r.quality] + (shade === 4 ? 12 : 0));
    this.vao.render(mgl.TRIANGLES, { vertices: 3 });
    return true;
  }
}
