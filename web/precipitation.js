// 札幌の雨と雪（native/precipitation.py の移植）。真上から見た地図の表面で粒を止め、雨の着地点から水滴を跳ね返す。
import * as mgl from './mgl.js';
import * as np from './np.js';
import { SHADERS } from './gen/shaders.js';
import * as night_lights from './night_lights.js';

// Python の round()（偶数への丸め）
export function _round(x) {
  const r = Math.round(x);
  return (Math.abs(x % 1) === .5 && r % 2 !== 0) ? r - 1 : r;
}

export function active(wx) {
  return Math.max(wx.wet, wx.rain, wx.fall, wx.cover) > .01;
}

export function bind(r, p, on) {
  p.set('uShelter', 3);
  const sky = r.precipitation;
  if (on && r.quality > 0 && sky != null && active(r.wx)) {
    sky.depth.use(3);
    p.set('uRoof', sky.coords);
  } else {
    p.set('uRoof', [0., 0., 0., 0.]);
  }
}

// 深度画像の原点と写す行列（Weather.update と同じ計算。テスト用に分けてある）
export function _roof(eye) {
  const [x, y, z] = [12., 128., 12.].map((d, i) => _round(eye[i] / d) * d);
  const vp = new Float64Array([1., 0., 0., -x, 0., 0., 1., -z, 0., -1., 0., y, 0., 0., 0., 1.]);
  for (let c = 0; c < 4; c++) { vp[c] /= 48.; vp[4 + c] /= 48.; vp[8 + c] /= 384.; }
  return { x, y, z, vp };
}

export class Weather {
  constructor(ctx) {
    this.coords = this.key = null;
    this.depth = ctx.depth_texture([1024, 1024]);
    this.depth.compare_func = '';
    this.depth.repeat_x = false;
    this.depth.repeat_y = false;
    this.depth.filter = [mgl.NEAREST, mgl.NEAREST];
    this.fbo = ctx.framebuffer([], this.depth);
    this.p = ctx.program({ vertex_shader: SHADERS['precipitation._VERTEX'], fragment_shader: SHADERS['precipitation._FRAGMENT'],
      name: 'precipitation' });
    this.vao = ctx.vertex_array(this.p, []);
  }

  release() {
    for (const item of [this.vao, this.p, this.fbo, this.depth]) item.release();
  }

  update(r, eye) {
    // 深度 1 画素 = 9.375 cm。原点を 128 画素刻みで移し、歩いても格子が揺れないようにする。
    const { x, y, z, vp } = _roof(eye);
    const key = JSON.stringify([x, y, z, Object.entries(r.layer_visible), r.quality]);
    if (this.key === key) return;
    this.coords = [x, y, z, 1. / 96.];
    // Python: r._draw_shadow(vp, self.fbo, 0, True, roof=True) → 5 番目の引数が roof
    r._draw_shadow(vp, this.fbo, 0, true, true);
    this.key = key;
  }

  draw(r, cam, right, up, height, kind, amt, col) {
    const p = this.p;
    bind(r, p, true);
    night_lights.bind(r, p, true);
    p.write('uVP', np.glmat(cam.vp));
    p.set('uCam', [...cam.eye]);
    p.set('uRight', [...right]);
    p.set('uUp', [...up]);
    p.set('uTime', r.tick);
    p.set('uNight', r.night_t);
    p.set('uTint', [...col]);
    p.set('uAmount', +amt);
    p.set('uPixel', 2 * Math.tan(r.fov / 2) / Math.max(height, 1));
    p.set('uPass', Math.trunc(kind));
    const count = kind > .5 ? 62000 : 41000;
    this.vao.render(mgl.TRIANGLES, { vertices: Math.trunc(count * r.q.precip) * 6 });
    if (kind < .5) {
      [65, 105].forEach((width, k) => {
        p.set('uWidth', width);
        p.set('uPass', 2 + k);
        this.vao.render(mgl.TRIANGLES, { vertices: width * width * 6 });
        p.set('uPass', 4 + k);
        this.vao.render(mgl.TRIANGLES, { vertices: width * width * 3 * 6 });
      });
    }
  }
}

// シェーダーの部品（Python と同じ文字列。主画面のシェーダーには書き出し時に組み込み済み）
export const SHELTER = "\nuniform sampler2D uShelter;\nuniform vec4 uRoof;\nfloat roofY(vec2 xz) {\n    vec2 uv = (xz-uRoof.xz)*uRoof.w+.5;\n    float z = textureLod(uShelter,uv,0.).r;\n    return uRoof.y+(.5-z)*768.;\n}\nfloat outsideRoof(vec3 p, vec3 n) {\n    if (uRoof.w==.0) return 1.;\n    float k = 1.-smoothstep(.30,.46,length(p.xz-uRoof.xz)*uRoof.w);\n    if (k <= .0) return 1.;\n    vec2 q=p.xz+n.xz*.167;\n    float sheltered = smoothstep(.09,.29,roofY(q)-p.y);\n    if (sheltered>.0) {\n        vec2 delta=vec2(.091,.062);\n        float a = roofY(q+delta);\n        float b = roofY(q-delta);\n        float c = roofY(q+vec2(-delta.y,delta.x));\n        float d = roofY(q+vec2(delta.y,-delta.x));\n        sheltered *= .35+.1625*dot(smoothstep(vec4(.09),vec4(.29),vec4(a,b,c,d)-p.y),vec4(1.));\n    }\n    return 1.-k*sheltered;\n}\n";
export const DROPS = "\nfloat wHash(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }\nfloat rainFreq(int k) { return k==0 ? 2.17 : 3.64; }\nfloat rainPhase(vec2 cell, float tick, out float rate) {\n    float h=wHash(cell+.37);\n    rate=.91+.53*h;\n    return tick*rate+h*7.;\n}\nvec2 rainImpact(vec2 cell, float index) {\n    vec2 id=cell+mod(index,41.)*vec2(5.,9.);\n    return .324+.352*vec2(wHash(id+1.1),wHash(id+2.3));\n}\n";
