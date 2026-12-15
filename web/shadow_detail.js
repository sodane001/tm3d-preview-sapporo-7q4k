// 札幌の近景用シャドウマップ（native/shadow_detail.py の移植）。建物・幹の静的な深度を残して揺れる葉だけを更新する。
import * as mgl from './mgl.js';
import * as np from './np.js';
import * as seasons from './seasons.js';

// numpy の round（偶数への丸め）
function rint(x) {
  const r = Math.round(x);
  return (Math.abs(x % 1) === .5 && r % 2 !== 0) ? r - 1 : r;
}

// 注視点を動かしたときに影が泳がないよう、世界原点を深度画像の格子にそろえる。
// vp: 行優先 16 要素 → 新しい Float64Array(16)
export function snapped(vp, size) {
  vp = Float64Array.from(vp);
  const k = size * .5;
  vp[3] = rint(vp[3] * k) / k;
  vp[7] = rint(vp[7] * k) / k;
  return vp;
}

// 光源の正射影の箱と交わる描画区画。遠くのビルが落とす影も含める。
// cells.center / cells.extent: 行優先 (n, 3)。戻り値: Uint8Array(n)（1 = 交わる）。cells が null なら null
export function visible_cells(cells, vp) {
  if (cells == null) return null;
  const c = cells.center, e = cells.extent;
  const n = c.length / 3;
  const out = new Uint8Array(n);
  const a0 = vp[0], a1 = vp[1], a2 = vp[2], t0 = vp[3];
  const b0 = vp[4], b1 = vp[5], b2 = vp[6], t1 = vp[7];
  const A0 = Math.abs(a0), A1 = Math.abs(a1), A2 = Math.abs(a2), B0 = Math.abs(b0), B1 = Math.abs(b1), B2 = Math.abs(b2);
  for (let i = 0; i < n; i++) {
    const x = c[i * 3], y = c[i * 3 + 1], z = c[i * 3 + 2];
    const ex = e[i * 3], ey = e[i * 3 + 1], ez = e[i * 3 + 2];
    // 太陽の視線に垂直な二方向。奥行きは GPU で切り取る。
    const p0 = x * a0 + y * a1 + z * a2 + t0, p1 = x * b0 + y * b1 + z * b2 + t1;
    const r0 = ex * A0 + ey * A1 + ez * A2, r1 = ex * B0 + ey * B1 + ez * B2;
    out[i] = (Math.abs(p0) <= 1.0001 + r0 && Math.abs(p1) <= 1.0001 + r1) ? 1 : 0;
  }
  return out;
}

export class Detail {
  constructor(ctx, level) {
    this.level = level;
    const limit = ctx.info?.GL_MAX_TEXTURE_SIZE ?? 4096;
    let size = Math.min(limit, [768, 1536, 3072, 3584, 4096][level]);
    this.resources = [];
    // copy_framebuffer は深度だけの FBO ではコピーしないので、R8 を 1 枚ずつ添える。
    for (;;) {
      try {
        [this.static, this.shadow] = [this._target(ctx, size), this._target(ctx, size)];
        break;
      } catch (e) {
        this.release();
        if (size <= 768) throw e;
        size = Math.floor(size / 2);
      }
    }
    this.size = size;
    this.tex = this.shadow.depthAttachment;
    // Python は compare_func="?"。ここでは比較なしで生の深度を読む（uBlockers は sampler2D）
    this.raw = ctx.sampler({ texture: this.tex, filter: [mgl.NEAREST, mgl.NEAREST], compare_func: '',
      repeat_x: false, repeat_y: false });
    this.resources.push(this.raw);
    this.center = [0., 0., 0.];
    this.radius = 0.;
    this.fade = 0.;
    this.vp = np.eye4();
    this.span = 1.;
    this.last = null;
    this.winter = null;
  }

  _target(ctx, size) {
    const depth = ctx.depth_texture([size, size]);
    this.resources.push(depth);
    depth.compare_func = '<=';
    depth.repeat_x = false;
    depth.repeat_y = false;
    depth.filter = [mgl.LINEAR, mgl.LINEAR];
    const aux = ctx.renderbuffer([size, size], 1);
    this.resources.push(aux);
    const fbo = ctx.framebuffer([aux], depth);
    this.resources.push(fbo);
    return fbo;
  }

  release() {
    for (const obj of this.resources.slice().reverse()) obj.release();
    this.resources.length = 0;
  }

  // → [中心 [x,y,z], 半径, 遠景との混合]
  static focus(r, cam) {
    const eye = cam.eye;
    if (r.mode === 'walk') {
      const yaw = r.walk.yaw;
      return [[eye[0] - 20. * Math.sin(yaw), eye[1] - 0., eye[2] - 20. * Math.cos(yaw)], 48., 1.];
    }
    const target = r.orbit.target;
    const d = +r.orbit.dist;
    return [[0, 1, 2].map(i => target[i] * .82 + eye[i] * .18), Math.min(Math.max(44., d * .86), 125.),
      Math.min(1., Math.max(0., (300. - d) / 92.))];
  }

  changed(c, radius) {
    return (this.last == null || np.dist(this.center, c) > radius * .18
      || Math.abs(this.radius - radius) > radius * .18);
  }

  animate(r, eye, tick, force = false) {
    const foliage = (r.layer_visible?.[5] ?? true) ? r.foliage : null;
    const winter = seasons.calendar(r)[2];
    if (!force && this.last != null && winter === this.winter) {
      if (!foliage || !r.sway || Math.abs(tick - this.last) < 1. / [8., 12., 18., 24., 36.][this.level]) return;
    }
    const ctx = r.ctx;
    this.last = tick;
    this.winter = winter;
    ctx.copy_framebuffer(this.shadow, this.static);
    if (foliage != null) {
      this.shadow.use();
      ctx.enable(mgl.DEPTH_TEST);
      ctx.disable(mgl.BLEND | mgl.CULL_FACE);
      foliage.cast(r, this.vp, eye, tick, winter, force);
    }
  }
}

export function bind(near, p, on) {
  if (near != null && on && near.fade > 0.) {
    near.tex.use(8);
    if (p.has('uBlockers')) {
      near.raw.use(14);
      p.set('uBlockers', 14);
    }
    p.set('uNearMap', 8);
    p.write('uNearVP', np.glmat(near.vp));
    p.set('uNearInfo', [near.radius * 2. / near.size, near.span, near.fade, +near.level]);
  } else {
    // sampler2DShadow は同じ型の遠景用テクスチャだけを共有する。
    p.set('uNearMap', 1);
    if (p.has('uBlockers')) p.set('uBlockers', 2);
    p.set('uNearInfo', [1., 1., 0., 0.]);
  }
}

// シェーダーの部品（Python と同じ文字列。主画面のシェーダーには書き出し時に組み込み済み）
export const NEAR = "\nuniform sampler2DShadow uNearMap;\nuniform sampler2D uBlockers;\nuniform mat4 uNearVP;\n// 1 画素の実寸、深度の幅、遠景との混合、品質\nuniform vec4 uNearInfo;\n\nvec2 diskTurn(vec2 d) { return mat2(-.737369,.675490,-.675490,-.737369)*d; }\n\n// 遮る物との距離から太陽の半影の幅を求める。葉の上では短いフィルタだけを使う。\nfloat visibility(vec3 pos, vec3 n, float farLight, bool fine) {\n    if (uNearInfo.z <= 0.) return farLight;\n    float stepM = uNearInfo.x;\n    float depthM = uNearInfo.y;\n    vec3 q = (uNearVP*vec4(pos+n*stepM*.53,1.)).xyz * .5 + .5;\n    vec2 boundary = min(q.xy,1.-q.xy);\n    float use = smoothstep(.005,.115,min(boundary.x,boundary.y))*uNearInfo.z;\n    if (use <= .0 || q.z < 0. || q.z > 1.) return farLight;\n    vec2 texel = 1./vec2(textureSize(uNearMap,0));\n    float z = q.z - (stepM*.43+.002)/depthM;\n    vec2 slope = mat3(uNearVP)[0].xy*n.x + mat3(uNearVP)[1].xy*n.y + mat3(uNearVP)[2].xy*n.z;\n    slope *= .5*stepM/texel / max(.14,abs(dot(n,uSunDir)));\n    // サンプル位置での受け側の平面の高さも補正。斜光のときの縞模様を防ぐ。\n    float radius = .93;\n    if (fine && uNearInfo.w > .5) {\n        float blocker = .0, mass = .0;\n        vec2 dir = vec2(.537,.147);\n        for (int i=0; i<6; ++i) {\n            vec2 tap = dir*min(12.,.32/stepM);\n            float raw = textureLod(uBlockers,q.xy+tap*texel,.0).r;\n            float gap = (z-raw)*depthM + min(.0,dot(tap,slope));\n            if (gap > .09) {\n                blocker += gap;\n                mass += 1.;\n            }\n            dir = diskTurn(dir)*1.11;\n        }\n        radius = clamp(.83 + blocker/max(1.,mass)*.00465/stepM, .83, 10.);\n    }\n    vec2 spin = vec2(.962,.273);\n    float total = texture(uNearMap,vec3(q.xy,z));\n    int count = fine ? (uNearInfo.w > 2.5 ? 16 : uNearInfo.w > 1.5 ? 10 : 5) : 4;\n    for (int i=0; i<count; i++) {\n        vec2 tap = spin * radius * sqrt((float(i)+.66)/float(count));\n        total += texture(uNearMap,vec3(q.xy+tap*texel,z+min(.0,dot(tap,slope))/depthM));\n        spin = diskTurn(spin);\n    }\n    return mix(farLight,total/(1.+float(count)),use);\n}\n";
