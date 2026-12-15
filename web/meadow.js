// 札幌の近くの芝、汀のスゲ・小石（native/meadow.py）。
//
// WebGL2 には geometry shader がないので、アプリ版の 1 回の描画（点 → _VS → _GS → _FS）を 2 段に分ける。
//   1. 点ごとの処理: _VS をそのまま使い（main の名前だけ変える）、各点の root・variation を
//      浮動小数点のテクスチャ 2 枚（_POINT_FS）の 1 画素ずつに書く。gl_VertexID・gl_InstanceID・属性は元と同じ。
//   2. 形を作る処理: 点 1 つを 1 インスタンスにして、_GS が出す三角形の帯を三角形の列に開いて描く（_BLADE_VS）。
//      頂点の番号から「何本目の帯の何番目の頂点か」を求め、_GS と同じ式でその頂点だけを計算する。
//      _GS が出さない帯の頂点は 3 つとも同じ位置（画面外）に置き、何も描かれないようにする。
//   _FS はそのまま使う。
import * as mgl from './mgl.js';
import { SHADERS } from './gen/shaders.js';
import * as np from './np.js';
import * as shadow_detail from './shadow_detail.js';
import * as seasons from './seasons.js';

export const _MAP_VS = SHADERS['meadow._MAP_VS'];
export const _MAP_FS = SHADERS['meadow._MAP_FS'];
export const _VS = SHADERS['meadow._VS'];
export const _GS = SHADERS['meadow._GS'];
export const _FS = SHADERS['meadow._FS'];

// mgl.js の Program は「in vec4 a, b;」のように 1 行に並べた属性を 1 つ目しか拾わない（属性の場所が決まらない）。
// 頂点シェーダーの入力を 1 行ずつに分けてから渡す（宣言の順は変えない）。
export function split_inputs(src) {
  return src.replace(/^([ \t]*)in[ \t]+(\w+)[ \t]+(\w+(?:[ \t]*,[ \t]*\w+)+)[ \t]*;/gm,
    (_, sp, type, names) => names.split(',').map(n => `${sp}in ${type} ${n.trim()};`).join('\n'));
}

// ---------------------------------------------------------------- 1. 点ごとの処理（_VS から作る）
function replaceOnce(src, re, to, what) {
  if (!re.test(src)) throw new Error('meadow: _VS の形が変わった（' + what + '）');
  return src.replace(re, to);
}

export function point_shader(vs) {
  let s = vs;
  s = replaceOnce(s, /\bout\s+vec4\s+root\s*,\s*variation\s*;/, 'flat out vec4 root, variation;', 'out');
  // patch は GLSL ES 3.00 の予約語
  s = s.replace(/\bpatch\s*\(/g, 'patchNoise(');
  s = replaceOnce(s, /\bvoid\s+main\s*\(\s*\)/, 'void meadowPoint()', 'main');
  return s + `
uniform int uPerTree;   // 落ち葉: 1 本の木あたりの点の数（芝は 0）
uniform ivec2 uOut;     // 書き込むテクスチャの大きさ
void main() {
    meadowPoint();
    int id = gl_InstanceID*uPerTree + gl_VertexID;
    vec2 px = (vec2(float(id % uOut.x), float(id / uOut.x)) + .5) / vec2(uOut);
    gl_Position = vec4(px*2.-1., 0., 1.);
    gl_PointSize = 1.;
}
`;
}

export const _POINT_VS = split_inputs(point_shader(_VS));
export const _POINT_FS = `#version 330 core
flat in vec4 root, variation;
layout(location=0) out vec4 outRoot;
layout(location=1) out vec4 outVariation;
void main() {
    outRoot = root;
    outVariation = variation;
}
`;

// ---------------------------------------------------------------- 2. 形を作る処理（_GS を頂点ごとに開いたもの）
// 1 インスタンスの頂点数: 小石 = 16 頂点の帯 3 本 = 三角形 42 個（126 頂点）。草 = 5 頂点の帯 9 本 + 穂 4 頂点 = 87 頂点。
// 落ち葉・花弁 = 12 頂点の帯 2 本 = 60 頂点。
export const VERTICES = 126, LITTER_VERTICES = 60;

export const _BLADE_VS = `#version 330 core
uniform mat4 uVP;
uniform float uClock, uWind, uSnow, uDry;
uniform vec3 uGrid;
uniform sampler2D uRoot, uVariation;
uniform int uOutW;
out vec3 vPos, vNormal, vColor;
out vec2 vSurface;
vec4 root0, variation0;   // _GS の root[0], variation[0]
float random(float p) {
    p = fract(p*.1031);
    p *= p+33.33;
    return fract(p*(p+p));
}
void vertex(vec3 p, vec3 n, vec3 color) {
    vPos=p;
    vNormal=n;
    vColor=color;
    vSurface=vec2(root0.w,variation0.w);
    gl_Position=uVP*vec4(p,1.);
}
// 三角形の列の k 番目の頂点 → 帯の何番目の頂点か（GL の triangle_strip と同じ向き）
int stripVertex(int k) {
    int t = k/3, c = k%3;
    if (t%2 == 1 && c < 2) return t + 1 - c;
    return t + c;
}
// 小石: 帯 r（0〜2）の s 番目の頂点
void stone(vec3 p, float h, float seed, float dry, int r, int s) {
    vec3 tint=mix(vec3(.232,.208,.182),vec3(.50,.49,.446),seed);
    tint=mix(tint,tint*vec3(.73,.79,.63),smoothstep(.64,.98,dry));
    float scatter=6.28*random(seed*77.33);
    vec3 size=vec3(h,h*(.42+.40*random(51.*seed)),h*(.52+.67*random(91.*seed)));
    float cs=cos(scatter), ss=sin(scatter);
    mat2 turn=mat2(cs,ss,-ss,cs);
    int i = s/2, j = s%2;
    float a = scatter + .8975979*float(i%7);
    float d = .764+.47*random(a*11.17);
    vec3 axis = vec3(sin(a),.0,cos(a));
    int ring = r+j;
    float y = ring == 0 ? -.74 : ring == 1 ? .08 : ring == 2 ? .62 : .87;
    float w = ring == 0 ? .88 : ring == 1 ? 1. : ring == 2 ? .79 : .0;
    vec3 local = axis*d*w + vec3(.19*y,y + .17*w*(random(a)-.5),.09*y);
    vec3 n = normalize(axis*w + vec3(.0,y+.076,.0));
    local *= size;
    local.xz = turn*local.xz;
    n.xz = turn*n.xz;
    vertex(p+local,n,tint*(.76+.24*y));
}
// 葉脈の両側で折れた葉と、縁が反る花弁: 半分 halfLeaf（0, 1）の s 番目の頂点
void petal(vec3 p,float size,float seed,float air,bool flower,int halfLeaf,int s) {
    float roll = random(seed*78.+1.);
    float yaw = seed*6.283+uWind*air*sin(.82*uClock+7.13*roll)*1.74;
    float angle = (.025+.094*seed)+air*sin(uClock*(3.4+1.7*roll)+yaw)*1.34*uWind;
    vec3 longAxis = vec3(cos(yaw),.0,sin(yaw));
    vec3 side = vec3(-longAxis.z*cos(angle),sin(angle),longAxis.x*cos(angle));
    vec3 up = cross(side,longAxis);
    vec3 tint = mix(vec3(.74,.114,.032),vec3(.97,.597,.076),roll);
    if (flower) tint = mix(vec3(.96,.574,.649),vec3(1.,.874,.899),roll);
    if (!flower) tint *= .69+.26*seed+.13*air;
    float turn = halfLeaf==0 ? -1. : 1.;
    vec3 n = normalize(up-side*.241*turn);
    int i = s/2;
    float f = float(i)*.20;
    float width = sqrt(max(.0,1.-4.*(f-.5)*(f-.5)))*(flower ? .47+.52*f : .698-.34*f);
    vec3 vein = p + size*((2.*f-1.)*longAxis+.32*(f-.5)*(f-.5)*up);
    if (s%2 == 0) vertex(vein,up,tint*(.91+.19*f));
    else vertex(vein+size*width*(turn*side+.26*up),n,tint*(.79+.41*f));
}
void main() {
    int k = gl_InstanceID;
    ivec2 at = ivec2(k % uOutW, k / uOutW);
    root0 = texelFetch(uRoot, at, 0);
    variation0 = texelFetch(uVariation, at, 0);
    // _GS が出さない頂点（帯ごと同じ位置に置く → 面積 0 で何も描かれない）
    vPos = vec3(0.);
    vNormal = vec3(0.,1.,0.);
    vColor = vec3(0.);
    vSurface = vec2(0.);
    gl_Position = vec4(0.,0.,2.,1.);
    int v = gl_VertexID;
    vec4 item=root0;
    if (item.w < .5) return;
    vec3 p=item.xyz;
    float h=variation0.x;
    float seed=variation0.y;
    float dry=variation0.z;
    if (item.w > 3.5) {
        if (v >= 60) return;
        petal(p,h,seed,dry,item.w>4.5,v/30,stripVertex(v%30));
        return;
    }
    if (item.w > 2.5) {
        stone(p,h,seed,dry,v/42,stripVertex(v%42));
        return;
    }
    bool reed=item.w>1.5;
    int count=reed?9:8;
    int i, s;
    bool bristle = false;
    if (v < 81) {
        i = v/9;
        s = stripVertex(v%9);
        if (i >= count) return;
    } else if (v < 87) {
        // スゲの穂（1 本目の葉の先）
        i = 0;
        s = stripVertex(v-81);
        bristle = true;
        if (!(reed && seed>.69 && h>.31)) return;
    } else return;
    float radius=reed?.11:uGrid.x*.50;
    float breeze = .51+.40*sin(dot(p.xz,vec2(.62,.41))+uClock*1.94)+.15*sin(dot(p.xz,vec2(2.2,1.8))+uClock*3.72);
    vec3 bend = vec3(.166,.0,.107) * uWind * breeze;
    vec3 green=mix(vec3(.214,.36,.124),vec3(.415,.52,.218),seed);
    if (reed) green=mix(vec3(.174,.324,.138),vec3(.39,.526,.204),seed);
    green=mix(green,vec3(.53,.478,.295),smoothstep(.60,.98,dry)*.73);
    if (reed) green=mix(green,vec3(.52,.42,.257),max(uSnow, uDry));
    else green *= mix(vec3(1.),vec3(1.33,.94,.96),uDry);
    float fv=float(i);
    float a=fv*2.39996 + 6.2831*seed;
    float blade=random(a);
    vec3 side=vec3(sin(a),.0,cos(a));
    vec3 dir = vec3(side.z,.0,-side.x);
    float height=h*(.46+.65*blade);
    vec3 foot=p+dir*radius*random(a+1.)-vec3(.0,reed?.096:.036,.0);
    float width=(reed?.013:.0063)*(.72+.69*blade);
    vec3 lean=dir*(reed?.14+.65*random(a-1.3):.22+.83*random(a-1.3));
    vec3 tip=foot+height*(vec3(.0,1.16,.0)+bend+lean);
    vec3 knee=mix(foot,tip,.49)+height*(vec3(.0,.16,.0)-.14*lean);
    vec3 left=side*width;
    vec3 base=-dir*.42+vec3(.0,.46,.0);
    vec3 top=dir*.38+vec3(.0,.78,.0);
    vec3 c=green*(.79+.42*random(a*6.7));
    if (bristle) {
        vec3 bristleW=left*.57;
        vec3 apex=tip+(tip-knee)*.38;
        if (s == 0) vertex(tip-bristleW,base,vec3(.39,.29,.16));
        else if (s == 1) vertex(tip+bristleW,base,vec3(.51,.39,.23));
        else if (s == 2) vertex(apex-bristleW,top,vec3(.64,.55,.35));
        else vertex(apex+bristleW,top,vec3(.69,.59,.39));
        return;
    }
    if (s == 0) vertex(foot-left,base,c*.48);
    else if (s == 1) vertex(foot+left,base,c*.48);
    else if (s == 2) vertex(knee-left*.83,base,c*.83);
    else if (s == 3) vertex(knee+left*.83,top,c*.91);
    else vertex(tip,top,c*vec3(1.23,1.16,.88));
}
`;

// ---------------------------------------------------------------- 補助
const OUT_W = 1024;                    // 点の結果を書くテクスチャの幅
const ROOT_UNIT = 16, VARIATION_UNIT = 17;   // アプリ版は 0〜15 を使い切っているので、その先を使う

const flatOf = a => (a && a.data !== undefined && a.shape !== undefined ? a.data : a);
const lookup = (m, k) => (m == null ? undefined : m instanceof Map ? m.get(k) : m[k]);
const visible = (r, k) => { const v = lookup(r.layer_visible, k); return v === undefined ? true : !!v; };
// numpy の round（偶数への丸め）
function rint(x) {
  const f = Math.floor(x), d = x - f;
  if (d > .5) return f + 1;
  if (d < .5) return f;
  return f % 2 === 0 ? f : f + 1;
}

export class Meadow {
  constructor(renderer) {
    const ctx = this.ctx = renderer.ctx;
    this.mapping = ctx.program({ vertex_shader: split_inputs(_MAP_VS), fragment_shader: _MAP_FS, name: 'meadow.mapping' });
    // アプリ版の self.p（_VS + _GS + _FS）の代わりに 2 つ
    this.q = ctx.program({ vertex_shader: _POINT_VS, fragment_shader: _POINT_FS, name: 'meadow.points' });
    this.p = ctx.program({ vertex_shader: _BLADE_VS, fragment_shader: _FS, name: 'meadow' });
    this.points = ctx.vertex_array(this.q, []);
    this.leaves = ctx.buffer(null, { size: 256 * 64, dynamic: true });
    this.scatter = ctx.vertex_array(this.q, [
      [this.leaves, '4f 4f 4f 16x /i', 'iCenter', 'iRadius', 'iLeaf']]);
    this.blades = ctx.vertex_array(this.p, []);
    this.field = ctx.texture([1280, 1280], 4, null, { dtype: 'f2' });
    this.field.filter = [mgl.NEAREST, mgl.NEAREST];
    this.depth = ctx.depth_renderbuffer(this.field.size);
    this.fbo = ctx.framebuffer([this.field], this.depth);
    this.layer_vaos = new Map();
    renderer.meshes.forEach((mesh, i) => {
      if ([1, 2, 3, 4, 6, 7, 8, 9, 12].includes(+mesh.layer)) {
        const [ib, attrs] = mesh.patch;
        this.layer_vaos.set(i, ctx.vertex_array(this.mapping, attrs, { index_buffer: ib, index_element_size: 4 }));
      }
    });
    this.center = null;
    this.layers = null;
    this.range = 80.;
    this.ready = false;
    this.out = null;          // 点の結果: { root, variation, fbo, h }
  }

  release() {
    for (const item of [...this.layer_vaos.values(), this.fbo, this.field, this.depth, this.points,
      this.scatter, this.blades, this.leaves, this.p, this.q, this.mapping]) item.release();
    if (this.out) for (const k of ['fbo', 'root', 'variation']) this.out[k].release();
    this.out = null;
  }

  update(r, cam) {
    const eye = cam.eye;
    this.ready = false;
    if (!visible(r, 'ground') || !visible(r, 7)) return;
    if (Math.abs(+eye[1] - r.height_at(eye[0], -eye[2])) > 76.) return;
    this.ready = true;
    const xy = [+eye[0], +eye[2]];
    // 原点を整数 m ごとにそろえる。移動時にも標高を量る点の間隔 (1/8 m) が変わらない。
    const layers = [...this.layer_vaos.keys()].filter(i => visible(r, r.meshes[i].layer));
    if (this.center !== null && this.layers !== null && this.layers.join() === layers.join()
        && Math.max(Math.abs(this.center[0] - xy[0]), Math.abs(this.center[1] - xy[1])) < 13.5) return;
    this.center = [rint(xy[0]), rint(xy[1])];
    this.layers = layers;
    const ctx = r.ctx;
    this.fbo.use();
    this.fbo.clear(0., 0., 0., -10., { depth: 1. });
    ctx.enable(mgl.DEPTH_TEST);
    ctx.disable(mgl.BLEND | mgl.CULL_FACE);
    const p = this.mapping;
    p.set('uMap', [...this.center, this.range]);
    p.set('uBounds', r.mat_b);
    lookup(r.textures, r.mat_id).use(4);
    p.set('uMaterial', 4);
    const shore = lookup(r.textures, r.shore_id);
    (shore || r.no_light).use(7);
    p.set('uShore', 7);
    p.set('uHasShore', shore != null);
    let runs = null;
    if (r.cells != null) {
      const center = flatOf(r.cells.center), extent = flatOf(r.cells.extent);
      const n = Math.floor(center.length / 3);
      const vis = new Uint8Array(n);
      for (let k = 0; k < n; k++) {
        vis[k] = +(Math.abs(center[k * 3] - this.center[0]) <= this.range + extent[k * 3]
          && Math.abs(center[k * 3 + 2] - this.center[1]) <= this.range + extent[k * 3 + 2]);
      }
      runs = (r._runs || r.constructor._runs).call(r, r.cells, vis);
    }
    let drawn = true;
    for (const i of layers) {
      const vao = this.layer_vaos.get(i);
      const mesh = r.meshes[i];
      p.set('uLayer', mesh.layer | 0);
      p.set('uHasLight', !!+mesh.surf[1]);
      if (runs === null || !mesh.celled) {
        drawn = vao.render(mgl.TRIANGLES) && drawn;
      } else {
        for (const [first, count] of lookup(runs, i) || []) drawn = vao.render(mgl.TRIANGLES, { first, vertices: count }) && drawn;
      }
    }
    // シェーダーがまだできていなければ、次のフレームで測り直す
    if (!drawn) {
      this.center = null;
      this.ready = false;
    }
  }

  // 点の結果を書くテクスチャ（n 点ぶん）
  _target(n) {
    const h = Math.max(1, Math.ceil(n / OUT_W));
    if (this.out && this.out.h >= h) return this.out;
    if (this.out) for (const k of ['fbo', 'root', 'variation']) this.out[k].release();
    const ctx = this.ctx;
    const rows = Math.max(h, this.out ? this.out.h * 2 : 64);
    const make = () => {
      const t = ctx.texture([OUT_W, rows], 4, null, { dtype: 'f4' });
      t.filter = [mgl.NEAREST, mgl.NEAREST];
      t.repeat_x = t.repeat_y = false;
      return t;
    };
    const root = make(), variation = make();
    this.out = { root, variation, fbo: ctx.framebuffer([root, variation], null), h: rows };
    return this.out;
  }

  // 1. 点ごとの処理を n 点ぶん行い、2. 形を作る
  _pass(n, vertices, draw_points) {
    const ctx = this.ctx;
    const out = this._target(n);
    // テクスチャを作ると今の単位に結ばれる。書き込み先を uSoil（単位 0）で読むと WebGL は描かないので結び直す
    this.field.use(0);
    const prev = ctx._fbo, viewport = [...ctx.viewport], flags = ctx._flags;
    this.q.set('uOut', [OUT_W, out.h]);
    out.fbo.use();
    ctx.disable(mgl.BLEND | mgl.DEPTH_TEST | mgl.CULL_FACE);
    const ok = draw_points();
    prev.use();
    ctx.viewport = viewport;
    ctx.enable_only(flags);
    if (!ok) return;
    out.root.use(ROOT_UNIT);
    out.variation.use(VARIATION_UNIT);
    this.p.set('uRoot', ROOT_UNIT);
    this.p.set('uVariation', VARIATION_UNIT);
    this.p.set('uOutW', OUT_W);
    this.blades.render(mgl.TRIANGLES, { vertices, instances: n });
  }

  render(r, cam, sun, wx, tick, shadows) {
    if (!this.ready) return;
    const p = this.p, q = this.q;
    const both = (k, v) => { p.set(k, v); q.set(k, v); };
    this.field.use(0);
    q.set('uSoil', 0);
    q.set('uMap', [...this.center, this.range]);
    const vp = np.glmat(cam.vp);
    both('uVP', vp);
    p.write('uLightVP', np.glmat(r.light_vp));
    p.set('uShadow', 1);
    p.set('uLightMap', 2);
    p.set('uShadowOn', !!shadows);
    shadow_detail.bind(r.detail_shadow, p, shadows);
    p.set('uClip', wx.clip != null ? [...wx.clip] : [.0, .0, .0, .0]);
    both('uCam', [...cam.eye]);
    both('uClock', tick);
    both('uWind', +r.sway * (1. + .72 * wx.rain));
    p.set('uWet', wx.wet);
    p.set('uOvercast', wx.oc);
    both('uSnow', wx.cover);
    const [, autumn, winter, bloom] = seasons.calendar(r);
    p.set('uDry', Math.max(autumn, winter));
    q.set('uLitter', [.0, .0]);
    p.set('uNight', +r.night_t);
    p.set('uGrade', wx.grade);
    p.set('uLightB', r.light_b);
    for (const [name, key] of [['uAmb', 'amb'], ['uSunDir', 'dir'], ['uSunCol', 'col'], ['uHorizon', 'horizon']])
      p.set(name, [...sun[key]]);
    const high = r.quality > 2;
    const mirror = wx.clip != null;
    const coarse = high ? .33 : .41;
    const passes = [[coarse, high ? 64. : 56., 0.]];
    if (!mirror && r.quality >= 2) passes.push([high ? .089 : .119, high ? 24. : 19., 1.]);
    q.set('uPerTree', 0);
    for (const [spacing, dist, sub] of passes) {
      const steps = 2 * (Math.ceil(dist / spacing) + 1);
      q.set('uSteps', steps);
      both('uGrid', [spacing, dist, sub]);
      this._pass(steps * steps, VERTICES, () => this.points.render(mgl.POINTS, { vertices: steps * steps }));
    }
    if (wx.cover < .20 && Math.max(autumn, bloom) > .21 && r.foliage && visible(r, 5)) {
      const [arr, pos] = r.foliage.models[0];
      const [x, , z] = cam.eye;
      const n = arr.shape[0], P = pos.data, data = arr.data;
      const ids = [];
      for (let i = 0; i < n; i++) if ((P[i] - x) ** 2 + (P[2 * n + i] - z) ** 2 < 61. ** 2) ids.push(i);
      q.set('uLitter', [autumn ** 3, bloom ** 2]);
      const per = bloom ? 264 : 132;
      q.set('uPerTree', per);
      const batch = new Float32Array(256 * 16);
      for (let start = 0; start < ids.length; start += 256) {
        const m = Math.min(256, ids.length - start);
        for (let k = 0; k < m; k++) batch.set(data.subarray(ids[start + k] * 16, ids[start + k] * 16 + 16), k * 16);
        this.leaves.write(batch.subarray(0, m * 16));
        this._pass(m * per, LITTER_VERTICES, () => this.scatter.render(mgl.POINTS, { vertices: per, instances: m }));
      }
    }
  }
}
