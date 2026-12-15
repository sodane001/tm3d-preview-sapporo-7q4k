// 札幌の夜間照明（native/night_lights.py の移植）。地図の各灯の位置と色を使い、照らす範囲ごとに GPU から引く。
//
// 光源 1 件は 3 画素で位置・半径、光量・種類、方向・影の区画番号。街全体の
// 光点を毎画素で調べず、触れる区画だけに参照を置く。距離は地図と同じメートル。
//
// _sources / _facades / build は地図のデータに対する重い numpy 処理なので、書き出し時に Python で済ませる
// （export/bakes/lights.py → bake キー night_lights.points / .cells / .data / .grid）。
import * as mgl from './mgl.js';
import * as np from './np.js';
import { bake } from './bake.js';

export const STEP = 12.;
export const WIDTH = 2048;
export const LIMIT = 16;
export const [STREET, PARK, SIGNAL, HEAD, TAIL, DECK, GIRDER, PIER, TOWER, JET, WALL] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

const visible = (r, i) => (r.layer_visible?.[i] ?? true);

// r._runs の結果（Map / オブジェクト / Python の dict を写した物）を [メッシュ番号, runs] の並びにする
function runEntries(runs) {
  if (!runs) return [];
  if (runs instanceof Map) return [...runs.entries()];
  return Object.entries(runs).map(([k, v]) => [+k, v]);
}

export class Lights {
  // Python: Lights(renderer)。点の表は bake から読む（Python の _sources + _facades と同じ）
  constructor(renderer) {
    const pts = bake.arr('night_lights.points', null);
    // 影の区画番号（12 列目）を書き換えるので複製する
    this.points = pts ? new Float32Array(pts.data) : new Float32Array(0);
    this.count = this.points.length / 12;
    this.grid = [0., 0., 0.];
    this.cells = this.table = this.depth = this.fbo = null;
    this.shadows = new Int32Array(LIMIT).fill(-1);
    this.vp = new Float32Array(LIMIT * 16);
    this.center = this.key = null;
    this.tile = 0;
    try {
      const cells = bake.arr('night_lights.cells', null);
      const data = bake.arr('night_lights.data', null);
      if (!cells || !data) return;
      this.grid = [...bake.json('night_lights.grid')];
      this.cells = Lights._texture(renderer.ctx, cells);
      this.table = Lights._texture(renderer.ctx, data);
    } catch (e) {
      console.warn('night_lights:', e);
      this.release();
    }
  }

  // a: NDArray (h, w, c)
  static _texture(ctx, a) {
    const [h, w, c] = a.shape;
    const tex = ctx.texture([w, h], c, a.data, { dtype: 'f4' });
    tex.filter = [mgl.NEAREST, mgl.NEAREST];
    tex.repeat_x = false;
    tex.repeat_y = false;
    return tex;
  }

  release() {
    for (const obj of [this.cells, this.table, this.fbo, this.depth]) if (obj != null) obj.release();
    this.cells = this.table = this.depth = this.fbo = null;
    this.grid = [0., 0., 0.];
  }

  _slot(index, slot) {
    this.points[index * 12 + 11] = slot;
    const address = index * 3 + 2;
    this.table.write(this.points.slice(index * 12 + 8, index * 12 + 12), [address % WIDTH, Math.floor(address / WIDTH), 1, 1]);
  }

  // 歩行者に近い灯の深度だけを更新する。視線を回しても投影する影は同じ。
  // perspective / look_at は np.perspective / np.look_at と同じ引数の関数（Python と同じく引数で受け取る）
  update(r, eye, perspective, look_at) {
    if (this.table == null || r.quality === 0 || !r.shadows_on) return;
    const ctx = r.ctx;
    const tile = [0, 192, 256, 384, 512][r.quality];
    const slots = [0, 8, 12, 16, 16][r.quality];
    if (tile !== this.tile) {
      this.tile = tile;
      if (this.fbo != null) {
        this.fbo.release();
        this.depth.release();
        this.fbo = this.depth = null;
      }
      try {
        this.depth = ctx.depth_texture([tile * 4, tile * 4]);
        this.depth.repeat_x = false;
        this.depth.repeat_y = false;
        this.depth.filter = [mgl.LINEAR, mgl.LINEAR];
        this.depth.compare_func = '<=';
        this.fbo = ctx.framebuffer([], this.depth);
      } catch (e) {
        return;
      }
    }
    if (this.fbo == null) return;
    eye = [+eye[0], +eye[1], +eye[2]];
    const key = JSON.stringify([tile, !!r._winter_shadow, ...[1, 5, 6, 9, 11].map(i => !!visible(r, i))]);
    const force = key !== this.key;
    if (!force && Math.hypot(this.center[0] - eye[0], this.center[1] - eye[1], this.center[2] - eye[2]) < 2.25) return;
    this.center = [...eye];
    this.key = key;
    const p = this.points, n = this.count;
    const hideHead = !visible(r, 9), hideDeck = !visible(r, 6);
    const cand = [];
    const score = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const mode = p[i * 12 + 7];
      const dx = p[i * 12] - eye[0], dy = p[i * 12 + 1] - eye[1], dz = p[i * 12 + 2] - eye[2];
      const d2 = dx * dx + dy * dy + dz * dz;
      let valid = mode === STREET || mode === PARK || mode === DECK || mode === HEAD;
      if (hideHead) valid = valid && mode !== HEAD;
      if (hideDeck) valid = valid && mode !== DECK;
      let s = d2 * (mode === HEAD ? 2.75 : 1.);
      // 少し動いたときに、隣り合う灯を交互に描き直さない。
      if (p[i * 12 + 11] >= 0.) s *= .82;
      score[i] = s;
      if (valid && d2 < 65. ** 2) cand.push(i);
    }
    cand.sort((a, b) => score[a] - score[b] || a - b);
    const ids = cand.slice(0, slots);
    const wanted = new Set(ids);
    for (let i = 0; i < this.shadows.length; i++) {
      const current = this.shadows[i];
      if (current >= 0 && (force || !wanted.has(current))) {
        this._slot(current, -1);
        this.shadows[i] = -1;
      }
    }
    const incoming = ids.filter(i => p[i * 12 + 11] < 0);
    if (!incoming.length) return;
    this.fbo.use();
    ctx.enable(mgl.DEPTH_TEST);
    ctx.disable(mgl.CULL_FACE | mgl.BLEND);
    ctx.polygon_offset = [1.1, 1.];
    const free = [];
    for (let j = 0; j < this.shadows.length; j++) if (this.shadows[j] < 0) free.push(j);
    for (let k = 0; k < Math.min(free.length, incoming.length); k++) {
      const j = free[k], source = incoming[k];
      const a = p.subarray(source * 12, source * 12 + 12);
      const forward = [a[8], a[9], a[10]];
      const head = a[7] === HEAD && Math.abs(forward[1]) < .5;
      const up = head ? [0., 1., 0.] : [0., 0., 1.];
      const where = [a[0], a[1], a[2]];
      const proj = perspective(np.radians(head ? 83. : 143.), 1., .29, a[3]);
      const vp = np.matmul(proj, look_at(where, np.add(where, forward), up));
      this.vp.set(np.glmat(vp), j * 16);
      this._slot(source, j);
      this.shadows[j] = source;
      const rect = [(j % 4) * tile, Math.floor(j / 4) * tile, tile, tile];
      ctx.viewport = rect;
      this.fbo.clear(0, 0, 0, 0, { depth: 1., viewport: rect });
      r.prog_depth.write('uLightVP', this.vp.slice(j * 16, j * 16 + 16));
      const C = r.cells;
      if (C == null) continue;
      const m = C.first.length;
      const near = new Uint8Array(m);
      const lim = (a[3] + .5) ** 2;
      for (let c = 0; c < m; c++) {
        let s = 0;
        for (let q = 0; q < 3; q++) {
          const d = Math.max(Math.abs(C.center[c * 3 + q] - where[q]) - C.extent[c * 3 + q], 0.);
          s += d * d;
        }
        near[c] = s <= lim ? 1 : 0;
      }
      for (const [i, runs] of runEntries(r._runs(C, near))) {
        const mesh = r.meshes[i];
        const layer = mesh.layer;
        if (![1, 5, 6, 9].includes(layer) || !visible(r, layer)) continue;
        r.prog_depth.set('uTreeDepth', (layer === 5 && r._winter_shadow) ? 2 : 0);
        for (const [first, count] of runs) mesh.dvao.render(mgl.TRIANGLES, { vertices: count, first });
      }
    }
    ctx.polygon_offset = [0., 0.];
  }
}

// 消灯時も葉の配列テクスチャ（0）・色・比較の sampler は別の単位にする。
// 条件分岐で読まない sampler も OpenGL の検証対象。昼の初回から設定しておく。
export function bind(r, program, on) {
  const lamps = (on && r.night_t > 0. && visible(r, 11)) ? r.lights : null;
  // Web 版: 使わない sampler は空のテクスチャ（mgl の 24 番 = 色、25 番 = 比較用の奥行き）を指す。
  // WebGL は、比較用の sampler が比較しないテクスチャを指していると描画を拒むため
  const dummy = r.ctx._dummy_units();
  const flat = dummy.get(r.ctx.gl.SAMPLER_2D), shadow = dummy.get(r.ctx.gl.SAMPLER_2D_SHADOW);
  program.set('uLampDepth', shadow);
  if (lamps == null || lamps.table == null) {
    program.set('uLampCells', flat);
    program.set('uLampData', flat);
    program.set('uLampMap', [0., 0., 0.]);
    return;
  }
  program.set('uLampCells', 12);
  program.set('uLampData', 13);
  program.set('uLampMap', lamps.grid);
  lamps.cells.use(12);
  lamps.table.use(13);
  program.set('uLampLayers', [9, 6, 1].map(i => +!!visible(r, i)).concat(
    [+!!(visible(r, 4) && !(r.wx.cover > .5 && r.snow_opts.ice))]));
  const shadows = !!(r.shadows_on && r.quality > 0 && lamps.fbo != null);
  program.set('uLampShadows', shadows);
  if (shadows) {
    program.set('uLampDepth', 15);
    lamps.depth.use(15);
    program.write('uLampVP', lamps.vp);
  }
}

// シェーダーの部品（Python と同じ文字列。主画面のシェーダーには書き出し時に組み込み済み）
export const LIGHTING = "\nuniform vec3 uLampMap;\nuniform ivec4 uLampLayers;\nuniform sampler2D uLampCells, uLampData;\nuniform sampler2DShadow uLampDepth;\nuniform bool uLampShadows;\nuniform mat4 uLampVP[16];\n\nvec4 lampData(int i) { return texelFetch(uLampData, ivec2(i % 2048, i / 2048), 0); }\n\nfloat lampVisibility(int slot, vec3 p, vec3 n, float distanceM, float NoL) {\n    if (slot < 0 || !uLampShadows || distanceM > 59.) return 1.;\n    float scale = 1. / float(textureSize(uLampDepth,0).x);\n    vec4 q = uLampVP[slot] * vec4(p + n * (.018 + .046 * (1. - NoL)), 1.);\n    if (q.w < .31) return 1.;\n    vec3 proj = q.xyz / q.w;\n    float inside = 1. - smoothstep(.82, .97, max(abs(proj.x), abs(proj.y)));\n    if (inside <= .0 || proj.z > 1.) return 1.;\n    vec2 uv = (vec2(slot % 4, slot / 4) + .5) * .25 + .125 * proj.xy;\n    float z = proj.z * .5 + .5 - (.00009 + .0027/q.w);\n    vec2 t = vec2(.68,.33) * scale;\n    float sh = textureLod(uLampDepth, vec3(uv+t,z),.0) + textureLod(uLampDepth, vec3(uv-t,z),.0);\n    t = vec2(-t.y,t.x);\n    sh += textureLod(uLampDepth, vec3(uv+t,z),.0) + textureLod(uLampDepth, vec3(uv-t,z),.0);\n    return 1. - (1. - .25*sh) * inside * (1. - smoothstep(27.,59.,distanceM)) * .88;\n}\n\n// 逆二乗減衰と配光。灯具の大きさ・画素の広がりも鏡面ハイライトの幅に含める。\nvoid localLights(vec3 p, vec3 n, vec3 v, float dist, float rough, float spec,\n                 float px, float scatter, out vec3 energy, out vec3 glint) {\n    energy = vec3(.0); glint = vec3(.0);\n    if (uLampMap.z <= .0 || dist > 490.) return;\n    ivec2 cell = ivec2(floor((p.xz - uLampMap.xy) / uLampMap.z));\n    if (any(lessThan(cell, ivec2(0))) || any(greaterThanEqual(cell, textureSize(uLampCells,0)))) return;\n    vec4 info = texelFetch(uLampCells,cell,0);\n    if (p.y < info.z || p.y > info.w || info.y < .5) return;\n    float nv = clamp(dot(n,v), .018, 1.);\n    float r2 = rough * rough;\n    ivec4 ids = ivec4(0);\n    for (int j = 0; j < int(info.y); ++j) {\n        if ((j & 3) == 0) ids = ivec4(lampData(int(info.x) + j / 4));\n        int id = ids[j & 3] * 3;\n        vec4 a = lampData(id);\n        vec3 d = a.xyz - p;\n        float d2 = max(.001, dot(d,d));\n        float fall = d2 / (a.w * a.w);\n        if (fall >= 1.) continue;\n        vec4 b = lampData(id+1);\n        int kind = int(b.w);\n        if ((uLampLayers.x == 0 && (kind == 4 || kind == 5)) ||\n            (uLampLayers.y == 0 && (kind >= 6 && kind <= 8)) ||\n            (uLampLayers.z == 0 && (kind == 9 || kind == 11)) ||\n            (uLampLayers.w == 0 && kind == 10)) continue;\n        vec3 l = d * inversesqrt(d2);\n        vec4 axis = lampData(id+2);\n        float profile = 1.;\n        float lampSize = .19;\n        if (kind == 1 || kind == 6) {\n            // 道路照明は下向き。橋面を透過した光が水に落ちないようにする。\n            profile = smoothstep(.055,.64,l.y);\n            if (kind == 6) profile *= 1. - smoothstep(5.97, 6.74, d.y);\n            lampSize = .285;\n        } else if (kind == 2) {\n            profile = 1. - .95*smoothstep(.0,.75,-l.y);\n        } else if (kind == 4 || kind == 5) {\n            float cosA = dot(axis.xyz, -l);\n            profile = kind == 4 ? smoothstep(.796,.976,cosA) * smoothstep(-.04,.045,l.y)\n                                : smoothstep(-.16,.76,cosA);\n            if (kind == 4) profile *= 1. - .86*smoothstep(.18,.68,l.y);\n            lampSize = .109;\n        } else if (kind == 7 || kind == 8) {\n            profile = mix(.22,1.,smoothstep(-.26,.51,l.y));\n            profile *= 1. - smoothstep(.18,.93,-d.y);\n            lampSize = .252;\n        } else if (kind == 10) {\n            lampSize = .62;\n        } else if (kind == 11) {\n            profile = smoothstep(.57,.94,dot(axis.xyz,-l));\n        }\n        if (profile < .001) continue;\n        float nl = clamp(dot(n,l), .0, 1.);\n        float visibility = lampVisibility(int(axis.w),p,n,dist,nl);\n        float attenuation = (1.-fall*fall);\n        vec3 incident = b.rgb * (profile * visibility * attenuation * attenuation / (d2 + 1.12));\n        float wrap = mix(nl,.44+.56*nl,scatter);\n        if (kind == 3) wrap *= .27;\n        energy += incident * wrap;\n        if (spec > .001 && nl > .0) {\n            vec3 h = (v+l)*inversesqrt(max(.0001, dot(v+l,v+l)));\n            float nh = clamp(dot(n,h),.0,1.);\n            float vh = clamp(dot(v,h),.0,1.);\n            float width = lampSize*lampSize + min(.47, px*px*.125);\n            float alpha2 = min(.55,r2*r2 + width*.36/(d2+.14));\n            float a2 = max(.000032,alpha2);\n            float den = 1. - nh*nh*(1.-a2);\n            float D = .31831*a2 / (den*den);\n            float vis = .5 / (nl*sqrt(nv*nv*(1.-a2)+a2) + nv*sqrt(nl*nl*(1.-a2)+a2));\n            float fres = .041 + .959*pow(1.-vh,5.);\n            float shine = spec*D*vis*nl*fres;\n            if (kind == 3) shine *= 2.45;\n            glint += incident * min(shine, 230.);\n        }\n    }\n    float fade = 1.-smoothstep(194.,490.,dist);\n    energy *= fade;\n    glint *= fade;\n}\n";
