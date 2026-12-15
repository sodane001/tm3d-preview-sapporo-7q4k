// moderngl とほぼ同じ書き方で WebGL2 を使うための薄い層。
// アプリ版（Python / moderngl）の描画処理を、行ごとに対応させて移植するために使う。

export const TRIANGLES = 0x0004, TRIANGLE_STRIP = 0x0005, POINTS = 0x0000, LINES = 0x0001, LINE_STRIP = 0x0003;
export const NEAREST = 0x2600, LINEAR = 0x2601, NEAREST_MIPMAP_NEAREST = 0x2700, LINEAR_MIPMAP_NEAREST = 0x2701,
  NEAREST_MIPMAP_LINEAR = 0x2702, LINEAR_MIPMAP_LINEAR = 0x2703;
export const BLEND = 1, DEPTH_TEST = 2, CULL_FACE = 4, RASTERIZER_DISCARD = 8, PROGRAM_POINT_SIZE = 16;
export const ZERO = 0, ONE = 1, SRC_COLOR = 0x0300, ONE_MINUS_SRC_COLOR = 0x0301, SRC_ALPHA = 0x0302,
  ONE_MINUS_SRC_ALPHA = 0x0303, DST_ALPHA = 0x0304, ONE_MINUS_DST_ALPHA = 0x0305, DST_COLOR = 0x0306,
  ONE_MINUS_DST_COLOR = 0x0307;
export const DEFAULT_BLENDING = [SRC_ALPHA, ONE_MINUS_SRC_ALPHA];
export const FUNC_ADD = 0x8006, MIN = 0x8007, MAX = 0x8008;

export class GLError extends Error {}

// ---------------------------------------------------------------- GLSL 3.30 → GLSL ES 3.00
const PRECISION = `precision highp float;
precision highp int;
precision highp sampler2D;
precision highp sampler3D;
precision highp sampler2DArray;
precision highp sampler2DShadow;
precision highp usampler2D;
precision highp isampler2D;
`;

export function toES(src) {
  let s = src.replace(/^\s*#version\s+330\s+core\s*$/m, '#version 300 es\n' + PRECISION);
  s = s.replace(/\bnoperspective\s+/g, '');
  return s;
}

// ---------------------------------------------------------------- 型
const FMT = {
  f: [0x1406, 4, false, false], f4: [0x1406, 4, false, false], f2: [0x140B, 2, false, false],
  f1: [0x1401, 1, true, false],
  i: [0x1404, 4, false, true], i4: [0x1404, 4, false, true], i2: [0x1402, 2, false, true], i1: [0x1400, 1, false, true],
  u: [0x1405, 4, false, true], u4: [0x1405, 4, false, true], u2: [0x1403, 2, false, true], u1: [0x1401, 1, false, true],
};

function parseFormat(fmt) {
  const parts = fmt.trim().split(/\s+/);
  let divisor = 0;
  const items = [];
  let stride = 0;
  for (const p of parts) {
    if (p === '/i') { divisor = 1; continue; }
    if (p === '/v') continue;
    const m = /^(\d+)([a-z])(\d?)$/.exec(p);
    if (!m) throw new GLError('unknown format ' + p);
    const n = +m[1], k = m[2] + m[3];
    if (m[2] === 'x') { items.push({ skip: n * (m[3] ? +m[3] : 1) }); stride += n * (m[3] ? +m[3] : 1); continue; }
    const t = FMT[k];
    if (!t) throw new GLError('unknown format ' + p);
    items.push({ size: n, type: t[0], bytes: t[1] * n, norm: t[2], int: t[3] });
    stride += t[1] * n;
  }
  return { items, stride, divisor };
}

// ---------------------------------------------------------------- バッファ
export class Buffer {
  constructor(ctx, data, { index = false, dynamic = false, size } = {}) {
    this.ctx = ctx;
    const gl = ctx.gl;
    this.target = index ? gl.ELEMENT_ARRAY_BUFFER : gl.ARRAY_BUFFER;
    this.glo = gl.createBuffer();
    this.usage = dynamic ? gl.DYNAMIC_DRAW : gl.STATIC_DRAW;
    if (index) gl.bindVertexArray(null);
    gl.bindBuffer(this.target, this.glo);
    if (data != null) {
      const view = asBytes(data);
      gl.bufferData(this.target, view, this.usage);
      this.size = view.byteLength;
    } else {
      gl.bufferData(this.target, size || 0, this.usage);
      this.size = size || 0;
    }
  }
  write(data, offset = 0) {
    const gl = this.ctx.gl;
    const view = asBytes(data);
    if (this.target === gl.ELEMENT_ARRAY_BUFFER) gl.bindVertexArray(null);
    gl.bindBuffer(this.target, this.glo);
    if (offset === 0 && view.byteLength > this.size) {
      gl.bufferData(this.target, view, this.usage);
      this.size = view.byteLength;
    } else {
      gl.bufferSubData(this.target, offset, view);
    }
  }
  orphan(size = -1) {
    const gl = this.ctx.gl;
    if (size >= 0) this.size = size;
    if (this.target === gl.ELEMENT_ARRAY_BUFFER) gl.bindVertexArray(null);
    gl.bindBuffer(this.target, this.glo);
    gl.bufferData(this.target, this.size, this.usage);
  }
  release() { if (this.glo) this.ctx.gl.deleteBuffer(this.glo); this.glo = null; }
}

function asBytes(data) {
  if (data instanceof ArrayBuffer) return new Uint8Array(data);
  if (ArrayBuffer.isView(data)) return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  if (Array.isArray(data)) return new Uint8Array(new Float32Array(data).buffer);
  throw new GLError('bad buffer data');
}

// ---------------------------------------------------------------- プログラム
// Windows の Chrome / Edge は Direct3D のコンパイラを使うため、大きなシェーダーのコンパイルに何十秒もかかる。
// specialize に挙げた uniform は、値の組ごとに定数へ置き換えた別のプログラム（変種）を作り、使わない分岐を省く。
// コンパイルは裏で進め（KHR_parallel_shader_compile）、できあがるまでその描画は飛ばす。
// uniform の値はいったん覚えておき、描くときに使う変種へまとめて送る。
const SAMPLER_TYPES = new Set([0x8B5E, 0x8B5F, 0x8B62, 0x8DC1, 0x8DC4, 0x8B60, 0x8DCA, 0x8DCF, 0x8DD2, 0x8DD7, 0x8DC5]);

function declared(src, re) { return [...src.replace(/\/\/[^\n]*/g, '').matchAll(re)]; }

export class Program {
  constructor(ctx, vs, fs, name = '', specialize = []) {
    this.ctx = ctx;
    this.name = name;
    this.vs = vs;
    this.fs = fs;
    this.specialize = specialize.filter(k => new RegExp(`uniform\\s+\\w+\\s+${k}\\s*;`).test(fs));
    // 属性の場所は宣言順に固定する（どの変種でも同じ頂点配列を使えるように）
    this.attributes = new Map();
    let loc = 0;
    for (const m of declared(vs, /(?:layout\s*\([^)]*\)\s*)?\bin\s+(?:highp\s+|mediump\s+|lowp\s+)?(\w+)\s+(\w+(?:\s*,\s*\w+)*)\s*;/g)) {
      const size = /mat4/.test(m[1]) ? 4 : /mat3/.test(m[1]) ? 3 : 1;
      for (const name of m[2].split(',').map(x => x.trim())) {     // in vec4 a, b; も 1 つずつ
        this.attributes.set(name, { loc, type: m[1], size });
        loc += size;
      }
    }
    this.names = new Set();
    for (const m of declared(vs + '\n' + fs, /uniform\s+(?:highp\s+|mediump\s+|lowp\s+)?\w+\s+([^;]+);/g))
      for (const part of m[1].split(',')) this.names.add(part.trim().replace(/\s*\[.*$/, ''));
    this.values = new Map();      // 名前 → [値, 版]
    this.version = 0;
    this.variants = new Map();
    this.current = null;
    this.failed = null;
  }
  has(name) { return this.names.has(name) || this.attributes.has(name); }
  set(name, value) {
    if (!this.names.has(name)) return;
    this.values.set(name, [value, ++this.version]);
  }
  write(name, data) { this.set(name, data instanceof Float32Array ? data : new Float32Array(asBytes(data).slice().buffer)); }
  _key() {
    return this.specialize.map(k => { const v = this.values.get(k); return v ? +v[0] : 0; }).join(',');
  }
  _source(key) {
    let fs = this.fs;
    const vals = key ? key.split(',') : [];
    this.specialize.forEach((k, i) => {
      fs = fs.replace(new RegExp(`uniform\\s+(\\w+)\\s+${k}\\s*;`), (_, t) => {
        const v = +vals[i];
        const lit = t === 'bool' ? (v ? 'true' : 'false') : t === 'float' ? (Number.isInteger(v) ? v.toFixed(1) : String(v)) : String(v | 0);
        return `const ${t} ${k} = ${lit};`;
      });
    });
    return fs;
  }
  // 変種のコンパイルを始める（すでにあれば何もしない）
  prepare(over = {}) {
    const key = this.specialize.map(k => (k in over ? +over[k] : (this.values.get(k) ? +this.values.get(k)[0] : 0))).join(',');
    return this._variant(key);
  }
  _variant(key) {
    let v = this.variants.get(key);
    if (v) return v;
    const gl = this.ctx.gl;
    const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, toES(src)); gl.compileShader(s); return s; };
    const vs = sh(gl.VERTEX_SHADER, this.vs), fs = sh(gl.FRAGMENT_SHADER, this._source(key));
    const p = gl.createProgram();
    gl.attachShader(p, vs); gl.attachShader(p, fs);
    for (const [n, a] of this.attributes) gl.bindAttribLocation(p, a.loc, n);
    gl.linkProgram(p);
    v = { key, glo: p, vs, fs, ready: false, uniforms: null, sent: new Map(), t0: performance.now() };
    this.variants.set(key, v);
    this.ctx._pending.add([this, v]);
    if (!this.ctx.parallel) this._finish(v);
    return v;
  }
  _finish(v) {
    const gl = this.ctx.gl;
    if (!gl.getProgramParameter(v.glo, gl.LINK_STATUS)) {
      const logs = [gl.getShaderInfoLog(v.vs), gl.getShaderInfoLog(v.fs), gl.getProgramInfoLog(v.glo)].join('\n');
      this.failed = `${this.name} [${v.key}]: ${logs}\n` + numbered(toES(this._source(v.key)), logs);
      console.error(this.failed);
      v.ready = false; v.broken = true;
      return;
    }
    v.uniforms = new Map();
    const n = gl.getProgramParameter(v.glo, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) {
      const info = gl.getActiveUniform(v.glo, i);
      v.uniforms.set(info.name.replace(/\[0\]$/, ''), { loc: gl.getUniformLocation(v.glo, info.name), type: info.type, size: info.size });
    }
    // 値を入れていない sampler は、型に合う空のテクスチャ（24～30 番）を指しておく。
    // WebGL は、型の違う sampler が同じ番号（既定は 0 番）を指していると描画を拒むため
    const units = this.ctx._dummy_units();
    let used = false;
    for (const [name, u] of v.uniforms) {
      const unit = units.get(u.type);
      if (unit === undefined || this.values.has(name)) continue;
      if (!used) { gl.useProgram(v.glo); this.ctx._prog = v; used = true; }
      if (u.size > 1) gl.uniform1iv(u.loc, new Int32Array(u.size).fill(unit));
      else gl.uniform1i(u.loc, unit);
    }
    v.ms = performance.now() - v.t0;
    v.ready = true;
    gl.deleteShader(v.vs); gl.deleteShader(v.fs);
  }
  // 今の uniform の値で描ける状態か（コンパイルが終わっていなければ始めて false）
  ready() {
    const v = this._variant(this._key());
    return v.ready || (!v.broken && this.ctx._poll(this, v));
  }
  // 描く直前に呼ぶ: 今の値に合う変種を使い、変わった uniform を送る。まだできていなければ false
  activate() {
    const v = this._variant(this._key());
    if (!v.ready) {
      if (v.broken || !this.ctx._poll(this, v)) return false;
    }
    const ctx = this.ctx, gl = ctx.gl;
    if (ctx._prog !== v) { gl.useProgram(v.glo); ctx._prog = v; }
    for (const [name, [value, ver]] of this.values) {
      if (v.sent.get(name) === ver) continue;
      v.sent.set(name, ver);
      const u = v.uniforms.get(name);
      if (u) upload(gl, u, value, name);
    }
    return true;
  }
  release() {
    for (const v of this.variants.values()) this.ctx.gl.deleteProgram(v.glo);
    this.variants.clear();
  }
}

function upload(gl, u, value, name) {
  if (typeof value === 'boolean') value = value ? 1 : 0;
  const t = u.type;
  if (SAMPLER_TYPES.has(t) || t === gl.INT || t === gl.BOOL) {
    if (u.size > 1) gl.uniform1iv(u.loc, intv(value));
    else gl.uniform1i(u.loc, typeof value === 'number' ? value : +value[0]);
    return;
  }
  switch (t) {
    case gl.FLOAT: u.size > 1 ? gl.uniform1fv(u.loc, flat(value)) : gl.uniform1f(u.loc, typeof value === 'number' ? value : +value[0]); break;
    case gl.FLOAT_VEC2: gl.uniform2fv(u.loc, flat(value)); break;
    case gl.FLOAT_VEC3: gl.uniform3fv(u.loc, flat(value)); break;
    case gl.FLOAT_VEC4: gl.uniform4fv(u.loc, flat(value)); break;
    case gl.INT_VEC2: case gl.BOOL_VEC2: gl.uniform2iv(u.loc, intv(value)); break;
    case gl.INT_VEC3: case gl.BOOL_VEC3: gl.uniform3iv(u.loc, intv(value)); break;
    case gl.INT_VEC4: case gl.BOOL_VEC4: gl.uniform4iv(u.loc, intv(value)); break;
    case gl.UNSIGNED_INT: gl.uniform1ui(u.loc, value); break;
    case gl.FLOAT_MAT2: gl.uniformMatrix2fv(u.loc, false, flat(value)); break;
    case gl.FLOAT_MAT3: gl.uniformMatrix3fv(u.loc, false, flat(value)); break;
    case gl.FLOAT_MAT4: gl.uniformMatrix4fv(u.loc, false, flat(value)); break;
    case gl.FLOAT_MAT3x4: gl.uniformMatrix3x4fv(u.loc, false, flat(value)); break;
    case gl.FLOAT_MAT4x3: gl.uniformMatrix4x3fv(u.loc, false, flat(value)); break;
    default: throw new GLError(`uniform ${name}: type 0x${t.toString(16)}`);
  }
}

function flat(v) {
  if (v instanceof Float32Array) return v;
  if (typeof v === 'number') return [v];
  return Array.from(v, Number);
}
function intv(v) { return Array.from(v, x => (typeof x === 'boolean' ? +x : x | 0)); }
function numbered(src, log) {
  const lines = src.split('\n');
  const bad = new Set([...log.matchAll(/ERROR: \d+:(\d+)/g)].map(m => +m[1]));
  return [...bad].slice(0, 8).map(n => `${n}: ${lines[n - 1]}`).join('\n');
}

// ---------------------------------------------------------------- テクスチャ
const FORMATS = {
  // [内部形式, 形式, 型] … 成分数ごと
  f1: [null, ['R8', 'RED', 'UNSIGNED_BYTE'], ['RG8', 'RG', 'UNSIGNED_BYTE'], ['RGB8', 'RGB', 'UNSIGNED_BYTE'], ['RGBA8', 'RGBA', 'UNSIGNED_BYTE']],
  f2: [null, ['R16F', 'RED', 'HALF_FLOAT'], ['RG16F', 'RG', 'HALF_FLOAT'], ['RGB16F', 'RGB', 'HALF_FLOAT'], ['RGBA16F', 'RGBA', 'HALF_FLOAT']],
  f4: [null, ['R32F', 'RED', 'FLOAT'], ['RG32F', 'RG', 'FLOAT'], ['RGB32F', 'RGB', 'FLOAT'], ['RGBA32F', 'RGBA', 'FLOAT']],
  u1: [null, ['R8UI', 'RED_INTEGER', 'UNSIGNED_BYTE'], ['RG8UI', 'RG_INTEGER', 'UNSIGNED_BYTE'], null, ['RGBA8UI', 'RGBA_INTEGER', 'UNSIGNED_BYTE']],
};

function typedFor(type, data) {
  if (data == null) return null;
  if (ArrayBuffer.isView(data) && !(data instanceof Uint8Array && type !== 'UNSIGNED_BYTE')) {
    if (type === 'FLOAT' && !(data instanceof Float32Array)) return new Float32Array(data.buffer, data.byteOffset, data.byteLength / 4);
    if (type === 'HALF_FLOAT' && !(data instanceof Uint16Array)) return new Uint16Array(data.buffer, data.byteOffset, data.byteLength / 2);
    return data;
  }
  const b = asBytes(data);
  if (type === 'FLOAT') return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
  if (type === 'HALF_FLOAT') return new Uint16Array(b.buffer, b.byteOffset, b.byteLength / 2);
  return b;
}

class TextureBase {
  _params() {
    const gl = this.ctx.gl;
    gl.bindTexture(this.target, this.glo);
  }
  get filter() { return this._filter; }
  set filter([min, mag]) {
    this._filter = [min, mag];
    const gl = this.ctx.gl;
    this._params();
    gl.texParameteri(this.target, gl.TEXTURE_MIN_FILTER, min);
    gl.texParameteri(this.target, gl.TEXTURE_MAG_FILTER, mag);
  }
  set repeat_x(v) { this._params(); this.ctx.gl.texParameteri(this.target, this.ctx.gl.TEXTURE_WRAP_S, v ? this.ctx.gl.REPEAT : this.ctx.gl.CLAMP_TO_EDGE); }
  set repeat_y(v) { this._params(); this.ctx.gl.texParameteri(this.target, this.ctx.gl.TEXTURE_WRAP_T, v ? this.ctx.gl.REPEAT : this.ctx.gl.CLAMP_TO_EDGE); }
  set repeat_z(v) { this._params(); this.ctx.gl.texParameteri(this.target, this.ctx.gl.TEXTURE_WRAP_R, v ? this.ctx.gl.REPEAT : this.ctx.gl.CLAMP_TO_EDGE); }
  set anisotropy(v) {
    const ext = this.ctx.aniso;
    if (!ext) return;
    this._params();
    this.ctx.gl.texParameterf(this.target, ext.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(v, this.ctx.max_anisotropy));
  }
  set compare_func(f) {
    const gl = this.ctx.gl;
    this._params();
    if (!f) { gl.texParameteri(this.target, gl.TEXTURE_COMPARE_MODE, gl.NONE); return; }
    const fn = { '<=': gl.LEQUAL, '<': gl.LESS, '>=': gl.GEQUAL, '>': gl.GREATER, '==': gl.EQUAL, '!=': gl.NOTEQUAL, '0': gl.NEVER, '1': gl.ALWAYS }[f];
    gl.texParameteri(this.target, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
    gl.texParameteri(this.target, gl.TEXTURE_COMPARE_FUNC, fn);
  }
  build_mipmaps(base = 0, max = 1000) {
    const gl = this.ctx.gl;
    this._params();
    gl.texParameteri(this.target, gl.TEXTURE_BASE_LEVEL, base);
    gl.texParameteri(this.target, gl.TEXTURE_MAX_LEVEL, max);
    gl.generateMipmap(this.target);
    this.filter = [LINEAR_MIPMAP_LINEAR, LINEAR];
  }
  use(location = 0) {
    const gl = this.ctx.gl;
    gl.activeTexture(gl.TEXTURE0 + location);
    gl.bindTexture(this.target, this.glo);
    gl.bindSampler(location, null);
  }
  release() { if (this.glo) this.ctx.gl.deleteTexture(this.glo); this.glo = null; }
}

export class Texture extends TextureBase {
  // size = [w, h], components = 1〜4, dtype = 'f1' | 'f2' | 'f4' | 'u1'
  constructor(ctx, size, components, data = null, { dtype = 'f1', alignment = 1, internal = null } = {}) {
    super();
    this.ctx = ctx;
    const gl = ctx.gl;
    this.target = gl.TEXTURE_2D;
    this.size = [size[0], size[1]];
    this.width = size[0]; this.height = size[1];
    this.components = components;
    this.dtype = dtype;
    this.glo = gl.createTexture();
    gl.bindTexture(this.target, this.glo);
    if (internal) {
      this.fmt = internal;
    } else {
      const f = FORMATS[dtype][components];
      if (!f) throw new GLError(`texture ${dtype}x${components}`);
      this.fmt = f.map(k => gl[k]);
    }
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, alignment);
    gl.texImage2D(this.target, 0, this.fmt[0], size[0], size[1], 0, this.fmt[1], this.fmt[2],
      typedFor(internal ? 'X' : FORMATS[dtype][components][2], data));
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    this.filter = [LINEAR, LINEAR];
  }
  write(data, viewport = null, { alignment = 1, level = 0 } = {}) {
    const gl = this.ctx.gl;
    this._params();
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, alignment);
    const [x, y, w, h] = viewport ? (viewport.length === 2 ? [0, 0, ...viewport] : viewport)
      : [0, 0, this.width >> level || 1, this.height >> level || 1];
    gl.texSubImage2D(this.target, level, x, y, w, h, this.fmt[1], this.fmt[2], typedFor(FORMATS[this.dtype][this.components][2], data));
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
  }
}

export class DepthTexture extends TextureBase {
  constructor(ctx, size) {
    super();
    this.ctx = ctx;
    const gl = ctx.gl;
    this.target = gl.TEXTURE_2D;
    this.size = [size[0], size[1]];
    this.width = size[0]; this.height = size[1];
    this.depth = true;
    this.glo = gl.createTexture();
    gl.bindTexture(this.target, this.glo);
    gl.texStorage2D(this.target, 1, gl.DEPTH_COMPONENT24, size[0], size[1]);
    this.filter = [LINEAR, LINEAR];
    this.compare_func = '<=';
    this.repeat_x = this.repeat_y = false;
  }
}

export class Texture3D extends TextureBase {
  constructor(ctx, size, components, data = null, { dtype = 'f1', alignment = 1 } = {}) {
    super();
    this.ctx = ctx;
    const gl = ctx.gl;
    this.target = gl.TEXTURE_3D;
    this.size = [...size];
    this.components = components; this.dtype = dtype;
    this.glo = gl.createTexture();
    gl.bindTexture(this.target, this.glo);
    const f = FORMATS[dtype][components].map(k => gl[k]);
    this.fmt = f;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, alignment);
    gl.texImage3D(this.target, 0, f[0], size[0], size[1], size[2], 0, f[1], f[2], typedFor(FORMATS[dtype][components][2], data));
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    this.filter = [LINEAR, LINEAR];
  }
}

export class TextureArray extends TextureBase {
  constructor(ctx, size, components, data = null, { dtype = 'f1', alignment = 1 } = {}) {
    super();
    this.ctx = ctx;
    const gl = ctx.gl;
    this.target = gl.TEXTURE_2D_ARRAY;
    this.size = [...size];
    this.components = components; this.dtype = dtype;
    this.glo = gl.createTexture();
    gl.bindTexture(this.target, this.glo);
    const f = FORMATS[dtype][components].map(k => gl[k]);
    this.fmt = f;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, alignment);
    gl.texImage3D(this.target, 0, f[0], size[0], size[1], size[2], 0, f[1], f[2], typedFor(FORMATS[dtype][components][2], data));
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    this.filter = [LINEAR, LINEAR];
  }
}

// 同じテクスチャを別の読み方で使うための sampler（moderngl の ctx.sampler）
export class Sampler {
  constructor(ctx, texture, { filter = [LINEAR, LINEAR], compare_func = '', repeat_x = true, repeat_y = true } = {}) {
    this.ctx = ctx;
    this.texture = texture;
    const gl = ctx.gl;
    this.glo = gl.createSampler();
    gl.samplerParameteri(this.glo, gl.TEXTURE_MIN_FILTER, filter[0]);
    gl.samplerParameteri(this.glo, gl.TEXTURE_MAG_FILTER, filter[1]);
    gl.samplerParameteri(this.glo, gl.TEXTURE_WRAP_S, repeat_x ? gl.REPEAT : gl.CLAMP_TO_EDGE);
    gl.samplerParameteri(this.glo, gl.TEXTURE_WRAP_T, repeat_y ? gl.REPEAT : gl.CLAMP_TO_EDGE);
    gl.samplerParameteri(this.glo, gl.TEXTURE_COMPARE_MODE, compare_func ? gl.COMPARE_REF_TO_TEXTURE : gl.NONE);
  }
  use(location = 0) {
    const gl = this.ctx.gl;
    gl.activeTexture(gl.TEXTURE0 + location);
    gl.bindTexture(this.texture.target, this.texture.glo);
    gl.bindSampler(location, this.glo);
  }
  clear(location = 0) { this.ctx.gl.bindSampler(location, null); }
  release() { if (this.glo) this.ctx.gl.deleteSampler(this.glo); this.glo = null; }
}

export class Renderbuffer {
  constructor(ctx, size, components, { samples = 0, dtype = 'f1', depth = false } = {}) {
    this.ctx = ctx;
    const gl = ctx.gl;
    this.size = [size[0], size[1]];
    this.depth = depth;
    this.samples = samples;
    this.glo = gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER, this.glo);
    const fmt = depth ? gl.DEPTH_COMPONENT24 : gl[FORMATS[dtype][components][0]];
    for (let k = 0; k < 16 && gl.getError(); k++);     // ほかの処理の古いエラーを読み捨てる
    if (samples > 0) gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, fmt, size[0], size[1]);
    else gl.renderbufferStorage(gl.RENDERBUFFER, fmt, size[0], size[1]);
    const err = gl.getError();
    if (err) { gl.deleteRenderbuffer(this.glo); throw new GLError('renderbuffer 0x' + err.toString(16)); }
  }
  release() { if (this.glo) this.ctx.gl.deleteRenderbuffer(this.glo); this.glo = null; }
}

// ---------------------------------------------------------------- フレームバッファ
export class Framebuffer {
  constructor(ctx, colors = [], depth = null, screen = false) {
    this.ctx = ctx;
    const gl = ctx.gl;
    this.colors = colors;
    this.depthAttachment = depth;
    this._color_mask = null;
    this._depth_mask = true;
    if (screen) {
      this.glo = null;
      this.size = [gl.drawingBufferWidth, gl.drawingBufferHeight];
      this.screen = true;
      return;
    }
    this.glo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.glo);
    colors.forEach((c, i) => attach(gl, gl.COLOR_ATTACHMENT0 + i, c));
    if (depth) attach(gl, gl.DEPTH_ATTACHMENT, depth);
    const first = colors[0] || depth;
    this.size = [...first.size].slice(0, 2);
    this.drawBuffers = colors.map((_, i) => gl.COLOR_ATTACHMENT0 + i);
    gl.drawBuffers(this.drawBuffers.length ? this.drawBuffers : [gl.NONE]);
    if (!colors.length) gl.readBuffer(gl.NONE);
    const st = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    gl.bindFramebuffer(gl.FRAMEBUFFER, ctx._fbo ? ctx._fbo.glo : null);
    if (st !== gl.FRAMEBUFFER_COMPLETE) { gl.deleteFramebuffer(this.glo); throw new GLError('framebuffer 0x' + st.toString(16)); }
    this.viewport = [0, 0, this.size[0], this.size[1]];
  }
  get width() { return this.size[0]; }
  get height() { return this.size[1]; }
  use() {
    const ctx = this.ctx, gl = ctx.gl;
    if (this.screen) this.size = [gl.drawingBufferWidth, gl.drawingBufferHeight];
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.glo);
    ctx._fbo = this;
    const vp = this.screen ? [0, 0, this.size[0], this.size[1]] : this.viewport;
    ctx.viewport = vp;
    this._applyMasks();
  }
  _applyMasks() {
    const gl = this.ctx.gl;
    const m = this._color_mask;
    if (!m) {
      gl.colorMask(true, true, true, true);
      if (!this.screen && this.drawBuffers.length) gl.drawBuffers(this.drawBuffers);
    } else if (Array.isArray(m[0])) {
      // 成分ごとの書き込み: WebGL2 には描き込み先ごとのマスクがないので、全部止める先は描画先から外す
      gl.colorMask(...m[0]);
      gl.drawBuffers(this.drawBuffers.map((b, i) => (m[i] && m[i].some(Boolean)) ? b : gl.NONE));
    } else {
      gl.colorMask(...m);
      if (!this.screen && this.drawBuffers.length) gl.drawBuffers(this.drawBuffers);
    }
    gl.depthMask(this._depth_mask);
  }
  set color_mask(m) { this._color_mask = m; if (this.ctx._fbo === this) this._applyMasks(); }
  get color_mask() { return this._color_mask; }
  set depth_mask(v) { this._depth_mask = !!v; if (this.ctx._fbo === this) this.ctx.gl.depthMask(this._depth_mask); }
  get depth_mask() { return this._depth_mask; }
  // clear(r, g, b, a, depth=) … 引数の書き方は moderngl と同じ
  clear(r = 0, g = 0, b = 0, a = 0, { depth = 1.0, color = true, viewport = null } = {}) {
    const ctx = this.ctx, gl = ctx.gl;
    const prev = ctx._fbo;
    if (prev !== this) { gl.bindFramebuffer(gl.FRAMEBUFFER, this.glo); }
    gl.colorMask(true, true, true, true);
    gl.depthMask(true);
    gl.disable(gl.SCISSOR_TEST);
    if (viewport) { gl.enable(gl.SCISSOR_TEST); gl.scissor(...viewport); }
    if (!this.screen && this.drawBuffers.length) gl.drawBuffers(this.drawBuffers);
    if (this.screen || this.colors.length) {
      if (this.colors.length > 1 || this.colors.some(c => c.dtype === 'u1')) {
        this.colors.forEach((c, i) => {
          if (c.dtype === 'u1') gl.clearBufferuiv(gl.COLOR, i, new Uint32Array([r, g, b, a]));
          else gl.clearBufferfv(gl.COLOR, i, [r, g, b, a]);
        });
        if (depth !== null && this.depthAttachment) gl.clearBufferfv(gl.DEPTH, 0, [depth]);
      } else {
        gl.clearColor(r, g, b, a);
        gl.clearDepth(depth === null ? 1 : depth);
        gl.clear((color ? gl.COLOR_BUFFER_BIT : 0) | (depth !== null && (this.depthAttachment || this.screen) ? gl.DEPTH_BUFFER_BIT : 0));
      }
    } else if (depth !== null) {
      gl.clearDepth(depth);
      gl.clear(gl.DEPTH_BUFFER_BIT);
    }
    if (viewport) gl.disable(gl.SCISSOR_TEST);
    if (prev !== this) gl.bindFramebuffer(gl.FRAMEBUFFER, prev ? prev.glo : null);
    if (prev) prev._applyMasks();
  }
  read({ components = 4, viewport = null, dtype = 'f1' } = {}) {
    const gl = this.ctx.gl;
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.glo);
    const [x, y, w, h] = viewport || [0, 0, this.size[0], this.size[1]];
    const out = dtype === 'f4' ? new Float32Array(w * h * 4) : new Uint8Array(w * h * 4);
    gl.readPixels(x, y, w, h, gl.RGBA, dtype === 'f4' ? gl.FLOAT : gl.UNSIGNED_BYTE, out);
    return out;
  }
  release() { if (this.glo) this.ctx.gl.deleteFramebuffer(this.glo); this.glo = null; }
}

function attach(gl, point, obj) {
  if (obj instanceof Renderbuffer) gl.framebufferRenderbuffer(gl.FRAMEBUFFER, point, gl.RENDERBUFFER, obj.glo);
  else gl.framebufferTexture2D(gl.FRAMEBUFFER, point, gl.TEXTURE_2D, obj.glo, 0);
}

// ---------------------------------------------------------------- 頂点配列
export class VertexArray {
  constructor(ctx, program, content = [], { index_buffer = null, index_element_size = 4, skip_errors = false } = {}) {
    this.ctx = ctx;
    this.program = program;
    const gl = ctx.gl;
    this.glo = gl.createVertexArray();
    gl.bindVertexArray(this.glo);
    this.vertices = 0;
    this.instances = 0;
    for (const [buf, fmt, ...names] of content) {
      const f = parseFormat(fmt);
      gl.bindBuffer(gl.ARRAY_BUFFER, buf.glo);
      let off = 0, k = 0;
      for (const it of f.items) {
        if (it.skip) { off += it.skip; continue; }
        const name = names[k++];
        const a = program.attributes.get(name);
        if (a) {
          // mat などで複数の場所を使う属性は 4 成分ずつ
          gl.enableVertexAttribArray(a.loc);
          if (it.int) gl.vertexAttribIPointer(a.loc, it.size, it.type, f.stride, off);
          else gl.vertexAttribPointer(a.loc, it.size, it.type, it.norm, f.stride, off);
          gl.vertexAttribDivisor(a.loc, f.divisor);
        } else if (!skip_errors && name != null && !program.has(name)) {
          // moderngl は知らない名前でエラーになる。移植の書き間違いを見つけやすいよう警告する
          console.warn(`${program.name}: attribute ${name} not found`);
        }
        off += it.bytes;
      }
      const n = Math.floor(buf.size / Math.max(f.stride, 1));
      if (f.divisor) this.instances = n; else this.vertices = n;
    }
    if (index_buffer) {
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, index_buffer.glo);
      this.indexType = { 1: gl.UNSIGNED_BYTE, 2: gl.UNSIGNED_SHORT, 4: gl.UNSIGNED_INT }[index_element_size];
      this.indexSize = index_element_size;
      this.vertices = Math.floor(index_buffer.size / index_element_size);
    }
    this.index_buffer = index_buffer;
    gl.bindVertexArray(null);
  }
  render(mode = TRIANGLES, { vertices = -1, first = 0, instances = -1 } = {}) {
    const ctx = this.ctx, gl = ctx.gl;
    if (!this.program.activate()) return false;
    gl.bindVertexArray(this.glo);
    const n = vertices < 0 ? this.vertices - (this.index_buffer ? first : 0) : vertices;
    if (n <= 0) { gl.bindVertexArray(null); return true; }
    const inst = instances < 0 ? (this.instances || 1) : instances;
    const instanced = instances >= 0 || this.instances > 0;
    if (this.index_buffer) {
      if (instanced) gl.drawElementsInstanced(mode, n, this.indexType, first * this.indexSize, inst);
      else gl.drawElements(mode, n, this.indexType, first * this.indexSize);
    } else if (instanced) gl.drawArraysInstanced(mode, first, n, inst);
    else gl.drawArrays(mode, first, n);
    gl.bindVertexArray(null);
    return true;
  }
  release() { if (this.glo) this.ctx.gl.deleteVertexArray(this.glo); this.glo = null; }
}

// ---------------------------------------------------------------- コンテキスト
export class Context {
  constructor(canvas, opts = {}) {
    const gl = canvas.getContext('webgl2', { antialias: false, depth: true, alpha: false, premultipliedAlpha: false,
      preserveDrawingBuffer: false, powerPreference: 'high-performance', ...opts });
    if (!gl) throw new GLError('WebGL2 が使えません');
    this.gl = gl;
    this.canvas = canvas;
    this.cbf = gl.getExtension('EXT_color_buffer_float');
    gl.getExtension('EXT_color_buffer_half_float');
    gl.getExtension('OES_texture_float_linear');
    this.s3tc = gl.getExtension('WEBGL_compressed_texture_s3tc');
    this.aniso = gl.getExtension('EXT_texture_filter_anisotropic');
    this.max_anisotropy = this.aniso ? gl.getParameter(this.aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT) : 1;
    this.max_samples = gl.getParameter(gl.MAX_SAMPLES);
    this.max_texture_size = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    this.info = { GL_MAX_TEXTURE_SIZE: this.max_texture_size, GL_RENDERER: gl.getParameter(gl.RENDERER) };
    this.screen = new Framebuffer(this, [], null, true);
    this._fbo = this.screen;
    this._prog = null;
    this._pending = new Set();
    this.parallel = gl.getExtension('KHR_parallel_shader_compile');
    this._flags = 0;
    this._blend = DEFAULT_BLENDING;
    this._offset = [0, 0];
    this._viewport = [0, 0, 1, 1];
    gl.blendFunc(SRC_ALPHA, ONE_MINUS_SRC_ALPHA);
    gl.depthFunc(gl.LESS);
  }
  // 型ごとの空のテクスチャを 24～30 番に置く（一度だけ）→ Map(sampler の型 → 番号)
  _dummy_units() {
    if (this._dummies) return this._dummies;
    const gl = this.gl, m = new Map();
    const make = (unit, target, types, init) => {
      const t = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(target, t);
      init(target);
      gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      for (const ty of types) m.set(ty, unit);
    };
    const px = new Uint8Array(4);
    make(24, gl.TEXTURE_2D, [gl.SAMPLER_2D], t => gl.texImage2D(t, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, px));
    make(25, gl.TEXTURE_2D, [gl.SAMPLER_2D_SHADOW], t => {
      gl.texImage2D(t, 0, gl.DEPTH_COMPONENT24, 1, 1, 0, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, new Uint32Array([0xffffffff]));
      gl.texParameteri(t, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
    });
    make(26, gl.TEXTURE_3D, [gl.SAMPLER_3D], t => gl.texImage3D(t, 0, gl.RGBA8, 1, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, px));
    make(27, gl.TEXTURE_2D_ARRAY, [gl.SAMPLER_2D_ARRAY], t => gl.texImage3D(t, 0, gl.RGBA8, 1, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, px));
    make(28, gl.TEXTURE_2D, [gl.UNSIGNED_INT_SAMPLER_2D], t => gl.texImage2D(t, 0, gl.RGBA8UI, 1, 1, 0, gl.RGBA_INTEGER, gl.UNSIGNED_BYTE, px));
    make(29, gl.TEXTURE_2D, [gl.INT_SAMPLER_2D], t => gl.texImage2D(t, 0, gl.RGBA8I, 1, 1, 0, gl.RGBA_INTEGER, gl.BYTE, new Int8Array(4)));
    make(30, gl.TEXTURE_CUBE_MAP, [gl.SAMPLER_CUBE], t => {
      for (let f = 0; f < 6; f++) gl.texImage2D(gl.TEXTURE_CUBE_MAP_POSITIVE_X + f, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, px);
    });
    gl.activeTexture(gl.TEXTURE0);
    return (this._dummies = m);
  }
  program({ vertex_shader, fragment_shader, name = '', specialize = [] }) {
    return new Program(this, vertex_shader, fragment_shader, name, specialize);
  }
  // コンパイル待ちの変種のうち、終わったものを片づける。→ (prog, variant) の準備ができたか
  _poll(prog, v) {
    const gl = this.gl;
    if (this.parallel && !gl.getProgramParameter(v.glo, this.parallel.COMPLETION_STATUS_KHR)) return false;
    prog._finish(v);
    for (const item of this._pending) if (item[1] === v) this._pending.delete(item);
    return v.ready;
  }
  // 裏で進んでいるコンパイルの数（終わったものは片づける）
  pendingPrograms() {
    for (const [prog, v] of [...this._pending]) if (!v.ready && !v.broken) this._poll(prog, v);
    for (const item of [...this._pending]) if (item[1].ready || item[1].broken) this._pending.delete(item);
    return this._pending.size;
  }
  buffer(data = null, opts = {}) { return new Buffer(this, data, opts); }
  index_buffer(data) { return new Buffer(this, data, { index: true }); }
  texture(size, components, data = null, opts = {}) { return new Texture(this, size, components, data, opts); }
  texture3d(size, components, data = null, opts = {}) { return new Texture3D(this, size, components, data, opts); }
  texture_array(size, components, data = null, opts = {}) { return new TextureArray(this, size, components, data, opts); }
  depth_texture(size) { return new DepthTexture(this, size); }
  renderbuffer(size, components = 4, opts = {}) { return new Renderbuffer(this, size, components, opts); }
  depth_renderbuffer(size, { samples = 0 } = {}) { return new Renderbuffer(this, size, 1, { samples, depth: true }); }
  framebuffer(colors = [], depth = null) { return new Framebuffer(this, Array.isArray(colors) ? colors : [colors], depth); }
  sampler(opts) { return new Sampler(this, opts.texture, opts); }
  vertex_array(program, content, opts = {}) { return new VertexArray(this, program, content, opts); }
  enable(flags) { this._setFlags(this._flags | flags); }
  disable(flags) { this._setFlags(this._flags & ~flags); }
  enable_only(flags) { this._setFlags(flags); }
  _setFlags(f) {
    const gl = this.gl;
    const sw = (bit, cap) => { if ((f & bit) !== (this._flags & bit)) (f & bit ? gl.enable(cap) : gl.disable(cap)); };
    sw(BLEND, gl.BLEND); sw(DEPTH_TEST, gl.DEPTH_TEST); sw(CULL_FACE, gl.CULL_FACE); sw(RASTERIZER_DISCARD, gl.RASTERIZER_DISCARD);
    this._flags = f;
  }
  get blend_func() { return this._blend; }
  set blend_func(v) {
    this._blend = v;
    if (v.length === 4) this.gl.blendFuncSeparate(...v); else this.gl.blendFunc(v[0], v[1]);
  }
  set blend_equation(v) { this.gl.blendEquation(Array.isArray(v) ? v[0] : v); }
  get polygon_offset() { return this._offset; }
  set polygon_offset([f, u]) {
    const gl = this.gl;
    this._offset = [f, u];
    if (f || u) { gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(f, u); } else gl.disable(gl.POLYGON_OFFSET_FILL);
  }
  get viewport() { return this._viewport; }
  set viewport(v) { this._viewport = [...v]; this.gl.viewport(...v); }
  set depth_func(f) {
    const gl = this.gl;
    gl.depthFunc({ '<=': gl.LEQUAL, '<': gl.LESS, '>=': gl.GEQUAL, '>': gl.GREATER, '==': gl.EQUAL, '1': gl.ALWAYS }[f]);
  }
  set front_face(v) { this.gl.frontFace(v === 'cw' ? this.gl.CW : this.gl.CCW); }
  set cull_face(v) { this.gl.cullFace(v === 'front' ? this.gl.FRONT : v === 'front_and_back' ? this.gl.FRONT_AND_BACK : this.gl.BACK); }
  // マルチサンプルの絵を普通の絵にまとめる（色はすべての描き込み先、奥行きも）
  copy_framebuffer(dst, src) {
    const gl = this.gl;
    const [w, h] = src.size;
    const [dw, dh] = dst.size;
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, src.glo);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, dst.glo);
    const n = Math.min(src.colors.length || 1, dst.screen ? 1 : dst.colors.length);
    gl.colorMask(true, true, true, true);
    gl.depthMask(true);
    for (let i = 0; i < n; i++) {
      if (!src.screen) gl.readBuffer(gl.COLOR_ATTACHMENT0 + i);
      if (!dst.screen) gl.drawBuffers(dst.colors.map((_, k) => (k === i ? gl.COLOR_ATTACHMENT0 + i : gl.NONE)));
      gl.blitFramebuffer(0, 0, w, h, 0, 0, dw, dh, gl.COLOR_BUFFER_BIT, gl.NEAREST);
    }
    if (src.depthAttachment && dst.depthAttachment) gl.blitFramebuffer(0, 0, w, h, 0, 0, dw, dh, gl.DEPTH_BUFFER_BIT, gl.NEAREST);
    if (!dst.screen) gl.drawBuffers(dst.drawBuffers);
    if (!src.screen && src.colors.length) gl.readBuffer(gl.COLOR_ATTACHMENT0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._fbo ? this._fbo.glo : null);
    if (this._fbo) this._fbo._applyMasks();
  }
  finish() { this.gl.finish(); }
  get error() { const e = this.gl.getError(); return e ? '0x' + e.toString(16) : 'GL_NO_ERROR'; }
}
