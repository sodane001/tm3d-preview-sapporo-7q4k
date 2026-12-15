// export/pack.py で書き出したデータ（data/index.json と *.bin）を読む。
//
//   await bake.open('data/', progress)       // main グループをダウンロード
//   bake.array('foliage.template.pine.pos')   // → NDArray { data: TypedArray, shape: [..], dtype }
//   bake.json('map.meta')                     // → JSON の値
//   await bake.bytes('textures.12')           // → Uint8Array（圧縮を戻したもの）
//   await bake.need('walk')                   // ほかのグループを使う前にダウンロード
//
// 配列は取り出すときに gzip を戻す（同じキーは 1 度だけ）。

export class NDArray {
  constructor(data, shape, dtype) { this.data = data; this.shape = shape; this.dtype = dtype; }
  get length() { return this.shape[0] ?? 0; }
  get size() { return this.data.length; }
  // 2 次元配列の i 行目（コピーしない）
  row(i) { const w = this.shape.slice(1).reduce((a, b) => a * b, 1); return this.data.subarray(i * w, (i + 1) * w); }
  get(...ix) {
    let o = 0;
    for (let k = 0; k < this.shape.length; k++) o = o * this.shape[k] + (ix[k] ?? 0);
    return this.data[o];
  }
}

const CTORS = { f4: Float32Array, f8: Float64Array, u1: Uint8Array, i1: Int8Array, u2: Uint16Array, i2: Int16Array,
  u4: Uint32Array, i4: Int32Array, f2: Uint16Array };

async function gunzip(u8) {
  const stream = new Blob([u8]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

class Bake {
  constructor() {
    this.base = '';
    this.index = null;
    this.files = new Map();      // ファイル名 → Uint8Array
    this.loading = new Map();    // グループ → Promise
    this.cache = new Map();
    this.ready = new Map();
  }

  async open(base, progress = () => {}) {
    this.base = base;
    this.index = await (await fetch(base + 'index.json', { cache: 'no-store' })).json();
    await this.need('main', progress);
  }

  has(key) { return !!this.index.items[key]; }
  keys(prefix = '') { return Object.keys(this.index.items).filter(k => k.startsWith(prefix)); }
  groupSize(group) { return (this.index.groups[group] || []).reduce((s, f) => s + f.n, 0); }

  // グループのファイルをすべてダウンロードする（progress(読んだ量, 全体)）
  need(group, progress = () => {}) {
    if (!this.loading.has(group)) {
      const files = this.index.groups[group] || [];
      const total = files.reduce((s, f) => s + f.n, 0);
      let got = 0;
      const p = Promise.all(files.map(async f => {
        const r = await fetch(this.base + f.f + '?v=' + (this.index.version || ''));
        if (!r.ok) throw new Error(`${f.f}: HTTP ${r.status}`);
        const buf = new Uint8Array(f.n);
        let o = 0;
        const reader = r.body.getReader();
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          buf.set(value, o);
          o += value.length;
          got += value.length;
          progress(got, total);
        }
        this.files.set(f.f, buf);
      }));
      this.loading.set(group, p);
    }
    return this.loading.get(group);
  }

  _raw(it) {
    const f = this.files.get(it.f);
    if (!f) throw new Error(`データ ${it.f} がまだ読み込まれていません`);
    return f.subarray(it.o, it.o + it.n);
  }

  json(key, fallback = undefined) {
    const it = this.index.items[key];
    if (!it) { if (fallback !== undefined) return fallback; throw new Error('no key ' + key); }
    return it.v;
  }

  async bytes(key) {
    const it = this.index.items[key];
    if (!it) throw new Error('no key ' + key);
    const raw = this._raw(it);
    return it.z ? gunzip(raw) : raw;
  }

  // 配列を取り出す（keep=false なら、取り出したあとファイル側の圧縮データは参照しない）
  async array(key) {
    if (this.cache.has(key)) return this.cache.get(key);
    const it = this.index.items[key];
    if (!it) throw new Error('no key ' + key);
    if (it.t !== 'a') throw new Error(key + ' is not an array');
    const p = (async () => {
      const raw = it.z ? await gunzip(this._raw(it)) : this._raw(it).slice();
      const C = CTORS[it.dtype];
      return new NDArray(new C(raw.buffer, raw.byteOffset, raw.byteLength / C.BYTES_PER_ELEMENT), it.shape, it.dtype);
    })();
    this.cache.set(key, p);
    return p;
  }

  // prefix で始まる配列をまとめて展開しておく（そのあと arr() で同期的に取り出せる）
  async preload(...prefixes) {
    const items = this.index.items;
    const loaded = new Set();
    for (const [g, files] of Object.entries(this.index.groups)) if (files.every(f => this.files.has(f.f))) loaded.add(g);
    const fileGroup = f => f.split('.')[0];
    const keys = Object.keys(items).filter(k => (items[k].t === 'a' || items[k].t === 'b') && prefixes.some(p => k.startsWith(p))
      && loaded.has(fileGroup(items[k].f)) && !this.ready.has(k));
    const out = await Promise.all(keys.map(k => (items[k].t === 'a' ? this.array(k) : this.bytes(k))));
    keys.forEach((k, i) => this.ready.set(k, out[i]));
  }
  // preload 済みの配列（なければ例外。fallback を渡せばそれを返す）
  arr(key, fallback = undefined) {
    const v = this.ready.get(key);
    if (v === undefined) { if (fallback !== undefined) return fallback; throw new Error('not preloaded: ' + key); }
    return v;
  }

  // pack.put_tree で入れた入れ子の値を組み立てる（中の配列は preload 済みであること）。
  // Python の dict は、キーが文字列か数値なら普通のオブジェクトになる（タプルのキーは "a,b" の文字列）。
  // クラスの値（例: Collision）は、属性を持つオブジェクトに $class = クラス名 を付けたもの。
  tree(key, fallback = undefined) {
    const it = this.index.items[key];
    if (!it) { if (fallback !== undefined) return fallback; throw new Error('no key ' + key); }
    const build = v => {
      if (v === null || typeof v !== 'object') return v;
      if (Array.isArray(v)) return v.map(build);
      if ('$a' in v) return this.arr(v.$a);
      if ('$b' in v) return this.ready.get(v.$b) ?? null;
      if ('$d' in v) {
        const o = {};
        if (v.$o) o.$class = v.$o;
        for (const [k, x] of v.$d) o[Array.isArray(k) ? k.join(',') : k] = build(x);
        return o;
      }
      return v;
    };
    return build(it.v);
  }

  forget(key) { this.cache.delete(key); this.ready.delete(key); }
  // グループのファイルを手放す（GPU へ送り終えたあとのメモリを空ける）
  drop(group) {
    // 展開済みの配列（preload したもの）は残す。圧縮されたままのファイルだけを手放す
    for (const f of this.index.groups[group] || []) this.files.delete(f.f);
  }
}

export const bake = new Bake();
