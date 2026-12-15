// 歩行モードの当たり判定（native/collide.py の実行時の部分）。
//
// 地図のメッシュから「壁」（立った面を真上から見た線分）と「床」（上に乗れる面）を取り出す処理（_walls_of・
// mesh_parts・assemble）は Python の書き出し側で済ませ、export/bakes/collide.py が map.coll として渡す。
//   const coll = Collision.from_tree(bake.tree('map.coll'), r.map.heightfields)   // （'walk' グループを need・preload してから）
//   coll.bank_scale = …; coll.water_block = …;     // Renderer._coll と同じく毎フレーム決める
//   [x, z] = coll.move(x0, z0, x1, z1, feet, raised)
//   coll.floor(x, z, top)  → 高さ（number）か null
//   coll.blocked(x, z, feet) → bool
//
// Python との違い:
// - 戻り値のタプルは配列（move → [x, z]、_candidates → [W (Float64Array n×6), one (Uint8Array), pad (Float64Array)] か null）。
// - マスの索引は [keys (Float64Array: (ix + 2^20) * 2^22 + (iz + 2^20)), start (Int32Array), item (Int32Array)]
//   （Python の ukey は int64 なので、書き出しでは kx・kz に分けて渡し、from_tree で戻す）。
// - numpy で float32 のまま計算している所（floor・_candidates の高さの比べ方・ground_fn）は Math.fround で同じ丸めにする。
//   move・blocked は Python と同じく float64。np.hypot と Math.hypot は最後の 1 ビットが違うことがある。
//
// 座標は描画と同じ（x = 東, y = 上, z = 南）。

export const CELL = 4.0;            // マスの大きさ（m）
export const RADIUS = 0.32;         // 体の半径
export const BODY = 1.7;            // 体の高さ
export const STEP = 0.32;           // またいで越えられる段の高さ
export const REACH = 3.6;
export const WALL_NY = 0.5;
export const SOLID_LAYERS = [1, 5, 6, 9, 10, 11];
export const FLOOR_LAYERS = [6, 9];
export const WATER_MAT = 15;
export const BANK_PAD = 0.38;       // 雪山の尾根の線から、この幅までは入れない
export const CHUNK = 400000;
export const THIN = [5, 10, 11];

const f = Math.fround;
const OFF = 1 << 20, SH = 4194304;  // 2^22

const f32 = a => (a instanceof Float32Array ? a : Float32Array.from(a));
const dataOf = a => (a && a.data !== undefined && a.shape !== undefined ? a.data : a);

// ---------------------------------------------------------------- 地面の高さ
// 標高の格子 [[[x0, y0, x1, y1], h (NDArray (ny, nx))], …] → g(x, z)（Renderer.height_at と同じ補間、結果は float32）。
// x・z が配列なら Float32Array を返す。
export function ground_fn(heightfields) {
  const hfs = (heightfields || []).map(([b, h]) => {
    const shape = h.shape;
    return { b: Array.from(b, Number), h: f32(dataOf(h)), ny: shape[0], nx: shape[1] };
  });

  function sample(hf, x, y) {
    const [x0, y0, x1, y1] = hf.b, { h, nx, ny } = hf;
    const fx = Math.min((x - x0) / (x1 - x0) * (nx - 1), nx - 1.001);
    const fy = Math.min((y - y0) / (y1 - y0) * (ny - 1), ny - 1.001);
    const c = Math.max(Math.trunc(fx), 0), r = Math.max(Math.trunc(fy), 0);
    const tx = f(fx - c), ty = f(fy - r);
    const ux = f(1 - tx), uy = f(1 - ty);
    const a = f(f(h[r * nx + c] * ux) * uy), b = f(f(h[r * nx + c + 1] * tx) * uy);
    const cc = f(f(h[(r + 1) * nx + c] * ux) * ty), d = f(f(h[(r + 1) * nx + c + 1] * tx) * ty);
    return f(f(f(a + b) + cc) + d);
  }

  function g1(x, z) {
    const y = -z;
    if (!hfs.length) return 0;
    for (const hf of hfs) {
      const b = hf.b;
      if (x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]) return sample(hf, x, y);
    }
    const hf = hfs[0], b = hf.b;
    return sample(hf, Math.min(Math.max(x, b[0]), b[2]), Math.min(Math.max(y, b[1]), b[3]));
  }

  return (x, z) => {
    if (typeof x === 'number') return g1(x, z);
    const out = new Float32Array(x.length);
    for (let i = 0; i < x.length; i++) out[i] = g1(x[i], z[i]);
    return out;
  };
}

// ---------------------------------------------------------------- マスの索引
// 書き出しの形 [kx, kz, start, item]（または Python と同じ [ukey, start, item]）→ [keys, start, item]
export function make_index(t) {
  if (!t) return [new Float64Array(0), new Int32Array(1), new Int32Array(0)];
  const a = t.map(dataOf);
  if (a.length === 4) {
    const [kx, kz, start, item] = a;
    const keys = new Float64Array(kx.length);
    for (let i = 0; i < keys.length; i++) keys[i] = kx[i] * SH + kz[i];
    return [keys, Int32Array.from(start), Int32Array.from(item)];
  }
  return [Float64Array.from(a[0], Number), Int32Array.from(a[1], Number), Int32Array.from(a[2])];
}

function searchsorted(a, k) {
  let lo = 0, hi = a.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (a[m] < k) lo = m + 1; else hi = m; }
  return lo;
}

// (x, z) のまわり pad に重なるマスに登録された物の番号（Int32Array）か null
export function _lookup(index, x, z, pad) {
  const [ukey, start, item] = index;
  if (ukey.length === 0) return null;
  const ix0 = Math.floor((x - pad) / CELL), ix1 = Math.floor((x + pad) / CELL);
  const iz0 = Math.floor((z - pad) / CELL), iz1 = Math.floor((z + pad) / CELL);
  const out = [];
  let n = 0;
  for (let ix = ix0; ix <= ix1; ix++) {
    for (let iz = iz0; iz <= iz1; iz++) {
      const k = (ix + OFF) * SH + (iz + OFF);
      const i = searchsorted(ukey, k);
      if (i < ukey.length && ukey[i] === k) { const s = item.subarray(start[i], start[i + 1]); out.push(s); n += s.length; }
    }
  }
  if (!out.length) return null;
  if (out.length === 1) return out[0];
  const r = new Int32Array(n);
  let o = 0;
  for (const s of out) { r.set(s, o); o += s.length; }
  return r;
}

// ---------------------------------------------------------------- 当たり判定
export class Collision {
  constructor() {
    this.walls = new Float32Array(0);      // n×8: ax, az, bx, bz, nx, nz, y0, y1
    this.one = new Uint8Array(0);          // 表からだけ当たる壁（建物）
    this.windex = make_index(null);
    this.floors = new Float32Array(0);     // n×9: 三角形の 3 頂点（x, y, z）
    this.findex = this.windex;
    this.bank = new Float32Array(0);       // n×6: 雪山の尾根 ax, az, bx, bz, 足元の高さ, 山の高さ
    this.bindex = this.windex;
    this.bank_scale = 0.0;                 // 雪山の高さの倍率（0 = 雪山なし）
    this.mat = null;                       // 地面の材質（Uint8Array）と大きさ
    this.mat_w = 0;
    this.mat_h = 0;
    this.mat_b = [0.0, 0.0, 1.0, 1.0];
    this.water_block = true;
    this.ground = null;
    this.stats = {};
  }

  // bake.tree('map.coll') の値 → Collision。null なら null
  static from_tree(obj, heightfields = null) {
    if (!obj) return null;
    const C = new Collision();
    C.walls = f32(dataOf(obj.walls) || []);
    C.one = Uint8Array.from(dataOf(obj.one) || []);
    C.windex = make_index(obj.windex);
    C.floors = f32(dataOf(obj.floors) || []);
    C.findex = make_index(obj.findex);
    C.bank = f32(dataOf(obj.bank) || []);
    C.bindex = make_index(obj.bindex);
    C.bank_scale = +(obj.bank_scale || 0);
    C.water_block = obj.water_block !== false;
    if (obj.mat) {
      C.mat = Uint8Array.from(dataOf(obj.mat));
      [C.mat_h, C.mat_w] = obj.mat.shape;
      C.mat_b = Array.from(obj.mat_b, Number);
    }
    C.stats = obj.stats || {};
    C.ground = ground_fn(heightfields);
    return C;
  }

  get nwalls() { return this.walls.length / 8; }

  // ------------------------------------------------------------ 問い合わせ
  is_water(x, z) {
    if (this.mat === null) return false;
    const [x0, y0, x1, y1] = this.mat_b;
    const H = this.mat_h, W = this.mat_w;
    const u = Math.trunc((x - x0) / (x1 - x0) * W), v = Math.trunc((y1 + z) / (y1 - y0) * H);
    return u >= 0 && u < W && v >= 0 && v < H && this.mat[v * W + u] === WATER_MAT;
  }

  // (x, z) の真下にある床のうち、高さが top 以下でいちばん高いもの（なければ null）。numpy と同じく float32 で計算する
  floor(x, z, top) {
    const c = _lookup(this.findex, x, z, 0.0);
    if (c === null) return null;
    const T = this.floors;
    const fx = f(x), fz = f(z), ft = f(top), eps = f(1e-9), lo = f(-1e-4);
    let best = -Infinity, any = false;
    for (let k = 0; k < c.length; k++) {
      const o = c[k] * 9;
      const ax = T[o], az = T[o + 2], bx = T[o + 3], bz = T[o + 5], cx = T[o + 6], cz = T[o + 8];
      const bzcz = f(bz - cz), cxbx = f(cx - bx), xcx = f(fx - cx), zcz = f(fz - cz);
      let den = f(f(bzcz * f(ax - cx)) + f(cxbx * f(az - cz)));
      if (Math.abs(den) < eps) den = eps;
      const u = f(f(f(bzcz * xcx) + f(cxbx * zcz)) / den);
      const v = f(f(f(f(cz - az) * xcx) + f(f(ax - cx) * zcz)) / den);
      const w = f(f(1 - u) - v);
      const y = f(f(f(u * T[o + 1]) + f(v * T[o + 4])) + f(w * T[o + 7]));
      if (u >= lo && v >= lo && w >= lo && y <= ft) { if (!any || y > best) best = y; any = true; }
    }
    return any ? best : null;
  }

  // (x, z) の近くで、いまの足元の高さで当たる壁 → [W (n×6: ax, az, bx, bz, nx, nz), one, pad] か null
  _candidates(x, z, feet) {
    const Wl = [], one = [], pad = [];
    const hi = f(feet + STEP), top = f(feet + BODY);
    let c = _lookup(this.windex, x, z, RADIUS + 0.15);
    if (c !== null) {
      const A = this.walls;
      for (let k = 0; k < c.length; k++) {
        const o = c[k] * 8;
        if (A[o + 7] > hi && A[o + 6] < top) {
          Wl.push(A[o], A[o + 1], A[o + 2], A[o + 3], A[o + 4], A[o + 5]);
          one.push(this.one[c[k]]);
          pad.push(0);
        }
      }
    }
    if (this.bank_scale > 0.0 && this.bank.length) {
      c = _lookup(this.bindex, x, z, RADIUS + BANK_PAD + 0.15);
      if (c !== null) {
        const B = this.bank, s = f(this.bank_scale), d3 = f(0.3);
        for (let k = 0; k < c.length; k++) {
          const o = c[k] * 6;
          if (f(B[o + 4] + f(B[o + 5] * s)) > hi && f(B[o + 4] - d3) < top) {
            const tx = B[o + 2] - B[o], tz = B[o + 3] - B[o + 1];
            const ln = Math.max(Math.hypot(tx, tz), 1e-6);
            Wl.push(B[o], B[o + 1], B[o + 2], B[o + 3], tz / ln, -tx / ln);
            one.push(0);
            pad.push(BANK_PAD);
          }
        }
      }
    }
    if (!one.length) return null;
    return [Float64Array.from(Wl), Uint8Array.from(one), Float64Array.from(pad)];
  }

  // (x0, z0) から (x1, z1) へ動こうとしたときの、実際の行き先 → [x, z]。feet = 足元の高さ、raised = 床の上にいる
  move(x0, z0, x1, z1, feet, raised = false) {
    const cand = this._candidates(x1, z1, feet);
    let x = +x1, z = +z1;
    if (cand !== null) {
      const [W, one, padAll] = cand;
      const n = one.length;
      // 当たる壁だけを集める（両側から当たる壁は、いまいる側を表にする）
      const ax = [], az = [], tx = [], tz = [], nx = [], nz = [], L2 = [], R = [];
      for (let i = 0; i < n; i++) {
        const a = W[i * 6], b = W[i * 6 + 1], bx = W[i * 6 + 2], bz = W[i * 6 + 3];
        let vx = W[i * 6 + 4], vz = W[i * 6 + 5];
        let d0 = (x0 - a) * vx + (z0 - b) * vz;
        const two = !one[i];
        if (two && d0 < 0) { vx = -vx; vz = -vz; d0 = -d0; }
        const d1 = (x1 - a) * vx + (z1 - b) * vz;
        // 表からだけ当たる壁は、裏にいるときは無視。壁のすぐ裏（5 cm 以内）では、表へ戻る動きだけ当てる
        if (!(two || d0 >= 0.0 || (d0 > -0.05 && d1 >= d0))) continue;
        const ux = bx - a, uz = bz - b;
        ax.push(a); az.push(b); tx.push(ux); tz.push(uz); nx.push(vx); nz.push(vz);
        L2.push(Math.max(ux * ux + uz * uz, 1e-9));
        R.push(RADIUS + padAll[i]);
      }
      const m = ax.length;
      if (m) {
        // (px, pz) に立ったときの [めり込みの深さ, いちばん深い壁, 内側か, 最も近い点 qx, qz, 距離]
        const depth = (px, pz) => {
          let best = -Infinity, bi = 0, bin = false, bqx = 0, bqz = 0, bd = 0;
          for (let i = 0; i < m; i++) {
            let t = ((px - ax[i]) * tx[i] + (pz - az[i]) * tz[i]) / L2[i];
            t = t < 0.0 ? 0.0 : t > 1.0 ? 1.0 : t;
            const qx = ax[i] + tx[i] * t, qz = az[i] + tz[i] * t;
            const dist = Math.hypot(px - qx, pz - qz);
            const d = (px - ax[i]) * nx[i] + (pz - az[i]) * nz[i];
            const inner = t > 0.0 && t < 1.0;
            let pen = inner ? R[i] - d : R[i] - dist;
            if (!(dist < R[i] && d > -R[i])) pen = 0.0;
            if (pen > best) { best = pen; bi = i; bin = inner; bqx = qx; bqz = qz; bd = dist; }
          }
          return [best, bi, bin, bqx, bqz, bd];
        };
        let worst = 0.0;
        for (let it = 0; it < 6; it++) {
          const [w, i, inner, qx, qz, dist] = depth(x, z);
          worst = w;
          if (worst <= 1e-5 || it === 5) break;
          if (inner || dist < 1e-6) {
            x += nx[i] * worst;
            z += nz[i] * worst;
          } else {
            x += (x - qx) / dist * worst;
            z += (z - qz) / dist * worst;
          }
        }
        if (worst > 0.03) {
          // 押し戻しきれないときは動かない。はじめからめり込んでいるときは、いまより深くならない動きなら通す
          const [pen0, i0] = depth(x0, z0);
          if (pen0 > 0.03 && depth(x1, z1)[0] <= pen0 + 1e-5) {
            x = +x1; z = +z1;
          } else if (!(pen0 > 0.03 && worst <= pen0 + 1e-5)) {
            x = +x0; z = +z0;
            if (pen0 > 0.03) {
              // いちばん深くめり込んでいる壁に沿う向きにだけ進む
              const ux = tx[i0], uz = tz[i0];
              const ul = Math.hypot(ux, uz);
              if (ul > 1e-6) {
                const s = ((x1 - x0) * ux + (z1 - z0) * uz) / (ul * ul);
                const sx = x0 + ux * s, sz = z0 + uz * s;
                if (depth(sx, sz)[0] <= pen0 + 1e-5) { x = sx; z = sz; }
              }
            }
          }
        }
      }
    }
    if (this.water_block && !raised && this.mat !== null && this.is_water(x, z) && !this.is_water(x0, z0)) {
      if (!this.is_water(x, z0)) z = z0;
      else if (!this.is_water(x0, z)) x = x0;
      else { x = x0; z = z0; }
    }
    return [x, z];
  }

  // (x, z) に立つと何かにめり込むか（検査用）
  blocked(x, z, feet) {
    const cand = this._candidates(x, z, feet);
    if (cand === null) return false;
    const [W, one, pad] = cand;
    for (let i = 0; i < one.length; i++) {
      const ax = W[i * 6], az = W[i * 6 + 1], tx = W[i * 6 + 2] - ax, tz = W[i * 6 + 3] - az;
      let t = ((x - ax) * tx + (z - az) * tz) / Math.max(tx * tx + tz * tz, 1e-9);
      t = t < 0.0 ? 0.0 : t > 1.0 ? 1.0 : t;
      const front = !one[i] || (x - ax) * W[i * 6 + 4] + (z - az) * W[i * 6 + 5] > -0.05;
      if (front && Math.hypot(x - ax - tx * t, z - az - tz * t) < RADIUS + pad[i] - 0.04) return true;
    }
    return false;
  }
}
