// 札幌の車両（native/vehicles.py の移植）。写真から復元済みの位置と寸法に、近くで見える曲面と灯火を加える。
//
// 東・上・南の描画座標を使用。車体の原点はタイヤ 4 本の接地点の中心。
// 車体座標 x は前、y は上、z は右。型ごとに共通の形を 1 回だけ GPU に送る。
//
// identify() と align_glow() は書き出し時（Python の prepare）に済んでいる（r.map.cars = [kind, rows]）。
// 車体の形（_Body / model(kind)）も Python で作って bake で渡す（vehicles.model.<k>.vertices / .indices）。
import * as mgl from './mgl.js';
import { bake } from './bake.js';

export const NAME = '車両（写真から立体化）';
// 代表寸法（全長・幅・タイヤ半径・車軸から車端・窓の下・車高・ガラスの前後端と屋根端）。
export const TYPES = [
  [3.5, 1.5, .31, .78, .95, 1.68, -.47, .30, -.45, .20],  // 軽
  [4.5, 1.8, .31, .78, 1., 1.74, -.47, .25, -.44, .11],  // ミニバン
  [4.2, 1.7, .31, .78, .92, 1.5, -.46, .17, -.40, .03],  // ハッチバック
  [4.5, 1.8, .31, .78, .90, 1.43, -.31, .17, -.21, .04],  // セダン
  [7.1, 2.2, .42, 1.15, 1.55, 2.35, -.0, .48, .0, .43],  // トラック
  [10.6, 2.45, .48, 2., 1.55, 3.05, -.5, .5, -.5, .5],  // バス
];

const f32 = Math.fround;

// numpy の round（偶数への丸め）
function rint(x) {
  const r = Math.round(x);
  return (Math.abs(x % 1) === .5 && r % 2 !== 0) ? r - 1 : r;
}

// 型 kind の車体の形（Python の model(kind) を bake から）→ [vertices Float32Array (n*16), indices Uint32Array]
const _models = new Map();
export function model(kind) {
  if (!_models.has(kind)) {
    const v = bake.arr(`vehicles.model.${kind}.vertices`);
    const i = bake.arr(`vehicles.model.${kind}.indices`);
    _models.set(kind, [v.data, i.data]);
  }
  return _models.get(kind);
}

// 近景だけを型ごとにまとめて描画する。全天の大きな影と当たり判定は元の形状。
export class Fleet {
  // cars = r.map.cars = [NDArray kind (n,), NDArray rows (n, 16)]
  constructor(r, cars) {
    const [kind, rows] = cars;
    this.kind = Int32Array.from(kind.data ?? kind);
    this.rows = rows.data instanceof Float32Array ? rows.data : Float32Array.from(rows.data ?? rows);
    this.n = this.kind.length;
    this.buffers = [];
    this.models = new Map();
    this.circle = null;
    this.active = [];
    this.occluders = new Float32Array(12 * 8);
    this.contacts = 0;
    const kinds = [...new Set(this.kind)].sort((a, b) => a - b);
    for (const k of kinds) {
      const n = this.kind.reduce((s, x) => s + (x === k ? 1 : 0), 0);
      let main = null, shadow = null, batch = null;
      if (r) {
        const [vertices, indices] = model(k);
        const v = r.ctx.buffer(vertices);
        const ib = r.ctx.index_buffer(indices);
        batch = r.ctx.buffer(null, { size: n * 64, dynamic: true });
        main = r.ctx.vertex_array(r.prog_main, [
          [v, '3f 3f 4f 2f 4f', 'aPos', 'aNor', 'aCol', 'aUv', 'aMat'],
          [batch, '4f 4f 4f 4f /i', 'aCarPos', 'aCarScale', 'aCarTint', 'aSky']], { index_buffer: ib, index_element_size: 4 });
        shadow = r.ctx.vertex_array(r.prog_depth, [
          [v, '3f 52x', 'aPos'],
          [batch, '4f 4f 4f 16x /i', 'aCarPos', 'aCarScale', 'aCarTint']], { index_buffer: ib, index_element_size: 4 });
        this.buffers.push(main, shadow, batch, ib, v);
      }
      this.models.set(k, [main, shadow, batch]);
    }
  }

  release() {
    for (const b of this.buffers) b.release();
  }

  update(eye, quality, lens) {
    // 奥の車はファイルの形を使う。分岐は個々の三角形でなく車の中心で決める。
    const limit = [52., 72., 103., 132., 155.][quality] * Math.min(2., lens ** .5);
    const y = rint(+eye[1] / 8.) * 8.;
    const radius = Math.max(0., limit ** 2 - Math.max(0., y - 16.) ** 2);
    const center = [rint(eye[0] / 4.) * 4., rint(eye[2] / 4.) * 4.];
    const circle = [center[0], center[1], radius];
    if (this.circle && this.circle[0] === circle[0] && this.circle[1] === circle[1] && this.circle[2] === circle[2]) return;
    this.circle = circle;
    this.active.length = 0;
    this.contacts = 0;
    if (!radius) return;
    // numpy と同じく float32 で計算する
    const cx = f32(center[0]), cz = f32(center[1]), rad = f32(radius);
    const rows = this.rows, n = this.n;
    const d2 = new Float32Array(n);
    const close = new Uint8Array(n);
    const ids = [];
    for (let i = 0; i < n; i++) {
      const dx = f32(rows[i * 16] - cx), dz = f32(rows[i * 16 + 2] - cz);
      d2[i] = f32(f32(dx * dx) + f32(dz * dz));
      close[i] = d2[i] < rad ? 1 : 0;
      // 街路の三角形より小さいタイヤの接地部には、車体の底面と車軸から近接影を補う。
      if (d2[i] < 33. ** 2 && close[i]) ids.push(i);
    }
    if (ids.length) {
      ids.sort((a, b) => d2[a] - d2[b] || a - b);
      ids.length = Math.min(ids.length, 12);
      this.contacts = ids.length;
      ids.forEach((id, j) => {
        const car = rows.subarray(id * 16, id * 16 + 16);
        const dims = TYPES[this.kind[id]];
        this.occluders.set([car[0], car[2], car[3], car[4], .5 * car[5] * dims[0], .5 * car[6] * dims[1],
          car[5] * dims[3], car[1]], j * 8);
      });
    }
    for (const [k, [main, shadow, batch]] of this.models) {
      let m = 0;
      for (let i = 0; i < n; i++) if (close[i] && this.kind[i] === k) m++;
      if (!m) continue;
      const selected = new Float32Array(m * 16);
      let j = 0;
      for (let i = 0; i < n; i++) if (close[i] && this.kind[i] === k) selected.set(rows.subarray(i * 16, i * 16 + 16), 16 * j++);
      if (batch) batch.write(selected);
      this.active.push([main, shadow, m]);
    }
  }

  begin(program) {
    program.set('uCarMode', -1);
    program.set('uCarCircle', this.circle);
  }

  // Python: finish(program, depth=False)。depth は 2 番目の引数（true / false か {depth: true}）
  finish(program, depth = false) {
    if (depth && typeof depth === 'object') depth = !!depth.depth;
    program.set('uCarMode', 1);
    if (!depth) {
      program.set('uHas', [1., 1., 1., 0.]);
      program.set('uHasSurf', [1., 1.]);
    }
    for (const [main, shadow, n] of this.active) (depth ? shadow : main).render(mgl.TRIANGLES, { instances: n });
    program.set('uCarMode', 0);
  }
}

// シェーダーの部品（Python と同じ文字列。主画面のシェーダーには書き出し時に組み込み済み）
export const VERTEX = "\nlayout(location=7) in vec4 aCarPos;   // 中心 xyz と進行方向の x\nlayout(location=8) in vec4 aCarScale; // 進行方向の z、長さ・幅の倍率、路面の勾配\nlayout(location=9) in vec4 aCarTint;  // 車の色と、進行方向に対する左右の傾き\nuniform int uCarMode;                 // -1 元の遠景から近くの車を除外、0 通常、1 近景用の形\nuniform vec3 uCarCircle;\nbool nearby(vec2 center) {\n    vec2 d = center-uCarCircle.xy;\n    return dot(d,d)<uCarCircle.z;\n}\nmat2 vehicleAxes() {\n    return mat2(aCarPos.w,aCarScale.x,-aCarScale.x,aCarPos.w);\n}\nvec3 vehiclePosition(vec3 p) {\n    vec2 offset = p.xz*aCarScale.yz;\n    p.xz = vehicleAxes()*offset;\n    p.y += dot(offset,vec2(aCarScale.w,aCarTint.w));\n    return aCarPos.xyz+p;\n}\nvec3 vehicleNormal(vec3 n) {\n    n.xz = vehicleAxes()*(n.xz/aCarScale.yz - n.y*vec2(aCarScale.w,aCarTint.w));\n    return normalize(n);\n}\n";
