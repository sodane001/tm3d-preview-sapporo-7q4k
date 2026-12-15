// 書き出したデータ（data/）から地図を組み立てて描画エンジンへ渡す。
// Python の renderer.prepare() の結果（Prepared）と同じ属性を持つ P を作り、
// メッシュは 1 つずつ GPU へ送る（ブラウザのメモリを使いすぎないように）。

import * as mgl from './mgl.js';
import { bake } from './bake.js';
import * as bc1 from './bc1.js';

const MAP_TREES = ['trees', 'cars', 'fountains', 'water_planes', 'footings', 'bridge_lamps', 'glow', 'heightfields', 'reflection'];

// progress(段階, 0～1, 説明)
export async function load_map(r, base, progress = () => {}) {
  const ctx = r.ctx;
  await bake.open(base, (got, total) => progress('download', got / total, `${(got / 1e6).toFixed(0)} / ${(total / 1e6).toFixed(0)} MB`));
  progress('prepare', 0, '準備しています');
  // 各モジュールの前処理の結果（地図以外）
  const mods = [...new Set(bake.keys().filter(k => !k.startsWith('map.')).map(k => k.split('.')[0] + '.'))];
  await bake.preload(...mods, ...MAP_TREES.map(n => `map.${n}#`), 'map.fac_tex', 'map.feat_tex');
  const info = bake.json('map.info');
  const P = {
    name: bake.json('map.name'), meta: bake.json('map.meta'), origin: bake.json('map.origin'),
    pois: bake.json('map.pois', []), pins: bake.json('map.pins', []),
    ...info,
    meshes: [], grounds: [],
    fac_tex: bake.arr('map.fac_tex'), feat_tex: bake.arr('map.feat_tex'),
    features: JSON.parse(new TextDecoder().decode(await bake.bytes('map.features'))),
    banks: null, coll: null,
  };
  for (const n of MAP_TREES) P[n] = bake.has('map.' + n) ? bake.tree('map.' + n) : null;
  // put_tree の None は null。空の配列は「無い」にそろえる
  for (const n of ['fountains']) if (P[n] && !P[n].length) P[n] = null;
  P.gpu_textures = new Map();
  r.begin_load(P);

  // 写真: 裏で並行して作る（できたものから地図に貼られる）
  const tex_done = load_textures(ctx, r, P, progress);

  // メッシュ
  const infos = bake.json('map.meshes');
  let i = 0;
  for (const m of infos) {
    const k = `map.mesh.${i++}`;
    const get = async name => (bake.has(`${k}.${name}`) ? (await bake.array(`${k}.${name}`)).data : null);
    const d = { ...m };
    d.pos = await get('pos');
    d.idx = await get('idx');
    for (const a of m.attrs) {
      if (a === 'feat') {
        d.feat_u = await get('feat');
        d.feat = Float32Array.from(d.feat_u);
      } else d[a] = await get(a);
    }
    if (m.cells) {
      d.cells = { first: await get('cells.first'), count: await get('cells.count'), min: await get('cells.min'), max: await get('cells.max') };
    }
    if (m.waves) {
      const counts = await get('waves.counts');
      const offsets = new Int32Array(counts.length + 1);
      for (let j = 0; j < counts.length; j++) offsets[j + 1] = offsets[j] + counts[j];
      d.waves = [await bake.array(`${k}.waves.ranges`), await bake.array(`${k}.waves.verts`), await bake.array(`${k}.waves.centers`), offsets];
    }
    r.add_mesh(d);
    for (const key of bake.keys(k + '.')) bake.forget(key);
    progress('mesh', i / infos.length, m.name);
    if (i % 4 === 0) await new Promise(res => setTimeout(res, 0));
  }
  r.finish_load(P);

  // 雪山（雪の日だけ使う）と歩くときの当たり判定は、あとから読む
  const extra = (async () => {
    if (bake.index.groups.snow) {
      await bake.need('snow');
      await bake.preload('map.banks#');
      const banks = bake.tree('map.banks');
      if (banks.cells) banks.cells = banks.cells;
      r.bank_src = banks;
      bake.drop('snow');
    }
    if (bake.index.groups.walk) {
      await bake.need('walk');
      await bake.preload('map.coll#');
      const { Collision } = await import('./collide.js');
      r.coll = Collision.from_tree(bake.tree('map.coll'), P.heightfields);
      bake.drop('walk');
    }
  })().catch(e => console.warn('extra data', e));

  await tex_done;
  bake.drop('main');
  return { P, extra };
}

async function load_textures(ctx, r, P, progress) {
  const list = bake.json('map.textures');
  const ids = Object.keys(list);
  let done = 0;
  const aniso = () => r.q.aniso;
  const finish = (tid, t, info) => {
    const mip = info.mip;
    if (mip) {
      t.filter = [mgl.LINEAR_MIPMAP_LINEAR, mgl.LINEAR];
      try { t.anisotropy = aniso(); } catch (e) { /* なし */ }
    } else t.filter = [mgl.LINEAR, mgl.LINEAR];
    t.repeat_x = t.repeat_y = false;
    if (+tid === r.mat_id) t.filter = [mgl.NEAREST, mgl.NEAREST];
    P.gpu_textures.set(+tid, t);
    r.shadow_dirty = true;
    progress('texture', ++done / ids.length, '');
  };
  // 大きいものから（時間がかかるので先に始める）
  ids.sort((a, b) => list[b].w * list[b].h - list[a].w * list[a].h);
  await Promise.all(ids.map(async tid => {
    const info = list[tid];
    try {
      if (info.mode === 'l') {
        const a = await bake.array(`map.tex.${tid}`);
        const t = ctx.texture([info.w, info.h], 1, a.data);
        if (info.mip) t.build_mipmaps();
        bake.forget(`map.tex.${tid}`);
        finish(tid, t, info);
        return;
      }
      const bytes = await bake.bytes(`map.tex.${tid}`);
      const img = await bc1.encode(+tid, bytes, info.mode, { detail: !!P.sapporo });
      const t = bc1.upload(ctx, img, { mip: info.mip, aniso: r.q.aniso });
      bake.forget(`map.tex.${tid}`);
      finish(tid, t, info);
    } catch (e) {
      console.error('texture', tid, e);
      progress('texture', ++done / ids.length, '');
    }
  }));
}
