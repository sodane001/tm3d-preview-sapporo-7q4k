// Web 版の画面: 地図を読み込み、設定パネルとマウス・キーボードの操作をつなぐ。
import * as mgl from './mgl.js';
import * as celestial from './celestial.js';
import * as star_guide from './star_guide.js';
import { Renderer, QUALITY, SHADERS_LEVELS, DRAW_STEPS, LAYER_LABELS } from './renderer.js';
import { load_map } from './data.js';
import { clock_image } from './clocks.js';

const $ = id => document.getElementById(id);
const DATA = new URL('../data/', import.meta.url).href;

const WEATHER_NAMES = [['clear', '晴れ'], ['rain', '雨'], ['snow', '雪']];
const WEATHER_NOTE = { clear: '晴れ。日ざしと影がはっきり出ます。', rain: '雨。路面が濡れて、街並みや明かりが映り込みます。', snow: '雪。曇り空から雪が降ります。' };
const SNOW_AMOUNT_NAMES = [['0', '少なめ'], ['1', 'ふつう'], ['2', '多め']];
const SNOW_ROAD_NAMES = [['0', '圧雪'], ['1', 'まだら'], ['2', '除雪済み']];
const SNOW_SWITCHES = [['banks', '除雪の雪山'], ['walk', '歩道も除雪'], ['roof', '屋根の雪'], ['trees', '冬の木'], ['ice', '水面の氷']];
const EFFECTS = { none: 'なし', rainbow: '雨上がりの虹', halo: '日暈・月暈と幻日', perseid: 'ペルセウス座流星群', geminid: 'ふたご座流星群' };
const LENSES = [1, 2, 5, 12];
const LAYER_NAMES = { 1: '建物', 3: '横断歩道', 4: '水域', 5: '樹木', 6: '高架橋・高架線', 7: '地形・地面', 8: '路面標示', 9: '車両', 10: '看板', 11: '街灯・夜の明かり', 12: '車道・歩道・公園' };

// ---------------------------------------------------------------- 部品
function segmented(el, items, value, onChange) {
  el.innerHTML = '';
  const btns = {};
  for (const [key, name, title] of items) {
    const b = document.createElement('button');
    b.textContent = name;
    if (title) b.title = title;
    b.onclick = () => { select(key); onChange(key); };
    el.appendChild(b);
    btns[key] = b;
  }
  const select = key => { for (const [k, b] of Object.entries(btns)) b.classList.toggle('on', k === String(key)); };
  select(value);
  return { select };
}

function slider(id, value, fmt, onChange) {
  const el = $(id), v = el.parentElement.querySelector('.v');
  el.value = value;
  const show = () => { if (v) v.textContent = fmt(+el.value); };
  show();
  el.oninput = () => { show(); onChange(+el.value); };
  return el;
}

function check(id, value, onChange) {
  const el = $(id);
  el.checked = value;
  el.onchange = () => onChange(el.checked);
  return el;
}

const pad = n => String(n).padStart(2, '0');
const draw_label = m => (m <= 0 ? '無制限' : m >= 1000 ? `${m / 1000} km` : `${m} m`);

// ---------------------------------------------------------------- 起動
async function main() {
  const canvas = $('view');
  let ctx;
  try {
    ctx = new mgl.Context(canvas);
  } catch (e) {
    $('loadMsg').textContent = 'このブラウザでは表示できません（WebGL2 が必要です）。Chrome または Edge の最新版でお試しください。';
    return;
  }
  const r = new Renderer(ctx);
  window.TM3D = { r, ctx };     // 調べるとき用（開発者ツールから触れる）
  r.make_clock_texture = clock_image;
  r.make_star_labels = star_guide.star_labels;
  // アプリ版の最高設定
  r.set_quality(QUALITY.length - 1);
  r.set_shader(SHADERS_LEVELS.length - 1);

  const resize = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(canvas.clientWidth * dpr)), h = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  };
  resize();
  window.addEventListener('resize', resize);

  const stage = { download: [0, 0.55, 'ダウンロードしています'], prepare: [0.55, 0.6, '準備しています'],
    mesh: [0.6, 0.85, '地図を組み立てています'], texture: [0.85, 1.0, '写真を準備しています'] };
  let texFrac = 0, meshDone = false;
  const progress = (name, f, sub) => {
    if (name === 'texture') { texFrac = f; if (!meshDone) return; }
    const [a, b, msg] = stage[name];
    $('loadMsg').textContent = msg + '…';
    $('loadBar').style.width = `${(a + (b - a) * f) * 100}%`;
    $('loadSub').textContent = sub || '';
  };
  let P;
  try {
    ({ P } = await load_map(r, DATA, (n, f, s) => { if (n === 'mesh' && f >= 1) meshDone = true; progress(n, f, s); }));
  } catch (e) {
    console.error(e);
    $('loadMsg').textContent = '読み込みに失敗しました: ' + e.message;
    return;
  }
  r.prepare_programs();
  $('loading').style.display = 'none';
  if (P.source_mtime) {
    const d = new Date(P.source_mtime * 1000);
    $('updated').textContent = `地図データ: ${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())} 更新`;
  }

  // 空の時刻
  let day = celestial.DEFAULT_DATE, minute = 14 * 60;
  const apply_time = (animate = false) => {
    r.set_sky(day, minute / 60, animate);
    $('date').value = `${day.year}-${pad(day.month)}-${pad(day.day)}`;
    $('time').value = `${pad(Math.floor(minute / 60))}:${pad(minute % 60)}`;
    $('hour').value = minute;
  };
  apply_time();
  $('date').onchange = () => {
    const m = /^(\d+)-(\d+)-(\d+)$/.exec($('date').value);
    if (m) { day = celestial.date(+m[1], +m[2], +m[3]); apply_time(true); }
  };
  $('time').onchange = () => {
    const m = /^(\d+):(\d+)/.exec($('time').value);
    if (m) { minute = +m[1] * 60 + +m[2]; apply_time(true); }
  };
  $('hour').oninput = () => { minute = +$('hour').value; apply_time(); };
  let playing = false, played = 0;
  $('play').onclick = () => {
    playing = !playing;
    played = 0;
    $('play').textContent = playing ? '停止' : '再生';
  };

  // 視点
  const modeNote = { orbit: '上から見下ろします。', walk: '人の目の高さで歩きます。画面をクリックするとマウスで見回せます。' };
  const mode = segmented($('mode'), [['orbit', '見下ろす'], ['walk', '歩く']], r.mode, k => {
    r.set_mode(k);
    $('modeNote').textContent = modeNote[k];
    if (k !== 'walk' && document.pointerLockElement) document.exitPointerLock();
  });
  $('modeNote').textContent = modeNote[r.mode];

  // 天気
  const updateWeatherNote = () => {
    $('weatherNote').textContent = WEATHER_NOTE[r.weather];
    $('snowOpts').style.display = r.snow_cover ? '' : 'none';
  };
  segmented($('weather'), WEATHER_NAMES, r.weather, k => { r.weather = k; updateWeatherNote(); });
  check('snowCover', r.snow_cover, v => { r.snow_cover = v; updateWeatherNote(); });
  segmented($('snowAmount'), SNOW_AMOUNT_NAMES, r.snow_opts.amount, k => { r.snow_opts.amount = +k; });
  segmented($('snowRoad'), SNOW_ROAD_NAMES, r.snow_opts.road, k => { r.snow_opts.road = +k; });
  for (const [key, name] of SNOW_SWITCHES) {
    const l = document.createElement('label');
    l.className = 'check';
    l.innerHTML = `<input type="checkbox"> ${name}`;
    const box = l.querySelector('input');
    box.checked = !!r.snow_opts[key];
    box.onchange = () => { r.snow_opts[key] = box.checked; r.shadow_dirty = true; };
    $('snowSwitches').appendChild(l);
  }
  updateWeatherNote();

  // 空・水面
  slider('clouds', Math.round(r.cloudiness * 100), v => `${v}%`, v => { r.cloudiness = v / 100; });
  slider('waves', Math.round(r.wave_scale * 100), v => `${v}%`, v => { r.wave_scale = v / 100; });
  slider('stars', Math.round(r.star_intensity * 100), v => `${v}%`, v => { r.star_intensity = v / 100; });
  segmented($('trails'), [['0', 'なし'], ['15', '15分'], ['60', '1時間'], ['120', '2時間']], r.trails, k => { r.trails = +k; });
  for (const [k, name] of Object.entries(EFFECTS)) $('effect').add(new Option(name, k));
  $('effect').value = r.sky_effect;
  $('effect').onchange = () => { r.sky_effect = $('effect').value; };
  const lens = segmented($('lens'), LENSES.map(n => [String(n), `${n}×`]), r.lens, k => { r.lens = +k; });
  check('guide', r.star_guide_enabled, v => { r.star_guide_enabled = v; });
  check('natural', r.natural_disks, v => { r.natural_disks = v; });
  check('flare', r.flare_on, v => { r.flare_on = v; });
  check('clockSky', r.clock_follows_sky, v => { r.clock_follows_sky = v; });

  // グラフィック
  segmented($('quality'), QUALITY.map((q, i) => [String(i), q.name]), r.quality, k => { r.set_quality(+k); });
  const shaderNote = () => { $('shaderNote').textContent = SHADERS_LEVELS[r.shader].note; };
  segmented($('shader'), SHADERS_LEVELS.map((s, i) => [String(i), s.name, s.title]), r.shader, k => {
    r.set_shader(+k);
    r.prepare_programs();
    shaderNote();
  });
  shaderNote();
  const drawEl = $('draw');
  drawEl.max = DRAW_STEPS.length - 1;
  drawEl.value = DRAW_STEPS.indexOf(r.draw_dist);
  const drawShow = () => { $('drawV').textContent = draw_label(DRAW_STEPS[+drawEl.value]); };
  drawShow();
  drawEl.oninput = () => { r.draw_dist = DRAW_STEPS[+drawEl.value]; drawShow(); };

  // 表示
  for (const [L, name] of Object.entries(LAYER_NAMES)) {
    const l = document.createElement('label');
    l.className = 'check';
    l.innerHTML = `<input type="checkbox"> ${name}`;
    const box = l.querySelector('input');
    const key = +L === 7 ? 'ground' : L;
    box.checked = +L === 7 ? (r.layer_visible.ground && r.layer_visible[7]) : r.layer_visible[L];
    box.onchange = () => {
      if (+L === 7) { r.layer_visible.ground = box.checked; r.layer_visible[7] = box.checked; } else r.layer_visible[key] = box.checked;
      r.shadow_dirty = true;
    };
    $('layers').appendChild(l);
  }
  check('shadows', r.shadows_on, v => { r.shadows_on = v; r.shadow_dirty = true; });
  check('windows', r.windows_on, v => { r.windows_on = v; });
  check('sway', r.sway > 0, v => { r.sway = v ? 1.0 : 0.0; });
  check('collide', r.collide_on, v => { r.collide_on = v; });
  $('home').onclick = () => { r.home(); mode.select('orbit'); lens.select('1'); };
  $('toggle').onclick = () => $('panel').classList.toggle('hidden');

  // ---------------------------------------------------------------- 操作
  let drag = null;
  canvas.addEventListener('contextmenu', e => e.preventDefault());
  canvas.addEventListener('pointerdown', e => {
    canvas.focus();
    if (r.mode === 'walk' && e.button === 0 && !document.pointerLockElement) {
      canvas.requestPointerLock?.();
      return;
    }
    if (document.pointerLockElement) return;
    drag = { x: e.clientX, y: e.clientY, sx: e.clientX, sy: e.clientY, pan: e.button === 1 || e.button === 2 || e.shiftKey, btn: e.button };
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove', e => {
    const dpr = canvas.width / canvas.clientWidth;
    if (document.pointerLockElement === canvas) {
      r.look(e.movementX, e.movementY);
      return;
    }
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    drag.x = e.clientX; drag.y = e.clientY;
    if (drag.pan) r.pan(dx * dpr, dy * dpr); else r.rotate(dx, dy);
    if (r.tracking === null) lens.select(String(r.lens));
  });
  canvas.addEventListener('pointerup', e => {
    const d = drag;
    drag = null;
    if (!d || d.btn !== 0 || Math.hypot(e.clientX - d.sx, e.clientY - d.sy) > 4) return;
    const dpr = canvas.width / canvas.clientWidth;
    const hit = r.raycast(e.clientX * dpr, e.clientY * dpr);
    const info = $('info');
    if (!hit || !hit.fid) { r.selected = 0; info.style.display = 'none'; return; }
    r.selected = hit.fid;
    const f = P.features[hit.fid] || {};
    const name = f.name || f.n || '';
    const rows = [];
    if (name) rows.push(`<b>${escapeHtml(name)}</b>`);
    for (const k of ['kind', 'use', 'floors', 'height', 'address']) if (f[k] != null && f[k] !== '') rows.push(`<span class="sub">${k}</span> ${escapeHtml(String(f[k]))}`);
    info.innerHTML = rows.join('<br>') || '<span class="sub">名前のない建物</span>';
    info.style.display = rows.length ? 'block' : 'none';
  });
  canvas.addEventListener('wheel', e => { e.preventDefault(); r.zoom(e.deltaY * (e.deltaMode === 1 ? 40 : 1)); }, { passive: false });
  const KEYMAP = { KeyW: 'W', KeyA: 'A', KeyS: 'S', KeyD: 'D', ArrowUp: 'Up', ArrowDown: 'Down', ArrowLeft: 'Left', ArrowRight: 'Right',
    ShiftLeft: 'Shift', ShiftRight: 'Shift', Space: 'Space' };
  window.addEventListener('keydown', e => {
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
    if (KEYMAP[e.code]) { r.keys.add(KEYMAP[e.code]); if (e.code === 'Space' || e.code.startsWith('Arrow')) e.preventDefault(); }
    if (e.code === 'KeyV' && !e.repeat) { const k = r.mode === 'walk' ? 'orbit' : 'walk'; r.set_mode(k); mode.select(k); $('modeNote').textContent = modeNote[k]; }
  });
  window.addEventListener('keyup', e => { if (KEYMAP[e.code]) r.keys.delete(KEYMAP[e.code]); });
  window.addEventListener('blur', () => r.keys.clear());

  // ---------------------------------------------------------------- 描画のくり返し
  let last = performance.now(), fps = 0, frames = 0, fpsT = last;
  const loop = now => {
    const dt = Math.min((now - last) / 1000, 0.25);
    last = now;
    if (playing) {
      played += dt * 60;              // 1 秒に 60 分（アプリ版の「再生」と同じく 1 フレームで 1 分ほど）
      const step = Math.floor(played);
      if (step > 0) {
        played -= step;
        minute += step;
        if (minute >= 1440) {
          minute -= 1440;
          const d = new Date(Date.UTC(day.year, day.month - 1, day.day + 1));
          day = celestial.date(d.getUTCFullYear(), d.getUTCMonth() + 1, d.getUTCDate());
        }
        apply_time();
      }
    }
    resize();
    try {
      r.frame(ctx.screen, canvas.width, canvas.height, dt, { time_s: window.TM3D.time_s ?? null });   // time_s: 見比べ用に時間を止める
    } catch (e) {
      console.error(e);
    }
    if (window.TM3D.capture) {          // 見比べ用: 描いた直後の画面を保存する
      const name = window.TM3D.capture;
      window.TM3D.capture = null;
      fetch('/__shot?name=' + name, { method: 'POST', body: canvas.toDataURL('image/png') }).then(() => { window.TM3D.saved = name; });
    }
    const pending = ctx.pendingPrograms();
    const c = $('compile');
    c.style.display = pending ? 'block' : 'none';
    if (pending) c.textContent = `シェーダーを準備しています（残り ${pending}）… 初回は 1 分ほどかかります`;
    frames++;
    if (now - fpsT > 1000) { fps = frames * 1000 / (now - fpsT); frames = 0; fpsT = now; }
    const q = QUALITY[r.quality].name, s = SHADERS_LEVELS[r.shader].name;
    $('hud').textContent = `${fps.toFixed(0)} fps · グラフィック ${q} · シェーダー ${s} · 描画距離 ${draw_label(r.draw_dist)}`;
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}

function escapeHtml(s) { return s.replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])); }

main();
