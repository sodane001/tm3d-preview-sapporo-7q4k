// celestial.py の移植。日本標準時から天体の方角と、街に届く光を求める。
// 地図原点に立つ観測者を想定した描画用近似。
//
// 日付（Python の datetime.date）は { year, month, day } で表す（date(2026, 9, 24) で作る）。
// 'YYYY-MM-DD' の文字列や Date（UTC の年月日を使う）も受け付ける。
// ベクトルは [x, y, z]、3×3 行列は行優先の Float64Array(9)。
import * as eclipses from './eclipses.js';
import { bake, NDArray } from './bake.js';

const PI = Math.PI;
const radians = x => x * (PI / 180.);
const degrees = x => x * (180. / PI);
const pymod = (a, b) => { const r = a % b; return (r !== 0 && (r < 0) !== (b < 0)) ? r + b : r; };

// ---------------------------------------------------------------- 日付
export function date(year, month, day) { return Object.freeze({ year, month, day }); }
export function as_date(d) {
  if (d == null) return DEFAULT_DATE;
  if (typeof d === 'string') { const [y, m, dd] = d.split('-').map(Number); return date(y, m, dd); }
  if (d instanceof Date) return date(d.getUTCFullYear(), d.getUTCMonth() + 1, d.getUTCDate());
  return d;
}
export function date_key(d) {
  d = as_date(d);
  return `${String(d.year).padStart(4, '0')}-${String(d.month).padStart(2, '0')}-${String(d.day).padStart(2, '0')}`;
}
// (day - J2000).days
export function days_since_j2000(d) {
  d = as_date(d);
  return Math.round((Date.UTC(d.year, d.month - 1, d.day) - Date.UTC(2000, 0, 1)) / 86400000);
}

export const DEFAULT_DATE = date(2026, 9, 24);
export let LAT = 43.068, LON = 141.3508;
export const SAPPORO = [43.068, 141.3508, 17.89];
export const J2000 = date(2000, 1, 1);

// 水・金・地月系・火・木・土。長半径、離心率、軌道傾斜角、平均黄経、近日点黄経、昇交点黄経。
const _ELEMENTS = [
  [.3870993, .2056359, 7.00498, 252.25032, 77.45780, 48.33077],
  [.7233357, .0067767, 3.39468, 181.97910, 131.60247, 76.67984],
  [1.0000026, .0167112, -.00002, 100.46457, 102.93768, 0.],
  [1.5237103, .0933941, 1.84969, -4.55343, -23.94363, 49.55954],
  [5.2028870, .0483862, 1.30440, 34.39644, 14.72848, 100.47391],
  [9.5366759, .0538618, 2.48599, 49.95424, 92.59888, 113.66242],
];
const _CENTURY = [
  [.0000004, .0000191, -.00595, 149472.674112, .16048, -.12534],
  [.0000039, -.0000411, -.00079, 58517.815387, .00268, -.27769],
  [.0000056, -.0000439, -.01295, 35999.372450, .32327, 0.],
  [.0000185, .0000788, -.00813, 19140.302685, .44441, -.29257],
  [-.0001161, -.0001325, -.00184, 3034.746128, .21253, .20469],
  [-.0012506, -.0005099, .00194, 1222.493622, -.41897, -.28868],
];
export const PLANET_NAMES = ['水星', '金星', '火星', '木星', '土星'];

// ---------------------------------------------------------------- lru_cache 相当
const _caches = [];
function lru(fn, size = 96) {
  const cache = new Map();
  _caches.push(cache);
  const wrapped = (...args) => {
    const key = args.map(a => (a && typeof a === 'object' ? date_key(a) : String(a))).join('|');
    if (cache.has(key)) { const v = cache.get(key); cache.delete(key); cache.set(key, v); return v; }
    const v = fn(...args);
    cache.set(key, v);
    if (cache.size > size) cache.delete(cache.keys().next().value);
    return v;
  };
  wrapped.cache_clear = () => cache.clear();
  return wrapped;
}

// 観測者の位置（地図の原点）を変える。時刻は日本時間のまま扱う。
export function set_location(lat, lon, height = null) {
  lat = +lat; lon = +lon;
  if (!(-90. <= lat && lat <= 90.) || !(-180. <= lon && lon <= 180.) || (lat === 0. && lon === 0.)) return;
  if (Math.abs(lat - LAT) < 1e-6 && Math.abs(lon - LON) < 1e-6) return;
  LAT = lat; LON = lon;
  eclipses.set_observer(eclipses.observer(lat, height == null ? 17.89 : +height));
  for (const c of [planets, lunar_frame, _state, eclipse]) c.cache_clear();
}

// ---------------------------------------------------------------- 3×3 の小道具（行優先）
function mat3(rows) { const m = new Float64Array(9); rows.forEach((r, i) => { m[i * 3] = r[0]; m[i * 3 + 1] = r[1]; m[i * 3 + 2] = r[2]; }); return m; }
function mul3(a, b) {
  const o = new Float64Array(9);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++)
    o[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
  return o;
}
function mulT3(a, b) {      // a @ b.T
  const o = new Float64Array(9);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++)
    o[r * 3 + c] = a[r * 3] * b[c * 3] + a[r * 3 + 1] * b[c * 3 + 1] + a[r * 3 + 2] * b[c * 3 + 2];
  return o;
}
function apply3(m, v) {
  return [m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[3] * v[0] + m[4] * v[1] + m[5] * v[2], m[6] * v[0] + m[7] * v[1] + m[8] * v[2]];
}
const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm3 = a => Math.hypot(a[0], a[1], a[2]);

// 赤道座標 → 地図のワールド座標（東、上、南）
function _horizontal(days) {
  const sidereal = radians(pymod(280.460625 + 360.985647366 * days + LON, 360.));
  const c = Math.cos(sidereal), s = Math.sin(sidereal);
  const a = Math.cos(radians(LAT)), b = Math.sin(radians(LAT));
  return mat3([[-s, c, 0.], [a * c, a * s, b], [b * c, b * s, -a]]);
}

function _ecliptic(lon, lat, tilt) {
  const x = Math.cos(lon) * Math.cos(lat), y = Math.sin(lon) * Math.cos(lat), z = Math.sin(lat);
  return [x, y * Math.cos(tilt) - z * Math.sin(tilt), y * Math.sin(tilt) + z * Math.cos(tilt)];
}

// 恒星表と同じ J2000 の向きで 5 惑星を返す（Float32Array(25)、行 = [x, y, z, 等級, 色指数]）
export const planets = lru((day, hour) => {
  const days = days_since_j2000(day) + (hour - 21.) / 24.;
  const T = days / 36525.;
  const rel = [];
  for (let k = 0; k < 6; k++) {
    const o = _ELEMENTS[k].map((v, j) => v + _CENTURY[k][j] * T);
    const a = o[0], e = o[1];
    const inc = radians(o[2]), lon = radians(o[3]), peri = radians(o[4]), node = radians(o[5]);
    const M = pymod(lon - peri + PI, 2. * PI) - PI;
    let E = M + e * Math.sin(M);
    for (let i = 0; i < 4; i++) E -= (E - e * Math.sin(E) - M) / (1. - e * Math.cos(E));
    const x = a * (Math.cos(E) - e), y = a * Math.sqrt(1. - e * e) * Math.sin(E);
    let c = Math.cos(peri - node), s = Math.sin(peri - node);
    const u = c * x - s * y, v = s * x + c * y;
    c = Math.cos(node); s = Math.sin(node);
    const w = v * Math.cos(inc);
    rel.push([c * u - s * w, s * u + c * w, v * Math.sin(inc)]);
  }
  const helio = [0, 1, 3, 4, 5].map(i => rel[i]);
  const geo = helio.map(h => [h[0] - rel[2][0], h[1] - rel[2][1], h[2] - rel[2][2]]);
  const length = geo.map(norm3);
  const rr = helio.map((h, i) => norm3(h) * length[i]);
  const phase = geo.map((g, i) => degrees(Math.acos(Math.min(1., Math.max(-1., (g[0] * helio[i][0] + g[1] * helio[i][1] + g[2] * helio[i][2]) / rr[i])))));
  const base = [-.36, -4.34, -1.51, -9.25, -9.], coef = [.027, .013, .016, .014, .044];
  const mag = base.map((b, i) => b + 5. * Math.log10(rr[i]));
  for (let i = 0; i < 5; i++) mag[i] += phase[i] * coef[i];
  mag[0] += 2.2e-13 * phase[0] ** 6;
  mag[1] += 4.2e-7 * phase[1] ** 3;
  // 土星の環の開き具合による増光。極の向きは J2000 に固定して近似する。
  const opening = Math.abs(dot3(geo[4], [.0855, .4624, .8827])) / length[4];
  mag[4] += -2.6 * opening + 1.2 * opening ** 2;
  const tilt = radians(23.43928);
  const bv = [.79, .69, 1.37, .82, 1.01];
  const out = new Float32Array(25);
  for (let i = 0; i < 5; i++) {
    const x = geo[i][0] / length[i], y = geo[i][1] / length[i], z = geo[i][2] / length[i];
    out.set([x, y * Math.cos(tilt) - z * Math.sin(tilt), y * Math.sin(tilt) + z * Math.cos(tilt), mag[i], bv[i]], i * 5);
  }
  return out;
});

function _moon(days, solar_anomaly, solar_mean, tilt) {
  // 地心から地表へ視点を移せるよう地球半径単位で返す。
  const d = days + 1.5;
  const node = radians(125.1228 - .0529538083 * d);
  const incl = radians(5.1454);
  const peri = radians(318.0634 + .1643573223 * d);
  const mean = radians(115.3654 + 13.0649929509 * d);
  const ecc = .0549;
  let E = mean;
  for (let i = 0; i < 3; i++) E -= (E - ecc * Math.sin(E) - mean) / (1. - ecc * Math.cos(E));
  const arg = peri + Math.atan2(Math.sqrt(1. - ecc * ecc) * Math.sin(E), Math.cos(E) - ecc);
  let lon = node + Math.atan2(Math.sin(arg) * Math.cos(incl), Math.cos(arg));
  let lat = Math.asin(Math.sin(incl) * Math.sin(arg));
  const F = mean + peri;
  const elong2 = 2. * (F + node - solar_mean);
  lon += radians(-1.274 * Math.sin(mean - elong2) + .658 * Math.sin(elong2) - .186 * Math.sin(solar_anomaly)
    - .059 * Math.sin(2 * mean - elong2) - .057 * Math.sin(mean - elong2 + solar_anomaly)
    + .053 * Math.sin(mean + elong2) + .046 * Math.sin(elong2 - solar_anomaly));
  lat -= radians(.173 * Math.sin(F - elong2) + .055 * Math.sin(mean - F - elong2) + .046 * Math.sin(mean + F - elong2));
  const dist = 60.2666 * (1. - ecc * Math.cos(E)) - .58 * Math.cos(mean - elong2) - .46 * Math.cos(elong2);
  return _ecliptic(lon, lat, tilt).map(v => dist * v);
}

// ワールド座標から月固定座標（経度 0°、東経 90°、北極）への回転（3×3）
export const lunar_frame = lru((day, hour) => {
  const d = days_since_j2000(day) + (hour - 21.) / 24.;
  const t = d / 36525.;
  const a = radians(125.045 - .0529921 * d);
  const b = radians(250.089 - .1059842 * d);
  const c = radians(260.008 + 13.0120009 * d);
  const e = radians(176.625 + 13.3407154 * d);
  const f = radians(357.529 + .9856003 * d);
  const sin = Math.sin, cos = Math.cos;
  const ra = radians(269.9949 + .0031 * t - 3.8787 * sin(a) - .1204 * sin(b) + .0700 * sin(c) - .0172 * sin(e));
  const dec = radians(66.5392 + .0130 * t + 1.5419 * cos(a) + .0239 * cos(b) - .0278 * cos(c) + .0068 * cos(e));
  const w = radians(38.3213 + 13.17635815 * d + 3.5610 * sin(a) + .1208 * sin(b)
    - .0642 * sin(c) + .0158 * sin(e) + .0252 * sin(f));
  const north = [cos(ra) * cos(dec), sin(ra) * cos(dec), sin(dec)];
  const x = [-sin(ra), cos(ra), 0.];
  const y = [-cos(ra) * sin(dec), -sin(ra) * sin(dec), cos(dec)];
  const cw = cos(w), sw = sin(w);
  const basis = mat3([[0, 1, 2].map(i => cw * x[i] + sw * y[i]), [0, 1, 2].map(i => cw * y[i] - sw * x[i]), north]);
  return mulT3(basis, positions(day, hour)[3]);
});

// 日付と日本時間（小数の時）。→ [sun, moon, distance, stars(3×3), sdist]
const _state = lru((day, hour) => {
  const days = days_since_j2000(day) + (hour - 9. - 12.) / 24.;
  const horizontal = _horizontal(days);
  const result = eclipses.apparent(days, horizontal);
  let sun, moon, sdist, distance;
  if (result !== null) {
    [sun, moon, sdist, distance] = result;
  } else {
    const mean = radians(357.529 + .98560028 * days);
    const lon = radians(280.459 + .98564736 * days);
    const solar = lon + radians(1.915 * Math.sin(mean) + .020 * Math.sin(2. * mean));
    const tilt = radians(23.439 - .00000036 * days);
    sun = apply3(horizontal, _ecliptic(solar, .0, tilt));
    sdist = (1.00014 - .01671 * Math.cos(mean) - .00014 * Math.cos(2. * mean)) * 149597870.7 / eclipses.EARTH;
    const m = apply3(horizontal, _moon(days, mean, lon, tilt));
    moon = m.map((v, i) => v - eclipses.OBSERVER[i]);
    distance = norm3(moon);
    moon = moon.map(v => v / distance);
  }
  // J2000 の恒星位置を表示年に合わせて歳差の一次項で補正する。
  const z = radians(.64062 * days / 36525.);
  const t = radians(.55675 * days / 36525.);
  const cz = Math.cos(z), sz = Math.sin(z), ct = Math.cos(t), st = Math.sin(t);
  const rz = mat3([[cz, -sz, 0.], [sz, cz, 0.], [0., 0., 1.]]);
  const ry = mat3([[ct, 0., -st], [0., 1., 0.], [st, 0., ct]]);
  return [sun, moon, distance, mul3(mul3(mul3(horizontal, rz), ry), rz), sdist];
});

export function positions(day, hour) { return _state(day, hour).slice(0, 4); }

export const eclipse = lru((day, hour, natural = false) => {
  const [sun, moon, distance, , sdist] = _state(day, hour);
  const [sr] = disk_radii(day, hour, distance, natural);
  return eclipses.geometry(sun, moon, sdist, distance, sr);
});

function _smooth(a, b, v) {
  const f = Math.max(0., Math.min(1., (v - a) / (b - a)));
  return f * f * (3. - 2. * f);
}

// 夜モードの表示と街灯の点灯率の中間を合わせる。
export function is_night(day, hour) {
  return positions(day, hour)[0][1] < Math.sin(radians(-2.25));
}

// 視半径（ラジアン）。月の距離は観測者からの地球半径単位。
export function disk_radii(day, hour, distance, natural) {
  if (!natural) return [.00945, .0145 * 60.27 / distance];
  return [Math.asin(eclipses.SUN / _state(day, hour)[4]), Math.asin(eclipses.MOON / distance)];
}

// 太陽高度（度）に対する、天頂・地平・拡散光・直射光の表示色。
const _LIGHT = [
  [-12, .018, .041, .108, .159, .159, .234, .093, .127, .215, .0, .0, .0],
  [-7, .029, .080, .208, .295, .310, .466, .173, .217, .360, .0, .0, .0],
  [-3, .051, .137, .343, .588, .511, .552, .255, .303, .468, .0, .0, .0],
  [0, .082, .204, .447, .806, .590, .479, .357, .369, .482, .60, .20, .074],
  [4, .105, .252, .516, .924, .714, .566, .438, .456, .550, 1.09, .627, .318],
  [11, .118, .305, .609, .875, .768, .715, .465, .497, .593, 1.13, .856, .594],
  [24, .125, .339, .667, .786, .828, .892, .456, .503, .596, 1.10, .982, .828],
  [50, .107, .359, .727, .758, .849, .957, .452, .503, .605, 1.066, 1.003, .925],
  [90, .103, .375, .759, .732, .854, .978, .442, .502, .587, 1.052, 1.018, .974],
];

export function lighting(day, hour, natural = false) {
  const [sun, moon, distance, stars] = positions(day, hour);
  const [sun_size, moon_size] = disk_radii(day, hour, distance, natural);
  const event = eclipse(day, hour, natural);
  const h = degrees(Math.asin(sun[1]));
  let i = 0;
  while (i < _LIGHT.length && _LIGHT[i][0] < h) i++;       // np.searchsorted（left）
  i = Math.max(1, i);
  const row0 = _LIGHT[i - 1], row1 = _LIGHT[i];
  const t = Math.min(1., Math.max(0., (h - row0[0]) / (row1[0] - row0[0])));
  const v = row0.slice(1).map((x, j) => x + t * (row1[j + 1] - x));
  let zen = v.slice(0, 3), horizon = v.slice(3, 6), ambient = v.slice(6, 9), col = v.slice(9, 12);
  // 日没頃から窓と街灯を徐々に点灯。空は太陽が沈んでからもしばらく明るい。
  const night = 1. - _smooth(-7.5, 3., h);
  const phase = .5 - .5 * dot3(sun, moon);
  const moonlight = event.moon_light * phase ** 1.6 * _smooth(-.03, .4, moon[1]) * (1. - _smooth(-8., -1., h));
  zen = zen.map((x, j) => x + moonlight * [.015, .036, .066][j]);
  ambient = ambient.map((x, j) => x + moonlight * [.021, .032, .048][j]);
  let key;
  if (h >= -2.9) {
    key = sun;
    if (event.light < 1.) {
      col = col.map(x => x * event.light);
      ambient = ambient.map(x => x * (.15 + .85 * Math.sqrt(event.light)));
    }
  } else {
    key = moon;
    col = [.35, .46, .66].map(x => x * moonlight);
  }
  // 光源が地平の下にある間は、影用の行列を地平すれすれで止める。
  if (key[1] < .012) {
    key = [key[0], .012, key[2]];
    const n = norm3(key);
    key = key.map(x => x / n);
  }
  return {
    dir: key, col, amb: ambient, zenith: zen, horizon,
    sun, moon, sun_size, moon_size, lunar: lunar_frame(day, hour), night,
    eclipse: event, moonlight, stars, planets: h < .0 ? planets(day, hour) : null,
  };
}

// HYG v4.1 の赤経・赤緯を単位ベクトルに変換したもの（NDArray (N, 5) float32: x, y, z, 等級, B-V）。bake の 'celestial.stars'
let _stars = null;
export function read_stars() {
  if (!_stars) {
    const a = bake.arr('celestial.stars');
    _stars = a instanceof NDArray ? a : new NDArray(a.data, a.shape, a.dtype);
  }
  return _stars;
}
