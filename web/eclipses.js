// eclipses.py の移植。地球と月の影。時刻は日本時間、ベクトルの単位は地球の赤道半径。
// 地心の太陽・月の標本（data/ephemeris.npz）は bake の 'eclipses.ephemeris' から読む。
import { bake } from './bake.js';

export const EARTH = 6378.137;
export const MOON = 1737.4 / EARTH;
export const SUN = 695700. / EARTH;
// 大気による地球の影の拡大を近似（Danjon 法）
export const SHADOW = (1. + 1. / 85.) / MOON;

const RAD = Math.PI / 180.;

// 地球の扁平率を反映した観測者位置。東・上・南。
export function observer(latitude, height) {
  const a = latitude * RAD;
  const e2 = .00669437999014;
  const s = Math.sin(a);
  const n = 1. / Math.sqrt(1. - e2 * s ** 2);
  return [.0, n * (1. - e2 * s ** 2) + height / (EARTH * 1000.), n * e2 * s * Math.cos(a)];
}

// Python では eclipses.OBSERVER = ... で置き換える。ES module では set_observer を使う。
export let OBSERVER = observer(43.068, 17.89);
export function set_observer(v) { OBSERVER = v; }

let _table = null;
// NDArray (74536, 2, 3) float32
export function table() {
  if (!_table) _table = bake.arr('eclipses.ephemeris');
  return _table;
}

// rotation: 行優先の 3×3。→ [solar 単位, lunar 単位, s, m] または null
export function apparent(days, rotation) {
  const x = (days + 3.) * 4.;
  const k = Math.floor(x);
  const data = table();
  const n = data.shape[0];
  if (!(1 <= k && k < n - 2)) return null;
  const t = x - k;
  const w = [-t * (t - 1) * (t - 2) / 6., (t + 1) * (t - 1) * (t - 2) / 2.,
    -(t + 1) * t * (t - 2) / 2., (t + 1) * t * (t - 1) / 6.];
  const d = data.data;
  const pair = [0, 0, 0, 0, 0, 0];
  for (let j = 0; j < 6; j++) {
    let s = 0;
    for (let i = 0; i < 4; i++) s += w[i] * d[(k - 1 + i) * 6 + j];
    pair[j] = s;
  }
  const out = [];
  for (let r = 0; r < 2; r++) {
    const v = pair.slice(r * 3, r * 3 + 3);
    const o = [0, 0, 0];
    for (let i = 0; i < 3; i++)
      o[i] = rotation[i * 3] * v[0] + rotation[i * 3 + 1] * v[1] + rotation[i * 3 + 2] * v[2] - OBSERVER[i];
    out.push(o);
  }
  const [solar, lunar] = out;
  const s = Math.hypot(...solar);
  const m = Math.hypot(...lunar);
  return [solar.map(v => v / s), lunar.map(v => v / m), s, m];
}

// 単位円に半径 r の円が重なる面積の割合
export function overlap(d, r) {
  if (d >= 1. + r) return .0;
  if (d <= Math.abs(1. - r)) return Math.min(1., r * r);
  const a = Math.max(-1., Math.min(1., (d * d + 1. - r * r) / (2. * d)));
  const b = Math.max(-1., Math.min(1., (d * d + r * r - 1.) / (2. * d * r)));
  return Math.max(.0, Math.min(1., (Math.acos(a) + r * r * Math.acos(b) - d * Math.sqrt(Math.max(.0, 1. - a * a))) / Math.PI));
}

// NamedTuple Occultation と同じ項目
export function Occultation({ light = 1., moon_light = 1., disk = [.0, .0, .0, .0], shadow = [.0, .0, .0, .0], phase = '' } = {}) {
  return Object.freeze({ light, moon_light, disk, shadow, phase });
}

export const CLEAR = Occultation();

const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

export function geometry(sun, moon, sdist, mdist, show_sun) {
  const cosine = dot3(sun, moon);
  if (sun[1] > -.03 && cosine > .9998) {
    const rs = Math.asin(SUN / sdist);
    const rm = Math.asin(MOON / mdist);
    const angle = Math.acos(Math.max(-1., Math.min(1., cosine)));
    const obscured = overlap(angle / rs, rm / rs);
    if (obscured > 0.) {
      // 太陽を拡大しても、月との大きさと距離の比を崩さない。
      const scale = show_sun / rs;
      const center = [0, 1, 2].map(i => sun[i] + (moon[i] - sun[i]) * scale);
      const n = Math.hypot(...center);
      for (let i = 0; i < 3; i++) center[i] /= n;
      const phase = angle <= Math.abs(rs - rm) ? (rm < rs ? '金環日食' : '皆既日食') : '部分日食';
      return Occultation({ light: 1. - obscured, moon_light: 1., disk: [...center, rm * scale], phase });
    }
  }
  if (moon[1] > -.03 && cosine < -.996) {
    // 月食の地球の影は地心で計算。観測地による月の視差を取り除く。
    const a = [0, 1, 2].map(i => sun[i] * sdist + OBSERVER[i]);
    const an = Math.hypot(...a);
    for (let i = 0; i < 3; i++) a[i] /= an;
    const p = [0, 1, 2].map(i => moon[i] * mdist + OBSERVER[i]);
    const ap = dot3(a, p);
    const offset = [0, 1, 2].map(i => (a[i] * ap - p[i]) / MOON);
    const d = Math.hypot(...offset);
    const penumbra = Math.hypot(...p) / MOON * SUN / sdist;
    if (d < SHADOW + penumbra + 1.) {
      const umbra = SHADOW - penumbra;
      const phase = d <= umbra - 1. ? '皆既月食' : d <= umbra + 1. ? '部分月食' : '半影月食';
      // 街に届く光は、半影から本影までの円の重なりを積分。
      let att = 0;
      for (let i = 0; i < 24; i++) att += overlap(d, umbra + penumbra * (i + .5) / 12.);
      att /= 24.;
      return Occultation({ light: 1., moon_light: 1. - .974 * att, shadow: [...offset, penumbra], phase });
    }
  }
  return CLEAR;
}

// 食の中心付近だけゆっくり進む。時刻は午前 0 時からの分。
export class Sequence {
  constructor(body, peak, span, speed) { this.body = body; this.peak = peak; this.span = span; this.speed = speed; }
  minute(fraction) {
    const x = Math.min(1., Math.max(-1., fraction * 2. - 1.));
    return this.peak + x * (this.speed + (this.span - this.speed) * x * x);
  }
  fraction(minute) {
    let lo = .0, hi = 1.;
    for (let i = 0; i < 16; i++) {
      const mid = (lo + hi) * .5;
      if (this.minute(mid) < minute) lo = mid; else hi = mid;
    }
    return (lo + hi) * .5;
  }
}

// キーは 'YYYY-MM-DD'（celestial.date_key(day) で作れる）
export const SEQUENCES = {
  '2030-06-01': new Sequence('sun', 16 * 60 + 56 + 40 / 60., 80., 4.),
  '2026-03-03': new Sequence('moon', 20 * 60 + 34., 149., 109.),
};
