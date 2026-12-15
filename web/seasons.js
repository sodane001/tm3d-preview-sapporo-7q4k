// seasons.py の移植。札幌の広葉樹。撮影日から色を補間する（開花予測ではなく季節を見分けるための演出）。
import { as_date } from './celestial.js';

function _fade(a, b, t) {
  const x = Math.min(1., Math.max(0., (t - a) / (b - a)));
  return x * x * (3. - 2. * x);
}

// 新緑、紅葉、落葉、春の花の強さ。月と日を用いて閏年のずれを避ける。day: { year, month, day }
export function leaf_cycle(day) {
  day = as_date(day);
  const t = day.month * 31 + day.day;
  const spring = _fade(4 * 31 + 18, 5 * 31 + 18, t) * (1. - _fade(5 * 31 + 22, 6 * 31 + 29, t));
  const autumn = _fade(9 * 31 + 26, 10 * 31 + 27, t) * (1. - _fade(11 * 31 + 2, 11 * 31 + 23, t));
  const bare = 1. - _fade(4 * 31 + 16, 5 * 31 + 12, t) + _fade(10 * 31 + 31, 11 * 31 + 24, t);
  const bloom = _fade(4 * 31 + 22, 5 * 31 + 2, t) * (1. - _fade(5 * 31 + 4, 5 * 31 + 15, t));
  return [spring, autumn, bare, bloom];
}

// r.sky_date, r.snow_opts.trees, r.wx.cover を読む
export function calendar(r) {
  let [spring, autumn, bare, bloom] = leaf_cycle(r.sky_date);
  // 「冬の木」が無効なら、日付を冬にしても落葉させない。
  if (r.snow_opts.trees) bare = Math.max(bare, r.wx.cover);
  else bare = 0.;
  return [spring, autumn, bare, bloom];
}

// 樹冠の色比は近景、遠景、ガラスの反射用の木で共通。針葉樹には適用しない（GLSL の断片）。
export const LEAVES = "\nuniform vec4 uSeason;\nvec3 seasonTint(vec3 leaf, float detail) {\n    float ratio = leaf.r/max(.001,leaf.g);\n    float b = leaf.b/max(.001,leaf.g);\n    float amber = smoothstep(.676,.769,ratio+.042*detail);\n    vec3 russet = mix(vec3(1.63,.227,.121),vec3(1.74,.49,.12),smoothstep(.425,.563,b));\n    vec3 ochre = mix(vec3(1.803,.9,.113),vec3(1.855,1.415,.235),amber);\n    vec3 autumn = mix(russet,ochre,smoothstep(.64,.739,ratio+.051*detail));\n    autumn = mix(autumn,vec3(1.852,.253,.113),smoothstep(.525,.575,b));\n    float early = 1.-smoothstep(.49,.538,b);\n    float amount = smoothstep(.0,1.,uSeason.y*(.958+.31*early+.17*detail));\n    vec3 c = mix(leaf,leaf.g*autumn,amount);\n    c = mix(c,leaf*vec3(1.39,1.187,1.07),uSeason.x);\n    // 一部の淡色の樹冠に、葉よりも明るい花の房を残す。\n    float flower = smoothstep(.701,.742,ratio)*(1.-smoothstep(.454,.495,b));\n    return mix(c,leaf.g*vec3(2.35,1.55,1.72),uSeason.w*flower*(.945+.05*detail));\n}\n";
