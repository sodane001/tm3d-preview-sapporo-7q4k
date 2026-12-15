// 街の時計の文字盤（アプリ版 tm3d_app.py の clock_image / star_clock_image / roman_clock_image を canvas で描く）
// → RGB のバイト列（幅×高さ×3、上の行から）

function rgb(ctx, W, H) {
  const src = ctx.getImageData(0, 0, W, H).data;
  const out = new Uint8Array(W * H * 3);
  for (let i = 0, j = 0; i < src.length; i += 4, j += 3) { out[j] = src[i]; out[j + 1] = src[i + 1]; out[j + 2] = src[i + 2]; }
  return out;
}

function canvas(W, H, fill) {
  const c = new OffscreenCanvas(W, H);
  const p = c.getContext('2d', { willReadFrequently: true });
  p.fillStyle = fill;
  p.fillRect(0, 0, W, H);
  return p;
}

function hands(txt) {
  const m = /^(\d+):(\d+)$/.exec(txt);
  return m ? [+m[1], +m[2]] : [10, 10];
}

function line(p, x0, y0, x1, y1, color, width, cap = 'round') {
  p.strokeStyle = color; p.lineWidth = width; p.lineCap = cap;
  p.beginPath(); p.moveTo(x0, y0); p.lineTo(x1, y1); p.stroke();
}

function star_clock_image(txt, W, H) {
  const p = canvas(W, H, 'rgb(30,37,50)');
  const cx = W / 2, cy = H / 2, R = Math.min(W, H) * 0.47;
  p.beginPath(); p.arc(cx, cy, R, 0, Math.PI * 2);
  p.fillStyle = 'rgb(24,52,136)'; p.fill();
  p.strokeStyle = 'rgb(214,220,232)'; p.lineWidth = R * 0.035; p.stroke();
  p.fillStyle = 'rgb(246,248,255)';
  for (let k = 0; k < 12; k++) {
    const a = k * 30 * Math.PI / 180;
    const sx = cx + Math.sin(a) * R * 0.78, sy = cy - Math.cos(a) * R * 0.78;
    const r1 = R * (k % 3 === 0 ? 0.085 : 0.062), r0 = R * (k % 3 === 0 ? 0.036 : 0.026);
    p.beginPath();
    for (let j = 0; j < 10; j++) {
      const b = j * 36 * Math.PI / 180, rr = j % 2 === 0 ? r1 : r0;
      const x = sx + Math.sin(b) * rr, y = sy - Math.cos(b) * rr;
      j === 0 ? p.moveTo(x, y) : p.lineTo(x, y);
    }
    p.closePath(); p.fill();
  }
  const [hh, mm] = hands(txt);
  for (const [ang, ln, wd] of [[(hh % 12) * 30 + mm * 0.5, 0.46, 0.06], [mm * 6, 0.68, 0.042]]) {
    const a = ang * Math.PI / 180;
    line(p, cx - Math.sin(a) * R * 0.1, cy + Math.cos(a) * R * 0.1, cx + Math.sin(a) * R * ln, cy - Math.cos(a) * R * ln, 'rgb(250,251,255)', R * wd);
  }
  p.beginPath(); p.arc(cx, cy, R * 0.05, 0, Math.PI * 2); p.fill();
  return rgb(p, W, H);
}

function roman_clock_image(txt, W, H) {
  const p = canvas(W, H, 'rgb(226,224,206)');
  const cx = W / 2, cy = H / 2, R = Math.min(W, H) * 0.47;
  p.beginPath(); p.arc(cx, cy, R, 0, Math.PI * 2);
  p.fillStyle = 'rgb(250,249,244)'; p.fill();
  p.strokeStyle = 'rgb(52,48,44)'; p.lineWidth = R * 0.05; p.stroke();
  p.beginPath(); p.arc(cx, cy, R * 0.62, 0, Math.PI * 2); p.lineWidth = R * 0.012; p.stroke();
  for (let k = 0; k < 60; k++) {
    const a = k * 6 * Math.PI / 180, big = k % 5 === 0;
    const r0 = R * (big ? 0.66 : 0.86);
    line(p, cx + Math.sin(a) * r0, cy - Math.cos(a) * r0, cx + Math.sin(a) * R * 0.92, cy - Math.cos(a) * R * 0.92,
      'rgb(30,28,26)', R * (big ? 0.05 : 0.012), 'butt');
  }
  const [hh, mm] = hands(txt);
  for (const [ang, ln, wd] of [[(hh % 12) * 30 + mm * 0.5, 0.5, 0.07], [mm * 6, 0.8, 0.045]]) {
    const a = ang * Math.PI / 180;
    line(p, cx - Math.sin(a) * R * 0.12, cy + Math.cos(a) * R * 0.12, cx + Math.sin(a) * R * ln, cy - Math.cos(a) * R * ln, 'rgb(24,22,20)', R * wd);
  }
  p.fillStyle = 'rgb(24,22,20)';
  p.beginPath(); p.arc(cx, cy, R * 0.06, 0, Math.PI * 2); p.fill();
  return rgb(p, W, H);
}

export function clock_image(txt, W, H, style = null) {
  if (style === 'star') return star_clock_image(txt, W, H);
  if (style === 'roman') return roman_clock_image(txt, W, H);
  const p = canvas(W, H, 'rgb(11,13,16)');
  p.strokeStyle = 'rgb(58,63,70)'; p.lineWidth = 8;
  p.strokeRect(4, 4, W - 8, H - 8);
  const px = Math.round(H * 0.78);
  p.font = `bold ${px}px Consolas, "Courier New", monospace`;
  p.textBaseline = 'alphabetic';
  const tw = p.measureText(txt).width;
  const asc = p.measureText(txt).fontBoundingBoxAscent || px * 0.8;
  const x = (W - tw) / 2, y = H / 2 + asc * 0.38;
  p.lineJoin = 'round';
  for (const [k, a] of [[6, 40], [3, 90]]) {      // 文字のにじみ
    p.strokeStyle = `rgba(255,255,255,${a / 255})`; p.lineWidth = k;
    p.strokeText(txt, x, y);
  }
  p.fillStyle = 'rgb(244,247,255)';
  p.textAlign = 'center'; p.textBaseline = 'middle';
  p.fillText(txt, W / 2, H * 0.04 + H / 2);
  return rgb(p, W, H);
}
