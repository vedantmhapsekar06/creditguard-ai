// Hand-written SVG charts: no chart library, no CDN.
import { hideTip, hover, showTip, svg } from "./dom.js";

export const C = {
  blue: "#257de0", orange: "#f47230", aqua: "#00b894", yellow: "#f2a600",
  ink: "#14202e", muted: "#5b6878", grid: "#e7e9ed", axis: "#bcc4ce", surface: "#ffffff",
};
const RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];

export function niceTicks(lo, hi, count = 4) {
  const raw = (hi - lo) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].find((s) => s * mag >= raw) * mag;
  const ticks = [];
  for (let k = Math.ceil(lo / step); k * step <= hi + step * 1e-6; k++) ticks.push(k * step);
  return ticks;
}
const root = (w, h, label, ...kids) =>
  svg("svg", { class: "chart", viewBox: `0 0 ${w} ${h}`, role: "group", "aria-label": label }, ...kids);
const text = (x, y, value, props = {}) => svg("text", { x, y, ...props }, value);
const line = (x1, y1, x2, y2, colour, props = {}) => svg("line", { x1, y1, x2, y2, stroke: colour, ...props });

const column = (x, y, w, h) => {
  const r = Math.min(4, h, w / 2);
  return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`;
};
const bar = (x, y, w, h, left = false) => {
  const r = Math.min(4, w, h / 2);
  return left
    ? `M${x + w},${y}H${x + r}Q${x},${y} ${x},${y + r}V${y + h - r}Q${x},${y + h} ${x + r},${y + h}H${x + w}Z`
    : `M${x},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h - r}Q${x + w},${y + h} ${x + w - r},${y + h}H${x}Z`;
};

/** items: {label, value|null, tip, colour?}; ref: {value, label} */
export function columns(items, { label, fmt, ref, w = 560, h = 250, max }) {
  const m = { l: 44, r: 12, t: 22, b: 30 };
  const top = max ?? Math.max(...items.map((d) => d.value ?? 0), ref?.value ?? 0, 1e-6) * 1.12;
  const y = (v) => h - m.b - (v / top) * (h - m.t - m.b);
  const slot = (w - m.l - m.r) / items.length;
  const bw = Math.min(24, slot * 0.6);
  const out = niceTicks(0, top).flatMap((t) => [
    line(m.l, y(t), w - m.r, y(t), t ? C.grid : C.axis), text(m.l - 8, y(t) + 4, fmt(t), { "text-anchor": "end" })]);
  const values = []; // drawn last, with a halo, so the reference line never cuts a number
  items.forEach((d, i) => {
    const cx = m.l + slot * (i + 0.5);
    out.push(text(cx, h - 10, d.label, { "text-anchor": "middle" }));
    if (d.value === null) { out.push(text(cx, y(0) - 6, "too few", { "text-anchor": "middle" })); return; }
    out.push(svg("path", { d: column(cx - bw / 2, y(d.value), bw, y(0) - y(d.value)), fill: d.colour ?? C.blue, ...hover(d.label, d.tip) }));
    values.push(text(cx, y(d.value) - 6, fmt(d.value), { "text-anchor": "middle", class: "value halo" }));
  });
  if (ref) {
    out.push(line(m.l, y(ref.value), w - m.r, y(ref.value), C.muted, { "stroke-width": 1.5, "stroke-dasharray": "6 4", "pointer-events": "none" }));
    out.push(text(w - m.r, 10, `- - ${ref.label}`, { "text-anchor": "end" }));
  }
  out.push(...values);
  return root(w, h, label, ...out);
}

/** Horizontal bars from a shared zero; negative values go left in blue. */
export function rows(items, { label, fmt, w = 560, left = 210, row = 30, diverging = false, max }) {
  const h = items.length * row + 6;
  const top = max ?? Math.max(...items.map((d) => Math.abs(d.value)), 1e-6);
  const pad = 58;
  const zero = diverging ? left + pad + (w - left - 2 * pad) / 2 : left;
  const span = diverging ? (w - left - 2 * pad) / 2 : w - left - pad;
  const out = [];
  items.forEach((d, i) => {
    const y = i * row + 6;
    const size = Math.max((Math.abs(d.value) / top) * span, 1.5);
    const neg = d.value < 0;
    out.push(text(left - 12, y + 14, d.label, { "text-anchor": "end" }));
    out.push(svg("path", { d: bar(neg ? zero - size : zero, y, size, 18, neg), fill: d.colour ?? C.blue, ...hover(d.label, d.tip) }));
    out.push(text(neg ? zero - size - 6 : zero + size + 6, y + 14, fmt(d.value), { class: "value", "text-anchor": neg ? "end" : "start" }));
  });
  out.push(line(zero, 0, zero, h, C.axis));
  return root(w, h, label, ...out);
}

/** series: {name, colour, points: [[x, y], ...]} sharing the same x positions. */
export function lines(series, o) {
  const { label, xfmt, yfmt, x: [x0, x1], y: [y0, y1], xlabel, ylabel, w = 560, h = 300, diagonal, vline, dots, xticks, tipTitle } = o;
  const m = { l: 50, r: 18, t: ylabel ? 24 : 12, b: xlabel ? 46 : 30 };
  const X = (v) => m.l + ((v - x0) / (x1 - x0)) * (w - m.l - m.r);
  const Y = (v) => h - m.b - ((v - y0) / (y1 - y0)) * (h - m.t - m.b);
  const out = niceTicks(y0, y1).flatMap((t) => [
    line(m.l, Y(t), w - m.r, Y(t), t === y0 ? C.axis : C.grid), text(m.l - 8, Y(t) + 4, yfmt(t), { "text-anchor": "end" })]);
  (xticks ?? niceTicks(x0, x1, 5)).forEach((t) => out.push(text(X(t), h - m.b + 18, xfmt(t), { "text-anchor": "middle" })));
  if (xlabel) out.push(text((m.l + w - m.r) / 2, h - 6, xlabel, { "text-anchor": "middle" }));
  if (ylabel) out.push(text(0, 11, ylabel));
  if (diagonal) out.push(line(X(x0), Y(x0), X(Math.min(x1, y1)), Y(Math.min(x1, y1)), C.axis));
  if (vline) out.push(line(X(vline), m.t, X(vline), h - m.b, C.muted, { "stroke-width": 1.5, "stroke-dasharray": "6 4" }));
  series.forEach((s) => {
    out.push(svg("path", { d: s.points.map(([a, b], i) => `${i ? "L" : "M"}${X(a).toFixed(1)},${Y(b).toFixed(1)}`).join(""), fill: "none", stroke: s.colour, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
    if (dots) s.points.forEach(([a, b]) => out.push(svg("circle", { cx: X(a), cy: Y(b), r: 4.5, fill: s.colour, stroke: C.surface, "stroke-width": 2 })));
  });
  const hair = line(0, m.t, 0, h - m.b, C.muted, { visibility: "hidden" });
  const chart = root(w, h, label, ...out, hair);
  const xs = series[0].points.map((p) => p[0]);
  const move = (e) => {
    const box = chart.getBoundingClientRect();
    const at = x0 + (((e.clientX - box.left) * (w / box.width) - m.l) / (w - m.l - m.r)) * (x1 - x0);
    const i = xs.reduce((best, v, k) => (Math.abs(v - at) < Math.abs(xs[best] - at) ? k : best), 0);
    hair.setAttribute("x1", X(xs[i])); hair.setAttribute("x2", X(xs[i])); hair.setAttribute("visibility", "visible");
    showTip(e, tipTitle ? tipTitle(xs[i]) : `${xlabel} ${xfmt(xs[i])}`, series.map((s) => [yfmt(s.points[i][1], true), s.name, s.colour]));
  };
  chart.append(svg("rect", { x: m.l, y: m.t, width: w - m.l - m.r, height: h - m.t - m.b, fill: "transparent", onpointermove: move, onpointerleave: () => { hair.setAttribute("visibility", "hidden"); hideTip(); } }));
  return chart;
}

export function scatter(points, { label, xfmt, yfmt, xlabel, ylabel, tip, w = 1100, h = 340 }) {
  const m = { l: 56, r: 18, t: 26, b: 46 };
  const xs = points.map((p) => p[0]), ys = points.map((p) => p[1]);
  const [x0, x1] = [Math.min(...xs), Math.max(...xs)];
  const pad = (Math.max(...ys) - Math.min(...ys)) * 0.06;
  const [y0, y1] = [Math.min(...ys, 0) - pad, Math.max(...ys, 0) + pad];
  const X = (v) => m.l + 8 + ((v - x0) / (x1 - x0 || 1)) * (w - m.l - m.r - 16);
  const Y = (v) => h - m.b - ((v - y0) / (y1 - y0)) * (h - m.t - m.b);
  const out = niceTicks(y0, y1).flatMap((t) => [
    line(m.l, Y(t), w - m.r, Y(t), Math.abs(t) < 1e-9 ? C.axis : C.grid), text(m.l - 8, Y(t) + 4, yfmt(t), { "text-anchor": "end" })]);
  niceTicks(x0, x1, 7).forEach((t) => out.push(text(X(t), h - m.b + 18, xfmt(t), { "text-anchor": "middle" })));
  out.push(text((m.l + w - m.r) / 2, h - 6, xlabel, { "text-anchor": "middle" }), text(0, 11, ylabel));
  points.forEach(([a, b]) => out.push(svg("circle", { cx: X(a), cy: Y(b), r: 4, fill: C.blue, "fill-opacity": 0.35 })));
  const ring = svg("circle", { r: 6, fill: C.blue, stroke: C.ink, "stroke-width": 1.5, visibility: "hidden" });
  const chart = root(w, h, label, ...out, ring);
  chart.append(svg("rect", {
    x: m.l, y: m.t, width: w - m.l - m.r, height: h - m.t - m.b, fill: "transparent",
    onpointermove: (e) => {
      const box = chart.getBoundingClientRect(), k = w / box.width;
      const px = (e.clientX - box.left) * k, py = (e.clientY - box.top) * k;
      const p = points.reduce((best, q) => ((X(q[0]) - px) ** 2 + (Y(q[1]) - py) ** 2 < (X(best[0]) - px) ** 2 + (Y(best[1]) - py) ** 2 ? q : best));
      ring.setAttribute("cx", X(p[0])); ring.setAttribute("cy", Y(p[1])); ring.setAttribute("visibility", "visible");
      showTip(e, ...tip(p));
    },
    onpointerleave: () => { ring.setAttribute("visibility", "hidden"); hideTip(); },
  }));
  return chart;
}

/** cells: {row, col, rate|null, clients}. One blue ramp, light to dark. */
export function heatmap(cells, { label, fmt, w = 1100 }) {
  const rowNames = [...new Set(cells.map((c) => c.row))], cols = [...new Set(cells.map((c) => c.col))];
  const left = 110, top = 26, ch = 38, cw = (w - left) / cols.length;
  const max = Math.max(...cells.map((c) => c.rate ?? 0), 0.01);
  const out = cols.map((c, i) => text(left + cw * (i + 0.5), 14, c, { "text-anchor": "middle" }));
  rowNames.forEach((r, j) => out.push(text(left - 12, top + ch * (j + 0.5) + 4, r, { "text-anchor": "end" })));
  cells.forEach((c) => {
    const x = left + cw * cols.indexOf(c.col), y = top + ch * rowNames.indexOf(c.row);
    const k = c.rate === null ? -1 : Math.min(RAMP.length - 1, Math.floor((c.rate / max) * RAMP.length));
    const shown = c.rate === null ? "too few" : fmt(c.rate);
    out.push(svg("rect", { x: x + 1, y: y + 1, width: cw - 2, height: ch - 2, rx: 4, fill: k < 0 ? "#f4f6f9" : RAMP[k], ...hover(`${c.row}, ${c.col}`, [[shown, "defaulted"], [c.clients.toLocaleString("en-US"), "clients"]]) }));
    out.push(text(x + cw / 2, y + ch / 2 + 4, shown, { "text-anchor": "middle", "pointer-events": "none", style: k < 0 ? null : `fill:${k >= 3 ? "#fff" : C.ink};font-weight:600` }));
  });
  return root(w, top + ch * rowNames.length, label, ...out);
}

/** The probability scale with its risk bands, review threshold and marker. */
export function riskScale(p, bands, colours, w = 480) {
  const X = (v) => v * w;
  const out = bands.flatMap((b) => {
    const x = X(b.from), width = X(b.to) - x - 2;
    return [svg("rect", { x, y: 26, width, height: 12, rx: 3, fill: colours[b.band], opacity: p >= b.from && (p < b.to || b.to === 1) ? 1 : 0.3 })];
  });
  const t = bands[2].from;
  out.push(line(X(t) - 1, 20, X(t) - 1, 44, C.ink, { "stroke-width": 1.5 }));
  out.push(text(X(t) - 1, 60, `Review from ${Math.round(t * 100)}%`, { "text-anchor": "start" }));
  out.push(text(w, 60, "100%", { "text-anchor": "end" }), text(0, 60, "0%"));
  out.push(svg("path", { d: `M${X(p)},23l-7,-11h14z`, fill: C.ink }));
  const scale = root(w, 64, `Risk ${Math.round(p * 100)}% on a scale from 0 to 100%`, ...out);
  scale.classList.add("fit");
  return scale;
}
