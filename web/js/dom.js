// Small helpers. Text always goes in through text nodes, never innerHTML.
const SVG_NS = "http://www.w3.org/2000/svg";

function build(node, props, children) {
  for (const [key, value] of Object.entries(props ?? {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children.flat().filter((c) => c !== null && c !== undefined));
  return node;
}

export const el = (tag, props, ...children) => build(document.createElement(tag), props, children);
export const svg = (tag, props, ...children) =>
  build(document.createElementNS(SVG_NS, tag), props, children);
export const $ = (id) => document.getElementById(id);

export const pct = (v, digits = 0) =>
  v === null || v === undefined ? "–" : `${(v * 100).toFixed(digits)}%`;
export const num = (v) => Math.round(v).toLocaleString("en-US");
export const compact = (v) =>
  new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(v);

const tip = $("tip");
function place(x, y) {
  const box = tip.getBoundingClientRect();
  tip.style.left = `${Math.max(8, Math.min(x + 14, innerWidth - box.width - 8))}px`;
  tip.style.top = `${y + 18 + box.height > innerHeight ? y - box.height - 12 : y + 18}px`;
}
/** rows: [value, label, colour?] */
export function showTip(event, title, rows) {
  tip.replaceChildren(
    el("div", {}, title),
    ...rows.map(([value, label, colour]) =>
      el("div", {}, colour && el("i", { style: `background:${colour}` }), el("b", {}, value), el("span", {}, label))),
  );
  tip.hidden = false;
  const box = event.target.getBoundingClientRect();
  place(event.clientX ?? box.left + box.width / 2, event.clientY ?? box.top);
}
export const hideTip = () => { tip.hidden = true; };
export const hover = (title, rows) => ({
  class: "mark", tabindex: 0, "aria-label": `${title}: ${rows.map((r) => `${r[0]} ${r[1]}`).join(", ")}`,
  onpointermove: (e) => showTip(e, title, rows), onpointerleave: hideTip,
  onfocus: (e) => showTip(e, title, rows), onblur: hideTip,
});

export function table(columns, rows, best) {
  return el("div", { class: "scroll" }, el("table", {},
    el("thead", {}, el("tr", {}, columns.map((c, i) => el("th", { scope: "col", class: i ? "num" : null }, c)))),
    el("tbody", {}, rows.map((r, k) => el("tr", { class: k === best ? "best" : null },
      r.map((v, i) => el("td", { class: i ? "num" : null }, String(v))))))));
}

/** Fill a card: heading, note, chart, and a switch to the numbers behind the chart. */
export function card(id, { title, note, legend, body, data }) {
  const host = $(id);
  const wasTable = host.dataset.view === "table";
  const chart = el("div", { hidden: wasTable }, legend, body);
  const numbers = data && el("div", { hidden: !wasTable }, table(...data));
  const toggle = data && el("button", {
    class: "link", type: "button",
    onclick: () => {
      const show = host.dataset.view !== "table";
      host.dataset.view = show ? "table" : "chart";
      chart.hidden = show; numbers.hidden = !show;
      toggle.textContent = show ? "Show chart" : "Show table";
    },
  }, wasTable ? "Show chart" : "Show table");
  host.replaceChildren(
    el("div", { class: "card-head" }, el("div", {}, el("h2", {}, title), note && el("p", {}, note)), toggle),
    chart, ...(numbers ? [numbers] : []));
}

export const legend = (items, box = false) => el("div", { class: "legend" },
  items.map(([name, colour]) => el("span", {}, el("i", { class: box ? "box" : null, style: `background:${colour}` }), name)));
