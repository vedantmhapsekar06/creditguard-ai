import { C, columns, heatmap, lines, riskScale, rows, scatter } from "./charts.js";
import { $, card, compact, el, legend, num, pct, svg, table } from "./dom.js";

const BAND_COLOUR = { Low: "#0aac23", Moderate: "#fbb315", High: "#f18a59", "Very high": "#dc3c3d" };
const MONTHS = ["Sep", "Aug", "Jul", "Jun", "May", "Apr"];

async function api(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) throw new Error(`The server answered ${response.status} for ${path}`);
  return response.json();
}
function fail(error) {
  $("error").textContent = `${error.message}. Check that the server is running, then reload.`;
  $("error").hidden = false;
}

/* ---------- Portfolio ---------- */
const FILTERS = { limit: "Credit limit (NT$)", age: "Age", sex: "Sex", education: "Education", marriage: "Marital status" };

async function initPortfolio() {
  const options = await api("/api/portfolio/options");
  $("filters").replaceChildren(
    ...Object.entries(FILTERS).map(([name, label]) => el("label", {}, label,
      el("select", { name }, el("option", { value: "" }, "All"), options[name].map((o) => el("option", { value: o }, o))))),
    el("button", { type: "reset" }, "Clear filters"));
  $("filters").addEventListener("change", drawPortfolio);
  $("filters").addEventListener("reset", () => setTimeout(drawPortfolio));
  await drawPortfolio();
}

let portfolioRequest = 0;
async function drawPortfolio() {
  const mine = ++portfolioRequest;
  $("portfolio-body").classList.add("busy");
  try {
    const d = await api(`/api/portfolio?${new URLSearchParams(new FormData($("filters")))}`);
    if (mine === portfolioRequest) renderPortfolio(d);
  } catch (error) { fail(error); } finally {
    if (mine === portfolioRequest) $("portfolio-body").classList.remove("busy");
  }
}

function renderPortfolio(d) {
  const tile = (label, value) => el("div", { class: "tile" }, el("span", {}, label), el("strong", {}, value));
  $("tiles").replaceChildren(
    tile("Clients", num(d.clients)), tile("Default rate", pct(d.default_rate, 1)),
    tile("Total owed, September", `NT$${compact(d.owed)}`),
    tile("Owed by those who defaulted", `NT$${compact(d.owed_by_defaulters)}`));

  const ref = { value: d.overall_rate, label: `All clients ${pct(d.overall_rate)}` };
  const rateChart = (id, key, title, note, extra = {}) => {
    const items = d.charts[key].map((r) => ({ label: r.label, value: r.rate, tip: [[pct(r.rate, 1), "defaulted"], [num(r.clients), "clients"]] }));
    card(id, { title, note, body: columns(items, { label: title, fmt: (v) => pct(v), ref, ...extra }),
      data: [["Group", "Clients", "Default rate"], d.charts[key].map((r) => [r.label, num(r.clients), pct(r.rate, 1)])] });
  };
  rateChart("c-status", "status", "Default rate by September repayment status", "“Carried balance” means the client paid at least the minimum but not everything.", { w: 1100, h: 270 });
  rateChart("c-use", "use", "Default rate by share of limit used", "September bill divided by credit limit.");
  rateChart("c-paid", "paid", "Default rate by average share of bill paid", "Average over five months.");

  const late = d.months.map((m, i) => [i, m.late2]);
  card("c-months", {
    title: "Clients two or more months late, by month",
    note: "One-month delays are left out: the source records them almost only for September.",
    body: lines([{ name: "two or more months late", colour: C.blue, points: late }], {
      label: "Share of clients late", x: [-0.2, 5.2], y: [0, Math.max(0.2, ...late.map((p) => p[1])) * 1.1], dots: true, h: 250,
      xticks: [0, 1, 2, 3, 4, 5], xfmt: (i) => d.months[i].month, yfmt: (v, full) => pct(v, full ? 1 : 0), tipTitle: (i) => d.months[i].month }),
    data: [["Month", "Two or more months late"], d.months.map((m) => [m.month, pct(m.late2, 1)])],
  });
  card("c-bands", {
    title: "Observed default rate in each risk band",
    note: `What happened to the ${num(d.holdout_clients)} hold-out clients in this selection, grouped by predicted risk.`,
    body: columns(d.bands.map((b) => ({ label: b.band, value: b.rate, tip: [[pct(b.rate, 1), "defaulted"], [num(b.clients), "clients"]] })), { label: "Default rate by risk band", fmt: (v) => pct(v), ref }),
    data: [["Risk band", "Clients", "Default rate"], d.bands.map((b) => [b.band, num(b.clients), pct(b.rate, 1)])],
  });
  card("c-heat", {
    title: "Default rate by credit limit and repayment status",
    note: "Darker means more defaults. Groups under 30 clients are not shown.",
    body: el("div", { class: "scroll" }, heatmap(d.heatmap, { label: "Default rate by limit and status", fmt: (v) => pct(v) })),
    data: [["Limit (NT$)", "Status", "Clients", "Default rate"], d.heatmap.filter((c) => c.clients).map((c) => [c.row, c.col, num(c.clients), pct(c.rate, 1)])],
  });
}

/* ---------- Assess ---------- */
const STATUS = [[-2, "No spending"], [-1, "Paid in full"], [0, "Carried balance"], [1, "1 month overdue"],
  ...[2, 3, 4, 5, 6, 7, 8].map((n) => [n, `${n} months overdue`])];
const state = { loaded: null, start: null, bands: [] };

async function initAssess() {
  state.bands = (await results()).model.bands;
  $("history").replaceChildren(...MONTHS.map((month, i) => el("tr", {}, el("th", { scope: "row" }, month),
    el("td", {}, el("select", { name: "pay_status", "aria-label": `${month} status` }, STATUS.map(([v, t]) => el("option", { value: v }, t)))),
    el("td", {}, el("input", { type: "number", name: "bill_amt", required: true, min: -1000000, max: 10000000, "aria-label": `${month} bill` })),
    el("td", {}, el("input", { type: "number", name: "pay_amt", required: true, min: 0, max: 10000000, "aria-label": `${month} payment` })))));
  $("band-buttons").replaceChildren(...["Low", "Moderate", "High", "Very high"].map((band) =>
    el("button", { type: "button", onclick: () => loadClient(band).catch(fail) }, `${band} risk`)));
  let timer;
  $("client-form").addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(() => assess().catch(fail), 250); });
  $("client-form").addEventListener("submit", (e) => e.preventDefault());
  await loadClient("High");
}

const fields = (name) => [...$("client-form").querySelectorAll(`[name=${name}]`)];

async function loadClient(band) {
  const client = await api(`/api/clients/random?band=${encodeURIComponent(band)}`);
  $("limit").value = client.inputs.limit_bal;
  for (const name of ["pay_status", "bill_amt", "pay_amt"]) {
    fields(name).forEach((field, i) => { field.value = client.inputs[`${name}_${i + 1}`]; });
  }
  Object.assign(state, { loaded: client, start: null });
  await assess();
}

let assessRequest = 0;
async function assess() {
  if (!$("client-form").checkValidity()) {
    $("result").replaceChildren(el("p", {}, "Fill in every amount to see the risk. Payments can't be negative, and the limit must be at least NT$1,000."));
    $("reasons").hidden = true;
    ++assessRequest;
    return;
  }
  const mine = ++assessRequest;
  const read = (name) => fields(name).map((f) => Number(f.value));
  const answer = await api("/api/predict", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ limit_bal: Number($("limit").value), pay_status: read("pay_status"), bill_amt: read("bill_amt"), pay_amt: read("pay_amt") }),
  });
  if (mine !== assessRequest) return;
  state.start ??= answer.probability;
  renderResult(answer);
}

function verdictIcon(flagged) {
  return svg("svg", { width: 24, height: 24, viewBox: "0 0 24 24", "aria-hidden": "true" },
    svg("circle", { cx: 12, cy: 12, r: 11, fill: flagged ? BAND_COLOUR["Very high"] : BAND_COLOUR.Low }),
    svg("path", { d: flagged ? "M12 6v7M12 16.500v.5" : "M7 12.500l3.500 3.500 6.500-7", fill: "none", stroke: "#fff", "stroke-width": 2.4, "stroke-linecap": "round", "stroke-linejoin": "round" }));
}

const oddsText = (shap) => `×${Math.exp(shap).toFixed(2)}`;
function featureValue(r) {
  if (r.feature.startsWith("util") || r.feature.startsWith("pay_ratio")) return pct(r.value);
  if (/^(limit|bill|pay)_/.test(r.feature)) return `NT$${num(r.value)}`;
  if (r.feature.endsWith("_now")) return r.value ? "yes" : "no";
  return num(r.value);
}

function summary(a) {
  const up = a.reasons.find((r) => r.shap > 0), down = a.reasons.find((r) => r.shap < 0);
  const say = (r) => el("li", {}, el("strong", {}, r.label), `: ${featureValue(r)}`);
  return el("div", { class: "split tight" },
    up && el("div", {}, el("h3", {}, "Raises risk most"), el("ul", {}, a.reasons.filter((r) => r.shap > 0).slice(0, 3).map(say))),
    down && el("div", {}, el("h3", {}, "Lowers risk most"), el("ul", {}, a.reasons.filter((r) => r.shap < 0).slice(0, 3).map(say))));
}

function renderResult(a) {
  const change = a.probability - state.start;
  const reveal = el("button", { type: "button", onclick: () => reveal.replaceWith(el("strong", {}, state.loaded.defaulted ? "They defaulted." : "They paid.")) }, "Show what happened");
  $("result").replaceChildren(
    el("div", { class: "hero" }, el("strong", {}, pct(a.probability)),
      el("div", {}, el("p", {}, "chance of default next month"),
        el("p", {}, a.percentile >= 1 ? `Riskier than ${Math.min(a.percentile, 99)}% of hold-out clients` : "Among the safest 1% of hold-out clients"))),
    riskScale(a.probability, state.bands, BAND_COLOUR),
    el("div", { class: "verdict" }, verdictIcon(a.flagged), a.flagged ? `${a.band} risk: refer for review` : `${a.band} risk: no action needed`),
    summary(a),
    Math.abs(change) >= 0.005
      ? el("p", {}, `Your edits moved the risk ${change > 0 ? "up" : "down"} from ${pct(state.start)} to ${pct(a.probability)}. This shows how the model reacts, not what would happen to the client.`)
      : el("p", { class: "hint" }, "Change any value to see how the model reacts."),
    el("div", { class: "outcome" }, `Loaded from client ${state.loaded.id}.`, reveal));

  $("reasons").hidden = false;
  const colour = (v) => (v > 0 ? C.orange : C.blue);
  const item = (label, shap, extra = []) => ({ label, value: shap, colour: colour(shap), tip: [...extra, [oddsText(shap), "effect on the odds"]] });
  const chart = (items, label) => rows(items, { label, fmt: oddsText, diverging: true, left: 215 });
  const top = a.reasons.slice(0, 8);
  card("reasons", {
    title: "Why this score",
    note: `The starting point is ${pct(a.base_probability)}, close to the overall default rate. Each bar multiplies the odds of default: ×2.00 doubles them, ×0.50 halves them. All bars together give the score above.`,
    legend: legend([["Raises risk", C.orange], ["Lowers risk", C.blue]], true),
    body: el("div", { class: "split" },
      el("div", {}, el("h3", {}, "By theme"), chart(a.groups.map((g) => item(g.group, g.shap)), "Effect by theme")),
      el("div", {}, el("h3", {}, "Eight strongest details"), chart(top.map((r) => item(r.label, r.shap, [[featureValue(r), "this client"]])), "Effect by feature"))),
    data: [["Feature", "This client", "Effect on odds"], a.reasons.map((r) => [r.label, featureValue(r), oddsText(r.shap)])],
  });
}

/* ---------- Model results ---------- */
let cached;
const results = () => (cached ??= api("/api/results"));

async function initModels() {
  const r = await results();
  const best = r.test.models[0], at = r.test.at_threshold;
  $("models-lead").textContent = `Four model families were compared by five-fold cross-validation on ${num(r.data.train)} clients. The best was tuned, then scored once on ${num(r.data.test)} clients held back from the start.`;
  const tile = (label, value) => el("div", { class: "tile" }, el("span", {}, label), el("strong", {}, value));
  $("model-tiles").replaceChildren(
    tile(`ROC-AUC (95% range ${r.test.ci.roc_auc.map((v) => v.toFixed(2)).join("–")})`, best.roc_auc.toFixed(3)),
    tile(`PR-AUC (chance level ${r.data.default_rate.toFixed(2)})`, best.pr_auc.toFixed(3)),
    tile(`Defaults caught at ${pct(at.threshold)} threshold`, pct(at.recall)),
    tile("Flagged clients who defaulted", pct(at.precision)));

  const palette = [C.blue, C.orange, C.aqua, C.yellow];
  const names = Object.keys(r.curves);
  const curve = (key) => names.map((name, i) => ({ name, colour: palette[i], points: r.curves[name].x.map((x, k) => [x, r.curves[name][key][k]]) }));
  const share = (v, full) => pct(v, full ? 1 : 0);
  const pointsTable = (key, x, step = 10) => [[x, ...names], r.curves[names[0]].x.filter((_, k) => k % step === 0).map((v, i) => [pct(v), ...names.map((n) => pct(r.curves[n][key][i * step], 1))])];
  card("c-roc", { title: "ROC curve", note: "Share of defaults caught against share of good clients wrongly flagged.", legend: legend(names.map((n, i) => [n, palette[i]])),
    body: lines(curve("tpr"), { label: "ROC curve", x: [0, 1], y: [0, 1], xfmt: share, yfmt: share, xlabel: "False alarm rate", ylabel: "Defaults caught", diagonal: true }), data: pointsTable("tpr", "False alarm rate") });
  card("c-pr", { title: "Precision and recall", note: "How many flagged clients really default as more defaults are caught.", legend: legend(names.map((n, i) => [n, palette[i]])),
    body: lines(curve("precision").map((s) => ({ ...s, points: s.points.slice(2) })), { label: "Precision-recall curve", x: [0, 1], y: [0, 1], xfmt: share, yfmt: share, xlabel: "Defaults caught", ylabel: "Flagged clients who default" }), data: pointsTable("precision", "Defaults caught") });
  card("c-cal", { title: "Predicted risk matches what happened", note: "Ten equal groups of hold-out clients. On the grey line, prediction equals reality.",
    body: lines([{ name: "defaulted", colour: C.blue, points: r.calibration.map((c) => [c.predicted, c.observed]) }], { label: "Calibration", x: [0, 0.8], y: [0, 0.8], xfmt: share, yfmt: share, xlabel: "Predicted risk", ylabel: "Observed default rate", diagonal: true, dots: true, h: 470, tipTitle: (x) => `Predicted ${pct(x, 1)}` }),
    data: [["Predicted", "Observed", "Clients"], r.calibration.map((c) => [pct(c.predicted, 1), pct(c.observed, 1), num(c.n)])] });

  const cv = [...r.cv].sort((a, b) => b.pr_auc - a.pr_auc);
  $("c-cv").replaceChildren(
    el("div", { class: "card-head" }, el("div", {}, el("h2", {}, "Models and imbalance treatments"), el("p", {}, "Cross-validated, before tuning. Resampling and class weights did not rank clients better, so imbalance is handled by the threshold instead."))),
    table(["Model", "Treatment", "ROC-AUC", "PR-AUC"], cv.map((m) => [m.label, m.strategy_label, m.roc_auc.toFixed(3), `${m.pr_auc.toFixed(3)} ± ${m.pr_auc_std.toFixed(3)}`]), 0));
  const rule = r.test.rule_two_months_late, half = r.test.at_half;
  $("c-test").replaceChildren(
    el("div", { class: "card-head" }, el("div", {}, el("h2", {}, "Hold-out results"), el("p", {}, `Each family uses its best imbalance treatment. Precision, recall and F1 use the shipped ${pct(at.threshold)} threshold. For comparison, the simple rule “two or more months late” catches ${pct(rule.recall)} of defaults with ${pct(rule.precision)} precision; the shipped model at a 50% threshold catches ${pct(half.recall)} with ${pct(half.precision)}.`))),
    table(["Model", "ROC-AUC", "PR-AUC", "KS", "Brier (lower is better)", "Precision", "Recall", "F1"], r.test.models.map((m) => [m.label, ...[m.roc_auc, m.pr_auc, m.ks, m.brier, m.precision, m.recall, m.f1].map((v) => v.toFixed(3))]), 0));
  initThreshold(r);
}

function initThreshold(r) {
  const grid = r.thresholds;
  const cost = el("input", { type: "range", min: 1, max: 15, step: 1, value: r.model.cost_ratio, id: "cost" });
  const cut = el("input", { type: "range", min: 0, max: grid.length - 1, step: 1, id: "cut" });
  cut.value = grid.findIndex((t) => Math.abs(t.threshold - r.model.threshold) < 1e-6);
  const costText = el("span", {}), cutText = el("span", {}), counts = el("div", { class: "outcomes" }), plot = el("div", {}), advice = el("p", { class: "hint" });
  const draw = () => {
    const ratio = Number(cost.value), t = grid[Number(cut.value)];
    const total = (g) => (g.fp + ratio * g.fn) / (t.tp + t.fp + t.tn + t.fn);
    const best = grid.reduce((a, b) => (total(b) < total(a) ? b : a));
    costText.textContent = `A missed default costs as much as ${ratio} false alarm${ratio > 1 ? "s" : ""}`;
    cutText.textContent = `Refer clients from ${pct(t.threshold)} risk`;
    const box = (v, label) => el("div", {}, el("strong", {}, num(v)), el("span", {}, label));
    counts.replaceChildren(box(t.tp, `defaults caught (${pct(t.recall)})`), box(t.fn, "defaults missed"), box(t.fp, "good clients referred"), box(t.tn, "good clients left alone"));
    const values = grid.map((g) => [g.threshold, total(g)]);
    plot.replaceChildren(lines([{ name: "cost per client", colour: C.blue, points: values }], { label: "Cost by threshold", w: 1100, h: 260, x: [0, 0.9], y: [0, Math.max(...values.map((v) => v[1])) * 1.08], xfmt: (v) => pct(v), yfmt: (v, full) => v.toFixed(full ? 3 : 1), xlabel: "Threshold", ylabel: "Cost per client, in false alarms", vline: t.threshold }));
    advice.textContent = `On these hold-out clients the cheapest threshold at this cost is ${pct(best.threshold)}. The shipped ${pct(r.model.threshold)} was chosen on training clients at ${r.model.cost_ratio} to 1, which is an assumption, not a fact from the data.`;
  };
  cost.addEventListener("input", draw); cut.addEventListener("input", draw);
  $("c-threshold").replaceChildren(
    el("div", { class: "card-head" }, el("div", {}, el("h2", {}, "Choose where to draw the line"), el("p", {}, "The right threshold depends on what mistakes cost. Move the sliders to see the trade-off."))),
    el("div", { class: "controls" }, el("label", {}, costText, cost), el("label", {}, cutText, cut)), counts, plot, advice);
  draw();
}

/* ---------- Drivers ---------- */
async function initDrivers() {
  const { shap } = await results();
  const bars = (id, title, note, items) => card(id, { title, note,
    body: rows(items.map((d) => ({ ...d, tip: [[d.value.toFixed(3), "average push, in log-odds"]] })), { label: title, fmt: (v) => v.toFixed(2), left: 250 }),
    data: [["Name", "Average push (log-odds)"], items.map((d) => [d.label, d.value.toFixed(3)])] });
  bars("c-groups", "Late payments matter most", "Average size of the push from each theme, up or down.", shap.groups.map((g) => ({ label: g.group, value: g.importance })));
  bars("c-importance", "Ten strongest features", "Average size of the push from each feature.", shap.features.slice(0, 10).map((f) => ({ label: f.label, value: f.importance })));

  const picker = el("select", { class: "picker", "aria-label": "Feature" }, Object.keys(shap.dependence).map((n) => el("option", { value: n }, shap.features.find((f) => f.name === n).label)));
  const plot = el("div", {});
  const draw = () => {
    const name = picker.value, d = shap.dependence[name], label = picker.selectedOptions[0].textContent;
    const share = name.startsWith("util") || name.startsWith("pay_ratio");
    const money = /^(limit|bill|pay)_/.test(name) && !share;
    const fmt = (v) => (share ? pct(v) : money ? compact(v) : String(+v.toFixed(1)));
    // A handful of huge accounts would squash everyone else against the axis.
    const cap = [...d.x].sort((a, b) => a - b)[Math.floor(d.x.length * 0.98)];
    const points = d.x.map((x, i) => [x, d.shap[i]]).filter((p) => !money || p[0] <= cap);
    plot.replaceChildren(scatter(points, { label, xfmt: fmt, yfmt: (v) => v.toFixed(1), xlabel: money ? `${label} (NT$, top 2% not shown)` : label, ylabel: "Push on risk (log-odds)", tip: (p) => [label, [[fmt(p[0]), "value"], [oddsText(p[1]), "effect on the odds"]]] }));
  };
  picker.addEventListener("change", draw);
  $("c-dependence").replaceChildren(el("div", { class: "card-head" }, el("div", {}, el("h2", {}, "How one feature moves the risk"), el("p", {}, "Each dot is one of 700 hold-out clients. Above zero raises risk, below lowers it.")), picker), plot);
  draw();
}

/* ---------- Fairness ---------- */
const FAIR = {
  recall: ["Defaults caught", "Of clients who defaulted, the share that was flagged."],
  false_alarm_rate: ["Good clients wrongly flagged", "Of clients who paid, the share that was flagged."],
  flagged: ["Flagged for review", "Share of all clients in the group that was flagged."],
  roc_auc: ["Ranking quality (ROC-AUC)", "How well risk is ordered inside the group."],
};
async function initFairness() {
  const r = await results();
  const picker = el("select", { class: "picker", "aria-label": "Measure" }, Object.entries(FAIR).map(([k, [t]]) => el("option", { value: k }, t)));
  picker.value = "false_alarm_rate";
  const note = el("p", {}), plot = el("div", { class: "facets" });
  const titles = { sex: "Sex", age: "Age", education: "Education", marriage: "Marital status" };
  const draw = () => {
    const key = picker.value, fmt = key === "roc_auc" ? (v) => v.toFixed(2) : (v) => pct(v);
    note.textContent = FAIR[key][1];
    plot.replaceChildren(...Object.entries(r.fairness).map(([attribute, groups]) => el("div", {}, el("h3", {}, titles[attribute]),
      rows(groups.map((g) => ({ label: g.clients < 100 ? `${g.value} *` : g.value, value: g[key], tip: [[fmt(g[key]), FAIR[key][0].toLowerCase()], [num(g.clients), "clients"], [pct(g.default_rate), "really defaulted"]] })), { label: titles[attribute], fmt, w: 300, left: 115, row: 32, max: 1 }))));
  };
  picker.addEventListener("change", draw);
  $("c-fair").replaceChildren(el("div", { class: "card-head" }, el("div", {}, el("h2", {}, `Results by group at the ${pct(r.model.threshold)} threshold`), note), picker), plot, el("p", { class: "hint" }, "* Fewer than 100 clients: too few to read much into."));
  draw();

  const base = r.ablation[0].pr_auc;
  $("c-ablation").replaceChildren(el("div", { class: "card-head" }, el("div", {}, el("h2", {}, "Leaving personal attributes out costs almost nothing"), el("p", {}, "Cross-validated on training clients with the same model settings. All differences are far smaller than the spread between folds."))),
    table(["Features given to the model", "ROC-AUC", "PR-AUC", "Difference"], r.ablation.map((a) => [a.variant, a.roc_auc.toFixed(4), `${a.pr_auc.toFixed(4)} ± ${a.pr_auc_std.toFixed(3)}`, a === r.ablation[0] ? "–" : `${a.pr_auc >= base ? "+" : "−"}${Math.abs(a.pr_auc - base).toFixed(4)}`]), 0));
  $("c-limits").replaceChildren(el("div", { class: "card-head" }, el("h2", {}, "What this model can't tell you")), el("ul", { class: "limits" }, [
    "The clients are from one bank in Taiwan in 2005, during a card debt crisis. Scores should not be carried over to other countries or years.",
    "There is no income, employment or credit bureau data, which limits how well any model can do here.",
    "The history covers six months and a single outcome month, so changes over time can't be tested.",
    "SHAP explains what the model reacted to. It does not show what causes someone to default.",
    "Removing personal attributes does not guarantee equal treatment, because other features can stand in for them.",
  ].map((t) => el("li", {}, t))));
}

/* ---------- Pages ---------- */
const PAGES = { portfolio: initPortfolio, assess: initAssess, models: initModels, drivers: initDrivers, fairness: initFairness };
const ready = new Set();
function route() {
  const page = location.hash.slice(1) in PAGES ? location.hash.slice(1) : "portfolio";
  for (const section of document.querySelectorAll(".page")) section.hidden = section.id !== page;
  for (const link of document.querySelectorAll(".rail nav a")) {
    if (link.hash === `#${page}`) link.setAttribute("aria-current", "page"); else link.removeAttribute("aria-current");
  }
  scrollTo(0, 0);
  if (!ready.has(page)) { ready.add(page); PAGES[page]().catch((error) => { ready.delete(page); fail(error); }); }
}
addEventListener("hashchange", route);
route();
