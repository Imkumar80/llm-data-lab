// Log text comes from strangers: it is only ever added with textContent, never as HTML.
const OUTCOMES = {
  sft: ["Exported for SFT", "#1414ff", "#fff"],
  pass_unused: ["Passed, not exported", "#8f8fff", "#0a0a0a"],
  fail_paired: ["Failed, used in a DPO pair", "#f2a900", "#0a0a0a"],
  fail_unused: ["Failed, not used", "#f8d98a", "#0a0a0a"],
  broken: ["Broken tool calls", "#d3110a", "#fff"],
  server_error: ["Ended on a server error", "#7d0a06", "#fff"],
  duplicate: ["Duplicate", "#6a2fd0", "#fff"],
  unlabelled: ["No pass or fail label", "#5b6675", "#fff"],
  stale: ["Marked stale", "#9aa3af", "#0a0a0a"],
  unreadable: ["Could not be read", "#0a0a0a", "#fff"],
};
const ROLES = { system: ["System", "#9aa3af"], user: ["User", "#0a0a0a"], assistant: ["Assistant", "#1414ff"], thinking: ["Thinking", "#8f8fff"], tool: ["Tool results", "#f2a900"] };
const STAGES = { opening: "Look at the first records", reading: "Read and redact", checking: "Check every record", writing: "Write the training files" };
const FOLD = 1500;

const main = document.getElementById("main"), bar = document.getElementById("bar"), live = document.getElementById("live");
const number = (n) => Number(n).toLocaleString("en");
const plural = (n, word) => `${number(n)} ${word}${n === 1 ? "" : "s"}`;
const share = (n, all) => (all ? `${((100 * n) / all).toFixed(n && n / all < 0.1 ? 1 : 0)}%` : "0%");
const size = (n) => (n >= 1e9 ? `${(n / 1e9).toFixed(2)} GB` : n >= 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1e3))} KB`);
const time = (s) => (s >= 60 ? `${Math.floor(s / 60)} min ${Math.round(s % 60)} s` : `${s < 10 ? s.toFixed(1) : Math.round(s)} s`);

function h(tag, props = {}, ...children) {
  const svg = ["svg", "g", "path", "rect", "text", "tspan"].includes(tag) || props.svg;
  const el = svg ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
  for (const [name, value] of Object.entries(props)) {
    if (name === "svg" || value === undefined || value === null || value === false) continue;
    if (name.startsWith("on")) el.addEventListener(name.slice(2), value);
    else if (name === "style") for (const [k, v] of Object.entries(value)) el.style.setProperty(k, v);
    else el.setAttribute(name, value === true ? "" : value);
  }
  el.append(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
  return el;
}

async function api(path, options = {}) {
  let reply;
  try {
    reply = await fetch(`/api/${path}`, { ...options, headers: options.method ? { "X-Studio": "1", "Content-Type": "application/json" } : {} });
  } catch {
    throw new Error("The studio has stopped. Start it again in the terminal, then open the new address.");
  }
  const body = await reply.json();
  if (!reply.ok) throw new Error(body.error);
  return body;
}
const post = (path, body = {}) => api(path, { method: "POST", body: JSON.stringify(body) });

let view = 0; // Replies for a page that was left are ignored.
let uploading = null;
const show = (...children) => { main.replaceChildren(...children.flat()); };
const failed = (error) => h("div", { class: "error", role: "alert" }, error.message ?? error);
const tag = (outcome) => { const [name, back, front] = OUTCOMES[outcome]; return h("span", { class: "tag", style: { background: back, color: front } }, name); };

function header(run, page) {
  const links = run && run.stage === "done" ? [["overview", "Overview"], ["records", "Records"], ["pairs", "DPO pairs"], ["tokens", "Tokens"], ["export", "Export"]] : [];
  bar.replaceChildren(h("div", { class: "wrap" },
    h("a", { class: "brand", href: "#/" }, h("img", { src: "/static/logo.svg", alt: "", width: "30", height: "30" }), "LLM Data Lab Studio"),
    run && h("span", { class: "file", title: run.name }, run.name, run.example && " (made up)"),
    links.length > 0 && h("nav", { "aria-label": "Workspace" }, links.map(([id, name]) => h("a", { href: `#/run/${run.id}/${id}`, "aria-current": page === id ? "page" : null }, name)))));
}

// Start page

async function start() {
  header();
  const mine = view, problem = h("div");
  const input = h("input", { type: "file", accept: ".jsonl,.json,.parquet", class: "sr", id: "file", tabindex: "-1", "aria-hidden": "true", onchange: () => input.files[0] && upload(input.files[0], problem) });
  const drop = h("div", { class: "drop",
    ondragover: (e) => { e.preventDefault(); drop.classList.add("over"); },
    ondragleave: () => drop.classList.remove("over"),
    ondrop: (e) => { e.preventDefault(); drop.classList.remove("over"); if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0], problem); } },
    h("svg", { class: "arrow", viewBox: "0 0 120 130", "aria-hidden": "true" }, h("path", { d: "M50 0h20v52h28L60 92 22 52h28z" }), h("path", { d: "M0 76h18v36h84V76h18v54H0z" })),
    h("h2", {}, "Drop a log file here"),
    h("p", {}, "JSONL, JSON or Parquet. The file is copied to a private folder on this computer and is never sent anywhere else."),
    input, h("button", { onclick: () => input.click() }, "Choose a file"));
  const opened = h("div");
  show(h("div", { class: "wrap start" },
    h("div", {}, h("h1", {}, "What happened to every record?"),
      h("p", { class: "lead" }, "Open your agent logs, see what was kept, what was left out and why, then download SFT and DPO files."),
      h("button", { class: "quiet", onclick: async () => { try { go(`run/${(await post("example")).id}`); } catch (e) { problem.replaceChildren(failed(e)); } } }, "Try the made-up example")),
    h("div", {}, drop, problem, opened)));
  try {
    const { runs } = await api("runs");
    if (mine !== view || !runs.length) return;
    opened.replaceChildren(h("ul", { class: "opened", "aria-label": "Open files" }, runs.map((run) => h("li", {},
      h("a", { href: `#/run/${run.id}` }, run.name),
      h("button", { class: "link", "aria-label": `Remove ${run.name}`, onclick: async () => { if (!confirm(`Remove ${run.name} from the studio? Its copy and training files here are deleted. Your original file stays.`)) return; try { await api(`runs/${run.id}`, { method: "DELETE" }); start(); } catch (e) { problem.replaceChildren(failed(e)); } } }, "Remove")))));
  } catch (e) { problem.replaceChildren(failed(e)); }
}

function upload(file, problem) {
  if (uploading) return;
  problem.replaceChildren();
  const started = performance.now(), meter = h("progress", { max: 1, value: 0, "aria-label": "Copying" }), text = h("p", {}, "Copying the file…");
  const request = (uploading = new XMLHttpRequest());
  header();
  view++;
  show(h("div", { class: "wrap setup" }, h("h1", {}, "Copying your file"), h("p", { class: "note" }, `${file.name}, ${size(file.size)}. It stays on this computer.`), meter, text,
    h("div", { class: "actions" }, h("button", { class: "quiet", onclick: () => request.abort() }, "Cancel"))));
  const back = async (message) => { uploading = null; await start(); if (message) main.querySelector(".drop").after(failed(message)); };
  request.upload.onprogress = (e) => { meter.value = e.loaded / e.total; const s = (performance.now() - started) / 1000; text.textContent = `${size(e.loaded)} of ${size(e.total)}, ${size(e.loaded / Math.max(s, 0.1))} per second`; };
  request.onabort = () => back();
  request.onerror = () => back("The copy failed. The file may be too large for the disk, or the studio has stopped.");
  request.onload = () => {
    let reply; try { reply = JSON.parse(request.responseText); } catch { reply = { error: "The studio did not answer." }; }
    if (request.status !== 201) return back(reply.error);
    uploading = null; go(`run/${reply.id}`);
  };
  request.open("POST", `/api/runs?name=${encodeURIComponent(file.name)}`);
  request.setRequestHeader("X-Studio", "1");
  request.send(file);
}

// Setup and progress

function setup(run) {
  header(run);
  const { fields, labelled, rewards, sample } = run.labels, used = run.options ?? {};
  const best = fields.find((f) => f.suggested);
  const initial = used.format ? (used.label_field ? `field:${used.label_field}` : used.pass_reward !== null ? "reward" : used.unlabelled === "pass" ? "pass" : "none") : labelled ? "none" : best ? `field:${best.name}` : rewards ? "reward" : fields.length ? "" : "pass";
  const problem = h("div", {}, run.error && failed(run.error));
  const reward = h("input", { type: "number", step: "any", value: used.pass_reward ?? 1, "aria-label": "Lowest reward that counts as a pass" });
  const choice = (value, title, detail, extra) => h("label", { class: "choice" }, h("input", { type: "radio", name: "label", value, checked: value === initial }), h("span", {}, title, h("small", {}, detail)), extra ?? h("span"));
  const format = h("select", { id: "format" }, h("option", { value: "parquet" }, "Parquet"), h("option", { value: "jsonl", selected: used.format === "jsonl" }, "JSONL"));
  const begin = h("button", { onclick: async () => {
    const value = main.querySelector("input[name=label]:checked")?.value;
    if (!value) return problem.replaceChildren(failed("Choose how to tell a good run from a bad one."));
    if (value === "reward" && !reward.value) return problem.replaceChildren(failed("Enter the lowest reward that counts as a pass."));
    begin.disabled = true;
    try {
      await post(`runs/${run.id}/start`, { label_field: value.startsWith("field:") ? value.slice(6) : null, pass_reward: value === "reward" ? Number(reward.value) : null, unlabelled: value === "pass" ? "pass" : "skip", format: format.value });
      route();
    } catch (e) { begin.disabled = false; problem.replaceChildren(failed(e)); }
  } }, "Check the logs");
  show(h("div", { class: "wrap setup" },
    h("h1", {}, "Which runs were good?"),
    h("p", { class: "note" }, `SFT uses the runs that passed. DPO needs a pass and a fail of the same task. These are the choices found in the first ${plural(sample, "record")}.`),
    problem,
    h("fieldset", {}, h("legend", {}, "How to tell a pass from a fail"),
      labelled > 0 && choice("none", "Use the verdict already in the logs", `${number(labelled)} of ${number(sample)} have one`),
      fields.map((f) => choice(`field:${f.name}`, h("code", {}, f.name), `${number(f.passed)} pass, ${number(f.failed)} fail`)),
      rewards > 0 && choice("reward", "Use the reward", "A run passes at or above this number", reward),
      choice("pass", "Every run is a good example", "Only for logs you already trust. Without failed runs there are no DPO pairs."),
      !labelled && choice("none", "I don't know yet", "Check the logs anyway. Runs without a label are not exported.")),
    h("div", { class: "actions" }, begin, h("label", { for: "format" }, "Write files as"), format)));
}

function working(run) {
  header(run);
  const meter = h("progress", { "aria-label": "Progress" }), text = h("p"), list = h("ol", { class: "stages" }), title = h("h1");
  const cancel = h("button", { class: "quiet", onclick: async () => { cancel.disabled = true; cancel.textContent = "Cancelling…"; try { await post(`runs/${run.id}/cancel`); } catch { /* The next status shows it. */ } } }, "Cancel");
  show(h("div", { class: "wrap setup" }, title, h("p", { class: "note" }, `${run.name}, ${size(run.size)}`), meter, text, list, h("div", { class: "actions" }, run.stage !== "opening" && cancel)));
  let total = 0, last = "";
  return (now) => {
    if (now.stage !== last) { last = now.stage; title.textContent = STAGES[now.stage]; live.textContent = STAGES[now.stage]; }
    if (now.stage === "reading") total = Math.max(total, now.done);
    if (total && now.stage !== "reading") { meter.max = total; meter.value = now.done; }
    text.textContent = now.done ? `${plural(now.done, "record")} done` : "Starting…";
    list.replaceChildren(...Object.entries(STAGES).filter(([id]) => id !== "opening" || now.stage === "opening").map(([id, name]) => h("li", { class: id === now.stage ? "now" : null }, name, h("span", {}, id === now.stage ? time(now.elapsed) : id in now.seconds ? time(now.seconds[id]) : ""))));
  };
}

async function follow(id, mine) {
  let update, stage;
  while (mine === view) {
    const run = await api(`runs/${id}`);
    if (mine !== view) return null;
    if (run.stage === "failed") { header(run); show(h("div", { class: "wrap setup" }, h("h1", {}, "This file did not work"), failed(run.error), h("a", { class: "button", href: "#/" }, "Choose another file"))); return null; }
    if (run.stage === "ready") { setup(run); return null; }
    if (run.stage === "done") return run;
    if (!update || (stage === "opening" && run.stage !== stage)) update = working(run);
    stage = run.stage; update(run);
    await new Promise((r) => setTimeout(r, 400));
  }
  return null;
}

// Overview

const link = (run, filters) => `#/run/${run.id}/records?${new URLSearchParams(filters)}`;

const PARTS = { pass: ["sft", "pass_unused"], fail: ["fail_paired", "fail_unused"] };

function flow(run, data) {
  const o = data.outcomes, passed = o.sft + o.pass_unused, bad = o.fail_paired + o.fail_unused;
  const nodes = [
    { id: "all", x: 0, n: data.records, name: "All records", color: "#0a0a0a", filter: {} },
    ...["pass", "fail"].map((id) => ({ id, x: 1, n: id === "pass" ? passed : bad, name: id === "pass" ? "Passed" : "Failed", color: id === "pass" ? "#1414ff" : "#f2a900" })),
    ...["broken", "server_error", "duplicate", "unlabelled", "stale", "unreadable"].map((id) => ({ id, x: 1, end: true })),
    ...["sft", "pass_unused", "fail_paired", "fail_unused"].map((id) => ({ id, x: 2, end: true })),
  ].map((n) => (n.end ? { ...n, n: o[n.id], name: OUTCOMES[n.id][0], color: OUTCOMES[n.id][1], filter: { outcome: n.id } } : n)).filter((n) => n.n > 0);
  const W = 1200, wide = 16, xs = [0, 470, 850], gap = 34;
  const column = (x) => nodes.filter((n) => n.x === x);
  const most = Math.max(...[1, 2].map((x) => column(x).length)), H = 250 + most * gap, scale = (H - (most + 0.5) * gap) / data.records;
  for (const x of [0, 1, 2]) { let y = 6; for (const n of column(x)) { n.h = Math.max(3, n.n * scale); n.y = y; n.out = y; y += n.h + gap; if (n.h < 14) y += 6; } }
  const by = Object.fromEntries(nodes.map((n) => [n.id, n]));
  const ribbon = (from, to) => {
    if (!by[from] || !by[to]) return null;
    const a = by[from], b = by[to], x0 = xs[a.x] + wide, x1 = xs[b.x], mid = (x0 + x1) / 2, tall = Math.max(2, b.n * scale), y0 = a.out, y1 = b.y;
    a.out += b.n * scale;
    return h("path", { d: `M${x0} ${y0}C${mid} ${y0} ${mid} ${y1} ${x1} ${y1}V${y1 + b.h}C${mid} ${y1 + b.h} ${mid} ${y0 + tall} ${x0} ${y0 + tall}Z`, fill: b.color, class: "ribbon", "data-lit": [to, from !== "all" && from, ...(PARTS[to] ?? [])].filter(Boolean).join(" ") });
  };
  const ribbons = [...column(1).map((n) => ribbon("all", n.id)), ribbon("pass", "sft"), ribbon("pass", "pass_unused"), ribbon("fail", "fail_paired"), ribbon("fail", "fail_unused")];
  // Pointing at a group, or moving to it with the keyboard, keeps its path lit and fades the rest.
  const light = (e) => {
    const id = e.target.closest?.("[data-node]")?.dataset.node ?? e.target.dataset?.lit?.split(" ")[0], chart = e.currentTarget, on = id && id !== "all";
    chart.classList.toggle("focused", Boolean(on));
    for (const path of chart.querySelectorAll(".ribbon")) path.classList.toggle("lit", Boolean(on) && path.dataset.lit.split(" ").includes(id));
    for (const node of chart.querySelectorAll("[data-node]")) node.classList.toggle("lit", Boolean(on) && (node.dataset.node === id || node.dataset.node === "all" || Boolean(PARTS[id]?.includes(node.dataset.node)) || Boolean(PARTS[node.dataset.node]?.includes(id))));
  };
  return h("svg", { class: "flow", onpointerover: light, onpointerleave: light, onfocusin: light, onfocusout: light, viewBox: `0 0 ${W} ${H + 10}`, "aria-label": "Where every record went. The table below has the same numbers." }, ribbons, nodes.map((n) => {
    const shape = [h("rect", { x: xs[n.x], y: n.y, width: wide, height: n.h, fill: n.color }), h("text", { x: xs[n.x] + wide + 10, y: n.y + Math.min(16, Math.max(9, n.h / 2 + 5)) }, h("tspan", { class: "count" }, number(n.n)), ` ${n.name}`)];
    return n.filter ? h("a", { svg: true, href: link(run, n.filter), "data-node": n.id }, shape) : h("g", { "data-node": n.id }, shape);
  }));
}

const table = (heads, rows) => h("div", { class: "scroll" }, h("table", {}, h("thead", {}, h("tr", {}, heads.map((t) => h("th", { class: t.startsWith("#") ? "n" : null, scope: "col" }, t.replace("#", ""))))), h("tbody", {}, rows)));
const meter = (value, mark) => h("div", { class: "meter", "aria-hidden": "true" }, h("i", { style: { width: `${100 * value}%` } }), mark !== undefined && h("b", { style: { left: `${100 * mark}%` } }));
const fact = (title, text, ...content) => h("section", {}, h("div", { class: "two" }, h("div", {}, h("h2", {}, title), h("p", { class: "note" }, text)), h("div", {}, content)));

async function overview(run) {
  const mine = view, data = await api(`runs/${run.id}/overview`), o = data.outcomes;
  const spent = Object.entries(run.seconds).reduce((all, [, s]) => all + s, 0);
  const rows = Object.keys(OUTCOMES).filter((id) => o[id]).map((id) => h("tr", {}, h("td", {}, h("a", { href: link(run, { outcome: id }) }, tag(id))),
    h("td", {}, data.reasons.filter((r) => r.outcome === id).slice(0, 5).map((r) => h("div", {}, h("a", { href: link(run, { outcome: id, reason: r.reason }) }, r.reason), ` ${number(r.records)}`)), id === "sft" && Object.entries(data.sft_splits).sort(([a], [b]) => (a === "train" ? -1 : b === "train" ? 1 : 0)).map(([s, n]) => `${number(n)} ${s === "val" ? "for validation" : s === "train" ? "for training" : ""}`).join(", ")),
    h("td", { class: "n" }, number(o[id])), h("td", { class: "n" }, share(o[id], data.records))));
  const longest = Math.max(1, ...Object.values(data.lengths).map((l) => l.high));
  const tools = data.tools, results = tools.reduce((all, t) => all + t.results, 0), errors = tools.reduce((all, t) => all + t.failed, 0);
  const chars = Object.entries(ROLES).map(([id, [name, color]]) => ({ name, color, n: data.characters[id] ?? 0 })).filter((c) => c.n), all = chars.reduce((sum, c) => sum + c.n, 0);
  const toolRows = (list) => list.map((t) => h("tr", {}, h("td", {}, t.name ? h("a", { href: link(run, { tool: t.name }) }, h("code", {}, t.name)) : "Unknown call"), h("td", { class: "n" }, `${number(t.failed)} of ${number(t.results)}`), h("td", { class: "n" }, t.results < 10 ? "too few" : share(t.failed, t.results)), h("td", { class: "bar" }, t.results >= 10 && meter(t.failed / t.results))));
  const toolTable = h("div", {}, table(["Tool", "#Began with an error", "#Rate", ""], toolRows(tools.slice(0, 12))));
  if (mine !== view) return;
  const redacted = Object.entries(data.redactions);
  show(h("div", { class: "wrap" },
    h("section", {},
      h("div", { class: "headline" }, h("h1", {}, `${number(o.sft)} of ${number(data.records)}`, h("br"), "exported for SFT"),
        h("div", {}, h("p", { class: "note" }, `${data.pairs ? `${plural(data.pairs, "DPO pair")} as well.` : "No DPO pairs."} ${size(run.size)} took ${time(spent)} to process.`), h("div", { class: "actions" }, h("a", { class: "button", href: `#/run/${run.id}/export` }, "Get the training files")))),
      h("div", { class: "stack narrow", "aria-hidden": "true" }, Object.keys(OUTCOMES).filter((id) => o[id]).map((id) => h("div", { style: { width: `${(100 * o[id]) / data.records}%`, background: OUTCOMES[id][1] } }))),
      flow(run, data), h("div", { style: { "margin-top": "1.5rem" } }, h("div", { class: "outcomes" }, table(["What happened", "Why", "#Records", "#Share"], rows)))),
    fact("Tasks with both a pass and a fail", "A DPO pair needs both. Different tasks can open with the same words, so the second number can be lower.",
      h("div", { class: "pair-numbers" }, h("p", {}, h("strong", {}, number(data.shared_tasks)), "tasks by opening message"), h("p", {}, h("strong", {}, number(data.pair_tasks)), "tasks that gave a pair"), h("p", {}, h("strong", {}, number(data.pairs)), "pairs")),
      data.pairs ? h("a", { href: `#/run/${run.id}/pairs` }, "Compare the pairs") : h("p", {}, !o.sft ? "No run passed, so there is nothing to pair with." : !(o.fail_paired + o.fail_unused) ? "No usable run failed, so there is nothing to compare a pass with." : "No failed run has a passing run of the same task.")),
    fact("Run length by outcome", "The number of assistant messages. The bar covers the middle half of the runs and the red mark is the median.",
      table(["Outcome", "#Runs", "#Median", ""], Object.keys(OUTCOMES).filter((id) => data.lengths[id]).map((id) => { const l = data.lengths[id]; return h("tr", {}, h("td", {}, OUTCOMES[id][0]), h("td", { class: "n" }, number(l.records)), h("td", { class: "n" }, String(+l.median.toFixed(1))), h("td", { class: "bar" }, h("div", { class: "meter", "aria-hidden": "true" }, h("i", { style: { left: `${Math.min(99, (100 * l.low) / longest)}%`, width: `${Math.max(1, (100 * (l.high - l.low)) / longest)}%` } }), h("b", { style: { left: `${Math.min(99, (100 * l.median) / longest)}%` } })))); }))),
    fact("Errors per tool", results ? `${number(errors)} of ${plural(results, "tool result")} began with an error. Only errors at the start of a result are found, so a low number does not prove that nothing failed.` : "These logs have no structured tool results.",
      results ? toolTable : h("p", {}, "The checks for broken calls, server errors and retries cannot see anything here. If the agent wrote its tool calls as plain text, that is why."),
      tools.length > 12 && h("button", { class: "link more", onclick: (e) => { toolTable.replaceChildren(table(["Tool", "#Began with an error", "#Rate", ""], toolRows(tools))); e.target.remove(); } }, `Show all ${number(tools.length)} tools`)),
    fact("What the text consists of", `${number(data.repeating_records)} of ${plural(data.readable, "readable run")} made the same tool call three or more times.`,
      h("div", { class: "stack", "aria-hidden": "true" }, chars.map((c) => h("div", { style: { width: `${(100 * c.n) / all}%`, background: c.color } }))),
      table(["Written by", "#Characters", "#Share"], chars.map((c) => h("tr", {}, h("td", {}, h("span", { class: "swatch", style: { background: c.color } }), c.name), h("td", { class: "n" }, number(c.n)), h("td", { class: "n" }, share(c.n, all)))))),
    fact("Redacted", "Secrets and personal data are found by pattern. Some will be harmless placeholders, and some real ones can be missed. Check the files before you share them.",
      redacted.length ? table(["Type", "#Replaced"], redacted.map(([kind, n]) => h("tr", {}, h("td", {}, kind.toLowerCase().replaceAll("_", " ")), h("td", { class: "n" }, number(n))))) : h("p", {}, "Nothing matched."))));
}

// Records

async function records(run, query) {
  const filters = Object.fromEntries(["outcome", "tool", "reason", "q"].map((k) => [k, query.get(k) ?? ""])), offset = Number(query.get("offset") ?? 0), limit = 50, mine = view;
  const change = (more) => { const next = { ...filters, ...more }; go(`run/${run.id}/records?${new URLSearchParams(Object.entries(next).filter(([, v]) => v))}`); };
  const list = h("div", { "aria-busy": "true" }, h("p", { class: "note" }, filters.q ? "Searching all the text…" : "Loading…"));
  const search = h("input", { type: "search", value: filters.q, placeholder: "Text or record id" });
  const known = await api(`runs/${run.id}/overview`);
  if (mine !== view) return;
  show(h("div", { class: "wrap" },
    h("form", { class: "filters", onsubmit: (e) => { e.preventDefault(); change({ q: search.value.trim() }); } },
      h("label", {}, "Search", search),
      h("label", {}, "What happened", h("select", { onchange: (e) => change({ outcome: e.target.value, reason: "" }) }, h("option", { value: "" }, "Everything"), Object.keys(OUTCOMES).filter((id) => known.outcomes[id]).map((id) => h("option", { value: id, selected: id === filters.outcome }, `${OUTCOMES[id][0]} (${number(known.outcomes[id])})`)))),
      known.tools.length > 0 && h("label", {}, "Tool", h("select", { onchange: (e) => change({ tool: e.target.value }) }, h("option", { value: "" }, "Any tool"), known.tools.filter((t) => t.name).map((t) => h("option", { value: t.name, selected: t.name === filters.tool }, t.name)))),
      h("button", {}, "Search"), Object.values(filters).some(Boolean) && h("button", { type: "button", class: "quiet", onclick: () => go(`run/${run.id}/records`) }, "Clear")),
    filters.reason && h("p", {}, `Only: ${filters.reason}`), list));
  const found = await api(`runs/${run.id}/records?${new URLSearchParams({ ...filters, offset, limit })}`);
  if (mine !== view) return;
  list.removeAttribute("aria-busy");
  live.textContent = plural(found.total, "record");
  if (!found.total) return list.replaceChildren(h("p", {}, "No record matches. Clear a filter or search for something shorter."));
  list.replaceChildren(h("table", { class: "records" }, h("thead", {}, h("tr", {}, ["Record", "What happened", "Opening message and reason"].map((t) => h("th", { scope: "col" }, t)), ["Assistant messages", "Tool results"].map((t) => h("th", { class: "n", scope: "col" }, t)))),
    h("tbody", {}, found.records.map((r) => h("tr", {}, h("td", {}, h("a", { href: `#/run/${run.id}/record/${r.number}`, "aria-label": `Record ${r.number}` }, number(r.number))), h("td", {}, tag(r.outcome)),
      h("td", {}, h("div", { class: "preview" }, r.preview || h("em", {}, "No user text")), h("small", {}, r.reason)), h("td", { class: "n", "data-label": "Assistant messages" }, r.messages ?? "–"), h("td", { class: "n", "data-label": "Tool results" }, r.tools ? `${number(r.tools)}${r.failed ? `, ${plural(r.failed, "error")}` : ""}` : "–"))))),
    h("div", { class: "pages" }, h("button", { class: "quiet", disabled: offset === 0, onclick: () => change({ offset: String(Math.max(0, offset - limit) || "") }) }, "Previous"), `${number(offset + 1)} to ${number(offset + found.records.length)} of ${number(found.total)}`, h("button", { class: "quiet", disabled: offset + limit >= found.total, onclick: () => change({ offset: String(offset + limit) }) }, "Next")));
}

function folded(text, className = "text") {
  const body = h("div", { class: className }, text.length > FOLD ? `${text.slice(0, FOLD)}…` : text);
  if (text.length <= FOLD) return body;
  let open = false;
  const button = h("button", { class: "link more", "aria-expanded": "false", onclick: () => { open = !open; body.textContent = open ? text : `${text.slice(0, FOLD)}…`; button.textContent = open ? "Show less" : `Show all ${number(text.length)} characters`; button.setAttribute("aria-expanded", String(open)); } }, `Show all ${number(text.length)} characters`);
  return [body, button];
}

function steps(record, list = record.steps) {
  return list.map((s) => {
    const cause = s.index === record.step;
    return h("div", { class: `step ${s.role}${cause ? " cause" : ""}`, id: cause ? "cause" : null },
      h("div", { class: "who" }, ROLES[s.role][0].replace(" results", " result"), h("small", {}, record.exported ? (s.trained ? "trained on" : "not trained on") : `message ${s.index + 1}`)),
      h("div", {}, cause && h("p", { class: "cause-note" }, record.reason), !cause && s.failed && h("p", { class: "cause-note" }, "This result begins with an error."),
        s.thinking && h("div", { class: "thinking" }, folded(s.thinking)), s.content ? folded(s.content) : !s.calls.length && h("em", {}, "Empty"),
        s.calls.map((c) => h("div", { class: "call" }, h("strong", { class: "mono" }, c.name || "Unnamed call"), !c.valid && h("span", { class: "bad" }, " arguments are not a JSON object"), folded(c.arguments, "text mono")))));
  });
}

async function record(run, id) {
  const mine = view, r = await api(`runs/${run.id}/records/${id}`);
  if (mine !== view) return;
  const others = r.linked.map((l, i) => [i ? ", " : "", h("a", { href: `#/run/${run.id}/record/${l.number}` }, `record ${number(l.number)}`)]);
  const about = { duplicate: "The kept one is ", sft: "Paired with ", fail_paired: "Paired with " }[r.outcome];
  show(h("div", { class: "wrap" },
    h("div", { class: "verdict" }, h("p", {}, h("a", { href: `#/run/${run.id}/records` }, "All records")), h("h1", {}, `Record ${number(r.number)}`), h("p", {}, tag(r.outcome), " ", r.reason, " ", others.length > 0 && [about, others, "."]),
      r.id && h("p", { class: "mono" }, r.id),
      r.steps.length > 0 && h("p", { class: "note" }, r.exported ? "Shown as it is written to the training files, after redaction." : "Shown as it was read, after redaction.", r.removed_steps > 0 && ` ${plural(r.removed_steps, "message")} removed, because a failed call was repeated exactly.`, r.tokens !== undefined && ` ${number(r.tokens)} tokens, ${number(r.trained_tokens)} of them trained on.`),
      r.step !== null && h("p", {}, h("button", { class: "link", onclick: () => document.getElementById("cause")?.scrollIntoView({ block: "center" }) }, "Go to the message that caused this")),
      h("p", {}, r.number > 1 && h("a", { href: `#/run/${run.id}/record/${r.number - 1}` }, "Previous"), " ", h("a", { href: `#/run/${run.id}/record/${r.number + 1}` }, "Next"))),
    r.steps.length ? steps(r) : h("p", {}, "The contents are not shown, because the record could not be read.")));
}

// Pairs

async function pairs(run, query) {
  const mine = view, offset = Number(query.get("offset") ?? 0), data = await api(`runs/${run.id}/pairs?offset=${offset}&limit=50`);
  if (mine !== view) return;
  if (!data.total) return show(h("div", { class: "wrap setup" }, h("h1", {}, "No DPO pairs"), h("p", { class: "note" }, "A pair needs a passing and a failing run of the same task, with the same system prompt and tools."), h("div", { class: "actions" }, h("a", { class: "button", href: link(run, { outcome: "fail_unused" }) }, "See why failed runs were not used"))));
  const page = (o) => () => go(`run/${run.id}/pairs?offset=${o}`);
  show(h("div", { class: "wrap" }, h("div", { class: "verdict" }, h("h1", {}, plural(data.total, "DPO pair")), h("p", { class: "note" }, "Each failed run is paired with the best passing run of the same task. One passing run can appear in several pairs.")),
    table(["Task", "#Passing run", "#Failing run", ""], data.pairs.map((p) => h("tr", {}, h("td", {}, p.rejected.preview), h("td", { class: "n" }, `record ${number(p.chosen.number)}`), h("td", { class: "n" }, `record ${number(p.rejected.number)}`), h("td", { class: "n" }, h("a", { href: `#/run/${run.id}/pair/${p.chosen.number}/${p.rejected.number}` }, "Compare"))))),
    h("div", { class: "pages" }, h("button", { class: "quiet", disabled: !offset, onclick: page(Math.max(0, offset - 50)) }, "Previous"), h("button", { class: "quiet", disabled: offset + 50 >= data.total, onclick: page(offset + 50) }, "Next"))));
}

async function pair(run, good, bad) {
  const mine = view, [a, b] = await Promise.all([good, bad].map((n) => api(`runs/${run.id}/records/${n}`)));
  if (mine !== view) return;
  const cut = (r) => { const i = r.steps.findIndex((s) => s.role === "assistant"); return i < 0 ? r.steps.length : i; };
  const side = (r, title) => h("div", {}, h("h2", {}, title), h("p", {}, h("a", { href: `#/run/${run.id}/record/${r.number}` }, `Record ${number(r.number)}`), `, ${plural(r.messages, "assistant message")}`), h("p", { class: "mono note" }, r.steps.flatMap((s) => s.calls.map((c) => c.name)).slice(0, 12).join(", ") || "No tool calls"), steps(r, r.steps.slice(cut(r))));
  show(h("div", { class: "wrap" }, h("div", { class: "verdict" }, h("p", {}, h("a", { href: `#/run/${run.id}/pairs` }, "All pairs")), h("h1", {}, "Same task, two runs")), steps(b, b.steps.slice(0, cut(b))), h("section", {}, h("div", { class: "sides" }, side(a, "Passed (chosen)"), side(b, "Failed (rejected)")))));
}

// Tokens

const TOKENS = { system: ROLES.system, user: ROLES.user, assistant: ROLES.assistant, thinking: ROLES.thinking, calls: ["Tool calls", "#6a2fd0"], tool: ROLES.tool, definitions: ["Tool definitions", "#5b6675"] };
const LIMITS = [2048, 4096, 8192, 16384, 32768, 65536, 131072];
let limit = 8192;

/** How many texts are longer than the limit. The bars and the sentence change with it. */
function fitting(lengths, what) {
  const all = lengths.reduce((sum, [, n]) => sum + n, 0), total = lengths.reduce((sum, [size, n]) => sum + size * n, 0);
  const low = Math.floor(2 * Math.log2(Math.max(1, lengths[0][0]))), high = Math.floor(2 * Math.log2(Math.max(1, lengths.at(-1)[0])));
  const edge = (i) => Math.ceil(2 ** (i / 2)), chart = h("div", { class: "bins", "aria-hidden": "true" }), said = h("p", { class: "said", "aria-live": "polite" });
  const input = h("input", { type: "number", min: "1", step: "1", value: limit, oninput: () => { if (Number(input.value) >= 1) { limit = Math.floor(Number(input.value)); draw(); } } });
  const choices = LIMITS.map((n) => h("button", { type: "button", class: "quiet", onclick: () => { limit = n; input.value = n; draw(); } }, number(n)));
  function draw() {
    const long = lengths.filter(([size]) => size > limit), over = long.reduce((sum, [, n]) => sum + n, 0), lost = long.reduce((sum, [size, n]) => sum + (size - limit) * n, 0);
    said.replaceChildren(h("strong", {}, over ? `${number(over)} of ${number(all)}` : `All ${number(all)}`), over ? ` ${what} ${over === 1 ? "is" : "are"} longer than ${number(limit)} tokens. Cutting them there would lose ${number(lost)} tokens, ${share(lost, total)} of the total.` : ` ${what} fit in ${number(limit)} tokens.`);
    choices.forEach((b, i) => b.setAttribute("aria-pressed", String(LIMITS[i] === limit)));
    const bins = [];
    for (let i = low; i <= high; i++) {
      const inside = lengths.filter(([size]) => Math.floor(2 * Math.log2(Math.max(1, size))) === i), n = inside.reduce((sum, [, k]) => sum + k, 0);
      bins.push({ i, n, long: inside.filter(([size]) => size > limit).reduce((sum, [, k]) => sum + k, 0) });
    }
    const most = Math.max(...bins.map((b) => b.n));
    chart.replaceChildren(...bins.map((b) => h("div", { class: "bin", title: `${number(edge(b.i))} to ${number(edge(b.i + 1) - 1)} tokens: ${number(b.n)}` }, h("span", { class: "n" }, b.n ? number(b.n) : ""),
      h("div", { class: "over", style: { height: `${(150 * b.long) / most}px` } }), h("div", { class: "under", style: { height: `${(150 * (b.n - b.long)) / most}px` } }), h("span", {}, edge(b.i) >= 1000 ? `${+(edge(b.i) / 1000).toFixed(edge(b.i) < 10000 ? 1 : 0)}k` : edge(b.i)))));
  }
  draw();
  return h("div", {}, h("div", { class: "limits" }, h("label", {}, "Token limit", input), h("div", { class: "presets", role: "group", "aria-label": "Common limits" }, choices)), said, chart, h("p", { class: "note" }, "Each bar starts at the number of tokens below it. Blue fits, red is too long."));
}

async function tokens(run) {
  const mine = view, [known, first] = await Promise.all([api("tokenizers"), api(`runs/${run.id}/tokens`)]);
  if (mine !== view) return;
  let status = first;
  const problem = h("div", {}, status.error && h("div", { class: "error", role: "alert" }, status.error));
  const count = async (name) => { try { await post(`runs/${run.id}/tokens`, { tokenizer: name }); route(); } catch (e) { problem.replaceChildren(failed(e)); } };
  const input = h("input", { type: "file", accept: ".json", class: "sr", id: "tokenizer", tabindex: "-1", "aria-hidden": "true", onchange: async () => {
    const file = input.files[0];
    if (!file) return;
    problem.replaceChildren(h("p", { class: "note" }, "Reading the tokenizer…"));
    try { const { name } = await api("tokenizers", { method: "POST", body: file }); await count(name); } catch (e) { problem.replaceChildren(failed(e)); }
    input.value = "";
  } });
  const model = (name, label, small) => h("button", { type: "button", class: "model", "aria-pressed": String(status.stage === "done" && status.name === name), onclick: () => count(name) }, h("strong", {}, label), h("small", {}, small));
  const typed = h("input", { type: "text", id: "model", placeholder: "Qwen/Qwen3-4B", autocomplete: "off", spellcheck: "false", value: status.stage === "failed" ? status.name : "" });
  const chooser = h("div", { class: "chooser" }, problem,
    h("div", { class: "models", role: "group", "aria-label": "Major models" }, known.popular.map((m) => model(m.name, m.label, m.saved ? "on this computer" : m.login ? "needs a Hugging Face login" : "small download"))),
    known.saved.length > 0 && [h("h3", {}, "Also on this computer"), h("div", { class: "models", role: "group", "aria-label": "Also on this computer" }, known.saved.map((name) => model(name, name.split("/").pop(), name.includes("/") ? name.split("/")[0] : "chosen by you")))],
    h("form", { class: "filters", onsubmit: (e) => { e.preventDefault(); if (typed.value.trim()) count(typed.value); else typed.focus(); } }, h("label", {}, "Or type any model name from Hugging Face", typed), h("button", {}, "Count tokens")),
    h("p", { class: "note" }, "If the tokenizer is not on this computer, the studio downloads that one file from huggingface.co. It sends the model name, and your Hugging Face login if you have one, but never your log. ", input, h("button", { type: "button", class: "link", onclick: () => input.click() }, "Use a tokenizer.json file instead")));
  const busy = () => status.stage === "counting" || status.stage === "downloading";
  if (busy()) {
    const bar = h("progress", { max: status.rows, value: 0, "aria-label": "Counting" }), text = h("p", {});
    show(h("div", { class: "wrap setup" }, h("h1", {}, "Counting tokens"), h("p", { class: "note" }, `With ${status.name}.`), bar, text, h("div", { class: "actions" }, h("button", { class: "quiet", onclick: () => count(null) }, "Cancel"))));
    while (mine === view && busy()) {
      if (status.stage === "counting") { bar.value = status.done; text.textContent = `${number(status.done)} of ${plural(status.rows, "row")}`; } else { bar.removeAttribute("value"); text.textContent = "Getting the tokenizer from Hugging Face…"; }
      await new Promise((r) => setTimeout(r, 300));
      status = await api(`runs/${run.id}/tokens`);
    }
    if (mine === view) { live.textContent = "Counted"; route(); }
    return;
  }
  if (status.stage !== "done") {
    show(h("div", { class: "wrap setup" }, h("h1", {}, "How many tokens?"), h("p", { class: "note" }, "Models read tokens, not characters, and each model splits text in its own way. Choose the model you will train to see how long your conversations are and which ones will not fit."), chooser));
    return;
  }
  const r = status.result, parts = Object.entries(TOKENS).filter(([id]) => r.parts[id]).map(([id, [name, color]]) => ({ name, color, ...r.parts[id] })), s = r.spread, p = r.pairs;
  show(h("div", { class: "wrap" },
    h("section", {}, h("div", { class: "headline" }, h("h1", {}, number(r.trained), h("br"), "tokens to train on"),
      h("div", {}, h("p", { class: "note" }, `${number(r.tokens)} tokens in all, in ${plural(r.conversations, "SFT conversation")}. ${(r.characters / r.tokens).toFixed(1)} characters per token.`), h("div", { class: "actions" }, h("a", { class: "button", href: `/api/runs/${run.id}/files/token_report.json`, download: "token_report.json" }, "Download the counts")))),
      h("details", {}, h("summary", {}, "Count with another model"), chooser), h("p", { class: "note" }, `Counted with ${r.tokenizer.name}. This covers message text, thinking, tool calls and tool definitions. A chat template adds a few more tokens around each message, so leave some room.`)),
    fact("Will they fit?", "Text beyond a model's token limit is usually cut off in training. Choose the limit you will train with.", fitting(r.lengths, "conversations")),
    fact("Conversation length", "In tokens. Half of the conversations are shorter than the median, and 95% are no longer than the 95% line.", table(["", "#Tokens"], [["Shortest", s.min], ["Median", s.p50], ["90%", s.p90], ["95%", s.p95], ["99%", s.p99], ["Longest", s.max]].map(([name, n]) => h("tr", {}, h("td", {}, name), h("td", { class: "n" }, number(n)))))),
    fact("What the tokens are", "Only the trained-on tokens teach the model. The rest is context it reads.",
      h("div", { class: "stack", "aria-hidden": "true" }, parts.map((c) => h("div", { style: { width: `${(100 * c.tokens) / r.tokens}%`, background: c.color } }))),
      table(["Part", "#Tokens", "#Share", "#Trained on"], parts.map((c) => h("tr", {}, h("td", {}, h("span", { class: "swatch", style: { background: c.color } }), c.name), h("td", { class: "n" }, number(c.tokens)), h("td", { class: "n" }, share(c.tokens, r.tokens)), h("td", { class: "n" }, number(c.trained)))))),
    fact("Longest conversations", "Open one to see what makes it long.", table(["Record", "#Tokens", "#Trained on"], r.longest.map((l) => h("tr", {}, h("td", {}, h("a", { href: `#/run/${run.id}/record/${l.number}` }, `Record ${number(l.number)}`)), h("td", { class: "n" }, number(l.tokens)), h("td", { class: "n" }, number(l.trained)))))),
    p && fact("DPO pairs", "The prompt is the same on both sides. The length of a pair is its prompt with the longer of the two answers.",
      table(["", "#Tokens"], [["Passing answers", p.tokens.chosen], ["Failing answers", p.tokens.rejected], ["Prompts", p.tokens.prompt], ["Longest pair", p.spread.max]].map(([name, n]) => h("tr", {}, h("td", {}, name), h("td", { class: "n" }, number(n ?? 0))))))));
}

// Export

async function exporting(run) {
  const mine = view, data = await api(`runs/${run.id}/overview`);
  if (mine !== view) return;
  const about = { sft_trl: "Conversations for SFT", dpo_pairs: "Pairs for DPO", catalog: "Every record after checking, including those left out" };
  const splits = { train: ", training part", val: ", validation part" };
  const copy = h("button", { onclick: async () => { try { await navigator.clipboard.writeText(data.command); copy.textContent = "Copied"; } catch { copy.textContent = "Select the text to copy"; } } }, "Copy");
  show(h("div", { class: "wrap" },
    h("section", {}, h("div", { class: "headline" }, h("h1", {}, "Training files"), h("div", { class: "actions" }, h("a", { class: "button", href: `/api/runs/${run.id}/archive`, download: "training_data.zip" }, "Download all as a zip"))),
      h("p", { class: "note", style: { margin: "1rem 0" } }, "The format is the one TRL reads, with loss masks. Download your files before you stop the studio, because its copies are deleted then."),
      table(["File", "What it holds", "#Rows", "#Size", ""], [...data.files.map((f) => h("tr", {}, h("td", {}, h("code", {}, f.name)), h("td", {}, about[f.format] + (splits[f.split] ?? "")), h("td", { class: "n" }, number(f.rows)), h("td", { class: "n" }, size(f.size)), h("td", { class: "n" }, h("a", { href: `/api/runs/${run.id}/files/${f.name}`, download: f.name }, "Download")))),
        h("tr", {}, h("td", {}, h("code", {}, "audit_report.json")), h("td", {}, "Counts, settings and checksums"), h("td"), h("td"), h("td", { class: "n" }, h("a", { href: `/api/runs/${run.id}/files/audit_report.json`, download: "audit_report.json" }, "Download")))])),
    fact("Do it again without the studio", "This command gives the same rows from the terminal.", h("div", { class: "command" }, h("code", {}, data.command), copy)),
    fact("Change the settings", "Choose a different label or file format and check the logs again.", h("button", { class: "quiet", onclick: () => { header(run); setup(run); } }, "Change and check again"))));
}

// Routes

const go = (path) => { if (location.hash === `#/${path}`) route(); else location.hash = `#/${path}`; };

async function route() {
  const mine = ++view, [path, search] = location.hash.replace(/^#\/?/, "").split("?"), [kind, id, page = "overview", ...rest] = path.split("/"), query = new URLSearchParams(search);
  if (uploading) { const request = uploading; request.onabort = null; uploading = null; request.abort(); }
  try {
    if (kind !== "run") { await start(); } else {
      const run = await follow(id, mine);
      if (!run || mine !== view) return;
      header(run, { record: "records", pair: "pairs" }[page] ?? page);
      await ({ records: () => records(run, query), record: () => record(run, rest[0]), tokens: () => tokens(run), pairs: () => pairs(run, query), pair: () => pair(run, ...rest), export: () => exporting(run) }[page] ?? (() => overview(run)))();
    }
    if (mine === view) { scrollTo(0, 0); }
  } catch (error) { if (mine === view) { show(h("div", { class: "wrap setup" }, failed(error), h("a", { class: "button", href: "#/" }, "Back to the start"))); } }
}
addEventListener("hashchange", () => { route(); main.focus({ preventScroll: true }); });
// A file dropped beside the box would otherwise replace the page.
for (const name of ["dragover", "drop"]) addEventListener(name, (e) => e.preventDefault());
route();
