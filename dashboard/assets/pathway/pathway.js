// NeuroRoute pathway renderer (Streamlit components v2). Offline: no network requests, no external assets.
// Data arrives as JSON from dashboard/pathway_graph.py. Every string from it is inserted as text (textContent,
// createTextNode) or as an attribute value; nothing from the data is parsed as markup or executed. Links are
// followed only for http(s) URLs. The component never sends a value back to Python, so interacting with it
// never reruns the page or reaches the API.

const SVGNS = "http://www.w3.org/2000/svg";
const GROUP_COLOR = { input: "#F4EFEA", routing: "#A98BFF", tool: "#5AB0FF", model: "#FF408C", verify: "#FFC857",
  success: "#5FE3A8", warn: "#FFB547", error: "#FF6B6B" };
const OFF_STATES = new Set(["skipped", "blocked", "unavailable"]);
const SEEN = new Set();   // graphs already auto-replayed in this browser tab (a rerun never replays again)
const NODE_W = 176, NODE_H = 66, COL_W = 214, ROW_GAP = 64, LANE_H = 88, PAD = 26;

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v; else el.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of kids.flat()) if (c !== null && c !== undefined && c !== false)
    el.appendChild(typeof c === "string" || typeof c === "number" ? document.createTextNode(String(c)) : c);
  return el;
}
function s(tag, attrs, ...kids) {
  const el = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v !== null && v !== undefined) el.setAttribute(k, String(v));
  for (const c of kids.flat()) if (c !== null && c !== undefined)
    el.appendChild(typeof c === "string" || typeof c === "number" ? document.createTextNode(String(c)) : c);
  return el;
}
const safeUrl = (u) => (typeof u === "string" && /^https?:\/\/[^\s<>"'`]+$/i.test(u) && u.length <= 500) ? u : null;
const clip = (t, n) => { t = String(t ?? ""); return t.length > n ? t.slice(0, n - 1) + "…" : t; };
const fmtInt = (v) => (typeof v === "number" && isFinite(v)) ? Math.round(v).toLocaleString("en-US") : null;
const fmtMs = (v) => (typeof v !== "number" || !isFinite(v)) ? "not timed" :
  v < 1 ? v.toFixed(2) + " ms" : v < 10 ? v.toFixed(1) + " ms" : Math.round(v).toLocaleString("en-US") + " ms";
const STATE_TEXT = { executed: "ran", rejected: "ran · rejected", failed: "failed", skipped: "never ran",
  blocked: "blocked by budget", unavailable: "not recorded", not_applicable: "ran · not applicable", terminal: "outcome" };

// ---- glyphs: one shape per group ---------------------------------------------------------------------------
function glyph(group, cx, cy) {
  const r = 15;
  if (group === "routing") {          // hexagon
    const p = [...Array(6)].map((_, i) => { const a = Math.PI / 3 * i + Math.PI / 6;
      return `${(cx + r * Math.cos(a)).toFixed(1)},${(cy + r * Math.sin(a)).toFixed(1)}`; }).join(" ");
    return s("polygon", { class: "glyph", points: p });
  }
  if (group === "tool") return s("rect", { class: "glyph", x: cx - 13, y: cy - 13, width: 26, height: 26, rx: 5 });
  if (group === "model") {            // neuron: ring with three dendrites
    return s("g", {}, s("circle", { class: "glyph", cx, cy, r: 12 }),
      s("path", { class: "glyph", d: `M${cx - 12} ${cy}h-5M${cx + 8} ${cy - 9}l4 -5M${cx + 8} ${cy + 9}l4 5`, fill: "none" }));
  }
  if (group === "verify") return s("polygon", { class: "glyph",
    points: `${cx},${cy - 15} ${cx + 15},${cy} ${cx},${cy + 15} ${cx - 15},${cy}` });
  if (group === "input") return s("path", { class: "glyph", d: `M${cx - 13} ${cy - 11}h26v17h-14l-7 6v-6h-5z` });
  // terminal states: double ring
  return s("g", {}, s("circle", { class: "glyph", cx, cy, r: 14 }), s("circle", { cx, cy, r: 6, fill: "currentColor", class: "glyph" }));
}

// ---- layout: execution order wrapped into rows (reading order), never side by side ---------------------------
function layout(graph, width) {
  const nodes = graph.nodes.map((n) => ({ ...n }));
  const maxCol = Math.max(0, ...nodes.map((n) => Math.floor(n.col)));
  const usable = Math.max(NODE_W, width - 2 * PAD);
  const ncols = maxCol + 1;
  let perRow = Math.max(1, Math.floor((usable - NODE_W) / COL_W) + 1);
  // a path slightly wider than the canvas is scaled down rather than wrapped; a long one wraps into balanced rows
  if (width >= 640 && (ncols - 1) * COL_W + NODE_W + 2 * PAD <= width * 1.3) perRow = ncols;
  else if (perRow > 1) perRow = Math.ceil(ncols / Math.ceil(ncols / perRow));
  if (perRow > ncols) perRow = ncols;
  const vertical = perRow === 1;
  const maxLane = Math.max(0, ...nodes.map((n) => n.lane));
  const rowH = NODE_H + ROW_GAP + (vertical ? 0 : maxLane * LANE_H);
  const rows = Math.floor(maxCol / perRow) + 1;
  for (const n of nodes) {
    const base = Math.floor(n.col), frac = n.col - base;
    const row = Math.floor(base / perRow), inRow = base % perRow;
    if (vertical) {
      n.x = PAD + (n.lane ? NODE_W + 34 : 0);
      // + 30: in the narrow stacked layout the first node starts below the "Replay · not live" badge
      n.y = PAD + 30 + (base + (frac ? 0.5 : 0)) * (NODE_H + ROW_GAP) + (n.lane ? (n.lane - 1) * (NODE_H + 10) : 0);
    } else {
      n.x = PAD + (inRow + frac) * COL_W;
      n.y = PAD + row * rowH + n.lane * LANE_H;
    }
  }
  const W = vertical ? PAD * 2 + (maxLane ? NODE_W * 2 + 34 : NODE_W) : PAD * 2 + (perRow - 1) * COL_W + NODE_W + (maxLane ? COL_W / 2 : 0);
  const H = Math.max(...nodes.map((n) => n.y + NODE_H)) + PAD + 14;
  return { nodes, byId: Object.fromEntries(nodes.map((n) => [n.id, n])), W, H, vertical, perRow };
}

function edgePath(a, b, vertical) {
  const ax = a.x + NODE_W, ay = a.y + NODE_H / 2, bx = b.x, by = b.y + NODE_H / 2;
  if (vertical) {
    if (b.lane && !a.lane) return `M${a.x + NODE_W} ${a.y + NODE_H / 2} C${a.x + NODE_W + 30} ${a.y + NODE_H / 2} ${b.x - 30} ${b.y + NODE_H / 2} ${b.x} ${b.y + NODE_H / 2}`;
    const x1 = a.x + NODE_W / 2, y1 = a.y + NODE_H, x2 = b.x + NODE_W / 2, y2 = b.y;
    return `M${x1} ${y1} C${x1} ${y1 + 26} ${x2} ${y2 - 26} ${x2} ${y2}`;
  }
  if (b.lane && !a.lane) {             // down to an off-path step
    const x1 = a.x + NODE_W * 0.75, y1 = a.y + NODE_H, x2 = b.x + NODE_W / 2, y2 = b.y;
    return `M${x1} ${y1} C${x1} ${y1 + 34} ${x2} ${y2 - 34} ${x2} ${y2}`;
  }
  if (bx < ax - 1) {                   // row wrap: drop down, run back left, enter the next row
    const midY = a.y + NODE_H + ROW_GAP / 2 + (a.lane ? 0 : 0);
    return `M${ax} ${ay} C${ax + 40} ${ay} ${ax + 40} ${midY} ${ax - 20} ${midY} L${bx + 20} ${midY} ` +
           `C${bx - 40} ${midY} ${bx - 40} ${by} ${bx} ${by}`;
  }
  const dx = Math.max(24, (bx - ax) / 2);
  return `M${ax} ${ay} C${ax + dx} ${ay} ${bx - dx} ${by} ${bx} ${by}`;
}

function neuralBackground(W, H, seedStr) {
  let seed = 7; for (const ch of seedStr) seed = (seed * 31 + ch.charCodeAt(0)) >>> 0;
  const rnd = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296;
  const g = s("g", { class: "nrp-neural", "aria-hidden": "true" });
  const pts = [...Array(Math.round(W * H / 9000))].map(() => [rnd() * W, rnd() * H]);
  for (let i = 0; i < pts.length; i++) {
    const [x, y] = pts[i];
    g.appendChild(s("circle", { cx: x.toFixed(1), cy: y.toFixed(1), r: (0.8 + rnd() * 1.4).toFixed(2) }));
    for (let j = i + 1; j < Math.min(pts.length, i + 4); j++) {
      const [x2, y2] = pts[j];
      if (Math.hypot(x2 - x, y2 - y) < 150) g.appendChild(s("line", { x1: x.toFixed(1), y1: y.toFixed(1), x2: x2.toFixed(1), y2: y2.toFixed(1) }));
    }
  }
  return g;
}

// ---- the pathway view ---------------------------------------------------------------------------------------
function renderPathway(root, graph, opts) {
  const prefersReduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const st = { calm: prefersReduced, playing: false, paused: false, idx: -1, speed: 1, timer: null, raf: null,
               zoom: 1, tx: 0, ty: 0, selected: null, lay: null, cleanup: [] };
  const wrap = h("div", { class: "nrp" + (st.calm ? " calm" : "") });
  root.appendChild(wrap);

  const head = h("div", { class: "nrp-head" },
    h("span", { class: "nrp-chip " + (graph.provenance || "new_live") }, graph.provenance_label || "Live request"),
    graph.title ? h("span", { class: "nrp-title" }, graph.title) : null,
    graph.policy && graph.policy.match && graph.policy.match !== "not recorded"
      ? h("span", { class: "nrp-policy" }, `Plan policies match: ${graph.policy.match}`) : null);
  wrap.appendChild(head);

  const icon = (d) => { const e = s("svg", { viewBox: "0 0 16 16", "aria-hidden": "true" }, s("path", { d })); return e; };
  const btnReplay = h("button", { class: "nrp-btn primary", type: "button", "aria-label": "Replay the recorded pathway" },
    icon("M4 2.5v11l9-5.5z"), h("span", { class: "t" }, "Replay"));
  const btnPause = h("button", { class: "nrp-btn", type: "button", disabled: true, "aria-label": "Pause replay" },
    icon("M4 3h3v10H4zM9 3h3v10H9z"), h("span", { class: "t" }, "Pause"));
  const btnReset = h("button", { class: "nrp-btn", type: "button", "aria-label": "Reset: show the full pathway" },
    icon("M8 3a5 5 0 1 1-4.6 3H1.2L4 2.8 6.8 6H4.9A3.6 3.6 0 1 0 8 4.4z"), h("span", { class: "t" }, "Reset"));
  const speed = h("select", { class: "nrp-speed", "aria-label": "Replay speed" },
    ...[["0.5", "0.5×"], ["1", "1×"], ["2", "2×"], ["4", "4×"]].map(([v, t]) => h("option", { value: v, selected: v === "1" }, t)));
  const btnOut = h("button", { class: "nrp-btn", type: "button", "aria-label": "Zoom out" }, "−");
  const btnIn = h("button", { class: "nrp-btn", type: "button", "aria-label": "Zoom in" }, "+");
  const btnFit = h("button", { class: "nrp-btn", type: "button", "aria-label": "Fit the pathway to view" }, h("span", {}, "Fit"));
  const btnCalm = h("button", { class: "nrp-btn", type: "button", "aria-pressed": String(st.calm),
    "aria-label": "Reduce motion" }, h("span", {}, "Reduce motion"));
  const status = h("div", { class: "nrp-status", role: "status", "aria-live": "polite" });
  wrap.appendChild(h("div", { class: "nrp-bar", role: "toolbar", "aria-label": "Pathway controls" },
    btnReplay, btnPause, btnReset, speed, h("span", { class: "nrp-sep" }), btnOut, btnIn, btnFit,
    h("span", { class: "nrp-sep" }), btnCalm, status));

  const canvas = h("div", { class: "nrp-canvas", tabindex: "0", role: "group",
    "aria-label": "Computational pathway. Tab to a step and press Enter to inspect it; arrow keys pan, plus and minus zoom, 0 fits." });
  const badge = h("div", { class: "nrp-replaybadge" }, "Replay · not live");
  const hint = h("div", { class: "nrp-hint", "aria-hidden": "true" }, "drag to pan · ctrl + scroll to zoom");
  canvas.append(badge, hint);
  wrap.appendChild(canvas);

  wrap.appendChild(h("div", { class: "nrp-legend", "aria-label": "Legend" },
    ...[["routing", "Routing and estimation"], ["tool", "Retrieval and tools"], ["model", "Model inference"],
        ["verify", "Verification and escalation"], ["success", "Released / deterministic"],
        ["warn", "Clarification or withheld"], ["error", "Error"]]
      .map(([g, t]) => h("span", {}, h("i", { style: `background:${GROUP_COLOR[g]}` }), t)),
    h("span", {}, h("i", { class: "dash" }), "Planned but never ran")));

  const insp = h("section", { class: "nrp-insp", "aria-label": "Step inspector", "aria-live": "polite" });
  wrap.appendChild(insp);

  const executedNodes = () => st.lay.nodes.filter((n) => n.seq !== null && n.seq !== undefined)
    .sort((a, b) => a.seq - b.seq);

  function draw() {
    const width = Math.max(300, canvas.clientWidth || root.clientWidth || 900);
    st.lay = layout(graph, width);
    const { W, H, nodes, byId, vertical } = st.lay;
    canvas.querySelector("svg") && canvas.querySelector("svg").remove();
    const svg = s("svg", { class: "nrp-svg", viewBox: `0 0 ${W} ${H}`, role: "img",
      "aria-label": `Pathway with ${executedNodes().length} executed steps, outcome: ${graph.terminal ? graph.terminal.label : "unknown"}` });
    svg.style.height = `${(H * Math.min(1, width / W)).toFixed(0)}px`;
    svg.setAttribute("preserveAspectRatio", "xMidYMin meet");
    svg.appendChild(s("defs", {},
      s("linearGradient", { id: "nrp-grad-flow", gradientUnits: "userSpaceOnUse", x1: 0, y1: 0, x2: W, y2: 0 },
        s("stop", { offset: "0", "stop-color": "#A98BFF" }), s("stop", { offset: "1", "stop-color": "#FF408C" })),
      s("filter", { id: "nrp-glow", x: "-50%", y: "-50%", width: "200%", height: "200%" }, s("feGaussianBlur", { stdDeviation: "9" })),
      s("filter", { id: "nrp-blur", x: "-20%", y: "-50%", width: "140%", height: "200%" }, s("feGaussianBlur", { stdDeviation: "3" }))));
    const vp = s("g", { class: "nrp-vp" });
    svg.appendChild(vp);
    vp.appendChild(neuralBackground(W, H, String(graph.title || "") + nodes.length));
    const eG = s("g", {}), lG = s("g", {}), nG = s("g", {});
    vp.append(eG, nG, lG);
    st.edgeEls = [];
    for (const e of graph.edges) {
      const a = byId[e.from], b = byId[e.to];
      if (!a || !b) continue;
      const d = edgePath(a, b, vertical);
      const kind = e.kind || "flow";
      const glow = e.executed ? s("path", { class: `nrp-edge-glow ${kind}`, d }) : null;
      const path = s("path", { class: `nrp-edge ${kind}`, d });
      const dash = e.executed && kind === "flow" ? s("path", { class: "nrp-flowdash", d }) : null;
      if (glow) eG.appendChild(glow);
      eG.appendChild(path);
      if (dash) eG.appendChild(dash);
      let lbl = null;
      if (e.label) {
        // the label is wider than the gap between nodes: on a shared row it sits above the gap, clear of both labels
        const tw = e.label.length * 6.2 + 14;
        const sameRow = !vertical && Math.abs(a.y - b.y) < 1;
        const mx = (Math.min(a.x, b.x) + NODE_W + Math.max(a.x, b.x)) / 2;
        const my = sameRow ? Math.min(a.y, b.y) - 14 : (a.y + b.y) / 2 + NODE_H / 2 - 22;
        lbl = s("g", { class: `nrp-elabel ${kind}`, transform: `translate(${(vertical ? a.x + NODE_W / 2 + 8 : mx - tw / 2).toFixed(1)},${(vertical ? (a.y + NODE_H + b.y) / 2 - 9 : my - 9).toFixed(1)})` },
          s("rect", { width: tw.toFixed(1), height: 18, rx: 9 }), s("text", { x: 7, y: 12.5 }, e.label));
        lG.appendChild(lbl);
      }
      st.edgeEls.push({ e, els: [glow, path, dash, lbl].filter(Boolean), path, to: e.to });
    }
    st.nodeEls = {};
    for (const n of nodes) {
      const off = OFF_STATES.has(n.state);
      const g = s("g", { class: `nrp-node g-${n.group} st-${n.state}` + (off ? " off" : " ran") + (n.state === "unavailable" ? " unavailable" : ""),
        transform: `translate(${n.x},${n.y})`, tabindex: "0", role: "button",
        "aria-label": `${n.seq ? "Step " + n.seq + ": " : "Not executed: "}${n.label}${n.sub ? ", " + n.sub : ""}, ${STATE_TEXT[n.state] || n.state}` +
                      (n.timed ? `, ${fmtMs(n.duration_ms)} recorded` : "") });
      g.style.color = GROUP_COLOR[n.group] || "#fff";
      g.appendChild(s("rect", { class: "halo", x: 8, y: 10, width: NODE_W - 16, height: NODE_H - 20, rx: 14 }));
      g.appendChild(s("rect", { class: "card", width: NODE_W, height: NODE_H, rx: 12 }));
      g.appendChild(glyph(n.group, 26, NODE_H / 2));
      g.appendChild(s("text", { class: "lbl", x: 48, y: 25 }, clip(n.label, 20)));
      g.appendChild(s("text", { class: "sub", x: 48, y: 41 }, clip(n.sub, 24)));
      g.appendChild(s("text", { class: "dur", x: 48, y: 56 }, off ? (STATE_TEXT[n.state] || n.state) :
        n.timed ? fmtMs(n.duration_ms) : (n.type === "user_input" ? "" : "not timed")));
      if (n.seq) g.appendChild(s("text", { class: "seq", x: NODE_W - 7, y: 11.5, "text-anchor": "end" }, String(n.seq)));
      const badges = (n.badges || []).slice(0, 2);
      badges.forEach((b, i) => {
        const tone = /cut|reject|inconclusive|unsupported|partial/.test(b) ? "b-warn" : /conflict|fail|malformed/.test(b) ? "b-bad" :
          /agree/.test(b) ? "b-good" : "b-info";
        const tw = b.length * 6.4 + 12;
        g.appendChild(s("g", { class: `badge ${tone}`, transform: `translate(${NODE_W - tw - 6 - i * (tw + 4)},${NODE_H - 4})` },
          s("rect", { width: tw.toFixed(1), height: 15, rx: 7.5 }), s("text", { x: 6, y: 11 }, b)));
      });
      g.appendChild(s("title", {}, `${n.label}${n.sub ? " — " + n.sub : ""}`));
      g.addEventListener("click", (ev) => { ev.stopPropagation(); select(n.id, true); });
      g.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); select(n.id, true); }
        else if (ev.key === "ArrowRight" || ev.key === "ArrowDown" || ev.key === "ArrowLeft" || ev.key === "ArrowUp") {
          ev.preventDefault(); ev.stopPropagation();
          const order = st.lay.nodes.slice().sort((p, q) => (p.col - q.col) || (p.lane - q.lane));
          const i = order.findIndex((m) => m.id === n.id);
          const nx = order[Math.min(order.length - 1, Math.max(0, i + (ev.key === "ArrowRight" || ev.key === "ArrowDown" ? 1 : -1)))];
          st.nodeEls[nx.id].focus(); select(nx.id, false);
        }
      });
      nG.appendChild(g);
      st.nodeEls[n.id] = g;
    }
    st.particle = s("circle", { class: "nrp-particle", r: 4.5, cx: -20, cy: -20, opacity: 0 });
    vp.appendChild(st.particle);
    canvas.insertBefore(svg, badge);
    st.svg = svg; st.vp = vp;
    applyTransform();
    if (st.selected) markSelected();
    if (st.playing) paintProgress();
  }

  function applyTransform() {
    if (!st.vp) return;
    st.vp.setAttribute("transform", `translate(${st.tx.toFixed(1)},${st.ty.toFixed(1)}) scale(${st.zoom.toFixed(3)})`);
  }
  function zoomBy(f) { st.zoom = Math.min(3, Math.max(0.4, st.zoom * f)); const { W, H } = st.lay;
    st.tx = (W - W * st.zoom) / 2; st.ty = Math.min(0, (H - H * st.zoom) / 2); applyTransform(); }
  function fit() { st.zoom = 1; st.tx = 0; st.ty = 0; applyTransform(); }

  // ---- inspector --------------------------------------------------------------------------------------------
  function meter(label, value, max, cls, note, extra, shown) {
    // `shown` replaces the value text (e.g. "unavailable", "412 known"); the bar still draws only a known value
    const pct = (typeof value === "number" && typeof max === "number" && max > 0) ? Math.min(100, value / max * 100) : null;
    const vText = shown ?? fmtInt(value) ?? "not recorded";
    const track = h("div", { class: "nrp-track", role: "img",
      "aria-label": `${label}: ${vText} of ${fmtInt(max) ?? "not recorded"}` });
    if (pct !== null) { const f = h("div", { class: `nrp-fill ${cls}` }); f.style.width = pct.toFixed(1) + "%"; track.appendChild(f); }
    if (extra) track.appendChild(extra);
    return h("div", { class: "nrp-meter" },
      h("div", { class: "nrp-meter-top" }, h("span", {}, label),
        h("b", {}, `${vText} / ${fmtInt(max) ?? "not recorded"}`)),
      track, note ? h("div", { class: "nrp-meter-note" }, note) : null);
  }

  function callMeter(b, title) {
    // output tokens of one call against the cap sent with it; reasoning is drawn inside output, never added
    const out = b.output, cap = b.cap;
    const track = h("div", { class: "nrp-track", role: "img",
      "aria-label": `${title}: ${fmtInt(out) ?? "not reported"} output tokens of a ${fmtInt(cap) ?? "unrecorded"} cap` +
                    (typeof b.reasoning === "number" ? `, ${fmtInt(b.reasoning)} of them reasoning` : "") });
    if (typeof out === "number" && typeof cap === "number" && cap > 0) {
      const f = h("div", { class: "nrp-fill " + (b.truncated ? "cut" : "tokens") }); f.style.width = Math.min(100, out / cap * 100).toFixed(1) + "%";
      track.appendChild(f);
      if (typeof b.reasoning === "number" && b.reasoning > 0) {
        const r = h("div", { class: "nrp-fill reason" }); r.style.width = Math.min(100, b.reasoning / cap * 100).toFixed(1) + "%"; track.appendChild(r);
      }
    }
    const util = typeof b.utilization === "number" ? `${Math.round(b.utilization * 100)}% of cap` : "utilization unknown";
    return h("div", { class: "nrp-meter" },
      h("div", { class: "nrp-meter-top" }, h("span", {}, title),
        h("b", {}, `${fmtInt(out) ?? "not reported"} / ${fmtInt(cap) ?? "not recorded"} tokens`)),
      track,
      h("div", { class: "nrp-meter-note" }, `${util}` +
        (typeof b.reasoning === "number" ? ` · reasoning ${fmtInt(b.reasoning)} (inside the output count) · visible ${fmtInt(b.visible) ?? "?"}` : " · reasoning not reported") +
        (b.truncated ? " · cut off at the cap" : "")));
  }

  function requestBudget() {
    const b = graph.budget || {};
    const box = h("div", {});
    box.appendChild(h("p", { class: "nrp-sec" }, "Request budget"));
    box.appendChild(meter("Model calls used / allowed", b.calls_used, b.calls_allowed, "calls",
      typeof b.calls_remaining === "number" ? `${b.calls_remaining} call${b.calls_remaining === 1 ? "" : "s"} left`
        : (b.execution_recorded === false ? "no execution record in this trace" : null),
      null, typeof b.calls_used === "number" ? null : "unavailable"));
    // provider-reported output only: a call that reported no count is never drawn as 0
    const os = b.output_status;
    const outShown = os === "partial" ? `${fmtInt(b.output_reported)} known`
      : (os === "unavailable" || os === "unknown" || os === "not_recorded") ? "unavailable" : null;
    const outLead = os === "partial" ? `incomplete: ${b.output_calls_missing} of ${b.output_calls} calls did not report output tokens · `
      : os === "unavailable" ? `not reported by the provider for ${b.output_calls === 1 ? "the call" : `any of the ${b.output_calls} calls`} · `
      : os === "unknown" ? "no execution record in this trace · " : os === "not_recorded" ? "not recorded in this trace · " : os === "none" ? "no model call reached the provider · " : "";
    box.appendChild(meter("Output tokens reported / allowance", b.output_reported, b.output_allowed, "tokens",
      outLead +
      (typeof b.reasoning === "number" ? `includes ${fmtInt(b.reasoning)} reasoning tokens (a subset, not extra)` : "reasoning tokens not reported") +
      (typeof b.output_charged === "number" && b.output_charged !== b.output_reported
        ? ` · budget accounting charged ${fmtInt(b.output_charged)} (reservations for calls without reported usage; not provider usage)` : "") +
      (typeof b.output_remaining === "number" ? ` · ${fmtInt(b.output_remaining)} left` : ""), null, outShown));
    if ((b.per_call || []).length) {
      box.appendChild(h("p", { class: "nrp-sec" }, "Per-call utilization (output vs cap sent)"));
      box.appendChild(h("div", { class: "nrp-key" }, h("span", {}, h("i", { style: "background:#FF408C" }), "output"),
        h("span", {}, h("i", { style: "background:#FFC857" }), "reasoning share of it"),
        h("span", {}, h("i", { style: "background:#FFB547" }), "cut off")));
      const mini = h("div", { class: "nrp-mini" });
      for (const c of b.per_call) {
        const tr = h("div", { class: "nrp-track" });
        if (typeof c.output === "number" && typeof c.cap === "number" && c.cap > 0) {
          const f = h("div", { class: "nrp-fill " + (c.truncated ? "cut" : "tokens") }); f.style.width = Math.min(100, c.output / c.cap * 100) + "%"; tr.appendChild(f);
          if (typeof c.reasoning === "number" && c.reasoning > 0) { const r = h("div", { class: "nrp-fill reason" }); r.style.width = Math.min(100, c.reasoning / c.cap * 100) + "%"; tr.appendChild(r); }
        }
        mini.append(h("span", { title: c.model }, c.label), tr, h("span", {}, `${fmtInt(c.output) ?? "not reported"} / ${fmtInt(c.cap) ?? "?"}`));
      }
      box.appendChild(mini);
    } else {
      box.appendChild(h("p", { class: "nrp-meter-note" }, b.execution_recorded === false
        ? "Execution details unavailable: the response recorded no steps, so calls, tokens and cost cannot be shown."
        : "No model call reached the provider: 0 tokens, $0."));
    }
    return box;
  }

  function texts(n) {
    const out = [];
    for (const t of n.texts || []) {
      const pre = h("pre", {}, t.body);
      if (t.collapsed) out.push(h("details", { class: "nrp-details" }, h("summary", {}, t.title), pre));
      else out.push(h("div", { class: "nrp-textblock" }, h("p", { class: "nrp-sec" }, t.title), pre));
    }
    const links = (n.links || []).map((l) => safeUrl(l.url)).filter(Boolean);
    if (links.length) out.push(h("div", {}, h("p", { class: "nrp-sec" }, "Sources"),
      h("div", { class: "nrp-links" }, ...links.map((u) => h("a", { href: u, target: "_blank", rel: "noopener noreferrer" }, u)))));
    return out;
  }

  function measureBars(m) {
    // proportional bars from the tool's structured measurement (plain text only)
    const box = h("div", { class: "nrp-meas" + (m.consistent ? "" : " bad") },
      h("p", { class: "nrp-sec" }, m.title), h("p", { class: "nrp-meas-v" }, m.verdict));
    for (const b of m.bars || []) {
      const tr = h("div", { class: "nrp-track", role: "img", "aria-label": `${b.label}: ${b.text}` });
      const f = h("div", { class: "nrp-fill m-" + b.cls }); f.style.width = (Math.max(0, Math.min(1, b.share)) * 100).toFixed(1) + "%";
      tr.appendChild(f);
      box.appendChild(h("div", { class: "nrp-meas-row" }, h("span", {}, b.label), tr, h("b", {}, b.text)));
    }
    box.appendChild(h("div", { class: "nrp-meter-note" }, m.note));
    return box;
  }

  function renderInspector(n) {
    insp.replaceChildren();
    if (!n) {
      insp.appendChild(h("div", { class: "nrp-insp-top" }, h("h3", {}, "Inspector"),
        h("span", { class: "nrp-insp-meta" }, "Select a step in the pathway (click, or Tab then Enter) to see its record.")));
      insp.appendChild(requestBudget());
      return;
    }
    const ex = executedNodes();
    insp.appendChild(h("div", { class: "nrp-insp-top" },
      (() => { const d = h("span", { class: "nrp-dot" }); d.style.background = GROUP_COLOR[n.group] || "#fff"; return d; })(),
      h("h3", {}, n.label), h("span", { class: "nrp-state " + n.state }, STATE_TEXT[n.state] || n.state),
      h("span", { class: "nrp-insp-meta" }, n.seq ? `step ${n.seq} of ${ex.length}` : "planned, never executed"),
      n.timed ? h("span", { class: "nrp-insp-meta" }, `recorded ${fmtMs(n.duration_ms)}`) : null));
    const dl = h("dl", { class: "nrp-facts" });
    for (const [k, v] of n.facts || []) dl.append(h("dt", {}, k), h("dd", {}, v));
    const left = h("div", {}, dl);
    const right = h("div", {});
    if (n.budget) right.appendChild(callMeter(n.budget, n.group === "verify" ? "Check call: output vs cap" : "This call: output vs cap"));
    if (n.measurement) right.appendChild(measureBars(n.measurement));
    for (const el of texts(n)) right.appendChild(el);
    if (n.type === "dynamic_router" || n.type.startsWith("model_") || n.type === "retry_same_model" || n.type === "escalation_stronger_model")
      right.appendChild(requestBudget());
    insp.appendChild(h("div", { class: "nrp-cols" }, left, right));
  }

  function markSelected() {
    for (const [id, el] of Object.entries(st.nodeEls || {})) el.classList.toggle("selected", id === st.selected);
  }
  function select(id, focusInspector) {
    st.selected = id; markSelected();
    renderInspector(st.lay.byId[id]);
  }

  // ---- replay of recorded durations (compressed), never presented as live ------------------------------------
  function playMs(n) {
    if (!n.timed || typeof n.duration_ms !== "number") return 380 / st.speed;
    return Math.min(1700, Math.max(420, 420 + 260 * Math.log10(1 + n.duration_ms))) / st.speed;
  }
  function paintProgress() {
    const ex = executedNodes();
    const reached = new Set(ex.slice(0, st.idx + 1).map((n) => n.id));
    const cur = ex[st.idx];
    for (const n of st.lay.nodes) {
      const el = st.nodeEls[n.id];
      const future = n.seq ? !reached.has(n.id) : st.idx < ex.length - 1;
      el.classList.toggle("future", st.playing && future);
      el.classList.toggle("current", st.playing && cur && cur.id === n.id);
    }
    for (const ed of st.edgeEls) for (const el of ed.els)
      el.classList.toggle("future", st.playing && !(reached.has(ed.to) && ed.e.executed));
  }
  function stopTimers() { clearTimeout(st.timer); cancelAnimationFrame(st.raf); st.timer = null; st.raf = null; }
  function setStatus(...parts) { status.replaceChildren(...parts); }
  function step() {
    const ex = executedNodes();
    st.idx += 1;
    if (st.idx >= ex.length) return finish();
    const n = ex[st.idx];
    paintProgress();
    setStatus(h("b", {}, `Replay ${st.idx + 1}/${ex.length}`), ` · ${n.label}` + (n.timed ? ` · ${fmtMs(n.duration_ms)} recorded` : " · not timed"));
    if (!st.calm && st.idx > 0) animateParticle(ex[st.idx - 1].id, n.id, Math.min(520, playMs(n) * 0.55));
    st.timer = setTimeout(step, st.calm ? Math.max(600, playMs(n)) : playMs(n));
  }
  function animateParticle(fromId, toId, dur) {
    const ed = st.edgeEls.find((x) => x.e.from === fromId && x.e.to === toId);
    if (!ed || !ed.path.getTotalLength) return;
    const L = ed.path.getTotalLength(), t0 = performance.now();
    st.particle.setAttribute("opacity", "1");
    const tick = (t) => {
      const k = Math.min(1, (t - t0) / dur), p = ed.path.getPointAtLength(L * k);
      st.particle.setAttribute("cx", p.x.toFixed(1)); st.particle.setAttribute("cy", p.y.toFixed(1));
      if (k < 1 && st.playing && !st.paused) st.raf = requestAnimationFrame(tick);
      else st.particle.setAttribute("opacity", "0");
    };
    st.raf = requestAnimationFrame(tick);
  }
  function play() {
    stopTimers(); st.playing = true; st.paused = false; st.idx = -1;
    wrap.classList.add("replaying"); btnPause.disabled = false; btnPause.lastChild.textContent = "Pause";
    btnPause.setAttribute("aria-label", "Pause replay");
    step();
  }
  function togglePause() {
    if (!st.playing) return;
    st.paused = !st.paused;
    btnPause.lastChild.textContent = st.paused ? "Resume" : "Pause";
    btnPause.setAttribute("aria-label", st.paused ? "Resume replay" : "Pause replay");
    if (st.paused) { stopTimers(); setStatus(h("b", {}, "Paused"), ` at step ${st.idx + 1}`); }
    else { st.idx -= 1; step(); }
  }
  function finish() {
    stopTimers(); st.playing = false; st.paused = false; st.idx = -1;
    wrap.classList.remove("replaying"); btnPause.disabled = true; btnPause.lastChild.textContent = "Pause";
    paintProgress();
    const rec = graph.replay && typeof graph.replay.recorded_ms === "number" ? graph.replay.recorded_ms : null;
    setStatus(h("b", {}, `${executedNodes().length} steps`), ` · recorded step time ${fmtMs(rec)} · replay is compressed, not live`);
  }

  // ---- wiring ------------------------------------------------------------------------------------------------
  btnReplay.addEventListener("click", play);
  btnPause.addEventListener("click", togglePause);
  btnReset.addEventListener("click", () => { finish(); fit(); st.selected = null; markSelected(); renderInspector(null); });
  speed.addEventListener("change", () => { st.speed = parseFloat(speed.value) || 1; });
  btnIn.addEventListener("click", () => zoomBy(1.2));
  btnOut.addEventListener("click", () => zoomBy(1 / 1.2));
  btnFit.addEventListener("click", fit);
  btnCalm.addEventListener("click", () => {
    st.calm = !st.calm; wrap.classList.toggle("calm", st.calm); btnCalm.setAttribute("aria-pressed", String(st.calm));
  });
  canvas.addEventListener("keydown", (ev) => {
    if (ev.target !== canvas) return;
    const k = ev.key, step_ = 40;
    if (k === "+" || k === "=") zoomBy(1.2); else if (k === "-" || k === "_") zoomBy(1 / 1.2);
    else if (k === "0" || k === "f" || k === "F") fit();
    else if (k === "ArrowLeft") st.tx += step_; else if (k === "ArrowRight") st.tx -= step_;
    else if (k === "ArrowUp") st.ty += step_; else if (k === "ArrowDown") st.ty -= step_;
    else return;
    ev.preventDefault(); applyTransform();
  });
  canvas.addEventListener("wheel", (ev) => {
    if (!(ev.ctrlKey || ev.metaKey)) return;  // plain scrolling keeps scrolling the page
    ev.preventDefault(); zoomBy(ev.deltaY < 0 ? 1.1 : 1 / 1.1);
  }, { passive: false });
  let drag = null;
  canvas.addEventListener("pointerdown", (ev) => {
    if (ev.button !== 0 || (ev.target.closest && ev.target.closest(".nrp-node"))) return;
    drag = { x: ev.clientX, y: ev.clientY, tx: st.tx, ty: st.ty, moved: false };
    canvas.setPointerCapture(ev.pointerId); canvas.classList.add("dragging");
  });
  canvas.addEventListener("pointermove", (ev) => {
    if (!drag) return;
    const r = st.svg.getBoundingClientRect(), k = st.lay.W / Math.max(1, r.width);
    st.tx = drag.tx + (ev.clientX - drag.x) * k; st.ty = drag.ty + (ev.clientY - drag.y) * k; applyTransform();
  });
  const endDrag = () => { drag = null; canvas.classList.remove("dragging"); };
  canvas.addEventListener("pointerup", endDrag); canvas.addEventListener("pointercancel", endDrag);

  let lastW = 0;
  const ro = new ResizeObserver(() => {
    const w = Math.round(canvas.clientWidth);
    if (w && Math.abs(w - lastW) > 8) { lastW = w; draw(); }
  });
  ro.observe(canvas);
  draw();
  renderInspector(null);
  finish();
  const uid = opts.uid;
  if (uid && !SEEN.has(uid) && !st.calm && opts.autoplay) { SEEN.add(uid); setTimeout(play, 350); }
  else if (uid) SEEN.add(uid);

  return () => { stopTimers(); ro.disconnect(); };
}

// ---- the evidence and confidence view ----------------------------------------------------------------------
function renderEvidence(root, graph) {
  const ev = graph.evidence || {};
  const wrap = h("div", { class: "nrp nre" });
  root.appendChild(wrap);

  // confidence
  const conf = h("div", { class: "nre-card" });
  conf.appendChild(h("p", { class: "nre-k" }, "Confidence decision"));
  const dtext = { accept: "Accepted", escalate: "Rejected → next attempt", withhold: "Withheld" }[ev.decision] ||
    (graph.terminal && graph.terminal.type === "clarification" ? "No draft: clarification requested" :
     ev.completion ? "Deterministic: validated without a model" : "No decision recorded");
  conf.appendChild(h("p", { class: "nre-big" }, dtext));
  conf.appendChild(h("p", { class: "nrp-insp-meta" }, ev.label_text || "no evidence label"));
  if (typeof ev.score === "number") {
    const g = h("div", { class: "nre-gauge", role: "img",
      "aria-label": `Heuristic score ${ev.score}` + (typeof ev.threshold === "number" ? ` against threshold ${ev.threshold}` : ", threshold not recorded") });
    const f = h("div", { class: "fill" }); f.style.width = Math.max(0, Math.min(100, ev.score * 100)) + "%";
    f.style.background = ev.decision === "accept" ? "linear-gradient(90deg,#3FBF88,#5FE3A8)" : "linear-gradient(90deg,#E08A1E,#FFB547)";
    g.appendChild(f);
    if (typeof ev.threshold === "number") {
      const t = h("div", { class: "thr" }, h("span", {}, `threshold ${ev.threshold}`)); t.style.left = `calc(${ev.threshold * 100}% - 1px)`; g.appendChild(t);
    }
    conf.appendChild(g);
    conf.appendChild(h("p", { class: "nre-note" }, `Score ${ev.score}` + (typeof ev.threshold === "number" ? ` vs threshold ${ev.threshold}` : " (threshold not in this record)") +
      ". Heuristic scores, not probabilities of correctness."));
  } else {
    conf.appendChild(h("p", { class: "nre-note" }, (ev.execution_recorded === false
      ? "No confidence score: the response recorded no steps, so no check can be shown."
      : "No confidence score: no model draft reached the check.") + " Heuristic scores, when present, are not probabilities of correctness."));
  }
  if ((ev.reasons || []).length) conf.appendChild(h("ul", { class: "nre-list" }, ...ev.reasons.map((r) => h("li", {}, r))));

  // flags
  const fl = h("div", { class: "nre-card" });
  fl.appendChild(h("p", { class: "nre-k" }, "Signals"));
  const flags = ev.flags || [];
  fl.appendChild(h("div", { class: "nre-flags" }, ...(flags.length ? flags.map(([k]) => h("span", { class: "nre-flag " + k }, k.replace(/_/g, " ")))
    : [h("span", { class: "nre-flag none" }, "no warnings recorded")])));
  if (flags.length) fl.appendChild(h("ul", { class: "nre-list" }, ...flags.map(([, t]) => h("li", {}, t))));
  if (ev.clarification) fl.appendChild(h("div", { class: "nre-src" }, h("b", {}, "Clarification asked"), h("p", {}, ev.clarification.question),
    ev.clarification.reason ? h("p", { class: "meta" }, ev.clarification.reason) : null));
  if (ev.completion) fl.appendChild(h("div", { class: "nre-src deterministic_completion" }, h("b", {}, `Deterministic answer · ${String(ev.completion.source || "").replace(/_/g, " ")}`),
    h("p", { class: "meta" }, `validation: ${(ev.completion.validation || []).join("; ") || "none recorded"}`)));
  wrap.appendChild(h("div", { class: "nre-grid" }, conf, fl));

  // sources
  const src = h("div", { class: "nre-card" });
  src.appendChild(h("p", { class: "nre-k" }, "Evidence sources"));
  if ((ev.sources || []).length) {
    for (const x of ev.sources) {
      const urls = (x.urls || []).map(safeUrl).filter(Boolean);
      src.appendChild(h("div", { class: "nre-src " + x.type }, h("b", {}, x.label), x.status && x.status !== "ok" ? ` · ${x.status.replace(/_/g, " ")}` : "",
        x.summary ? h("p", {}, x.summary) : null, x.detail ? h("p", { class: "meta" }, x.detail) : null,
        urls.length ? h("div", { class: "nrp-links" }, ...urls.map((u) => h("a", { href: u, target: "_blank", rel: "noopener noreferrer" }, u))) : null));
    }
  } else {
    src.appendChild(h("p", { class: "nre-note" }, ev.execution_recorded === false
      ? "Sources unavailable: the response recorded no steps, so no tool, reference, retrieval or model can be named."
      : "No tool, reference or retrieval evidence: the answer (if any) rests on the model and any check below."));
  }
  // independent check
  if (ev.independent) {
    const draft = (graph.nodes.filter((n) => n.group === "model" && n.seq && (n.texts || []).length).pop() || { texts: [] }).texts[0];
    src.appendChild(h("p", { class: "nre-k", style: "margin-top:14px" }, `Independent check · ${ev.independent.model} · ${ev.independent.outcome || ev.independent.status}`));
    src.appendChild(h("div", { class: "nre-vs" },
      h("div", {}, h("span", { class: "nrp-insp-meta" }, "Draft"), h("pre", {}, draft ? draft.body : "not recorded")),
      h("div", { class: "mid" }, ev.independent.outcome || "compared"),
      h("div", {}, h("span", { class: "nrp-insp-meta" }, "Independent answer (never saw the draft)"), h("pre", {}, ev.independent.answer || "not recorded"))));
    if (ev.independent.detail) src.appendChild(h("p", { class: "nre-note" }, ev.independent.detail));
    src.appendChild(h("p", { class: "nre-note" }, "Agreement between two models is secondary evidence, not proof."));
  }
  wrap.appendChild(src);

  // coverage
  if (ev.coverage && (ev.coverage.parts || []).length) {
    const cov = h("div", { class: "nre-card" });
    cov.appendChild(h("p", { class: "nre-k" }, ev.coverage.compound ? "Per-part coverage (compound question)" : "Coverage"));
    const tb = h("table", { class: "nre-table" }, h("thead", {}, h("tr", {}, h("th", {}, "Part"), h("th", {}, "Status"), h("th", {}, "Backed by"))));
    const body = h("tbody", {});
    for (const p of ev.coverage.parts) body.appendChild(h("tr", {}, h("td", {}, p.part), h("td", {}, h("span", { class: "nre-pill " + p.status }, p.status)),
      h("td", {}, p.evidence || (p.check ? `independent check: ${p.check}` : p.needs_evidence ? "nothing" : "open-ended (no evidence needed)"))));
    tb.appendChild(body); cov.appendChild(tb);
    if ((ev.coverage.unrequested || []).length) cov.appendChild(h("p", { class: "nre-note" }, "Claims nothing backs: " + ev.coverage.unrequested.join("; ")));
    wrap.appendChild(cov);
  }

  // rejected drafts, collapsed
  if ((ev.rejected || []).length) {
    const rj = h("div", { class: "nre-card" });
    rj.appendChild(h("p", { class: "nre-k" }, `Rejected drafts (${ev.rejected.length}) · never released`));
    for (const r of ev.rejected) {
      rj.appendChild(h("details", { class: "nrp-details" },
        h("summary", {}, `Attempt ${r.attempt ?? "?"} · ${r.tier || "?"} · ${r.model} · ${r.decision || "rejected"}`),
        h("pre", {}, r.text || "(no visible text)"),
        (r.reasons || []).length ? h("ul", { class: "nre-list" }, ...r.reasons.map((x) => h("li", {}, x))) : null));
    }
    wrap.appendChild(rj);
  }
  return () => {};
}

export default function (component) {
  const { data, parentElement } = component;
  let root = parentElement.querySelector(".nrp-root");
  if (!root) { root = document.createElement("div"); root.className = "nrp-root"; parentElement.appendChild(root); }
  root.replaceChildren();
  if (!data || !data.graph || !Array.isArray(data.graph.nodes)) {
    root.appendChild(h("p", { class: "nrp" }, "No pathway to show."));
    return () => {};
  }
  try {
    return data.view === "evidence" ? renderEvidence(root, data.graph)
      : renderPathway(root, data.graph, { uid: data.uid, autoplay: data.autoplay !== false });
  } catch (err) {
    root.replaceChildren(h("p", { class: "nrp" }, "The pathway could not be drawn for this trace."));
    console.error("pathway render error", err && err.message);
    return () => {};
  }
}
