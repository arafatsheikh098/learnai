/* Lesson: Inside a Transformer Block — clickable SVG of the full Transformer (encoder +
   decoder) with BERT / GPT toggles, a follow-one-token tour, an Add & Norm playground and
   a parameter calculator. All parameter counts are computed from the formulas below. */
(function () {
  "use strict";

  /* PURE-START */
  const CONFIGS = {
    full: { name: "Original Transformer (base)", d: 512, h: 8, dff: 2048, N: 6, V: 37000, Vnote: "about 37,000 (shared English–German BPE)", pos: "sinusoidal (0 parameters)", posParams: 0, act: "ReLU", total: "about 65 million (as reported in the paper)" },
    bert: { name: "BERT-base", d: 768, h: 12, dff: 3072, N: 12, V: 30522, Vnote: "30,522 (WordPiece)", pos: "learned, 512 positions (+ 2 segment rows)", posParams: 512 * 768 + 2 * 768, act: "GELU", total: "about 110 million (109,482,240)" },
    gpt: { name: "GPT-2 small", d: 768, h: 12, dff: 3072, N: 12, V: 50257, Vnote: "50,257 (byte-level BPE)", pos: "learned, 1024 positions", posParams: 1024 * 768, act: "GELU", total: "about 124 million (124,439,808)" },
  };
  const P = {
    attn: (d) => 4 * d * d + 4 * d,                 // W_Q, W_K, W_V, W_O (d×d each) + 4 bias vectors
    ffn: (d, f) => 2 * d * f + f + d,               // d→f and f→d, with biases
    ln: (d) => 2 * d,                               // gamma and beta
  };
  /** GPT-style (decoder-only, weight-tied) total for the calculator. */
  function gptTotal(d, L, V, ctx) {
    const block = P.attn(d) + P.ffn(d, 4 * d) + 2 * P.ln(d);
    return { attn: P.attn(d), ffn: P.ffn(d, 4 * d), ln: 2 * P.ln(d), block, blocks: L * block, emb: V * d, pos: ctx * d, finalLN: P.ln(d), total: L * block + V * d + ctx * d + P.ln(d) };
  }
  function layerNorm(v, eps = 1e-5) {
    const m = v.reduce((a, b) => a + b, 0) / v.length;
    const va = v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length;
    return { mean: m, std: Math.sqrt(va + eps), out: v.map((x) => (x - m) / Math.sqrt(va + eps)) };
  }
  /* PURE-END */

  const L = window.LearnAI;
  if (!L) return;
  const get = (id) => document.getElementById(id);
  const set = (id, s) => { const el = get(id); if (el) el.textContent = s; };
  const num = (n) => Math.round(n).toLocaleString("en-US");
  const short = (n) => (n >= 1e9 ? (n / 1e9).toFixed(2) + "B" : n >= 1e6 ? (n / 1e6).toFixed(1) + "M" : n >= 1e3 ? (n / 1e3).toFixed(1) + "K" : String(n));
  const f2 = (v) => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2).replace("-", "−");
  const SVGNS = "http://www.w3.org/2000/svg";
  const sv = (tag, attrs, parent) => { const el = document.createElementNS(SVGNS, tag); Object.entries(attrs || {}).forEach(([k, v]) => el.setAttribute(k, v)); if (parent) parent.append(el); return el; };

  /* ===================== Viz 1: the architecture diagram ===================== */
  const svgEl = get("tf-svg"), panel = get("tf-panel");
  const TYPES = {
    embed: { col: "--muted", name: "Embedding" },
    pe: { col: "--c5", name: "Positional encoding" },
    mha: { col: "--c1", name: "Multi-head self-attention" },
    masked: { col: "--c4", name: "Masked multi-head self-attention" },
    cross: { col: "--c2", name: "Cross-attention (encoder–decoder attention)" },
    addnorm: { col: "--c5", name: "Add & Norm" },
    ffn: { col: "--c3", name: "Feed-forward network" },
    out: { col: "--accent", name: "Linear + softmax" },
  };
  const T = { mode: "full", sel: null, explored: new Set(), tour: null, raf: 0 };

  function columns(mode) {
    const layerEnc = [["mha", "Self-attention"], ["addnorm", "Add & Norm"], ["ffn", "Feed-forward"], ["addnorm", "Add & Norm"]];
    const layerDec = mode === "full"
      ? [["masked", "Masked self-attn"], ["addnorm", "Add & Norm"], ["cross", "Cross-attention"], ["addnorm", "Add & Norm"], ["ffn", "Feed-forward"], ["addnorm", "Add & Norm"]]
      : [["masked", "Masked self-attn"], ["addnorm", "Add & Norm"], ["ffn", "Feed-forward"], ["addnorm", "Add & Norm"]];
    const enc = { side: "enc", title: mode === "bert" ? "Encoder (BERT)" : "Encoder", bottom: mode === "bert" ? "Tokens (some [MASK]ed)" : "Inputs (source)", pre: [["embed", "Input embedding"], ["pe", "+ Positional enc."]], layer: layerEnc, post: mode === "bert" ? [["out", "Linear + softmax"]] : [], top: mode === "bert" ? "Guess for each [MASK]" : "" };
    const dec = { side: "dec", title: mode === "gpt" ? "Decoder (GPT)" : "Decoder", bottom: mode === "gpt" ? "Tokens so far" : "Outputs, shifted right", pre: [["embed", "Output embedding"], ["pe", "+ Positional enc."]], layer: layerDec, post: [["out", "Linear + softmax"]], top: "Next-token probabilities" };
    return mode === "full" ? [enc, dec] : mode === "bert" ? [enc] : [dec];
  }

  const BW = 140, BH = 30, GAP = 12, VW = 412;
  let blocks = [], stops = [];
  function buildSVG() {
    if (!svgEl) return;
    svgEl.replaceChildren();
    const mode = T.mode, cols = columns(mode), cfg = CONFIGS[mode];
    const maxBlocks = Math.max(...cols.map((c) => c.pre.length + c.layer.length + c.post.length));
    const H = 64 + maxBlocks * (BH + GAP) + 70;
    svgEl.setAttribute("viewBox", `0 0 ${VW} ${H}`);
    const defs = sv("defs", {}, svgEl);
    const mk = sv("marker", { id: "tf-arrow", viewBox: "0 0 10 10", refX: "9", refY: "5", markerWidth: "7", markerHeight: "7", orient: "auto-start-reverse" }, defs);
    sv("path", { d: "M0,0 L10,5 L0,10 z", style: "fill:var(--muted)" }, mk);
    const gLines = sv("g", {}, svgEl), gBlocks = sv("g", {}, svgEl);
    blocks = [];
    const xs = cols.length === 2 ? [30, 224] : [(VW - BW) / 2 - 8];
    let encTop = null;
    cols.forEach((col, ci) => {
      const x = xs[ci];
      let y = H - 52;                                    // bottom of the first block
      const place = (list, inLayer) => list.map(([t, label]) => {
        const b = { t, label, x, y: y - BH, w: BW, h: BH, side: col.side, inLayer };
        y -= BH + GAP; blocks.push(b); return b;
      });
      const pre = place(col.pre, false);
      y -= 6;
      const layer = place(col.layer, true);
      const layerTop = layer[layer.length - 1].y - 8, layerBot = layer[0].y + BH + 8;
      y -= 6;
      const post = place(col.post, false);
      col.blocks = pre.concat(layer, post);
      // N× layer box
      sv("rect", { x: x - 8, y: layerTop, width: BW + 30, height: layerBot - layerTop, rx: 10, style: "fill:none;stroke:var(--line);stroke-width:1.5;stroke-dasharray:5 4" }, gLines);
      const right = cols.length === 2 && ci === 1;           // decoder label goes right, away from the cross-attention line
      const nx = sv("text", { x: right ? x + BW + 28 : x - 12, y: (layerTop + layerBot) / 2 + 4, "text-anchor": right ? "start" : "end", style: "fill:var(--accent);font:700 13px var(--font)" }, gLines);
      nx.textContent = `${cfg.N}×`;
      if (col.side === "enc") encTop = { x: x + BW / 2, y: layerTop };
      // titles and labels
      const title = sv("text", { x: x + BW / 2, y: 18, "text-anchor": "middle", style: "fill:var(--ink);font:700 13px var(--font)" }, gLines); title.textContent = col.title;
      const bl = sv("text", { x: x + BW / 2, y: H - 18, "text-anchor": "middle", style: "fill:var(--muted);font:600 11px var(--font)" }, gLines); bl.textContent = col.bottom;
      sv("line", { x1: x + BW / 2, y1: H - 32, x2: x + BW / 2, y2: H - 54, "marker-end": "url(#tf-arrow)", style: "stroke:var(--muted);stroke-width:1.5" }, gLines);
      if (col.top) {
        const last = col.blocks[col.blocks.length - 1];
        sv("line", { x1: x + BW / 2, y1: last.y, x2: x + BW / 2, y2: last.y - 10, "marker-end": "url(#tf-arrow)", style: "stroke:var(--muted);stroke-width:1.5" }, gLines);
        const tl = sv("text", { x: x + BW / 2, y: last.y - 16, "text-anchor": "middle", style: "fill:var(--muted);font:600 11px var(--font)" }, gLines); tl.textContent = col.top;
      }
      // flow arrows between consecutive blocks
      col.blocks.forEach((b, i) => {
        const nb = col.blocks[i + 1];
        if (nb) sv("line", { x1: x + BW / 2, y1: b.y, x2: x + BW / 2, y2: nb.y + BH + 1, "marker-end": "url(#tf-arrow)", style: "stroke:var(--muted);stroke-width:1.5" }, gLines);
      });
      // residual connections: from below each sublayer around to its Add & Norm
      layer.forEach((b, i) => {
        if (b.t !== "addnorm") return;
        const sub = layer[i - 1];
        const yStart = sub.y + BH + GAP / 2, lane = x + BW + 12;
        sv("path", { d: `M${x + BW / 2},${yStart} H${lane} V${b.y + BH / 2} H${x + BW + 2}`, "marker-end": "url(#tf-arrow)", style: "fill:none;stroke:var(--c5);stroke-width:2" }, gLines);
      });
    });
    // cross-attention feed from the encoder output
    if (cols.length === 2 && encTop) {
      const cross = blocks.find((b) => b.t === "cross");
      const gx = (xs[0] + BW + 22 + xs[1] - 8) / 2;  // middle of the gap between the two layer boxes
      sv("path", { id: "tf-crossline", d: `M${encTop.x},${encTop.y} V${encTop.y - 12} H${gx} V${cross.y + BH / 2} H${cross.x - 2}`, "marker-end": "url(#tf-arrow)", style: "fill:none;stroke:var(--c2);stroke-width:2.2" }, gLines);
      const lab = sv("text", { x: encTop.x, y: encTop.y - 17, "text-anchor": "middle", style: "fill:var(--c2);font:700 10px var(--font)" }, gLines);
      lab.textContent = "encoder output → K, V";
    }
    // blocks
    blocks.forEach((b) => {
      const g = sv("g", { class: "tf-block", tabindex: "0", role: "button", "aria-label": `${TYPES[b.t].name}: show details` }, gBlocks);
      b.g = g;
      const col = TYPES[b.t].col;
      b.rect = sv("rect", { x: b.x, y: b.y, width: b.w, height: b.h, rx: 8, style: `fill:color-mix(in srgb, var(${col}) 20%, var(--surface));stroke:var(${col});stroke-width:1.5` }, g);
      const tx = sv("text", { x: b.x + b.w / 2, y: b.y + b.h / 2 + 4.5, "text-anchor": "middle", style: "fill:var(--ink);font:600 12.5px var(--font);pointer-events:none" }, g);
      tx.textContent = b.label;
      const pick = () => { stopTour(); select(b, true); };
      g.addEventListener("click", pick);
      g.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
    });
    T.dot = sv("circle", { r: 7, cx: -20, cy: -20, style: "fill:var(--c5);stroke:var(--ink);stroke-width:2;pointer-events:none" }, svgEl);
    stops = cols.flatMap((c) => c.blocks);
    if (T.sel) { const again = blocks.find((b) => b.t === T.sel.t && b.side === T.sel.side) || blocks.find((b) => b.t === T.sel.t); select(again || null, false); }
    else paintPanel();
  }

  function shapes(t, cfg) {
    const d = cfg.d;
    const io = {
      embed: [`[n] token IDs`, `[n × ${d}]`],
      pe: [`[n × ${d}]`, `[n × ${d}]`],
      mha: [`[n × ${d}]`, `[n × ${d}]`],
      masked: [`[n × ${d}]`, `[n × ${d}]`],
      cross: [`decoder [m × ${d}] + encoder [n × ${d}]`, `[m × ${d}]`],
      addnorm: [`[n × ${d}] (+ the shortcut copy)`, `[n × ${d}]`],
      ffn: [`[n × ${d}] → widen to [n × ${cfg.dff}]`, `[n × ${d}]`],
      out: [`[n × ${d}]`, `[n × ${cfg.V.toLocaleString("en-US")}] probabilities`],
    };
    return io[t];
  }
  function params(t, cfg) {
    const d = cfg.d;
    switch (t) {
      case "embed": return [`vocab × d_model = ${cfg.V.toLocaleString("en-US")} × ${d}`, cfg.V * d, `Vocabulary: ${cfg.Vnote}.`];
      case "pe": return [cfg.posParams ? "max positions × d_model" : "a fixed formula: sin and cos waves", cfg.posParams, `Type: ${cfg.pos}.`];
      case "mha": case "masked": case "cross": return [`4·d² + 4·d (W_Q, W_K, W_V, W_O and their biases)`, P.attn(d), `${cfg.h} heads, each with d_k = ${d}/${cfg.h} = ${d / cfg.h}. The number of heads doesn't change the count.`];
      case "addnorm": return ["2·d (a scale γ and a shift β per dimension)", P.ln(d), "The Add part has no parameters at all."];
      case "ffn": return [`2·d·d_ff + d_ff + d, with d_ff = ${cfg.dff}`, P.ffn(d, cfg.dff), `Activation: ${cfg.act}. That's about two-thirds of each block's parameters.`];
      default: return [`d_model × vocab (+ a bias per token)`, d * cfg.V, T.mode === "bert" ? "BERT's word-guessing head reuses the embedding table (weight tying) plus a small extra layer." : "Usually shared with the embedding table (weight tying), so often 0 new parameters."];
    }
  }
  const EXPLAIN = {
    embed: "Looks up each token ID's row in the embedding table, turning IDs into vectors of d_model numbers. (Lesson: Tokens & Embeddings.)",
    pe: "Adds a position signal to every vector so the model knows word order. (Lesson: Positional Encoding.)",
    mha: "Every token looks at every other token in the same sentence, in both directions, and mixes in what it needs. Several heads do this in parallel. (Lesson: Self-Attention, Number by Number.)",
    masked: "Self-attention with a mask: each token may only look at itself and the tokens before it, so the model can't peek at the word it's meant to predict. (Lesson: How GPT Writes.)",
    cross: "The decoder's queries look at the encoder's keys and values. This is where a translation model 'reads' the source sentence while writing the target sentence.",
    addnorm: "Add: the sublayer's output is added to its own input (a residual or skip connection, the same trick as ResNet), so information and gradients get a shortcut. Norm: LayerNorm rescales each token's vector to mean 0 and spread 1, keeping the numbers stable.",
    ffn: "A small two-layer network applied to each token on its own: widen to d_ff, apply an activation, shrink back to d_model. Attention moves information between tokens; the feed-forward layer processes it inside each token.",
    out: "A linear layer scores every token in the vocabulary (these scores are called logits), then softmax turns the scores into probabilities that add up to 1.",
  };
  const TOUR = {
    full: {
      intro: "Translating “I love tea” → “আমি চা ভালোবাসি”. We follow “tea” through the encoder, then follow the decoder as it writes “চা”.",
      embed: { enc: "“tea” becomes token ID → row of 512 numbers.", dec: "The decoder starts from the words written so far (“আমি”), each turned into 512 numbers." },
      pe: { enc: "Position 2 is stamped on: “tea” is the third word.", dec: "Positions are added to the decoder's words too." },
      mha: "“tea” looks at “I” and “love” and mixes in their meaning.",
      addnorm: "Shortcut added back, then LayerNorm tidies the numbers. Shape stays [n × 512].",
      ffn: "Each word's vector goes through its own little 512 → 2048 → 512 network.",
      masked: "The next slot can look back at “আমি” but not ahead: there is nothing ahead yet.",
      cross: "The decoder asks the encoder: “which English word matters now?” The strongest match is “tea”.",
      out: "Scores for all ~37,000 tokens → softmax → “চা” gets the highest probability.",
    },
    bert: {
      intro: "BERT reads “I drink [MASK] every morning” and must guess the hidden word. We follow the [MASK] token.",
      embed: { enc: "[MASK] is just another token ID, so it becomes a row of 768 numbers." },
      pe: { enc: "A learned position vector for slot 3 is added." },
      mha: "[MASK] looks both left (“drink”) and right (“every morning”). BERT sees the whole sentence at once.",
      addnorm: "Shortcut plus LayerNorm. Shape stays [n × 768].",
      ffn: "768 → 3072 → 768, for each token separately.",
      out: "After 12 layers the [MASK] vector is scored against all 30,522 tokens: “tea” wins.",
    },
    gpt: {
      intro: "GPT-2 reads “The rain in Chattogram is” and predicts the next token. We follow the last token, “is”.",
      embed: { dec: "“is” becomes a row of 768 numbers (one of 50,257 rows)." },
      pe: { dec: "A learned vector for position 5 is added." },
      masked: "“is” may look back at “rain” and “Chattogram”, but never forward. The mask makes the future invisible.",
      addnorm: "Shortcut plus LayerNorm. Shape stays [n × 768]. (GPT-2 actually normalises before each sublayer.)",
      ffn: "768 → 3072 → 768 inside the token's own vector.",
      out: "After 12 layers, “is” is scored against 50,257 tokens: words like “heavy” get high probability.",
    },
  };
  function tourText(b) {
    const tm = TOUR[T.mode], e = tm[b.t];
    return !e ? "" : typeof e === "string" ? e : e[b.side] || "";
  }

  function select(b, byUser) {
    T.sel = b;
    blocks.forEach((x) => x.g.classList.toggle("on", x === b));
    if (b && byUser) {
      T.explored.add(b.t);
      if (T.explored.size >= 8) L.challenge(get("ch-tf"), true);
    }
    paintPanel();
  }
  function paintPanel() {
    const cfg = CONFIGS[T.mode];
    set("tf-explored", `${T.explored.size} / 8`);
    set("tf-model", cfg.name);
    set("tf-total", cfg.total);
    if (!panel) return;
    const b = T.sel;
    if (!b) {
      panel.innerHTML = `<h4>${cfg.name}</h4><p>${cfg.N} layers · d_model ${cfg.d} · ${cfg.h} heads (d_k ${cfg.d / cfg.h}) · d_ff ${cfg.dff}</p><p><b>Parameters:</b> ${cfg.total}</p><p class="tf-muted">Click any block in the diagram to see what it does, its input and output shapes, and its parameter count. Or press <em>Follow a token</em>.</p>`;
      return;
    }
    const [inS, outS] = shapes(b.t, cfg), [formula, count, note] = params(b.t, cfg);
    const tour = T.tour ? `<p class="tf-tour">🚶 ${tourText(b)}</p>` : "";
    panel.innerHTML = `${tour}<h4>${TYPES[b.t].name}</h4><p>${EXPLAIN[b.t]}</p>
      <dl><dt>Input</dt><dd>${inS}</dd><dt>Output</dt><dd>${outS}</dd><dt>Parameters</dt><dd>${formula}<br><b>${count ? num(count) : "0"}</b> in ${cfg.name}${b.inLayer ? `, per layer (×${cfg.N} layers)` : ""}</dd></dl><p class="tf-muted">${note}</p>`;
  }

  // ----- follow-one-token tour -----
  function stopTour() {
    if (T.raf) cancelAnimationFrame(T.raf);
    T.raf = 0; T.tour = null;
    if (T.dot) { T.dot.setAttribute("cx", -20); T.dot.setAttribute("cy", -20); }
    const btn = get("tf-follow"); if (btn) btn.textContent = "▶ Follow a token";
    const cl = get("tf-crossline"); if (cl) cl.classList.remove("live");
  }
  const centre = (b) => ({ x: b.x + b.w / 2, y: b.y + b.h / 2 });
  function goStop(k) {
    T.tour.k = k;
    const b = stops[k];
    const p = centre(b);
    T.dot.setAttribute("cx", p.x); T.dot.setAttribute("cy", p.y);
    const cl = get("tf-crossline"); if (cl) cl.classList.toggle("live", b.t === "cross");
    select(b, false);
    const cap = get("tf-tourcap"); if (cap) cap.textContent = `Stop ${k + 1} of ${stops.length}: ${TYPES[b.t].name}`;
  }
  function startTour() {
    stopTour();
    T.tour = { k: 0 };
    const cap = get("tf-intro"); if (cap) cap.textContent = TOUR[T.mode].intro;
    goStop(0);
    if (L.reducedMotion()) return;                         // step with "Next stop" instead
    const btn = get("tf-follow"); if (btn) btn.textContent = "⏸ Stop";
    let t0 = performance.now();
    const HOLD = 1500, MOVE = 550;
    const tick = (t) => {
      if (!T.tour) return;
      const el = t - t0;
      if (el > HOLD) {
        const k = T.tour.k;
        if (k >= stops.length - 1) { T.raf = 0; const b2 = get("tf-follow"); if (b2) b2.textContent = "▶ Follow again"; return; }
        const a = centre(stops[k]), b = centre(stops[k + 1]);
        const u = Math.min(1, (el - HOLD) / MOVE), e = u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
        const jump = Math.abs(a.x - b.x) > 1;               // encoder → decoder hop arcs over the top
        const x = a.x + (b.x - a.x) * e, y = a.y + (b.y - a.y) * e - (jump ? Math.sin(Math.PI * e) * 40 : 0);
        T.dot.setAttribute("cx", x); T.dot.setAttribute("cy", y);
        if (u >= 1) { goStop(k + 1); t0 = t; }
      }
      T.raf = requestAnimationFrame(tick);
    };
    T.raf = requestAnimationFrame(tick);
  }
  if (svgEl) {
    const modes = get("tf-modes");
    if (modes) modes.addEventListener("click", (e) => {
      const b = e.target.closest("button[data-mode]");
      if (!b) return;
      stopTour();
      T.mode = b.dataset.mode;
      L.$$("button[data-mode]", modes).forEach((o) => { const on = o === b; o.classList.toggle("ghost", !on); o.setAttribute("aria-pressed", on ? "true" : "false"); });
      const cap = get("tf-intro"); if (cap) cap.textContent = "";
      const tc = get("tf-tourcap"); if (tc) tc.textContent = "";
      buildSVG();
    });
    const fol = get("tf-follow");
    if (fol) fol.addEventListener("click", () => { if (T.raf) stopTour(); else startTour(); });
    const nxt = get("tf-nextstop");
    if (nxt) nxt.addEventListener("click", () => {
      if (T.raf) { cancelAnimationFrame(T.raf); T.raf = 0; const b = get("tf-follow"); if (b) b.textContent = "▶ Follow a token"; }
      if (!T.tour) { T.tour = { k: -1 }; const cap = get("tf-intro"); if (cap) cap.textContent = TOUR[T.mode].intro; }
      goStop(Math.min(stops.length - 1, T.tour.k + 1));
    });
    buildSVG();
  }

  /* ===================== Viz 2: Add & Norm playground ===================== */
  const anEl = get("an-canvas");
  if (anEl) {
    const DEFX = [1, 2, 3, 6], SUB = [1, 0, 1, -2];
    const A = { x: DEFX.slice(), drag: -1, touched: false };
    const REF = layerNorm(DEFX.map((v, i) => v + SUB[i])).out;
    let geo = null;
    const view = L.canvas(anEl, (ctx, w, h, c) => {
      const sum = A.x.map((v, i) => v + SUB[i]), ln = layerNorm(sum);
      const groups = [["x (block input)", A.x, c.c1, true], ["sublayer output", SUB, c.c4, false], ["Add: x + sublayer", sum, c.c5, false], ["Norm: LayerNorm", ln.out, c.c3, false]];
      const two = w < 560, gw = two ? w / 2 : w / 4, gh = two ? h / 2 : h;
      const lo = -3, hi = 9;
      geo = { gw, gh, two, lo, hi };
      groups.forEach(([name, vals, col, drag], gi) => {
        const gx = two ? (gi % 2) * gw : gi * gw, gy = two ? Math.floor(gi / 2) * gh : 0;
        const top = gy + 30, bot = gy + gh - 22;
        const Y = (v) => bot - ((v - lo) / (hi - lo)) * (bot - top);
        ctx.strokeStyle = c.line; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(gx + 10, Y(0)); ctx.lineTo(gx + gw - 10, Y(0)); ctx.stroke();
        ctx.fillStyle = c.ink2; ctx.font = `700 12px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "top";
        ctx.fillText(name, gx + gw / 2, gy + 6);
        const bw = (gw - 30) / 4;
        vals.forEach((v, i) => {
          const bx = gx + 15 + i * bw + 4, y0 = Y(0), y1 = Y(v);
          ctx.fillStyle = fade(col, drag && A.drag === i ? 1 : 0.8);
          ctx.fillRect(bx, Math.min(y0, y1), bw - 8, Math.max(1, Math.abs(y1 - y0)));
          ctx.fillStyle = c.ink; ctx.font = `600 11px ${c.mono}`; ctx.textAlign = "center";
          ctx.textBaseline = v >= 0 ? "bottom" : "top";
          ctx.fillText(f2(v), bx + (bw - 8) / 2, v >= 0 ? y1 - 2 : y1 + 2);
          if (drag) { ctx.strokeStyle = c.ink2; ctx.lineWidth = 1; ctx.setLineDash([2, 3]); ctx.strokeRect(bx - 1, top, bw - 6, bot - top); ctx.setLineDash([]); }
        });
        if (gi === 0) { ctx.fillStyle = c.muted; ctx.font = `10px ${c.font}`; ctx.textBaseline = "bottom"; ctx.fillText("drag the bars ↕", gx + gw / 2, gy + gh - 4); }
        if (gi === 3) { ctx.fillStyle = c.muted; ctx.font = `10px ${c.font}`; ctx.textBaseline = "bottom"; ctx.fillText(`mean ${f2(ln.mean)} → 0, spread ${f2(ln.std)} → 1`, gx + gw / 2, gy + gh - 4); }
      });
    });
    function fade(col, a) {
      const m = /^#([0-9a-f]{6})$/i.exec((col || "").trim());
      if (!m) return col;
      const n = parseInt(m[1], 16);
      return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
    }
    function readout() {
      const sum = A.x.map((v, i) => v + SUB[i]), ln = layerNorm(sum);
      set("an-sum", `[${sum.map(f2).join(", ")}]`);
      set("an-stats", `mean ${f2(ln.mean)}, spread ${f2(ln.std)}`);
      set("an-out", `[${ln.out.map(f2).join(", ")}]`);
      const changed = A.x.some((v, i) => Math.abs(v - DEFX[i]) >= 0.5);
      const same = ln.out.every((v, i) => Math.abs(v - REF[i]) < 0.01);
      set("an-same", same ? (changed ? "same output, different input!" : "same (input unchanged)") : "different");
      const st = get("an-same-stat"); if (st) st.classList.toggle("good", same && changed);
      if (A.touched && changed && same) L.challenge(get("ch-an"), true);
      view.redraw();
    }
    const barAt = (p) => {
      if (!geo) return -1;
      if (p.x > geo.gw || p.y > geo.gh) return -1;
      const bw = (geo.gw - 30) / 4, i = Math.floor((p.x - 15) / bw);
      return i >= 0 && i < 4 ? i : -1;
    };
    const valAt = (p) => {
      const top = 30, bot = geo.gh - 22;
      const v = geo.lo + ((bot - p.y) / (bot - top)) * (geo.hi - geo.lo);
      return L.clamp(Math.round(v * 2) / 2, -2, 8);
    };
    L.pointer(anEl, {
      down(p) { const i = barAt(p); if (i < 0) return; A.drag = i; A.x[i] = valAt(p); A.touched = true; readout(); },
      move(p, e, down) { if (!down || A.drag < 0) return; A.x[A.drag] = valAt(p); readout(); },
      up() { A.drag = -1; readout(); },
    });
    const rs = get("an-reset");
    if (rs) rs.addEventListener("click", () => { A.x = DEFX.slice(); readout(); });
    const sh = get("an-shift");
    if (sh) sh.addEventListener("click", () => { A.x = A.x.map((v) => Math.min(8, v + 1)); A.touched = true; readout(); });
    readout();
  }

  /* ===================== Viz 3: parameter calculator ===================== */
  const pc = { d: get("pc-d"), L: get("pc-l"), V: get("pc-v"), ctx: get("pc-ctx"), h: get("pc-h"), canvas: get("pc-canvas") };
  if (pc.d && pc.L && pc.V && pc.ctx) {
    const FAMOUS = [["GPT-2 small", 124439808], ["GPT-2 medium", 354823168], ["GPT-2 large", 774030080], ["GPT-2 XL", 1557611200]];
    let touched = false;
    const calc = () => gptTotal(+pc.d.value, +pc.L.value, +pc.V.value, +pc.ctx.value);
    const view = pc.canvas ? L.canvas(pc.canvas, (ctx, w, h, c) => {
      const r = calc();
      const parts = [["token embeddings", r.emb, c.c1], ["positions", r.pos, c.c5], ["attention (all layers)", r.attn * +pc.L.value, c.c4], ["feed-forward (all layers)", r.ffn * +pc.L.value, c.c3], ["LayerNorms", r.ln * +pc.L.value + r.finalLN, c.c2]];
      const x0 = 12, bw = w - 24, y0 = 16, bh = 34;
      let x = x0;
      parts.forEach(([, v, col]) => {
        const ww = (v / r.total) * bw;
        ctx.fillStyle = col; ctx.fillRect(x, y0, Math.max(0, ww - 1), bh);
        x += ww;
      });
      ctx.font = `12px ${c.font}`; ctx.textBaseline = "middle";
      const two = w < 520;
      parts.forEach(([name, v, col], i) => {
        const cx = two ? x0 + (i % 2) * (bw / 2) : x0 + (i % 3) * (bw / 3), cy = y0 + bh + 18 + Math.floor(i / (two ? 2 : 3)) * 20;
        ctx.fillStyle = col; ctx.fillRect(cx, cy - 5, 10, 10);
        ctx.fillStyle = c.ink2; ctx.textAlign = "left";
        const pct = (100 * v) / r.total;
        ctx.fillText(`${name}: ${pct < 0.1 ? "<0.1" : pct.toFixed(1)}%`, cx + 15, cy);
      });
    }) : null;
    function readout() {
      const r = calc(), d = +pc.d.value, heads = pc.h ? +pc.h.value : 12;
      set("pc-attn", num(r.attn)); set("pc-ffn", num(r.ffn)); set("pc-ln", num(r.ln)); set("pc-block", num(r.block));
      set("pc-emb", num(r.emb + r.pos)); set("pc-total", `${num(r.total)} (${short(r.total)})`);
      set("pc-dk", d % heads === 0 ? `${d} ÷ ${heads} = ${d / heads}` : `${d} ÷ ${heads} is not whole: pick another`);
      const best = FAMOUS.map(([n, v]) => [n, v, Math.abs(Math.log(r.total / v))]).sort((a, b) => a[2] - b[2])[0];
      set("pc-near", `${best[0]} (${short(best[1])})`);
      if (touched && r.total >= 123e6 && r.total <= 126e6) L.challenge(get("ch-pc"), true);
      if (view) view.redraw();
    }
    [pc.d, pc.L, pc.V, pc.ctx, pc.h].forEach((el) => el && el.addEventListener("input", () => { touched = true; readout(); }));
    [pc.V, pc.ctx, pc.h].forEach((el) => el && el.addEventListener("change", () => { touched = true; readout(); }));
    readout();
  }
})();
