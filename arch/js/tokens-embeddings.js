/* Lesson: Tokens & Embeddings — a real BPE tokenizer trained in the browser on small
   embedded corpora (English / Bangla / mixed), plus an illustrative 2D embedding map
   with vector arithmetic. */
(function () {
  "use strict";

  /* PURE-START (no DOM below until PURE-END; tested in Node) */
  // Small hand-written corpora. Lower-case English, simple Bangla (Unicode, no special fonts).
  const EN_TEXT = [
    "the tea stall near the station opens early in the morning",
    "every morning my father drinks hot tea at the tea stall",
    "the rain in chattogram is heavy in the monsoon",
    "when the rain starts the rickshaw puller covers his seat",
    "the rickshaw is slow in the rain but it is cheap",
    "we play cricket in the field after school",
    "the cricket match was close and the crowd was loud",
    "my mother makes khichuri when the rain will not stop",
    "hot tea and rain are the best friends in chattogram",
    "the boat on the river carries fish to the market",
    "the market in chattogram is busy in the evening",
    "the bus to dhaka leaves from the station at night",
    "the station is crowded when the rain stops",
    "students wait for the bus near the tea stall",
    "the tea seller pours tea from a great height",
    "a cup of tea costs ten taka at the stall",
    "the hills of chattogram turn green in the rain",
    "my brother hits the ball hard in the cricket match",
    "the rickshaw puller drinks tea before the evening rain",
    "people in chattogram love tea cricket and fish",
    "the river is high after the rain this week",
    "the teacher talks about the monsoon in the morning",
    "the tea is sweet and the rain is cool",
    "the children shout when the cricket ball flies",
  ];
  const BN_TEXT = [
    "চট্টগ্রামে আজ খুব বৃষ্টি হচ্ছে",
    "আমি রোজ সকালে গরম চা খাই",
    "চায়ের দোকানে অনেক মানুষ বসে আছে",
    "রিকশাওয়ালা বৃষ্টিতে ভিজে গেছে",
    "আমরা বিকেলে মাঠে ক্রিকেট খেলি",
    "মা বৃষ্টির দিনে খিচুড়ি রান্না করেন",
    "বৃষ্টির দিনে খিচুড়ি খেতে ভালো লাগে",
    "কর্ণফুলী নদীতে অনেক নৌকা চলে",
    "আমার বাবা একটি চায়ের দোকান চালান",
    "চায়ের দোকানে গরম চা আর বিস্কুট পাওয়া যায়",
    "বাসে করে আমরা ঢাকা যাব",
    "ছেলেরা মাঠে ক্রিকেট খেলছে",
    "বর্ষায় চট্টগ্রামের পাহাড় সবুজ হয়ে যায়",
    "দোকানদার বলল চা গরম আছে",
    "রিকশায় চড়ে আমি স্কুলে যাই",
    "চট্টগ্রামের মানুষ চা খেতে ভালোবাসে",
    "বৃষ্টি থামলে আমরা মাঠে যাব",
    "নদীতে নৌকা করে মাছ আসে",
    "সকালে চায়ের দোকানে খুব ভিড় হয়",
    "চট্টগ্রামের বাজারে অনেক মাছ পাওয়া যায়",
    "আজ বিকেলে ক্রিকেট খেলা হবে",
    "গরম চা আর বৃষ্টি খুব ভালো লাগে",
  ];
  // "Mixed" is like real web data: about three times more English than Bangla.
  const CORPORA = {
    en: { name: "English text", lines: EN_TEXT },
    bn: { name: "Bangla text", lines: BN_TEXT },
    mix: { name: "Mixed: mostly English, some Bangla", lines: EN_TEXT.concat(EN_TEXT, EN_TEXT, BN_TEXT) },
  };
  const MARK = "▁"; // marks "this piece starts a new word" (SentencePiece style)
  const PUNCT = /[.,!?;:"'()।]/g;

  function words(text) {
    return text.toLowerCase().replace(PUNCT, " ").split(/\s+/).filter(Boolean);
  }
  function chars(word) { return [MARK].concat(Array.from(word)); }

  /** Train byte-pair encoding: repeatedly merge the most frequent neighbouring pair. */
  function trainBPE(lines, maxMerges) {
    const counts = new Map();
    lines.forEach((ln) => words(ln).forEach((w) => counts.set(w, (counts.get(w) || 0) + 1)));
    let vocab = Array.from(counts, ([w, n]) => ({ sym: chars(w), n }));
    const base = new Set();
    vocab.forEach((v) => v.sym.forEach((s) => base.add(s)));
    const merges = [];
    for (let m = 0; m < maxMerges; m++) {
      const pairs = new Map();
      vocab.forEach(({ sym, n }) => {
        for (let i = 0; i < sym.length - 1; i++) {
          const k = sym[i] + "\u0000" + sym[i + 1];
          pairs.set(k, (pairs.get(k) || 0) + n);
        }
      });
      let best = null, bestN = 1;
      pairs.forEach((n, k) => { if (n > bestN || (n === bestN && best !== null && k < best)) { best = k; bestN = n; } });
      if (best === null || bestN < 2) break;          // nothing repeats any more
      const [a, b] = best.split("\u0000");
      merges.push({ a, b, ab: a + b, n: bestN });
      vocab = vocab.map(({ sym, n }) => ({ sym: mergeOnce(sym, a, b), n }));
    }
    return { base: Array.from(base).sort(), merges };
  }
  function mergeOnce(sym, a, b) {
    const out = [];
    for (let i = 0; i < sym.length; i++) {
      if (i < sym.length - 1 && sym[i] === a && sym[i + 1] === b) { out.push(a + b); i++; }
      else out.push(sym[i]);
    }
    return out;
  }
  /** Tokenise text using the first k merges, applied in the order they were learned. */
  function tokenize(text, model, k) {
    const out = [];
    words(text).forEach((w) => {
      let sym = chars(w);
      for (let m = 0; m < k && m < model.merges.length && sym.length > 1; m++) sym = mergeOnce(sym, model.merges[m].a, model.merges[m].b);
      out.push(...sym);
    });
    return out;
  }
  const utf8Bytes = (s) => { let n = 0; for (const ch of s) { const c = ch.codePointAt(0); n += c < 0x80 ? 1 : c < 0x800 ? 2 : c < 0x10000 ? 3 : 4; } return n; };

  // ---------- illustrative 2D embedding map (hand-placed, NOT from a trained model) ----------
  const EMB = [
    // people: "female" points up, "royal" points right, "child" points down-left
    ["man", -8, 1], ["woman", -8.1, 4.4], ["king", -5, 2.1], ["queen", -5.2, 5.3],
    ["boy", -9, -1.6], ["girl", -9.1, 2.0], ["prince", -6, -0.4], ["princess", -6.1, 2.9],
    // countries and capitals: "capital" points down-right
    ["Bangladesh", 2.4, 8.1], ["India", 5.5, 9.1], ["Nepal", 8.1, 8.4], ["Japan", 9.2, 5.8],
    ["Dhaka", 3.0, 4.8], ["Delhi", 6.1, 5.7], ["Kathmandu", 8.5, 5.0], ["Tokyo", 9.6, 2.7],
    // food and drink
    ["cha", -7, -6.2], ["coffee", -5.2, -7.4], ["biryani", -2.2, -5.2], ["khichuri", -3.2, -7.0],
    ["mango", -8.2, -8.6], ["jackfruit", -6.6, -9.4], ["rice", -1.6, -7.6],
    // weather
    ["rain", 0.6, -1.0], ["monsoon", -0.6, 0.4], ["umbrella", 1.8, -2.6], ["flood", -1.2, -2.4],
    // getting around
    ["rickshaw", -1.4, 5.6], ["bus", 0.4, 4.0], ["boat", -2.4, 3.0], ["train", 1.2, 6.6],
    // sport
    ["cricket", 4.2, -4.2], ["football", 7.0, -5.0], ["bat", 3.4, -7.0], ["ball", 6.0, -8.0], ["stadium", 8.6, -2.6],
  ];
  function analogy(A, B, C) {
    const v = (w) => EMB.find((e) => e[0] === w);
    const a = v(A), b = v(B), cc = v(C);
    if (!a || !b || !cc) return null;
    const x = a[1] - b[1] + cc[1], y = a[2] - b[2] + cc[2];
    const ranked = EMB.filter((e) => e[0] !== A && e[0] !== B && e[0] !== C)
      .map((e) => ({ w: e[0], d: Math.hypot(e[1] - x, e[2] - y) })).sort((p, q) => p.d - q.d);
    return { x, y, best: ranked[0], ranked };
  }
  /* PURE-END */

  const L = window.LearnAI;
  if (!L) return;
  const get = (id) => document.getElementById(id);

  function rgbOf(col) {
    col = (col || "").trim();
    let m = /^#([0-9a-f]{3,8})$/i.exec(col);
    if (m) {
      let s = m[1];
      if (s.length < 6) s = s.split("").map((ch) => ch + ch).join("");
      const n = parseInt(s.slice(0, 6), 16);
      return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
    }
    m = /rgba?\(([^)]+)\)/i.exec(col);
    if (m) { const p = m[1].split(/[\s,/]+/).map(Number); return [p[0], p[1], p[2]]; }
    return null;
  }
  function fade(col, a) { const p = rgbOf(col); return p ? `rgba(${p[0]},${p[1]},${p[2]},${a})` : col; }

  /* ===================== Viz 1: BPE tokenizer ===================== */
  const MAX_MERGES = 120;
  const MODELS = {};
  Object.keys(CORPORA).forEach((k) => { MODELS[k] = trainBPE(CORPORA[k].lines, MAX_MERGES); });

  const ui = {
    corpus: get("bpe-corpus"), slider: get("bpe-k"), one: get("bpe-one"), ten: get("bpe-ten"), undo: get("bpe-undo"), reset: get("bpe-reset"),
    en: get("bpe-en"), bn: get("bpe-bn"), enChips: get("bpe-en-chips"), bnChips: get("bpe-bn-chips"),
    newest: get("bpe-newest"), lookup: get("bpe-lookup"), chal: get("ch-bpe"), canvas: get("bpe-canvas"),
  };
  const S = { corpus: "en", k: 0, picked: null, touched: false };
  const model = () => MODELS[S.corpus];
  const vocabList = () => model().base.concat(model().merges.slice(0, S.k).map((m) => m.ab));

  function chipHTML(tokens, lastAB, known) {
    const frag = document.createDocumentFragment();
    tokens.forEach((t, i) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "tok c" + ((i % 5) + 1) + (t === lastAB ? " fresh" : "") + (known.has(t) ? "" : " unseen") + (S.picked === t ? " picked" : "");
      b.title = known.has(t) ? `Token "${t}" (click to look it up)` : `"${t}" was never seen in training`;
      if (t.startsWith(MARK)) { const m = document.createElement("span"); m.className = "mk"; m.textContent = MARK; b.append(m, t.slice(1)); }
      else b.textContent = t;
      b.addEventListener("click", () => { S.picked = t; S.touched = true; update(); });
      frag.append(b);
    });
    return frag;
  }

  let curveCache = { key: "", en: [], bn: [] };
  function curves() {
    const key = S.corpus + "|" + (ui.en ? ui.en.value : "") + "|" + (ui.bn ? ui.bn.value : "");
    if (curveCache.key !== key) {
      const m = model(), n = m.merges.length;
      const en = [], bn = [];
      for (let k = 0; k <= n; k++) { en.push(tokenize(ui.en ? ui.en.value : "", m, k).length); bn.push(tokenize(ui.bn ? ui.bn.value : "", m, k).length); }
      curveCache = { key, en, bn };
    }
    return curveCache;
  }

  const chart = ui.canvas ? L.canvas(ui.canvas, (ctx, w, h, c) => {
    const cv = curves(), n = cv.en.length - 1;
    const ymax = Math.max(4, ...cv.en, ...cv.bn);
    const ax = L.axes(ctx, w, h, c, { x: [0, Math.max(1, n)], y: [0, Math.ceil(ymax / 10) * 10], xLabel: "merges learned", yLabel: "tokens", pad: { l: 44, r: 14, t: 26, b: 38 }, ticks: 4, fmtX: (v) => Math.round(v), fmtY: (v) => Math.round(v) });
    [["en", c.c1, "English sentence"], ["bn", c.c2, "Bangla sentence"]].forEach(([k, col], li) => {
      ctx.strokeStyle = col; ctx.lineWidth = 2.5; ctx.beginPath();
      cv[k].forEach((v, i) => { const X = ax.sx(i), Y = ax.sy(v); if (i) ctx.lineTo(X, Y); else ctx.moveTo(X, Y); });
      ctx.stroke();
      const v = cv[k][Math.min(S.k, n)];
      ctx.fillStyle = col; ctx.beginPath(); ctx.arc(ax.sx(Math.min(S.k, n)), ax.sy(v), 5, 0, Math.PI * 2); ctx.fill();
      ctx.font = `600 12px ${c.font}`; ctx.textAlign = "left"; ctx.textBaseline = "middle";
      const lx = 50 + li * 150;
      ctx.fillRect(lx, 11, 14, 3); ctx.fillStyle = c.ink2; ctx.fillText(`${li ? "Bangla" : "English"} (${v})`, lx + 18, 13);
    });
    ctx.strokeStyle = c.muted; ctx.setLineDash([4, 4]); ctx.lineWidth = 1;
    const X = ax.sx(Math.min(S.k, n)); ctx.beginPath(); ctx.moveTo(X, 24); ctx.lineTo(X, h - 38); ctx.stroke(); ctx.setLineDash([]);
  }) : null;

  function lookupRow(id) {
    const r = L.rng(1000 + id);
    return Array.from({ length: 8 }, () => +(r.normal() * 0.5).toFixed(2));
  }

  function update() {
    if (!ui.enChips) return;
    const m = model();
    S.k = Math.min(S.k, m.merges.length);
    if (ui.slider) { ui.slider.max = m.merges.length; ui.slider.value = S.k; L.syncRange(ui.slider); }
    const vocab = vocabList(), known = new Set(vocab);
    const last = S.k ? m.merges[S.k - 1] : null;
    const enT = tokenize(ui.en.value, m, S.k), bnT = tokenize(ui.bn.value, m, S.k);
    ui.enChips.replaceChildren(chipHTML(enT, last && last.ab, known));
    ui.bnChips.replaceChildren(chipHTML(bnT, last && last.ab, known));
    const set = (id, s) => { const el = get(id); if (el) el.textContent = s; };
    const enC = words(ui.en.value).join(" ").length, bnC = Array.from(words(ui.bn.value).join(" ")).length;
    set("bpe-merges", `${S.k} / ${m.merges.length}`);
    set("bpe-vocab", String(vocab.length));
    set("bpe-last", last ? `${last.a} + ${last.b} → ${last.ab}  (${last.n}×)` : "none yet");
    set("bpe-en-n", `${enT.length} tokens · ${enC} chars · ${utf8Bytes(ui.en.value)} bytes`);
    set("bpe-bn-n", `${bnT.length} tokens · ${bnC} chars · ${utf8Bytes(ui.bn.value)} bytes`);
    const ratio = enT.length ? bnT.length / enT.length : 0;
    set("bpe-ratio", enT.length && bnT.length ? `${ratio.toFixed(2)}×` : "–");
    const rs = get("bpe-ratio-stat");
    if (rs) { rs.classList.toggle("bad", ratio > 1.15); rs.classList.toggle("good", ratio > 0 && ratio <= 1); }
    if (ui.newest) {
      const recent = m.merges.slice(Math.max(0, S.k - 14), S.k).reverse();
      ui.newest.textContent = recent.length ? recent.map((x) => x.ab).join("   ") : "(only single characters so far: press Merge)";
    }
    if (ui.lookup) {
      if (S.picked && known.has(S.picked)) {
        const id = vocab.indexOf(S.picked);
        ui.lookup.innerHTML = "";
        const row = lookupRow(id);
        ui.lookup.append(
          document.createTextNode("Token "), Object.assign(document.createElement("b"), { textContent: `"${S.picked}"` }),
          document.createTextNode(` → ID ${id} → row ${id} of the embedding table E [${vocab.length} × 8] → `),
          Object.assign(document.createElement("code"), { textContent: "[" + row.map((v) => v.toFixed(2).replace("-", "−")).join(", ") + "]" }),
          document.createTextNode(" (random starting numbers; training would tune them)"));
      } else ui.lookup.textContent = S.picked ? `"${S.picked}" is not in this vocabulary, so it has no ID. (Real byte-level tokenizers fall back to raw bytes.)` : "Click any token chip to look up its ID and its row in the embedding table.";
    }
    // challenge: make Bangla no longer cost more tokens than English (needs real merges, not the starting state)
    if (S.touched && S.k >= 15 && words(ui.en.value).length >= 3 && words(ui.bn.value).length >= 3 && bnT.length <= enT.length) L.challenge(ui.chal, true);
    if (chart) chart.redraw();
  }

  function setK(k) { S.k = L.clamp(k, 0, model().merges.length); S.touched = true; update(); }
  if (ui.enChips) {
    if (ui.one) ui.one.addEventListener("click", () => setK(S.k + 1));
    if (ui.ten) ui.ten.addEventListener("click", () => setK(S.k + 10));
    if (ui.undo) ui.undo.addEventListener("click", () => setK(S.k - 1));
    if (ui.reset) ui.reset.addEventListener("click", () => { S.picked = null; setK(0); });
    if (ui.slider) ui.slider.addEventListener("input", () => setK(+ui.slider.value));
    if (ui.corpus) ui.corpus.addEventListener("change", () => { S.corpus = ui.corpus.value in MODELS ? ui.corpus.value : "en"; S.touched = true; update(); });
    [ui.en, ui.bn].forEach((el) => el && el.addEventListener("input", update));
    update();
  }

  /* ===================== Viz 2: embedding map ===================== */
  const emb = {
    canvas: get("emb-canvas"), a: get("emb-a"), b: get("emb-b"), c: get("emb-c"), presets: get("emb-presets"), chal: get("ch-emb"),
  };
  const E = { picked: "rain", touched: false };
  if (emb.canvas && emb.a && emb.b && emb.c) {
    const names = EMB.map((e) => e[0]);
    [emb.a, emb.b, emb.c].forEach((sel) => names.forEach((n) => sel.append(new Option(n, n))));
    emb.a.value = "king"; emb.b.value = "man"; emb.c.value = "woman";
    let geom = null;
    const map = L.canvas(emb.canvas, (ctx, w, h, c) => {
      const pad = 26, span = 21;
      const s = Math.min((w - pad * 2) / span, (h - pad * 2) / span);
      const ox = w / 2, oy = h / 2;
      const X = (x) => ox + (x - 0.2) * s, Y = (y) => oy - (y + 0.2) * s;
      geom = { X, Y, s };
      // faint grid
      ctx.strokeStyle = c.line; ctx.lineWidth = 1;
      for (let g = -10; g <= 10; g += 5) { ctx.beginPath(); ctx.moveTo(X(g), Y(-10.5)); ctx.lineTo(X(g), Y(10.5)); ctx.stroke(); ctx.beginPath(); ctx.moveTo(X(-10.5), Y(g)); ctx.lineTo(X(10.5), Y(g)); ctx.stroke(); }
      const res = analogy(emb.a.value, emb.b.value, emb.c.value);
      const P = (w) => EMB.find((e) => e[0] === w);
      // neighbours of the picked word
      if (E.picked) {
        const p = P(E.picked);
        const nn = EMB.filter((e) => e !== p).map((e) => [e, Math.hypot(e[1] - p[1], e[2] - p[2])]).sort((a, b) => a[1] - b[1]).slice(0, 3);
        ctx.strokeStyle = fade(c.c3, 0.7); ctx.lineWidth = 2; ctx.setLineDash([3, 4]);
        nn.forEach(([e]) => { ctx.beginPath(); ctx.moveTo(X(p[1]), Y(p[2])); ctx.lineTo(X(e[1]), Y(e[2])); ctx.stroke(); });
        ctx.setLineDash([]);
      }
      // analogy arrows
      if (res) {
        const a = P(emb.a.value), b = P(emb.b.value), cc = P(emb.c.value);
        const arrow = (x0, y0, x1, y1, col, dash) => {
          ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 2.5; ctx.setLineDash(dash ? [6, 5] : []);
          ctx.beginPath(); ctx.moveTo(X(x0), Y(y0)); ctx.lineTo(X(x1), Y(y1)); ctx.stroke(); ctx.setLineDash([]);
          const ang = Math.atan2(Y(y1) - Y(y0), X(x1) - X(x0));
          ctx.beginPath(); ctx.moveTo(X(x1), Y(y1));
          ctx.lineTo(X(x1) - 10 * Math.cos(ang - 0.4), Y(y1) - 10 * Math.sin(ang - 0.4));
          ctx.lineTo(X(x1) - 10 * Math.cos(ang + 0.4), Y(y1) - 10 * Math.sin(ang + 0.4)); ctx.fill();
        };
        arrow(b[1], b[2], a[1], a[2], c.c4, false);
        arrow(cc[1], cc[2], res.x, res.y, c.c4, true);
        // result star
        ctx.fillStyle = c.c5; ctx.beginPath();
        for (let i = 0; i < 10; i++) { const r = i % 2 ? 4 : 10, t = -Math.PI / 2 + (i * Math.PI) / 5; ctx.lineTo(X(res.x) + r * Math.cos(t), Y(res.y) + r * Math.sin(t)); }
        ctx.closePath(); ctx.fill();
        const bw = P(res.best.w);
        ctx.strokeStyle = c.c5; ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(X(bw[1]), Y(bw[2]), 13, 0, Math.PI * 2); ctx.stroke();
      }
      // words
      const small = w < 520;
      EMB.forEach(([word, x, y]) => {
        const inEq = res && (word === emb.a.value || word === emb.b.value || word === emb.c.value);
        const isP = word === E.picked;
        ctx.fillStyle = inEq ? c.c4 : isP ? c.c3 : c.accent;
        ctx.beginPath(); ctx.arc(X(x), Y(y), isP || inEq ? 5.5 : 4, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = inEq || isP ? c.ink : c.ink2;
        ctx.font = `${inEq || isP ? 700 : 500} ${small ? 10.5 : 12}px ${c.font}`;
        ctx.textBaseline = "middle";
        const flip = X(x) + 7 + ctx.measureText(word).width > w - 4;   // keep labels inside the canvas
        ctx.textAlign = flip ? "right" : "left";
        ctx.fillText(word, flip ? X(x) - 7 : X(x) + 7, Y(y));
      });
    });
    function readout() {
      const res = analogy(emb.a.value, emb.b.value, emb.c.value);
      const set = (id, s) => { const el = get(id); if (el) el.textContent = s; };
      if (res) {
        set("emb-eq", `${emb.a.value} − ${emb.b.value} + ${emb.c.value} = [${res.x.toFixed(1)}, ${res.y.toFixed(1)}]`);
        set("emb-ans", `${res.best.w} (distance ${res.best.d.toFixed(2)})`);
        set("emb-next", res.ranked[1] ? `${res.ranked[1].w} (${res.ranked[1].d.toFixed(2)})` : "–");
        const presetsUsed = [["king", "man", "woman"], ["Dhaka", "Bangladesh", "India"], ["Tokyo", "Japan", "Nepal"]].some((t) => t[0] === emb.a.value && t[1] === emb.b.value && t[2] === emb.c.value);
        if (E.touched && !presetsUsed && res.best.w === "girl") L.challenge(emb.chal, true);
      }
      const p = EMB.find((e) => e[0] === E.picked);
      if (p) {
        const nn = EMB.filter((e) => e !== p).map((e) => [e[0], Math.hypot(e[1] - p[1], e[2] - p[2])]).sort((a, b) => a[1] - b[1]).slice(0, 3);
        set("emb-pick", `${p[0]} = [${p[1]}, ${p[2]}]`.replace(/-/g, "−"));
        set("emb-nn", nn.map((x) => x[0]).join(", "));
      }
      map.redraw();
    }
    [emb.a, emb.b, emb.c].forEach((sel) => sel.addEventListener("change", () => { E.touched = true; readout(); }));
    if (emb.presets) emb.presets.addEventListener("click", (e) => {
      const b = e.target.closest("button[data-eq]");
      if (!b) return;
      const [A, B, C] = b.dataset.eq.split(",");
      emb.a.value = A; emb.b.value = B; emb.c.value = C; E.touched = true; readout();
    });
    L.pointer(emb.canvas, {
      down(p) {
        if (!geom) return;
        let best = null, bd = 22;
        EMB.forEach((e) => { const d = Math.hypot(geom.X(e[1]) - p.x, geom.Y(e[2]) - p.y); if (d < bd) { bd = d; best = e[0]; } });
        if (best) { E.picked = best; E.touched = true; readout(); }
      },
    });
    readout();
  }
})();
