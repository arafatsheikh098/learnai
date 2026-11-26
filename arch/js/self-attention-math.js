/* Lesson: Self-Attention, Number by Number — a live 4-token, d_model 4, d_k 2 example.
   Every matrix is computed in JS; the stepper highlights the row and column behind each cell.
   A second panel shows two heads, concat and W_O with a shape tracker. */
(function () {
  "use strict";

  /* PURE-START */
  const TOK = ["the", "cha", "is", "hot"];
  const DEF = {
    X: [[1, 0, 1, 0], [0, 2, 0, 1], [1, 1, 0, 0], [2, 1, 0, 1]],
    WQ: [[1, 0], [0, 1], [0.5, 0], [0, 0.5]],
    WK: [[0, 1], [1, 0], [0, 0.5], [0.5, 0]],
    WV: [[1, 0], [0, 1], [1, 1], [0, 0.5]],
    WQ2: [[0, 1], [0.5, 0], [1, 0], [0, 0]],
    WK2: [[1, 0], [0, 0], [0, 1], [0, 1]],
    WV2: [[0, 1], [1, 0], [0, 0], [0.5, 0.5]],
    WO: [[1, 0, 0, 0.5], [0, 1, 0.5, 0], [0.5, 0, 1, 0], [0, 0.5, 0, 1]],
  };
  const matmul = (A, B) => A.map((r) => B[0].map((_, j) => r.reduce((s, x, k) => s + x * B[k][j], 0)));
  const transpose = (A) => A[0].map((_, j) => A.map((r) => r[j]));
  const softmax = (r) => { const m = Math.max(...r), e = r.map((v) => Math.exp(v - m)), t = e.reduce((a, b) => a + b, 0); return e.map((v) => v / t); };
  function head(X, WQ, WK, WV, scale) {
    const Q = matmul(X, WQ), K = matmul(X, WK), V = matmul(X, WV);
    const S = matmul(Q, transpose(K));
    const div = scale ? Math.sqrt(WQ[0].length) : 1;
    const Sc = S.map((r) => r.map((v) => v / div));
    const A = Sc.map(softmax);
    return { Q, K, V, S, Sc, A, O: matmul(A, V), div };
  }
  function all(st) {
    const h1 = head(st.X, st.WQ, st.WK, st.WV, st.scale);
    const h2 = head(st.X, DEF.WQ2, DEF.WK2, DEF.WV2, st.scale);
    const cat = h1.O.map((r, i) => r.concat(h2.O[i]));
    return Object.assign({ X: st.X, WQ: st.WQ, WK: st.WK, WV: st.WV }, h1, { h2, cat, F: matmul(cat, DEF.WO) });
  }
  /* PURE-END */

  const L = window.LearnAI;
  if (!L) return;
  const get = (id) => document.getElementById(id);
  const grid = get("sa-grid");
  if (!grid) return;

  const clone = (M) => M.map((r) => r.slice());
  const f2 = (v) => { const s = (Math.abs(v) < 0.005 ? 0 : v).toFixed(2); return s.replace("-", "−"); };
  const fin = (v) => (Number.isInteger(v) ? String(v) : String(+v.toFixed(2))).replace("-", "−");
  const esc = (s) => String(s).replace(/[&<>]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[ch]);

  const S = { X: clone(DEF.X), WQ: clone(DEF.WQ), WK: clone(DEF.WK), WV: clone(DEF.WV), scale: true, step: 1, cell: 0, touched: false, timer: 0, mhRow: -1, mhTouched: false };
  let R = all(S);

  const DIMS = ["d1", "d2", "d3", "d4"], KD = ["k1", "k2"];
  const CARDS = [
    { key: "X", title: "X: input embeddings", rows: TOK, cols: DIMS, edit: true, step: 0 },
    { key: "WQ", title: "W<sub>Q</sub>", rows: DIMS, cols: KD, edit: true, step: 0 },
    { key: "WK", title: "W<sub>K</sub>", rows: DIMS, cols: KD, edit: true, step: 0 },
    { key: "WV", title: "W<sub>V</sub>", rows: DIMS, cols: KD, edit: true, step: 0 },
    { key: "Q", title: "Q = X·W<sub>Q</sub>", rows: TOK, cols: KD, step: 1 },
    { key: "K", title: "K = X·W<sub>K</sub>", rows: TOK, cols: KD, step: 2 },
    { key: "V", title: "V = X·W<sub>V</sub>", rows: TOK, cols: KD, step: 3 },
    { key: "S", title: "Scores = Q·K<sup>T</sup>", rows: TOK, cols: TOK, step: 4 },
    { key: "Sc", title: "Scaled ÷ √d<sub>k</sub>", rows: TOK, cols: TOK, step: 5 },
    { key: "A", title: "Weights = softmax(rows)", rows: TOK, cols: TOK, step: 6, heat: true },
    { key: "O", title: "Output = Weights·V", rows: TOK, cols: KD, step: 7 },
  ];
  const STEPS = [null,
    { key: "Q", shape: "Q = X · W<sub>Q</sub> &nbsp; [4×4] · [4×2] = [4×2]", what: "Each token's <b>query</b>: what it is looking for." },
    { key: "K", shape: "K = X · W<sub>K</sub> &nbsp; [4×4] · [4×2] = [4×2]", what: "Each token's <b>key</b>: what it offers to be matched against." },
    { key: "V", shape: "V = X · W<sub>V</sub> &nbsp; [4×4] · [4×2] = [4×2]", what: "Each token's <b>value</b>: what it hands over if chosen." },
    { key: "S", shape: "Scores = Q · K<sup>T</sup> &nbsp; [4×2] · [2×4] = [4×4]", what: "How well each query (row) matches each key (column)." },
    { key: "Sc", shape: "Scaled = Scores ÷ √d<sub>k</sub> &nbsp; [4×4] → [4×4]", what: "Shrink the scores so softmax doesn't get too extreme." },
    { key: "A", shape: "Weights = softmax(each row) &nbsp; [4×4] → [4×4]", what: "Turn each row into percentages that add up to 1." },
    { key: "O", shape: "Output = Weights · V &nbsp; [4×4] · [4×2] = [4×2]", what: "Each token's new vector: a weighted mix of the values." },
  ];
  const dimsOf = (k) => { const c = CARDS.find((x) => x.key === k); return [c.rows.length, c.cols.length]; };

  // ---------- build the matrix cards once ----------
  const cells = {};      // key -> 2D array of <td>
  const inputs = {};     // key -> 2D array of <input>
  CARDS.forEach((cd) => {
    const card = document.createElement("div");
    card.className = "mx"; card.dataset.key = cd.key;
    const [nr, nc] = [cd.rows.length, cd.cols.length];
    card.innerHTML = `<div class="mx-h"><span>${cd.title}</span><small>[${nr}×${nc}]</small></div>`;
    const wrap = document.createElement("div"); wrap.className = "mx-wrap";
    const t = document.createElement("table"); t.className = "m";
    const thead = document.createElement("tr");
    thead.innerHTML = "<th></th>" + cd.cols.map((c) => `<th>${esc(c)}</th>`).join("");
    t.append(thead);
    cells[cd.key] = []; if (cd.edit) inputs[cd.key] = [];
    cd.rows.forEach((rn, i) => {
      const tr = document.createElement("tr");
      const th = document.createElement("th"); th.textContent = rn; tr.append(th);
      cells[cd.key][i] = []; if (cd.edit) inputs[cd.key][i] = [];
      cd.cols.forEach((cn, j) => {
        const td = document.createElement("td");
        if (cd.edit) {
          const inp = document.createElement("input");
          inp.type = "number"; inp.step = "0.5"; inp.min = "-9"; inp.max = "9";
          inp.setAttribute("aria-label", `${cd.key} row ${rn}, column ${cn}`);
          inp.addEventListener("input", () => {
            const v = parseFloat(inp.value);
            if (!Number.isFinite(v)) return;
            S[cd.key][i][j] = L.clamp(v, -9, 9); S.touched = true; refresh();
          });
          td.append(inp); inputs[cd.key][i][j] = inp;
        } else {
          td.tabIndex = 0; td.setAttribute("role", "button");
          const go = () => { const st = cd.step; stopPlay(); S.step = st; S.cell = i * nc + j; S.touched = true; refresh(); };
          td.addEventListener("click", go);
          td.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
        }
        tr.append(td); cells[cd.key][i][j] = td;
      });
      t.append(tr);
    });
    wrap.append(t); card.append(wrap); grid.append(card);
  });
  function fillInputs() {
    Object.keys(inputs).forEach((k) => inputs[k].forEach((row, i) => row.forEach((inp, j) => { inp.value = S[k][i][j]; })));
  }

  // ---------- step chips ----------
  const chipsEl = get("sa-steps");
  const chipBtns = [];
  if (chipsEl) STEPS.forEach((st, s) => {
    if (!st) return;
    const b = document.createElement("button");
    b.type = "button"; b.className = "btn ghost sa-chip"; b.textContent = `${s}. ${st.key === "Sc" ? "÷√dₖ" : st.key === "A" ? "softmax" : st.key === "O" ? "×V" : st.key === "S" ? "QKᵀ" : st.key}`;
    b.addEventListener("click", () => { stopPlay(); S.step = s; S.cell = 0; S.touched = true; refresh(); });
    chipsEl.append(b); chipBtns[s] = b;
  });

  // ---------- explanation of the current cell ----------
  function calcHTML(s, i, j) {
    const t = (x) => `<span class="t-r">${f2(x)}</span>`, u = (x) => `<span class="t-c">${f2(x)}</span>`;
    const k = STEPS[s].key;
    if (k === "Q" || k === "K" || k === "V") {
      const W = R["W" + k], terms = R.X[i].map((x, m) => `${t(x)}×${u(W[m][j])}`).join(" + ");
      return `${k}[${TOK[i]}, ${KD[j]}] = row <b>${TOK[i]}</b> of X · column <b>${KD[j]}</b> of W<sub>${k}</sub> = ${terms} = <b>${f2(R[k][i][j])}</b>`;
    }
    if (k === "S") {
      const terms = R.Q[i].map((x, m) => `${t(x)}×${u(R.K[j][m])}`).join(" + ");
      return `Score[${TOK[i]} → ${TOK[j]}] = Q[<b>${TOK[i]}</b>] · K[<b>${TOK[j]}</b>] = ${terms} = <b>${f2(R.S[i][j])}</b>`;
    }
    if (k === "Sc") return S.scale
      ? `${t(R.S[i][j])} ÷ √2 = ${f2(R.S[i][j])} ÷ 1.414 = <b>${f2(R.Sc[i][j])}</b>`
      : `Scaling is switched off, so the score passes through unchanged: <b>${f2(R.Sc[i][j])}</b>`;
    if (k === "A") {
      const ex = R.Sc[i].map(Math.exp), tot = ex.reduce((a, b) => a + b, 0);
      return `Weight[${TOK[i]} → ${TOK[j]}] = e<sup>${f2(R.Sc[i][j])}</sup> ÷ (${R.Sc[i].map((v) => `e<sup>${f2(v)}</sup>`).join(" + ")}) = ${u(ex[j])} ÷ ${f2(tot)} = <b>${f2(R.A[i][j])}</b> &nbsp;(${Math.round(R.A[i][j] * 100)}% of ${TOK[i]}'s attention)`;
    }
    const terms = R.A[i].map((w, m) => `${t(w)}×${u(R.V[m][j])}`).join(" + ");
    return `Output[${TOK[i]}, ${KD[j]}] = weights of <b>${TOK[i]}</b> · column <b>${KD[j]}</b> of V = ${terms} = <b>${f2(R.O[i][j])}</b>`;
  }

  // ---------- paint ----------
  function paintCards() {
    const done = S.step >= STEPS.length;
    const cur = done ? null : STEPS[S.step];
    const [, ncur] = cur ? dimsOf(cur.key) : [0, 0];
    const ci = cur ? Math.floor(S.cell / ncur) : -1, cj = cur ? S.cell % ncur : -1;
    CARDS.forEach((cd) => {
      const card = grid.querySelector(`.mx[data-key="${cd.key}"]`);
      card.classList.toggle("active", !!cur && cur.key === cd.key);
      card.classList.toggle("future", !done && cd.step > S.step);
      const M = R[cd.key], nc = cd.cols.length;
      cells[cd.key].forEach((row, i) => row.forEach((td, j) => {
        td.classList.remove("hr", "hc", "hx");
        if (cd.edit) return;
        const idx = i * nc + j;
        const shown = done || cd.step < S.step || (cd.step === S.step && idx <= S.cell);
        td.textContent = shown ? f2(M[i][j]) : "·";
        td.style.background = shown && cd.heat ? `color-mix(in srgb, var(--accent) ${Math.round(M[i][j] * 70)}%, transparent)` : "";
      }));
    });
    if (!cur) return;
    const mark = (key, cls, test) => cells[key].forEach((row, i) => row.forEach((td, j) => { if (test(i, j)) td.classList.add(cls); }));
    const k = cur.key;
    if (k === "Q" || k === "K" || k === "V") { mark("X", "hr", (i) => i === ci); mark("W" + k, "hc", (i, j) => j === cj); }
    else if (k === "S") { mark("Q", "hr", (i) => i === ci); mark("K", "hc", (i) => i === cj); }
    else if (k === "Sc") mark("S", "hr", (i, j) => i === ci && j === cj);
    else if (k === "A") { mark("Sc", "hr", (i) => i === ci); mark("Sc", "hc", (i, j) => i === ci && j === cj); }
    else if (k === "O") { mark("A", "hr", (i) => i === ci); mark("V", "hc", (i, j) => j === cj); }
    mark(k, "hx", (i, j) => i === ci && j === cj);
  }

  const lineCanvas = get("sa-canvas");
  const lines = lineCanvas ? L.canvas(lineCanvas, (ctx, w, h, c) => {
    const done = S.step >= STEPS.length;
    const cur = done ? null : STEPS[S.step];
    const row = cur && (cur.key === "S" || cur.key === "Sc" || cur.key === "A" || cur.key === "O") ? Math.floor(S.cell / dimsOf(cur.key)[1]) : 3;
    const xs = TOK.map((_, i) => w * (i + 0.5) / TOK.length);
    const yTop = 52, yBot = h - 30;
    TOK.forEach((_, i) => TOK.forEach((__, j) => {
      const wt = R.A[i][j], focus = i === row;
      ctx.strokeStyle = focus ? c.accent : c.line;
      ctx.globalAlpha = focus ? 0.25 + 0.75 * Math.min(1, wt * 1.4) : 0.55;
      ctx.lineWidth = focus ? 1 + wt * 16 : 1 + wt * 5;
      ctx.beginPath(); ctx.moveTo(xs[i], yBot - 12); ctx.bezierCurveTo(xs[i], (yTop + yBot) / 2, xs[j], (yTop + yBot) / 2, xs[j], yTop + 12); ctx.stroke();
    }));
    ctx.globalAlpha = 1;
    ctx.font = `600 13px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    TOK.forEach((tk, i) => {
      ctx.fillStyle = c.ink2; ctx.fillText(tk, xs[i], yTop);
      ctx.fillStyle = i === row ? c.accent : c.ink; ctx.fillText(tk, xs[i], yBot);
      ctx.fillStyle = c.ink2; ctx.font = `600 11px ${c.mono}`;
      ctx.fillText(Math.round(R.A[row][i] * 100) + "%", xs[i], yTop - 19);
      ctx.font = `600 13px ${c.font}`;
    });
    ctx.fillStyle = c.muted; ctx.font = `11px ${c.font}`; ctx.textAlign = "left";
    ctx.fillText(`keys (looked at) · % = how much "${TOK[row]}" attends to each`, 8, 8);
    ctx.textBaseline = "bottom"; ctx.fillText("queries (looking)", 8, h - 2);
  }) : null;

  function refresh() {
    R = all(S);
    paintCards();
    const done = S.step >= STEPS.length;
    chipBtns.forEach((b, s) => { if (b) { const on = !done && s === S.step; b.classList.toggle("ghost", !on); b.setAttribute("aria-pressed", on ? "true" : "false"); } });
    const fEl = get("sa-formula"), cEl = get("sa-calc");
    if (done) {
      if (fEl) fEl.innerHTML = "Attention(Q, K, V) = softmax(QK<sup>T</sup> ÷ √d<sub>k</sub>) · V &nbsp; [4×4] in → [4×2] out";
      if (cEl) cEl.innerHTML = "All matrices computed. Click any number to see how it was made, or edit X and the weights.";
    } else {
      const st = STEPS[S.step], nc = dimsOf(st.key)[1];
      if (fEl) fEl.innerHTML = `<b>Step ${S.step} of 7.</b> ${st.shape}<br><span class="muted">${st.what}</span>`;
      if (cEl) cEl.innerHTML = calcHTML(S.step, Math.floor(S.cell / nc), S.cell % nc);
    }
    const set = (id, s) => { const el = get(id); if (el) el.textContent = s; };
    set("sa-hotcha", `${Math.round(R.A[3][1] * 100)}%`);
    set("sa-hotself", `${Math.round(R.A[3][3] * 100)}%`);
    set("sa-outhot", `[${f2(R.O[3][0])}, ${f2(R.O[3][1])}]`);
    const st = get("sa-hotcha-stat"); if (st) st.classList.toggle("good", R.A[3][1] > 0.6);
    if (S.touched && R.A[3][1] > 0.6) L.challenge(get("ch-sa"), true);
    if (lines) lines.redraw();
    paintMH();
  }

  function move(d) {
    if (S.step >= STEPS.length && d > 0) return;
    if (S.step >= STEPS.length) { S.step = 7; S.cell = dimsOf("O")[0] * dimsOf("O")[1] - 1; return; }
    const n = (k) => { const [a, b] = dimsOf(STEPS[k].key); return a * b; };
    S.cell += d;
    if (S.cell >= n(S.step)) { S.step++; S.cell = 0; }
    else if (S.cell < 0) { if (S.step > 1) { S.step--; S.cell = n(S.step) - 1; } else S.cell = 0; }
  }
  function stopPlay() { if (S.timer) clearInterval(S.timer); S.timer = 0; const b = get("sa-play"); if (b) b.textContent = "▶ Auto-play"; }
  const on = (id, fn) => { const el = get(id); if (el) el.addEventListener("click", fn); };
  on("sa-next", () => { stopPlay(); S.touched = true; move(1); refresh(); });
  on("sa-prev", () => { stopPlay(); S.touched = true; move(-1); refresh(); });
  on("sa-skip", () => { stopPlay(); S.touched = true; if (S.step < STEPS.length) { S.step++; S.cell = 0; } refresh(); });
  on("sa-all", () => { stopPlay(); S.touched = true; S.step = STEPS.length; refresh(); });
  on("sa-reset", () => {
    stopPlay();
    ["X", "WQ", "WK", "WV"].forEach((k) => { S[k] = clone(DEF[k]); });
    S.step = 1; S.cell = 0; fillInputs(); refresh();
  });
  on("sa-play", () => {
    if (S.timer) { stopPlay(); return; }
    S.touched = true;
    if (L.reducedMotion()) { if (S.step < STEPS.length) { S.step++; S.cell = 0; } refresh(); return; }
    if (S.step >= STEPS.length) { S.step = 1; S.cell = 0; }
    get("sa-play").textContent = "⏸ Pause";
    S.timer = setInterval(() => { move(1); refresh(); if (S.step >= STEPS.length) stopPlay(); }, 450);
  });
  const scaleBox = get("sa-scale");
  if (scaleBox) scaleBox.addEventListener("change", () => { S.scale = scaleBox.checked; S.touched = true; refresh(); });

  /* ---------- multi-head panel ---------- */
  const mhGrid = get("mh-grid");
  const MH = [
    { key: "h1A", title: "Head 1 weights", rows: TOK, cols: TOK, get: () => R.A, heat: true, shape: "[4×4]" },
    { key: "h1O", title: "Head 1 output", rows: TOK, cols: ["a1", "a2"], get: () => R.O, shape: "[4×2]" },
    { key: "h2A", title: "Head 2 weights", rows: TOK, cols: TOK, get: () => R.h2.A, heat: true, shape: "[4×4]" },
    { key: "h2O", title: "Head 2 output", rows: TOK, cols: ["b1", "b2"], get: () => R.h2.O, shape: "[4×2]" },
    { key: "cat", title: "Concat [head 1 | head 2]", rows: TOK, cols: ["a1", "a2", "b1", "b2"], get: () => R.cat, shape: "[4×4]" },
    { key: "WO", title: "W<sub>O</sub> (mixes the heads)", rows: ["a1", "a2", "b1", "b2"], cols: DIMS, get: () => DEF.WO, shape: "[4×4]" },
    { key: "F", title: "Final output = Concat·W<sub>O</sub>", rows: TOK, cols: DIMS, get: () => R.F, shape: "[4×4]" },
  ];
  const mhCells = {};
  if (mhGrid) MH.forEach((cd) => {
    const card = document.createElement("div"); card.className = "mx"; card.dataset.key = cd.key;
    card.innerHTML = `<div class="mx-h"><span>${cd.title}</span><small>${cd.shape}</small></div>`;
    const wrap = document.createElement("div"); wrap.className = "mx-wrap";
    const t = document.createElement("table"); t.className = "m";
    t.innerHTML = "<tr><th></th>" + cd.cols.map((c) => `<th>${c}</th>`).join("") + "</tr>";
    mhCells[cd.key] = cd.rows.map((rn) => {
      const tr = document.createElement("tr"); tr.innerHTML = `<th>${rn}</th>`;
      const tds = cd.cols.map(() => { const td = document.createElement("td"); tr.append(td); return td; });
      t.append(tr); return tds;
    });
    wrap.append(t); card.append(wrap); mhGrid.append(card);
  });
  const mhTok = get("mh-tokens");
  if (mhTok) TOK.forEach((tk, i) => {
    const b = document.createElement("button"); b.type = "button"; b.className = "btn ghost"; b.textContent = tk; b.dataset.i = i;
    b.addEventListener("click", () => { S.mhRow = i; S.mhTouched = true; paintMH(); });
    mhTok.append(b);
  });
  function paintMH() {
    if (!mhGrid) return;
    MH.forEach((cd) => {
      const M = cd.get();
      mhCells[cd.key].forEach((row, i) => row.forEach((td, j) => {
        td.textContent = f2(M[i][j]);
        td.style.background = cd.heat ? `color-mix(in srgb, var(--accent) ${Math.round(M[i][j] * 70)}%, transparent)` : "";
        td.classList.toggle("hr", cd.key !== "WO" && i === S.mhRow);
      }));
    });
    if (mhTok) L.$$("button", mhTok).forEach((b) => { const on = +b.dataset.i === S.mhRow; b.classList.toggle("ghost", !on); b.setAttribute("aria-pressed", on ? "true" : "false"); });
    const fav = (A, i) => TOK[A[i].indexOf(Math.max(...A[i]))];
    const set = (id, s) => { const el = get(id); if (el) el.textContent = s; };
    if (S.mhRow >= 0) {
      const a = fav(R.A, S.mhRow), b = fav(R.h2.A, S.mhRow);
      set("mh-word", TOK[S.mhRow]); set("mh-f1", `${a} (${Math.round(Math.max(...R.A[S.mhRow]) * 100)}%)`); set("mh-f2", `${b} (${Math.round(Math.max(...R.h2.A[S.mhRow]) * 100)}%)`);
      set("mh-agree", a === b ? "same favourite" : "they disagree!");
      const st = get("mh-agree-stat"); if (st) st.classList.toggle("good", a !== b);
      if (S.mhTouched && a !== b) L.challenge(get("ch-mh"), true);
    } else { set("mh-word", "–"); set("mh-f1", "–"); set("mh-f2", "–"); set("mh-agree", "pick a token"); }
  }

  fillInputs();
  refresh();
})();
