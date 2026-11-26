/* Lesson: Neurons as Building Blocks — draw a curve with ReLU "hinges".
   Model: f(x) = b + Σ v_j · ReLU(x − c_j)   (one hidden layer, input weight fixed at +1).
   We store it as the curve's height at each bend (plus the right end): that is exactly the same
   function, easy to drag, and makes the least-squares fit of the output weights exact. */
(function () {
  "use strict";
  const L = window.LearnAI;
  const mainEl = document.getElementById("ua-canvas");
  if (!L || !mainEl) return;
  const errEl = document.getElementById("ua-err-canvas");
  const deepEl = document.getElementById("ua-deep-canvas");
  const get = (id) => document.getElementById(id);

  const PRESETS = {
    river: {
      x: [0, 24], y: [0, 6], unit: " m", digits: 2, xLabel: "hour of the day", yLabel: "water level (m)",
      f: (t) => 2.4 + 1.5 * Math.cos((2 * Math.PI * (t - 4.5)) / 12.42) + 0.35 * Math.cos((2 * Math.PI * (t - 9)) / 24) + 0.45 * Math.exp(-(((t - 16.5) / 1.1) ** 2)),
    },
    sine: { x: [0, 2 * Math.PI], y: [-1.5, 1.5], unit: "", digits: 3, xLabel: "x", yLabel: "sin(x)", f: Math.sin },
    tea: {
      x: [6, 22], y: [0, 80], unit: " cups", digits: 1, xLabel: "hour of the day", yLabel: "cups sold per hour",
      f: (t) => 8 + 38 * Math.exp(-(((t - 8) / 1.1) ** 2)) + 14 * Math.exp(-(((t - 13.2) / 1) ** 2)) + 50 * Math.exp(-(((t - 18.5) / 1.4) ** 2)),
    },
    step: { x: [0, 24], y: [-0.5, 1.5], unit: "", digits: 3, xLabel: "hour of the day", yLabel: "power (1 = on)", f: (t) => (t >= 14 && t < 17 ? 0 : 1) },
  };
  const MAX_N = 24, NS = 241;
  const CH = { preset: "river", maxN: 6, err: 0.15 };

  const ui = {
    preset: get("ua-preset"), add: get("ua-add"), remove: get("ua-remove"), fit: get("ua-fit"), keep: get("ua-keep"), reset: get("ua-reset"),
    n: get("ua-n"), err: get("ua-err"), best: get("ua-best"), even: get("ua-even"), params: get("ua-params"), chal: get("ch-ua"),
    depth: get("ua-depth"),
  };

  const S = { key: "river", P: PRESETS.river, neurons: [], endY: 2.5, nextId: 1, sel: -1, hover: -1, drag: null, xs: null, ys: null, evenErr: [] };

  // ---------------- maths ----------------
  function samples(P) {
    const xs = new Float64Array(NS), ys = new Float64Array(NS);
    for (let i = 0; i < NS; i++) { xs[i] = P.x[0] + ((P.x[1] - P.x[0]) * i) / (NS - 1); ys[i] = P.f(xs[i]); }
    return { xs, ys };
  }
  // knots: sorted bend positions + the right end. Value list in the same order.
  function knotsOf(neurons, endY, x1) {
    const sorted = neurons.slice().sort((a, b) => a.x - b.x);
    return { K: sorted.map((n) => n.x).concat([x1]), Y: sorted.map((n) => n.y).concat([endY]), order: sorted };
  }
  // hat-basis weights of x on knots K: f is flat left of the first bend, straight between bends
  function hat(K, x) {
    const m = K.length;
    if (m === 1 || x <= K[0]) return [0, 1, 0, 0];
    let k = 0;
    while (k < m - 2 && x >= K[k + 1]) k++;
    const span = K[k + 1] - K[k];
    const t = span > 0 ? L.clamp((x - K[k]) / span, 0, 1) : 1;
    return [k, 1 - t, k + 1, t];
  }
  function evalK(K, Y, x) { const [i, a, j, b] = hat(K, x); return Y[i] * a + (b ? Y[j] * b : 0); }
  function rmse(K, Y, xs, ys) {
    let se = 0;
    for (let s = 0; s < xs.length; s++) { const d = evalK(K, Y, xs[s]) - ys[s]; se += d * d; }
    return Math.sqrt(se / xs.length);
  }
  // exact least squares for the knot values (= the output weights and bias)
  function lsq(K, xs, ys) {
    const m = K.length;
    const A = Array.from({ length: m }, () => new Float64Array(m)), r = new Float64Array(m);
    for (let s = 0; s < xs.length; s++) {
      const [i, a, j, b] = hat(K, xs[s]);
      A[i][i] += a * a; r[i] += a * ys[s];
      if (b) { A[j][j] += b * b; A[i][j] += a * b; A[j][i] += a * b; r[j] += b * ys[s]; }
    }
    for (let i = 0; i < m; i++) A[i][i] += 1e-9;      // two bends with no samples between them
    for (let i = 0; i < m; i++) {
      let p = i;
      for (let q = i + 1; q < m; q++) if (Math.abs(A[q][i]) > Math.abs(A[p][i])) p = q;
      [A[i], A[p]] = [A[p], A[i]]; [r[i], r[p]] = [r[p], r[i]];
      for (let q = i + 1; q < m; q++) {
        const f = A[q][i] / A[i][i];
        if (!f) continue;
        for (let c = i; c < m; c++) A[q][c] -= f * A[i][c];
        r[q] -= f * r[i];
      }
    }
    const y = new Float64Array(m);
    for (let i = m - 1; i >= 0; i--) { let v = r[i]; for (let c = i + 1; c < m; c++) v -= A[i][c] * y[c]; y[i] = v / A[i][i]; }
    return y;
  }
  const evenBends = (x0, x1, n) => Array.from({ length: n }, (_, i) => x0 + ((x1 - x0) * i) / n);
  function bestErr(bends, x1, xs, ys) {
    const K = bends.slice().sort((a, b) => a - b).concat([x1]);
    return rmse(K, lsq(K, xs, ys), xs, ys);
  }
  // each neuron's output weight v_j (slope change at its bend) and the bias b
  function weightsOf(K, Y) {
    const n = K.length - 1, v = [];
    let prev = 0;
    for (let j = 0; j < n; j++) { const s = (Y[j + 1] - Y[j]) / Math.max(1e-9, K[j + 1] - K[j]); v.push(s - prev); prev = s; }
    return { v, b: Y[0] };
  }

  // ---------------- state changes ----------------
  const cur = () => knotsOf(S.neurons, S.endY, S.P.x[1]);
  function fitNow() {
    const { K, order } = cur();
    const Y = lsq(K, S.xs, S.ys);
    order.forEach((nr, i) => { nr.y = Y[i]; });
    S.endY = Y[Y.length - 1];
  }
  function minGap() { return (S.P.x[1] - S.P.x[0]) * 0.004; }
  function addAt(x) {
    if (S.neurons.length >= MAX_N) return;
    const g = minGap(), [x0, x1] = S.P.x;
    x = L.clamp(x, x0, x1 - g);
    for (let tries = 0; tries < 40 && S.neurons.some((nr) => Math.abs(nr.x - x) < g); tries++) x = Math.min(x1 - g, x + g);
    const { K, Y } = cur();
    const nr = { id: S.nextId++, x, y: evalK(K, Y, x) };
    S.neurons.push(nr); S.sel = nr.id;
    if (ui.keep && ui.keep.checked) fitNow();
    return nr;
  }
  function addAuto() {
    const [x0, x1] = S.P.x;
    if (!S.neurons.length) return addAt(x0);
    const pts = S.neurons.map((n) => n.x).concat([x0, x1]).sort((a, b) => a - b);
    let bi = 0, bw = -1;
    for (let i = 0; i < pts.length - 1; i++) if (pts[i + 1] - pts[i] > bw + 1e-9) { bw = pts[i + 1] - pts[i]; bi = i; }
    return addAt((pts[bi] + pts[bi + 1]) / 2);
  }
  function removeOne() {
    if (!S.neurons.length) return;
    let i = S.neurons.findIndex((n) => n.id === S.sel);
    if (i < 0) i = S.neurons.length - 1;
    S.neurons.splice(i, 1);
    S.sel = S.neurons.length ? S.neurons[S.neurons.length - 1].id : -1;
    if (ui.keep && ui.keep.checked) fitNow();
  }
  function setPreset(key) {
    S.key = PRESETS[key] ? key : "river";
    S.P = PRESETS[S.key];
    const sm = samples(S.P); S.xs = sm.xs; S.ys = sm.ys;
    S.evenErr = [];
    for (let n = 0; n <= MAX_N; n++) S.evenErr.push(bestErr(evenBends(S.P.x[0], S.P.x[1], n), S.P.x[1], S.xs, S.ys));
    reset();
  }
  function reset() {
    S.neurons = []; S.sel = -1; S.hover = -1;
    S.endY = S.P.y[0] + (S.P.y[1] - S.P.y[0]) * 0.5;
    if (ui.keep && ui.keep.checked) fitNow();
  }

  // ---------------- drawing ----------------
  let G = null;   // geometry for hit-testing
  const fmtY = (v) => (Math.abs(v) >= 10 ? v.toFixed(0) : String(+v.toFixed(2)));
  const view = L.canvas(mainEl, (ctx, w, h, c) => {
    if (!S.xs) return;
    const P = S.P, narrow = w < 520;
    const split = Math.round(h * 0.67);
    const pad = { l: narrow ? 40 : 52, r: 14, t: 40, b: 34 };
    const { sx, sy } = L.axes(ctx, w, split, c, { x: P.x, y: P.y, pad, ticks: 4, xLabel: narrow ? null : P.xLabel, yLabel: narrow ? null : P.yLabel, fmtY, fmtX: (v) => (P === PRESETS.sine ? String(+v.toFixed(2)) : Math.round(v) + "h") });
    const { K, Y, order } = cur();
    const ix0 = pad.l, ix1 = w - pad.r, top = pad.t, bot = split - pad.b;
    G = { sx, sy, split, ix0, ix1, top, bot, order, endX: sx(P.x[1]) };

    ctx.save();
    ctx.beginPath(); ctx.rect(ix0, top - 2, ix1 - ix0, bot - top + 4); ctx.clip();
    // gap between target and model
    ctx.fillStyle = c.c2; ctx.globalAlpha = 0.13;
    ctx.beginPath();
    for (let i = 0; i < NS; i++) { const X = sx(S.xs[i]); i ? ctx.lineTo(X, sy(S.ys[i])) : ctx.moveTo(X, sy(S.ys[i])); }
    for (let i = NS - 1; i >= 0; i--) ctx.lineTo(sx(S.xs[i]), sy(evalK(K, Y, S.xs[i])));
    ctx.closePath(); ctx.fill();
    ctx.globalAlpha = 1;
    // bend positions
    ctx.strokeStyle = c.muted; ctx.lineWidth = 1; ctx.setLineDash([3, 4]); ctx.globalAlpha = 0.5;
    order.forEach((nr) => { const X = sx(nr.x); ctx.beginPath(); ctx.moveTo(X, top); ctx.lineTo(X, bot); ctx.stroke(); });
    ctx.setLineDash([]); ctx.globalAlpha = 1;
    // target
    ctx.strokeStyle = c.c1; ctx.lineWidth = 7; ctx.globalAlpha = 0.22; ctx.lineJoin = "round";
    ctx.beginPath();
    for (let i = 0; i < NS; i++) { const X = sx(S.xs[i]); i ? ctx.lineTo(X, sy(S.ys[i])) : ctx.moveTo(X, sy(S.ys[i])); }
    ctx.stroke();
    ctx.globalAlpha = 1; ctx.lineWidth = 1.6; ctx.stroke();
    // the network's output (straight between bends, so only the knots are needed)
    ctx.strokeStyle = c.accent; ctx.lineWidth = 2.8;
    ctx.beginPath(); ctx.moveTo(sx(P.x[0]), sy(Y[0]));
    K.forEach((k, i) => ctx.lineTo(sx(k), sy(Y[i])));
    ctx.stroke();
    ctx.restore();

    // handles
    const active = S.hover >= 0 ? S.hover : S.sel;
    order.forEach((nr) => {
      const X = sx(nr.x), Yp = L.clamp(sy(nr.y), top, bot), on = nr.id === active;
      ctx.beginPath(); ctx.arc(X, Yp, on ? 8 : 6.5, 0, Math.PI * 2);
      ctx.fillStyle = on ? c.accent : c.surface; ctx.fill();
      ctx.lineWidth = 2.2; ctx.strokeStyle = c.accent; ctx.stroke();
    });
    // the right-end handle (sets the last slope)
    const eY = L.clamp(sy(S.endY), top, bot), eOn = active === 0;
    ctx.fillStyle = eOn ? c.accent : c.surface; ctx.strokeStyle = c.accent; ctx.lineWidth = 2.2;
    ctx.fillRect(G.endX - 6, eY - 6, 12, 12); ctx.strokeRect(G.endX - 6, eY - 6, 12, 12);

    // ---- lower panel: each neuron's own piece ----
    const p0 = split + 22, p1 = h - 10;
    const pieces = weightsOf(K, Y);
    let mx = 1e-9;
    pieces.v.forEach((v, j) => { mx = Math.max(mx, Math.abs(v) * (P.x[1] - K[j])); });
    const zy = (p0 + p1) / 2, scaleP = ((p1 - p0) / 2 - 4) / mx;
    ctx.strokeStyle = c.line; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(ix0, split + 8); ctx.lineTo(ix1, split + 8); ctx.stroke();
    ctx.fillStyle = c.muted; ctx.font = `600 11px ${c.font}`; ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.fillText(!order.length ? "Each neuron's own piece will appear here" : narrow ? "Each neuron's own piece" : "Each neuron's own piece: a ReLU hinge, scaled by its output weight", ix0, split + 18);
    ctx.strokeStyle = c.muted; ctx.globalAlpha = 0.5; ctx.setLineDash([2, 3]);
    ctx.beginPath(); ctx.moveTo(ix0, zy); ctx.lineTo(ix1, zy); ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
    ctx.save(); ctx.beginPath(); ctx.rect(ix0, p0, ix1 - ix0, p1 - p0); ctx.clip();
    order.forEach((nr, j) => {
      const on = nr.id === active, v = pieces.v[j];
      ctx.strokeStyle = on ? c.accent : c.c4; ctx.globalAlpha = on ? 1 : 0.55; ctx.lineWidth = on ? 2.6 : 1.6;
      ctx.beginPath(); ctx.moveTo(ix0, zy); ctx.lineTo(sx(K[j]), zy); ctx.lineTo(sx(P.x[1]), zy - v * (P.x[1] - K[j]) * scaleP); ctx.stroke();
    });
    ctx.restore(); ctx.globalAlpha = 1;
  });

  // ---------------- error vs neurons ----------------
  const errView = errEl ? L.canvas(errEl, (ctx, w, h, c) => {
    if (!S.xs || !S.evenErr.length) return;
    const narrow = w < 520, P = S.P;
    const nMax = narrow ? 16 : MAX_N;
    const all = S.evenErr.slice(0, nMax + 1).filter((v) => v > 0);
    const { K, Y } = cur();
    const mine = rmse(K, Y, S.xs, S.ys);
    let lo = Math.min(...all, mine) * 0.7, hi = Math.max(...all, mine) * 1.4;
    lo = Math.max(lo, hi * 1e-3);
    const l0 = Math.log10(lo), l1 = Math.log10(hi);
    const pad = { l: narrow ? 44 : 52, r: 12, t: 28, b: 34 };
    const sx = L.scale([-0.5, nMax + 0.5], [pad.l, w - pad.r]), sy = L.scale([l0, l1], [h - pad.b, pad.t]);
    ctx.strokeStyle = c.line; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(pad.l, h - pad.b + 0.5); ctx.lineTo(w - pad.r, h - pad.b + 0.5); ctx.stroke();
    ctx.fillStyle = c.ink2; ctx.font = `12px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
    ctx.fillText("number of neurons", (pad.l + w - pad.r) / 2, h - 3);
    // y grid + labels at "nice" values (1, 2, 5 × powers of ten) on the log scale
    ctx.fillStyle = c.muted; ctx.font = `11px ${c.font}`; ctx.textAlign = "right"; ctx.textBaseline = "middle";
    const nice = [];
    for (let e = Math.floor(l0); e <= Math.ceil(l1); e++) [1, 2, 5].forEach((m) => { const v = m * Math.pow(10, e); if (Math.log10(v) >= l0 && Math.log10(v) <= l1) nice.push(v); });
    const pick = nice.length > 6 ? nice.filter((v) => Math.abs(Math.log10(v) - Math.round(Math.log10(v))) < 1e-9) : nice;
    pick.forEach((v) => {
      const Y = sy(Math.log10(v));
      ctx.globalAlpha = 0.6; ctx.beginPath(); ctx.moveTo(pad.l, Y); ctx.lineTo(w - pad.r, Y); ctx.stroke(); ctx.globalAlpha = 1;
      ctx.fillText(String(+v.toPrecision(1)), pad.l - 6, Y);
    });
    const n = S.neurons.length, bw = Math.max(3, ((w - pad.l - pad.r) / (nMax + 1)) * 0.62);
    ctx.fillStyle = c.muted; ctx.font = `11px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (let k = 0; k <= nMax; k += narrow ? 4 : 2) ctx.fillText(String(k), sx(k), h - pad.b + 6);
    for (let k = 0; k <= nMax; k++) {
      const e = Math.max(lo, S.evenErr[k]);
      ctx.fillStyle = k === n ? c.c4 : c.muted; ctx.globalAlpha = k === n ? 0.75 : 0.3;
      ctx.fillRect(sx(k) - bw / 2, sy(Math.log10(e)), bw, h - pad.b - sy(Math.log10(e)));
    }
    ctx.globalAlpha = 1;
    if (S.key === CH.preset) {
      const Yc = sy(Math.log10(CH.err));
      ctx.strokeStyle = c.good; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(pad.l, Yc); ctx.lineTo(w - pad.r, Yc); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = c.good; ctx.font = `600 11px ${c.font}`; ctx.textAlign = "right"; ctx.textBaseline = "bottom";
      ctx.fillText(`goal: under ${CH.err}${P.unit}`, w - pad.r - 2, Yc - 3);
    }
    if (n <= nMax) {
      const X = sx(n), Yp = sy(Math.log10(L.clamp(mine, lo, hi)));
      ctx.beginPath(); ctx.arc(X, Yp, 6, 0, Math.PI * 2); ctx.fillStyle = c.accent; ctx.fill();
      ctx.strokeStyle = c.surface; ctx.lineWidth = 2; ctx.stroke();
    }
    ctx.font = `600 11px ${c.font}`; ctx.textBaseline = "middle"; ctx.textAlign = "left";
    ctx.fillStyle = c.muted; ctx.globalAlpha = 0.5; ctx.fillRect(pad.l, 12, 12, 9); ctx.globalAlpha = 1;
    ctx.fillStyle = c.ink2; ctx.fillText("best error with evenly spaced bends", pad.l + 17, 17);
    const tx = pad.l + 17 + ctx.measureText("best error with evenly spaced bends").width + 16;
    if (tx + 80 < w) {
      ctx.fillStyle = c.accent; ctx.beginPath(); ctx.arc(tx + 5, 17, 5, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = c.ink2; ctx.fillText("you", tx + 15, 17);
    }
  }) : null;

  // ---------------- readouts ----------------
  function update() {
    const { K, Y } = cur(), P = S.P, n = S.neurons.length;
    const mine = rmse(K, Y, S.xs, S.ys);
    const best = rmse(K, lsq(K, S.xs, S.ys), S.xs, S.ys);
    const f = (v) => v.toFixed(P.digits) + P.unit;
    const set = (el, t) => { if (el) el.textContent = t; };
    set(ui.n, String(n));
    set(ui.err, f(mine));
    set(ui.best, f(best));
    set(ui.even, f(S.evenErr[n]));
    set(ui.params, String(3 * n + 1));
    const st = ui.err && ui.err.parentElement;
    if (st) st.className = "stat " + (S.key === CH.preset ? (mine < CH.err ? (n <= CH.maxN ? "good" : "") : "bad") : "");
    if (ui.add) ui.add.disabled = n >= MAX_N;
    if (ui.remove) ui.remove.disabled = n === 0;
    L.challenge(ui.chal, S.key === CH.preset && n >= 1 && n <= CH.maxN && mine < CH.err);
    view.redraw(); if (errView) errView.redraw();
  }

  // ---------------- pointer ----------------
  function hit(p) {
    if (!G) return null;
    let best = null, bd = 18 * 18;
    G.order.forEach((nr) => {
      const dx = G.sx(nr.x) - p.x, dy = L.clamp(G.sy(nr.y), G.top, G.bot) - p.y, d = dx * dx + dy * dy;
      if (d < bd) { bd = d; best = nr.id; }
    });
    const dx = G.endX - p.x, dy = L.clamp(G.sy(S.endY), G.top, G.bot) - p.y;
    if (dx * dx + dy * dy < bd) best = 0;
    return best;
  }
  function moveTo(id, p) {
    const P = S.P, g = minGap();
    const yv = L.clamp(G.sy.invert(L.clamp(p.y, G.top, G.bot)), P.y[0], P.y[1]);
    if (id === 0) { S.endY = yv; }
    else {
      const nr = S.neurons.find((q) => q.id === id);
      if (!nr) return;
      const sorted = S.neurons.slice().sort((a, b) => a.x - b.x), k = sorted.indexOf(nr);
      const lo = k > 0 ? sorted[k - 1].x + g : P.x[0];
      const hi = k < sorted.length - 1 ? sorted[k + 1].x - g : P.x[1] - g;
      nr.x = L.clamp(G.sx.invert(p.x), lo, Math.max(lo, hi));
      nr.y = yv;
    }
    if (ui.keep && ui.keep.checked) fitNow();
  }
  L.pointer(mainEl, {
    down(p, e) {
      if (!G || p.y > G.split) return;
      const id = hit(p);
      if (id !== null) { S.drag = id; S.sel = id; update(); return; }
      if (p.x >= G.ix0 && p.x <= G.ix1 && p.y >= G.top - 6 && p.y <= G.bot + 6) {
        const nr = addAt(G.sx.invert(p.x));
        if (nr) { S.drag = nr.id; update(); }
      }
      if (e && e.preventDefault) e.preventDefault();
    },
    move(p, e, isDown) {
      if (isDown && S.drag !== null) { moveTo(S.drag, p); update(); return; }
      const id = p.y <= (G ? G.split : 0) ? hit(p) : null;
      const hv = id === null ? -1 : id;
      if (hv !== S.hover) { S.hover = hv; mainEl.style.cursor = hv >= 0 ? "grab" : "crosshair"; view.redraw(); }
    },
    up() { S.drag = null; },
    leave() { if (S.hover !== -1) { S.hover = -1; view.redraw(); } },
  });
  mainEl.style.cursor = "crosshair";

  if (ui.add) ui.add.addEventListener("click", () => { addAuto(); update(); });
  if (ui.remove) ui.remove.addEventListener("click", () => { removeOne(); update(); });
  if (ui.fit) ui.fit.addEventListener("click", () => { fitNow(); update(); });
  if (ui.keep) ui.keep.addEventListener("change", () => { if (ui.keep.checked) fitNow(); update(); });
  if (ui.reset) ui.reset.addEventListener("click", () => { reset(); update(); });
  if (ui.preset) ui.preset.addEventListener("change", () => { setPreset(ui.preset.value); update(); });

  setPreset(ui.preset ? ui.preset.value : "river");
  update();

  // ---------------- why depth helps: folding with a 2-neuron "tent" layer ----------------
  if (deepEl) {
    const tent = (x) => 2 * Math.max(0, x) - 4 * Math.max(0, x - 0.5);   // 2 ReLU neurons
    const D = { k: 4, xs: null, ys: null };
    const out = { pieces: get("ua-d-pieces"), deep: get("ua-d-deep"), shallow: get("ua-d-shallow"), err: get("ua-d-err") };
    const NSD = 1025;
    function compute() {
      D.k = ui.depth ? +ui.depth.value : 4;
      const xs = new Float64Array(NSD), ys = new Float64Array(NSD);
      for (let i = 0; i < NSD; i++) { let x = i / (NSD - 1); xs[i] = x; for (let j = 0; j < D.k; j++) x = tent(x); ys[i] = x; }
      D.xs = xs; D.ys = ys;
      const bends = evenBends(0, 1, 2 * D.k), Kb = bends.concat([1]);
      D.fitY = lsq(Kb, xs, ys); D.fitK = Kb;
      D.fitErr = rmse(Kb, D.fitY, xs, ys);
      const set = (el, t) => { if (el) el.textContent = t; };
      set(out.pieces, String(2 ** D.k));
      set(out.deep, `${2 * D.k} (${D.k} layer${D.k > 1 ? "s" : ""} × 2)`);
      set(out.shallow, `at least ${2 ** D.k - 1}`);
      set(out.err, D.fitErr.toFixed(3));
    }
    const dview = L.canvas(deepEl, (ctx, w, h, c) => {
      if (!D.xs) return;
      const { sx, sy } = L.axes(ctx, w, h, c, { x: [0, 1], y: [-0.1, 1.1], pad: { l: 36, r: 12, t: 30, b: 28 }, ticks: 4, fmtY: (v) => +v.toFixed(1) });
      ctx.strokeStyle = c.c2; ctx.lineWidth = 2; ctx.setLineDash([6, 4]);
      ctx.beginPath(); ctx.moveTo(sx(0), sy(D.fitY[0])); D.fitK.forEach((k, i) => ctx.lineTo(sx(k), sy(D.fitY[i]))); ctx.stroke(); ctx.setLineDash([]);
      ctx.strokeStyle = c.accent; ctx.lineWidth = 2.4; ctx.lineJoin = "round";
      ctx.beginPath();
      for (let i = 0; i < NSD; i++) { const X = sx(D.xs[i]), Y = sy(D.ys[i]); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
      ctx.stroke();
      ctx.font = `600 11px ${c.font}`; ctx.textBaseline = "middle"; ctx.textAlign = "left";
      ctx.fillStyle = c.accent; ctx.fillRect(40, 13, 16, 3); ctx.fillStyle = c.ink2;
      const t1 = `deep: ${D.k} layer${D.k > 1 ? "s" : ""} of 2 neurons`;
      ctx.fillText(t1, 61, 15);
      const x2 = 61 + ctx.measureText(t1).width + 18;
      const t2 = `1 wide layer of ${2 * D.k}, evenly spaced bends (best fit)`;
      if (x2 + ctx.measureText(t2).width + 24 < w) {
        ctx.strokeStyle = c.c2; ctx.lineWidth = 2; ctx.setLineDash([5, 3]);
        ctx.beginPath(); ctx.moveTo(x2, 14.5); ctx.lineTo(x2 + 16, 14.5); ctx.stroke(); ctx.setLineDash([]);
        ctx.fillText(t2, x2 + 21, 15);
      }
    });
    if (ui.depth) ui.depth.addEventListener("input", () => { compute(); dview.redraw(); });
    compute(); dview.redraw();
  }
})();
