/* Lesson: Why Deep Nets Were Hard to Train — a real deep MLP (width 64) computed in the browser.
   Forward: h_l = act(W_l h_{l-1}), W_l ~ N(0, σ²), batch of 64 random inputs.
   Backward: a random upstream gradient at the output is pushed back with the chain rule:
   δ_l = (W_{l+1}ᵀ δ_{l+1}) ⊙ act'(z_l). We plot the RMS of δ_l per layer on a log scale.
   Nothing is faked: vanishing / exploding comes straight out of these multiplications. */
(function () {
  "use strict";
  const L = window.LearnAI;
  const actEl = document.getElementById("dt-act-canvas");
  if (!L || !actEl) return;
  const gradEl = document.getElementById("dt-grad-canvas");
  const get = (id) => document.getElementById(id);

  const W = 64, B = 64, MAXD = 30;
  const SIGMAS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.125, 0.15, Math.SQRT2 / 8, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1];
  const PRESET_IDX = { small: 1, xavier: 7, he: 9, large: 16 };
  const RANGE = { sigmoid: [0, 1], tanh: [-1, 1], relu: [0, 5] };
  const NB = 36;

  const ui = {
    act: get("dt-act"), init: get("dt-init"), sigma: get("dt-sigma"), sigmaOut: get("dt-sigma-out"), depth: get("dt-depth"),
    reroll: get("dt-reroll"), chal: get("ch-dt"),
    spread: get("dt-spread"), g1: get("dt-g1"), gL: get("dt-gL"), ratio: get("dt-ratio"), gLlabel: get("dt-gL-label"),
  };
  const S = { seed: 7, Z: null, X: null, G: null, res: null, pending: 0 };

  function draw() {
    const r = L.rng(S.seed * 9973 + 1);
    S.Z = [];
    for (let l = 0; l < MAXD; l++) { const m = new Float64Array(W * W); for (let i = 0; i < m.length; i++) m[i] = r.normal(); S.Z.push(m); }
    S.X = new Float64Array(B * W); for (let i = 0; i < S.X.length; i++) S.X[i] = r.normal();
    S.G = new Float64Array(B * W); for (let i = 0; i < S.G.length; i++) S.G[i] = r.normal();
  }

  const cfg = () => ({
    act: ui.act ? ui.act.value : "sigmoid",
    sigma: SIGMAS[ui.sigma ? +ui.sigma.value : PRESET_IDX.xavier],
    depth: ui.depth ? +ui.depth.value : 10,
  });

  function simulate() {
    const { act, sigma, depth } = cfg();
    const f = act === "relu" ? (z) => (z > 0 ? z : 0) : act === "tanh" ? Math.tanh : (z) => 1 / (1 + Math.exp(-z));
    const Z = [], H = [S.X];
    for (let l = 0; l < depth; l++) {
      const M = S.Z[l], prev = H[l], z = new Float64Array(B * W), a = new Float64Array(B * W);
      for (let b = 0; b < B; b++) {
        const po = b * W;
        for (let o = 0; o < W; o++) {
          let s = 0; const mo = o * W;
          for (let i = 0; i < W; i++) s += M[mo + i] * prev[po + i];
          s *= sigma;
          z[po + o] = s; a[po + o] = f(s);
        }
      }
      Z.push(z); H.push(a);
    }
    // backward
    const grad = new Array(depth);
    let g = S.G;
    for (let l = depth - 1; l >= 0; l--) {
      const z = Z[l], a = H[l + 1], d = new Float64Array(B * W);
      let ss = 0;
      for (let i = 0; i < d.length; i++) {
        const dz = act === "relu" ? (z[i] > 0 ? 1 : 0) : act === "tanh" ? 1 - a[i] * a[i] : a[i] * (1 - a[i]);
        d[i] = g[i] * dz; ss += d[i] * d[i];
      }
      grad[l] = Math.sqrt(ss / d.length);
      if (l > 0) {
        const M = S.Z[l], ng = new Float64Array(B * W);
        for (let b = 0; b < B; b++) {
          const po = b * W;
          for (let o = 0; o < W; o++) {
            const dv = d[po + o] * sigma;
            if (!dv) continue;
            const mo = o * W;
            for (let i = 0; i < W; i++) ng[po + i] += M[mo + i] * dv;
          }
        }
        g = ng;
      }
    }
    // activation stats per layer
    const [lo, hi] = RANGE[act];
    const spread = [], hist = [], over = [];
    for (let l = 1; l <= depth; l++) {
      const a = H[l]; let m = 0;
      for (let i = 0; i < a.length; i++) m += a[i];
      m /= a.length;
      let v = 0; const bins = new Float64Array(NB); let ov = 0;
      for (let i = 0; i < a.length; i++) {
        v += (a[i] - m) * (a[i] - m);
        if (a[i] > hi) ov++;
        const k = Math.min(NB - 1, Math.max(0, Math.floor(((a[i] - lo) / (hi - lo)) * NB)));
        bins[k]++;
      }
      spread.push(Math.sqrt(v / a.length)); hist.push(bins); over.push(ov / a.length);
    }
    S.res = { act, sigma, depth, grad, spread, hist, over };
  }

  // ---------------- formatting ----------------
  function sci(v) {
    if (!isFinite(v)) return "∞";
    if (v === 0) return "0";
    if (v >= 0.01 && v < 1000) return String(+v.toPrecision(2));
    const e = Math.floor(Math.log10(v)), m = v / Math.pow(10, e);
    return `${+m.toFixed(1)}×10${sup(e)}`;
  }
  function sup(e) { const map = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" }; return String(e).split("").map((ch) => map[ch] || ch).join(""); }

  // ---------------- drawing ----------------
  function layerAxis(ctx, w, h, c, pad, depth, label) {
    const colW = (w - pad.l - pad.r) / depth;
    ctx.fillStyle = c.muted; ctx.font = `11px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "top";
    const step = depth > 20 ? 5 : depth > 10 ? 2 : 1;
    for (let l = 1; l <= depth; l++) if (l === 1 || l % step === 0 || l === depth) ctx.fillText(String(l), pad.l + (l - 0.5) * colW, h - pad.b + 5);
    ctx.fillStyle = c.ink2; ctx.font = `12px ${c.font}`; ctx.textBaseline = "bottom";
    ctx.fillText(label, (pad.l + w - pad.r) / 2, h - 3);
    return colW;
  }

  const actView = L.canvas(actEl, (ctx, w, h, c) => {
    const R = S.res; if (!R) return;
    const [lo, hi] = RANGE[R.act];
    const pad = { l: 40, r: 10, t: 30, b: 36 };
    const sy = L.scale([lo, hi], [h - pad.b, pad.t]);
    // y grid + labels
    ctx.strokeStyle = c.line; ctx.fillStyle = c.muted; ctx.font = `11px ${c.font}`; ctx.textAlign = "right"; ctx.textBaseline = "middle";
    const ticks = R.act === "tanh" ? [-1, -0.5, 0, 0.5, 1] : R.act === "relu" ? [0, 1, 2, 3, 4, 5] : [0, 0.25, 0.5, 0.75, 1];
    ticks.forEach((t) => { const Y = sy(t); ctx.beginPath(); ctx.moveTo(pad.l, Y); ctx.lineTo(w - pad.r, Y); ctx.stroke(); ctx.fillText(R.act === "relu" && t === 5 ? "≥5" : String(t), pad.l - 6, Y); });
    const colW = layerAxis(ctx, w, h, c, pad, R.depth, "layer");
    const binH = (sy(lo) - sy(hi)) / NB;
    // density strips: one column per layer, darker = more neurons have that value
    R.hist.forEach((bins, l) => {
      // ReLU outputs exactly 0 for about half the values: scale the colours by the other bins
      let mx = 1; for (let k = R.act === "relu" ? 1 : 0; k < NB; k++) mx = Math.max(mx, bins[k]);
      const x = pad.l + l * colW + colW * 0.12, cw = colW * 0.76;
      ctx.fillStyle = c.c1;
      for (let k = 0; k < NB; k++) {
        if (!bins[k]) continue;
        ctx.globalAlpha = 0.12 + 0.88 * Math.sqrt(Math.min(1, bins[k] / mx));
        ctx.fillRect(x, sy(lo) - (k + 1) * binH, cw, binH + 0.6);
      }
      ctx.globalAlpha = 1;
      if (R.over[l] > 0.02) {       // ReLU values that shot off the top of the chart
        ctx.fillStyle = c.bad;
        ctx.beginPath(); const cx = x + cw / 2, ty = pad.t - 4;
        ctx.moveTo(cx, ty - 7); ctx.lineTo(cx - 4, ty); ctx.lineTo(cx + 4, ty); ctx.closePath(); ctx.fill();
      }
    });
    ctx.fillStyle = c.ink2; ctx.font = `600 11px ${c.font}`; ctx.textAlign = "left"; ctx.textBaseline = "middle";
    const nm = R.act === "relu" ? "ReLU" : R.act;
    ctx.fillText(w < 560 ? `${nm} outputs, per layer` : `What the ${nm} neurons output, layer by layer (64 neurons × 64 random inputs)`, pad.l, 13);
  });

  const gradView = gradEl ? L.canvas(gradEl, (ctx, w, h, c) => {
    const R = S.res; if (!R) return;
    const pad = { l: 52, r: 10, t: 30, b: 36 };
    const vals = R.grad.concat(R.spread).filter((v) => v > 0 && isFinite(v)).map(Math.log10);
    let e0 = Math.floor(Math.min(...vals, -1)), e1 = Math.ceil(Math.max(...vals, 1));
    if (e1 - e0 < 4) { e0 -= 1; e1 += 1; }
    const sy = L.scale([e0, e1], [h - pad.b, pad.t]);
    const colW = layerAxis(ctx, w, h, c, pad, R.depth, "layer");
    // decade grid
    const stepE = Math.max(1, Math.ceil((e1 - e0) / 6));
    ctx.strokeStyle = c.line; ctx.fillStyle = c.muted; ctx.font = `11px ${c.font}`; ctx.textAlign = "right"; ctx.textBaseline = "middle";
    for (let e = e0; e <= e1; e += stepE) {
      const Y = sy(e); ctx.beginPath(); ctx.moveTo(pad.l, Y); ctx.lineTo(w - pad.r, Y); ctx.stroke();
      ctx.fillText(e === 0 ? "1" : e === 1 ? "10" : `10${sup(e)}`, pad.l - 6, Y);
    }
    // "within 10× of the last layer" band
    const gL = R.grad[R.depth - 1];
    if (gL > 0 && isFinite(gL)) {
      const a = sy(Math.log10(gL) + 1), b = sy(Math.log10(gL) - 1);
      ctx.fillStyle = c.good; ctx.globalAlpha = 0.1; ctx.fillRect(pad.l, a, w - pad.l - pad.r, b - a); ctx.globalAlpha = 1;
    }
    // gradient bars
    const base = h - pad.b;
    R.grad.forEach((g, l) => {
      if (!(g > 0) || !isFinite(g)) return;
      const Y = sy(Math.log10(g)), x = pad.l + l * colW + colW * 0.15;
      const within = Math.abs(Math.log10(g / gL)) <= 1;
      ctx.fillStyle = within ? c.c4 : c.c2; ctx.globalAlpha = 0.85;
      ctx.fillRect(x, Y, colW * 0.7, base - Y);
    });
    ctx.globalAlpha = 1;
    // activation spread line
    ctx.strokeStyle = c.c1; ctx.lineWidth = 2; ctx.beginPath();
    R.spread.forEach((s, l) => { const X = pad.l + (l + 0.5) * colW, Y = sy(Math.log10(Math.max(s, Math.pow(10, e0)))); l ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); });
    ctx.stroke();
    ctx.fillStyle = c.c1;
    R.spread.forEach((s, l) => { const X = pad.l + (l + 0.5) * colW, Y = sy(Math.log10(Math.max(s, Math.pow(10, e0)))); ctx.beginPath(); ctx.arc(X, Y, 2.4, 0, Math.PI * 2); ctx.fill(); });
    // legend
    ctx.font = `600 11px ${c.font}`; ctx.textAlign = "left"; ctx.textBaseline = "middle";
    let lx = pad.l;
    const item = (draw, txt) => { draw(lx); ctx.fillStyle = c.ink2; ctx.fillText(txt, lx + 18, 13); lx += 18 + ctx.measureText(txt).width + 16; };
    item((x) => { ctx.fillStyle = c.c4; ctx.fillRect(x, 8, 6, 10); ctx.fillStyle = c.c2; ctx.fillRect(x + 6, 8, 6, 10); }, "gradient size");
    item((x) => { ctx.strokeStyle = c.c1; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x, 13); ctx.lineTo(x + 13, 13); ctx.stroke(); }, "activation spread");
    if (lx + 150 < w) item((x) => { ctx.fillStyle = c.good; ctx.globalAlpha = 0.25; ctx.fillRect(x, 8, 12, 10); ctx.globalAlpha = 1; }, "within 10× of last layer");
  }) : null;

  // ---------------- readouts + challenge ----------------
  function readouts() {
    const R = S.res; if (!R) return;
    const set = (el, t) => { if (el) el.textContent = t; };
    const g1 = R.grad[0], gL = R.grad[R.depth - 1];
    set(ui.spread, sci(R.spread[R.depth - 1]));
    set(ui.g1, sci(g1));
    set(ui.gL, sci(gL));
    set(ui.gLlabel, `Gradient at layer ${R.depth}`);
    const r = g1 / gL;
    let txt;
    if (!isFinite(r) || isNaN(r)) txt = "–";
    else if (r > 0.95 && r < 1.05) txt = "about the same";
    else if (r >= 1) txt = `${sci(r)} times bigger`;
    else txt = `${sci(1 / r)} times smaller`;
    set(ui.ratio, txt);
    const within = isFinite(r) && r > 0 && Math.abs(Math.log10(r)) <= 1;
    const st = ui.ratio && ui.ratio.parentElement;
    if (st) st.className = "stat " + (within ? "good" : "bad");
    L.challenge(ui.chal, R.act === "relu" && R.depth >= 20 && within);
  }
  function syncSigma() {
    const s = SIGMAS[ui.sigma ? +ui.sigma.value : PRESET_IDX.xavier];
    if (ui.sigmaOut) ui.sigmaOut.textContent = String(+s.toFixed(3));
  }
  function run() {
    S.pending = 0;
    simulate(); readouts();
    actView.paintNow(); if (gradView) gradView.paintNow();
  }
  const schedule = () => { if (!S.pending) S.pending = requestAnimationFrame(run); };

  // ---------------- wiring ----------------
  if (ui.init) ui.init.addEventListener("change", () => {
    const k = PRESET_IDX[ui.init.value];
    if (k != null && ui.sigma) ui.sigma.value = String(k);
    syncSigma(); schedule();
  });
  if (ui.sigma) ui.sigma.addEventListener("input", () => {
    const k = +ui.sigma.value;
    const name = Object.keys(PRESET_IDX).find((key) => PRESET_IDX[key] === k);
    if (ui.init) ui.init.value = name || "custom";
    syncSigma(); schedule();
  });
  [ui.act, ui.depth].forEach((el) => el && el.addEventListener(el.tagName === "SELECT" ? "change" : "input", schedule));
  if (ui.reroll) ui.reroll.addEventListener("click", () => { S.seed++; draw(); schedule(); });

  draw(); syncSigma(); run();
})();
