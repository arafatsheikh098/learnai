/* Lesson 8 · Overfitting. Noisy tea-stall sales by hour; a least-squares polynomial of
 * degree 1–15 (Chebyshev basis on x scaled to [-1, 1] + tiny ridge, so it stays stable);
 * live train/test RMSE and a U-curve chart over all degrees; "add more data". */
(function () {
  "use strict";
  const L = window.LearnAI;
  if (!L) return;
  const $ = (id) => document.getElementById(id);
  const cv = $("of-canvas"), chart = $("of-chart");
  if (!cv) return;
  const degIn = $("of-degree"), ch = $("ch-of");
  const setText = (id, v) => { const el = $(id); if (el) el.textContent = v; };
  const MAXD = 15, LAMBDA = 1e-6;

  // true pattern: morning rush (~8 am) + evening adda (~6:30 pm); u = (hour − 14) / 8
  const truth = (u) => { const h = 14 + 8 * u; return 12 + 40 * Math.exp(-(((h - 8) / 1.8) ** 2)) + 55 * Math.exp(-(((h - 18.5) / 2.2) ** 2)); };
  const gen = (r, n) => Array.from({ length: n }, () => { const u = r.range(-1, 1); return { u, y: truth(u) + r.normal() * 6 }; });
  const TEST = gen(L.rng(53), 60);
  let r, train, deg = 1, fits = [], curve = null;

  function cheb(u, d) {
    const T = [1, u];
    for (let k = 2; k <= d; k++) T.push(2 * u * T[k - 1] - T[k - 2]);
    return T.slice(0, d + 1);
  }
  // least squares with a tiny ridge, solved by Gauss–Jordan with partial pivoting
  function fit(P, d) {
    const m = d + 1, A = Array.from({ length: m }, () => new Float64Array(m + 1));
    P.forEach((p) => {
      const t = cheb(p.u, d);
      for (let i = 0; i < m; i++) { for (let j = 0; j < m; j++) A[i][j] += t[i] * t[j]; A[i][m] += t[i] * p.y; }
    });
    for (let i = 0; i < m; i++) A[i][i] += LAMBDA;
    for (let c = 0; c < m; c++) {
      let piv = c;
      for (let k = c + 1; k < m; k++) if (Math.abs(A[k][c]) > Math.abs(A[piv][c])) piv = k;
      [A[c], A[piv]] = [A[piv], A[c]];
      if (Math.abs(A[c][c]) < 1e-300) continue;
      for (let k = 0; k < m; k++) {
        if (k === c) continue;
        const f = A[k][c] / A[c][c];
        if (f) for (let j = c; j <= m; j++) A[k][j] -= f * A[c][j];
      }
    }
    return A.map((row, i) => (Math.abs(row[i]) < 1e-300 ? 0 : row[m] / row[i]));
  }
  const evalAt = (co, u) => { const t = cheb(u, co.length - 1); let s = 0; for (let i = 0; i < co.length; i++) s += co[i] * t[i]; return s; };
  const rmse = (co, P) => Math.sqrt(P.reduce((s, p) => s + (evalAt(co, p.u) - p.y) ** 2, 0) / P.length);

  function refit() {
    fits = [];
    for (let d = 1; d <= MAXD; d++) {
      const co = fit(train, d);
      fits.push({ d, co, tr: rmse(co, train), te: rmse(co, TEST) });
    }
  }
  function resetData() {
    r = L.rng(3);
    train = gen(r, 12);
    refit();
  }

  function drawMain(ctx, w, h, c) {
    const narrow = w < 460;
    const pad = narrow ? { l: 38, r: 10, t: 30, b: 40 } : { l: 48, r: 16, t: 30, b: 42 };
    const ax = L.axes(ctx, w, h, c, { x: [6, 22], y: [0, 120], pad, ticks: narrow ? 4 : 8, xLabel: "Hour of day (8 = 8 am, 18 = 6 pm)", yLabel: "Cups of tea sold" });
    const sx = (u) => ax.sx(14 + 8 * u), sy = ax.sy;
    // test points: hollow
    TEST.forEach((p) => {
      ctx.beginPath(); ctx.arc(sx(p.u), sy(p.y), 3.5, 0, Math.PI * 2);
      ctx.strokeStyle = L.alpha(c.c2, 0.75); ctx.lineWidth = 1.5; ctx.stroke();
    });
    // the fitted curve, clipped to the plot
    ctx.save();
    ctx.beginPath(); ctx.rect(pad.l, pad.t, w - pad.l - pad.r, h - pad.t - pad.b); ctx.clip();
    const co = curve.co;
    ctx.strokeStyle = c.c4; ctx.lineWidth = 3; ctx.beginPath();
    const N = Math.max(200, Math.round(w));
    for (let i = 0; i <= N; i++) {
      const u = -1 + (2 * i) / N, y = L.clamp(evalAt(co, u), -400, 520);
      if (i) ctx.lineTo(sx(u), sy(y)); else ctx.moveTo(sx(u), sy(y));
    }
    ctx.stroke();
    ctx.restore();
    // training points: filled
    train.forEach((p) => {
      ctx.beginPath(); ctx.arc(sx(p.u), sy(p.y), narrow ? 4.5 : 5.5, 0, Math.PI * 2);
      ctx.fillStyle = c.c1; ctx.fill(); ctx.strokeStyle = c.surface; ctx.lineWidth = 1.5; ctx.stroke();
    });
    ctx.font = `600 12px ${c.font}`; ctx.fillStyle = c.c4; ctx.textAlign = "right"; ctx.textBaseline = "middle";
    ctx.fillText(`degree ${deg} curve`, w - pad.r, 15);
  }
  function drawChart(ctx, w, h, c) {
    const narrow = w < 460;
    const pad = narrow ? { l: 38, r: 10, t: 26, b: 36 } : { l: 48, r: 16, t: 26, b: 38 };
    const lg = (v) => Math.log10(L.clamp(v, 1, 3000));
    const ax = L.axes(ctx, w, h, c, { x: [1, 15], y: [0, 3.5], pad, ticks: 7, xLabel: "Polynomial degree", yLabel: "Error (log)", fmt: () => "" });
    const { sx, sy } = ax;
    // tick labels drawn by hand: degrees on x, powers of ten on y
    ctx.fillStyle = c.muted; ctx.font = `11px ${c.font}`;
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (let d = 1; d <= 15; d += 2) ctx.fillText(String(d), sx(d), h - pad.b + 6);
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    [1, 10, 100, 1000].forEach((v) => ctx.fillText(String(v), pad.l - 6, sy(Math.log10(v))));
    const best = fits.reduce((a, b) => (b.te < a.te ? b : a));
    // shaded zones
    ctx.fillStyle = L.alpha(c.good, 0.1);
    ctx.fillRect(sx(Math.max(1, best.d - 0.5)), pad.t, sx(Math.min(15, best.d + 0.5)) - sx(Math.max(1, best.d - 0.5)), h - pad.t - pad.b);
    // current degree
    ctx.strokeStyle = c.ink2; ctx.setLineDash([4, 4]); ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(sx(deg), pad.t); ctx.lineTo(sx(deg), h - pad.b); ctx.stroke(); ctx.setLineDash([]);
    [["tr", c.c1, "train"], ["te", c.c2, "test"]].forEach(([k, col]) => {
      ctx.strokeStyle = col; ctx.lineWidth = 2.5; ctx.beginPath();
      fits.forEach((f, i) => { const X = sx(f.d), Y = sy(lg(f[k])); if (i) ctx.lineTo(X, Y); else ctx.moveTo(X, Y); });
      ctx.stroke();
      fits.forEach((f) => {
        ctx.beginPath(); ctx.arc(sx(f.d), sy(lg(f[k])), f.d === deg ? 6 : 3, 0, Math.PI * 2);
        ctx.fillStyle = col; ctx.fill();
      });
    });
    ctx.font = `600 12px ${c.font}`; ctx.textBaseline = "middle"; ctx.textAlign = "left";
    ctx.fillStyle = c.c1; ctx.fillText("train error", pad.l + 6, 12);
    ctx.fillStyle = c.c2; ctx.fillText("test error", pad.l + 92, 12);
    ctx.fillStyle = c.good; ctx.textAlign = "right"; ctx.fillText("best test", w - pad.r, 12);
  }

  resetData();
  curve = fits[0];
  const mainView = L.canvas(cv, drawMain);
  const chartView = chart ? L.canvas(chart, drawChart) : null;

  function update() {
    deg = degIn ? +degIn.value : 1;
    curve = fits[deg - 1];
    const best = fits.reduce((a, b) => (b.te < a.te ? b : a));
    setText("of-n", String(train.length));
    setText("of-train", curve.tr.toFixed(1) + " cups");
    setText("of-test", (curve.te > 999 ? Math.round(curve.te).toLocaleString("en-US") : curve.te.toFixed(1)) + " cups");
    let verdict = "good fit 👍", cls = "good";
    if (curve.te > 1.3 * best.te && deg < best.d) { verdict = "underfitting 😴"; cls = "bad"; }
    else if (curve.te > 1.3 * best.te && deg > best.d) { verdict = "overfitting 🤯"; cls = "bad"; }
    setText("of-verdict", verdict);
    const vs = $("of-verdict-stat"), ts = $("of-test-stat");
    if (vs) { vs.classList.toggle("good", cls === "good"); vs.classList.toggle("bad", cls === "bad"); }
    if (ts) { ts.classList.toggle("good", deg === best.d); ts.classList.toggle("bad", curve.te > 2 * best.te); }
    L.challenge(ch, deg === best.d);
    mainView.redraw(); if (chartView) chartView.redraw();
  }

  if (degIn) degIn.addEventListener("input", update);
  const more = $("of-more"), rs = $("of-reset");
  if (more) more.addEventListener("click", () => {
    if (train.length >= 60) return;
    train.push(...gen(r, 8));
    refit(); update();
    more.disabled = train.length >= 60;
  });
  if (rs) rs.addEventListener("click", () => { resetData(); if (more) more.disabled = false; update(); });
  update();
})();
