/* Lesson 10 · Evaluating models. Fraud-suspicion scores with a draggable cut-off,
 * a confusion matrix drawn as one dot per transaction, live accuracy / precision /
 * recall / F1, a "lazy model" for the imbalance trap, and an interactive ROC curve. */
(function () {
  "use strict";
  const L = window.LearnAI;
  if (!L) return;
  const $ = (id) => document.getElementById(id);
  const scoresCv = $("ev-scores"), matrixCv = $("ev-matrix"), rocCv = $("ev-roc");
  if (!scoresCv || !matrixCv) return;
  const tIn = $("ev-t"), dataSel = $("ev-data"), ch = $("ch-ev"), chRoc = $("ch-roc");
  const setText = (id, v) => { const el = $(id); if (el) el.textContent = v; };
  const setCls = (id, good, bad) => { const el = $(id); if (el) { el.classList.toggle("good", !!good); el.classList.toggle("bad", !!bad); } };
  const pct = (v) => (v == null || !isFinite(v) ? "–" : (v * 100).toFixed(1).replace(".0", "") + "%");

  // scores = sigmoid(class mean + noise); the practice set overlaps more, so it's harder
  function gen(seed, n, nf, mu0, mu1, sd) {
    const r = L.rng(seed), jr = L.rng(seed + 7), D = [];
    for (let i = 0; i < n; i++) {
      const f = i < nf;
      D.push({ f, s: L.sigmoid((f ? mu1 : mu0) + r.normal() * sd), j: jr() });
    }
    return D;
  }
  const SETS = { practice: gen(51, 200, 20, -1.5, 1.0, 1.2), real: gen(1, 1000, 10, -2.4, 1.2, 1.1) };
  function aucOf(D) {
    const P = D.filter((d) => d.f), N = D.filter((d) => !d.f);
    let c = 0;
    P.forEach((p) => N.forEach((n) => { c += p.s > n.s ? 1 : p.s === n.s ? 0.5 : 0; }));
    return c / (P.length * N.length);
  }
  const AUC = { practice: aucOf(SETS.practice), real: aucOf(SETS.real) };

  let key = "practice", t = 0.5;
  const data = () => SETS[key];
  function counts(th) {
    let tp = 0, fp = 0, fn = 0, tn = 0;
    data().forEach((d) => { const fl = d.s >= th; if (d.f) fl ? tp++ : fn++; else fl ? fp++ : tn++; });
    return { tp, fp, fn, tn };
  }

  /* ---------- score strip ---------- */
  let sGeom = null;
  function drawScores(ctx, w, h, c) {
    const pad = { l: 14, r: 14, t: 26, b: 34 };
    const sx = (s) => pad.l + s * (w - pad.l - pad.r);
    sx.invert = (X) => (X - pad.l) / (w - pad.l - pad.r);
    sGeom = { sx, pad };
    const mid = pad.t + (h - pad.t - pad.b) * 0.36;
    const bands = { fraud: [pad.t + 4, mid - 6], honest: [mid + 6, h - pad.b - 4] };
    // flagged zone
    ctx.fillStyle = L.alpha(c.bad, c.dark ? 0.12 : 0.08);
    ctx.fillRect(sx(t), pad.t, w - pad.r - sx(t), h - pad.t - pad.b);
    // band labels + axis
    ctx.font = `700 11px ${c.font}`; ctx.textAlign = "left"; ctx.textBaseline = "top";
    ctx.fillStyle = c.c2; ctx.fillText("FRAUD", pad.l, pad.t - 18);
    ctx.fillStyle = c.c1; ctx.fillText("HONEST", pad.l + ctx.measureText("FRAUD").width + 10, pad.t - 18);

    ctx.strokeStyle = c.line; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(pad.l, mid); ctx.lineTo(w - pad.r, mid); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(pad.l, h - pad.b); ctx.lineTo(w - pad.r, h - pad.b); ctx.stroke();
    ctx.fillStyle = c.muted; ctx.font = `11px ${c.font}`; ctx.textBaseline = "top";
    [0, 0.25, 0.5, 0.75, 1].forEach((v) => { ctx.textAlign = v === 0 ? "left" : v === 1 ? "right" : "center"; ctx.fillText(String(v), sx(v), h - pad.b + 5); });
    ctx.fillStyle = c.ink2; ctx.textAlign = "center"; ctx.font = `12px ${c.font}`; ctx.textBaseline = "bottom";
    ctx.fillText("suspicion score →", w / 2, h - 2);
    // dots
    const big = key === "practice";
    data().forEach((d) => {
      const [y0, y1] = d.f ? bands.fraud : bands.honest;
      const X = sx(d.s), Y = y0 + d.j * (y1 - y0), flagged = d.s >= t;
      ctx.beginPath(); ctx.arc(X, Y, d.f ? (big ? 4.5 : 5) : big ? 3.2 : 2.1, 0, Math.PI * 2);
      ctx.fillStyle = L.alpha(d.f ? c.c2 : c.c1, flagged ? 1 : 0.4); ctx.fill();
      if (d.f) { ctx.strokeStyle = flagged ? c.ink : c.surface; ctx.lineWidth = 1.2; ctx.stroke(); }
    });
    ctx.textAlign = "left"; ctx.textBaseline = "top";
    ctx.font = `10px ${c.font}`;
    const hint = "↑ fraud row · ↓ honest row", hw = ctx.measureText(hint).width + 8;
    ctx.fillStyle = L.alpha(c.surface, 0.9); ctx.fillRect(pad.l - 2, mid + 1, hw, 14);
    ctx.fillStyle = c.muted; ctx.fillText(hint, pad.l + 2, mid + 2);
    // cut-off handle
    const X = sx(t);
    ctx.strokeStyle = c.ink; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(X, pad.t - 4); ctx.lineTo(X, h - pad.b); ctx.stroke();
    ctx.fillStyle = c.ink;
    ctx.beginPath(); ctx.moveTo(X - 7, pad.t - 12); ctx.lineTo(X + 7, pad.t - 12); ctx.lineTo(X, pad.t - 3); ctx.closePath(); ctx.fill();
    ctx.font = `600 11px ${c.font}`; ctx.textBaseline = "middle";
    ctx.textAlign = X > w - 90 ? "right" : "left";
    ctx.fillText(t > 0.995 ? "flag nothing" : "flagged →", X + (X > w - 90 ? -10 : 10), pad.t - 10);
  }
  const scoresView = L.canvas(scoresCv, drawScores);

  /* ---------- confusion matrix ---------- */
  function drawMatrix(ctx, w, h, c) {
    const q = counts(t), n = data().length;
    const head = 18, gap = 6, padL = 4, padT = 20;
    const cw = (w - padL * 2 - gap) / 2, chh = (h - padT - 6 - gap) / 2;
    const cells = [
      { r: 0, k: 0, n: q.tp, fraud: true, ok: true, label: "✓ Caught fraud", tag: "TP" },
      { r: 0, k: 1, n: q.fn, fraud: true, ok: false, label: "✗ Missed fraud", tag: "FN" },
      { r: 1, k: 0, n: q.fp, fraud: false, ok: false, label: "✗ False alarm", tag: "FP" },
      { r: 1, k: 1, n: q.tn, fraud: false, ok: true, label: "✓ Ignored honest", tag: "TN" },
    ];
    // one dot pitch for every cell, sized for the biggest possible cell (all honest ones)
    const negs = data().filter((d) => !d.f).length;
    const areaW = cw - 12, areaH = chh - head - 10;
    let pitch = Math.floor(Math.sqrt((areaW * areaH) / Math.max(1, negs)) * 10) / 10;
    while (pitch > 2 && Math.floor(areaW / pitch) * Math.floor(areaH / pitch) < negs) pitch -= 0.1;
    pitch = L.clamp(pitch, 2, 12);
    ctx.font = `600 11px ${c.font}`; ctx.fillStyle = c.muted; ctx.textBaseline = "middle"; ctx.textAlign = "center";
    ctx.fillText("model flagged", padL + cw / 2, 9); ctx.fillText("model let through", padL + cw + gap + cw / 2, 9);
    cells.forEach((cell) => {
      const x0 = padL + cell.k * (cw + gap), y0 = padT + cell.r * (chh + gap);
      ctx.fillStyle = L.alpha(cell.ok ? c.good : c.bad, c.dark ? 0.14 : 0.09);
      ctx.strokeStyle = L.alpha(cell.ok ? c.good : c.bad, 0.6); ctx.lineWidth = 1.2;
      ctx.beginPath(); if (ctx.roundRect) ctx.roundRect(x0, y0, cw, chh, 8); else ctx.rect(x0, y0, cw, chh); ctx.fill(); ctx.stroke();
      ctx.fillStyle = c.ink; ctx.font = `600 ${cw < 150 ? 10 : 11}px ${c.font}`; ctx.textAlign = "left"; ctx.textBaseline = "middle";
      ctx.fillText(`${cell.label}`, x0 + 7, y0 + 11);
      ctx.textAlign = "right"; ctx.font = `700 12px ${c.mono}`;
      ctx.fillText(`${cell.n}`, x0 + cw - 7, y0 + 11);
      const cols = Math.max(1, Math.floor(areaW / pitch));
      const rad = Math.max(0.9, pitch * 0.38);
      ctx.fillStyle = cell.fraud ? c.c2 : c.c1;
      for (let i = 0; i < cell.n; i++) {
        const X = x0 + 6 + (i % cols) * pitch + pitch / 2, Y = y0 + head + 4 + Math.floor(i / cols) * pitch + pitch / 2;
        if (Y > y0 + chh - 2) break;
        ctx.beginPath(); ctx.arc(X, Y, rad, 0, Math.PI * 2); ctx.fill();
      }
    });
    ctx.save(); ctx.font = `600 10px ${c.font}`; ctx.fillStyle = c.muted; ctx.textAlign = "right"; ctx.textBaseline = "bottom";
    ctx.fillText(`${n} transactions`, w - 4, h);
    ctx.restore();
  }
  const matrixView = L.canvas(matrixCv, drawMatrix);

  /* ---------- ROC ---------- */
  const TS = Array.from({ length: 101 }, (_, i) => i / 100);
  let rocGeom = null;
  function rocPoint(th) {
    const q = counts(th);
    return { fpr: q.fp / Math.max(1, q.fp + q.tn), tpr: q.tp / Math.max(1, q.tp + q.fn) };
  }
  function drawRoc(ctx, w, h, c) {
    const narrow = w < 460;
    const side = Math.min(w - (narrow ? 50 : 70), h - 82);
    const pad = { l: (w - side) / 2 + 10, r: (w - side) / 2 - 10, t: 40, b: h - 40 - side };
    const ax = L.axes(ctx, w, h, c, { x: [0, 1], y: [0, 1], pad, ticks: 4, xLabel: "Honest flagged (FPR)", yLabel: "Frauds caught (TPR)" });
    rocGeom = ax;
    const { sx, sy } = ax;
    // coin-flip diagonal
    ctx.setLineDash([5, 5]); ctx.strokeStyle = c.muted; ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(sx(0), sy(0)); ctx.lineTo(sx(1), sy(1)); ctx.stroke(); ctx.setLineDash([]);
    // exact ROC from sorted scores (step curve)
    const D = data().slice().sort((a, b) => b.s - a.s);
    const P = D.filter((d) => d.f).length, N = D.length - P;
    let tp = 0, fp = 0;
    ctx.beginPath(); ctx.moveTo(sx(0), sy(0));
    ctx.lineTo(sx(0), sy(0));
    D.forEach((d) => { if (d.f) tp++; else fp++; ctx.lineTo(sx(fp / N), sy(tp / P)); });
    ctx.lineTo(sx(1), sy(1));
    ctx.lineTo(sx(1), sy(0)); ctx.closePath();
    ctx.fillStyle = L.alpha(c.c4, 0.12); ctx.fill();
    tp = 0; fp = 0;
    ctx.beginPath(); ctx.moveTo(sx(0), sy(0));
    D.forEach((d) => { if (d.f) tp++; else fp++; ctx.lineTo(sx(fp / N), sy(tp / P)); });
    ctx.strokeStyle = c.c4; ctx.lineWidth = 2.5; ctx.stroke();
    // target zone for the challenge
    ctx.strokeStyle = L.alpha(c.good, 0.8); ctx.setLineDash([3, 3]); ctx.lineWidth = 1.2;
    ctx.strokeRect(sx(0), sy(1), sx(0.1) - sx(0), sy(0.9) - sy(1)); ctx.setLineDash([]);
    // current point
    const p = rocPoint(t);
    ctx.beginPath(); ctx.arc(sx(p.fpr), sy(p.tpr), 8, 0, Math.PI * 2);
    ctx.fillStyle = c.c2; ctx.fill(); ctx.strokeStyle = c.surface; ctx.lineWidth = 2.5; ctx.stroke();
    ctx.font = `600 12px ${c.font}`; ctx.fillStyle = c.c4; ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.fillText(`AUC = ${AUC[key].toFixed(3)}`, sx(0.45), sy(0.25));
    ctx.fillStyle = c.muted; ctx.font = `11px ${c.font}`;
    ctx.fillText("coin flip", sx(0.62), sy(0.55));
  }
  const rocView = rocCv ? L.canvas(rocCv, drawRoc) : null;

  /* ---------- wiring ---------- */
  function setT(v) {
    t = L.clamp(Math.round(v * 100) / 100, 0, 1);
    if (tIn) { tIn.value = String(t); L.syncRange(tIn); }
    update();
  }
  function update() {
    const q = counts(t), n = data().length;
    const acc = (q.tp + q.tn) / n;
    const prec = q.tp + q.fp ? q.tp / (q.tp + q.fp) : null;
    const rec = q.tp / Math.max(1, q.tp + q.fn);
    const f1 = prec && rec ? (2 * prec * rec) / (prec + rec) : 0;
    setText("ev-acc", pct(acc));
    setText("ev-prec", prec == null ? "– (nothing flagged)" : pct(prec));
    setText("ev-rec", pct(rec));
    setText("ev-f1", f1.toFixed(2));
    setCls("ev-acc-stat", false, false);
    setCls("ev-prec-stat", prec != null && prec >= 0.5, prec != null && prec < 0.25);
    setCls("ev-rec-stat", rec >= 0.8, rec < 0.5);
    const p = rocPoint(t);
    setText("ev-tpr", pct(p.tpr));
    setText("ev-fpr", pct(p.fpr));
    setText("ev-auc", AUC[key].toFixed(3));
    setText("ev-tcur", t.toFixed(2));
    L.challenge(ch, key === "real" && rec >= 0.8 && prec != null && prec >= 0.5);
    L.challenge(chRoc, p.tpr >= 0.9 && p.fpr <= 0.1);
    scoresView.redraw(); matrixView.redraw(); if (rocView) rocView.redraw();
  }

  L.pointer(scoresCv, {
    down(p) { if (sGeom) setT(sGeom.sx.invert(p.x)); },
    move(p, e, isDown) { if (isDown && sGeom) setT(sGeom.sx.invert(p.x)); scoresCv.style.cursor = "ew-resize"; },
  });
  if (rocCv) {
    const pick = (p) => {
      if (!rocGeom) return;
      const fx = rocGeom.sx.invert(p.x), fy = rocGeom.sy.invert(p.y);
      let best = t, bd = Infinity;
      TS.forEach((th) => { const q = rocPoint(th), d = (q.fpr - fx) ** 2 + (q.tpr - fy) ** 2; if (d < bd - 1e-12) { bd = d; best = th; } });
      setT(best);
    };
    L.pointer(rocCv, { down: pick, move(p, e, isDown) { if (isDown) pick(p); } });
  }
  if (tIn) tIn.addEventListener("input", () => { t = +tIn.value; update(); });
  if (dataSel) dataSel.addEventListener("change", () => { key = dataSel.value; update(); });
  const lazy = $("ev-lazy"), rs = $("ev-reset");
  if (lazy) lazy.addEventListener("click", () => setT(1));
  if (rs) rs.addEventListener("click", () => setT(0.5));
  update();
})();
