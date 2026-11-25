/* Lesson 9 · K-means. Customers of a shop near GEC Circle (visits/month × spend/visit).
 * Step through assign → update (or auto-play), drag centroids, see trails, try a bad
 * start, and compare the current run with the best inertia per k on an elbow plot. */
(function () {
  "use strict";
  const L = window.LearnAI;
  if (!L) return;
  const $ = (id) => document.getElementById(id);
  const cv = $("km-canvas"), elbowCv = $("km-elbow");
  if (!cv) return;
  const kIn = $("km-k"), stepBtn = $("km-step"), playBtn = $("km-play"), ch = $("ch-km");
  const setText = (id, v) => { const el = $(id); if (el) el.textContent = v; };
  const X_MAX = 30, Y_MAX = 3000;

  // four kinds of customers (visits/month, spend/visit in ৳), stored scaled to 0..1
  const BLOBS = [[25, 150, 2, 60, 22], [5, 1800, 1.2, 250, 18], [1.6, 2600, 0.6, 200, 12], [12, 450, 1.6, 110, 20]];
  const P = (() => {
    const r = L.rng(9), out = [];
    for (const [mx, my, sx, sy, n] of BLOBS) for (let i = 0; i < n; i++) {
      const x = L.clamp(mx + r.normal() * sx, 0.3, X_MAX - 0.3), y = L.clamp(my + r.normal() * sy, 30, Y_MAX - 30);
      out.push({ u: x / X_MAX, v: y / Y_MAX, a: -1 });
    }
    return out;
  })();
  const d2 = (a, b) => (a.u - b.u) ** 2 + (a.v - b.v) ** 2;
  const nearest = (p, C) => { let b = 0; for (let j = 1; j < C.length; j++) if (d2(p, C[j]) < d2(p, C[b])) b = j; return b; };
  const inertiaOf = (C) => P.reduce((s, p) => s + d2(p, C[nearest(p, C)]), 0);

  function kmeansPP(k, r) {
    const C = [{ ...P[Math.floor(r() * P.length)] }];
    while (C.length < k) {
      const D = P.map((p) => Math.min(...C.map((c) => d2(p, c))));
      let t = r() * D.reduce((a, b) => a + b, 0), i = 0;
      while (i < D.length - 1 && t > D[i]) { t -= D[i]; i++; }
      C.push({ u: P[i].u, v: P[i].v });
    }
    return C.map((c) => ({ u: c.u, v: c.v }));
  }
  function runToEnd(C) {
    C = C.map((c) => ({ ...c }));
    for (let it = 0; it < 100; it++) {
      const A = P.map((p) => nearest(p, C));
      let moved = false;
      C.forEach((c, j) => {
        const m = P.filter((_, i) => A[i] === j);
        if (!m.length) return;
        const nu = m.reduce((s, p) => s + p.u, 0) / m.length, nv = m.reduce((s, p) => s + p.v, 0) / m.length;
        if (Math.abs(nu - c.u) + Math.abs(nv - c.v) > 1e-12) moved = true;
        c.u = nu; c.v = nv;
      });
      if (!moved) break;
    }
    return inertiaOf(C);
  }
  // best inertia for k = 1..8 (12 k-means++ restarts each), computed once
  const BEST = (() => {
    const r = L.rng(77), out = [];
    for (let k = 1; k <= 8; k++) { let b = Infinity; for (let t = 0; t < 12; t++) b = Math.min(b, runToEnd(kmeansPP(k, r))); out.push(b); }
    return out;
  })();

  let k = 3, C = [], trails = [], phase = "assign", iter = 0, converged = false, timer = 0, anim = 0, drag = -1, seed = 1, geom = null;
  let pending = null; // finishes an in-flight centroid animation
  const colorOf = (c, j) => [c.c1, c.c2, c.c3, c.c4, c.c5, c.ink2][j % 6];
  // initial centroids exist before the canvases paint for the first time
  C = kmeansPP(k, L.rng(1000 + seed++));
  trails = C.map((q) => [{ u: q.u, v: q.v }]);

  function start(cents) {
    stop(); cancelAnimationFrame(anim); pending = null;
    C = cents.map((c) => ({ u: c.u, v: c.v }));
    trails = C.map((c) => [{ u: c.u, v: c.v }]);
    P.forEach((p) => (p.a = -1));
    phase = "assign"; iter = 0; converged = false;
    update();
  }
  const newStart = () => start(kmeansPP(k, L.rng(1000 + seed++)));
  function badStart() {
    // every centroid squeezed into the "daily tea & biscuit" corner
    const base = [{ u: 0.8, v: 0.04 }, { u: 0.86, v: 0.04 }, { u: 0.83, v: 0.07 }, { u: 0.83, v: 0.02 }, { u: 0.8, v: 0.08 }, { u: 0.87, v: 0.08 }];
    start(base.slice(0, k));
  }

  function step() {
    if (pending) pending(); // never assign against half-moved centroids
    if (converged) return false;
    if (phase === "assign") {
      let changed = 0;
      P.forEach((p) => { const a = nearest(p, C); if (a !== p.a) changed++; p.a = a; });
      if (changed === 0 && iter > 0) converged = true;
      phase = "update";
      if (converged) phase = "done";
    } else {
      const target = C.map((c, j) => {
        const m = P.filter((p) => p.a === j);
        return m.length ? { u: m.reduce((s, p) => s + p.u, 0) / m.length, v: m.reduce((s, p) => s + p.v, 0) / m.length } : { ...c };
      });
      iter++;
      phase = "assign";
      animateTo(target);
    }
    update();
    return !converged;
  }
  function animateTo(target) {
    cancelAnimationFrame(anim);
    const from = C.map((c) => ({ ...c }));
    const finish = () => {
      cancelAnimationFrame(anim); pending = null;
      C = target.map((t) => ({ ...t })); trails.forEach((t, j) => t.push({ ...C[j] })); update();
    };
    pending = finish;
    if (L.reducedMotion()) { finish(); return; }
    const t0 = performance.now();
    const tick = (now) => {
      const t = Math.min(1, (now - t0) / 420), e = t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2;
      C = from.map((f, j) => ({ u: L.lerp(f.u, target[j].u, e), v: L.lerp(f.v, target[j].v, e) }));
      view.redraw();
      if (t < 1) anim = requestAnimationFrame(tick); else finish();
    };
    anim = requestAnimationFrame(tick);
  }

  function draw(ctx, w, h, c) {
    const narrow = w < 460;
    const pad = narrow ? { l: 46, r: 10, t: 30, b: 40 } : { l: 56, r: 16, t: 30, b: 42 };
    const ax = L.axes(ctx, w, h, c, { x: [0, X_MAX], y: [0, Y_MAX], pad, ticks: 6, xLabel: "Visits per month", yLabel: "Spend per visit (৳)",
      fmt: (v) => (v >= 1000 ? (v / 1000).toFixed(1).replace(".0", "") + "k" : String(Math.round(v))) });
    const sx = (u) => ax.sx(u * X_MAX), sy = (v) => ax.sy(v * Y_MAX);
    geom = { ax, sx, sy, pad };
    // lines from points to their centroid (only right after an assign step)
    if (phase === "update") {
      P.forEach((p) => {
        if (p.a < 0) return;
        ctx.strokeStyle = L.alpha(colorOf(c, p.a), 0.25); ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(sx(p.u), sy(p.v)); ctx.lineTo(sx(C[p.a].u), sy(C[p.a].v)); ctx.stroke();
      });
    }
    // points
    P.forEach((p) => {
      ctx.beginPath(); ctx.arc(sx(p.u), sy(p.v), narrow ? 4 : 5, 0, Math.PI * 2);
      ctx.fillStyle = p.a < 0 ? c.muted : colorOf(c, p.a); ctx.fill();
      ctx.strokeStyle = c.surface; ctx.lineWidth = 1; ctx.stroke();
    });
    // trails
    trails.forEach((t, j) => {
      if (t.length < 2) return;
      ctx.strokeStyle = colorOf(c, j); ctx.lineWidth = 2; ctx.setLineDash([4, 3]);
      ctx.beginPath(); t.forEach((q, i) => (i ? ctx.lineTo(sx(q.u), sy(q.v)) : ctx.moveTo(sx(q.u), sy(q.v)))); ctx.stroke();
      ctx.setLineDash([]);
      t.forEach((q) => { ctx.beginPath(); ctx.arc(sx(q.u), sy(q.v), 2.5, 0, 7); ctx.fillStyle = colorOf(c, j); ctx.fill(); });
    });
    // centroids
    C.forEach((q, j) => {
      const X = sx(q.u), Y = sy(q.v), s = drag === j ? 13 : 11;
      ctx.fillStyle = colorOf(c, j); ctx.strokeStyle = c.ink; ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(X - s / 3, Y - s); ctx.lineTo(X + s / 3, Y - s); ctx.lineTo(X + s / 3, Y - s / 3); ctx.lineTo(X + s, Y - s / 3); ctx.lineTo(X + s, Y + s / 3);
      ctx.lineTo(X + s / 3, Y + s / 3); ctx.lineTo(X + s / 3, Y + s); ctx.lineTo(X - s / 3, Y + s); ctx.lineTo(X - s / 3, Y + s / 3); ctx.lineTo(X - s, Y + s / 3);
      ctx.lineTo(X - s, Y - s / 3); ctx.lineTo(X - s / 3, Y - s / 3); ctx.closePath();
      ctx.fill(); ctx.stroke();
    });
    if (!narrow) {
      ctx.font = `600 12px ${c.font}`; ctx.fillStyle = c.ink2; ctx.textAlign = "right"; ctx.textBaseline = "middle";
      ctx.fillText(converged ? "✅ settled: no customer switched group" : `round ${iter} · next: ${phase}`, w - pad.r, 15);
    }
  }
  const view = L.canvas(cv, draw);

  function drawElbow(ctx, w, h, c) {
    const narrow = w < 460;
    const pad = narrow ? { l: 46, r: 10, t: 24, b: 36 } : { l: 56, r: 16, t: 24, b: 38 };
    const top = 7 * Math.ceil((BEST[0] + 0.5) / 7); // 7 ticks → whole-number steps
    const ax = L.axes(ctx, w, h, c, { x: [1, 8], y: [0, top], pad, ticks: 7, xLabel: "k (number of groups)", yLabel: "Inertia",
      fmt: (v) => String(+v.toFixed(1)) });
    const { sx, sy } = ax;
    ctx.fillStyle = L.alpha(c.accent, 0.14);
    ctx.fillRect(sx(k) - 12, pad.t, 24, h - pad.t - pad.b);
    ctx.strokeStyle = c.c4; ctx.lineWidth = 2.5; ctx.beginPath();
    BEST.forEach((b, i) => (i ? ctx.lineTo(sx(i + 1), sy(b)) : ctx.moveTo(sx(1), sy(b)))); ctx.stroke();
    BEST.forEach((b, i) => { ctx.beginPath(); ctx.arc(sx(i + 1), sy(b), 4, 0, 7); ctx.fillStyle = c.c4; ctx.fill(); });
    const cur = inertiaOf(C);
    ctx.beginPath(); ctx.arc(sx(k), sy(Math.min(cur, top)), 7, 0, 7); ctx.strokeStyle = c.c2; ctx.lineWidth = 2.5; ctx.stroke();
    ctx.font = `600 12px ${c.font}`; ctx.textBaseline = "middle"; ctx.textAlign = "right";
    ctx.fillStyle = c.c4; ctx.fillText("best possible for each k", w - pad.r, 11);
    ctx.fillStyle = c.c2; ctx.textAlign = "left"; ctx.fillText("○ your run", pad.l + 4, 11);
  }
  const elbowView = elbowCv ? L.canvas(elbowCv, drawElbow) : null;

  function update() {
    const inert = inertiaOf(C), best = BEST[k - 1];
    setText("km-iter", String(iter));
    setText("km-phase", converged ? "–" : phase);
    setText("km-inertia", inert.toFixed(3));
    const good = converged && inert <= best * 1.05;
    setText("km-status", !converged ? (iter === 0 && phase === "assign" && P[0].a < 0 ? "not started" : "running") : good ? "settled at the best grouping" : "settled, but stuck (worse than best)");
    const ss = $("km-status-stat"), is = $("km-inertia-stat");
    if (ss) { ss.classList.toggle("good", good); ss.classList.toggle("bad", converged && !good); }
    if (is) { is.classList.toggle("good", inert <= best * 1.05); is.classList.toggle("bad", inert > best * 1.5); }
    if (stepBtn) { stepBtn.textContent = converged ? "Settled ✓" : `Step: ${phase}`; stepBtn.disabled = converged; }
    L.challenge(ch, good && k === 4);
    view.redraw(); if (elbowView) elbowView.redraw();
  }
  function stop() { clearInterval(timer); timer = 0; if (playBtn) playBtn.textContent = "▶ Auto play"; }

  L.pointer(cv, {
    down(p) {
      if (!geom) return;
      drag = -1;
      C.forEach((q, j) => { if (Math.hypot(geom.sx(q.u) - p.x, geom.sy(q.v) - p.y) < 18) drag = j; });
      if (drag >= 0) { stop(); if (pending) pending(); }
    },
    move(p, e, isDown) {
      if (!geom) return;
      if (isDown && drag >= 0) {
        C[drag] = { u: L.clamp(geom.ax.sx.invert(p.x) / X_MAX, 0, 1), v: L.clamp(geom.ax.sy.invert(p.y) / Y_MAX, 0, 1) };
        trails[drag] = [{ ...C[drag] }];
        phase = "assign"; converged = false; P.forEach((q) => (q.a = -1)); iter = 0;
        update(); return;
      }
      const near = C.some((q) => Math.hypot(geom.sx(q.u) - p.x, geom.sy(q.v) - p.y) < 18);
      cv.style.cursor = near ? "grab" : "default";
    },
    up() { drag = -1; view.redraw(); },
  });

  if (stepBtn) stepBtn.addEventListener("click", () => { stop(); step(); });
  if (playBtn) playBtn.addEventListener("click", () => {
    if (timer) { stop(); return; }
    if (converged) newStart();
    playBtn.textContent = "⏸ Pause";
    timer = setInterval(() => { if (!step()) stop(); }, L.reducedMotion() ? 150 : 600);
  });
  const nb = $("km-new"), bb = $("km-bad");
  if (nb) nb.addEventListener("click", newStart);
  if (bb) bb.addEventListener("click", () => {
    if (k < 2) { k = 4; if (kIn) { kIn.value = "4"; L.syncRange(kIn); } }
    badStart();
  });
  if (kIn) kIn.addEventListener("input", () => { k = +kIn.value; newStart(); });

  update();
})();
