/* Lesson 3 · Linear regression. Rickshaw fare vs distance: draggable rides,
 * slope/intercept sliders, squared errors drawn as real squares, animated best fit. */
(function () {
  "use strict";
  const L = window.LearnAI;
  if (!L) return;
  const $ = (id) => document.getElementById(id);
  const cv = $("lr-canvas");
  if (!cv) return;

  const START = [[0.5, 30], [1, 40], [1.5, 45], [2, 60], [3, 75], [4, 100]];
  const X_RANGE = [0, 5], Y_RANGE = [0, 125];
  const wIn = $("lr-w"), bIn = $("lr-b"), ch = $("ch-lr");
  let pts = START.map(([x, y]) => ({ x, y }));
  let w = 10, b = 40, showSq = true, drag = -1, hover = -1, anim = 0, geom = null;

  const mse = (W, B) => pts.reduce((s, p) => s + (W * p.x + B - p.y) ** 2, 0) / pts.length;
  function leastSquares() {
    const n = pts.length;
    const mx = pts.reduce((s, p) => s + p.x, 0) / n, my = pts.reduce((s, p) => s + p.y, 0) / n;
    let sxy = 0, sxx = 0;
    pts.forEach((p) => { sxy += (p.x - mx) * (p.y - my); sxx += (p.x - mx) ** 2; });
    const W = sxx > 1e-9 ? sxy / sxx : 0;
    return { w: W, b: my - W * mx };
  }

  function draw(ctx, wd, ht, c) {
    const narrow = wd < 460;
    const pad = narrow ? { l: 40, r: 10, t: 30, b: 40 } : { l: 52, r: 18, t: 30, b: 44 };
    const ax = L.axes(ctx, wd, ht, c, { x: X_RANGE, y: Y_RANGE, pad, ticks: 5, xLabel: "Distance (km)", yLabel: "Fare (৳)" });
    geom = ax;
    const { sx, sy } = ax;
    ctx.save();
    ctx.beginPath(); ctx.rect(pad.l, pad.t, wd - pad.l - pad.r, ht - pad.t - pad.b); ctx.clip();

    // error squares (pixel side = pixel residual, so area ∝ squared error)
    pts.forEach((p, i) => {
      const X = sx(p.x), Y = sy(p.y), Yh = sy(w * p.x + b), side = Math.abs(Y - Yh);
      if (showSq && side > 0.5) {
        const right = X + side < wd - pad.r;
        const left = right ? X : X - side;
        ctx.fillStyle = L.alpha(c.c2, i === hover || i === drag ? 0.3 : 0.16);
        ctx.strokeStyle = L.alpha(c.c2, 0.8); ctx.lineWidth = 1;
        ctx.fillRect(left, Math.min(Y, Yh), side, side);
        ctx.strokeRect(left, Math.min(Y, Yh), side, side);
      }
      ctx.strokeStyle = c.c2; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(X, Y); ctx.lineTo(X, Yh); ctx.stroke();
    });
    // the line
    ctx.strokeStyle = c.c1; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(sx(X_RANGE[0]), sy(b + w * X_RANGE[0])); ctx.lineTo(sx(X_RANGE[1]), sy(b + w * X_RANGE[1])); ctx.stroke();
    // 2.5 km prediction marker
    const Xp = sx(2.5), Yp = sy(w * 2.5 + b);
    ctx.setLineDash([4, 4]); ctx.strokeStyle = c.muted; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(Xp, ht - pad.b); ctx.lineTo(Xp, Yp); ctx.lineTo(pad.l, Yp); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = c.c1; ctx.beginPath(); ctx.arc(Xp, Yp, 4, 0, 7); ctx.fill();
    // points
    pts.forEach((p, i) => {
      ctx.beginPath(); ctx.arc(sx(p.x), sy(p.y), i === hover || i === drag ? 9 : 7, 0, Math.PI * 2);
      ctx.fillStyle = c.ink; ctx.fill(); ctx.strokeStyle = c.surface; ctx.lineWidth = 2; ctx.stroke();
    });
    ctx.restore();
    if (narrow) return; // the readout shows the equation on phones
    ctx.font = `600 ${narrow ? 12 : 13}px ${c.font}`; ctx.fillStyle = c.c1; ctx.textAlign = "right"; ctx.textBaseline = "middle";
    ctx.fillText(`fare = ${w.toFixed(1)} × km + ${b.toFixed(1)}`, wd - pad.r, 15);
  }

  const view = L.canvas(cv, draw);

  function syncSliders() {
    if (wIn) { wIn.value = String(w); L.syncRange(wIn); }
    if (bIn) { bIn.value = String(b); L.syncRange(bIn); }
  }

  function update(fromSlider) {
    const m = mse(w, b), best = leastSquares(), mmin = mse(best.w, best.b);
    $("lr-mse").textContent = m.toFixed(2);
    $("lr-min").textContent = mmin.toFixed(2);
    $("lr-eq").textContent = `${w.toFixed(1)}·km + ${b.toFixed(1)}`;
    $("lr-pred").textContent = "৳" + (w * 2.5 + b).toFixed(0);
    const st = $("lr-mse-stat");
    const ok = m <= 1.25 * mmin + 1e-9;
    if (st) { st.classList.toggle("good", ok); st.classList.toggle("bad", m > 4 * mmin + 20); }
    if (fromSlider) L.challenge(ch, ok);
    view.redraw();
  }

  function animateTo(tw, tb) {
    cancelAnimationFrame(anim);
    const w0 = w, b0 = b, dur = 900;
    if (L.reducedMotion()) { w = tw; b = tb; syncSliders(); update(false); return; }
    const t0 = performance.now();
    const step = (now) => {
      const t = Math.min(1, (now - t0) / dur), e = 1 - Math.pow(1 - t, 3);
      w = L.lerp(w0, tw, e); b = L.lerp(b0, tb, e);
      syncSliders(); update(false);
      if (t < 1) anim = requestAnimationFrame(step);
    };
    anim = requestAnimationFrame(step);
  }

  function hit(p) {
    if (!geom) return -1;
    let best = -1, bd = 20 * 20;
    pts.forEach((q, i) => { const d = (geom.sx(q.x) - p.x) ** 2 + (geom.sy(q.y) - p.y) ** 2; if (d < bd) { bd = d; best = i; } });
    return best;
  }
  function toData(p) {
    return { x: L.clamp(geom.sx.invert(p.x), 0.1, 4.9), y: L.clamp(geom.sy.invert(p.y), 2, 123) };
  }

  L.pointer(cv, {
    down(p) {
      if (!geom) return;
      drag = hit(p);
      if (drag < 0) {
        const inside = p.x > geom.pad.l && p.y > geom.pad.t && p.x < view.w - geom.pad.r && p.y < view.h - geom.pad.b;
        if (inside && pts.length < 14) { pts.push(toData(p)); drag = pts.length - 1; update(false); }
      }
    },
    move(p, e, isDown) {
      if (isDown && drag >= 0) { Object.assign(pts[drag], toData(p)); update(false); return; }
      const hv = hit(p);
      cv.style.cursor = hv >= 0 ? "grab" : "crosshair";
      if (hv !== hover) { hover = hv; view.redraw(); }
    },
    up() { drag = -1; view.redraw(); },
    leave() { hover = -1; view.redraw(); },
  });

  if (wIn) wIn.addEventListener("input", () => { cancelAnimationFrame(anim); w = +wIn.value; update(true); });
  if (bIn) bIn.addEventListener("input", () => { cancelAnimationFrame(anim); b = +bIn.value; update(true); });
  const on = (id, fn) => { const el = $(id); if (el) el.addEventListener("click", fn); };
  on("lr-best", () => { const s = leastSquares(); animateTo(s.w, s.b); });
  on("lr-squares", (e) => {
    showSq = !showSq;
    e.currentTarget.textContent = showSq ? "Hide squares" : "Show squares";
    e.currentTarget.setAttribute("aria-pressed", showSq ? "true" : "false");
    view.redraw();
  });
  on("lr-reset", () => {
    cancelAnimationFrame(anim);
    pts = START.map(([x, y]) => ({ x, y })); w = 10; b = 40; syncSliders(); update(false);
  });

  syncSliders();
  update(false);
})();
