/* Lesson 5 · Logistic regression. (1) Sigmoid over hours studied with w/b sliders and
 * a draggable 50-50 handle. (2) A 2D decision boundary with probability shading,
 * draggable handles, a confidence slider and an animated gradient-descent "Train". */
(function () {
  "use strict";
  const L = window.LearnAI;
  if (!L) return;
  const $ = (id) => document.getElementById(id);
  const sig = L.sigmoid;
  const setText = (id, v) => { const el = $(id); if (el) el.textContent = v; };
  const setCls = (id, good, bad) => { const el = $(id); if (el) { el.classList.toggle("good", !!good); el.classList.toggle("bad", !!bad); } };
  const clampP = (p) => Math.min(1 - 1e-12, Math.max(1e-12, p));

  /* ---------------- 1D sigmoid ---------------- */
  (function oneD() {
    const cv = $("sig-canvas");
    if (!cv) return;
    const wIn = $("sig-w"), bIn = $("sig-b"), ch = $("ch-sig");
    const FAIL = [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4.5, 6], PASS = [3, 4, 5, 5.5, 6.5, 7, 8, 9];
    const D = [...FAIL.map((x) => ({ x, y: 0 })), ...PASS.map((x) => ({ x, y: 1 }))];
    let w = 1, b = -2, drag = false, anim = 0, geom = null;

    const logloss = (W, B) => D.reduce((s, d) => { const p = clampP(sig(W * d.x + B)); return s - (d.y ? Math.log(p) : Math.log(1 - p)); }, 0) / D.length;
    const acc = (W, B) => D.filter((d) => (sig(W * d.x + B) >= 0.5) === !!d.y).length / D.length;

    function draw(ctx, wd, ht, c) {
      const narrow = wd < 460;
      const pad = narrow ? { l: 40, r: 12, t: 46, b: 40 } : { l: 50, r: 18, t: 46, b: 42 };
      const ax = L.axes(ctx, wd, ht, c, { x: [0, 10], y: [0, 1], pad, ticks: 5, xLabel: "Hours studied per day", yLabel: "Chance of passing",
        fmt: (v) => String(+v.toFixed(1)) });
      geom = ax;
      const { sx, sy } = ax;
      // shaded "predict pass" area right of the 50-50 point
      const mid = w > 1e-6 ? -b / w : (sig(b) >= 0.5 ? -Infinity : Infinity);
      const mX = L.clamp(sx(mid), pad.l, wd - pad.r);
      ctx.fillStyle = L.alpha(c.c3, 0.07); ctx.fillRect(mX, pad.t, wd - pad.r - mX, ht - pad.t - pad.b);
      ctx.fillStyle = L.alpha(c.c2, 0.07); ctx.fillRect(pad.l, pad.t, mX - pad.l, ht - pad.t - pad.b);
      // error lines from each student to the curve
      D.forEach((d) => {
        const p = sig(w * d.x + b), pTrue = d.y ? p : 1 - p, pen = -Math.log(clampP(pTrue));
        const X = sx(d.x);
        ctx.strokeStyle = pen > 1 ? c.bad : L.alpha(c.muted, 0.8);
        ctx.lineWidth = L.clamp(1 + pen * 1.6, 1, 6);
        ctx.setLineDash(pen > 1 ? [] : [3, 3]);
        ctx.beginPath(); ctx.moveTo(X, sy(d.y)); ctx.lineTo(X, sy(p)); ctx.stroke();
      });
      ctx.setLineDash([]);
      // the sigmoid
      ctx.strokeStyle = c.c1; ctx.lineWidth = 3; ctx.beginPath();
      for (let i = 0; i <= 200; i++) { const x = (10 * i) / 200, X = sx(x), Y = sy(sig(w * x + b)); if (i) ctx.lineTo(X, Y); else ctx.moveTo(X, Y); }
      ctx.stroke();
      // 50% line + handle
      ctx.setLineDash([5, 4]); ctx.strokeStyle = c.muted; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(pad.l, sy(0.5)); ctx.lineTo(wd - pad.r, sy(0.5)); ctx.stroke(); ctx.setLineDash([]);
      if (isFinite(mid) && mid >= 0 && mid <= 10) {
        const X = sx(mid), Y = sy(0.5);
        ctx.fillStyle = c.c4; ctx.strokeStyle = c.surface; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(X, Y - 10); ctx.lineTo(X + 10, Y); ctx.lineTo(X, Y + 10); ctx.lineTo(X - 10, Y); ctx.closePath(); ctx.fill(); ctx.stroke();
      }
      // students
      D.forEach((d) => {
        ctx.beginPath(); ctx.arc(sx(d.x), sy(d.y), 7, 0, Math.PI * 2);
        ctx.fillStyle = d.y ? c.c3 : c.c2; ctx.fill(); ctx.strokeStyle = c.surface; ctx.lineWidth = 2; ctx.stroke();
      });
      ctx.font = `600 12px ${c.font}`; ctx.textBaseline = "middle"; ctx.textAlign = "left";
      ctx.fillStyle = c.c3; ctx.fillText("passed", pad.l + 4, sy(1) + 16);
      ctx.fillStyle = c.c2; ctx.textAlign = "right"; ctx.fillText("failed", wd - pad.r - 4, sy(0) - 14);
    }
    const view = L.canvas(cv, draw);

    function sync() {
      if (wIn) { wIn.value = String(w); L.syncRange(wIn); }
      if (bIn) { bIn.value = String(b); L.syncRange(bIn); }
    }
    function update(byUser) {
      const ll = logloss(w, b), a = acc(w, b), mid = w > 1e-6 ? -b / w : NaN;
      setText("sig-ll", ll.toFixed(3));
      setText("sig-acc", Math.round(a * 100) + "%");
      setText("sig-mid", isFinite(mid) && mid > -50 && mid < 50 ? mid.toFixed(1) + " h" : "none");
      const pt = sig(w * 4 + b);
      setText("sig-tania", `${Math.round(pt * 100)}% → ${pt >= 0.5 ? "pass" : "fail"}`);
      setCls("sig-ll-stat", ll < 0.42, ll > 0.8);
      if (byUser) L.challenge(ch, ll < 0.42);
      view.redraw();
    }
    function fit() {
      // gradient descent from the current setting, animated
      cancelAnimationFrame(anim);
      let W = w, B = b, frame = 0;
      const run = () => {
        for (let k = 0; k < (L.reducedMotion() ? 24000 : 400); k++) {
          let gw = 0, gb = 0;
          D.forEach((d) => { const e = sig(W * d.x + B) - d.y; gw += e * d.x; gb += e; });
          W -= (0.15 * gw) / D.length; B -= (0.15 * gb) / D.length;
        }
        w = W; b = B; sync(); update(false);
        if (!L.reducedMotion() && ++frame < 60) anim = requestAnimationFrame(run);
      };
      run();
    }
    L.pointer(cv, {
      down(p) {
        if (!geom || w < 1e-6) return;
        const mid = -b / w;
        drag = Math.abs(geom.sx(mid) - p.x) < 22 && Math.abs(geom.sy(0.5) - p.y) < 26;
      },
      move(p, e, isDown) {
        if (!geom) return;
        if (isDown && drag) {
          cancelAnimationFrame(anim);
          const mid = L.clamp(geom.sx.invert(p.x), 0, 10);
          b = L.clamp(-w * mid, -12, 2); sync(); update(true); return;
        }
        const near = w > 1e-6 && Math.abs(geom.sx(-b / w) - p.x) < 22 && Math.abs(geom.sy(0.5) - p.y) < 26;
        cv.style.cursor = near ? "ew-resize" : "default";
      },
      up() { drag = false; },
    });
    if (wIn) wIn.addEventListener("input", () => { cancelAnimationFrame(anim); w = +wIn.value; update(true); });
    if (bIn) bIn.addEventListener("input", () => { cancelAnimationFrame(anim); b = +bIn.value; update(true); });
    const fitBtn = $("sig-fit"), rs = $("sig-reset");
    if (fitBtn) fitBtn.addEventListener("click", fit);
    if (rs) rs.addEventListener("click", () => { cancelAnimationFrame(anim); w = 1; b = -2; sync(); update(false); });
    sync(); update(false);
  })();

  /* ---------------- 2D boundary ---------------- */
  (function twoD() {
    const cv = $("lr2-canvas");
    if (!cv) return;
    const kIn = $("lr2-k"), ch = $("ch-lr2");
    // students: hours studied (0-10) & classes attended (0-20); stored normalised to 0..1
    const r = L.rng(13), D = [];
    for (let i = 0; i < 44; i++) {
      const h = r.range(0.5, 9.5), a = r.range(3, 20);
      const z = 1.3 * (h - 5) + 0.55 * (a - 11.5);
      D.push({ u: h / 10, v: a / 20, y: r() < sig(z) ? 1 : 0 });
    }
    const START = { A: { u: 0.8, v: 0.85 }, B: { u: 0.8, v: 0.15 }, k: 10 }; // A above B → "pass" side faces right
    let A = { ...START.A }, B = { ...START.B }, k = START.k, drag = null, anim = 0, geom = null;

    // model from handles: z = k * n·(x − A), n = unit normal (direction rotated +90° from A→B)
    function params() {
      const dx = B.u - A.u, dy = B.v - A.v, len = Math.hypot(dx, dy) || 1e-9;
      const nx = -dy / len, ny = dx / len;
      return { wx: k * nx, wy: k * ny, b: -k * (nx * A.u + ny * A.v) };
    }
    const prob = (P, u, v) => sig(P.wx * u + P.wy * v + P.b);
    const logloss = (P) => D.reduce((s, d) => { const p = clampP(prob(P, d.u, d.v)); return s - (d.y ? Math.log(p) : Math.log(1 - p)); }, 0) / D.length;
    const acc = (P) => D.filter((d) => (prob(P, d.u, d.v) >= 0.5) === !!d.y).length / D.length;

    // the best possible fit (for the readout), found once by gradient descent
    const best = (() => {
      let wx = 0, wy = 0, b = 0;
      for (let i = 0; i < 20000; i++) {
        let gx = 0, gy = 0, gb = 0;
        D.forEach((d) => { const e = sig(wx * d.u + wy * d.v + b) - d.y; gx += e * d.u; gy += e * d.v; gb += e; });
        wx -= gx / D.length; wy -= gy / D.length; b -= gb / D.length;
      }
      return { wx, wy, b };
    })();

    function draw(ctx, wd, ht, c) {
      const narrow = wd < 460;
      const pad = narrow ? { l: 40, r: 12, t: 16, b: 40 } : { l: 50, r: 18, t: 16, b: 42 };
      const ax = L.axes(ctx, wd, ht, c, { x: [0, 10], y: [0, 20], pad, ticks: 5, xLabel: "Hours studied per day", yLabel: "Classes attended (of 20)" });
      const sx = (u) => ax.sx(u * 10), sy = (v) => ax.sy(v * 20);
      geom = { sx, sy, ax, pad };
      const P = params();
      const x0 = pad.l, y0 = pad.t, x1 = wd - pad.r, y1 = ht - pad.b;
      // probability shading, bucketed for speed
      const cell = narrow ? 7 : 8, buckets = new Map();
      for (let px = x0; px < x1; px += cell) {
        for (let py = y0; py < y1; py += cell) {
          const u = ax.sx.invert(px + cell / 2) / 10, v = ax.sy.invert(py + cell / 2) / 20;
          const q = Math.round(prob(P, u, v) * 20);
          if (!buckets.has(q)) buckets.set(q, []);
          buckets.get(q).push(px, py);
        }
      }
      buckets.forEach((arr, q) => {
        const p = q / 20, strength = Math.abs(p - 0.5) * 2;
        ctx.fillStyle = L.alpha(p >= 0.5 ? c.c3 : c.c2, (c.dark ? 0.06 : 0.04) + strength * (c.dark ? 0.3 : 0.26));
        for (let i = 0; i < arr.length; i += 2) ctx.fillRect(arr[i], arr[i + 1], Math.min(cell, x1 - arr[i]), Math.min(cell, y1 - arr[i + 1]));
      });
      // boundary line (extended through the handles), plus 25% / 75% contours
      ctx.save();
      ctx.beginPath(); ctx.rect(x0, y0, x1 - x0, y1 - y0); ctx.clip();
      const dx = B.u - A.u, dy = B.v - A.v, len = Math.hypot(dx, dy) || 1e-9;
      const nx = -dy / len, ny = dx / len;
      const off = Math.log(3) / k; // where p = 75% / 25%
      [[0, c.ink, 2.5, []], [off, L.alpha(c.c3, 0.9), 1.2, [5, 4]], [-off, L.alpha(c.c2, 0.9), 1.2, [5, 4]]].forEach(([o, col, lw, dash]) => {
        const ou = nx * o, ov = ny * o;
        ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.setLineDash(dash);
        ctx.beginPath(); ctx.moveTo(sx(A.u + ou - dx * 20), sy(A.v + ov - dy * 20)); ctx.lineTo(sx(A.u + ou + dx * 20), sy(A.v + ov + dy * 20)); ctx.stroke();
      });
      ctx.setLineDash([]);
      ctx.restore();
      // students
      D.forEach((d) => {
        const X = sx(d.u), Y = sy(d.v);
        ctx.beginPath(); ctx.arc(X, Y, narrow ? 5 : 6, 0, Math.PI * 2);
        ctx.fillStyle = d.y ? c.c3 : c.c2; ctx.fill();
        const wrong = (prob(P, d.u, d.v) >= 0.5) !== !!d.y;
        ctx.strokeStyle = wrong ? c.ink : c.surface; ctx.lineWidth = wrong ? 2.2 : 1.5; ctx.stroke();
      });
      // handles
      [A, B].forEach((H, i) => {
        ctx.beginPath(); ctx.arc(sx(H.u), sy(H.v), drag === i ? 11 : 9, 0, Math.PI * 2);
        ctx.fillStyle = c.ink; ctx.fill(); ctx.strokeStyle = c.surface; ctx.lineWidth = 3; ctx.stroke();
      });
      // label which side is "pass"
      const mu = (A.u + B.u) / 2 + nx * 0.07, mv = (A.v + B.v) / 2 + ny * 0.07;
      ctx.font = `700 12px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillStyle = c.c3;
      ctx.fillText("pass →", L.clamp(sx(mu), x0 + 30, x1 - 30), L.clamp(sy(mv), y0 + 10, y1 - 10));
    }
    const view = L.canvas(cv, draw);

    function update(byUser) {
      const P = params(), ll = logloss(P), a = acc(P);
      setText("lr2-ll", ll.toFixed(3));
      setText("lr2-acc", Math.round(a * 100) + "%");
      setText("lr2-best", logloss(best).toFixed(3));
      setCls("lr2-ll-stat", ll < 0.32, ll > 0.7);
      if (byUser) L.challenge(ch, ll < 0.32);
      view.redraw();
    }
    // turn (wx, wy, b) back into handles + steepness
    function setFromParams(wx, wy, b) {
      const kk = Math.hypot(wx, wy);
      if (kk < 1e-6) return;
      const nx = wx / kk, ny = wy / kk;
      // point on the line closest to the centre of the box (0.5, 0.5)
      const t = -(b / kk) - (nx * 0.5 + ny * 0.5);
      const pu = 0.5 + nx * t, pv = 0.5 + ny * t;
      // direction d such that rotating it +90° gives n: d = (ny, −nx)
      const du = ny, dv = -nx;
      A = { u: pu - du * 0.3, v: pv - dv * 0.3 };
      B = { u: pu + du * 0.3, v: pv + dv * 0.3 };
      k = L.clamp(kk, 2, 40);
      if (kIn) { kIn.value = String(Math.round(k)); L.syncRange(kIn); }
    }
    function train() {
      cancelAnimationFrame(anim);
      let { wx, wy, b } = params(), frame = 0;
      const run = () => {
        const iters = L.reducedMotion() ? 20000 : 250;
        for (let i = 0; i < iters; i++) {
          let gx = 0, gy = 0, gb = 0;
          D.forEach((d) => { const e = sig(wx * d.u + wy * d.v + b) - d.y; gx += e * d.u; gy += e * d.v; gb += e; });
          wx -= gx / D.length; wy -= gy / D.length; b -= gb / D.length;
        }
        setFromParams(wx, wy, b); update(false);
        if (!L.reducedMotion() && ++frame < 80) anim = requestAnimationFrame(run);
      };
      run();
    }
    L.pointer(cv, {
      down(p) {
        if (!geom) return;
        drag = null;
        [A, B].forEach((H, i) => { if (Math.hypot(geom.sx(H.u) - p.x, geom.sy(H.v) - p.y) < 22) drag = i; });
        if (drag !== null) cancelAnimationFrame(anim);
        view.redraw();
      },
      move(p, e, isDown) {
        if (!geom) return;
        if (isDown && drag !== null) {
          const H = drag === 0 ? A : B;
          H.u = L.clamp(geom.ax.sx.invert(p.x) / 10, 0, 1);
          H.v = L.clamp(geom.ax.sy.invert(p.y) / 20, 0, 1);
          if (Math.hypot(A.u - B.u, A.v - B.v) < 0.02) return;
          update(true); return;
        }
        const near = [A, B].some((H) => Math.hypot(geom.sx(H.u) - p.x, geom.sy(H.v) - p.y) < 22);
        cv.style.cursor = near ? "grab" : "default";
      },
      up() { drag = null; view.redraw(); },
    });
    if (kIn) kIn.addEventListener("input", () => { cancelAnimationFrame(anim); k = +kIn.value; update(true); });
    const tb = $("lr2-train"), rs = $("lr2-reset");
    if (tb) tb.addEventListener("click", train);
    if (rs) rs.addEventListener("click", () => {
      cancelAnimationFrame(anim);
      A = { ...START.A }; B = { ...START.B }; k = START.k;
      if (kIn) { kIn.value = String(k); L.syncRange(kIn); }
      update(false);
    });
    update(false);
  })();
})();
