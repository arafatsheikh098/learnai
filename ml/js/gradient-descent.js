/* Lesson 4 · Gradient descent. (1) A ball on loss = (w-3)^2 with a learning-rate
 * slider, step/auto-run and a "fog" mode. (2) A tilted oval valley seen from above
 * with the descent path drawn on contour lines. */
(function () {
  "use strict";
  const L = window.LearnAI;
  if (!L) return;
  const $ = (id) => document.getElementById(id);
  const setText = (id, v) => { const el = $(id); if (el) el.textContent = v; };
  const setCls = (id, good, bad) => { const el = $(id); if (el) { el.classList.toggle("good", !!good); el.classList.toggle("bad", !!bad); } };

  /* ---------------- 1D ---------------- */
  (function oneD() {
    const cv = $("gd1-canvas");
    if (!cv) return;
    const lrIn = $("gd1-lr"), fogIn = $("gd1-fog"), runBtn = $("gd1-run"), ch = $("ch-gd1");
    const W_RANGE = [-2, 8], START = -1;
    const loss = (w) => (w - 3) ** 2, slope = (w) => 2 * (w - 3);
    let w = START, shown = START, steps = 0, trail = [START], timer = 0, tween = 0, state = "ready", geom = null;

    function draw(ctx, wd, ht, c) {
      const narrow = wd < 460;
      const pad = narrow ? { l: 36, r: 10, t: 30, b: 40 } : { l: 46, r: 16, t: 30, b: 42 };
      const fog = fogIn && fogIn.checked;
      const ax = L.axes(ctx, wd, ht, c, { x: W_RANGE, y: [0, 25], pad, ticks: 5, xLabel: "Setting w (e.g. the slope of a line)", yLabel: "Error" });
      geom = ax;
      const { sx, sy } = ax;
      ctx.save();
      ctx.beginPath(); ctx.rect(pad.l, pad.t - 20, wd - pad.l - pad.r, ht - pad.t - pad.b + 20); ctx.clip();
      // the curve (in fog: only near the ball)
      const N = 200;
      ctx.lineWidth = 3; ctx.strokeStyle = c.c4;
      for (let i = 0; i < N; i++) {
        const a = W_RANGE[0] + ((W_RANGE[1] - W_RANGE[0]) * i) / N, b = W_RANGE[0] + ((W_RANGE[1] - W_RANGE[0]) * (i + 1)) / N;
        ctx.globalAlpha = fog ? Math.max(0.04, 1 - Math.abs((a + b) / 2 - shown) / 1.1) : 1;
        ctx.beginPath(); ctx.moveTo(sx(a), sy(loss(a))); ctx.lineTo(sx(b), sy(loss(b))); ctx.stroke();
      }
      ctx.globalAlpha = 1;
      // minimum marker
      if (!fog) {
        ctx.fillStyle = c.good; ctx.font = `600 11px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "top";
        ctx.fillText("bottom", sx(3), sy(0) - 16);
      }
      // trail of past positions with jump arcs
      for (let i = 1; i < trail.length; i++) {
        const a = trail[i - 1], b = trail[i];
        if (Math.abs(a) > 60 || Math.abs(b) > 60) continue;
        const ax0 = sx(a), ay0 = sy(loss(a)), ax1 = sx(b), ay1 = sy(loss(b));
        ctx.strokeStyle = L.alpha(c.c2, 0.55); ctx.lineWidth = 1.5; ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.moveTo(ax0, ay0);
        ctx.quadraticCurveTo((ax0 + ax1) / 2, Math.min(ay0, ay1) - 30, ax1, ay1); ctx.stroke();
        ctx.setLineDash([]);
      }
      trail.forEach((t, i) => {
        if (Math.abs(t) > 60 || i === trail.length - 1) return;
        ctx.fillStyle = L.alpha(c.c2, 0.5); ctx.beginPath(); ctx.arc(sx(t), sy(loss(t)), 3.5, 0, 7); ctx.fill();
      });
      // tangent = "slope under your feet"
      const inView = shown >= W_RANGE[0] - 0.5 && shown <= W_RANGE[1] + 0.5 && loss(shown) < 40;
      if (inView) {
        const X = sx(shown), Y = sy(loss(shown)), s = slope(shown);
        const dw = 0.9;
        ctx.strokeStyle = c.c2; ctx.lineWidth = 2.5;
        ctx.beginPath(); ctx.moveTo(sx(shown - dw), sy(loss(shown) - s * dw)); ctx.lineTo(sx(shown + dw), sy(loss(shown) + s * dw)); ctx.stroke();
        // ball
        ctx.fillStyle = c.c1; ctx.strokeStyle = c.surface; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(X, Y - 9, 9, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        // arrow showing the next step
        if (state !== "diverged" && Math.abs(s) > 0.02) {
          const lr = lrIn ? +lrIn.value : 0.1, nx = shown - lr * s;
          const X2 = sx(L.clamp(nx, W_RANGE[0], W_RANGE[1]));
          ctx.strokeStyle = c.ink2; ctx.fillStyle = c.ink2; ctx.lineWidth = 1.5;
          const yA = Math.max(pad.t - 12, Y - 34);
          ctx.beginPath(); ctx.moveTo(X, yA); ctx.lineTo(X2, yA); ctx.stroke();
          const dir = Math.sign(X2 - X) || 1;
          ctx.beginPath(); ctx.moveTo(X2, yA); ctx.lineTo(X2 - dir * 7, yA - 4); ctx.lineTo(X2 - dir * 7, yA + 4); ctx.fill();
        }
      }
      ctx.restore();
      if (state === "diverged" || !inView) {
        ctx.fillStyle = c.bad; ctx.font = `700 ${narrow ? 14 : 16}px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText("💥 Flew off the curve! The learning rate is too big.", wd / 2, ht / 2 - 20);
      }
      if (fog) {
        ctx.fillStyle = c.muted; ctx.font = `12px ${c.font}`; ctx.textAlign = "right"; ctx.textBaseline = "middle";
        ctx.fillText("🌫 fog: you only feel the ground nearby", wd - pad.r, 15);
      }
    }
    const view = L.canvas(cv, draw);

    function readout() {
      setText("gd1-steps", String(steps));
      setText("gd1-w", Math.abs(w) > 1e4 ? "huge" : w.toFixed(3));
      setText("gd1-loss", loss(w) > 1e6 ? "huge" : loss(w).toFixed(4));
      setText("gd1-slope", Math.abs(slope(w)) > 1e6 ? "huge" : slope(w).toFixed(3));
      setText("gd1-status", state);
      setCls("gd1-loss-stat", loss(w) < 0.01, loss(w) > 30);
      setCls("gd1-status-stat", state === "at the bottom", state === "diverged" || state === "bouncing");
      view.redraw();
    }

    function stop() { clearInterval(timer); timer = 0; if (runBtn) runBtn.textContent = "▶ Auto run"; }

    function step() {
      if (state === "diverged" || state === "at the bottom") return false;
      const lr = lrIn ? +lrIn.value : 0.1;
      const prev = w;
      w = w - lr * slope(w);
      steps++;
      trail.push(w);
      if (trail.length > 40) trail.shift();
      const d0 = Math.abs(prev - 3), d1 = Math.abs(w - 3);
      if (d1 > 40) state = "diverged";
      else if (loss(w) < 0.01) state = "at the bottom";
      else if (Math.abs(d1 - d0) < 1e-9) state = "bouncing";
      else if (d1 > d0) state = "getting worse";
      else if (Math.sign(prev - 3) !== Math.sign(w - 3)) state = "zig-zagging";
      else state = "going down";
      if (state === "at the bottom") L.challenge(ch, steps <= 4 && trail[0] === START);
      // tween the ball
      cancelAnimationFrame(tween);
      if (L.reducedMotion() || state === "diverged") { shown = w; readout(); }
      else {
        const from = shown, to = w, t0 = performance.now();
        const anim = (now) => {
          const t = Math.min(1, (now - t0) / 220);
          shown = L.lerp(from, to, t); view.redraw();
          if (t < 1) tween = requestAnimationFrame(anim);
        };
        tween = requestAnimationFrame(anim);
        readout();
      }
      return !(state === "diverged" || state === "at the bottom" || steps >= 80);
    }

    function reset(at) {
      stop(); cancelAnimationFrame(tween);
      w = shown = at; steps = 0; trail = [at]; state = "ready"; readout();
    }

    L.pointer(cv, {
      down(p) {
        if (!geom) return;
        const nw = L.clamp(geom.sx.invert(p.x), W_RANGE[0] + 0.1, W_RANGE[1] - 0.1);
        reset(Math.round(nw * 10) / 10);
      },
    });
    const on = (id, fn) => { const el = $(id); if (el) el.addEventListener("click", fn); };
    on("gd1-step", () => { stop(); step(); });
    on("gd1-run", () => {
      if (timer) { stop(); return; }
      if (state === "diverged" || state === "at the bottom") reset(START);
      if (runBtn) runBtn.textContent = "⏸ Pause";
      timer = setInterval(() => { if (!step()) stop(); }, L.reducedMotion() ? 120 : 380);
    });
    on("gd1-reset", () => reset(START));
    if (lrIn) lrIn.addEventListener("input", () => view.redraw());
    if (fogIn) fogIn.addEventListener("change", () => view.redraw());
    readout();
  })();

  /* ---------------- 2D ---------------- */
  (function twoD() {
    const cv = $("gd2-canvas");
    if (!cv) return;
    const lrIn = $("gd2-lr"), runBtn = $("gd2-run"), ch = $("ch-gd2");
    const TH = Math.PI / 6, CO = Math.cos(TH), SI = Math.sin(TH), A1 = 1, A2 = 6;
    const START = { x: -3.5, y: 2.5 };
    const rot = (x, y) => [CO * x + SI * y, -SI * x + CO * y];
    const loss = (x, y) => { const [p, q] = rot(x, y); return 0.5 * (A1 * p * p + A2 * q * q); };
    const grad = (x, y) => { const [p, q] = rot(x, y); const gp = A1 * p, gq = A2 * q; return [CO * gp - SI * gq, SI * gp + CO * gq]; };
    let path = [{ ...START }], timer = 0, state = "ready", geom = null, fromDefault = true;

    function draw(ctx, wd, ht, c) {
      const unit = Math.min((wd - 20) / 10, (ht - 20) / 9);
      const cx = wd / 2, cy = ht / 2;
      const X = (x) => cx + x * unit, Y = (y) => cy - y * unit;
      geom = { unit, cx, cy };
      // filled contours, outer to inner
      const levels = [60, 40, 25, 15, 8, 4, 2, 1, 0.4, 0.1];
      levels.forEach((lv, i) => {
        const rp = Math.sqrt((2 * lv) / A1) * unit, rq = Math.sqrt((2 * lv) / A2) * unit;
        ctx.beginPath(); ctx.ellipse(cx, cy, rp, rq, -TH, 0, Math.PI * 2);
        ctx.fillStyle = L.alpha(c.c4, (c.dark ? 0.05 : 0.04) + i * 0.012); ctx.fill();
        ctx.strokeStyle = L.alpha(c.c4, 0.55); ctx.lineWidth = 1; ctx.stroke();
        if (i < 6 && wd > 360) {
          ctx.fillStyle = c.muted; ctx.font = `10px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
          const lx = cx + Math.cos(-TH + Math.PI / 2) * rq, ly = cy + Math.sin(-TH + Math.PI / 2) * rq;
          ctx.fillText(String(lv), lx, ly);
        }
      });
      // minimum
      ctx.strokeStyle = c.good; ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.moveTo(cx - 6, cy - 6); ctx.lineTo(cx + 6, cy + 6); ctx.moveTo(cx + 6, cy - 6); ctx.lineTo(cx - 6, cy + 6); ctx.stroke();
      // path
      ctx.save();
      ctx.beginPath(); ctx.rect(0, 0, wd, ht); ctx.clip();
      ctx.strokeStyle = c.c2; ctx.lineWidth = 2;
      ctx.beginPath();
      path.forEach((p, i) => { const px = X(L.clamp(p.x, -1e3, 1e3)), py = Y(L.clamp(p.y, -1e3, 1e3)); if (i) ctx.lineTo(px, py); else ctx.moveTo(px, py); });
      ctx.stroke();
      path.forEach((p, i) => {
        ctx.beginPath(); ctx.arc(X(p.x), Y(p.y), i === path.length - 1 ? 7 : 3.5, 0, Math.PI * 2);
        ctx.fillStyle = i === 0 ? c.ink : i === path.length - 1 ? c.c1 : c.c2; ctx.fill();
        if (i === path.length - 1) { ctx.strokeStyle = c.surface; ctx.lineWidth = 2; ctx.stroke(); }
      });
      ctx.restore();
      ctx.fillStyle = c.ink2; ctx.font = `12px ${c.font}`; ctx.textAlign = "right"; ctx.textBaseline = "bottom";
      ctx.fillText("✕ = lowest error", wd - 10, ht - 8);
      if (state === "diverged") {
        ctx.fillStyle = c.bad; ctx.font = `700 15px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText("💥 Zig-zagged out of the valley!", wd / 2, 40);
      }
    }
    const view = L.canvas(cv, draw);

    function readout() {
      const p = path[path.length - 1], l = loss(p.x, p.y);
      setText("gd2-steps", String(path.length - 1));
      setText("gd2-loss", l > 1e6 ? "huge" : l.toFixed(4));
      setText("gd2-status", state);
      setCls("gd2-loss-stat", l < 0.01, l > 60);
      setCls("gd2-status-stat", state === "at the bottom", state === "diverged");
      view.redraw();
    }
    function stop() { clearInterval(timer); timer = 0; if (runBtn) runBtn.textContent = "▶ Auto run"; }
    function step() {
      if (state === "diverged" || state === "at the bottom") return false;
      const lr = lrIn ? +lrIn.value : 0.05;
      const p = path[path.length - 1], g = grad(p.x, p.y);
      const n = { x: p.x - lr * g[0], y: p.y - lr * g[1] };
      path.push(n);
      const l = loss(n.x, n.y);
      if (l > 400 || !isFinite(l)) state = "diverged";
      else if (l < 0.01) state = "at the bottom";
      else state = l > loss(p.x, p.y) ? "getting worse" : "going down";
      if (state === "at the bottom") L.challenge(ch, fromDefault && path.length - 1 <= 20);
      readout();
      return !(state === "diverged" || state === "at the bottom" || path.length > 150);
    }
    function reset(start, isDefault) {
      stop(); path = [{ ...start }]; state = "ready"; fromDefault = isDefault; readout();
    }
    L.pointer(cv, {
      down(p) {
        if (!geom) return;
        const x = L.clamp((p.x - geom.cx) / geom.unit, -6, 6), y = L.clamp((geom.cy - p.y) / geom.unit, -4.4, 4.4);
        reset({ x, y }, false);
      },
    });
    const on = (id, fn) => { const el = $(id); if (el) el.addEventListener("click", fn); };
    on("gd2-step", () => { stop(); step(); });
    on("gd2-run", () => {
      if (timer) { stop(); return; }
      if (state === "diverged" || state === "at the bottom") reset(path[0], fromDefault);
      if (runBtn) runBtn.textContent = "⏸ Pause";
      timer = setInterval(() => { if (!step()) stop(); }, L.reducedMotion() ? 60 : 180);
    });
    on("gd2-reset", () => reset(START, true));
    if (lrIn) lrIn.addEventListener("input", () => { if (path.length > 1) reset(path[0], fromDefault); });
    readout();
  })();
})();
