/* Lesson: Dropout, BatchNorm & friends — dropout network, simulated train/val curves, BatchNorm histograms. */
(function () {
  "use strict";
  const L = window.LearnAI;
  if (!L) return;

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
  function fade(col, a) { const p = rgbOf(col); return p ? `rgba(${p[0]},${p[1]},${p[2]},${a})` : L.alpha(col, a); }
  const get = (id) => document.getElementById(id);
  const set = (id, s) => { const el = get(id); if (el) el.textContent = s; };

  // ======================= Viz 1: dropout =======================
  (function dropout() {
    const el = get("drop-canvas");
    if (!el) return;
    const pEl = get("drop-p"), chal = get("ch-drop");
    const SIZES = [4, 6, 6, 2];
    const STAR = { layer: 1, i: 2 };
    const rnd = L.rng(7);
    let mask = SIZES.map((n) => new Array(n).fill(1));
    let testMode = false, steps = 0, starOut = 0, tallyP = null;
    let raf = 0, lastT = 0, auto = false, fadeT = 1, fadeStart = 0;
    const p = () => (pEl ? +pEl.value : 0.3);

    function newMask() {
      mask = SIZES.map((n, l) => new Array(n).fill(1).map(() => (l === 0 || l === SIZES.length - 1 ? 1 : rnd() < p() ? 0 : 1)));
      // never drop an entire layer (keeps the picture sensible)
      for (let l = 1; l < SIZES.length - 1; l++) if (!mask[l].some(Boolean)) mask[l][Math.floor(rnd() * SIZES[l])] = 1;
    }
    function trainStep() {
      testMode = false;
      if (tallyP !== p()) { tallyP = p(); steps = 0; starOut = 0; }
      newMask(); steps++;
      if (!mask[STAR.layer][STAR.i]) starOut++;
      fadeStart = performance.now(); fadeT = 0;
      if (!raf) raf = requestAnimationFrame(loop);
      update();
    }
    function update() {
      const hidden = SIZES.slice(1, -1).reduce((a, b) => a + b, 0);
      const on = mask.slice(1, -1).reduce((a, m) => a + m.filter(Boolean).length, 0);
      set("drop-steps", String(steps));
      set("drop-on", testMode ? `${hidden} / ${hidden} (test)` : `${on} / ${hidden}`);
      set("drop-scale", testMode || p() === 0 ? "× 1 (no scaling)" : `× ${(1 / (1 - p())).toFixed(2)}`);
      set("drop-star", steps ? `${starOut} of ${steps} steps (${Math.round((100 * starOut) / steps)}%)` : "–");
      L.challenge(chal, Math.abs(p() - 0.5) < 0.001 && steps >= 10);
      view.redraw();
    }
    function loop(t) {
      raf = 0;
      fadeT = L.reducedMotion() ? 1 : Math.min(1, (performance.now() - fadeStart) / 350);
      if (auto && t - lastT > 750) { lastT = t; trainStep(); return; }
      view.paintNow();
      if (auto || fadeT < 1) raf = requestAnimationFrame(loop);
    }

    const view = L.canvas(el, (ctx, w, h, c) => {
      const nL = SIZES.length, padX = w < 520 ? 34 : 70, padY = 34;
      const X = (l) => padX + ((w - 2 * padX) * l) / (nL - 1);
      const Y = (l, i) => padY + ((h - 2 * padY) * (i + 0.5)) / SIZES[l];
      const R = Math.min(16, (h - 2 * padY) / 14);
      const alive = (l, i) => testMode || mask[l][i];
      for (let l = 1; l < nL; l++) for (let i = 0; i < SIZES[l - 1]; i++) for (let j = 0; j < SIZES[l]; j++) {
        const on = alive(l - 1, i) && alive(l, j);
        ctx.strokeStyle = on ? fade(c.accent, 0.45) : fade(c.line, 0.5 * (1 - fadeT) + 0.15);
        ctx.lineWidth = on ? 1.4 : 0.8;
        if (!on) ctx.setLineDash([2, 4]);
        ctx.beginPath(); ctx.moveTo(X(l - 1) + R, Y(l - 1, i)); ctx.lineTo(X(l) - R, Y(l, j)); ctx.stroke();
        ctx.setLineDash([]);
      }
      for (let l = 0; l < nL; l++) for (let i = 0; i < SIZES[l]; i++) {
        const on = alive(l, i), x = X(l), y = Y(l, i);
        const star = l === STAR.layer && i === STAR.i;
        ctx.fillStyle = on ? (l === 0 ? c.surface2 : c.accentSoft) : c.surface;
        ctx.strokeStyle = on ? (star ? c.c5 : c.accent) : c.line; ctx.lineWidth = star ? 3 : 2;
        ctx.globalAlpha = on ? 1 : 0.55 + 0.45 * (1 - fadeT);
        ctx.beginPath(); ctx.arc(x, y, R, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        ctx.globalAlpha = 1;
        if (!on) {
          ctx.strokeStyle = c.bad; ctx.lineWidth = 2.2; const k = R * 0.55;
          ctx.beginPath(); ctx.moveTo(x - k, y - k); ctx.lineTo(x + k, y + k); ctx.moveTo(x + k, y - k); ctx.lineTo(x - k, y + k); ctx.stroke();
        } else if (star) {
          ctx.font = `${Math.round(R * 1.1)}px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText("⭐", x, y + 1);
        }
      }
      ctx.fillStyle = c.muted; ctx.font = `600 11px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
      ["input", "hidden 1", "hidden 2", "output"].forEach((s, l) => ctx.fillText(s, X(l), h - 6));
      ctx.textBaseline = "top"; ctx.fillStyle = testMode ? c.good : c.ink2; ctx.font = `700 12px ${c.font}`;
      ctx.fillText(testMode ? "TEST TIME: every neuron plays" : steps ? `TRAINING step ${steps}` : "Press \"Next training step\"", w / 2, 8);
    });

    const stepB = get("drop-step"), autoB = get("drop-auto"), testB = get("drop-test");
    if (stepB) stepB.addEventListener("click", trainStep);
    if (autoB) autoB.addEventListener("click", () => {
      auto = !auto;
      autoB.textContent = auto ? "⏸ Stop" : "▶ Auto";
      if (auto && L.reducedMotion()) { auto = false; autoB.textContent = "▶ Auto"; for (let k = 0; k < 10; k++) trainStep(); return; }
      if (auto) { lastT = 0; if (!raf) raf = requestAnimationFrame(loop); }
    });
    if (testB) testB.addEventListener("click", () => { testMode = true; auto = false; if (autoB) autoB.textContent = "▶ Auto"; update(); });
    if (pEl) pEl.addEventListener("input", () => { if (tallyP !== null && tallyP !== p()) { steps = 0; starOut = 0; tallyP = p(); } update(); });
    if ("IntersectionObserver" in window) new IntersectionObserver((e) => { if (!e[0].isIntersecting && auto) { auto = false; if (autoB) autoB.textContent = "▶ Auto"; } }).observe(el);
    update();
  })();

  // ======================= Viz 2: simulated train / validation curves =======================
  (function curves() {
    const el = get("curve-canvas");
    if (!el) return;
    const opt = { drop: get("opt-drop"), wd: get("opt-wd"), es: get("opt-es") };
    const chal = get("ch-curves");
    const E = 100, PATIENCE = 8;
    let run = null, shown = 0, raf = 0;

    function simulate() {
      const d = opt.drop && opt.drop.checked, wd = opt.wd && opt.wd.checked, es = opt.es && opt.es.checked;
      let tau = 10, trF = 0.03, vaF = 0.3, k = 0.0065, nTr = 0.008;
      const t0 = 15, L0 = 1.0;
      if (d) { tau *= 1.5; trF += 0.15; vaF -= 0.03; k *= 0.2; nTr = 0.02; }
      if (wd) { tau *= 1.1; trF += 0.1; vaF -= 0.02; k *= 0.3; }
      const r = L.rng(42 + (d ? 1 : 0) + (wd ? 2 : 0));
      const tr = [], va = [];
      for (let t = 0; t <= E; t++) {
        const base = Math.exp(-t / tau);
        tr.push(Math.max(0.005, trF + (L0 - trF) * base + r.normal() * nTr * (0.4 + base)));
        va.push(Math.max(0.01, vaF + (L0 - vaF) * base + k * Math.max(0, t - t0) + r.normal() * 0.012));
      }
      let best = 0, stop = E;
      for (let t = 1; t <= E; t++) {
        if (va[t] < va[best]) best = t;
        if (es && t - best >= PATIENCE) { stop = t; break; }
      }
      if (!es) { best = -1; }
      return { tr, va, stop, best, es };
    }
    const view = L.canvas(el, (ctx, w, h, c) => {
      const { sx, sy } = L.axes(ctx, w, h, c, { x: [0, E], y: [0, 1], ticks: 5, pad: { l: 40, r: 14, t: 30, b: 34 }, xLabel: "epoch", yLabel: "loss" });
      // legend
      ctx.font = `600 11px ${c.font}`; ctx.textBaseline = "middle"; ctx.textAlign = "left";
      const lx = w - 190;
      ctx.fillStyle = c.c1; ctx.fillRect(lx, 12, 16, 3); ctx.fillStyle = c.ink2; ctx.fillText("training", lx + 20, 14);
      ctx.fillStyle = c.c2; ctx.fillRect(lx + 82, 12, 16, 3); ctx.fillStyle = c.ink2; ctx.fillText("validation", lx + 102, 14);
      if (!run) {
        ctx.fillStyle = c.muted; ctx.font = `14px ${c.font}`; ctx.textAlign = "center";
        ctx.fillText("Choose options, then press \"Train 100 epochs\"", (sx(0) + sx(E)) / 2, (sy(0) + sy(1)) / 2);
        return;
      }
      const upto = Math.min(shown, run.stop);
      // gap shading
      ctx.fillStyle = fade(c.c2, 0.12);
      ctx.beginPath();
      for (let t = 0; t <= upto; t++) ctx.lineTo(sx(t), sy(Math.min(1, run.va[t])));
      for (let t = upto; t >= 0; t--) ctx.lineTo(sx(t), sy(Math.min(1, run.tr[t])));
      ctx.closePath(); ctx.fill();
      const line = (arr, col) => {
        ctx.strokeStyle = col; ctx.lineWidth = 2.5; ctx.beginPath();
        for (let t = 0; t <= upto; t++) { const X = sx(t), Y = sy(Math.min(1, arr[t])); if (t) ctx.lineTo(X, Y); else ctx.moveTo(X, Y); }
        ctx.stroke();
      };
      line(run.tr, c.c1); line(run.va, c.c2);
      // target line
      ctx.strokeStyle = c.c3; ctx.setLineDash([4, 4]); ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(sx(0), sy(0.3)); ctx.lineTo(sx(E), sy(0.3)); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = c.c3; ctx.font = `11px ${c.font}`; ctx.textAlign = "left"; ctx.textBaseline = "bottom"; ctx.fillText("goal 0.30", sx(0) + 4, sy(0.3) - 2);
      if (run.es && shown >= run.stop) {
        ctx.fillStyle = fade(c.muted, 0.12); ctx.fillRect(sx(run.stop), sy(1), sx(E) - sx(run.stop), sy(0) - sy(1));
        ctx.fillStyle = c.muted; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.font = `600 12px ${c.font}`;
        if (run.stop < E - 10) ctx.fillText("stopped early ✋", (sx(run.stop) + sx(E)) / 2, sy(0.85));
        ctx.strokeStyle = c.ink; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.moveTo(sx(run.best), sy(0)); ctx.lineTo(sx(run.best), sy(1)); ctx.stroke(); ctx.setLineDash([]);
        ctx.fillStyle = c.ink; ctx.textAlign = "left"; ctx.textBaseline = "top";
        ctx.fillText(`best (epoch ${run.best})`, sx(run.best) + 4, sy(1) + 2);
      }
    });
    function readouts() {
      if (!run) return;
      const done = shown >= run.stop;
      const last = Math.min(shown, run.stop);
      const keepVa = run.es && done ? run.va[run.best] : run.va[last];
      set("cv-ep", done ? String(run.stop) : String(last));
      set("cv-tr", run.tr[last].toFixed(3));
      set("cv-va", keepVa.toFixed(3) + (run.es && done ? " (best epoch)" : ""));
      set("cv-gap", (run.va[last] - run.tr[last]).toFixed(3));
      const st = get("cv-va-stat"); if (st) st.className = "stat " + (done ? (keepVa < 0.3 ? "good" : "bad") : "");
      if (done) L.challenge(chal, keepVa < 0.3);
    }
    function frame() {
      raf = 0;
      shown += 2;
      readouts(); view.paintNow();
      if (shown < run.stop) raf = requestAnimationFrame(frame);
    }
    function start() {
      if (raf) cancelAnimationFrame(raf);
      raf = 0;
      run = simulate(); shown = 0;
      if (L.reducedMotion()) { shown = E; readouts(); view.redraw(); return; }
      raf = requestAnimationFrame(frame);
    }
    const b = get("curve-run");
    if (b) b.addEventListener("click", start);
    Object.values(opt).forEach((cb) => cb && cb.addEventListener("change", () => { if (run) start(); }));
  })();

  // ======================= Viz 3: BatchNorm histogram =======================
  (function batchnorm() {
    const el = get("bn-canvas");
    if (!el) return;
    const ins = { mu: get("bn-mu"), sd: get("bn-sd"), g: get("bn-g"), b: get("bn-b") };
    const chal = get("ch-bn");
    const r = L.rng(3);
    const Z = Array.from({ length: 400 }, () => r.normal());
    const val = (k, d) => (ins[k] ? +ins[k].value : d);
    function data() {
      const mu = val("mu", 4), sd = val("sd", 2.5), g = val("g", 1), b = val("b", 0);
      const before = Z.map((z) => mu + sd * z);
      const m = before.reduce((a, v) => a + v, 0) / before.length;
      const v = before.reduce((a, x) => a + (x - m) ** 2, 0) / before.length;
      const after = before.map((x) => g * ((x - m) / Math.sqrt(v + 1e-5)) + b);
      return { before, after, g, b };
    }
    const stats = (arr) => { const m = arr.reduce((a, v) => a + v, 0) / arr.length; return { m, s: Math.sqrt(arr.reduce((a, x) => a + (x - m) ** 2, 0) / arr.length) }; };
    const view = L.canvas(el, (ctx, w, h, c) => {
      const D = data();
      const lo = -8, hi = 14, bins = 66, bw = (hi - lo) / bins;
      const hist = (arr) => { const hh = new Array(bins).fill(0); arr.forEach((x) => { const k = Math.floor((x - lo) / bw); if (k >= 0 && k < bins) hh[k]++; }); return hh; };
      const hb = hist(D.before), ha = hist(D.after);
      const ymax = Math.max(10, ...hb, ...ha);
      const { sx, sy } = L.axes(ctx, w, h, c, { x: [lo, hi], y: [0, ymax], ticks: 11, pad: { l: 14, r: 12, t: 28, b: 30 }, fmt: (v) => (Math.abs(v - Math.round(v)) < 1e-6 && Math.round(v) % 2 === 0 ? String(Math.round(v)).replace("-", "−") : "") });
      const draw = (hh, col) => {
        ctx.fillStyle = fade(col, 0.55); ctx.strokeStyle = col; ctx.lineWidth = 1;
        hh.forEach((v, k) => { if (!v) return; const x0 = sx(lo + k * bw), x1 = sx(lo + (k + 1) * bw); ctx.fillRect(x0, sy(v), x1 - x0 - 0.5, sy(0) - sy(v)); });
      };
      draw(hb, c.c2); draw(ha, c.c1);
      ctx.font = `600 11px ${c.font}`; ctx.textBaseline = "middle"; ctx.textAlign = "left";
      ctx.fillStyle = c.c2; ctx.fillRect(16, 12, 12, 8); ctx.fillStyle = c.ink2; ctx.fillText("before BatchNorm", 32, 16);
      ctx.fillStyle = c.c1; ctx.fillRect(150, 12, 12, 8); ctx.fillStyle = c.ink2; ctx.fillText("after (γ, β applied)", 166, 16);
    });
    function update() {
      const D = data(), s0 = stats(D.before), s1 = stats(D.after);
      const f = (v) => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2).replace("-", "−");
      set("bn-m0", f(s0.m)); set("bn-s0", f(s0.s)); set("bn-m1", f(s1.m)); set("bn-s1", f(s1.s));
      L.challenge(chal, Math.abs(s1.m - 2) < 0.05 && Math.abs(s1.s - 0.5) < 0.03);
      view.redraw();
    }
    Object.values(ins).forEach((i) => i && i.addEventListener("input", update));
    update();
  })();
})();
