/* Lesson: Optimizers — SGD, Momentum, RMSProp and Adam race across a 2D loss landscape. */
(function () {
  "use strict";
  const L = window.LearnAI;
  const canvasEl = document.getElementById("opt-canvas");
  if (!L || !canvasEl) return;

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

  // ---------------- landscapes ----------------
  const RC = Math.cos(0.5), RS = Math.sin(0.5);
  const SURF = {
    ravine: {
      f: (x, y) => { const u = RC * x + RS * y, v = -RS * x + RC * y; return 0.1 * u * u + 2 * v * v; },
      dom: { x: [-4, 4], y: [-2.6, 2.6] }, min: [0, 0], start: [-3.2, 1.6], tol: 0.1,
    },
    bumpy: {
      f: (x, y) => 0.1 * (x * x + 1.5 * y * y) - 0.45 * Math.exp(-((x + 1.7) ** 2 + (y - 0.9) ** 2) / 0.35) - 0.5 * Math.exp(-(x * x + y * y) / 1.2),
      dom: { x: [-4, 4], y: [-2.6, 2.6] }, min: [0, 0], start: [-3.4, 1.8], tol: 0.1, dip: [-1.52, 0.78],
    },
    banana: {
      f: (x, y) => ((1 - x) ** 2 + 8 * (y - x * x) ** 2) / 4,
      dom: { x: [-2, 2], y: [-1, 3] }, min: [1, 1], start: [-1.5, 2], tol: 0.1,
    },
  };
  function grad(f, x, y) {
    const h = 1e-5;
    return [(f(x + h, y) - f(x - h, y)) / (2 * h), (f(x, y + h) - f(x, y - h)) / (2 * h)];
  }

  // ---------------- optimizers (PyTorch conventions) ----------------
  const OPTS = [
    { id: "sgd", name: "SGD", col: "c2" },
    { id: "mom", name: "Momentum", col: "c1" },
    { id: "rms", name: "RMSProp", col: "c3" },
    { id: "adam", name: "Adam", col: "c4" },
  ];
  function makeRunner(kind, start, seed) {
    return { kind, x: start[0], y: start[1], m: [0, 0], v: [0, 0], t: 0, trail: [[start[0], start[1]]], reached: -1, diverged: false, rng: L.rng(seed) };
  }
  function stepRunner(r, f, lr, noise, surf) {
    if (r.diverged) return;
    const g = grad(f, r.x, r.y);
    if (noise > 0) { g[0] += r.rng.normal() * noise; g[1] += r.rng.normal() * noise; }
    r.t++;
    if (r.kind === "sgd") { r.x -= lr * g[0]; r.y -= lr * g[1]; }
    else if (r.kind === "mom") {
      r.m[0] = 0.9 * r.m[0] + g[0]; r.m[1] = 0.9 * r.m[1] + g[1];
      r.x -= lr * r.m[0]; r.y -= lr * r.m[1];
    } else if (r.kind === "rms") {
      for (let i = 0; i < 2; i++) r.v[i] = 0.9 * r.v[i] + 0.1 * g[i] * g[i];
      r.x -= (lr * g[0]) / (Math.sqrt(r.v[0]) + 1e-8); r.y -= (lr * g[1]) / (Math.sqrt(r.v[1]) + 1e-8);
    } else {
      for (let i = 0; i < 2; i++) { r.m[i] = 0.9 * r.m[i] + 0.1 * g[i]; r.v[i] = 0.999 * r.v[i] + 0.001 * g[i] * g[i]; }
      const b1 = 1 - Math.pow(0.9, r.t), b2 = 1 - Math.pow(0.999, r.t);
      r.x -= (lr * (r.m[0] / b1)) / (Math.sqrt(r.v[0] / b2) + 1e-8);
      r.y -= (lr * (r.m[1] / b1)) / (Math.sqrt(r.v[1] / b2) + 1e-8);
    }
    if (!isFinite(r.x) || !isFinite(r.y) || Math.abs(r.x) > 40 || Math.abs(r.y) > 40) { r.diverged = true; return; }
    r.trail.push([r.x, r.y]);
    if (r.reached < 0 && Math.hypot(r.x - surf.min[0], r.y - surf.min[1]) < surf.tol) r.reached = r.t;
  }

  // ---------------- state ----------------
  const MAX_STEPS = 300;
  const ui = {
    run: get("opt-run"), reset: get("opt-reset"), surface: get("opt-surface"), lr: get("opt-lr"), lrOut: get("opt-lr-out"),
    noise: get("opt-noise"), legend: get("opt-legend"), chal: get("ch-opt"),
  };
  const lrVal = () => 0.005 * Math.pow(10, (2 * (ui.lr ? +ui.lr.value : 50)) / 100);
  const S = { surfKey: ui.surface ? ui.surface.value : "ravine", start: null, runners: [], step: 0, raf: 0, running: false, show: { sgd: true, mom: true, rms: true, adam: true }, cache: null };
  S.start = SURF[S.surfKey].start.slice();

  function resetRace() {
    stop();
    const noise = ui.noise ? +ui.noise.value / 100 : 0;
    S.runners = OPTS.map((o, i) => makeRunner(o.id, S.start, 17 + i * 101 + Math.round(noise * 10)));
    S.step = 0;
    paintStats();
    view.redraw();
  }
  function stop() { if (S.raf) cancelAnimationFrame(S.raf); S.raf = 0; S.running = false; if (ui.run) ui.run.textContent = "▶ Race!"; }

  // ---------------- background: shaded bands + marching-squares contour lines ----------------
  function buildCache(w, h, c) {
    const surf = SURF[S.surfKey], f = surf.f, D = surf.dom;
    const GW = Math.max(40, Math.min(160, Math.round(w / 5))), GH = Math.max(30, Math.round((GW * h) / w));
    const vals = new Float64Array((GW + 1) * (GH + 1));
    for (let j = 0; j <= GH; j++) for (let i = 0; i <= GW; i++) {
      vals[j * (GW + 1) + i] = f(D.x[0] + ((D.x[1] - D.x[0]) * i) / GW, D.y[1] - ((D.y[1] - D.y[0]) * j) / GH);
    }
    const sorted = Array.from(vals).sort((a, b) => a - b);
    const NL = 14;
    // levels spaced by quantile so every landscape gets nicely spread rings
    const levels = [];
    for (let k = 1; k <= NL; k++) levels.push(sorted[Math.floor((sorted.length - 1) * Math.pow(k / (NL + 1), 1.6))]);
    const rank = (v) => { let k = 0; while (k < NL && v > levels[k]) k++; return k / NL; };
    // filled bands on an offscreen canvas
    const off = document.createElement("canvas"); off.width = GW; off.height = GH;
    const octx = off.getContext("2d"), img = octx.createImageData(GW, GH);
    const Sf = rgbOf(c.surface) || [255, 255, 255], Ik = rgbOf(c.ink) || [0, 0, 0];
    for (let j = 0; j < GH; j++) for (let i = 0; i < GW; i++) {
      const v = vals[j * (GW + 1) + i];
      const t = (c.dark ? 0.03 : 0.02) + (c.dark ? 0.22 : 0.32) * rank(v);
      const k = (j * GW + i) * 4;
      img.data[k] = Sf[0] + (Ik[0] - Sf[0]) * t; img.data[k + 1] = Sf[1] + (Ik[1] - Sf[1]) * t; img.data[k + 2] = Sf[2] + (Ik[2] - Sf[2]) * t; img.data[k + 3] = 255;
    }
    octx.putImageData(img, 0, 0);
    // contour segments in grid coordinates
    const segs = [];
    const V = (i, j) => vals[j * (GW + 1) + i];
    for (const lv of levels) {
      for (let j = 0; j < GH; j++) for (let i = 0; i < GW; i++) {
        const a = V(i, j), b = V(i + 1, j), cc = V(i + 1, j + 1), d = V(i, j + 1);
        const pts = [];
        const edge = (p, q, x0, y0, x1, y1) => { if ((p > lv) !== (q > lv)) { const t = (lv - p) / (q - p); pts.push([x0 + (x1 - x0) * t, y0 + (y1 - y0) * t]); } };
        edge(a, b, i, j, i + 1, j); edge(b, cc, i + 1, j, i + 1, j + 1); edge(d, cc, i, j + 1, i + 1, j + 1); edge(a, d, i, j, i, j + 1);
        if (pts.length >= 2) segs.push(pts[0][0], pts[0][1], pts[1][0], pts[1][1]);
        if (pts.length === 4) segs.push(pts[2][0], pts[2][1], pts[3][0], pts[3][1]);
      }
    }
    return { key: `${S.surfKey}|${w}|${h}|${c.dark}|${c.surface}`, off, segs, GW, GH };
  }

  let mapFns = null;
  const view = L.canvas(canvasEl, (ctx, w, h, c) => {
    const surf = SURF[S.surfKey], D = surf.dom;
    const key = `${S.surfKey}|${w}|${h}|${c.dark}|${c.surface}`;
    if (!S.cache || S.cache.key !== key) S.cache = buildCache(w, h, c);
    const C = S.cache;
    const X = (x) => ((x - D.x[0]) / (D.x[1] - D.x[0])) * w;
    const Y = (y) => ((D.y[1] - y) / (D.y[1] - D.y[0])) * h;
    mapFns = { X, Y, inv: (px, py) => [D.x[0] + (px / w) * (D.x[1] - D.x[0]), D.y[1] - (py / h) * (D.y[1] - D.y[0])] };
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(C.off, 0, 0, w, h);
    ctx.strokeStyle = fade(c.ink, 0.22); ctx.lineWidth = 1;
    ctx.beginPath();
    const sx = w / C.GW, sy = h / C.GH;
    for (let k = 0; k < C.segs.length; k += 4) { ctx.moveTo(C.segs[k] * sx, C.segs[k + 1] * sy); ctx.lineTo(C.segs[k + 2] * sx, C.segs[k + 3] * sy); }
    ctx.stroke();

    if (surf.dip) {
      ctx.fillStyle = c.ink2; ctx.font = `600 11px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "top";
      ctx.fillText("side dip", X(surf.dip[0]), Y(surf.dip[1]) + 10);
    }

    // trails
    S.runners.forEach((r, i) => {
      const o = OPTS[i];
      if (!S.show[o.id]) return;
      const col = c[o.col];
      ctx.strokeStyle = col; ctx.lineWidth = 2.5; ctx.lineJoin = "round";
      ctx.beginPath();
      r.trail.forEach(([x, y], k) => { if (k) ctx.lineTo(X(x), Y(y)); else ctx.moveTo(X(x), Y(y)); });
      ctx.stroke();
      const [hx, hy] = r.trail[r.trail.length - 1];
      ctx.fillStyle = col; ctx.strokeStyle = c.surface; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(L.clamp(X(hx), -20, w + 20), L.clamp(Y(hy), -20, h + 20), 5.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    });

    // goal star (on top of trails)
    star(ctx, X(surf.min[0]), Y(surf.min[1]), 11, c.c5, c.ink);

    // start point
    const s0 = S.start;
    ctx.fillStyle = c.ink; ctx.strokeStyle = c.surface; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.arc(X(s0[0]), Y(s0[1]), 7, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.fillStyle = c.ink; ctx.font = `700 12px ${c.font}`; ctx.textAlign = "left"; ctx.textBaseline = "bottom";
    ctx.fillText("start", X(s0[0]) + 9, Y(s0[1]) - 4);
  });

  function star(ctx, cx, cy, r, fill, stroke) {
    ctx.beginPath();
    for (let k = 0; k < 10; k++) {
      const a = -Math.PI / 2 + (k * Math.PI) / 5, rr = k % 2 ? r * 0.45 : r;
      ctx.lineTo(cx + rr * Math.cos(a), cy + rr * Math.sin(a));
    }
    ctx.closePath(); ctx.fillStyle = fill; ctx.fill(); ctx.strokeStyle = stroke; ctx.lineWidth = 1.2; ctx.stroke();
  }

  // ---------------- readouts + challenge ----------------
  function paintStats() {
    const f = SURF[S.surfKey].f;
    const stepEl = get("opt-step"); if (stepEl) stepEl.textContent = String(S.step);
    S.runners.forEach((r, i) => {
      const el = get("st-" + OPTS[i].id);
      if (!el) return;
      const b = el.querySelector("b");
      let txt, cls = "stat";
      if (r.diverged) { txt = "💥 flew off"; cls += " bad"; }
      else if (r.reached >= 0) { txt = `★ in ${r.reached}`; cls += " good"; }
      else if (S.step >= MAX_STEPS) { txt = `stuck (loss ${f(r.x, r.y).toFixed(2)})`; cls += " bad"; }
      else txt = `loss ${f(r.x, r.y).toFixed(2)}`;
      if (b) b.textContent = txt;
      el.className = cls;
    });
    if (S.step >= MAX_STEPS && S.surfKey === "bumpy") {
      const [sgd, mom, , adam] = S.runners;
      L.challenge(ui.chal, adam.reached >= 0 && mom.reached >= 0 && sgd.reached < 0 && !sgd.diverged);
    }
  }

  // ---------------- animation ----------------
  const STEPS_PER_FRAME = 2;
  function advance(n) {
    const surf = SURF[S.surfKey], lr = lrVal(), noise = ui.noise ? (+ui.noise.value / 100) * 1.5 : 0;
    for (let k = 0; k < n && S.step < MAX_STEPS; k++) { S.runners.forEach((r) => stepRunner(r, surf.f, lr, noise, surf)); S.step++; }
  }
  function frame() {
    S.raf = 0;
    advance(STEPS_PER_FRAME);
    paintStats(); view.paintNow();
    if (S.step < MAX_STEPS && S.running) S.raf = requestAnimationFrame(frame);
    else stop();
  }
  function race() {
    if (S.running) { stop(); return; }
    if (S.step >= MAX_STEPS) resetRace();
    if (L.reducedMotion()) { advance(MAX_STEPS); paintStats(); view.redraw(); return; }
    S.running = true;
    if (ui.run) ui.run.textContent = "⏸ Pause";
    S.raf = requestAnimationFrame(frame);
  }

  // ---------------- wiring ----------------
  if (ui.run) ui.run.addEventListener("click", race);
  if (ui.reset) ui.reset.addEventListener("click", resetRace);
  if (ui.surface) ui.surface.addEventListener("change", () => { S.surfKey = ui.surface.value; S.start = SURF[S.surfKey].start.slice(); S.cache = null; resetRace(); });
  const syncLr = () => { if (ui.lrOut) ui.lrOut.textContent = lrVal() < 0.1 ? lrVal().toFixed(3) : lrVal().toFixed(2); };
  if (ui.lr) ui.lr.addEventListener("input", () => { syncLr(); resetRace(); });
  if (ui.noise) ui.noise.addEventListener("input", resetRace);
  if (ui.legend) ui.legend.addEventListener("change", (e) => {
    const cb = e.target.closest("input[data-opt]");
    if (!cb) return;
    S.show[cb.dataset.opt] = cb.checked; view.redraw();
  });
  L.pointer(canvasEl, {
    down(p) { if (!mapFns) return; S.start = mapFns.inv(p.x, p.y); resetRace(); },
    move(p, e, isDown) { if (isDown && mapFns) { S.start = mapFns.inv(p.x, p.y); resetRace(); } },
  });
  // pause when scrolled away
  if ("IntersectionObserver" in window) {
    new IntersectionObserver((ents) => { if (!ents[0].isIntersecting && S.running) stop(); }).observe(canvasEl);
  }

  syncLr();
  resetRace();
})();
