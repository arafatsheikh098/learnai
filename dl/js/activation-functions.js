/* Lesson: Activation Functions — function explorer with slope probe + XOR before/after demo. */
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
  const fmt = (v, d = 3) => (Math.abs(v) < 5e-4 && d >= 3 ? "0" : v.toFixed(d)).replace("-", "−");

  // ======================= Viz 1: function explorer =======================
  const gelu = (x) => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
  const FN = {
    step:    { name: "Step",       f: (x) => (x > 0 ? 1 : 0),          d: () => 0 },
    sigmoid: { name: "Sigmoid",    f: (x) => L.sigmoid(x),             d: (x) => { const s = L.sigmoid(x); return s * (1 - s); } },
    tanh:    { name: "Tanh",       f: Math.tanh,                       d: (x) => 1 - Math.tanh(x) ** 2 },
    relu:    { name: "ReLU",       f: (x) => Math.max(0, x),           d: (x) => (x > 0 ? 1 : 0) },
    leaky:   { name: "Leaky ReLU", f: (x) => (x > 0 ? x : 0.1 * x),    d: (x) => (x > 0 ? 1 : 0.1) },
    gelu:    { name: "GELU",       f: gelu,                            d: (x) => (gelu(x + 1e-4) - gelu(x - 1e-4)) / 2e-4 },
  };
  const actCanvas = get("act-canvas");
  const probe = get("probe-x");
  const pick = get("act-pick");
  const chAct = get("ch-act");
  let current = "sigmoid";
  let px = probe ? +probe.value : 1;
  let actView = null;
  let lastAxes = null;

  if (actCanvas) {
    actView = L.canvas(actCanvas, (ctx, w, h, c) => {
      const small = w < 520;
      const ax = L.axes(ctx, w, h, c, { x: [-6, 6], y: [-2, 4], ticks: 6, pad: { l: 36, r: 14, t: 16, b: 34 }, xLabel: "input z (the weighted sum)" });
      lastAxes = ax;
      const { sx, sy } = ax;
      // zero lines
      ctx.strokeStyle = c.muted; ctx.lineWidth = 1; ctx.globalAlpha = 0.7;
      ctx.beginPath(); ctx.moveTo(sx(-6), sy(0)); ctx.lineTo(sx(6), sy(0)); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(sx(0), sy(-2)); ctx.lineTo(sx(0), sy(4)); ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.save();
      ctx.beginPath(); ctx.rect(sx(-6), sy(4), sx(6) - sx(-6), sy(-2) - sy(4)); ctx.clip();
      const plot = (fn, col, lw) => {
        ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.beginPath();
        const N = 300;
        for (let i = 0; i <= N; i++) {
          const xv = -6 + (12 * i) / N;
          let yv = fn.f(xv);
          if (fn === FN.step && i > 0) {           // draw vertical jump cleanly
            const prev = fn.f(-6 + (12 * (i - 1)) / N);
            if (prev !== yv) ctx.lineTo(sx(xv), sy(prev));
          }
          if (i === 0) ctx.moveTo(sx(xv), sy(yv)); else ctx.lineTo(sx(xv), sy(yv));
        }
        ctx.stroke();
      };
      Object.keys(FN).forEach((k) => { if (k !== current) plot(FN[k], fade(c.muted, 0.35), 1.2); });
      plot(FN[current], c.accent, 3);

      // probe
      const fn = FN[current];
      const yv = fn.f(px), slope = fn.d(px);
      ctx.setLineDash([5, 5]); ctx.strokeStyle = c.ink2; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(sx(px), sy(-2)); ctx.lineTo(sx(px), sy(4)); ctx.stroke(); ctx.setLineDash([]);
      // tangent
      const span = 1.4;
      ctx.strokeStyle = c.c2; ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.moveTo(sx(px - span), sy(yv - slope * span)); ctx.lineTo(sx(px + span), sy(yv + slope * span)); ctx.stroke();
      ctx.restore();
      ctx.fillStyle = c.c2; ctx.strokeStyle = c.surface; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(sx(px), sy(L.clamp(yv, -2, 4)), 6, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      // label bubble
      const label = `f = ${fmt(yv)}   slope = ${fmt(slope)}`;
      ctx.font = `600 12px ${c.font}`;
      const tw = ctx.measureText(label).width + 14;
      let bx = sx(px) + 10, by = sy(L.clamp(yv, -2, 4)) - 34;
      if (bx + tw > w - 6) bx = sx(px) - tw - 10;
      if (by < 4) by = sy(L.clamp(yv, -2, 4)) + 12;
      ctx.fillStyle = c.surface2; ctx.strokeStyle = c.line; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.rect(bx, by, tw, 22); ctx.fill(); ctx.stroke();
      ctx.fillStyle = c.ink; ctx.textAlign = "left"; ctx.textBaseline = "middle";
      ctx.fillText(label, bx + 7, by + 11);
      // function name
      ctx.font = `700 14px ${c.font}`; ctx.fillStyle = c.accent; ctx.textAlign = "right"; ctx.textBaseline = "top";
      ctx.fillText(fn.name, w - 18, 20);
    });

    L.pointer(actCanvas, {
      down(p) { setProbeFromPx(p.x); },
      move(p, e, isDown) { if (isDown) setProbeFromPx(p.x); },
    });
  }
  function setProbeFromPx(X) {
    if (!lastAxes) return;
    px = Math.round(L.clamp(lastAxes.sx.invert(X), -6, 6) * 10) / 10;
    if (probe) { probe.value = px; L.syncRange(probe); }
    updateAct();
  }
  function updateAct() {
    const fn = FN[current];
    const yv = fn.f(px), slope = fn.d(px);
    const set = (id, v) => { const el = get(id); if (el) el.textContent = v; };
    set("a-name", fn.name); set("a-x", fmt(px, 1)); set("a-y", fmt(yv)); set("a-slope", fmt(slope));
    const st = get("a-slope-stat");
    if (st) st.className = "stat " + (slope < 0.01 ? "bad" : slope > 0.5 ? "good" : "");
    if (current === "sigmoid" && slope < 0.01) L.challenge(chAct, true);
    if (actView) actView.redraw();
  }
  if (probe) probe.addEventListener("input", () => { px = +probe.value; updateAct(); });
  if (pick) {
    pick.addEventListener("click", (e) => {
      const b = e.target.closest("button[data-fn]");
      if (!b) return;
      current = b.dataset.fn;
      L.$$("button[data-fn]", pick).forEach((o) => {
        const on = o === b;
        o.classList.toggle("ghost", !on);
        o.setAttribute("aria-pressed", on ? "true" : "false");
      });
      updateAct();
    });
  }
  updateAct();

  // ======================= Viz 2: XOR before/after =======================
  const linCanvas = get("xor-lin"), netCanvas = get("xor-net");
  if (!linCanvas || !netCanvas) return;
  const actSel = get("xor-act");
  const chXor = get("ch-xor");
  const DOM = [-0.5, 1.5];
  const pts = (() => {
    const r = L.rng(5), P = [];
    [[0, 0, 0], [1, 1, 0], [0, 1, 1], [1, 0, 1]].forEach(([cx, cy, l]) => {
      for (let i = 0; i < 8; i++) P.push([cx + r.normal() * 0.09, cy + r.normal() * 0.09, l]);
    });
    return P;
  })();
  const ACT = {
    tanh: [Math.tanh, (z, a) => 1 - a * a],
    relu: [(z) => (z > 0 ? z : 0), (z) => (z > 0 ? 1 : 0)],
    none: [(z) => z, () => 1],
  };
  const MAX_STEPS = 1500, LR = 1.0;

  function initNet(seed) {
    const r = L.rng(seed);
    return { W: [r.normal(), r.normal(), r.normal(), r.normal()], b: [r.normal() * 0.5, r.normal() * 0.5], V: [r.normal(), r.normal()], c: 0 };
  }
  function netOut(n, kind, x, y) {
    const f = ACT[kind][0];
    const h0 = f(n.W[0] * x + n.W[1] * y + n.b[0]), h1 = f(n.W[2] * x + n.W[3] * y + n.b[1]);
    return L.sigmoid(n.V[0] * h0 + n.V[1] * h1 + n.c);
  }
  function stepNet(n, kind) {
    const [f, df] = ACT[kind];
    const g = { W: [0, 0, 0, 0], b: [0, 0], V: [0, 0], c: 0 };
    for (const [x, y, t] of pts) {
      const z = [n.W[0] * x + n.W[1] * y + n.b[0], n.W[2] * x + n.W[3] * y + n.b[1]];
      const hh = [f(z[0]), f(z[1])];
      const o = L.sigmoid(n.V[0] * hh[0] + n.V[1] * hh[1] + n.c);
      const d = o - t;
      g.c += d;
      for (let j = 0; j < 2; j++) {
        g.V[j] += d * hh[j];
        const dz = d * n.V[j] * df(z[j], hh[j]);
        g.W[2 * j] += dz * x; g.W[2 * j + 1] += dz * y; g.b[j] += dz;
      }
    }
    const N = pts.length;
    for (let i = 0; i < 4; i++) n.W[i] -= (LR * g.W[i]) / N;
    for (let j = 0; j < 2; j++) { n.b[j] -= (LR * g.b[j]) / N; n.V[j] -= (LR * g.V[j]) / N; }
    n.c -= (LR * g.c) / N;
  }
  function initLin(seed) { const r = L.rng(seed + 100); return { w: [r.normal(), r.normal()], b: r.normal() * 0.3 }; }
  const linOut = (m, x, y) => L.sigmoid(m.w[0] * x + m.w[1] * y + m.b);
  function stepLin(m) {
    let g0 = 0, g1 = 0, gb = 0;
    for (const [x, y, t] of pts) { const d = linOut(m, x, y) - t; g0 += d * x; g1 += d * y; gb += d; }
    const N = pts.length;
    m.w[0] -= (LR * g0) / N; m.w[1] -= (LR * g1) / N; m.b -= (LR * gb) / N;
  }
  const accuracy = (fn) => pts.reduce((a, [x, y, t]) => a + ((fn(x, y) > 0.5 ? 1 : 0) === t ? 1 : 0), 0) / pts.length;

  // find a starting seed that the chosen activation can actually solve (some starts get stuck)
  let seedBase = 1;
  let kind = actSel ? actSel.value : "tanh";
  let net = null, lin = null, steps = 0, raf = 0;
  function findSeed(kind) {
    if (kind === "none") return seedBase;
    for (let s = seedBase; s < seedBase + 40; s++) {
      const n = initNet(s);
      for (let i = 0; i < MAX_STEPS; i++) stepNet(n, kind);
      if (accuracy((x, y) => netOut(n, kind, x, y)) === 1) return s;
    }
    return seedBase;
  }


  let solvedBendy = false;
  function reset(newSeed) {
    stop();
    if (newSeed) seedBase += 7;
    net = initNet(findSeed(kind));
    lin = initLin(seedBase);
    steps = 0;
    refresh();
  }

  // heatmap rendering on a small offscreen grid, scaled up
  const G = 48;
  function makeHeat() {
    const off = document.createElement("canvas"); off.width = G; off.height = G;
    return { off, octx: off.getContext("2d"), img: null };
  }
  const heatLin = makeHeat(), heatNet = makeHeat();
  function paintHeat(heat, fn, c) {
    const A = rgbOf(c.c1) || [47, 111, 223], B = rgbOf(c.c2) || [224, 86, 59], S = rgbOf(c.surface) || [255, 255, 255];
    if (!heat.img) heat.img = heat.octx.createImageData(G, G);
    const d = heat.img.data;
    for (let j = 0; j < G; j++) {
      for (let i = 0; i < G; i++) {
        const x = DOM[0] + ((i + 0.5) / G) * (DOM[1] - DOM[0]);
        const y = DOM[1] - ((j + 0.5) / G) * (DOM[1] - DOM[0]);
        const p = fn(x, y);
        const col = p > 0.5 ? B : A;
        const t = Math.min(1, Math.abs(p - 0.5) * 2) * 0.5 + 0.08;
        const k = (j * G + i) * 4;
        d[k] = S[0] + (col[0] - S[0]) * t; d[k + 1] = S[1] + (col[1] - S[1]) * t; d[k + 2] = S[2] + (col[2] - S[2]) * t; d[k + 3] = 255;
      }
    }
    heat.octx.putImageData(heat.img, 0, 0);
  }
  function drawPanel(ctx, w, h, c, heat, fn, title) {
    if (!net || !lin) return;
    const size = Math.min(w - 20, h - 20);
    const ox = (w - size) / 2, oy = (h - size) / 2 + 6;
    paintHeat(heat, fn, c);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(heat.off, ox, oy, size, size);
    ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.strokeRect(ox, oy, size, size);
    const X = (v) => ox + ((v - DOM[0]) / (DOM[1] - DOM[0])) * size;
    const Y = (v) => oy + size - ((v - DOM[0]) / (DOM[1] - DOM[0])) * size;
    const R = 3.2;
    for (const [x, y, t] of pts) {
      ctx.fillStyle = t ? c.c2 : c.c1; ctx.strokeStyle = c.surface; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(X(x), Y(y), R + 1.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      const ok = (fn(x, y) > 0.5 ? 1 : 0) === t;
      if (!ok) { ctx.strokeStyle = c.ink; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(X(x), Y(y), R + 4, 0, Math.PI * 2); ctx.stroke(); }
    }
    ctx.fillStyle = c.ink2; ctx.font = `600 11px ${c.font}`; ctx.textAlign = "right"; ctx.textBaseline = "bottom";
    ctx.fillText(title, ox + size - 4, oy + size - 4);
  }
  const linView = L.canvas(linCanvas, (ctx, w, h, c) => drawPanel(ctx, w, h, c, heatLin, (x, y) => linOut(lin, x, y), "one straight cut"));
  const netView = L.canvas(netCanvas, (ctx, w, h, c) => drawPanel(ctx, w, h, c, heatNet, (x, y) => netOut(net, kind, x, y), kind === "none" ? "no bends" : "2 hidden · " + kind));

  function refresh() {
    const la = accuracy((x, y) => linOut(lin, x, y));
    const na = accuracy((x, y) => netOut(net, kind, x, y));
    const set = (id, v) => { const el = get(id); if (el) el.textContent = v; };
    set("x-step", steps === 0 ? "0 (before)" : steps >= MAX_STEPS ? `${steps} (done)` : String(steps));
    set("x-lin", Math.round(la * 100) + "%");
    set("x-net", Math.round(na * 100) + "%");
    const ns = get("x-net-stat"); if (ns) ns.className = "stat " + (na === 1 ? "good" : steps >= MAX_STEPS ? "bad" : "");
    const ls = get("x-lin-stat"); if (ls) ls.className = "stat " + (steps >= MAX_STEPS ? "bad" : "");
    if (kind !== "none" && na === 1) solvedBendy = true;
    if (solvedBendy && kind === "none" && steps >= MAX_STEPS && na < 1) L.challenge(chXor, true);
    linView.redraw(); netView.redraw();
  }
  function tick() {
    raf = 0;
    const per = 12;
    for (let i = 0; i < per && steps < MAX_STEPS; i++) { stepNet(net, kind); stepLin(lin); steps++; }
    refresh();
    if (steps < MAX_STEPS) raf = requestAnimationFrame(tick);
  }
  function stop() { if (raf) cancelAnimationFrame(raf); raf = 0; }
  function train() {
    if (steps >= MAX_STEPS) { net = initNet(findSeed(kind)); lin = initLin(seedBase); steps = 0; }
    if (L.reducedMotion()) {
      while (steps < MAX_STEPS) { stepNet(net, kind); stepLin(lin); steps++; }
      refresh(); return;
    }
    if (!raf) raf = requestAnimationFrame(tick);
  }
  const tb = get("xor-train"), rb = get("xor-reset");
  if (tb) tb.addEventListener("click", train);
  if (rb) rb.addEventListener("click", () => reset(true));
  if (actSel) actSel.addEventListener("change", () => { kind = actSel.value; reset(false); });
  reset(false);
})();
