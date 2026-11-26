/* Lesson: LeNet → AlexNet → VGG → ResNet.
   Viz 1: four networks drawn layer by layer (shape + parameter count on hover/tap), linked to a timeline.
   Viz 2: plain vs residual stack. Real forward + backward pass with random weights; gradient size per layer. */
(function () {
  "use strict";
  const L = window.LearnAI;
  if (!L) return;
  const get = (id) => document.getElementById(id);
  const nfmt = (x) => Math.round(x).toLocaleString("en-US");
  const short = (x) => (x >= 1e6 ? `${(x / 1e6).toFixed(1)}M` : x >= 1e3 ? `${(x / 1e3).toFixed(1)}k` : String(x));

  /* BUILD-START: pure data builder (also checked in Node) */
  function buildNets() {
    const conv = (k, ci, co) => k * k * ci * co + co;          // with bias
    const convBN = (k, ci, co) => k * k * ci * co + 2 * co;    // no bias, + batch-norm scale & shift
    const fc = (i, o) => i * o + o;
    const C = (name, desc, out, params, extra) => Object.assign({ kind: "conv", name, desc, out, params }, extra || {});
    const F = (name, desc, out, params) => ({ kind: "fc", name, desc, out, params });
    const P = (name, desc, out) => ({ kind: "pool", name, desc, out, params: 0 });

    const lenet = [
      C("C1", "5×5 conv, 6 filters", [28, 28, 6], conv(5, 1, 6)),
      P("S2", "2×2 pooling", [14, 14, 6]),
      C("C3", "5×5 conv, 16 filters", [10, 10, 16], conv(5, 6, 16)),
      P("S4", "2×2 pooling", [5, 5, 16]),
      C("C5", "5×5 conv, 120 filters", [1, 1, 120], conv(5, 16, 120)),
      F("F6", "fully-connected, 84 units", [84], fc(120, 84)),
      F("output", "fully-connected, 10 digits", [10], fc(84, 10)),
    ];
    const alex = [
      C("conv1", "11×11 conv, stride 4, 96 filters", [55, 55, 96], conv(11, 3, 96)),
      P("pool1", "3×3 max-pool, stride 2", [27, 27, 96]),
      C("conv2", "5×5 conv, 256 filters (split over 2 GPUs)", [27, 27, 256], conv(5, 48, 256)),
      P("pool2", "3×3 max-pool, stride 2", [13, 13, 256]),
      C("conv3", "3×3 conv, 384 filters", [13, 13, 384], conv(3, 256, 384)),
      C("conv4", "3×3 conv, 384 filters (split over 2 GPUs)", [13, 13, 384], conv(3, 192, 384)),
      C("conv5", "3×3 conv, 256 filters (split over 2 GPUs)", [13, 13, 256], conv(3, 192, 256)),
      P("pool5", "3×3 max-pool, stride 2", [6, 6, 256]),
      F("fc6", "fully-connected, 4096 units", [4096], fc(6 * 6 * 256, 4096)),
      F("fc7", "fully-connected, 4096 units", [4096], fc(4096, 4096)),
      F("fc8", "fully-connected, 1000 classes", [1000], fc(4096, 1000)),
    ];
    const vgg = [];
    let s = 224, cin = 3;
    [[64, 2], [128, 2], [256, 3], [512, 3], [512, 3]].forEach(([co, n], bi) => {
      for (let i = 0; i < n; i++) { vgg.push(C(`conv${bi + 1}_${i + 1}`, `3×3 conv, ${co} filters`, [s, s, co], conv(3, cin, co))); cin = co; }
      s /= 2;
      vgg.push(P(`pool${bi + 1}`, "2×2 max-pool", [s, s, co]));
    });
    vgg.push(F("fc6", "fully-connected, 4096 units", [4096], fc(7 * 7 * 512, 4096)));
    vgg.push(F("fc7", "fully-connected, 4096 units", [4096], fc(4096, 4096)));
    vgg.push(F("fc8", "fully-connected, 1000 classes", [1000], fc(4096, 1000)));

    const res = [C("conv1", "7×7 conv, stride 2, 64 filters", [112, 112, 64], convBN(7, 3, 64)), P("pool1", "3×3 max-pool, stride 2", [56, 56, 64])];
    s = 56; cin = 64;
    let block = 0;
    [[3, 64], [4, 128], [6, 256], [3, 512]].forEach(([n, wd], si) => {
      for (let b = 0; b < n; b++) {
        const sIn = s, sOut = b === 0 && si > 0 ? s / 2 : s;
        const tag = `conv${si + 2}_x, block ${b + 1}`;
        const sc = b === 0 ? convBN(1, cin, 4 * wd) : 0;
        res.push(C(tag + " (a)", `1×1 conv, ${wd} filters (squeeze)`, [sIn, sIn, wd], convBN(1, cin, wd), { block }));
        res.push(C(tag + " (b)", `3×3 conv${sOut !== sIn ? ", stride 2" : ""}, ${wd} filters`, [sOut, sOut, wd], convBN(3, wd, wd), { block }));
        res.push(C(tag + " (c)", `1×1 conv, ${4 * wd} filters (expand), then + skip`, [sOut, sOut, 4 * wd], convBN(1, wd, 4 * wd) + sc,
          { block, note: sc ? `includes the 1×1 shortcut conv that reshapes the skip (${sc.toLocaleString("en-US")})` : "" }));
        cin = 4 * wd; s = sOut; block++;
      }
    });
    res.push(P("avgpool", "global average pool", [1, 1, 2048]));
    res.push(F("fc", "fully-connected, 1000 classes", [1000], fc(2048, 1000)));

    const nets = [
      { name: "LeNet-5", year: 1998, input: [32, 32, 1], layers: lenet, note: "modern re-implementation" },
      { name: "AlexNet", year: 2012, input: [227, 227, 3], layers: alex },
      { name: "VGG-16", year: 2014, input: [224, 224, 3], layers: vgg },
      { name: "ResNet-50", year: 2015, input: [224, 224, 3], layers: res, note: "params include batch norm" },
    ];
    nets.forEach((n) => {
      n.total = n.layers.reduce((a, l) => a + l.params, 0);
      n.depth = n.layers.filter((l) => l.kind !== "pool").length;
    });
    return nets;
  }
  /* BUILD-END */

  /* SIM-START: plain vs residual gradient flow (also checked in Node) */
  const D = 64, MAXN = 60;
  const ACT = {
    sigmoid: [(z) => 1 / (1 + Math.exp(-z)), (z) => { const s = 1 / (1 + Math.exp(-z)); return s * (1 - s); }],
    tanh: [Math.tanh, (z) => { const t = Math.tanh(z); return 1 - t * t; }],
    relu: [(z) => (z > 0 ? z : 0), (z) => (z > 0 ? 1 : 0)],
  };
  function draws(rng) {
    const W = [];
    for (let l = 0; l < MAXN; l++) { const m = new Float64Array(D * D); for (let i = 0; i < D * D; i++) m[i] = rng.normal(); W.push(m); }
    const x = new Float64Array(D), u = new Float64Array(D);
    for (let i = 0; i < D; i++) x[i] = rng.normal();
    for (let i = 0; i < D; i++) u[i] = rng.normal();
    return { W, x, u };
  }
  // returns G[l] = |dL/dh_l| / |dL/dh_N| for l = 1..N (index 0..N-1)
  function simulate(R, N, act, sigma, residual) {
    const [f, df] = ACT[act];
    const sc = sigma / Math.sqrt(D), br = residual ? 1 / Math.sqrt(N) : 1;
    let h = R.x;
    const Z = [];
    for (let l = 0; l < N; l++) {
      const W = R.W[l], z = new Float64Array(D), nh = new Float64Array(D);
      for (let i = 0; i < D; i++) {
        let s = 0;
        for (let j = 0; j < D; j++) s += W[i * D + j] * h[j];
        z[i] = s * sc;
        nh[i] = residual ? h[i] + br * f(z[i]) : f(z[i]);
      }
      Z.push(z); h = nh;
    }
    const norm = (v) => { let s = 0; for (let i = 0; i < D; i++) s += v[i] * v[i]; return Math.sqrt(s); };
    let g = R.u.slice();
    const top = norm(g);
    const G = new Array(N);
    G[N - 1] = 1;
    for (let l = N - 1; l >= 1; l--) {
      const W = R.W[l], z = Z[l], d = new Float64Array(D), ng = new Float64Array(D);
      for (let i = 0; i < D; i++) d[i] = g[i] * df(z[i]) * sc * br;
      for (let j = 0; j < D; j++) {
        let s = 0;
        for (let i = 0; i < D; i++) s += W[i * D + j] * d[i];
        ng[j] = residual ? g[j] + s : s;
      }
      g = ng;
      G[l - 1] = norm(g) / top;
    }
    let rms = 0; for (let i = 0; i < D; i++) rms += h[i] * h[i];
    return { G, signal: Math.sqrt(rms / D) };
  }
  /* SIM-END */

  // =========================== architecture diagram ===========================
  const nets = buildNets();
  let pick = null;          // {net, idx}
  let focusNet = -1;        // highlighted row (from timeline)
  const arEl = get("ar-canvas");
  let arGeo = null;

  function info() {
    const box = get("ar-info");
    if (!box) return;
    const stat = (label, val) => `<span class="stat">${label} <b>${val}</b></span>`;
    if (!pick) {
      if (focusNet >= 0) {
        const n = nets[focusNet];
        box.innerHTML = stat(n.name, n.year) + stat("weight layers", n.depth) + stat("parameters", nfmt(n.total)) + stat("input", n.input.join("×"));
      } else box.innerHTML = `<span class="stat">Hover or tap a bar to see its output shape and parameter count</span>`;
      return;
    }
    const n = nets[pick.net], l = n.layers[pick.idx];
    const shape = l.out.join("×");
    box.innerHTML = stat(n.name, l.name) + `<span class="stat">${l.desc}</span>` + stat("output", shape) +
      `<span class="stat${l.params ? "" : " good"}">params <b>${nfmt(l.params)}</b>${l.params ? ` (${(100 * l.params / n.total).toFixed(l.params / n.total < 0.01 ? 2 : 1)}% of ${short(n.total)})` : ""}</span>` +
      (l.note ? `<span class="stat">${l.note}</span>` : "");
  }

  const arView = arEl ? L.canvas(arEl, (ctx, w, h, c) => {
    const units = nets.map((n) => n.layers.reduce((a, l) => a + (l.kind === "pool" ? 0.55 : 1), 0));
    const maxU = Math.max(...units);
    const mx = 12, pitch = (w - 2 * mx) / maxU;
    const rowH = (h - 6) / nets.length;
    const maxBar = rowH - 40;
    const geo = [];
    nets.forEach((n, ni) => {
      const y0 = 4 + ni * rowH, mid = y0 + 26 + maxBar / 2;
      if (focusNet === ni || (pick && pick.net === ni)) { ctx.fillStyle = L.alpha(c.accent, 0.07); ctx.fillRect(0, y0, w, rowH - 2); }
      // label
      ctx.fillStyle = c.ink; ctx.font = `700 12.5px ${c.font}`; ctx.textAlign = "left"; ctx.textBaseline = "top";
      const lab = `${n.name} · ${n.year}`;
      ctx.fillText(lab, mx, y0 + 6);
      const lw = ctx.measureText(lab).width;
      ctx.fillStyle = c.muted; ctx.font = `11.5px ${c.font}`;
      ctx.fillText(w < 520 ? `${n.depth} layers · ${short(n.total)}` : `${n.depth} weight layers · ${nfmt(n.total)} params`, mx + lw + 10, y0 + 7);
      // bars
      let u = 0;
      const pos = [];
      n.layers.forEach((l, li) => {
        const span = l.kind === "pool" ? 0.55 : 1;
        const cx = mx + (u + span / 2) * pitch;
        u += span;
        const S = l.out.length === 3 ? l.out[0] : 1, Ch = l.out.length === 3 ? l.out[2] : l.out[0];
        const on = pick && pick.net === ni && pick.idx === li;
        if (l.kind === "pool") {
          const t = Math.max(3, Math.min(6, pitch * 0.45));
          ctx.fillStyle = on ? c.accent : c.c5;
          ctx.beginPath(); ctx.moveTo(cx - t, mid - t * 0.6); ctx.lineTo(cx + t, mid - t * 0.6); ctx.lineTo(cx, mid + t * 0.8); ctx.closePath(); ctx.fill();
          pos.push({ cx, x0: cx - pitch * 0.28, x1: cx + pitch * 0.28 });
          return;
        }
        const hb = maxBar * (0.16 + 0.84 * Math.log2(Math.max(1, S)) / Math.log2(227));
        const bw = Math.max(1.5, pitch * (0.28 + 0.6 * Math.log2(Math.max(2, Ch)) / 12));
        ctx.fillStyle = on ? c.accent : l.kind === "fc" ? L.alpha(c.c4, 0.85) : L.alpha(c.c1, 0.8);
        ctx.fillRect(cx - bw / 2, mid - hb / 2, bw, hb);
        if (on) { ctx.strokeStyle = c.ink; ctx.lineWidth = 1.5; ctx.strokeRect(cx - bw / 2 - 1.5, mid - hb / 2 - 1.5, bw + 3, hb + 3); }
        pos.push({ cx, x0: cx - pitch / 2, x1: cx + pitch / 2, top: mid - hb / 2 });
      });
      // skip arcs over ResNet blocks
      const blocks = {};
      n.layers.forEach((l, li) => { if (l.block != null) (blocks[l.block] = blocks[l.block] || []).push(li); });
      Object.values(blocks).forEach((ids) => {
        const a = pos[ids[0]].x0 + pitch * 0.15, b = pos[ids[ids.length - 1]].x1 - pitch * 0.15;
        const yb = mid - maxBar / 2 - 1;
        ctx.strokeStyle = L.alpha(c.c3, 0.9); ctx.lineWidth = 1.3;
        ctx.beginPath(); ctx.moveTo(a, mid - maxBar * 0.2); ctx.quadraticCurveTo((a + b) / 2, yb - 10, b, mid - maxBar * 0.2); ctx.stroke();
      });
      geo.push({ y0, y1: y0 + rowH, pos });
    });
    arGeo = geo;
  }) : null;

  function setFocus(ni) {
    focusNet = ni;
    L.$$("#ar-timeline button").forEach((b) => b.setAttribute("aria-pressed", +b.dataset.net === ni ? "true" : "false"));
  }
  if (arEl) {
    const hit = (pt) => {
      if (!arGeo) return null;
      const ni = arGeo.findIndex((g) => pt.y >= g.y0 && pt.y < g.y1);
      if (ni < 0) return null;
      let best = -1, bd = Infinity;
      arGeo[ni].pos.forEach((p, i) => { const d = Math.abs(p.cx - pt.x); if (d < bd) { bd = d; best = i; } });
      return bd < 24 ? { net: ni, idx: best } : null;
    };
    const choose = (pt) => {
      const hh = hit(pt);
      if (!hh || (pick && hh.net === pick.net && hh.idx === pick.idx)) return;
      pick = hh; setFocus(hh.net); info(); arView.redraw();
    };
    L.pointer(arEl, { down: choose, move: (pt, e, isDown) => { if (isDown || e.pointerType === "mouse") choose(pt); } });
    L.$$("#ar-timeline button").forEach((b) => b.addEventListener("click", () => {
      const ni = +b.dataset.net;
      pick = null; setFocus(focusNet === ni ? -1 : ni); info(); arView.redraw();
    }));
    info();
  }

  // =========================== plain vs residual ===========================
  const resEl = get("res-canvas");
  if (!resEl) return;
  const ui = { n: get("res-n"), sigma: get("res-sigma"), act: get("res-act") };
  let seed = 1;
  let R = draws(L.rng(seed * 101));
  let out = null;
  let reveal = 1, raf = 0, t0 = 0;

  const sup = (n) => String(n).replace(/-/g, "⁻").replace(/\d/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d]);
  function fmtG(v) {
    if (!isFinite(v)) return "∞";
    if (v === 0) return "0";
    if (v >= 0.01 && v < 1000) return `${v < 1 ? v.toFixed(2) : v < 10 ? v.toFixed(2) : v.toFixed(0)}×`;
    const e = Math.floor(Math.log10(v)), m = v / Math.pow(10, e);
    return `${m.toFixed(1)}×10${sup(e)}`;
  }
  const lg = (v) => Math.log10(Math.max(v, 1e-300));
  const healthy = (v) => v >= 0.1 && v <= 10;

  function blockColour(c, v) {
    if (healthy(v)) return L.alpha(c.good, 0.85);
    if (v < 0.1) return L.alpha(c.good, L.clamp((lg(v) + 8) / 9, 0.03, 0.75));
    return L.alpha(c.bad, L.clamp(0.45 + 0.08 * lg(v), 0.45, 0.95));
  }

  const resView = L.canvas(resEl, (ctx, w, h, c) => {
    if (!out) return;
    const N = out.plain.G.length;
    const lx = w < 520 ? 66 : 80, rx = 14;
    const laneW = w - lx - rx;
    const bw = laneW / N;
    const lanes = [{ y: 50, name: "plain", G: out.plain.G }, { y: 110, name: "residual", G: out.res.G }];
    const cutoff = (1 - reveal) * N;   // blocks with index >= cutoff are revealed
    ctx.font = `600 12px ${c.font}`; ctx.textBaseline = "middle"; ctx.textAlign = "left";
    lanes.forEach((ln, k) => {
      ctx.fillStyle = k ? c.c3 : c.c2;
      ctx.fillText(ln.name, 8, ln.y);
      if (k === 1) {
        // the shortcut lane: one line above, with an on/off ramp into every block
        const yl = ln.y - 19;
        ctx.strokeStyle = L.alpha(c.ink2, 0.55); ctx.lineWidth = 1.4;
        ctx.beginPath(); ctx.moveTo(lx, yl); ctx.lineTo(lx + laneW, yl); ctx.stroke();
        if (bw >= 5) {
          ctx.lineWidth = 1; ctx.beginPath();
          for (let i = 0; i < N; i++) { const x = lx + (i + 0.5) * bw; ctx.moveTo(x - bw * 0.3, yl); ctx.lineTo(x, ln.y - 9); }
          ctx.stroke();
        }
        ctx.fillStyle = c.muted; ctx.font = `10.5px ${c.font}`; ctx.textAlign = "left"; ctx.textBaseline = "bottom";
        ctx.fillText("skip connections (shortcut lane)", lx, yl - 3);
        ctx.font = `600 12px ${c.font}`; ctx.textBaseline = "middle";
      }
      for (let i = 0; i < N; i++) {
        const x = lx + i * bw;
        ctx.fillStyle = c.surface2; ctx.fillRect(x + 0.5, ln.y - 9, Math.max(1, bw - 1.5), 18);
        if (i >= cutoff) { ctx.fillStyle = blockColour(c, ln.G[i]); ctx.fillRect(x + 0.5, ln.y - 9, Math.max(1, bw - 1.5), 18); }
      }
      // pulse
      if (raf && reveal < 1) {
        const i = Math.max(0, Math.min(N - 1, Math.floor(cutoff)));
        const r = L.clamp(4 + 1.5 * lg(ln.G[i]), 1.5, 9);
        ctx.fillStyle = c.accent; ctx.beginPath(); ctx.arc(lx + (cutoff) * bw, ln.y, r, 0, Math.PI * 2); ctx.fill();
      }
    });
    ctx.fillStyle = c.muted; ctx.font = `10.5px ${c.font}`; ctx.textBaseline = "top";
    ctx.textAlign = "left"; ctx.fillText("layer 1", lx, 125);
    ctx.textAlign = "right"; ctx.fillText(`layer ${N} → loss`, lx + laneW, 125);

    // chart
    const all = out.plain.G.concat(out.res.G).map(lg);
    let ymax = Math.max(1, Math.ceil(Math.max(...all)));
    let ymin = Math.min(-2, Math.floor(Math.min(...all)));
    ymin = Math.max(ymin, -60); ymax = Math.min(ymax, 60);
    const span = Math.ceil((ymax - ymin) / 5) * 5;
    ymin = ymax - span;
    const top = 150;
    ctx.save(); ctx.translate(0, top);
    const ch = h - top;
    const A = L.axes(ctx, w, ch, c, {
      x: [1, Math.max(2, N)], y: [ymin, ymax], ticks: 5, pad: { l: 52, r: 14, t: 10, b: 36 },
      xLabel: "layer (gradient flows from right to left)", yLabel: "",
      fmtX: (v) => (Math.abs(v - Math.round(v)) < 0.01 ? String(Math.round(v)) : ""), fmtY: (v) => (Math.round(v) === 0 ? "1" : `10${sup(Math.round(v))}`),
    });
    // healthy band
    const yb1 = A.sy(Math.min(1, ymax)), yb0 = A.sy(Math.max(-1, ymin));
    ctx.fillStyle = L.alpha(c.good, 0.1); ctx.fillRect(A.pad.l, yb1, w - A.pad.l - A.pad.r, yb0 - yb1);
    ctx.fillStyle = c.good; ctx.font = `10.5px ${c.font}`; ctx.textAlign = "right"; ctx.textBaseline = "top";
    ctx.fillText("healthy band: 0.1× to 10×", w - A.pad.r - 4, yb1 + 3);
    const line = (G, col, width) => {
      ctx.strokeStyle = col; ctx.lineWidth = width; ctx.beginPath();
      let started = false;
      for (let i = N - 1; i >= 0; i--) {
        if (i < cutoff) break;
        const X = N > 1 ? A.sx(i + 1) : A.sx(1), Y = A.sy(L.clamp(lg(G[i]), ymin, ymax));
        if (!started) { ctx.moveTo(X, Y); started = true; } else ctx.lineTo(X, Y);
      }
      ctx.stroke();
    };
    line(out.plain.G, c.c2, 2.5);
    line(out.res.G, c.c3, 2.5);
    // label each line at its left end (where they differ most)
    if (cutoff < 1) {
      let yp = A.sy(L.clamp(lg(out.plain.G[0]), ymin, ymax)), yr = A.sy(L.clamp(lg(out.res.G[0]), ymin, ymax));
      if (Math.abs(yp - yr) < 14) { if (yp >= yr) { yp = yr + 14; } else { yr = yp + 14; } }
      ctx.font = `600 11px ${c.font}`; ctx.textAlign = "left"; ctx.textBaseline = "bottom";
      ctx.fillStyle = c.c3; ctx.fillText("residual", A.sx(1) + 6, yr - 4);
      ctx.fillStyle = c.c2; ctx.fillText("plain", A.sx(1) + 6, yp - 4);
    }
    ctx.restore();
    ctx.save(); ctx.translate(13, top + (ch - 36) / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = c.ink2; ctx.font = `12px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText("gradient size", 0, 0); ctx.restore();
  });

  function compute() {
    const N = ui.n ? +ui.n.value : 30, sg = ui.sigma ? +ui.sigma.value : 1, act = ui.act && ACT[ui.act.value] ? ui.act.value : "sigmoid";
    out = { plain: simulate(R, N, act, sg, false), res: simulate(R, N, act, sg, true), N };
    const p1 = out.plain.G[0], r1 = out.res.G[0];
    const set = (id, s) => { const e = get(id); if (e) e.textContent = s; };
    set("res-plain", fmtG(p1)); set("res-res", fmtG(r1)); set("res-ratio", fmtG(r1 / Math.max(p1, 1e-300)).replace(/×$/, "×"));
    const ps = get("res-plain-stat"), rs = get("res-res-stat");
    if (ps) ps.className = "stat " + (healthy(p1) ? "good" : "bad");
    if (rs) rs.className = "stat " + (healthy(r1) ? "good" : "bad");
    L.challenge(get("ch-res"), N >= 50 && healthy(p1));
    resView.redraw();
  }

  const goBtn = get("res-go");
  function stopAnim() { if (raf) cancelAnimationFrame(raf); raf = 0; reveal = 1; if (goBtn) goBtn.textContent = "▶ Send the gradient back"; }
  function frame(t) {
    raf = 0;
    if (!t0) t0 = t;
    reveal = Math.min(1, (t - t0) / 1800);
    if (reveal >= 1) { stopAnim(); resView.redraw(); return; }
    raf = requestAnimationFrame(frame);
    resView.paintNow();
  }
  if (goBtn) goBtn.addEventListener("click", () => {
    if (raf) { stopAnim(); resView.redraw(); return; }
    if (L.reducedMotion()) { reveal = 1; resView.redraw(); return; }
    reveal = 0; t0 = 0; goBtn.textContent = "⏸ Stop";
    raf = requestAnimationFrame(frame);
  });
  const seedBtn = get("res-seed");
  if (seedBtn) seedBtn.addEventListener("click", () => { seed++; R = draws(L.rng(seed * 101)); compute(); });
  [ui.n, ui.sigma].forEach((e) => e && e.addEventListener("input", compute));
  if (ui.act) ui.act.addEventListener("change", compute);
  compute();
})();
