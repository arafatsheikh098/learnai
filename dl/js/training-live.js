/* Lesson: Train a Network Live — from-scratch MLP trained in the browser.
   Decision heatmap (small offscreen grid, scaled up), live network diagram with per-neuron
   thumbnails, and train/test loss curves. */
(function () {
  "use strict";
  const L = window.LearnAI;
  const heatEl = document.getElementById("tl-heat");
  if (!L || !heatEl) return;
  const netEl = document.getElementById("tl-net");
  const lossEl = document.getElementById("tl-loss");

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

  // ---------------- data ----------------
  const N_TRAIN = 200, N_TEST = 100, DOM = 1.25;
  function makeData(kind, n, noise, seed) {
    const r = L.rng(seed), pts = [];
    const jit = noise * 0.35;
    for (let i = 0; i < n; i++) {
      let x, y, l;
      if (kind === "circle") {
        l = i % 2;
        const rad = l ? r() * 0.45 : 0.65 + r() * 0.3, a = r() * Math.PI * 2;
        x = rad * Math.cos(a); y = rad * Math.sin(a);
      } else if (kind === "xor") {
        x = r() * 2 - 1; y = r() * 2 - 1;
        x += x > 0 ? 0.05 : -0.05; y += y > 0 ? 0.05 : -0.05;
        l = x * y > 0 ? 1 : 0;
      } else if (kind === "spiral") {
        l = i % 2;
        const t = Math.floor(i / 2) / (n / 2) + r() * 0.01;
        const rad = 0.08 + t * 0.85, a = t * 2 * Math.PI * 1.35 + (l ? Math.PI : 0);
        x = rad * Math.cos(a); y = rad * Math.sin(a);
      } else {
        l = i % 2;
        x = (l ? 0.45 : -0.45) + r.normal() * 0.2; y = (l ? 0.4 : -0.4) + r.normal() * 0.2;
      }
      x += r.normal() * jit; y += r.normal() * jit;
      pts.push([x, y, l]);
    }
    return pts;
  }

  // ---------------- network (from scratch) ----------------
  function makeNet(sizes, act, seed) {
    const r = L.rng(seed), layers = [];
    for (let l = 1; l < sizes.length; l++) {
      const nin = sizes[l - 1], nout = sizes[l], last = l === sizes.length - 1;
      const W = new Float64Array(nin * nout), b = new Float64Array(nout);
      const s = Math.sqrt((act === "relu" && !last ? 2 : 1) / nin);
      for (let i = 0; i < W.length; i++) W[i] = r.normal() * s;
      if (act === "relu" && !last) b.fill(0.01);
      layers.push({ nin, nout, W, b, gW: new Float64Array(nin * nout), gb: new Float64Array(nout),
        z: new Float64Array(nout), a: new Float64Array(nout), d: new Float64Array(nout) });
    }
    return { sizes, act, layers, input: new Float64Array(2) };
  }
  function forward(net, x, y) {
    const inp = net.input; inp[0] = x; inp[1] = y;
    let prev = inp;
    const n = net.layers.length, tanh = net.act === "tanh";
    for (let l = 0; l < n; l++) {
      const Ly = net.layers[l], last = l === n - 1;
      for (let o = 0; o < Ly.nout; o++) {
        let s = Ly.b[o];
        const off = o * Ly.nin;
        for (let i = 0; i < Ly.nin; i++) s += Ly.W[off + i] * prev[i];
        Ly.z[o] = s;
        Ly.a[o] = last ? 1 / (1 + Math.exp(-s)) : tanh ? Math.tanh(s) : s > 0 ? s : 0;
      }
      prev = Ly.a;
    }
    return prev[0];
  }
  function backward(net, target) {
    const n = net.layers.length, tanh = net.act === "tanh";
    for (let l = n - 1; l >= 0; l--) {
      const Ly = net.layers[l];
      if (l === n - 1) Ly.d[0] = Ly.a[0] - target;
      else {
        const nx = net.layers[l + 1];
        for (let i = 0; i < Ly.nout; i++) {
          let s = 0;
          for (let o = 0; o < nx.nout; o++) s += nx.W[o * nx.nin + i] * nx.d[o];
          const a = Ly.a[i];
          Ly.d[i] = s * (tanh ? 1 - a * a : Ly.z[i] > 0 ? 1 : 0);
        }
      }
      const prev = l ? net.layers[l - 1].a : net.input;
      for (let o = 0; o < Ly.nout; o++) {
        const d = Ly.d[o];
        Ly.gb[o] += d;
        const off = o * Ly.nin;
        for (let i = 0; i < Ly.nin; i++) Ly.gW[off + i] += d * prev[i];
      }
    }
  }
  function applyGrad(net, lr, bs) {
    const k = lr / bs;
    for (const Ly of net.layers) {
      for (let i = 0; i < Ly.W.length; i++) { Ly.W[i] -= k * Ly.gW[i]; Ly.gW[i] = 0; }
      for (let i = 0; i < Ly.nout; i++) { Ly.b[i] -= k * Ly.gb[i]; Ly.gb[i] = 0; }
    }
  }
  const order = new Int32Array(N_TRAIN);
  function epoch(net, data, lr, r) {
    const n = data.length;
    for (let i = 0; i < n; i++) order[i] = i;
    for (let i = n - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); const t = order[i]; order[i] = order[j]; order[j] = t; }
    const BS = 10;
    let k = 0;
    for (let q = 0; q < n; q++) {
      const p = data[order[q]];
      forward(net, p[0], p[1]); backward(net, p[2]);
      if (++k === BS) { applyGrad(net, lr, BS); k = 0; }
    }
    if (k) applyGrad(net, lr, k);
  }
  function evaluate(net, data) {
    let loss = 0, acc = 0;
    for (const p of data) {
      const q = Math.min(1 - 1e-7, Math.max(1e-7, forward(net, p[0], p[1])));
      loss -= p[2] ? Math.log(q) : Math.log(1 - q);
      if ((q > 0.5) === (p[2] === 1)) acc++;
    }
    return { loss: loss / data.length, acc: acc / data.length };
  }
  const paramCount = (net) => net.layers.reduce((s, Ly) => s + Ly.W.length + Ly.nout, 0);

  // ---------------- state ----------------
  const LRS = [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3];
  const ui = {
    play: get("tl-play"), step: get("tl-step"), reset: get("tl-reset"), data: get("tl-data"),
    layers: get("tl-layers"), neurons: get("tl-neurons"), lr: get("tl-lr"), lrOut: get("tl-lr-out"),
    noise: get("tl-noise"), act: get("tl-act"), chal: get("ch-tl"),
  };
  const S = {
    kind: "circle", train: [], test: [], net: null, epoch: 0, playing: false, raf: 0, visible: true,
    hist: { tr: [], te: [], stride: 1, pend: 0 }, seed: 1, rng: L.rng(99), last: null, diverged: false,
  };
  const cfg = () => ({
    layers: ui.layers ? +ui.layers.value : 1,
    neurons: ui.neurons ? +ui.neurons.value : 4,
    lr: LRS[ui.lr ? +ui.lr.value : 3],
    noise: ui.noise ? +ui.noise.value / 100 : 0.1,
    act: ui.act ? ui.act.value : "tanh",
  });

  function regenData() {
    const n = cfg().noise;
    S.train = makeData(S.kind, N_TRAIN, n, 11);
    S.test = makeData(S.kind, N_TEST, n, 23);
  }
  function rebuild(newSeed) {
    if (newSeed) S.seed++;
    const c = cfg();
    const sizes = [2]; for (let i = 0; i < c.layers; i++) sizes.push(c.neurons); sizes.push(1);
    S.net = makeNet(sizes, c.act, S.seed * 7919);
    S.epoch = 0; S.diverged = false;
    S.hist = { tr: [], te: [], stride: 1, pend: 0 };
    S.rng = L.rng(S.seed * 31 + 5);
    record();
    drawAll();
  }
  function record() {
    const tr = evaluate(S.net, S.train), te = evaluate(S.net, S.test);
    S.last = { tr, te };
    if (!isFinite(tr.loss) || isNaN(tr.loss)) S.diverged = true;
    const H = S.hist;
    if (S.epoch % H.stride === 0) {
      H.tr.push(tr.loss); H.te.push(te.loss);
      if (H.tr.length > 600) {      // keep the curve light: halve resolution
        H.tr = H.tr.filter((_, i) => i % 2 === 0); H.te = H.te.filter((_, i) => i % 2 === 0); H.stride *= 2;
      }
    }
  }
  function train(epochs) {
    const lr = cfg().lr;
    for (let e = 0; e < epochs && !S.diverged; e++) {
      epoch(S.net, S.train, lr, S.rng);
      S.epoch++;
      if (e < epochs - 1 && S.epoch % S.hist.stride === 0) {
        const tr = evaluate(S.net, S.train), te = evaluate(S.net, S.test);
        S.hist.tr.push(tr.loss); S.hist.te.push(te.loss);
      }
    }
    record();
  }

  // ---------------- drawing ----------------
  const G = 50, TG = 14;   // main heat grid, per-neuron thumbnail grid
  const heatOff = document.createElement("canvas"); heatOff.width = G; heatOff.height = G;
  const hctx = heatOff.getContext("2d");
  const heatImg = hctx.createImageData(G, G);
  let thumbs = [];         // per hidden layer -> per neuron {off, ctx, img}
  function ensureThumbs() {
    const want = S.net.layers.slice(0, -1).map((Ly) => Ly.nout);
    if (thumbs.length === want.length && thumbs.every((t, i) => t.length === want[i])) return;
    thumbs = want.map((n) => Array.from({ length: n }, () => {
      const off = document.createElement("canvas"); off.width = TG; off.height = TG;
      const ctx = off.getContext("2d");
      return { off, ctx, img: ctx.createImageData(TG, TG) };
    }));
  }
  const toX = (i, n) => -DOM + ((i + 0.5) / n) * 2 * DOM;
  const toY = (j, n) => DOM - ((j + 0.5) / n) * 2 * DOM;

  function paintHeat(c) {
    const A = rgbOf(c.c1) || [47, 111, 223], B = rgbOf(c.c2) || [224, 86, 59], Sf = rgbOf(c.surface) || [255, 255, 255];
    const d = heatImg.data;
    for (let j = 0; j < G; j++) {
      const y = toY(j, G);
      for (let i = 0; i < G; i++) {
        const p = forward(S.net, toX(i, G), y);
        const col = p > 0.5 ? B : A;
        const t = 0.1 + 0.55 * Math.min(1, Math.abs(p - 0.5) * 2);
        const k = (j * G + i) * 4;
        d[k] = Sf[0] + (col[0] - Sf[0]) * t; d[k + 1] = Sf[1] + (col[1] - Sf[1]) * t; d[k + 2] = Sf[2] + (col[2] - Sf[2]) * t; d[k + 3] = 255;
      }
    }
    hctx.putImageData(heatImg, 0, 0);
  }
  function paintThumbs(c) {
    ensureThumbs();
    const A = rgbOf(c.c1) || [47, 111, 223], B = rgbOf(c.c2) || [224, 86, 59], Sf = rgbOf(c.surface) || [255, 255, 255];
    const hidden = S.net.layers.slice(0, -1);
    const vals = hidden.map((Ly) => new Float64Array(Ly.nout * TG * TG));
    const maxAbs = hidden.map((Ly) => new Float64Array(Ly.nout).fill(1e-9));
    for (let j = 0; j < TG; j++) for (let i = 0; i < TG; i++) {
      forward(S.net, toX(i, TG), toY(j, TG));
      hidden.forEach((Ly, l) => {
        for (let o = 0; o < Ly.nout; o++) {
          const v = Ly.a[o];
          vals[l][o * TG * TG + j * TG + i] = v;
          if (Math.abs(v) > maxAbs[l][o]) maxAbs[l][o] = Math.abs(v);
        }
      });
    }
    hidden.forEach((Ly, l) => {
      for (let o = 0; o < Ly.nout; o++) {
        const th = thumbs[l][o], d = th.img.data, norm = S.net.act === "tanh" ? 1 : maxAbs[l][o];
        const mid = S.net.act === "tanh" ? 0 : 0.5;          // ReLU outputs are >= 0: centre the scale
        for (let q = 0; q < TG * TG; q++) {
          let v = vals[l][o * TG * TG + q] / norm;
          if (S.net.act !== "tanh") v = v - mid;
          const col = v > 0 ? B : A;
          const t = Math.min(1, Math.abs(v) * (S.net.act === "tanh" ? 1 : 2)) * 0.8;
          const k = q * 4;
          d[k] = Sf[0] + (col[0] - Sf[0]) * t; d[k + 1] = Sf[1] + (col[1] - Sf[1]) * t; d[k + 2] = Sf[2] + (col[2] - Sf[2]) * t; d[k + 3] = 255;
        }
        th.ctx.putImageData(th.img, 0, 0);
      }
    });
  }

  const heatView = L.canvas(heatEl, (ctx, w, h, c) => {
    if (!S.net) return;
    paintHeat(c);
    const size = Math.min(w - 24, h - 24);
    const ox = (w - size) / 2, oy = (h - size) / 2;
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(heatOff, ox, oy, size, size);
    ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.strokeRect(ox + 0.5, oy + 0.5, size - 1, size - 1);
    const X = (v) => ox + ((v + DOM) / (2 * DOM)) * size, Y = (v) => oy + ((DOM - v) / (2 * DOM)) * size;
    // axes cross
    ctx.strokeStyle = fade(c.ink, 0.12);
    ctx.beginPath(); ctx.moveTo(X(0), oy); ctx.lineTo(X(0), oy + size); ctx.moveTo(ox, Y(0)); ctx.lineTo(ox + size, Y(0)); ctx.stroke();
    const r = size < 320 ? 3 : 3.8;
    ctx.save(); ctx.beginPath(); ctx.rect(ox, oy, size, size); ctx.clip();
    for (const p of S.test) {
      ctx.strokeStyle = p[2] ? c.c2 : c.c1; ctx.lineWidth = 1.8;
      ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), r, 0, Math.PI * 2); ctx.stroke();
    }
    for (const p of S.train) {
      ctx.fillStyle = p[2] ? c.c2 : c.c1; ctx.strokeStyle = c.surface; ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), r, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    }
    ctx.restore();
    if (S.diverged) {
      ctx.fillStyle = fade(c.surface, 0.85); ctx.fillRect(ox, oy + size / 2 - 26, size, 52);
      ctx.fillStyle = c.bad; ctx.font = `700 15px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText("💥 Training blew up! Lower the learning rate.", ox + size / 2, oy + size / 2);
    }
  });

  const netView = netEl ? L.canvas(netEl, (ctx, w, h, c) => {
    if (!S.net) return;
    paintThumbs(c);
    const sizes = S.net.sizes, nL = sizes.length;
    const padX = 26, padY = 22;
    const colX = (l) => padX + ((w - 2 * padX) * l) / (nL - 1);
    const maxN = Math.max(...sizes);
    const gap = (h - 2 * padY) / Math.max(1, maxN);
    const box = Math.max(10, Math.min(24, gap - 4));
    const nodeY = (l, i) => h / 2 + (i - (sizes[l] - 1) / 2) * gap;
    // edges
    for (let l = 1; l < nL; l++) {
      const Ly = S.net.layers[l - 1];
      let mx = 1e-9; for (let i = 0; i < Ly.W.length; i++) mx = Math.max(mx, Math.abs(Ly.W[i]));
      for (let o = 0; o < Ly.nout; o++) for (let i = 0; i < Ly.nin; i++) {
        const wv = Ly.W[o * Ly.nin + i];
        if (!isFinite(wv)) continue;
        ctx.strokeStyle = fade(wv >= 0 ? c.c1 : c.c2, 0.25 + 0.6 * Math.abs(wv) / mx);
        ctx.lineWidth = 0.4 + 3 * Math.abs(wv) / mx;
        ctx.beginPath(); ctx.moveTo(colX(l - 1), nodeY(l - 1, i)); ctx.lineTo(colX(l), nodeY(l, o)); ctx.stroke();
      }
    }
    // nodes
    ctx.imageSmoothingEnabled = true;
    for (let l = 0; l < nL; l++) for (let i = 0; i < sizes[l]; i++) {
      const X = colX(l), Y = nodeY(l, i);
      if (l === 0) {
        ctx.fillStyle = c.surface2; ctx.strokeStyle = c.ink2; ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.arc(X, Y, box / 2, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        ctx.fillStyle = c.ink; ctx.font = `700 ${box > 16 ? 11 : 9}px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(i ? "y" : "x", X, Y + 0.5);
      } else if (l === nL - 1) {
        ctx.drawImage(heatOff, X - box / 2, Y - box / 2, box, box);
        ctx.strokeStyle = c.ink; ctx.lineWidth = 1.5; ctx.strokeRect(X - box / 2, Y - box / 2, box, box);
      } else {
        const th = thumbs[l - 1] && thumbs[l - 1][i];
        if (th) ctx.drawImage(th.off, X - box / 2, Y - box / 2, box, box);
        ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.strokeRect(X - box / 2, Y - box / 2, box, box);
      }
    }
    ctx.fillStyle = c.muted; ctx.font = `600 10px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
    ctx.fillText("input", colX(0), h - 3);
    ctx.fillText("output", colX(nL - 1), h - 3);
    if (nL > 2) ctx.fillText(`${nL - 2} hidden layer${nL > 3 ? "s" : ""} · ${S.net.act}`, (colX(1) + colX(nL - 2)) / 2, h - 3);
  }) : null;

  const lossView = lossEl ? L.canvas(lossEl, (ctx, w, h, c) => {
    const H = S.hist;
    const n = Math.max(2, H.tr.length);
    const rawE = Math.max(10, (n - 1) * H.stride);
    const mag = Math.pow(10, Math.floor(Math.log10(rawE)));
    const maxE = [1, 2, 4, 5, 10].map((k) => k * mag).find((v) => v >= rawE);
    const finite = H.tr.concat(H.te).filter((v) => isFinite(v));
    const ymax = Math.max(0.2, Math.min(2, Math.ceil(Math.max(0.1, ...finite) * 5) / 5));
    const { sx, sy } = L.axes(ctx, w, h, c, { x: [0, maxE], y: [0, ymax], ticks: 4, pad: { l: 38, r: 12, t: 28, b: 30 }, xLabel: "epoch", fmt: (v) => (v >= 10 ? Math.round(v).toString() : +v.toFixed(2)) });
    const line = (arr, col, dash) => {
      ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.setLineDash(dash || []); ctx.beginPath();
      let started = false;
      arr.forEach((v, i) => {
        if (!isFinite(v)) return;
        const X = sx(i * H.stride), Y = sy(Math.min(v, ymax));
        if (!started) { ctx.moveTo(X, Y); started = true; } else ctx.lineTo(X, Y);
      });
      ctx.stroke(); ctx.setLineDash([]);
    };
    line(H.te, c.c2, [5, 4]);
    line(H.tr, c.accent);
    ctx.font = `600 11px ${c.font}`; ctx.textBaseline = "middle"; ctx.textAlign = "left";
    const lx = w - 110;
    ctx.fillStyle = c.accent; ctx.fillRect(lx, 12, 14, 3); ctx.fillStyle = c.ink2; ctx.fillText("train", lx + 18, 14);
    ctx.fillStyle = c.c2; ctx.fillRect(lx + 54, 12, 14, 3); ctx.fillStyle = c.ink2; ctx.fillText("test", lx + 72, 14);
  }) : null;

  function readouts() {
    const set = (id, s) => { const el = get(id); if (el) el.textContent = s; };
    const R = S.last;
    set("tl-epoch", String(S.epoch));
    set("tl-params", String(paramCount(S.net)));
    if (R) {
      const f = (v) => (isFinite(v) ? v.toFixed(3) : "💥");
      set("tl-trloss", f(R.tr.loss)); set("tl-teloss", f(R.te.loss));
      set("tl-tracc", Math.round(R.tr.acc * 100) + "%");
      set("tl-acc", Math.round(R.te.acc * 100) + "%");
      const st = get("tl-acc-stat"); if (st) st.className = "stat " + (R.te.acc >= 0.9 ? "good" : R.te.acc < 0.6 && S.epoch > 50 ? "bad" : "");
      L.challenge(ui.chal, S.kind === "spiral" && R.te.acc >= 0.9 && S.epoch > 0);
    }
  }
  function drawAll() { readouts(); heatView.redraw(); if (netView) netView.redraw(); if (lossView) lossView.redraw(); }

  // ---------------- loop ----------------
  // run as many epochs as fit in a small time budget (adapts to slow phones / fast laptops)
  let perFrame = 3;
  function frame() {
    S.raf = 0;
    if (!S.playing || !S.visible) return;
    const t0 = performance.now();
    train(perFrame);
    const dt = performance.now() - t0;
    perFrame = L.clamp(Math.round(perFrame * (dt > 12 ? 0.7 : dt < 6 ? 1.3 : 1)) || 1, 1, 5);
    if (S.diverged) setPlaying(false);
    // paint synchronously so we don't double-queue rAF
    readouts(); heatView.paintNow(); if (netView) netView.paintNow(); if (lossView) lossView.paintNow();
    if (S.playing) S.raf = requestAnimationFrame(frame);
  }
  function setPlaying(on) {
    S.playing = on;
    if (ui.play) { ui.play.textContent = on ? "⏸ Pause" : "▶ Play"; ui.play.setAttribute("aria-pressed", on ? "true" : "false"); }
    if (on && !S.raf && S.visible) S.raf = requestAnimationFrame(frame);
    if (!on && S.raf) { cancelAnimationFrame(S.raf); S.raf = 0; }
  }
  if ("IntersectionObserver" in window) {
    new IntersectionObserver((ents) => {
      S.visible = ents[0].isIntersecting;
      if (S.visible && S.playing && !S.raf) S.raf = requestAnimationFrame(frame);
      if (!S.visible && S.raf) { cancelAnimationFrame(S.raf); S.raf = 0; }
    }).observe(heatEl);
  }

  // ---------------- wiring ----------------
  if (ui.play) ui.play.addEventListener("click", () => {
    if (S.diverged) rebuild(true);
    if (L.reducedMotion() && !S.playing) {
      // no continuous animation: jump ahead 100 epochs per press
      train(100); drawAll(); return;
    }
    setPlaying(!S.playing);
  });
  if (ui.step) ui.step.addEventListener("click", () => { setPlaying(false); if (S.diverged) rebuild(true); train(1); drawAll(); });
  if (ui.reset) ui.reset.addEventListener("click", () => rebuild(true));
  if (ui.data) ui.data.addEventListener("click", (e) => {
    const b = e.target.closest("button[data-set]");
    if (!b) return;
    S.kind = b.dataset.set;
    L.$$("button[data-set]", ui.data).forEach((o) => { const on = o === b; o.classList.toggle("ghost", !on); o.setAttribute("aria-pressed", on ? "true" : "false"); });
    regenData(); rebuild(true);
  });
  const syncLr = () => { if (ui.lrOut) ui.lrOut.textContent = String(cfg().lr); };
  if (ui.lr) ui.lr.addEventListener("input", () => { syncLr(); if (S.diverged) rebuild(false); });
  [ui.layers, ui.neurons].forEach((el) => el && el.addEventListener("input", () => rebuild(false)));
  if (ui.act) ui.act.addEventListener("change", () => rebuild(false));
  if (ui.noise) ui.noise.addEventListener("input", () => { regenData(); rebuild(false); });

  syncLr();
  regenData();
  rebuild(false);
})();
