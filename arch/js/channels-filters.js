/* Lesson: Channels & 3D Filters.
   Viz 1: RGB picture -> 3 channel grids -> each times its filter slice -> summed (+bias) into ONE map.
   Viz 2: C_out filters -> C_out maps stacked into a 3D block, with a live parameter count. */
(function () {
  "use strict";
  const L = window.LearnAI;
  const cvs = document.getElementById("cf-canvas");
  if (!L || !cvs) return;
  const get = (id) => document.getElementById(id);
  const N = 12;

  // ---------- picture data (pixel values, not theme colours) ----------
  const COL = {
    R: [0.9, 0.12, 0.15], Y: [1, 0.85, 0.1], W: [0.95, 0.95, 0.92], G: [0.1, 0.6, 0.3],
    B: [0.15, 0.3, 0.85], T: [0.05, 0.4, 0.45], K: [0.08, 0.08, 0.1],
  };
  const PALETTE = [["R", "red"], ["Y", "yellow"], ["W", "white"], ["G", "green"], ["B", "blue"], ["T", "teal"], ["K", "black"]];
  const RICKSHAW = [
    "TTTTTTTTTTTT", "TYYYTRRRTWWW", "TYYYRRRRRWWW", "TYYYRRRRRWWW",
    "TTTTRRRRRTTT", "TTTTTRRRTTTT", "TTGGTTGTTGGT", "TGGGGTGTGGGG",
    "TTGGTTGTTGGT", "BBBBBBBBBBBB", "BBBBBBBBBBBB", "BBBBBBBBBBBB",
  ];
  function fromMap(map) { const a = []; for (let r = 0; r < N; r++) for (let q = 0; q < N; q++) a.push(COL[map[r][q]].slice()); return a; }
  function flag() {
    const sky = [0.62, 0.8, 0.95], green = [0, 0.42, 0.31], red = [0.96, 0.16, 0.25];
    const a = [];
    for (let r = 0; r < N; r++) for (let q = 0; q < N; q++) {
      if (r < 2 || r > 9) { a.push(sky.slice()); continue; }
      const dx = q + 0.5 - 5.4, dy = r + 0.5 - 6;
      a.push((dx * dx + dy * dy <= 2.5 * 2.5 ? red : green).slice());
    }
    return a;
  }
  const TEST = fromMap(RICKSHAW);
  let img = fromMap(RICKSHAW);

  // ---------- filter ----------
  const PATTERNS = {
    centre: [0, 0, 0, 0, 1, 0, 0, 0, 0],
    blur: Array(9).fill(1 / 9),
    vert: [1, 0, -1, 1, 0, -1, 1, 0, -1],
    horiz: [1, 1, 1, 0, 0, 0, -1, -1, -1],
  };
  const F = { pattern: "centre", w: [1, 1, 1], b: 0 };
  const slice = (ch) => PATTERNS[F.pattern].map((v) => v * F.w[ch]);

  function convolve(src, slices, bias, k) {
    // src: N*N of [r,g,b]; slices: 3 arrays of k*k; same (zero) padding. Returns {parts:[3][N*N], out:[N*N]}
    const h = (k - 1) / 2;
    const parts = [new Float64Array(N * N), new Float64Array(N * N), new Float64Array(N * N)];
    const out = new Float64Array(N * N);
    for (let r = 0; r < N; r++) for (let q = 0; q < N; q++) {
      for (let ch = 0; ch < 3; ch++) {
        let s = 0;
        const sl = slices[ch];
        for (let u = 0; u < k; u++) {
          const rr = r + u - h; if (rr < 0 || rr >= N) continue;
          for (let v = 0; v < k; v++) {
            const qq = q + v - h; if (qq < 0 || qq >= N) continue;
            s += sl[u * k + v] * src[rr * N + qq][ch];
          }
        }
        parts[ch][r * N + q] = s;
      }
      out[r * N + q] = parts[0][r * N + q] + parts[1][r * N + q] + parts[2][r * N + q] + bias;
    }
    return { parts, out };
  }

  // challenge test on the rickshaw panel: interior-red pixels vs pixels with no red nearby
  const isRed = (r, q) => r >= 0 && q >= 0 && r < N && q < N && RICKSHAW[r][q] === "R";
  function testFilter() {
    const res = convolve(TEST, [slice(0), slice(1), slice(2)], F.b, 3).out;
    let redMin = Infinity, otherMax = -Infinity;
    for (let r = 0; r < N; r++) for (let q = 0; q < N; q++) {
      let all = true, any = false;
      for (let u = -1; u <= 1; u++) for (let v = -1; v <= 1; v++) { if (isRed(r + u, q + v)) any = true; else all = false; }
      const v = res[r * N + q];
      if (all) redMin = Math.min(redMin, v);
      else if (!any) otherMax = Math.max(otherMax, v);
    }
    return { redMin, otherMax };
  }

  // ---------- helpers ----------
  const fmt = (v, d = 2) => { const r = +v.toFixed(d); return (Object.is(r, -0) ? 0 : r).toFixed(d).replace("-", "−"); };
  const rgb = (p) => `rgb(${Math.round(p[0] * 255)},${Math.round(p[1] * 255)},${Math.round(p[2] * 255)})`;
  const maxAbs = (arr) => { let m = 0; for (const v of arr) m = Math.max(m, Math.abs(v)); return m; };
  function diverge(c, v, sc) {
    const t = L.clamp(Math.abs(v) / sc, 0, 1) * 0.92;
    return L.alpha(v >= 0 ? c.c4 : c.c5, t);
  }
  function grid(ctx, c, x, y, size, n, fill, sel) {
    const cs = size / n;
    ctx.fillStyle = c.surface2; ctx.fillRect(x, y, size, size);
    for (let r = 0; r < n; r++) for (let q = 0; q < n; q++) {
      const f = fill(r, q);
      if (f) { ctx.fillStyle = f; ctx.fillRect(x + q * cs, y + r * cs, cs + 0.4, cs + 0.4); }
    }
    ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.strokeRect(x, y, size, size);
    if (sel) {
      ctx.strokeStyle = c.ink; ctx.lineWidth = 2;
      ctx.strokeRect(x + sel.q * cs, y + sel.r * cs, sel.w * cs, sel.w * cs);
    }
  }
  function label(ctx, c, txt, x, y, opts = {}) {
    ctx.fillStyle = opts.color || c.ink2; ctx.font = `${opts.bold === false ? "" : "600 "}${opts.size || 11.5}px ${c.font}`;
    ctx.textAlign = opts.align || "center"; ctx.textBaseline = opts.base || "bottom";
    ctx.fillText(txt, x, y);
  }
  function arrow(ctx, c, x1, y1, x2, y2) {
    ctx.strokeStyle = c.muted; ctx.fillStyle = c.muted; ctx.lineWidth = 1.3;
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    const a = Math.atan2(y2 - y1, x2 - x1);
    ctx.beginPath(); ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - 7 * Math.cos(a - 0.4), y2 - 7 * Math.sin(a - 0.4));
    ctx.lineTo(x2 - 7 * Math.cos(a + 0.4), y2 - 7 * Math.sin(a + 0.4)); ctx.closePath(); ctx.fill();
  }
  function op(ctx, c, sym, x, y) { ctx.fillStyle = c.ink2; ctx.font = `600 16px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(sym, x, y); }

  // ---------- viz 1 ----------
  let sel = { r: 4, q: 6 };
  let geo = null;
  let result = null;
  const CH = ["red", "green", "blue"];
  const tint = (c, ch) => [c.bad, c.good, c.c1][ch];

  function computeLayout(w, h) {
    if (w >= 640) {
      const m = Math.min((w - 170) / 5.6, (h - 40) / 3 - 26);
      const I = Math.min(m * 1.5, h - 70), sl = m * 0.6;
      const total = I + m + sl + m + I + 146;
      const x0 = (w - total) / 2;
      const xImg = x0, xCh = xImg + I + 40, xSl = xCh + m + 26, xPt = xSl + sl + 26, xSum = xPt + m + 24, xOut = xSum + 26;
      const rowH = (h - 20) / 3;
      const rows = [0, 1, 2].map((i) => 18 + i * rowH + (rowH - m) / 2 + 6);
      return { wide: true, m, I, sl, xImg, yImg: h / 2 - I / 2 + 6, xCh, xSl, xPt, xOut, yOut: h / 2 - I / 2 + 6, xSum, ySum: h / 2 + 6, rows };
    }
    const sl0 = 0.6;
    const I = Math.min(w * 0.46, 170);
    const m = Math.min((w - 64) / (2 + sl0), (h - 2 * I - 204) / 3 - 4);
    const sl = m * sl0;
    const rowW = 2 * m + sl + 48;
    const xCh = (w - rowW) / 2, xSl = xCh + m + 24, xPt = xSl + sl + 24;
    const yImg = 58;
    const r0 = yImg + I + 40;
    const rows = [0, 1, 2].map((i) => r0 + i * (m + 22));
    const ySum = rows[2] + m + 22;
    return { wide: false, m, I, sl, xImg: (w - I) / 2, yImg, xCh, xSl, xPt, rows, xSum: w / 2, ySum, xOut: (w - I) / 2, yOut: ySum + 40 };
  }

  const view = L.canvas(cvs, (ctx, w, h, c) => {
    if (!result) return;
    const G = (geo = computeLayout(w, h));
    const win = { r: sel.r - 1, q: sel.q - 1, w: 3 };
    // picture
    label(ctx, c, "colour picture  12×12×3", G.xImg + G.I / 2, G.yImg - 6);
    grid(ctx, c, G.xImg, G.yImg, G.I, N, (r, q) => rgb(img[r * N + q]), win);
    const partScale = Math.max(0.5, maxAbs(result.parts[0]), maxAbs(result.parts[1]), maxAbs(result.parts[2]));
    const outScale = Math.max(0.5, maxAbs(result.out));
    for (let ch = 0; ch < 3; ch++) {
      const y = G.rows[ch];
      // channel
      grid(ctx, c, G.xCh, y, G.m, N, (r, q) => L.alpha(tint(c, ch), img[r * N + q][ch] * 0.95), win);
      label(ctx, c, `${CH[ch]} channel`, G.xCh + G.m / 2, y - 4, { color: tint(c, ch) });
      op(ctx, c, "×", (G.xCh + G.m + G.xSl) / 2, y + G.m / 2);
      // slice
      const sv = slice(ch), sy = y + (G.m - G.sl) / 2, scs = G.sl / 3;
      grid(ctx, c, G.xSl, sy, G.sl, 3, (r, q) => diverge(c, sv[r * 3 + q], 1));
      if (scs >= 16) {
        ctx.font = `600 ${Math.min(11, scs * 0.36)}px ${c.mono}`; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillStyle = c.ink;
        for (let i = 0; i < 9; i++) {
          const v = sv[i];
          const t = Math.abs(v) < 1e-9 ? "0" : Math.abs(Math.abs(v) - 1 / 9) < 1e-6 ? (v < 0 ? "−⅑" : "⅑") : fmt(v, 2).replace(/\.?0+$/, "");
          ctx.fillText(t, G.xSl + (i % 3 + 0.5) * scs, sy + (Math.floor(i / 3) + 0.5) * scs);
        }
      }
      label(ctx, c, `${CH[ch]} slice`, G.xSl + G.sl / 2, sy - 4, { size: 10.5 });
      op(ctx, c, "=", (G.xSl + G.sl + G.xPt) / 2, y + G.m / 2);
      // partial
      grid(ctx, c, G.xPt, y, G.m, N, (r, q) => diverge(c, result.parts[ch][r * N + q], partScale), { r: sel.r, q: sel.q, w: 1 });
      label(ctx, c, `${CH[ch]} part`, G.xPt + G.m / 2, y - 4);
      if (G.wide) {
        arrow(ctx, c, G.xImg + G.I + 4, G.yImg + G.I / 2, G.xCh - 6, y + G.m / 2);
        arrow(ctx, c, G.xPt + G.m + 4, y + G.m / 2, G.xSum - 12, G.ySum + (ch - 1) * 6);
      }
    }
    // sum node
    ctx.fillStyle = c.surface; ctx.strokeStyle = c.accent; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(G.xSum, G.ySum, 11, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    op(ctx, c, "Σ", G.xSum, G.ySum + 1);
    if (G.wide) {
      label(ctx, c, `+ b`, G.xSum, G.ySum - 16, { size: 11 });
      arrow(ctx, c, G.xSum + 12, G.ySum, G.xOut - 6, G.ySum);
    } else {
      label(ctx, c, `add the 3 parts + b`, G.xSum + 18, G.ySum, { align: "left", base: "middle", size: 11 });
      arrow(ctx, c, G.xImg + G.I / 2, G.yImg + G.I + 4, G.xImg + G.I / 2, G.rows[0] - 18);
      arrow(ctx, c, G.xSum, G.ySum + 12, G.xSum, G.yOut - 18);
    }
    // output
    label(ctx, c, "ONE output map  12×12×1", G.xOut + G.I / 2, G.yOut - 6);
    grid(ctx, c, G.xOut, G.yOut, G.I, N, (r, q) => diverge(c, result.out[r * N + q], outScale), { r: sel.r, q: sel.q, w: 1 });
  });

  // ---------- viz 1 readouts ----------
  const ui = { wr: get("cf-wr"), wg: get("cf-wg"), wb: get("cf-wb"), b: get("cf-b"), pat: get("cf-pattern"), scene: get("cf-scene") };
  function readUI() {
    if (ui.wr) F.w[0] = +ui.wr.value;
    if (ui.wg) F.w[1] = +ui.wg.value;
    if (ui.wb) F.w[2] = +ui.wb.value;
    if (ui.b) F.b = +ui.b.value;
    if (ui.pat && PATTERNS[ui.pat.value]) F.pattern = ui.pat.value;
  }
  function refresh() {
    readUI();
    result = convolve(img, [slice(0), slice(1), slice(2)], F.b, 3);
    const i = sel.r * N + sel.q, p = result.parts;
    const calc = get("cf-calc");
    if (calc) calc.textContent = `Pixel (row ${sel.r + 1}, col ${sel.q + 1}): red part ${fmt(p[0][i])} + green part ${fmt(p[1][i])} + blue part ${fmt(p[2][i])} + bias ${fmt(F.b)} = ${fmt(result.out[i])}`;
    const t = testFilter();
    const okR = t.redMin >= 0.5 - 1e-9, okO = t.otherMax <= 0.1 + 1e-9;
    const tr = get("cf-t-red"), to = get("cf-t-other");
    if (tr) { tr.className = "stat " + (okR ? "good" : "bad"); tr.querySelector("b").textContent = `lowest ${fmt(t.redMin)} (need ≥ 0.5)`; }
    if (to) { to.className = "stat " + (okO ? "good" : "bad"); to.querySelector("b").textContent = `highest ${fmt(t.otherMax)} (need ≤ 0.1)`; }
    L.challenge(get("ch-cf"), okR && okO);
    view.redraw();
    block.refresh();
  }

  // ---------- painting ----------
  let brush = null;
  const swBox = get("cf-swatches");
  const swatches = [];
  if (swBox) PALETTE.forEach(([key, name]) => {
    const b = L.h("button", { class: "swatch", type: "button", "aria-pressed": "false", "aria-label": `Paint ${name}`, title: name, style: `background:${rgb(COL[key])}` });
    b.addEventListener("click", () => {
      brush = brush === key ? null : key;
      swatches.forEach((s) => s.btn.setAttribute("aria-pressed", s.key === brush ? "true" : "false"));
    });
    swBox.append(b); swatches.push({ key, btn: b });
  });
  function setBrush(key) { brush = key; swatches.forEach((s) => s.btn.setAttribute("aria-pressed", s.key === brush ? "true" : "false")); }

  function hit(pt) {
    if (!geo) return null;
    const tryGrid = (x, y, size) => {
      const q = Math.floor((pt.x - x) / (size / N)), r = Math.floor((pt.y - y) / (size / N));
      return r >= 0 && q >= 0 && r < N && q < N ? { r, q } : null;
    };
    const a = tryGrid(geo.xImg, geo.yImg, geo.I);
    if (a) return Object.assign(a, { img: true });
    const b = tryGrid(geo.xOut, geo.yOut, geo.I);
    if (b) return b;
    for (let ch = 0; ch < 3; ch++) {
      const d = tryGrid(geo.xCh, geo.rows[ch], geo.m) || tryGrid(geo.xPt, geo.rows[ch], geo.m);
      if (d) return d;
    }
    return null;
  }
  function act(pt, painting) {
    const hcell = hit(pt);
    if (!hcell) return;
    if (painting && brush && hcell.img) {
      img[hcell.r * N + hcell.q] = COL[brush].slice();
      if (ui.scene) ui.scene.value = "draw";
      block.reset();
    }
    sel = { r: hcell.r, q: hcell.q };
    refresh();
  }
  L.pointer(cvs, {
    down: (pt) => act(pt, true),
    move: (pt, e, isDown) => { if (isDown) act(pt, true); else if (e.pointerType === "mouse" && !brush) act(pt, false); },
  });

  if (ui.scene) ui.scene.addEventListener("change", () => {
    if (ui.scene.value === "rickshaw") img = fromMap(RICKSHAW);
    else if (ui.scene.value === "flag") img = flag();
    else { img = Array.from({ length: N * N }, () => COL.K.slice()); setBrush("R"); }
    block.reset();
    refresh();
  });
  [ui.wr, ui.wg, ui.wb, ui.b].forEach((el) => el && el.addEventListener("input", refresh));
  if (ui.pat) ui.pat.addEventListener("change", refresh);

  // ---------- viz 2: stacking filters ----------
  const block = (function () {
    const el = get("cf-block");
    const B = { k: get("cf-k"), cin: get("cf-cin"), cout: get("cf-cout") };
    if (!el || !B.k || !B.cin || !B.cout) return { refresh() {}, reset() {} };
    let cache = { k: -1, maps: [] };
    function randomMap(i, k) {
      const r = L.rng(1000 + 17 * i + k);
      const sd = 0.9 / Math.sqrt(k * k * 3);
      const sl = [0, 1, 2].map(() => Array.from({ length: k * k }, () => r.normal() * sd));
      return convolve(img, sl, 0, k).out;
    }
    function userMap(k) {
      if (k < 3) return null;
      const off = (k - 3) / 2;
      const sl = [0, 1, 2].map((ch) => {
        const s = new Array(k * k).fill(0), small = slice(ch);
        for (let u = 0; u < 3; u++) for (let v = 0; v < 3; v++) s[(u + off) * k + v + off] = small[u * 3 + v];
        return s;
      });
      return convolve(img, sl, F.b, k).out;
    }
    function maps(k, cout) {
      if (cache.k !== k) cache = { k, maps: [] };
      for (let i = cache.maps.length; i < cout; i++) cache.maps.push(i === 0 ? null : randomMap(i, k));
      const out = cache.maps.slice(0, cout);
      out[0] = userMap(k) || cache.maps[0] || (cache.maps[0] = randomMap(0, k));
      return out;
    }
    const v = { k: 3, cin: 3, cout: 8 };

    // oblique projection of a square slice
    function slab(ctx, c, x, y, size, fill, border) {
      ctx.fillStyle = fill; ctx.fillRect(x, y, size, size);
      ctx.strokeStyle = border; ctx.lineWidth = 1; ctx.strokeRect(x + 0.5, y + 0.5, size - 1, size - 1);
    }
    function texture(ctx, c, x, y, size, valueAt, colourOf) {
      const cs = size / N;
      for (let r = 0; r < N; r++) for (let q = 0; q < N; q++) {
        ctx.fillStyle = colourOf(valueAt(r, q));
        ctx.fillRect(x + q * cs, y + r * cs, cs + 0.4, cs + 0.4);
      }
    }
    function stack(ctx, c, x0, y0, A, depth, n, drawSlice) {
      // draw n slices from back to front; returns offsets
      const step = n > 1 ? depth / (n - 1) : 0;
      const dx = 0.8, dy = -0.6;
      for (let s = n - 1; s >= 0; s--) drawSlice(s, x0 + s * step * dx, y0 + s * step * dy);
      return { dx: depth * dx, dy: depth * dy };
    }
    const view2 = L.canvas(el, (ctx, w, h, c) => {
      const narrow = w < 560;
      const Dmax = narrow ? 38 : 70;
      const dIn = Math.min(Dmax, 6 + 9 * Math.sqrt(v.cin - 1));
      const dOut = Math.min(Dmax, 6 + 9 * Math.sqrt(v.cout - 1));
      const fw = narrow ? 46 : 70;
      const gap = narrow ? 18 : 34;
      const A = Math.min(narrow ? 92 : 150, (w - dIn * 0.8 - dOut * 0.8 - fw - 2 * gap - 16) / 2, h - 110);
      const total = A + dIn * 0.8 + gap + fw + gap + A + dOut * 0.8;
      const x0 = (w - total) / 2;
      const yBase = h / 2 + A / 2 - 4 + Math.min(Dmax, Math.max(dIn, dOut)) * 0.3;
      const y0 = yBase - A;
      const border = c.line;
      // input block
      const realIn = v.cin === 3;
      stack(ctx, c, x0, y0, A, dIn, Math.min(v.cin, 24), (s, x, y) => {
        if (realIn) {
          slab(ctx, c, x, y, A, c.surface2, border);
          texture(ctx, c, x, y, A, (r, q) => img[r * N + q][s], (val) => L.alpha(tint(c, s), val * 0.95));
          ctx.strokeStyle = c.ink2; ctx.lineWidth = 1; ctx.strokeRect(x + 0.5, y + 0.5, A - 1, A - 1);
        } else slab(ctx, c, x, y, A, s === 0 ? L.alpha(c.c1, 0.3) : L.alpha(c.c1, 0.18), c.ink2);
      });
      label(ctx, c, `input 12×12×${v.cin}`, x0 + A / 2, yBase + 18, { base: "alphabetic" });
      if (!realIn) label(ctx, c, "(from an earlier layer)", x0 + A / 2, yBase + 32, { base: "alphabetic", bold: false, size: 10.5, color: c.muted });
      // filter cube
      const fx = x0 + A + dIn * 0.8 + gap;
      const fs = Math.max(8, fw * 0.4 * v.k / 7 + fw * 0.2);
      const fdepth = Math.min(fw - fs, 4 + 5 * Math.sqrt(v.cin - 1));
      const fy = h / 2 - fs / 2 + 6;
      stack(ctx, c, fx, fy, fs, fdepth, Math.min(v.cin, 16), (s, x, y) => slab(ctx, c, x, y, fs, s < 3 && realIn ? L.alpha(tint(c, s), 0.55) : L.alpha(c.c5, 0.55), c.ink2));
      label(ctx, c, `${v.k}×${v.k}×${v.cin}`, fx + (fs + fdepth * 0.8) / 2, fy + fs + 18, { base: "alphabetic", size: 11 });
      label(ctx, c, `× ${v.cout} filter${v.cout > 1 ? "s" : ""}`, fx + (fs + fdepth * 0.8) / 2, fy + fs + 33, { base: "alphabetic", size: 11, color: c.accent });
      arrow(ctx, c, x0 + A + dIn * 0.8 + 4, h / 2 + 6, fx - 4, h / 2 + 6);
      // output block
      const ox = fx + fw + gap;
      arrow(ctx, c, fx + fs + fdepth * 0.8 + 4, h / 2 + 6, ox - 4, h / 2 + 6);
      const ms = realIn ? maps(v.k, v.cout) : null;
      let sc = 0.5;
      if (ms) for (const m of ms) sc = Math.max(sc, maxAbs(m));
      stack(ctx, c, ox, y0, A, dOut, Math.min(v.cout, 64), (s, x, y) => {
        slab(ctx, c, x, y, A, c.surface2, border);
        if (ms) texture(ctx, c, x, y, A, (r, q) => ms[s][r * N + q], (val) => diverge(c, val, sc));
        else { ctx.fillStyle = L.alpha(c.c4, s === 0 ? 0.3 : 0.2); ctx.fillRect(x, y, A, A); }
        ctx.strokeStyle = s === 0 ? c.ink : c.ink2; ctx.lineWidth = s === 0 ? 1.5 : 0.8; ctx.strokeRect(x + 0.5, y + 0.5, A - 1, A - 1);
      });
      label(ctx, c, `output 12×12×${v.cout}`, ox + A / 2, yBase + 18, { base: "alphabetic" });
      if (ms && v.k >= 3) label(ctx, c, "front map = your filter", ox + A / 2, yBase + 32, { base: "alphabetic", bold: false, size: 10.5, color: c.muted });
    });
    function refresh() {
      v.k = +B.k.value; v.cin = +B.cin.value; v.cout = +B.cout.value;
      const wts = v.k * v.k * v.cin * v.cout, tot = wts + v.cout;
      const f = get("cf-pformula");
      const n = (x) => x.toLocaleString("en-US");
      if (f) f.innerHTML = `<span class="eq"><var>k</var>·<var>k</var>·<var>C</var><sub>in</sub>·<var>C</var><sub>out</sub> + <var>C</var><sub>out</sub></span> <span class="eq">= <span class="hl5">${v.k}</span>·<span class="hl5">${v.k}</span>·<span class="hl1">${v.cin}</span>·<span class="hl4">${v.cout}</span> + <span class="hl4">${v.cout}</span></span> <span class="eq">= ${n(wts)} + ${v.cout} = <strong>${n(tot)}</strong></span>`;
      const set = (id, s) => { const e = get(id); if (e) e.textContent = s; };
      set("cf-weights", n(wts)); set("cf-biases", n(v.cout)); set("cf-total", n(tot)); set("cf-shape", `12 × 12 × ${v.cout}`);
      view2.redraw();
    }
    [B.k, B.cin, B.cout].forEach((e) => e.addEventListener("input", refresh));
    return { refresh, reset() { cache = { k: -1, maps: [] }; } };
  })();

  refresh();
})();
