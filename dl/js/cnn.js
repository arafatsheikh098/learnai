/* Lesson: CNNs — drawable 16×16 grid, sliding 3×3 kernel, feature map, ReLU + max-pool. */
(function () {
  "use strict";
  const L = window.LearnAI;
  const inEl = document.getElementById("cnn-input");
  const fmEl = document.getElementById("cnn-feature");
  if (!L || !inEl || !fmEl) return;
  const poolEl = document.getElementById("cnn-pool");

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
  function mixCol(a, b, t) {
    const A = rgbOf(a), B = rgbOf(b);
    if (!A || !B) return t > 0.5 ? b : a;
    return `rgb(${Math.round(A[0] + (B[0] - A[0]) * t)},${Math.round(A[1] + (B[1] - A[1]) * t)},${Math.round(A[2] + (B[2] - A[2]) * t)})`;
  }
  const get = (id) => document.getElementById(id);
  const fmt = (v) => { const r = Math.round(v * 100) / 100; return (Object.is(r, -0) ? 0 : r).toString().replace("-", "−"); };

  const N = 16, K = 3, M = N - K + 1, P = M / 2;   // 16 -> 14 -> 7
  let img = new Float64Array(N * N);
  let kernel = [1, 0, -1, 1, 0, -1, 1, 0, -1];
  let fmap = new Float64Array(M * M);
  let win = { r: 5, c: 5 };
  let revealed = M * M;
  let raf = 0;
  let hoverPool = -1;

  const PRESETS = {
    vertical: [1, 0, -1, 1, 0, -1, 1, 0, -1],
    horizontal: [1, 1, 1, 0, 0, 0, -1, -1, -1],
    blur: Array(9).fill(1 / 9),
    sharpen: [0, -1, 0, -1, 5, -1, 0, -1, 0],
  };

  // ---------- pictures ----------
  const BN_FONT = '"Noto Sans Bengali","Noto Serif Bengali","Kohinoor Bangla","Bangla Sangam MN","Bangla MN","Nirmala UI","Vrinda","Shonar Bangla","Lohit Bengali","Hind Siliguri",sans-serif';
  function glyphGrid(ch) {
    const S = 72;
    const off = document.createElement("canvas"); off.width = S; off.height = S;
    const g = off.getContext("2d", { willReadFrequently: true });
    if (!g) return null;
    g.clearRect(0, 0, S, S);
    g.font = `600 60px ${BN_FONT}`; g.textAlign = "center"; g.textBaseline = "middle";
    g.fillText(ch, S / 2, S / 2 + 4);           // default fillStyle; we only read the alpha channel
    const d = g.getImageData(0, 0, S, S).data;
    let x0 = S, y0 = S, x1 = -1, y1 = -1;
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) if (d[(y * S + x) * 4 + 3] > 60) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    if (x1 < 0) return null;
    const side = Math.max(x1 - x0 + 1, y1 - y0 + 1);
    const cx = (x0 + x1 + 1) / 2, cy = (y0 + y1 + 1) / 2;
    const inner = 12, pad = (N - inner) / 2;
    const out = new Float64Array(N * N);
    for (let j = 0; j < inner; j++) for (let i = 0; i < inner; i++) {
      let sum = 0, cnt = 0;
      const sx0 = cx - side / 2 + (i / inner) * side, sy0 = cy - side / 2 + (j / inner) * side, step = side / inner;
      for (let yy = sy0; yy < sy0 + step; yy += 1) for (let xx = sx0; xx < sx0 + step; xx += 1) {
        const X = Math.floor(xx), Y = Math.floor(yy);
        if (X >= 0 && Y >= 0 && X < S && Y < S) sum += d[(Y * S + X) * 4 + 3];
        cnt++;
      }
      const v = cnt ? sum / cnt / 255 : 0;
      out[(j + pad) * N + (i + pad)] = L.clamp((v - 0.12) / 0.45, 0, 1);
    }
    return out;
  }
  const glyphs = {};
  let banglaOk = false;
  try {
    glyphs.bn3 = glyphGrid("৩"); glyphs.bn0 = glyphGrid("০"); glyphs.bn5 = glyphGrid("৫"); glyphs.bn7 = glyphGrid("৭");
    // if no Bangla font exists every glyph renders as the same "tofu" box: detect that
    const same = (a, b) => a && b && a.every((v, i) => Math.abs(v - b[i]) < 0.05);
    banglaOk = !!(glyphs.bn3 && glyphs.bn0 && !same(glyphs.bn3, glyphs.bn0) && !same(glyphs.bn3, glyphs.bn7));
  } catch (e) { banglaOk = false; }

  function shape(name) {
    const g = new Float64Array(N * N);
    const set = (r, c) => { if (r >= 0 && c >= 0 && r < N && c < N) g[r * N + c] = 1; };
    if (name === "box") { for (let i = 4; i <= 11; i++) { set(3, i); set(12, i); } for (let r = 3; r <= 12; r++) { set(r, 4); set(r, 11); } }
    else if (name === "diag") for (let i = 1; i < N - 1; i++) set(i, i);
    else if (name === "hline") for (let i = 1; i < N - 1; i++) set(8, i);
    else if (glyphs[name] && banglaOk) return glyphs[name].slice();
    return g;
  }
  const TEST_DIAG = shape("diag"), TEST_H = shape("hline");

  // ---------- convolution ----------
  function convAt(src, r, c, k) {
    let s = 0;
    for (let u = 0; u < K; u++) for (let v = 0; v < K; v++) s += k[u * K + v] * src[(r + u) * N + (c + v)];
    return s;
  }
  function convAll(src, k, dst) {
    let mx = -Infinity;
    for (let r = 0; r < M; r++) for (let c = 0; c < M; c++) { const v = convAt(src, r, c, k); if (dst) dst[r * M + c] = v; if (v > mx) mx = v; }
    return mx;
  }
  const scaleK = () => Math.max(1e-9, kernel.reduce((a, v) => a + Math.abs(v), 0));
  function pooled() {
    const out = new Float64Array(P * P);
    for (let r = 0; r < P; r++) for (let c = 0; c < P; c++) {
      let m = 0;
      for (let u = 0; u < 2; u++) for (let v = 0; v < 2; v++) m = Math.max(m, Math.max(0, fmap[(2 * r + u) * M + (2 * c + v)]));
      out[r * P + c] = m;
    }
    return out;
  }

  // ---------- drawing ----------
  function gridGeom(w, h, n) {
    const size = Math.min(w - 24, h - 24);
    const cell = size / n;
    return { ox: (w - size) / 2, oy: (h - size) / 2 + 4, size, cell };
  }
  let geoIn = null, geoFm = null, geoPool = null;

  const inView = L.canvas(inEl, (ctx, w, h, c) => {
    const G = (geoIn = gridGeom(w, h, N));
    for (let r = 0; r < N; r++) for (let q = 0; q < N; q++) {
      ctx.fillStyle = mixCol(c.surface2, c.ink, img[r * N + q] * 0.92);
      ctx.fillRect(G.ox + q * G.cell, G.oy + r * G.cell, G.cell, G.cell);
    }
    ctx.strokeStyle = c.line; ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i <= N; i++) {
      ctx.moveTo(G.ox + i * G.cell, G.oy); ctx.lineTo(G.ox + i * G.cell, G.oy + G.size);
      ctx.moveTo(G.ox, G.oy + i * G.cell); ctx.lineTo(G.ox + G.size, G.oy + i * G.cell);
    }
    ctx.stroke();
    // sliding window with kernel numbers
    const wx = G.ox + win.c * G.cell, wy = G.oy + win.r * G.cell;
    ctx.fillStyle = mixCol(c.surface, c.c5, 0.25); ctx.globalAlpha = 0.35;
    ctx.fillRect(wx, wy, 3 * G.cell, 3 * G.cell); ctx.globalAlpha = 1;
    ctx.strokeStyle = c.c5; ctx.lineWidth = 3; ctx.strokeRect(wx, wy, 3 * G.cell, 3 * G.cell);
    if (G.cell >= 15) {
      ctx.font = `700 ${Math.min(12, G.cell * 0.5)}px ${c.mono}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      for (let u = 0; u < 3; u++) for (let v = 0; v < 3; v++) {
        const val = kernel[u * 3 + v];
        const txt = Math.abs(val - 1 / 9) < 1e-6 ? "⅑" : fmt(val);
        const x = wx + (v + 0.5) * G.cell, y = wy + (u + 0.5) * G.cell;
        ctx.fillStyle = img[(win.r + u) * N + win.c + v] > 0.5 ? c.surface : c.ink;
        ctx.fillText(txt, x, y + 0.5);
      }
    }
  });

  const fmView = L.canvas(fmEl, (ctx, w, h, c) => {
    const G = (geoFm = gridGeom(w, h, M));
    const sc = scaleK();
    for (let r = 0; r < M; r++) for (let q = 0; q < M; q++) {
      const i = r * M + q;
      let col;
      if (i >= revealed) col = c.surface;
      else { const v = fmap[i] / sc; col = mixCol(c.surface2, v >= 0 ? c.c1 : c.c2, Math.min(1, Math.abs(v)) * 0.95); }
      ctx.fillStyle = col;
      ctx.fillRect(G.ox + q * G.cell, G.oy + r * G.cell, G.cell, G.cell);
    }
    ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.beginPath();
    for (let i = 0; i <= M; i++) {
      ctx.moveTo(G.ox + i * G.cell, G.oy); ctx.lineTo(G.ox + i * G.cell, G.oy + G.size);
      ctx.moveTo(G.ox, G.oy + i * G.cell); ctx.lineTo(G.ox + G.size, G.oy + i * G.cell);
    }
    ctx.stroke();
    ctx.strokeStyle = c.c5; ctx.lineWidth = 3;
    ctx.strokeRect(G.ox + win.c * G.cell, G.oy + win.r * G.cell, G.cell, G.cell);
    if (hoverPool >= 0) {
      const pr = Math.floor(hoverPool / P), pc = hoverPool % P;
      ctx.strokeStyle = c.ink; ctx.lineWidth = 2; ctx.setLineDash([4, 3]);
      ctx.strokeRect(G.ox + 2 * pc * G.cell, G.oy + 2 * pr * G.cell, 2 * G.cell, 2 * G.cell); ctx.setLineDash([]);
    }
  });

  const poolView = poolEl ? L.canvas(poolEl, (ctx, w, h, c) => {
    const avail = h - 40, margin = 12, mid = Math.min(110, Math.max(56, w * 0.14));
    const room = w - 2 * margin - mid;
    const s1 = Math.min(avail, room * 0.6), s2 = Math.min(avail * 0.75, room * 0.4);
    const x1 = (w - (s1 + mid + s2)) / 2, x2 = x1 + s1 + mid, y1 = 26, y2 = y1 + (s1 - s2) / 2;
    const sc = scaleK();
    const c1 = s1 / M, c2 = s2 / P;
    const pool = pooled();
    for (let r = 0; r < M; r++) for (let q = 0; q < M; q++) {
      const i = r * M + q, v = i < revealed ? Math.max(0, fmap[i]) / sc : 0;
      ctx.fillStyle = mixCol(c.surface2, c.c1, Math.min(1, v) * 0.95);
      ctx.fillRect(x1 + q * c1, y1 + r * c1, c1 + 0.5, c1 + 0.5);
    }
    for (let r = 0; r < P; r++) for (let q = 0; q < P; q++) {
      const full = revealed >= M * M;
      const v = full ? pool[r * P + q] / sc : 0;
      ctx.fillStyle = mixCol(c.surface2, c.c1, Math.min(1, v) * 0.95);
      ctx.fillRect(x2 + q * c2, y2 + r * c2, c2 - 1, c2 - 1);
    }
    ctx.strokeStyle = c.line; ctx.lineWidth = 1;
    ctx.strokeRect(x1, y1, s1, s1); ctx.strokeRect(x2, y2, s2, s2);
    if (hoverPool >= 0) {
      const pr = Math.floor(hoverPool / P), pc = hoverPool % P;
      ctx.strokeStyle = c.c5; ctx.lineWidth = 2.5;
      ctx.strokeRect(x1 + 2 * pc * c1, y1 + 2 * pr * c1, 2 * c1, 2 * c1);
      ctx.strokeRect(x2 + pc * c2, y2 + pr * c2, c2 - 1, c2 - 1);
    }
    // arrow
    const ay = y1 + s1 / 2;
    ctx.strokeStyle = c.muted; ctx.fillStyle = c.muted; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(x1 + s1 + 8, ay); ctx.lineTo(x2 - 10, ay); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x2 - 4, ay); ctx.lineTo(x2 - 11, ay - 4); ctx.lineTo(x2 - 11, ay + 4); ctx.closePath(); ctx.fill();
    ctx.fillStyle = c.ink2; ctx.font = `600 11px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
    ctx.fillText(`after ReLU (${M}×${M})`, x1 + s1 / 2, y1 - 4);
    ctx.fillText(`max-pool (${P}×${P})`, x2 + s2 / 2, y2 - 4);
    ctx.textBaseline = "top"; ctx.fillStyle = c.muted; ctx.font = `10.5px ${c.font}`;
    ctx.fillText("max of 2×2", (x1 + s1 + x2) / 2, ay + 6);
    geoPool = { x2, y2, c2, s2 };
  }) : null;

  // ---------- readouts ----------
  function refresh() {
    const mx = convAll(img, kernel, fmap);
    const v = fmap[win.r * M + win.c];
    const set = (id, s) => { const el = get(id); if (el) el.textContent = s; };
    set("cnn-pos", `row ${win.r + 1}, col ${win.c + 1}`);
    set("cnn-val", `${fmt(v)} → ReLU ${fmt(Math.max(0, v))}`);
    set("cnn-max", isFinite(mx) ? fmt(mx) : "–");
    const calc = get("cnn-calc");
    if (calc) {
      const terms = [];
      for (let u = 0; u < 3; u++) for (let q = 0; q < 3; q++) {
        const kv = kernel[u * 3 + q], pv = img[(win.r + u) * N + win.c + q];
        terms.push(`${fmt(pv)}×${kv < 0 ? "(" + fmt(kv) + ")" : fmt(kv)}`);
      }
      calc.textContent = `pixels × filter: ${terms.join(" + ")} = ${fmt(v)}`;
    }
    const d = convAll(TEST_DIAG, kernel, null), hh = convAll(TEST_H, kernel, null);
    const t1 = get("cnn-t1"), t2 = get("cnn-t2");
    if (t1) { t1.querySelector("b").textContent = `${fmt(d)} (need ≥ 3)`; t1.className = "stat " + (d >= 3 - 1e-9 ? "good" : "bad"); }
    if (t2) { t2.querySelector("b").textContent = `${fmt(hh)} (need ≤ 1)`; t2.className = "stat " + (hh <= 1 + 1e-9 ? "good" : "bad"); }
    L.challenge(get("ch-cnn"), d >= 3 - 1e-9 && hh <= 1 + 1e-9);
    inView.redraw(); fmView.redraw(); if (poolView) poolView.redraw();
  }

  // ---------- kernel editor ----------
  const kBox = get("cnn-kernel"), kSel = get("cnn-kpreset"), imgSel = get("cnn-image");
  const kInputs = [];
  if (kBox) {
    for (let i = 0; i < 9; i++) {
      const inp = document.createElement("input");
      inp.type = "number"; inp.step = "0.5"; inp.min = "-9"; inp.max = "9";
      inp.setAttribute("aria-label", `Kernel row ${Math.floor(i / 3) + 1}, column ${(i % 3) + 1}`);
      inp.style.cssText = "width:56px;font:inherit;font-family:var(--mono);font-size:.9rem;text-align:center;padding:4px 2px;border-radius:6px;border:1px solid var(--line);background:var(--surface);color:var(--ink)";
      inp.addEventListener("input", () => {
        const v = parseFloat(inp.value);
        kernel[i] = isFinite(v) ? L.clamp(v, -9, 9) : 0;
        if (kSel) kSel.value = matchPreset() || "custom";
        revealed = M * M; refresh();
      });
      kBox.append(inp); kInputs.push(inp);
    }
  }
  function matchPreset() { return Object.keys(PRESETS).find((k) => PRESETS[k].every((v, i) => Math.abs(v - kernel[i]) < 1e-6)); }
  function syncKernelInputs() { kInputs.forEach((inp, i) => { inp.value = Math.abs(kernel[i] - 1 / 9) < 1e-6 ? "0.111" : String(kernel[i]); }); }
  if (kSel) kSel.addEventListener("change", () => {
    if (PRESETS[kSel.value]) kernel = PRESETS[kSel.value].slice();
    syncKernelInputs(); revealed = M * M; refresh();
  });
  if (imgSel) {
    if (!banglaOk) {
      L.$$("option", imgSel).forEach((o) => { if (o.value.startsWith("bn")) { o.disabled = true; o.textContent += " (no Bangla font on this device)"; } });
      imgSel.value = "box";
    }
    imgSel.addEventListener("change", () => { img = shape(imgSel.value); revealed = M * M; refresh(); });
  }

  // ---------- drawing on the input grid ----------
  let paintVal = 1, last = null;
  function cellAt(p) {
    if (!geoIn) return null;
    const q = Math.floor((p.x - geoIn.ox) / geoIn.cell), r = Math.floor((p.y - geoIn.oy) / geoIn.cell);
    return r >= 0 && q >= 0 && r < N && q < N ? { r, q } : null;
  }
  function paintLine(a, b) {
    const steps = Math.max(Math.abs(b.r - a.r), Math.abs(b.q - a.q), 1);
    for (let s = 0; s <= steps; s++) {
      const r = Math.round(L.lerp(a.r, b.r, s / steps)), q = Math.round(L.lerp(a.q, b.q, s / steps));
      img[r * N + q] = paintVal;
    }
  }
  L.pointer(inEl, {
    down(p) {
      const cl = cellAt(p); if (!cl) return;
      stopSlide();
      paintVal = img[cl.r * N + cl.q] > 0.5 ? 0 : 1;
      img[cl.r * N + cl.q] = paintVal; last = cl;
      if (imgSel) imgSel.value = "blank";
      win = { r: L.clamp(cl.r - 1, 0, M - 1), c: L.clamp(cl.q - 1, 0, M - 1) };
      refresh();
    },
    move(p, e, isDown) {
      if (!isDown) return;
      const cl = cellAt(p); if (!cl) return;
      if (last) paintLine(last, cl); else img[cl.r * N + cl.q] = paintVal;
      last = cl;
      win = { r: L.clamp(cl.r - 1, 0, M - 1), c: L.clamp(cl.q - 1, 0, M - 1) };
      refresh();
    },
    up() { last = null; },
  });
  // choose a window by hovering/tapping the feature map
  function pickFm(p) {
    if (!geoFm) return;
    const q = Math.floor((p.x - geoFm.ox) / geoFm.cell), r = Math.floor((p.y - geoFm.oy) / geoFm.cell);
    if (r < 0 || q < 0 || r >= M || q >= M) return;
    stopSlide();
    win = { r, c: q }; hoverPool = Math.floor(r / 2) * P + Math.floor(q / 2); refresh();
  }
  L.pointer(fmEl, { down: pickFm, move: (p, e, isDown) => { if (isDown || e.pointerType === "mouse") pickFm(p); }, leave: () => { hoverPool = -1; refresh(); } });
  if (poolEl) {
    const pickPool = (p) => {
      if (!geoPool) return;
      const q = Math.floor((p.x - geoPool.x2) / geoPool.c2), r = Math.floor((p.y - geoPool.y2) / geoPool.c2);
      const nh = r >= 0 && q >= 0 && r < P && q < P ? r * P + q : -1;
      if (nh !== hoverPool) { hoverPool = nh; fmView.redraw(); poolView.redraw(); }
    };
    L.pointer(poolEl, { down: pickPool, move: (p) => pickPool(p), leave: () => { hoverPool = -1; fmView.redraw(); poolView.redraw(); } });
  }

  // ---------- slide animation ----------
  let slideIdx = 0;
  function stopSlide() { if (raf) cancelAnimationFrame(raf); raf = 0; revealed = M * M; const b = get("cnn-slide"); if (b) b.textContent = "▶ Slide the filter"; }
  function slideFrame() {
    raf = 0;
    slideIdx += 1;
    if (slideIdx >= M * M) { stopSlide(); refresh(); return; }
    revealed = slideIdx + 1;
    win = { r: Math.floor(slideIdx / M), c: slideIdx % M };
    refresh();
    raf = requestAnimationFrame(slideFrame);
  }
  const slideBtn = get("cnn-slide");
  if (slideBtn) slideBtn.addEventListener("click", () => {
    if (raf) { stopSlide(); refresh(); return; }
    if (L.reducedMotion()) { revealed = M * M; refresh(); return; }
    slideIdx = 0; revealed = 1; win = { r: 0, c: 0 };
    slideBtn.textContent = "⏸ Stop";
    refresh();
    raf = requestAnimationFrame(slideFrame);
  });
  const clearBtn = get("cnn-clear");
  if (clearBtn) clearBtn.addEventListener("click", () => { stopSlide(); img = new Float64Array(N * N); if (imgSel) imgSel.value = "blank"; refresh(); });

  img = shape(imgSel ? imgSel.value : "box");
  syncKernelInputs();
  refresh();
})();
