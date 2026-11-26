/* Lesson: Vision Transformer (ViT) — a procedurally drawn image is cut into patches that
   line up like words, get flattened, projected, position-tagged and joined by a [CLS] token.
   A second view shows an ILLUSTRATIVE attention-from-[CLS] heatmap (not from a trained ViT). */
(function () {
  "use strict";
  const L = window.LearnAI;
  if (!L) return;
  const get = (id) => document.getElementById(id);
  const set = (id, s) => { const el = get(id); if (el) el.textContent = s; };
  const num = (n) => n.toLocaleString("en-US");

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
  function fade(col, a) { const p = rgbOf(col); return p ? `rgba(${p[0]},${p[1]},${p[2]},${a})` : col; }
  function mix(a, b, t) {
    const A = rgbOf(a), B = rgbOf(b);
    if (!A || !B) return t > 0.5 ? b : a;
    return `rgb(${Math.round(A[0] + (B[0] - A[0]) * t)},${Math.round(A[1] + (B[1] - A[1]) * t)},${Math.round(A[2] + (B[2] - A[2]) * t)})`;
  }

  /* ---------- procedural 224×224 images, drawn in theme colours (fully offline) ---------- */
  const IMG = 224;
  const CLASSES = {
    boat: { label: "Boat on the Karnaphuli", probs: [["boat", 0.91], ["river", 0.05], ["rickshaw", 0.02], ["mango", 0.02]] },
    mango: { label: "A ripe mango", probs: [["mango", 0.88], ["orange", 0.07], ["boat", 0.03], ["rickshaw", 0.02]] },
    rickshaw: { label: "A cycle rickshaw", probs: [["rickshaw", 0.86], ["bicycle", 0.09], ["boat", 0.03], ["mango", 0.02]] },
  };
  /** Draw the scene. If objOnly, draw just the object's shape (used to measure where the object is). */
  function drawScene(g, kind, c, objOnly) {
    g.save();
    g.clearRect(0, 0, IMG, IMG);
    const solid = (col) => (objOnly ? c.ink : col);
    if (kind === "boat") {
      if (!objOnly) {
        g.fillStyle = mix(c.surface, c.c1, 0.25); g.fillRect(0, 0, IMG, IMG);
        g.fillStyle = c.c5; g.beginPath(); g.arc(184, 46, 22, 0, Math.PI * 2); g.fill();
        g.fillStyle = mix(c.surface, c.c3, 0.75); g.beginPath(); g.moveTo(0, 130); g.lineTo(40, 92); g.lineTo(84, 118); g.lineTo(130, 80); g.lineTo(178, 112); g.lineTo(224, 96); g.lineTo(224, 140); g.lineTo(0, 140); g.fill();
        g.fillStyle = mix(c.surface, c.c1, 0.6); g.fillRect(0, 138, IMG, 86);
        g.strokeStyle = mix(c.surface, c.c1, 0.3); g.lineWidth = 2;
        for (let y = 196; y < 224; y += 12) { g.beginPath(); for (let x = 0; x <= IMG; x += 8) g.lineTo(x, y + Math.sin(x / 9) * 2); g.stroke(); }
      }
      g.fillStyle = solid(c.c2); g.beginPath(); g.moveTo(44, 150); g.lineTo(176, 150); g.lineTo(156, 180); g.lineTo(64, 180); g.closePath(); g.fill();
      g.fillStyle = solid(mix(c.c2, c.ink, 0.35)); g.fillRect(60, 150, 100, 6);
      g.strokeStyle = solid(c.ink); g.lineWidth = 4; g.beginPath(); g.moveTo(110, 150); g.lineTo(110, 66); g.stroke();
      g.fillStyle = solid(c.c4); g.beginPath(); g.moveTo(114, 70); g.lineTo(166, 140); g.lineTo(114, 140); g.closePath(); g.fill();
      g.fillStyle = solid(mix(c.c4, c.surface, 0.35)); g.beginPath(); g.moveTo(106, 80); g.lineTo(70, 140); g.lineTo(106, 140); g.closePath(); g.fill();
    } else if (kind === "mango") {
      if (!objOnly) {
        g.fillStyle = c.surface2; g.fillRect(0, 0, IMG, IMG);
        g.fillStyle = mix(c.surface2, c.c5, 0.25); g.fillRect(0, 168, IMG, 56);
        g.fillStyle = fade(c.ink, 0.12); g.beginPath(); g.ellipse(118, 196, 70, 12, 0, 0, Math.PI * 2); g.fill();
      }
      const grad = objOnly ? c.ink : (() => { const gr = g.createLinearGradient(60, 40, 170, 190); gr.addColorStop(0, c.c3); gr.addColorStop(0.35, c.c5); gr.addColorStop(1, c.c2); return gr; })();
      g.fillStyle = grad; g.beginPath(); g.ellipse(114, 118, 58, 72, -0.45, 0, Math.PI * 2); g.fill();
      if (!objOnly) { g.fillStyle = fade(c.surface, 0.35); g.beginPath(); g.ellipse(90, 92, 12, 22, -0.45, 0, Math.PI * 2); g.fill(); }
      g.strokeStyle = solid(mix(c.c3, c.ink, 0.4)); g.lineWidth = 4; g.beginPath(); g.moveTo(140, 52); g.lineTo(150, 34); g.stroke();
      g.fillStyle = solid(c.c3); g.beginPath(); g.ellipse(170, 38, 26, 10, -0.25, 0, Math.PI * 2); g.fill();
    } else {
      if (!objOnly) {
        g.fillStyle = mix(c.surface, c.c1, 0.18); g.fillRect(0, 0, IMG, IMG);
        g.fillStyle = mix(c.surface, c.ink, 0.18); g.fillRect(0, 196, IMG, 28);
        g.fillStyle = mix(c.surface, c.c3, 0.5); g.fillRect(0, 150, IMG, 46);
      }
      const wheel = (x, y, r) => {
        g.strokeStyle = solid(c.ink); g.lineWidth = 5; g.beginPath(); g.arc(x, y, r, 0, Math.PI * 2); g.stroke();
        g.lineWidth = 1.5; for (let a = 0; a < Math.PI; a += Math.PI / 6) { g.beginPath(); g.moveTo(x + Math.cos(a) * r, y + Math.sin(a) * r); g.lineTo(x - Math.cos(a) * r, y - Math.sin(a) * r); g.stroke(); }
      };
      wheel(64, 172, 28); wheel(176, 180, 20);
      g.strokeStyle = solid(c.ink); g.lineWidth = 4;
      g.beginPath(); g.moveTo(64, 172); g.lineTo(120, 150); g.lineTo(176, 180); g.moveTo(150, 120); g.lineTo(176, 180); g.moveTo(140, 118); g.lineTo(166, 114); g.stroke();
      g.fillStyle = solid(c.c2); g.fillRect(40, 118, 66, 20);
      g.fillStyle = solid(c.c4); g.beginPath(); g.moveTo(34, 120); g.quadraticCurveTo(36, 54, 104, 58); g.lineTo(110, 66); g.quadraticCurveTo(56, 70, 54, 120); g.closePath(); g.fill();
      g.fillStyle = solid(c.c5); for (let i = 0; i < 3; i++) g.fillRect(44 + i * 20, 126, 10, 6);
    }
    g.restore();
  }

  function makeOffscreen(kind, c) {
    const off = document.createElement("canvas"); off.width = IMG; off.height = IMG;
    drawScene(off.getContext("2d"), kind, c, false);
    const msk = document.createElement("canvas"); msk.width = IMG; msk.height = IMG;
    const mg = msk.getContext("2d"); drawScene(mg, kind, c, true);
    return { off, mask: mg.getImageData(0, 0, IMG, IMG).data, px: off.getContext("2d").getImageData(0, 0, IMG, IMG).data };
  }
  /** Per-patch: fraction of object pixels and the average colour. */
  function patchStats(src, P) {
    const g = IMG / P, out = [];
    for (let r = 0; r < g; r++) for (let q = 0; q < g; q++) {
      let obj = 0, R = 0, G = 0, B = 0;
      for (let y = r * P; y < (r + 1) * P; y++) for (let x = q * P; x < (q + 1) * P; x++) {
        const k = (y * IMG + x) * 4;
        if (src.mask[k + 3] > 100) obj++;
        R += src.px[k]; G += src.px[k + 1]; B += src.px[k + 2];
      }
      const n = P * P;
      out.push({ r, q, obj: obj / n, col: `rgb(${Math.round(R / n)},${Math.round(G / n)},${Math.round(B / n)})` });
    }
    return out;
  }
  const cache = new Map();
  function source(kind, c) {
    const key = kind + "|" + c.c1 + c.c2 + c.surface;
    if (!cache.has(key)) cache.set(key, makeOffscreen(kind, c));
    return cache.get(key);
  }

  /* ===================== Viz 1: image → sentence of patches ===================== */
  const PS = [112, 56, 32, 28, 16, 14, 8];
  const STEP_TXT = [
    "",
    "Step 1 · Cut: the 224×224 image is sliced into a grid of P×P patches.",
    "Step 2 · Line up: the patches are read row by row, like words in a sentence.",
    "Step 3 · Flatten + project: each patch's P×P×3 colour numbers are flattened and multiplied by one shared matrix, giving a 768-number vector per patch.",
    "Step 4 · Add positions + [CLS]: a learned position vector is added to each patch so the model knows where it came from, and a special [CLS] token is put at the front.",
    "Step 5 · Transformer → classify: 12 encoder layers let every patch attend to every other. The [CLS] token's final vector goes through a small head that picks the class.",
  ];
  const ui = { canvas: get("vit-canvas"), img: get("vit-img"), p: get("vit-p"), pOut: get("vit-p-out"), next: get("vit-next"), back: get("vit-back"), replay: get("vit-replay"), steps: get("vit-steps"), chal: get("ch-vit") };
  if (ui.canvas && ui.p && ui.img) {
    const V = { step: 1, t: 1, raf: 0, seen16: false, seen8: false, touched: false };
    const P = () => PS[+ui.p.value] || 16;
    let stats = null, statsKey = "";
    function layout(w, h, count) {
      const wide = w >= 620;
      let S, ix, iy, ax, ay, aw, ah;
      if (wide) { S = Math.min(h - 70, w * 0.4); ix = 16; iy = 44; ax = ix + S + 34; ay = 44; aw = w - ax - 16; ah = h - ay - 24; }
      else { S = Math.min(w - 32, h * 0.46); ix = (w - S) / 2; iy = 40; ax = 16; ay = iy + S + 34; aw = w - 32; ah = h - ay - 12; }
      let s = 44, cols = 1, gap = 4;
      for (; s >= 3; s -= 1) { gap = s > 14 ? 4 : s > 6 ? 2 : 1; cols = Math.max(1, Math.floor((aw + gap) / (s + gap))); if (Math.ceil(count / cols) * (s + gap) <= ah) break; }
      return { S, ix, iy, ax, ay, aw, ah, s, cols, gap, wide };
    }
    const view = L.canvas(ui.canvas, (ctx, w, h, c) => {
      const kind = ui.img.value in CLASSES ? ui.img.value : "boat", p = P(), g = IMG / p, n = g * g;
      const src = source(kind, c);
      const key = kind + "|" + p + "|" + c.c1 + c.surface;
      if (key !== statsKey) { stats = patchStats(src, p); statsKey = key; }
      const lay = layout(w, h, n + 1), sc = lay.S / IMG;
      ctx.fillStyle = c.ink2; ctx.font = `700 12px ${c.font}`; ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
      ctx.fillText(`Image 224 × 224 · patch ${p} × ${p}`, lay.ix, lay.iy - 10);
      ctx.fillText(V.step >= 4 ? `Sequence: [CLS] + ${n} patches = ${n + 1} tokens` : `Sequence: ${n} patches`, lay.ax, lay.ay - 10);
      // image (faded where patches have left)
      ctx.imageSmoothingEnabled = true;
      ctx.globalAlpha = V.step >= 2 ? 0.25 : 1;
      ctx.drawImage(src.off, lay.ix, lay.iy, lay.S, lay.S);
      ctx.globalAlpha = 1;
      // grid
      ctx.strokeStyle = c.surface; ctx.lineWidth = p >= 14 ? 1.5 : 0.75;
      for (let k = 0; k <= g; k++) {
        const o = k * p * sc;
        ctx.beginPath(); ctx.moveTo(lay.ix + o, lay.iy); ctx.lineTo(lay.ix + o, lay.iy + lay.S); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(lay.ix, lay.iy + o); ctx.lineTo(lay.ix + lay.S, lay.iy + o); ctx.stroke();
      }
      ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.strokeRect(lay.ix, lay.iy, lay.S, lay.S);
      const slot = (k) => ({ x: lay.ax + (k % lay.cols) * (lay.s + lay.gap), y: lay.ay + Math.floor(k / lay.cols) * (lay.s + lay.gap) });
      // CLS slot
      const c0 = slot(0);
      if (V.step >= 4) {
        ctx.fillStyle = c.accent; ctx.fillRect(c0.x, c0.y, lay.s, lay.s);
        if (lay.s >= 16) { ctx.fillStyle = c.surface; ctx.font = `800 ${Math.min(12, lay.s * 0.3)}px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText("CLS", c0.x + lay.s / 2, c0.y + lay.s / 2); }
      } else if (V.step >= 2) {
        ctx.strokeStyle = c.line; ctx.setLineDash([3, 3]); ctx.strokeRect(c0.x + 0.5, c0.y + 0.5, lay.s - 1, lay.s - 1); ctx.setLineDash([]);
      }
      // patches
      if (V.step >= 2) {
        const spread = 0.6;
        stats.forEach((st, k) => {
          const d = slot(k + 1);
          let u = V.step === 2 ? L.clamp((V.t * (1 + spread) - spread * (k / n)), 0, 1) : 1;
          u = u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
          const sx = lay.ix + st.q * p * sc, sy = lay.iy + st.r * p * sc, ss = p * sc;
          const x = sx + (d.x - sx) * u, y = sy + (d.y - sy) * u, size = ss + (lay.s - ss) * u;
          if (V.step <= 2) ctx.drawImage(src.off, st.q * p, st.r * p, p, p, x, y, size, size);
          else {
            // projected vector: drawn as stripes tinted by the patch's colour
            ctx.fillStyle = st.col; ctx.fillRect(x, y, size, size);
            if (size >= 8) {
              const bands = 4;
              for (let b = 0; b < bands; b++) { ctx.fillStyle = fade(b % 2 ? c.surface : c.ink, 0.12 + 0.05 * b); ctx.fillRect(x + (b * size) / bands, y, size / bands - 0.5, size); }
            }
            if (V.step >= 4 && size >= 18) {
              ctx.fillStyle = fade(c.surface, 0.85); ctx.fillRect(x, y + size - 11, size, 11);
              ctx.fillStyle = c.ink; ctx.font = `700 9px ${c.mono}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
              ctx.fillText(String(k + 1), x + size / 2, y + size - 5);
            }
          }
          if (V.step >= 4 && size < 18) { ctx.fillStyle = fade(c.c5, 0.9); ctx.fillRect(x, y + size - Math.max(1, size * 0.18), size, Math.max(1, size * 0.18)); }
        });
      }
      // encoder box + classification
      if (V.step >= 5) {
        const rows = Math.ceil((n + 1) / lay.cols), bh = rows * (lay.s + lay.gap) + 8;
        ctx.strokeStyle = c.c4; ctx.lineWidth = 2.5; ctx.setLineDash([6, 4]);
        ctx.strokeRect(lay.ax - 5, lay.ay - 5, Math.min(lay.aw, lay.cols * (lay.s + lay.gap)) + 6, bh); ctx.setLineDash([]);
        ctx.fillStyle = c.c4; ctx.font = `700 12px ${c.font}`; ctx.textAlign = "right"; ctx.textBaseline = "alphabetic";
        ctx.fillText("Transformer encoder × 12 (everyone attends to everyone)", lay.ax + lay.aw, lay.ay + bh + 10);
        ctx.strokeStyle = c.accent; ctx.lineWidth = 3; ctx.strokeRect(c0.x - 2, c0.y - 2, lay.s + 4, lay.s + 4);
      }
    });

    function readout() {
      const p = P(), g = 224 / p, n = g * g, N = n + 1;
      if (ui.pOut) ui.pOut.textContent = `${p} × ${p}`;
      set("vit-grid", `${g} × ${g} = ${num(n)}`);
      set("vit-tokens", `(224/${p})·(224/${p}) + 1 = ${num(N)}`);
      set("vit-nums", `${p}·${p}·3 = ${num(p * p * 3)}`);
      set("vit-pairs", num(N * N));
      set("vit-step", STEP_TXT[V.step]);
      const kind = ui.img.value in CLASSES ? ui.img.value : "boat";
      set("vit-pred", V.step >= 5 ? CLASSES[kind].probs.map(([k, v]) => `${k} ${Math.round(v * 100)}%`).join(" · ") : "finish all 5 steps");
      if (ui.steps) L.$$("button[data-step]", ui.steps).forEach((b) => { const on = +b.dataset.step === V.step; b.classList.toggle("ghost", !on); b.setAttribute("aria-pressed", on ? "true" : "false"); });
      if (V.touched && p === 16) V.seen16 = true;
      if (V.touched && V.seen16 && p === 8) V.seen8 = true;
      set("vit-prog", `${V.seen16 ? "✓" : "○"} 197 tokens · ${V.seen8 ? "✓" : "○"} patch 8`);
      if (V.seen16 && V.seen8) L.challenge(ui.chal, true);
      view.redraw();
    }
    function stop() { if (V.raf) cancelAnimationFrame(V.raf); V.raf = 0; }
    function animateLineUp() {
      stop();
      if (L.reducedMotion()) { V.t = 1; readout(); return; }
      V.t = 0; const t0 = performance.now(), DUR = 1800;
      const tick = (t) => { V.t = Math.min(1, (t - t0) / DUR); view.paintNow(); if (V.t < 1) V.raf = requestAnimationFrame(tick); else V.raf = 0; };
      V.raf = requestAnimationFrame(tick);
    }
    function goStep(s) {
      const prev = V.step;
      V.step = L.clamp(s, 1, 5); V.touched = true;
      if (V.step === 2 && prev !== 2) { readout(); animateLineUp(); return; }
      stop(); V.t = 1; readout();
    }
    if (ui.next) ui.next.addEventListener("click", () => goStep(V.step + 1));
    if (ui.back) ui.back.addEventListener("click", () => goStep(V.step - 1));
    if (ui.replay) ui.replay.addEventListener("click", () => { V.step = 1; goStep(2); });
    if (ui.steps) ui.steps.addEventListener("click", (e) => { const b = e.target.closest("button[data-step]"); if (b) goStep(+b.dataset.step); });
    ui.p.addEventListener("input", () => { V.touched = true; stop(); V.t = 1; readout(); });
    ui.img.addEventListener("change", () => { V.touched = true; readout(); });
    readout();
  }

  /* ===================== Viz 2: illustrative attention from [CLS] ===================== */
  const at = { canvas: get("att-canvas"), layer: get("att-layer"), img: get("att-img"), chal: get("ch-att") };
  if (at.canvas && at.layer && at.img) {
    const A = { pick: -1, touched: false };
    const P2 = 16, G2 = IMG / P2;
    let geo = null;
    function attention(c) {
      const kind = at.img.value in CLASSES ? at.img.value : "boat";
      const st = patchStats(source(kind, c), P2);
      const r = L.rng(kind.length * 97 + 7);
      const layer = +at.layer.value, beta = 4.6 * Math.pow((layer - 1) / 11, 1.3);
      const sc = st.map((s) => beta * s.obj + 0.35 * r.normal() * (layer / 12));
      const mx = Math.max(...sc), e = sc.map((v) => Math.exp(v - mx)), z = e.reduce((a, b) => a + b, 0);
      return st.map((s, k) => ({ obj: s.obj, a: e[k] / z }));
    }
    let lastAtt = null;
    const view = L.canvas(at.canvas, (ctx, w, h, c) => {
      const kind = at.img.value in CLASSES ? at.img.value : "boat";
      const src = source(kind, c), att = attention(c); lastAtt = att;
      const S = Math.min(w - 32, h - 40), ix = (w - S) / 2, iy = 28, cell = S / G2;
      geo = { ix, iy, cell };
      ctx.drawImage(src.off, ix, iy, S, S);
      att.forEach((x, k) => {
        const r = Math.floor(k / G2), q = k % G2;
        const v = L.clamp((x.a * att.length) / 3, 0, 1);        // 1/3 of full brightness = an even share
        ctx.fillStyle = fade(c.surface, 0.78 * (1 - v));
        ctx.fillRect(ix + q * cell, iy + r * cell, cell, cell);
        ctx.fillStyle = fade(c.c5, 0.5 * v);
        ctx.fillRect(ix + q * cell, iy + r * cell, cell, cell);
      });
      ctx.strokeStyle = fade(c.surface, 0.35); ctx.lineWidth = 0.75;
      for (let k = 0; k <= G2; k++) { ctx.beginPath(); ctx.moveTo(ix + k * cell, iy); ctx.lineTo(ix + k * cell, iy + S); ctx.stroke(); ctx.beginPath(); ctx.moveTo(ix, iy + k * cell); ctx.lineTo(ix + S, iy + k * cell); ctx.stroke(); }
      if (A.pick >= 0) { const r = Math.floor(A.pick / G2), q = A.pick % G2; ctx.strokeStyle = c.accent; ctx.lineWidth = 3; ctx.strokeRect(ix + q * cell, iy + r * cell, cell, cell); }
      ctx.fillStyle = c.ink2; ctx.font = `700 12px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "alphabetic";
      ctx.fillText(`Where [CLS] looks in layer ${at.layer.value} (bright = more attention) · illustrative`, w / 2, 18);
    });
    function readout() {
      const att = lastAtt || attention(L.colors());
      const objShare = att.reduce((s, x) => s + (x.obj > 0.5 ? x.a : 0), 0);
      const objPatches = att.filter((x) => x.obj > 0.5).length;
      set("att-share", `${Math.round(objShare * 100)}%`);
      set("att-objn", `${objPatches} of ${att.length} patches`);
      const st = get("att-share-stat"); if (st) st.classList.toggle("good", objShare > 0.5);
      set("att-pick", A.pick >= 0 ? `row ${Math.floor(A.pick / G2) + 1}, col ${(A.pick % G2) + 1}: ${(att[A.pick].a * 100).toFixed(2)}%` : "tap a patch");
      set("att-uniform", `${(100 / att.length).toFixed(2)}%`);
      if (A.touched && objShare > 0.5) L.challenge(at.chal, true);
    }
    function refresh() { lastAtt = attention(L.colors()); readout(); view.redraw(); }
    at.layer.addEventListener("input", () => { A.touched = true; refresh(); });
    at.img.addEventListener("change", () => { A.touched = true; refresh(); });
    L.pointer(at.canvas, {
      down(p) {
        if (!geo) return;
        const q = Math.floor((p.x - geo.ix) / geo.cell), r = Math.floor((p.y - geo.iy) / geo.cell);
        if (q < 0 || r < 0 || q >= G2 || r >= G2) return;
        A.pick = r * G2 + q; A.touched = true; refresh();
      },
    });
    refresh();
  }
})();
