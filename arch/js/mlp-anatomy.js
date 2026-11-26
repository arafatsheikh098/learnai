/* Lesson: Anatomy of an MLP — an interactive network builder.
   Add/remove hidden layers, change widths, pick an input preset, and watch the drawing,
   the tensor shapes, the per-layer weight + bias counts and the memory update live. */
(function () {
  "use strict";
  const L = window.LearnAI;
  const canvasEl = document.getElementById("mlp-canvas");
  if (!L || !canvasEl) return;
  const get = (id) => document.getElementById(id);

  const PRESETS = {
    digit: { input: 784, output: 10, hidden: [128], inName: "pixels", outName: "digit scores ০–৯" },
    house: { input: 5, output: 1, hidden: [16, 8], inName: "flat features", outName: "price (lakh ৳)" },
    sensor: { input: 3, output: 3, hidden: [8], inName: "sensor readings", outName: "safe / watch / danger" },
  };
  const LADDER = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 160, 192, 256, 320, 384, 512, 640, 768, 1024, 1536, 2048];
  const BATCHES = [1, 8, 16, 32, 64, 128, 256];
  const MAX_HIDDEN = 5, MAX_WIDTH = 4096, MAX_OUT = 1000;

  const ui = {
    preset: get("mlp-preset"), layers: get("mlp-layers"), add: get("mlp-add"), pass: get("mlp-pass"),
    batch: get("mlp-batch"), batchOut: get("mlp-batch-out"), table: get("mlp-table"), chal: get("ch-mlp"),
    total: get("mlp-total"), mem: get("mlp-mem"), nh: get("mlp-nh"), sel: get("mlp-sel"), share: get("mlp-share"),
  };

  const S = { preset: "digit", input: 784, hidden: [128], output: 10, batch: 32, hover: -1, selected: -1, anim: -1, raf: 0 };

  const fmt = (n) => n.toLocaleString("en-US");
  const compact = (n) => (n >= 1e6 ? +(n / 1e6).toFixed(n >= 1e7 ? 0 : 1) + "M" : n >= 1e4 ? Math.round(n / 1e3) + "k" : fmt(n));
  function bytes(n) {
    if (n < 1e3) return n + " bytes";
    if (n < 1e6) return +(n / 1e3).toFixed(1) + " KB";
    if (n < 1e9) return +(n / 1e6).toFixed(2) + " MB";
    return +(n / 1e9).toFixed(2) + " GB";
  }
  const sizes = () => [S.input, ...S.hidden, S.output];
  const colName = (i, n) => (i === 0 ? "Input" : i === n - 1 ? "Output" : `Hidden ${i}`);
  const shortName = (i, n) => (i === 0 ? "In" : i === n - 1 ? "Out" : `H${i}`);
  function layerParams() {
    const s = sizes(), out = [];
    for (let i = 1; i < s.length; i++) out.push({ nin: s[i - 1], nout: s[i], w: s[i - 1] * s[i], b: s[i], p: s[i - 1] * s[i] + s[i] });
    return out;
  }

  // ---------------- tiny 28×28 Bangla digit, rendered once from a font ----------------
  let digitPix = null;
  function makeDigit(font) {
    try {
      const off = document.createElement("canvas"); off.width = 28; off.height = 28;
      const g = off.getContext("2d");
      g.fillStyle = L.colors().ink; g.textAlign = "center"; g.textBaseline = "middle";
      g.font = `700 24px "Noto Sans Bengali", "Bangla Sangam MN", "Nirmala UI", "Vrinda", ${font}`;
      g.fillText("৩", 14, 15);
      const d = g.getImageData(0, 0, 28, 28).data, a = new Float32Array(784);
      let sum = 0;
      for (let i = 0; i < 784; i++) { a[i] = d[i * 4 + 3] / 255; sum += a[i]; }
      digitPix = sum > 8 ? a : null;   // no Bengali font -> skip the picture
    } catch (e) { digitPix = null; }
  }

  // ---------------- drawing ----------------
  let geom = null;
  const view = L.canvas(canvasEl, (ctx, w, h, c) => {
    const s = sizes(), N = s.length;
    const narrow = w < 520;
    const thumb = S.preset === "digit" && w >= 560 && digitPix;
    const padL = thumb ? 118 : narrow ? 26 : 40, padR = narrow ? 30 : 46;
    const top = narrow ? 40 : 34, bottom = narrow ? 48 : 62;
    const colX = (i) => padL + ((w - padL - padR) * i) / (N - 1);
    const gapX = (w - padL - padR) / (N - 1);
    const r = L.clamp(Math.min(gapX * 0.16, (h - top - bottom) / 26), 4, 10);
    const slot = 2 * r + 6;
    const maxShow = L.clamp(Math.floor((h - top - bottom) / slot), 3, 12);
    const midY = top + (h - top - bottom) / 2;

    // node positions per column; when a layer is too big, show the first few + a "+N" marker
    const cols = s.map((n, i) => {
      const show = n <= maxShow ? n : maxShow - 1;
      const slots = n <= maxShow ? n : maxShow;
      const ys = [];
      for (let k = 0; k < slots; k++) ys.push(midY + (k - (slots - 1) / 2) * slot);
      return { x: colX(i), n, show, ys, more: n > maxShow ? n - show : 0 };
    });
    geom = { cols, gapX };
    const active = S.hover >= 0 ? S.hover : S.selected;
    const animCol = S.anim >= 0 ? S.anim : -1;

    // digit picture + flatten arrow
    if (thumb) {
      const cell = 2.6, size = cell * 28, ox = 14, oy = midY - size / 2;
      ctx.fillStyle = c.surface2; ctx.fillRect(ox - 3, oy - 3, size + 6, size + 6);
      ctx.fillStyle = c.ink;
      for (let i = 0; i < 784; i++) {
        const v = digitPix[i];
        if (v < 0.05) continue;
        ctx.globalAlpha = Math.min(1, v * 1.1);
        ctx.fillRect(ox + (i % 28) * cell, oy + Math.floor(i / 28) * cell, cell, cell);
      }
      ctx.globalAlpha = 1;
      ctx.strokeStyle = c.line; ctx.strokeRect(ox - 3.5, oy - 3.5, size + 7, size + 7);
      ctx.fillStyle = c.muted; ctx.font = `600 11px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "top";
      ctx.fillText("28 × 28 image", ox + size / 2, oy + size + 8);
      ctx.fillText("flatten →", ox + size / 2 + 4, oy - 22);
      ctx.strokeStyle = c.muted; ctx.lineWidth = 1.2; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(ox + size + 6, midY); ctx.lineTo(colX(0) - r - 8, midY); ctx.stroke(); ctx.setLineDash([]);
    }

    // edges
    for (let i = 0; i < N - 1; i++) {
      const A = cols[i], B = cols[i + 1];
      const hot = active === i + 1, flow = animCol >= 0 && animCol >= i && animCol < i + 1;
      ctx.strokeStyle = hot || flow ? c.accent : c.muted;
      ctx.lineWidth = hot ? 1.1 : 0.8;
      const pairs = A.ys.length * B.ys.length;
      ctx.globalAlpha = hot ? 0.55 : flow ? 0.7 : Math.max(0.13, Math.min(0.35, 10 / pairs));
      ctx.beginPath();
      A.ys.forEach((ya, ka) => B.ys.forEach((yb, kb) => {
        if ((A.more && ka === A.ys.length - 1) || (B.more && kb === B.ys.length - 1)) return;
        ctx.moveTo(A.x + r, ya); ctx.lineTo(B.x - r, yb);
      }));
      ctx.stroke();
      // a moving signal while "Pass a batch" runs
      if (flow) {
        const t = animCol - i;
        ctx.globalAlpha = 1; ctx.fillStyle = c.accent;
        A.ys.forEach((ya, ka) => {
          if (A.more && ka === A.ys.length - 1) return;
          const yb = B.ys[(ka * 3) % B.ys.length];
          ctx.beginPath(); ctx.arc(L.lerp(A.x + r, B.x - r, t), L.lerp(ya, yb, t), 2.4, 0, Math.PI * 2); ctx.fill();
        });
      }
      ctx.globalAlpha = 1;
    }

    // nodes
    cols.forEach((col, i) => {
      const stroke = i === 0 ? c.c1 : i === N - 1 ? c.c2 : c.c4;
      const lit = active === i || (animCol >= 0 && Math.abs(animCol - i) < 0.35);
      col.ys.forEach((y, k) => {
        if (col.more && k === col.ys.length - 1) {
          // "⋮ +N" marker for neurons we can't draw
          ctx.fillStyle = c.muted;
          for (let d = -1; d <= 1; d++) { ctx.beginPath(); ctx.arc(col.x, y - slot * 0.32 + d * 3.6, 1.5, 0, Math.PI * 2); ctx.fill(); }
          ctx.fillStyle = c.ink2; ctx.font = `700 ${narrow ? 10 : 11}px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "top";
          ctx.fillText("+" + compact(col.more), col.x, y - 2);
          return;
        }
        ctx.beginPath(); ctx.arc(col.x, y, r, 0, Math.PI * 2);
        ctx.fillStyle = lit ? c.accentSoft : c.surface; ctx.fill();
        ctx.lineWidth = lit ? 2.4 : 1.6; ctx.strokeStyle = lit ? c.accent : stroke; ctx.stroke();
      });
      // labels under each column
      ctx.textAlign = "center"; ctx.textBaseline = "top";
      const by = h - bottom + 8;
      ctx.fillStyle = lit ? c.accent : c.muted; ctx.font = `600 ${narrow ? 10 : 11}px ${c.font}`;
      ctx.fillText(narrow || gapX < 90 ? shortName(i, N) : colName(i, N), col.x, by);
      ctx.fillStyle = c.ink; ctx.font = `700 ${narrow ? 11 : 13}px ${c.mono}`;
      ctx.fillText(compact(col.n), col.x, by + 14);
      if (gapX >= 74) {
        ctx.fillStyle = c.ink2; ctx.font = `11px ${c.mono}`;
        ctx.fillText(`(${S.batch}, ${col.n})`, col.x, by + 32);
      }
    });

    // parameter count of each connection, written in the gap between the column labels
    const lp = layerParams();
    ctx.textBaseline = "middle"; ctx.textAlign = "center";
    const by = h - bottom + 8;
    lp.forEach((p, i) => {
      if (gapX < 64) return;                  // too tight on a phone: the table below has the numbers
      const x = (colX(i) + colX(i + 1)) / 2;
      const txt = gapX < 110 ? compact(p.p) : fmt(p.p);
      ctx.font = `700 ${narrow ? 10 : 11}px ${c.mono}`;
      const tw = ctx.measureText(txt).width + 10;
      const on = active === i + 1;
      ctx.fillStyle = on ? c.accent : c.surface2;
      ctx.fillRect(x - tw / 2, by + 13, tw, 18);
      ctx.fillStyle = on ? c.surface : c.ink2;
      ctx.fillText(txt, x, by + 22.5);
      ctx.fillStyle = c.muted; ctx.font = `${narrow ? 9 : 10}px ${c.font}`;
      ctx.fillText(gapX < 110 ? "params" : "weights + biases", x, by + 5);
    });
  });
  makeDigit(L.colors().font);

  // ---------------- editor (HTML cards) ----------------
  function stepVal(v, dir, max) {
    if (dir > 0) { const nx = LADDER.find((x) => x > v); return Math.min(max, nx || v * 2); }
    const pv = LADDER.slice().reverse().find((x) => x < v); return Math.max(1, pv || 1);
  }
  function card(label, value, max, onSet, onRemove) {
    const inp = L.h("input", { type: "number", min: 1, max, value, inputmode: "numeric", "aria-label": `${label}: number of neurons` });
    const set = (v) => { v = Math.round(+v); if (!isFinite(v) || v < 1) v = 1; v = Math.min(max, v); inp.value = v; onSet(v); };
    inp.addEventListener("change", () => set(inp.value));
    inp.addEventListener("input", () => { if (inp.value !== "" && +inp.value >= 1) { const v = Math.min(max, Math.round(+inp.value)); onSet(v); } });
    return L.h("div", { class: "mlp-card" },
      L.h("span", { class: "mlp-card-title" }, label,
        onRemove ? L.h("button", { type: "button", class: "mlp-x", "aria-label": `Remove ${label}`, title: "Remove this layer", onclick: onRemove }, "×") : null),
      L.h("span", { class: "mlp-step" },
        L.h("button", { type: "button", class: "btn ghost", "aria-label": `Fewer neurons in ${label}`, onclick: () => set(stepVal(+inp.value, -1, max)) }, "−"),
        inp,
        L.h("button", { type: "button", class: "btn ghost", "aria-label": `More neurons in ${label}`, onclick: () => set(stepVal(+inp.value, 1, max)) }, "+")));
  }
  function renderEditor() {
    if (!ui.layers) return;
    const kids = [L.h("div", { class: "mlp-card mlp-fixed" },
      L.h("span", { class: "mlp-card-title" }, "Input"),
      L.h("span", { class: "mlp-fixed-n" }, fmt(S.input), L.h("small", {}, " " + PRESETS[S.preset].inName)))];
    S.hidden.forEach((n, i) => kids.push(card(`Hidden ${i + 1}`, n, MAX_WIDTH, (v) => { S.hidden[i] = v; update(); },
      () => { S.hidden.splice(i, 1); if (S.selected > S.hidden.length + 1) S.selected = -1; renderEditor(); update(); })));
    kids.push(card("Output", S.output, MAX_OUT, (v) => { S.output = v; update(); }, null));
    ui.layers.replaceChildren(...kids);
    if (ui.add) ui.add.disabled = S.hidden.length >= MAX_HIDDEN;
  }

  // ---------------- table + readouts ----------------
  function update() {
    const s = sizes(), N = s.length, lp = layerParams();
    const total = lp.reduce((a, p) => a + p.p, 0);
    const set = (el, t) => { if (el) el.textContent = t; };
    set(ui.total, fmt(total));
    set(ui.mem, bytes(total * 4));
    set(ui.nh, String(S.hidden.length));
    const big = lp.reduce((m, p, i) => (p.p > lp[m].p ? i : m), 0);
    set(ui.share, `${colName(big + 1, N)} · ${+((100 * lp[big].p) / total).toFixed(1)}%`);

    if (ui.table) {
      const rows = [L.h("tr", { class: S.selected === 0 ? "mlp-row-on" : "" },
        L.h("td", {}, "Input"), L.h("td", {}, L.h("code", {}, `(${S.batch}, ${fmt(S.input)})`)), L.h("td", {}, "–"), L.h("td", {}, "–"), L.h("td", {}, "0"))];
      lp.forEach((p, i) => rows.push(L.h("tr", { class: S.selected === i + 1 ? "mlp-row-on" : "" },
        L.h("td", {}, colName(i + 1, N)),
        L.h("td", {}, L.h("code", {}, `(${S.batch}, ${fmt(p.nout)})`)),
        L.h("td", {}, `${fmt(p.nin)} × ${fmt(p.nout)} = ${fmt(p.w)}`),
        L.h("td", {}, fmt(p.b)),
        L.h("td", {}, L.h("strong", {}, fmt(p.p))))));
      rows.push(L.h("tr", { class: "mlp-total-row" }, L.h("td", { colspan: "4" }, L.h("strong", {}, "Whole network")), L.h("td", {}, L.h("strong", {}, fmt(total)))));
      ui.table.replaceChildren(...rows);
    }
    if (ui.sel) {
      const k = S.selected;
      if (k < 0 || k >= N) ui.sel.textContent = "Tap a layer in the drawing to inspect it.";
      else if (k === 0) ui.sel.innerHTML = `<strong>Input</strong>: ${fmt(S.input)} numbers per example, so a batch is a <code>(${S.batch}, ${fmt(S.input)})</code> table. The input layer has <strong>no</strong> weights. It just holds the data.`;
      else {
        const p = lp[k - 1];
        ui.sel.innerHTML = `<strong>${colName(k, N)}</strong>: <code>(${S.batch}, ${fmt(p.nin)})</code> × W <code>(${fmt(p.nin)}, ${fmt(p.nout)})</code> + b <code>(${fmt(p.nout)})</code> → <code>(${S.batch}, ${fmt(p.nout)})</code>. That is ${fmt(p.w)} weights + ${fmt(p.b)} biases = <strong>${fmt(p.p)}</strong> parameters.`;
      }
    }
    const ok = S.preset === "digit" && S.input === 784 && S.output === 10 && S.hidden.length >= 2 && S.hidden.every((n) => n >= 16) && total < 50000;
    const st = ui.total && ui.total.parentElement;
    if (st) st.className = "stat " + (S.preset === "digit" && S.hidden.length >= 2 ? (total < 50000 ? "good" : "bad") : "");
    L.challenge(ui.chal, ok);
    view.redraw();
  }

  // ---------------- "pass a batch through" animation ----------------
  function stopAnim() { if (S.raf) cancelAnimationFrame(S.raf); S.raf = 0; S.anim = -1; }
  function pass() {
    stopAnim();
    const N = sizes().length;
    if (L.reducedMotion()) { S.selected = N - 1; update(); return; }
    const t0 = performance.now(), dur = 520 * (N - 1);
    const tick = (now) => {
      const t = Math.min(1, (now - t0) / dur);
      S.anim = t * (N - 1);
      view.paintNow();
      if (t < 1) S.raf = requestAnimationFrame(tick);
      else { S.raf = 0; S.anim = -1; S.selected = N - 1; update(); }
    };
    S.raf = requestAnimationFrame(tick);
  }

  // ---------------- wiring ----------------
  function nearestCol(p) {
    if (!geom) return -1;
    let best = -1, bd = Infinity;
    geom.cols.forEach((col, i) => { const d = Math.abs(p.x - col.x); if (d < bd) { bd = d; best = i; } });
    return bd < Math.max(24, geom.gapX / 2) ? best : -1;
  }
  L.pointer(canvasEl, {
    move(p) { const k = nearestCol(p); if (k !== S.hover) { S.hover = k; view.redraw(); } },
    down(p) { const k = nearestCol(p); S.selected = k === S.selected ? -1 : k; update(); },
    leave() { if (S.hover !== -1) { S.hover = -1; view.redraw(); } },
  });
  function applyPreset(key) {
    const P = PRESETS[key] || PRESETS.digit;
    S.preset = PRESETS[key] ? key : "digit";
    S.input = P.input; S.output = P.output; S.hidden = P.hidden.slice(); S.selected = -1;
    renderEditor(); update();
  }
  if (ui.preset) ui.preset.addEventListener("change", () => applyPreset(ui.preset.value));
  if (ui.add) ui.add.addEventListener("click", () => {
    if (S.hidden.length >= MAX_HIDDEN) return;
    const last = S.hidden.length ? S.hidden[S.hidden.length - 1] : Math.min(64, S.input);
    S.hidden.push(Math.max(1, Math.min(MAX_WIDTH, last)));
    renderEditor(); update();
  });
  if (ui.pass) ui.pass.addEventListener("click", pass);
  if (ui.batch) {
    const syncB = () => { S.batch = BATCHES[+ui.batch.value] || 32; if (ui.batchOut) ui.batchOut.textContent = String(S.batch); };
    ui.batch.addEventListener("input", () => { syncB(); update(); });
    syncB();
  }

  applyPreset(ui.preset ? ui.preset.value : "digit");
})();
