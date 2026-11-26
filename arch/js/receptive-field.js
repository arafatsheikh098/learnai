/* Lesson: Pooling & Receptive Field.
   Viz 1: side view of a conv/pool stack on a 32-pixel row; tap a neuron to see its cone + 2D patch.
   Viz 2: max vs average pooling on a 4x4 grid of numbers. */
(function () {
  "use strict";
  const L = window.LearnAI;
  if (!L) return;
  const get = (id) => document.getElementById(id);

  // =========================== receptive field stack ===========================
  (function () {
    const el = get("rf-canvas");
    if (!el) return;
    const N0 = 32, MAXL = 8;
    const KIND = {
      conv: { k: 3, s: 1, p: 1, name: "conv 3×3", short: "conv" },
      s2: { k: 3, s: 2, p: 1, name: "conv 3×3 /2", short: "conv/2" },
      pool: { k: 2, s: 2, p: 0, name: "max-pool 2×2", short: "pool" },
    };
    const START = ["conv", "conv", "pool", "conv"];
    let layers = START.slice();
    let sel = null;   // {l, i}
    let geo = null;

    function stats(list) {
      const st = [{ n: N0, r: 1, j: 1, off: 0 }];
      for (const name of list) {
        const K = KIND[name], prev = st[st.length - 1];
        st.push({
          n: Math.floor((prev.n + 2 * K.p - K.k) / K.s) + 1,
          r: prev.r + (K.k - 1) * prev.j,
          j: prev.j * K.s,
          off: prev.off + K.p * prev.j,
          K,
        });
      }
      return st;
    }
    // unclipped index intervals for every layer below (l, i)
    function cone(st, l, i) {
      const iv = [];
      let a = i, b = i;
      iv[l] = [a, b];
      for (let m = l; m >= 1; m--) {
        const K = st[m].K;
        a = a * K.s - K.p; b = b * K.s - K.p + K.k - 1;
        iv[m - 1] = [a, b];
      }
      return iv;
    }
    const clip = (iv, n) => [Math.max(0, iv[0]), Math.min(n - 1, iv[1])];
    function topCoversAll(st) {
      const l = st.length - 1;
      for (let i = 0; i < st[l].n; i++) {
        const c0 = clip(cone(st, l, i)[0], N0);
        if (c0[0] === 0 && c0[1] === N0 - 1) return true;
      }
      return false;
    }

    function layout(w, h, rows) {
      const wide = w >= 620;
      const inset = wide ? Math.min(190, h - 90, w * 0.28) : Math.min(w - 120, 170);
      const sideW = wide ? w - inset - 40 : w;
      const sideH = wide ? h : h - inset - 46;
      const marginX = 14;
      const cw = (sideW - 2 * marginX) / (N0 + 2);
      const x0 = marginX + cw;            // input pixel 0 starts here (one cell margin for padding)
      const top = 58, bottom = 18;
      const rowH = Math.min(56, (sideH - top - bottom) / rows);
      const yBottom = top + (rows - 1) * rowH + Math.max(0, (sideH - top - bottom - rows * rowH) / 2);
      return {
        wide, cw, x0, rowH, yBottom, boxH: Math.max(7, rowH * 0.46),
        inset, ix: wide ? w - inset - 16 : (w - inset) / 2, iy: wide ? (h - inset) / 2 + 10 : sideH + 26,
      };
    }
    const rowY = (G, l) => G.yBottom - l * G.rowH;

    function sceneColour(c, r, q) {
      // a stylised boat on the Karnaphuli, drawn only from theme colours
      const sun = (q - 24) ** 2 + (r - 7) ** 2 <= 12;
      if (sun) return L.alpha(c.c5, 0.9);
      const hill = r > 13 - 4 * Math.exp(-((q - 8) ** 2) / 40) - 2.5 * Math.exp(-((q - 17) ** 2) / 30) && r <= 15;
      if (hill) return L.alpha(c.c3, 0.7);
      if (r <= 15) return L.alpha(c.c1, 0.12);
      const hull = r >= 20 && r <= 22 && q >= 10 + (r - 20) && q <= 21 - (r - 20);
      if (hull) return L.alpha(c.c2, 0.95);
      const sail = r >= 12 && r < 20 && q >= 15 && q - 15 <= (r - 12) * 0.6;
      if (sail) return L.alpha(c.ink, 0.55);
      return L.alpha(c.c1, 0.45 + 0.08 * Math.sin(q * 0.9 + r * 1.7));
    }

    const view = L.canvas(el, (ctx, w, h, c) => {
      const st = stats(layers);
      const rows = st.length;
      const G = (geo = layout(w, h, rows));
      const iv = sel ? cone(st, sel.l, sel.i) : null;
      const box = (l, i) => {
        // neurons of a layer are tiled evenly across the input width (a size-16 layer gets 2 px per neuron)
        const span = (N0 / st[l].n) * G.cw;
        const gap = Math.min(2, span * 0.15);
        return { x: G.x0 + i * span + gap / 2, w: Math.max(2, span - gap), y: rowY(G, l) - G.boxH / 2, h: G.boxH };
      };
      // cone polygons
      if (iv) {
        for (let l = sel.l; l >= 1; l--) {
          const up = clip(iv[l], st[l].n), dn = clip(iv[l - 1], st[l - 1].n);
          const a1 = box(l, up[0]), b1 = box(l, up[1]), a0 = box(l - 1, dn[0]), b0 = box(l - 1, dn[1]);
          ctx.fillStyle = L.alpha(c.accent, 0.13);
          ctx.beginPath();
          ctx.moveTo(a1.x, a1.y + a1.h); ctx.lineTo(b1.x + b1.w, b1.y + b1.h);
          ctx.lineTo(b0.x + b0.w, b0.y); ctx.lineTo(a0.x, a0.y); ctx.closePath(); ctx.fill();
        }
      }
      // rows
      for (let l = 0; l < rows; l++) {
        const S = st[l];
        const inCone = iv && l <= sel.l ? clip(iv[l], S.n) : null;
        for (let i = 0; i < S.n; i++) {
          const B = box(l, i);
          const on = inCone && i >= inCone[0] && i <= inCone[1];
          const isSel = sel && sel.l === l && sel.i === i;
          ctx.fillStyle = isSel ? c.accent : on ? L.alpha(c.accent, 0.5) : l === 0 ? L.alpha(c.c1, 0.22) : S.K.name.startsWith("max") ? L.alpha(c.c5, 0.35) : L.alpha(c.c4, 0.28);
          ctx.fillRect(B.x, B.y, B.w, B.h);
        }
        // padding the layer above reaches into
        if (inCone && l < sel.l) {
          const p = st[l + 1].K.p, raw = iv[l];
          ctx.setLineDash([3, 3]); ctx.strokeStyle = c.accent; ctx.lineWidth = 1;
          for (let i = Math.max(raw[0], -p); i <= Math.min(raw[1], S.n - 1 + p); i++) {
            if (i >= 0 && i < S.n) continue;
            const B = box(l, i);
            ctx.strokeRect(B.x + 0.5, B.y + 0.5, B.w - 1, B.h - 1);
          }
          ctx.setLineDash([]);
        }
        // row label
        ctx.fillStyle = c.muted; ctx.font = `600 10.5px ${c.font}`; ctx.textAlign = "left"; ctx.textBaseline = "bottom";
        const lab = l === 0 ? `input · 32 px` : `L${l} ${S.K.name} · ${S.n}`;
        ctx.fillText(lab, G.x0 - G.cw, rowY(G, l) - G.boxH / 2 - 2);
        if (l > 0 && G.wide) {
          ctx.textAlign = "right"; ctx.fillStyle = sel && sel.l === l ? c.accent : c.muted;
          ctx.fillText(`sees ${S.r}`, G.x0 + (N0 + 1) * G.cw, rowY(G, l) - G.boxH / 2 - 2);
        }
      }
      // 2D inset
      const I = G.inset, cs = I / N0;
      ctx.fillStyle = c.ink2; ctx.font = `600 11.5px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
      ctx.fillText("the input, seen from above", G.ix + I / 2, G.iy - 6);
      for (let r = 0; r < N0; r++) for (let q = 0; q < N0; q++) {
        ctx.fillStyle = c.surface; ctx.fillRect(G.ix + q * cs, G.iy + r * cs, cs + 0.3, cs + 0.3);
        ctx.fillStyle = sceneColour(c, r, q); ctx.fillRect(G.ix + q * cs, G.iy + r * cs, cs + 0.3, cs + 0.3);
      }
      if (iv) {
        const S = st[sel.l];
        const midRow = Math.floor(S.n / 2);
        const colI = clip(iv[0], N0), rowI = clip(cone(st, sel.l, midRow)[0], N0);
        ctx.fillStyle = L.alpha(c.surface, 0.72);
        ctx.beginPath();
        ctx.rect(G.ix, G.iy, I, I);
        ctx.rect(G.ix + colI[0] * cs, G.iy + rowI[0] * cs, (colI[1] - colI[0] + 1) * cs, (rowI[1] - rowI[0] + 1) * cs);
        ctx.fill("evenodd");
        ctx.strokeStyle = c.accent; ctx.lineWidth = 2.5;
        ctx.strokeRect(G.ix + colI[0] * cs, G.iy + rowI[0] * cs, (colI[1] - colI[0] + 1) * cs, (rowI[1] - rowI[0] + 1) * cs);
      }
      ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.strokeRect(G.ix, G.iy, I, I);
      ctx.fillStyle = c.muted; ctx.font = `10.5px ${c.font}`; ctx.textBaseline = "top";
      ctx.fillText("(neuron in the middle row)", G.ix + I / 2, G.iy + I + 5);
    });

    function selectTop() {
      const st = stats(layers);
      const l = st.length - 1;
      sel = { l, i: Math.floor((st[l].n - 1) / 2) };
    }

    function refresh() {
      const st = stats(layers);
      const Lc = st.length - 1;
      if (!sel || sel.l > Lc || sel.i >= st[sel.l].n) selectTop();
      const S = st[sel.l];
      const iv = cone(st, sel.l, sel.i);
      const c0 = clip(iv[0], N0), seen = c0[1] - c0[0] + 1;
      const set = (id, s) => { const e = get(id); if (e) e.textContent = s; };
      set("rf-layers", `${Lc}`);
      set("rf-top", `${st[Lc].n} × ${st[Lc].n}`);
      set("rf-sel", sel.l === 0 ? `input pixel ${sel.i + 1}` : `layer ${sel.l}, #${sel.i + 1}`);
      set("rf-sees", seen === S.r ? `${S.r} × ${S.r} pixels` : `${seen} × ${seen} real pixels (window ${S.r} × ${S.r})`);
      const ss = get("rf-sees-stat"); if (ss) ss.className = "stat" + (seen === N0 ? " good" : "");
      const f = get("rf-formula");
      if (f) {
        if (sel.l === 0) f.innerHTML = `<span class="eq"><var>r</var> = 1</span> <span class="eq">(an input pixel only sees itself)</span>`;
        else {
          const terms = [];
          for (let l = 1; l <= sel.l; l++) terms.push(`<span class="${st[l].K.s > 1 ? "hl2" : "hl4"}">${st[l].K.k - 1}×${st[l - 1].j}</span>`);
          f.innerHTML = `<span class="eq"><var>r</var><sub>${sel.l}</sub> = 1 + </span>${terms.map((t, ix) => `<span class="eq">${t}${ix < terms.length - 1 ? " +" : ""}</span>`).join(" ")} <span class="eq">= <strong>${S.r}</strong></span>`;
        }
      }
      // buttons
      const full = Lc >= MAXL, last = st[Lc];
      [["rf-add-conv", "conv"], ["rf-add-s2", "s2"], ["rf-add-pool", "pool"]].forEach(([id, k]) => {
        const b = get(id); if (!b) return;
        const K = KIND[k];
        b.disabled = full || Math.floor((last.n + 2 * K.p - K.k) / K.s) + 1 < 1;
      });
      const pop = get("rf-pop"); if (pop) pop.disabled = Lc === 0;
      L.challenge(get("ch-rf"), Lc >= 1 && Lc <= 5 && topCoversAll(st));
      view.redraw();
    }

    function add(kind) {
      const st = stats(layers);
      const last = st[st.length - 1], K = KIND[kind];
      if (layers.length >= MAXL || Math.floor((last.n + 2 * K.p - K.k) / K.s) + 1 < 1) return;
      layers.push(kind); selectTop(); refresh();
    }
    const on = (id, fn) => { const b = get(id); if (b) b.addEventListener("click", fn); };
    on("rf-add-conv", () => add("conv"));
    on("rf-add-s2", () => add("s2"));
    on("rf-add-pool", () => add("pool"));
    on("rf-pop", () => { if (layers.length) { layers.pop(); selectTop(); refresh(); } });
    on("rf-reset", () => { layers = START.slice(); selectTop(); refresh(); });

    function pick(pt) {
      if (!geo) return;
      const st = stats(layers);
      const l = Math.round((geo.yBottom - pt.y) / geo.rowH);
      if (l < 0 || l >= st.length || Math.abs(geo.yBottom - l * geo.rowH - pt.y) > geo.rowH * 0.5) return;
      const S = st[l];
      const i = L.clamp(Math.floor((pt.x - geo.x0) / ((N0 / S.n) * geo.cw)), 0, S.n - 1);
      if (!sel || sel.l !== l || sel.i !== i) { sel = { l, i }; refresh(); }
    }
    L.pointer(el, { down: pick, move: (pt, e, isDown) => { if (isDown || e.pointerType === "mouse") pick(pt); } });

    selectTop();
    refresh();
  })();

  // =========================== max vs average pooling ===========================
  (function () {
    const el = get("pool-canvas");
    if (!el) return;
    let seed = 7;
    let vals = [];
    let mode = "max";
    let hover = -1;
    let geo = null;
    function fresh() { const r = L.rng(seed++); vals = Array.from({ length: 16 }, () => Math.floor(r() * 10)); }
    const block = (r, q) => Math.floor(r / 2) * 2 + Math.floor(q / 2);
    function pooled() {
      const out = [];
      for (let b = 0; b < 4; b++) {
        const br = Math.floor(b / 2) * 2, bq = (b % 2) * 2;
        const cells = [vals[br * 4 + bq], vals[br * 4 + bq + 1], vals[(br + 1) * 4 + bq], vals[(br + 1) * 4 + bq + 1]];
        out.push(mode === "max" ? Math.max(...cells) : cells.reduce((a, v) => a + v, 0) / 4);
      }
      return out;
    }
    const fmt = (v) => (Number.isInteger(v) ? String(v) : v.toFixed(2));
    const tints = (c) => [c.c1, c.c2, c.c3, c.c4];

    const view = L.canvas(el, (ctx, w, h, c) => {
      const gapX = Math.min(80, w * 0.16);
      const cell = Math.min((h - 56) / 4, (w - gapX - 32) / 6);
      const inW = 4 * cell, outC = cell, outW = 2 * outC;
      const x0 = (w - (inW + gapX + outW)) / 2, y0 = (h - inW) / 2 + 8;
      const ox = x0 + inW + gapX, oy = y0 + (inW - outW) / 2;
      geo = { x0, y0, cell, ox, oy, outC };
      const T = tints(c), out = pooled();
      ctx.font = `600 ${Math.round(cell * 0.38)}px ${c.mono}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      for (let r = 0; r < 4; r++) for (let q = 0; q < 4; q++) {
        const b = block(r, q), v = vals[r * 4 + q];
        const x = x0 + q * cell, y = y0 + r * cell;
        ctx.fillStyle = L.alpha(T[b], hover === b ? 0.38 : 0.2); ctx.fillRect(x, y, cell, cell);
        ctx.strokeStyle = c.surface; ctx.lineWidth = 2; ctx.strokeRect(x, y, cell, cell);
        // in max mode, outline the (first) biggest number of each block
        let first = false;
        if (mode === "max") {
          const br = Math.floor(b / 2) * 2, bq = (b % 2) * 2;
          const f = [[br, bq], [br, bq + 1], [br + 1, bq], [br + 1, bq + 1]].find(([rr, qq]) => vals[rr * 4 + qq] === out[b]);
          first = !!f && f[0] === r && f[1] === q;
        }
        if (first) { ctx.strokeStyle = T[b]; ctx.lineWidth = 3; ctx.strokeRect(x + 3, y + 3, cell - 6, cell - 6); }
        ctx.fillStyle = c.ink; ctx.fillText(String(v), x + cell / 2, y + cell / 2 + 1);
      }
      for (let b = 0; b < 4; b++) {
        const x = ox + (b % 2) * outC, y = oy + Math.floor(b / 2) * outC;
        ctx.fillStyle = L.alpha(T[b], hover === b ? 0.6 : 0.42); ctx.fillRect(x, y, outC, outC);
        ctx.strokeStyle = c.surface; ctx.lineWidth = 2; ctx.strokeRect(x, y, outC, outC);
        ctx.fillStyle = c.ink; ctx.font = `700 ${Math.round(outC * (out[b] % 1 ? 0.28 : 0.38))}px ${c.mono}`;
        ctx.fillText(fmt(out[b]), x + outC / 2, y + outC / 2 + 1);
      }
      // arrow + labels
      const ay = y0 + inW / 2;
      ctx.strokeStyle = c.muted; ctx.fillStyle = c.muted; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(x0 + inW + 8, ay); ctx.lineTo(ox - 10, ay); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(ox - 4, ay); ctx.lineTo(ox - 11, ay - 4); ctx.lineTo(ox - 11, ay + 4); ctx.closePath(); ctx.fill();
      ctx.fillStyle = c.ink2; ctx.font = `600 12px ${c.font}`; ctx.textBaseline = "bottom";
      ctx.fillText("feature map 4×4", x0 + inW / 2, y0 - 6);
      ctx.fillText(mode === "max" ? "max 2×2" : "average 2×2", ox + outW / 2, oy - 6);
      ctx.font = `10.5px ${c.font}`; ctx.fillStyle = c.muted; ctx.textBaseline = "top";
      ctx.fillText("stride 2", (x0 + inW + ox) / 2, ay + 6);
    });

    function refresh() {
      const m = get("pool-mode");
      if (m) m.textContent = mode === "max" ? "max: keep the biggest" : "average: blend all four";
      const bm = get("pool-max"), ba = get("pool-avg");
      if (bm) { bm.setAttribute("aria-pressed", mode === "max" ? "true" : "false"); bm.className = mode === "max" ? "btn" : "btn ghost"; }
      if (ba) { ba.setAttribute("aria-pressed", mode === "avg" ? "true" : "false"); ba.className = mode === "avg" ? "btn" : "btn ghost"; }
      view.redraw();
    }
    const on = (id, fn) => { const b = get(id); if (b) b.addEventListener("click", fn); };
    on("pool-max", () => { mode = "max"; refresh(); });
    on("pool-avg", () => { mode = "avg"; refresh(); });
    on("pool-new", () => { fresh(); refresh(); });
    function cellAt(pt) {
      if (!geo) return null;
      const q = Math.floor((pt.x - geo.x0) / geo.cell), r = Math.floor((pt.y - geo.y0) / geo.cell);
      if (q >= 0 && r >= 0 && q < 4 && r < 4) return { r, q, b: block(r, q) };
      const oq = Math.floor((pt.x - geo.ox) / geo.outC), orr = Math.floor((pt.y - geo.oy) / geo.outC);
      if (oq >= 0 && orr >= 0 && oq < 2 && orr < 2) return { b: orr * 2 + oq };
      return null;
    }
    L.pointer(el, {
      down(pt) { const h = cellAt(pt); if (h && h.r != null) { vals[h.r * 4 + h.q] = (vals[h.r * 4 + h.q] + 1) % 10; hover = h.b; refresh(); } },
      move(pt) { const h = cellAt(pt); const nb = h ? h.b : -1; if (nb !== hover) { hover = nb; view.redraw(); } },
      leave() { if (hover !== -1) { hover = -1; view.redraw(); } },
    });
    fresh();
    refresh();
  })();
})();
