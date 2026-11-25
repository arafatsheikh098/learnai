/* Lesson: Attention — hand-designed (illustrative) attention heads over one sentence,
   lines + heatmap, causal mask, and a softmax playground. */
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
  function mixCol(a, b, t) {
    const A = rgbOf(a), B = rgbOf(b);
    if (!A || !B) return t > 0.5 ? b : a;
    return `rgb(${Math.round(A[0] + (B[0] - A[0]) * t)},${Math.round(A[1] + (B[1] - A[1]) * t)},${Math.round(A[2] + (B[2] - A[2]) * t)})`;
  }
  const get = (id) => document.getElementById(id);

  // ---------- sentence + hand-designed head patterns (illustrative, not from a trained model) ----------
  const W = ["The", "rickshaw", "driver", "gave", "the", "passenger", "his", "change", "because", "he", "was", "honest"];
  const n = W.length;
  const I = Object.fromEntries(W.map((w, i) => [w.toLowerCase() + (w === "the" ? "2" : ""), i]));
  // I: the=0, rickshaw=1, driver=2, gave=3, the2=4, passenger=5, his=6, change=7, because=8, he=9, was=10, honest=11
  function headScores(h) {
    const S = Array.from({ length: n }, () => new Array(n).fill(0));
    const set = (q, k, v) => { S[q][k] = v; };
    if (h === 0) {           // who is who: pronouns & descriptions point to the right person
      for (let i = 0; i < n; i++) set(i, i, 1.5);
      set(I.he, I.driver, 3.2); set(I.he, I.passenger, 1.7); set(I.he, I.rickshaw, 0.6); set(I.he, I.he, 0.8);
      set(I.his, I.driver, 2.7); set(I.his, I.passenger, 1.3); set(I.his, I.his, 0.8);
      set(I.honest, I.driver, 2.6); set(I.honest, I.he, 2.0); set(I.honest, I.honest, 0.8);
      set(I.change, I.his, 1.6); set(I.change, I.driver, 1.2);
      set(I.gave, I.driver, 1.9);
      set(I.was, I.he, 2.0); set(I.was, I.driver, 1.4);
      set(I.passenger, I.driver, 0.9);
    } else if (h === 1) {    // neighbours: mostly the previous word
      for (let i = 0; i < n; i++) { set(i, i, 1.4); if (i > 0) set(i, i - 1, 2.6); if (i > 1) set(i, i - 2, 0.7); if (i < n - 1) set(i, i + 1, 0.4); }
    } else {                 // who did what: verbs <-> their subject and objects
      for (let i = 0; i < n; i++) set(i, i, 1.0);
      set(I.gave, I.driver, 2.3); set(I.gave, I.passenger, 1.9); set(I.gave, I.change, 2.1);
      set(I.driver, I.gave, 2.0); set(I.driver, I.rickshaw, 1.6);
      set(I.passenger, I.gave, 2.0); set(I.change, I.gave, 2.3); set(I.change, I.his, 1.4);
      set(I.rickshaw, I.driver, 2.2); set(I.the, I.rickshaw, 1.6); set(I.the2, I.passenger, 2.0); set(I.his, I.change, 2.2);
      set(I.because, I.gave, 1.8); set(I.because, I.honest, 1.8);
      set(I.he, I.was, 2.1); set(I.he, I.honest, 1.2);
      set(I.was, I.honest, 2.2); set(I.was, I.he, 1.6);
      set(I.honest, I.was, 2.0); set(I.honest, I.he, 1.6);
    }
    return S;
  }
  const RAW = [0, 1, 2].map(headScores);
  function weights(h, causal) {
    return RAW[h].map((row, i) => {
      const s = row.map((v, j) => (causal && j > i ? -Infinity : v));
      const mx = Math.max(...s);
      const e = s.map((v) => (v === -Infinity ? 0 : Math.exp(v - mx)));
      const sum = e.reduce((a, b) => a + b, 0);
      return e.map((v) => v / sum);
    });
  }
  const HEAD_NAMES = ["Head 1 (who is who)", "Head 2 (neighbours)", "Head 3 (who did what)"];
  const HEAD_COL = ["c1", "c2", "c3"];

  const S = { head: 2, all: false, causal: false, q: I.gave, hoverQ: -1, touched: false };
  const ui = { heads: get("att-heads"), causal: get("att-causal"), chal: get("ch-att") };
  const curQ = () => (S.hoverQ >= 0 ? S.hoverQ : S.q);

  // ---------- word view ----------
  const wordsEl = get("att-words");
  let chips = [];
  const wordsView = wordsEl ? L.canvas(wordsEl, (ctx, w, h, c) => {
    // lay chips out in wrapped lines
    const small = w < 520;
    ctx.font = `600 ${small ? 13 : 15}px ${c.font}`;
    const padX = small ? 8 : 12, gap = small ? 6 : 10, lineH = small ? 74 : 84, chipH = small ? 28 : 32;
    const lines = [[]];
    let x = 0;
    W.forEach((word, i) => {
      const cw = ctx.measureText(word).width + padX * 2;
      if (x + cw > w - 24 && lines[lines.length - 1].length) { lines.push([]); x = 0; }
      lines[lines.length - 1].push({ i, word, cw }); x += cw + gap;
    });
    const totalH = lines.length * lineH;
    const top = Math.max(42, (h - totalH) / 2 + 30);
    chips = [];
    lines.forEach((ln, li) => {
      const lw = ln.reduce((a, b) => a + b.cw, 0) + gap * (ln.length - 1);
      let cx = (w - lw) / 2;
      ln.forEach((it) => { chips[it.i] = { x: cx, y: top + li * lineH, w: it.cw, h: chipH, cx: cx + it.cw / 2, cy: top + li * lineH + chipH / 2 }; cx += it.cw + gap; });
    });
    const q = curQ();
    const heads = S.all ? [0, 1, 2] : [S.head];
    // links
    heads.forEach((hd) => {
      const row = weights(hd, S.causal)[q];
      const col = S.all ? c[HEAD_COL[hd]] : c.accent;
      row.forEach((wt, j) => {
        if (j === q || wt < 0.02) return;
        const a = chips[q], b = chips[j];
        const sameLine = Math.abs(a.y - b.y) < 1;
        const lift = sameLine ? Math.min(60, 16 + Math.abs(a.cx - b.cx) * 0.22) + (S.all ? hd * 8 : 0) : 0;
        const ax = a.cx, ay = a.y - 2, bx = b.cx, by = b.y - 2;
        ctx.strokeStyle = fade(col, 0.2 + 0.8 * Math.min(1, wt * 1.6));
        ctx.lineWidth = 1 + wt * 12;
        ctx.beginPath(); ctx.moveTo(ax, ay);
        if (sameLine) ctx.bezierCurveTo(ax, ay - lift, bx, by - lift, bx, by);
        else ctx.bezierCurveTo(ax, (ay + by) / 2 - 20, bx, (ay + by) / 2 - 20, bx, by);
        ctx.stroke();
      });
    });
    // chips
    const row0 = weights(S.head, S.causal)[q];
    W.forEach((word, i) => {
      const ch = chips[i];
      const wt = S.all ? 0 : row0[i];
      const isQ = i === q;
      const masked = S.causal && i > q;
      ctx.globalAlpha = masked ? 0.35 : 1;
      ctx.fillStyle = isQ ? c.accent : mixCol(c.surface2, c.accent, Math.min(1, wt * 1.8));
      ctx.strokeStyle = isQ ? c.accent : c.line; ctx.lineWidth = isQ ? 2 : 1;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(ch.x, ch.y, ch.w, ch.h, 8); else ctx.rect(ch.x, ch.y, ch.w, ch.h);
      ctx.fill(); ctx.stroke();
      ctx.fillStyle = isQ ? c.surface : wt > 0.35 ? c.surface : c.ink;
      ctx.font = `600 ${small ? 13 : 15}px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(word, ch.cx, ch.cy + 0.5);
      ctx.globalAlpha = 1;
      if (!S.all && !isQ && wt >= 0.05) {
        ctx.fillStyle = c.ink2; ctx.font = `700 11px ${c.mono}`; ctx.textBaseline = "top";
        ctx.fillText(Math.round(wt * 100) + "%", ch.cx, ch.y + ch.h + 4);
      }
      if (isQ) {
        ctx.fillStyle = c.accent; ctx.font = `700 10px ${c.font}`; ctx.textBaseline = "top";
        ctx.fillText(`looking (self ${Math.round(row0[i] * 100)}%)`, ch.cx, ch.y + ch.h + 4);
      }
    });
    if (S.all) {
      ctx.font = `600 11px ${c.font}`; ctx.textAlign = "left"; ctx.textBaseline = "bottom";
      let lx = 12;
      HEAD_NAMES.forEach((nm, k) => { ctx.fillStyle = c[HEAD_COL[k]]; ctx.fillRect(lx, h - 14, 14, 4); ctx.fillStyle = c.ink2; ctx.fillText(nm, lx + 18, h - 6); lx += ctx.measureText(nm).width + 34; });
    }
  }) : null;

  // ---------- heatmap ----------
  const matEl = get("att-matrix");
  let matGeom = null;
  const matView = matEl ? L.canvas(matEl, (ctx, w, h, c) => {
    const small = w < 520;
    ctx.font = `600 ${small ? 10 : 12}px ${c.font}`;
    const labelW = Math.max(...W.map((t) => ctx.measureText(t).width)) + 12;
    const topLab = labelW;
    const size = Math.min(w - labelW - 16, h - topLab - 14);
    const cell = size / n;
    const ox = labelW + Math.max(0, (w - labelW - size) / 2 - 20), oy = topLab;
    matGeom = { ox, oy, cell };
    const q = curQ();
    const mats = (S.all ? [0, 1, 2] : [S.head]).map((hd) => weights(hd, S.causal));
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      let col;
      if (S.all) {
        // blend the three heads' colours by their weights
        const ws = mats.map((m) => m[i][j]);
        const tot = ws.reduce((a, b) => a + b, 0);
        col = c.surface2;
        let best = 0; ws.forEach((v, k) => { if (v > ws[best]) best = k; });
        col = mixCol(c.surface2, c[HEAD_COL[best]], Math.min(1, (tot / 3) * 1.7));
      } else col = mixCol(c.surface2, c.accent, Math.min(1, mats[0][i][j] * 1.7));
      if (S.causal && j > i) col = c.surface;
      ctx.fillStyle = col;
      ctx.fillRect(ox + j * cell, oy + i * cell, cell - 1, cell - 1);
      if (!S.all && cell >= 26 && mats[0][i][j] >= 0.1) {
        ctx.fillStyle = mats[0][i][j] > 0.4 ? c.surface : c.ink;
        ctx.font = `600 ${Math.min(11, cell * 0.36)}px ${c.mono}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(Math.round(mats[0][i][j] * 100), ox + (j + 0.5) * cell, oy + (i + 0.5) * cell);
      }
    }
    // highlight query row
    ctx.strokeStyle = c.c5; ctx.lineWidth = 2.5; ctx.strokeRect(ox - 1, oy + q * cell - 1, n * cell + 1, cell + 1);
    // labels
    ctx.font = `600 ${small ? 10 : 12}px ${c.font}`;
    for (let i = 0; i < n; i++) {
      ctx.fillStyle = i === q ? c.accent : c.ink2; ctx.textAlign = "right"; ctx.textBaseline = "middle";
      ctx.fillText(W[i], ox - 6, oy + (i + 0.5) * cell);
      ctx.save(); ctx.translate(ox + (i + 0.5) * cell, oy - 6); ctx.rotate(-Math.PI / 3);
      ctx.textAlign = "left"; ctx.fillStyle = c.ink2; ctx.fillText(W[i], 0, 0); ctx.restore();
    }
    ctx.fillStyle = c.muted; ctx.font = `600 ${small ? 9.5 : 11}px ${c.font}`; ctx.textAlign = "left"; ctx.textBaseline = "top";
    ctx.fillText("row = word looking · column = word looked at", 8, 6);
  }) : null;

  function readouts() {
    const q = curQ();
    const set = (id, s) => { const el = get(id); if (el) el.textContent = s; };
    set("att-q", `"${W[q]}"`);
    const hd = S.all ? 0 : S.head;
    const row = weights(hd, S.causal)[q];
    const top = row.map((v, j) => [v, j]).filter(([, j]) => j !== q).sort((a, b) => b[0] - a[0]).slice(0, 3);
    set("att-top", (S.all ? "(head 1) " : "") + top.map(([v, j]) => `${W[j]} ${Math.round(v * 100)}%`).join(" · "));
    if (S.touched && !S.all && q === I.he && top.length && top[0][1] === I.driver && top[0][0] > 0.4) L.challenge(ui.chal, true);
    if (wordsView) wordsView.redraw();
    if (matView) matView.redraw();
  }

  // ---------- interaction ----------
  function chipAt(p) { return chips.findIndex((ch) => ch && p.x >= ch.x - 3 && p.x <= ch.x + ch.w + 3 && p.y >= ch.y - 3 && p.y <= ch.y + ch.h + 3); }
  if (wordsEl) L.pointer(wordsEl, {
    down(p) { const i = chipAt(p); if (i >= 0) { S.touched = true; S.q = i; S.hoverQ = -1; readouts(); } },
    move(p, e) {
      if (e.pointerType !== "mouse") return;
      const i = chipAt(p);
      wordsEl.style.cursor = i >= 0 ? "pointer" : "default";
      if (i !== S.hoverQ && i >= 0) { S.touched = true; S.hoverQ = i; readouts(); }
    },
    leave() { if (S.hoverQ >= 0) { S.q = S.hoverQ; S.hoverQ = -1; readouts(); } },
  });
  if (matEl) L.pointer(matEl, {
    down(p) {
      if (!matGeom) return;
      const i = Math.floor((p.y - matGeom.oy) / matGeom.cell);
      if (i >= 0 && i < n && p.x >= matGeom.ox - 80) { S.touched = true; S.q = i; S.hoverQ = -1; readouts(); }
    },
  });
  if (ui.heads) ui.heads.addEventListener("click", (e) => {
    const b = e.target.closest("button[data-head]");
    if (!b) return;
    S.all = b.dataset.head === "all";
    if (!S.all) S.head = +b.dataset.head;
    S.touched = true;
    L.$$("button[data-head]", ui.heads).forEach((o) => { const on = o === b; o.classList.toggle("ghost", !on); o.setAttribute("aria-pressed", on ? "true" : "false"); });
    readouts();
  });
  if (ui.causal) ui.causal.addEventListener("change", () => { S.causal = ui.causal.checked; readouts(); });
  readouts();

  // ---------- softmax playground ----------
  const smEl = get("sm-canvas");
  const smIn = [get("sm-0"), get("sm-1"), get("sm-2")];
  const NAMES = ["driver", "passenger", "change"];
  const scores = () => smIn.map((el, i) => (el ? +el.value : [2, 1, 0][i]));
  const soft = (s) => { const mx = Math.max(...s); const e = s.map((v) => Math.exp(v - mx)); const t = e.reduce((a, b) => a + b, 0); return e.map((v) => v / t); };
  const smView = smEl ? L.canvas(smEl, (ctx, w, h, c) => {
    const s = scores(), p = soft(s);
    const colW = Math.min(150, (w - 40) / 3), gx = (w - colW * 3) / 2;
    const base = h - 34, maxH = h - 70;
    p.forEach((v, i) => {
      const x = gx + i * colW + colW * 0.2, bw = colW * 0.6, bh = v * maxH;
      ctx.fillStyle = c.surface2; ctx.fillRect(x, base - maxH, bw, maxH);
      ctx.fillStyle = [c.c1, c.c2, c.c3][i]; ctx.fillRect(x, base - bh, bw, bh);
      ctx.fillStyle = c.ink; ctx.font = `700 14px ${c.mono}`; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
      ctx.fillText((v * 100).toFixed(1) + "%", x + bw / 2, base - maxH - 4 < base - bh - 4 ? base - bh - 4 : base - maxH + 16);
      ctx.fillStyle = c.ink2; ctx.font = `600 12px ${c.font}`; ctx.textBaseline = "top";
      ctx.fillText(`${NAMES[i]} (score ${s[i]})`, x + bw / 2, base + 6);
    });
  }) : null;
  function smUpdate() {
    const s = scores(), e = s.map(Math.exp), t = e.reduce((a, b) => a + b, 0), p = e.map((v) => v / t);
    const calc = get("sm-calc");
    if (calc) calc.textContent = `e^scores = ${e.map((v) => v.toFixed(3)).join(", ")}  ·  total ${t.toFixed(3)}  ·  weights = ${p.map((v) => v.toFixed(3)).join(", ")}`.replace(/-/g, "−");
    L.challenge(get("ch-sm"), p[0] >= 0.8 && Math.max(...s) <= 3);
    if (smView) smView.redraw();
  }
  smIn.forEach((el) => el && el.addEventListener("input", smUpdate));
  smUpdate();
})();
