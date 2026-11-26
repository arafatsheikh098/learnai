/* Lesson: Conv Arithmetic. A padded input grid, a kernel window that steps across it,
   and an output grid that fills cell by cell. Live formula out = ⌊(n + 2p − k')/s⌋ + 1. */
(function () {
  "use strict";
  const L = window.LearnAI;
  const el = document.getElementById("ca-canvas");
  if (!L || !el) return;
  const get = (id) => document.getElementById(id);
  const ui = { n: get("ca-n"), k: get("ca-k"), s: get("ca-s"), p: get("ca-p"), d: get("ca-d") };
  if (!ui.n || !ui.k || !ui.s || !ui.p) return;

  // ---------- state ----------
  const S = { n: 8, k: 3, s: 1, p: 0, d: 1 };
  let cur = 0;            // index of the output cell the window is on
  let revealed = 0;       // how many output cells are filled
  let raf = 0, lastT = 0, acc = 0;
  let geo = null;

  function derive() {
    const P = S.n + 2 * S.p;
    const ke = S.d * (S.k - 1) + 1;
    const span = P - ke;
    const m = span < 0 ? 0 : Math.floor(span / S.s) + 1;
    const rem = span < 0 ? 0 : span % S.s;
    return { P, ke, span, m, rem, total: m * m };
  }

  function readUI() {
    S.n = +ui.n.value; S.k = +ui.k.value; S.s = +ui.s.value; S.p = +ui.p.value;
    S.d = ui.d && document.body.classList.contains("mode-deep") ? +ui.d.value : 1;
  }

  // ---------- drawing ----------
  function layout(w, h, P, m) {
    const gap = 34, top = 50, mm = Math.max(m, 1);
    // side by side
    const cA = Math.min((w - gap - 24) / (P + mm), (h - top - 14) / P);
    // stacked
    const cB = Math.min((w - 24) / P, (h - 2 * top - 20) / (P + mm));
    const c = Math.max(2, Math.min(34, Math.max(cA, cB)));
    if (cA >= cB) {
      const tw = (P + mm) * c + gap;
      const x0 = (w - tw) / 2;
      const y0 = top + Math.max(0, (h - top - 14 - P * c) / 2);
      return { c, ix: x0, iy: y0, ox: x0 + P * c + gap, oy: y0 + (P - mm) * c / 2, side: true };
    }
    const th = (P + mm) * c + top + 4;
    const y0 = top + Math.max(0, (h - th - top) / 2);
    return { c, ix: (w - P * c) / 2, iy: y0, ox: (w - mm * c) / 2, oy: y0 + P * c + top + 4, side: false };
  }

  const view = L.canvas(el, (ctx, w, h, c) => {
    const D = derive();
    const G = (geo = layout(w, h, D.P, D.m));
    const cs = G.c;
    const showNum = cs >= 16;
    ctx.lineWidth = 1;

    // input + padding
    for (let r = 0; r < D.P; r++) for (let q = 0; q < D.P; q++) {
      const pad = r < S.p || q < S.p || r >= S.p + S.n || q >= S.p + S.n;
      const x = G.ix + q * cs, y = G.iy + r * cs;
      ctx.fillStyle = pad ? c.surface : c.surface2;
      ctx.fillRect(x, y, cs, cs);
      if (pad && showNum) {
        ctx.fillStyle = c.muted; ctx.font = `${Math.min(12, cs * 0.5)}px ${c.mono}`;
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText("0", x + cs / 2, y + cs / 2 + 0.5);
      }
    }
    // leftover (never visited) band
    if (D.m > 0 && D.rem > 0) {
      ctx.save();
      ctx.beginPath();
      const a = D.P - D.rem;
      ctx.rect(G.ix + a * cs, G.iy, D.rem * cs, D.P * cs);
      ctx.rect(G.ix, G.iy + a * cs, a * cs, D.rem * cs);
      ctx.clip();
      ctx.fillStyle = L.alpha(c.bad, 0.12); ctx.fillRect(G.ix, G.iy, D.P * cs, D.P * cs);
      ctx.strokeStyle = L.alpha(c.bad, 0.7); ctx.lineWidth = 1.2;
      ctx.beginPath();
      for (let t = -D.P * cs; t < D.P * cs * 2; t += 7) { ctx.moveTo(G.ix + t, G.iy); ctx.lineTo(G.ix + t + D.P * cs, G.iy + D.P * cs); }
      ctx.stroke();
      ctx.restore();
    }
    // grid lines
    ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.beginPath();
    for (let i = 0; i <= D.P; i++) {
      ctx.moveTo(G.ix + i * cs, G.iy); ctx.lineTo(G.ix + i * cs, G.iy + D.P * cs);
      ctx.moveTo(G.ix, G.iy + i * cs); ctx.lineTo(G.ix + D.P * cs, G.iy + i * cs);
    }
    ctx.stroke();
    // the real input's border
    ctx.strokeStyle = c.ink2; ctx.lineWidth = 1.5;
    ctx.strokeRect(G.ix + S.p * cs, G.iy + S.p * cs, S.n * cs, S.n * cs);
    if (S.p > 0) {
      ctx.setLineDash([4, 3]); ctx.strokeStyle = c.muted; ctx.lineWidth = 1;
      ctx.strokeRect(G.ix, G.iy, D.P * cs, D.P * cs); ctx.setLineDash([]);
    }

    // labels
    ctx.fillStyle = c.ink2; ctx.font = `600 12px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
    ctx.fillText(S.p ? `input ${S.n}×${S.n} + padding ${S.p}` : `input ${S.n}×${S.n}`, G.ix + D.P * cs / 2, G.iy - 6);
    ctx.fillText(D.m > 0 ? `output ${D.m}×${D.m}` : "no output", G.ox + Math.max(D.m, 1) * cs / 2, G.oy - 6);

    // output grid
    if (D.m > 0) {
      for (let i = 0; i < D.total; i++) {
        const r = Math.floor(i / D.m), q = i % D.m;
        ctx.fillStyle = i === cur ? L.alpha(c.c5, 0.85) : i < revealed ? L.alpha(c.c1, 0.55) : c.surface2;
        ctx.fillRect(G.ox + q * cs, G.oy + r * cs, cs, cs);
      }
      ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.beginPath();
      for (let i = 0; i <= D.m; i++) {
        ctx.moveTo(G.ox + i * cs, G.oy); ctx.lineTo(G.ox + i * cs, G.oy + D.m * cs);
        ctx.moveTo(G.ox, G.oy + i * cs); ctx.lineTo(G.ox + D.m * cs, G.oy + i * cs);
      }
      ctx.stroke();
      ctx.strokeStyle = c.ink2; ctx.lineWidth = 1.5; ctx.strokeRect(G.ox, G.oy, D.m * cs, D.m * cs);

      // window on the input
      const wr = Math.floor(cur / D.m), wq = cur % D.m;
      const x0 = G.ix + wq * S.s * cs, y0 = G.iy + wr * S.s * cs;
      ctx.fillStyle = L.alpha(c.c5, 0.16); ctx.fillRect(x0, y0, D.ke * cs, D.ke * cs);
      ctx.fillStyle = L.alpha(c.c5, 0.6);
      for (let a = 0; a < S.k; a++) for (let b = 0; b < S.k; b++) {
        const tx = x0 + b * S.d * cs, ty = y0 + a * S.d * cs, ins = Math.max(1, cs * 0.18);
        ctx.fillRect(tx + ins, ty + ins, cs - 2 * ins, cs - 2 * ins);
      }
      ctx.strokeStyle = c.c5; ctx.lineWidth = 2.5; ctx.strokeRect(x0, y0, D.ke * cs, D.ke * cs);
      // link: window -> output cell
      const ocx = G.ox + (wq + 0.5) * cs, ocy = G.oy + (wr + 0.5) * cs;
      ctx.strokeStyle = L.alpha(c.c5, 0.7); ctx.lineWidth = 1.5; ctx.setLineDash([5, 4]);
      ctx.beginPath();
      if (G.side) { ctx.moveTo(x0 + D.ke * cs, y0 + D.ke * cs / 2); ctx.lineTo(ocx - cs / 2, ocy); }
      else { ctx.moveTo(x0 + D.ke * cs / 2, y0 + D.ke * cs); ctx.lineTo(ocx, ocy - cs / 2); }
      ctx.stroke(); ctx.setLineDash([]);
    } else {
      ctx.fillStyle = c.bad; ctx.font = `600 13px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      const msg = "The window is bigger than the padded input";
      ctx.fillText(msg, w / 2, Math.min(h - 14, G.iy + D.P * cs + 22));
    }
  });

  // ---------- readouts ----------
  const fmtNum = (v) => String(v).replace("-", "−");
  function refresh() {
    const D = derive();
    if (cur >= D.total) cur = Math.max(0, D.total - 1);
    if (revealed > D.total) revealed = D.total;
    const f = get("ca-formula");
    if (f) {
      const kTxt = S.d > 1 ? `<var>k′</var>` : `<var>k</var>`;
      const kNote = S.d > 1 ? ` <span class="eq" style="font-size:.85em;color:var(--muted)">(<var>k′</var> = ${S.d}·(${S.k} − 1) + 1 = ${D.ke})</span>` : "";
      if (D.span < 0) {
        f.innerHTML = `<span class="eq"><var>n</var> + 2<var>p</var> − ${kTxt} = ${S.n} + ${2 * S.p} − ${D.ke} = <span class="hl2">${fmtNum(D.span)}</span></span> <span class="eq">→ the window doesn't fit even once</span>${kNote}`;
      } else {
        const div = D.span / S.s;
        const exact = D.rem === 0;
        f.innerHTML =
          `<span class="eq"><var>out</var> = ⌊(<span class="hl1">${S.n}</span> + 2·<span class="hl3">${S.p}</span> − <span class="hl5">${D.ke}</span>) / <span class="hl4">${S.s}</span>⌋ + 1</span> ` +
          `<span class="eq">= ⌊${D.span} / ${S.s}⌋ + 1</span> ` +
          (S.s > 1 ? `<span class="eq">= ⌊${exact ? div : div.toFixed(2).replace(/0+$/, "")}⌋ + 1</span> ` : "") +
          `<span class="eq">= ${Math.floor(div)} + 1 = <strong>${D.m}</strong></span>${kNote}`;
      }
    }
    const set = (id, s) => { const e = get(id); if (e) e.textContent = s; };
    set("ca-out", D.m > 0 ? `${D.m} × ${D.m}` : "none");
    set("ca-pos", D.m > 0 ? `${D.m} × ${D.m} = ${D.total}` : "0");
    const ls = get("ca-left-stat");
    if (ls) ls.className = "stat " + (D.m > 0 && D.rem > 0 ? "bad" : "good");
    set("ca-left", D.m <= 0 ? "–" : D.rem === 0 ? "none, fits exactly" : `${D.rem} column${D.rem > 1 ? "s" : ""} + row${D.rem > 1 ? "s" : ""} skipped`);
    set("ca-change", D.m <= 0 ? "–" : D.m === S.n ? "same size" : D.m < S.n ? `${S.n} → ${D.m} (smaller)` : `${S.n} → ${D.m} (bigger)`);
    L.challenge(get("ch-ca"), S.n === 32 && S.k === 3 && D.m === 16);
    view.redraw();
  }

  // ---------- animation ----------
  const playBtn = get("ca-play");
  function stop() {
    if (raf) cancelAnimationFrame(raf);
    raf = 0;
    if (playBtn) playBtn.textContent = "▶ Slide";
  }
  function stepMs() { const t = derive().total; return L.clamp(7000 / Math.max(1, t), 35, 380); }
  function frame(t) {
    raf = 0;
    const D = derive();
    if (!lastT) lastT = t;
    acc += t - lastT; lastT = t;
    const ms = stepMs();
    while (acc >= ms && revealed < D.total) {
      acc -= ms;
      cur = revealed; revealed++;
    }
    refresh();
    if (revealed >= D.total) { stop(); return; }
    raf = requestAnimationFrame(frame);
  }
  function play() {
    const D = derive();
    if (D.total === 0) return;
    if (raf) { stop(); return; }
    if (L.reducedMotion()) { revealed = D.total; cur = D.total - 1; refresh(); return; }
    if (revealed >= D.total) { revealed = 0; }
    cur = revealed; revealed = Math.max(revealed, 1); refresh();
    lastT = 0; acc = 0;
    playBtn.textContent = "⏸ Pause";
    raf = requestAnimationFrame(frame);
  }
  if (playBtn) playBtn.addEventListener("click", play);
  const stepBtn = get("ca-step");
  if (stepBtn) stepBtn.addEventListener("click", () => {
    stop();
    const D = derive();
    if (!D.total) return;
    if (revealed >= D.total) { revealed = 0; }
    cur = revealed; revealed++;
    refresh();
  });

  function setVal(inp, v) {
    if (!inp) return;
    inp.value = String(v);
    L.syncRange(inp);
  }
  function changed() { stop(); readUI(); revealed = 0; cur = 0; refresh(); }
  Object.values(ui).forEach((inp) => inp && inp.addEventListener("input", changed));

  const validBtn = get("ca-valid");
  if (validBtn) validBtn.addEventListener("click", () => { setVal(ui.p, 0); changed(); });
  const sameBtn = get("ca-same");
  if (sameBtn) sameBtn.addEventListener("click", () => {
    readUI();
    const ke = S.d * (S.k - 1) + 1;
    setVal(ui.s, 1);
    setVal(ui.p, Math.min(+ui.p.max, Math.floor((ke - 1) / 2)));
    changed();
  });

  // ---------- pointer: pick an output cell ----------
  function pick(pt) {
    if (!geo) return;
    const D = derive();
    if (!D.m) return;
    const q = Math.floor((pt.x - geo.ox) / geo.c), r = Math.floor((pt.y - geo.oy) / geo.c);
    if (q < 0 || r < 0 || q >= D.m || r >= D.m) return;
    stop();
    cur = r * D.m + q;
    revealed = Math.max(revealed, cur + 1);
    refresh();
  }
  L.pointer(el, { down: pick, move: (pt, e, isDown) => { if (isDown || e.pointerType === "mouse") pick(pt); } });

  document.addEventListener("modechange", () => { readUI(); stop(); refresh(); });

  readUI();
  refresh();
})();
