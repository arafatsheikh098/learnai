/* Lesson: Positional Encoding — real sinusoidal PE heatmap with row inspector,
   a "clock hands" view of the dimension pairs, and the dog-bites-man demo that shows
   attention without positions sees an unordered bag of words. */
(function () {
  "use strict";

  /* PURE-START */
  /** The original Transformer formula: PE(pos,2i)=sin(pos/10000^(2i/d)), PE(pos,2i+1)=cos(pos/10000^(2i/d)). */
  function pe(pos, d) {
    const v = new Array(d);
    for (let i = 0; 2 * i < d; i++) {
      const w = 1 / Math.pow(10000, (2 * i) / d);
      v[2 * i] = Math.sin(pos * w);
      if (2 * i + 1 < d) v[2 * i + 1] = Math.cos(pos * w);
    }
    return v;
  }
  const dist = (a, b) => Math.sqrt(a.reduce((s, x, i) => s + (x - b[i]) ** 2, 0));

  // dog-bites-man demo: tiny hand-made 4-number word vectors (illustrative)
  const WORDVEC = {
    dog: [0.9, 0.2, -0.4, 0.3], bites: [-0.3, 0.8, 0.5, -0.2], man: [0.6, -0.5, 0.2, 0.7],
    bangladesh: [0.8, 0.6, -0.2, -0.5], beat: [-0.6, 0.3, 0.7, 0.1], india: [0.7, 0.5, 0.1, -0.6],
  };
  /** Plain self-attention with Q = K = V = X (no learned weights), enough to show the effect. */
  function selfAttend(X) {
    const d = X[0].length, s = Math.sqrt(d);
    return X.map((q) => {
      const sc = X.map((k) => q.reduce((a, x, i) => a + x * k[i], 0) / s);
      const mx = Math.max(...sc), e = sc.map((v) => Math.exp(v - mx)), t = e.reduce((a, b) => a + b, 0);
      const w = e.map((v) => v / t);
      return Array.from({ length: d }, (_, j) => X.reduce((a, x, r) => a + w[r] * x[j], 0));
    });
  }
  function inputs(words, withPE) {
    return words.map((w, p) => WORDVEC[w].map((x, j) => x + (withPE ? pe(p, 4)[j] : 0)));
  }
  /* PURE-END */

  const L = window.LearnAI;
  if (!L) return;
  const get = (id) => document.getElementById(id);
  const set = (id, s) => { const el = get(id); if (el) el.textContent = s; };
  const fmt = (v, d = 2) => (Math.abs(v) < 0.005 && d === 2 ? "0.00" : v.toFixed(d)).replace("-", "−");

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
  const lerp3 = (A, B, t) => [0, 1, 2].map((i) => Math.round(A[i] + (B[i] - A[i]) * t));

  /* ===================== Viz 1: PE heatmap ===================== */
  const hm = { canvas: get("pe-heat"), wave: get("pe-wave"), d: get("pe-d"), n: get("pe-n"), clear: get("pe-clear"), chal: get("ch-heat") };
  if (hm.canvas && hm.d && hm.n) {
    const H = { pin: null, hover: null, touched: false };
    let geom = null, off = null, offKey = "";
    const D = () => +hm.d.value, N = () => +hm.n.value;
    function bake(c) {
      const d = D(), n = N(), key = `${d}|${n}|${c.c1}|${c.c2}|${c.surface2}`;
      if (offKey === key && off) return off;
      off = document.createElement("canvas"); off.width = d; off.height = n;
      const octx = off.getContext("2d"), img = octx.createImageData(d, n);
      const neg = rgbOf(c.c1) || [0, 0, 255], pos = rgbOf(c.c2) || [255, 0, 0], mid = rgbOf(c.surface2) || [128, 128, 128];
      for (let p = 0; p < n; p++) {
        const row = pe(p, d);
        for (let j = 0; j < d; j++) {
          const v = row[j], rgb = v < 0 ? lerp3(mid, neg, -v) : lerp3(mid, pos, v), k = (p * d + j) * 4;
          img.data[k] = rgb[0]; img.data[k + 1] = rgb[1]; img.data[k + 2] = rgb[2]; img.data[k + 3] = 255;
        }
      }
      octx.putImageData(img, 0, 0); offKey = key;
      return off;
    }
    const heat = L.canvas(hm.canvas, (ctx, w, h, c) => {
      const d = D(), n = N();
      const pad = { l: 40, r: 12, t: 26, b: 30 };
      const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
      geom = { pad, pw, ph, rowH: ph / n, colW: pw / d };
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(bake(c), pad.l, pad.t, pw, ph);
      ctx.fillStyle = c.muted; ctx.font = `11px ${c.font}`;
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      const stepY = n > 60 ? 20 : n > 25 ? 10 : 5;
      for (let p = 0; p < n; p += stepY) ctx.fillText(p, pad.l - 6, pad.t + (p + 0.5) * geom.rowH);
      ctx.textAlign = "center"; ctx.textBaseline = "top";
      const stepX = d > 64 ? 32 : d > 16 ? 8 : 2;
      for (let j = 0; j < d; j += stepX) ctx.fillText(j, pad.l + (j + 0.5) * geom.colW, h - pad.b + 5);
      ctx.fillStyle = c.ink2; ctx.font = `600 12px ${c.font}`; ctx.textAlign = "left"; ctx.textBaseline = "middle";
      ctx.fillText("position ↓   ·   dimension →  (left = fast waves, right = slow waves)", pad.l, 12);
      const mark = (p, col, lw) => { if (p == null || p >= n) return; ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.strokeRect(pad.l - 1, pad.t + p * geom.rowH - 1, pw + 2, geom.rowH + 2); };
      mark(H.pin, c.ink, 2.5); mark(H.hover, c.c5, 2.5);
    });
    const wave = hm.wave ? L.canvas(hm.wave, (ctx, w, h, c) => {
      const d = D();
      const ax = L.axes(ctx, w, h, c, { x: [0, d], y: [-1, 1], pad: { l: 40, r: 12, t: 24, b: 30 }, ticks: 4, xLabel: "dimension", fmtX: (v) => Math.round(v) });
      const draw = (p, col, dots) => {
        if (p == null) return;
        const row = pe(p, d), bw = Math.max(1, (ax.sx(1) - ax.sx(0)) * 0.8);
        row.forEach((v, j) => {
          const X = ax.sx(j + 0.5);
          if (dots) { ctx.fillStyle = col; ctx.beginPath(); ctx.arc(X, ax.sy(v), Math.min(4, bw / 2 + 1), 0, Math.PI * 2); ctx.fill(); }
          else { ctx.fillStyle = fade(col, 0.75); ctx.fillRect(X - bw / 2, Math.min(ax.sy(0), ax.sy(v)), bw, Math.abs(ax.sy(v) - ax.sy(0))); }
        });
      };
      draw(H.hover != null ? H.hover : H.pin == null ? 0 : null, c.c5, false);
      draw(H.pin, c.ink, true);
      ctx.font = `600 12px ${c.font}`; ctx.textAlign = "left"; ctx.textBaseline = "middle";
      let lx = 44;
      const shown = H.hover != null ? H.hover : H.pin == null ? 0 : null;
      if (shown != null) { ctx.fillStyle = c.c5; ctx.fillRect(lx, 8, 12, 9); ctx.fillStyle = c.ink2; ctx.fillText(`position ${shown} (bars)`, lx + 16, 13); lx += 150; }
      if (H.pin != null) { ctx.fillStyle = c.ink; ctx.beginPath(); ctx.arc(lx + 5, 13, 4, 0, Math.PI * 2); ctx.fill(); ctx.fillStyle = c.ink2; ctx.fillText(`pinned position ${H.pin} (dots)`, lx + 14, 13); }
    }) : null;

    function readout() {
      const d = D(), n = N();
      if (H.pin != null && H.pin >= n) H.pin = null;
      if (H.hover != null && H.hover >= n) H.hover = null;
      set("pe-pin", H.pin == null ? "none (click a row)" : String(H.pin));
      set("pe-hover", H.hover == null ? "–" : String(H.hover));
      if (H.pin != null && H.hover != null && H.pin !== H.hover) {
        const a = pe(H.pin, d), b = pe(H.hover, d);
        const fast = Math.hypot(a[0] - b[0], a[1] - b[1]), all = dist(a, b);
        set("pe-fast", fmt(fast, 3)); set("pe-all", fmt(all, 3));
        if (H.touched && fast < 0.1 && all > 0.5) L.challenge(hm.chal, true);
      } else { set("pe-fast", "–"); set("pe-all", "–"); }
      const shown = H.hover != null ? H.hover : H.pin;
      set("pe-vals", shown == null ? "–" : "[" + pe(shown, d).slice(0, 6).map((v) => fmt(v)).join(", ") + (d > 6 ? ", …]" : "]"));
      heat.redraw(); if (wave) wave.redraw();
    }
    const rowAt = (p) => {
      if (!geom) return null;
      const r = Math.floor((p.y - geom.pad.t) / geom.rowH);
      return r >= 0 && r < N() && p.x >= geom.pad.l - 30 ? r : null;
    };
    L.pointer(hm.canvas, {
      down(p, e) {
        const r = rowAt(p); if (r == null) return;
        H.touched = true;
        if (e.pointerType === "mouse") { H.pin = H.pin === r ? null : r; H.hover = null; }
        else if (H.pin == null) H.pin = r;               // touch: first tap pins, later taps compare
        else if (r === H.pin) H.pin = null;
        else H.hover = r;
        readout();
      },
      move(p, e) { if (e.pointerType !== "mouse") return; const r = rowAt(p); if (r !== H.hover && r !== H.pin) { H.hover = r; H.touched = true; readout(); } },
      leave() { if (H.hover != null && H.pin == null) { H.hover = null; readout(); } },
    });
    [hm.d, hm.n].forEach((el) => el.addEventListener("input", () => { H.touched = true; readout(); }));
    if (hm.clear) hm.clear.addEventListener("click", () => { H.pin = null; H.hover = null; readout(); });
    readout();
  }

  /* ===================== Viz 2: clock hands ===================== */
  const ck = { canvas: get("clock-canvas"), pos: get("clock-pos"), play: get("clock-play"), mystery: get("clock-mystery"), chal: get("ch-clock") };
  if (ck.canvas && ck.pos) {
    const DCLK = 8;
    const C = { target: 37, raf: 0, touched: false };
    const speeds = [0, 1, 2, 3].map((i) => 1 / Math.pow(10000, (2 * i) / DCLK));
    const view = L.canvas(ck.canvas, (ctx, w, h, c) => {
      const pos = +ck.pos.value, tv = pe(C.target, DCLK), v = pe(pos, DCLK);
      const cols = w < 520 ? 2 : 4, rows = Math.ceil(4 / cols);
      const cw = w / cols, chh = h / rows;
      const R = Math.max(24, Math.min(cw * 0.4, (chh - 72) / 2));
      const hand = (cx, cy, s, co, col, lw, dash) => {
        ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.setLineDash(dash || []);
        ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + R * 0.86 * s, cy - R * 0.86 * co); ctx.stroke(); ctx.setLineDash([]);
      };
      const names = ["fastest", "10× slower", "100× slower", "1000× slower"];
      for (let i = 0; i < 4; i++) {
        const cx = cw * (i % cols) + cw / 2, cy = chh * Math.floor(i / cols) + 18 + R + 8;
        ctx.fillStyle = c.surface2; ctx.strokeStyle = c.line; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        for (let t = 0; t < 12; t++) {
          const a = (t / 12) * Math.PI * 2;
          ctx.strokeStyle = c.muted; ctx.lineWidth = t % 3 ? 1 : 2;
          ctx.beginPath(); ctx.moveTo(cx + Math.sin(a) * R * 0.88, cy - Math.cos(a) * R * 0.88); ctx.lineTo(cx + Math.sin(a) * R * 0.97, cy - Math.cos(a) * R * 0.97); ctx.stroke();
        }
        hand(cx, cy, tv[2 * i], tv[2 * i + 1], fade(c.ink, 0.35), 3, [5, 4]);
        hand(cx, cy, v[2 * i], v[2 * i + 1], [c.c1, c.c2, c.c3, c.c4][i], 4.5);
        ctx.fillStyle = c.ink; ctx.beginPath(); ctx.arc(cx, cy, 4, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = c.ink; ctx.font = `700 12px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "top";
        ctx.fillText(`dims ${2 * i}–${2 * i + 1}: ${names[i]}`, cx, cy - R - 20);
        ctx.fillStyle = c.ink2; ctx.font = `11px ${c.mono}`;
        ctx.fillText(`sin ${fmt(v[2 * i])}  cos ${fmt(v[2 * i + 1])}`, cx, cy + R + 6);
        ctx.fillStyle = c.muted; ctx.font = `11px ${c.font}`;
        ctx.fillText(`one turn every ${(2 * Math.PI / speeds[i]).toFixed(speeds[i] > 0.5 ? 1 : 0)} positions`, cx, cy + R + 21);
      }
    });
    function readout() {
      const pos = +ck.pos.value;
      set("clock-p", String(pos));
      set("clock-vec", "[" + pe(pos, DCLK).map((v) => fmt(v)).join(", ") + "]");
      const ok = pos === C.target;
      set("clock-match", ok ? "yes, all four hands match!" : "not yet");
      const st = get("clock-match-stat"); if (st) st.classList.toggle("good", ok);
      if (C.touched && ok) L.challenge(ck.chal, true);
      view.redraw();
    }
    function stop() { if (C.raf) cancelAnimationFrame(C.raf); C.raf = 0; if (ck.play) ck.play.textContent = "▶ Count up"; }
    function play() {
      if (C.raf) { stop(); return; }
      C.touched = true;
      if (L.reducedMotion()) { ck.pos.value = Math.min(+ck.pos.max, +ck.pos.value + 10); L.syncRange(ck.pos); readout(); return; }
      if (+ck.pos.value >= +ck.pos.max) ck.pos.value = 0;
      let last = 0;
      ck.play.textContent = "⏸ Pause";
      const tick = (t) => {
        if (t - last > 140) { last = t; ck.pos.value = +ck.pos.value + 1; L.syncRange(ck.pos); readout(); }
        if (+ck.pos.value >= +ck.pos.max) { stop(); return; }
        C.raf = requestAnimationFrame(tick);
      };
      C.raf = requestAnimationFrame(tick);
    }
    ck.pos.addEventListener("input", () => { C.touched = true; stop(); readout(); });
    if (ck.play) ck.play.addEventListener("click", play);
    if (ck.mystery) ck.mystery.addEventListener("click", () => {
      stop();
      let t; do { t = 3 + Math.floor(Math.random() * 115); } while (t === C.target || t === +ck.pos.value);
      C.target = t; ck.chal && ck.chal.classList.remove("solved"); readout();
    });
    readout();
  }

  /* ===================== Viz 3: dog bites man ===================== */
  const dm = { canvas: get("bag-canvas"), pair: get("bag-pair"), pe: get("bag-pe"), chal: get("ch-bag") };
  if (dm.canvas && dm.pair && dm.pe) {
    const PAIRS = { dog: [["dog", "bites", "man"], ["man", "bites", "dog"]], cricket: [["bangladesh", "beat", "india"], ["india", "beat", "bangladesh"]] };
    const B = { sawSame: false, touched: false };
    const label = (w) => (w === "bangladesh" ? "Bangladesh" : w === "india" ? "India" : w);
    function state() {
      const [a, b] = PAIRS[dm.pair.value] || PAIRS.dog, on = dm.pe.checked;
      const XA = inputs(a, on), XB = inputs(b, on);
      const key = (X) => X.map((v) => v.map((x) => x.toFixed(6)).join(",")).sort().join("|");
      const sameBag = key(XA) === key(XB);
      const OA = selfAttend(XA), OB = selfAttend(XB);
      const subj = a[0];                             // compare this word's output in both sentences
      const ia = a.indexOf(subj), ib = b.indexOf(subj);
      return { a, b, on, XA, XB, sameBag, subj, gap: dist(OA[ia], OB[ib]), oa: OA[ia], ob: OB[ib] };
    }
    const view = L.canvas(dm.canvas, (ctx, w, h, c) => {
      const s = state();
      const rowsY = [16, h / 2 + 8];
      const cardW = Math.min(150, (w - 40) / 3), gap = (w - cardW * 3) / 4;
      const barCol = [c.c1, c.c2, c.c3, c.c4];
      [[s.a, s.XA, "Sentence A"], [s.b, s.XB, "Sentence B"]].forEach(([ws, X, nm], r) => {
        const y0 = rowsY[r];
        ctx.fillStyle = c.muted; ctx.font = `600 11px ${c.font}`; ctx.textAlign = "left"; ctx.textBaseline = "top";
        ctx.fillText(`${nm}: "${ws.map(label).join(" ")}"`, gap, y0);
        ws.forEach((word, p) => {
          const x = gap + p * (cardW + gap), y = y0 + 18, ch = h / 2 - 48;
          ctx.fillStyle = word === s.subj ? fade(c.accent, 0.12) : c.surface2; ctx.strokeStyle = word === s.subj ? c.accent : c.line; ctx.lineWidth = word === s.subj ? 2 : 1;
          ctx.beginPath(); if (ctx.roundRect) ctx.roundRect(x, y, cardW, ch, 8); else ctx.rect(x, y, cardW, ch); ctx.fill(); ctx.stroke();
          ctx.fillStyle = c.ink; ctx.font = `700 13px ${c.font}`; ctx.textAlign = "center"; ctx.fillText(label(word), x + cardW / 2, y + 6);
          ctx.fillStyle = c.muted; ctx.font = `10px ${c.font}`; ctx.fillText(s.on ? `word + position ${p}` : "word only", x + cardW / 2, y + 22);
          const base = y + ch / 2 + 16, scaleY = (ch / 2 - 22) / 2;
          ctx.strokeStyle = c.line; ctx.beginPath(); ctx.moveTo(x + 8, base); ctx.lineTo(x + cardW - 8, base); ctx.stroke();
          const bw = (cardW - 24) / 4;
          X[p].forEach((v, j) => {
            ctx.fillStyle = barCol[j];
            const bh = L.clamp(v, -2, 2) * scaleY;
            ctx.fillRect(x + 12 + j * bw + 2, Math.min(base, base - bh), bw - 4, Math.abs(bh));
          });
        });
      });
    });
    function readout() {
      const s = state();
      set("bag-same", s.sameBag ? "identical (just shuffled)" : "different");
      const st = get("bag-same-stat"); if (st) { st.classList.toggle("bad", s.sameBag); st.classList.toggle("good", !s.sameBag); }
      set("bag-word", label(s.subj));
      set("bag-gap", fmt(s.gap, 3));
      set("bag-verdict", s.sameBag ? "No: same ingredients, order lost" : "Yes: order is now visible");
      if (s.sameBag && dm.pair.value === "cricket") B.sawSame = true;
      if (B.touched && B.sawSame && !s.sameBag && dm.pair.value === "cricket") L.challenge(dm.chal, true);
      view.redraw();
    }
    dm.pair.addEventListener("change", () => { B.touched = true; readout(); });
    dm.pe.addEventListener("change", () => { B.touched = true; readout(); });
    readout();
  }
})();
