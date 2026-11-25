/* Lesson: The Forward Pass — animated 2-3-1 network predicting a cricket boundary. */
(function () {
  "use strict";
  const L = window.LearnAI;
  const canvasEl = document.getElementById("fp-canvas");
  if (!L || !canvasEl) return;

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
  const f2 = (v) => (Math.abs(v) < 0.005 ? "0.00" : v.toFixed(2)).replace("-", "−");

  // network (hand-picked, meaningful weights)
  const W1 = [[2.0, 0.5], [1.0, 1.5], [-0.5, 2.0]];
  const B1 = [-0.5, -1.0, -1.2];
  const W2 = [1.5, 2.0, -2.5];
  const B2 = -1.5;
  const IN_NAMES = ["speed", "angle"];
  const HID_NAMES = ["hit hard", "lofted & hard", "skied"];

  const speedEl = get("fp-speed"), angleEl = get("fp-angle");
  const chal = get("ch-fp");
  let x = [speedEl ? +speedEl.value : 0.8, angleEl ? +angleEl.value : 0.4];
  let stage = 0;         // 0 inputs shown, 1 hidden computed, 2 output computed
  let anim = null;       // { from, t0, dur }
  let raf = 0;
  let selected = { layer: 2, i: 0 };
  let layout = null;

  function compute() {
    const z1 = W1.map((w, j) => w[0] * x[0] + w[1] * x[1] + B1[j]);
    const h = z1.map((v) => Math.max(0, v));
    const z2 = W2[0] * h[0] + W2[1] * h[1] + W2[2] * h[2] + B2;
    return { z1, h, z2, p: L.sigmoid(z2) };
  }

  function computeLayout(w, ht) {
    const small = w < 560;
    const R = small ? 21 : 27;
    const colX = [small ? 46 : w * 0.14, w * 0.5, w - (small ? 50 : w * 0.14)];
    const ys = (n) => Array.from({ length: n }, (_, i) => ht * (n === 1 ? (small ? 0.53 : 0.5) : (small ? 0.23 : 0.17) + ((small ? 0.6 : 0.66) * i) / (n - 1)));
    return {
      small, R,
      layers: [
        ys(2).map((y) => ({ x: colX[0], y })),
        ys(3).map((y) => ({ x: colX[1], y })),
        ys(1).map((y) => ({ x: colX[2], y })),
      ],
    };
  }

  const DUR = 1100;
  const view = L.canvas(canvasEl, (ctx, w, ht, c) => {
    layout = computeLayout(w, ht);
    const v = compute();
    const now = performance.now();
    const t = anim ? Math.min(1, (now - anim.t0) / anim.dur) : 1;
    const [IN, HID, OUT] = layout.layers;
    const R = layout.R;

    // edges
    const drawEdge = (a, b, wt, active, contribution, showDot, labelT) => {
      const col = wt >= 0 ? c.c1 : c.c2;
      ctx.strokeStyle = active ? col : fade(col, 0.28);
      ctx.lineWidth = 1 + Math.abs(wt) * (layout.small ? 1.3 : 1.8);
      ctx.beginPath(); ctx.moveTo(a.x + R, a.y); ctx.lineTo(b.x - R, b.y); ctx.stroke();
      if (!layout.small) {
        const lx = L.lerp(a.x + R, b.x - R, labelT), ly = L.lerp(a.y, b.y, labelT);
        const s = "×" + String(wt).replace("-", "−");
        ctx.font = `600 11px ${c.font}`;
        const tw = ctx.measureText(s).width + 8;
        ctx.fillStyle = c.surface; ctx.fillRect(lx - tw / 2, ly - 8, tw, 16);
        ctx.fillStyle = c.ink2; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(s, lx, ly);
      }
      if (showDot) {
        const px = L.lerp(a.x + R, b.x - R, t), py = L.lerp(a.y, b.y, t);
        const dc = contribution >= 0 ? c.c1 : c.c2;
        const rr = 3 + Math.min(7, Math.sqrt(Math.abs(contribution)) * 5);
        ctx.fillStyle = dc; ctx.strokeStyle = c.surface; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(px, py, rr, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        if (!layout.small && Math.abs(contribution) >= 0.005) {
          ctx.font = `700 11px ${c.mono}`; ctx.fillStyle = c.ink; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
          ctx.fillText(f2(contribution), px, py - rr - 2);
        }
      }
    };
    const flowing1 = anim && anim.from === 0 && t < 1;
    const flowing2 = anim && anim.from === 1 && t < 1;
    IN.forEach((a, i) => HID.forEach((b, j) => {
      const active = stage >= 1 || flowing1;
      drawEdge(a, b, W1[j][i], active, x[i] * W1[j][i], flowing1, 0.28 + 0.1 * (j - 1) * (i ? -1 : 1));
    }));
    HID.forEach((a, j) => {
      const active = stage >= 2 || flowing2;
      drawEdge(a, OUT[0], W2[j], active && v.h[j] > 0, v.h[j] * W2[j], flowing2 && v.h[j] > 0, 0.5);
    });

    // nodes
    const node = (n, value, known, glow, label, sub, isSel) => {
      ctx.fillStyle = known ? (glow ? c.accentSoft : c.surface2) : c.surface;
      ctx.strokeStyle = isSel ? c.c5 : known && glow ? c.accent : c.line;
      ctx.lineWidth = isSel ? 3.5 : known && glow ? 2.5 : 1.5;
      ctx.beginPath(); ctx.arc(n.x, n.y, R, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.fillStyle = known ? c.ink : c.muted; ctx.font = `700 ${layout.small ? 12 : 14}px ${c.mono}`;
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(known ? value : "?", n.x, n.y + 1);
      ctx.font = `600 ${layout.small ? 10 : 11.5}px ${c.font}`; ctx.fillStyle = c.ink2; ctx.textBaseline = "top";
      ctx.fillText(label, n.x, n.y + R + 4);
      if (sub) { ctx.fillStyle = c.muted; ctx.font = `${layout.small ? 9.5 : 11}px ${c.mono}`; ctx.textBaseline = "bottom"; ctx.fillText(sub, n.x, n.y - R - 3); }
    };
    IN.forEach((n, i) => node(n, x[i].toFixed(2), true, x[i] > 0, IN_NAMES[i], null, selected.layer === 0 && selected.i === i));
    HID.forEach((n, j) => node(n, f2(v.h[j]), stage >= 1, v.h[j] > 0, `h${j + 1} ${HID_NAMES[j]}`, stage >= 1 ? `Σ ${f2(v.z1[j])}` : null, selected.layer === 1 && selected.i === j));
    const pTxt = Math.round(v.p * 100) + "%";
    node(OUT[0], pTxt, stage >= 2, v.p > 0.5, stage >= 2 ? (v.p > 0.5 ? "🏏 boundary!" : "🧤 not a boundary") : "boundary?", stage >= 2 ? `Σ ${f2(v.z2)}` : null, selected.layer === 2);

    // column titles
    ctx.fillStyle = c.muted; ctx.font = `700 ${layout.small ? 9.5 : 11}px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
    ["INPUT", "HIDDEN · ReLU", "OUTPUT · sigmoid"].forEach((s, k) => ctx.fillText(s, layout.layers[k][0].x, ht - 4));
  });

  // ---- readouts ----
  function readouts() {
    const v = compute();
    const set = (id, s) => { const el = get(id); if (el) el.textContent = s; };
    set("fp-stage", ["inputs", "hidden layer", "output ✓"][stage]);
    set("fp-hidden", stage >= 1 ? v.h.map(f2).join(", ") : "?");
    set("fp-out", stage >= 2 ? (v.p * 100).toFixed(1) + "%" : "?");
    const os = get("fp-out-stat"); if (os) os.className = "stat " + (stage >= 2 ? (v.p > 0.5 ? "good" : "bad") : "");
    const calc = get("fp-calc");
    if (calc) {
      let s;
      if (selected.layer === 0) s = `${IN_NAMES[selected.i]} = ${x[selected.i].toFixed(2)} (input neurons just pass their number on)`;
      else if (selected.layer === 1) {
        const j = selected.i, w = W1[j];
        s = stage >= 1
          ? `h${j + 1} = ReLU(${w[0]}×${x[0].toFixed(2)} + ${w[1]}×${x[1].toFixed(2)} + (${B1[j]})) = ReLU(${f2(v.z1[j])}) = ${f2(v.h[j])}`
          : `h${j + 1} is not computed yet. Step forward to fill the hidden layer.`;
      } else {
        s = stage >= 2
          ? `out = sigmoid(1.5×${f2(v.h[0])} + 2.0×${f2(v.h[1])} + (−2.5)×${f2(v.h[2])} + (−1.5)) = sigmoid(${f2(v.z2)}) = ${v.p.toFixed(3)}`
          : stage >= 1 ? "Hidden layer ready. Step once more to compute the output." : "Press \"Run forward\" or \"Step one layer\".";
      }
      calc.textContent = s.replace(/-/g, "−");
    }
    if (stage >= 2) L.challenge(chal, v.h[2] > 0 && v.p > 0.5);
  }

  // ---- animation ----
  function loop() {
    raf = 0;
    view.paintNow();
    if (!anim) return;
    if (performance.now() - anim.t0 >= anim.dur) {
      stage = anim.from + 1;
      const chain = anim.chain;
      anim = null;
      readouts();
      view.paintNow();
      if (chain && stage < 2) startFlow(true);
      return;
    }
    raf = requestAnimationFrame(loop);
  }
  function startFlow(chain) {
    if (stage >= 2 || anim) return;
    if (L.reducedMotion()) {
      stage = chain ? 2 : stage + 1;
      readouts(); view.redraw(); return;
    }
    anim = { from: stage, t0: performance.now(), dur: DUR, chain };
    if (stage === 0) selected = { layer: 1, i: 0 };
    else selected = { layer: 2, i: 0 };
    if (!raf) raf = requestAnimationFrame(loop);
  }
  function resetAll() {
    if (raf) cancelAnimationFrame(raf);
    raf = 0; anim = null; stage = 0; selected = { layer: 2, i: 0 };
    readouts(); view.redraw();
  }

  const run = get("fp-run"), step = get("fp-step"), rst = get("fp-reset");
  if (run) run.addEventListener("click", () => { if (stage >= 2) { stage = 0; } startFlow(true); });
  if (step) step.addEventListener("click", () => { if (stage >= 2) { stage = 0; readouts(); view.redraw(); return; } startFlow(false); });
  if (rst) rst.addEventListener("click", resetAll);
  [speedEl, angleEl].forEach((el, i) => el && el.addEventListener("input", () => {
    x[i] = +el.value;
    // when the pass is already complete, keep it live so you can explore
    readouts(); view.redraw();
  }));

  L.pointer(canvasEl, {
    down(p) {
      if (!layout) return;
      layout.layers.forEach((ns, li) => ns.forEach((n, i) => {
        if (Math.hypot(p.x - n.x, p.y - n.y) <= layout.R + 8) { selected = { layer: li, i }; readouts(); view.redraw(); }
      }));
    },
    move(p) {
      if (!layout) return;
      const over = layout.layers.some((ns) => ns.some((n) => Math.hypot(p.x - n.x, p.y - n.y) <= layout.R + 8));
      canvasEl.style.cursor = over ? "pointer" : "default";
    },
  });

  readouts();
})();
