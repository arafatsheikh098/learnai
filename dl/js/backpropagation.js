/* Lesson: Loss & Backpropagation — forward, blame flows backwards, SGD update, loss curve. */
(function () {
  "use strict";
  const L = window.LearnAI;
  const canvasEl = document.getElementById("bp-canvas");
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
  const n2 = (v) => (Math.abs(v) < 0.005 ? "0.00" : v.toFixed(2)).replace("-", "−");
  const n3 = (v) => (Math.abs(v) < 0.0005 ? "0.000" : v.toFixed(3)).replace("-", "−");

  const SHOTS = [
    { x: [0.8, 0.4], y: 1, name: "Shot A (six)" },
    { x: [0.3, 0.9], y: 0, name: "Shot B (caught)" },
    { x: [0.2, 0.1], y: 0, name: "Shot C (dot ball)" },
  ];
  const INIT = { W: [[2.0, 0.5], [1.0, 1.5], [-0.5, 2.0]], B: [-0.5, -1.0, -1.2], V: [1.5, 2.0, -2.5], C: -1.5 };
  const clone0 = (o) => JSON.parse(JSON.stringify(o));
  let net = clone0(INIT);
  const clone = (o) => JSON.parse(JSON.stringify(o));

  function forward(x) {
    const z = net.W.map((w, j) => w[0] * x[0] + w[1] * x[1] + net.B[j]);
    const h = z.map((v) => Math.max(0, v));
    const zo = net.V[0] * h[0] + net.V[1] * h[1] + net.V[2] * h[2] + net.C;
    return { z, h, zo, p: L.sigmoid(zo) };
  }
  const bce = (p, y) => { const q = L.clamp(p, 1e-7, 1 - 1e-7); return -(y * Math.log(q) + (1 - y) * Math.log(1 - q)); };
  function gradsFor(shot) {
    const f = forward(shot.x);
    const dOut = f.p - shot.y;
    const gV = f.h.map((h) => dOut * h);
    const dh = net.V.map((v) => dOut * v);
    const dz = dh.map((g, j) => (f.z[j] > 0 ? g : 0));
    const gW = dz.map((g) => [g * shot.x[0], g * shot.x[1]]);
    return { f, dOut, gV, gC: dOut, dh, dz, gW, gB: dz.slice() };
  }
  function applyGrads(g, lr) {
    for (let j = 0; j < 3; j++) {
      net.V[j] -= lr * g.gV[j];
      net.W[j][0] -= lr * g.gW[j][0];
      net.W[j][1] -= lr * g.gW[j][1];
      net.B[j] -= lr * g.gB[j];
    }
    net.C -= lr * g.gC;
  }
  function batchGrads() {
    const acc = { gV: [0, 0, 0], gC: 0, gW: [[0, 0], [0, 0], [0, 0]], gB: [0, 0, 0] };
    SHOTS.forEach((s) => {
      const g = gradsFor(s);
      for (let j = 0; j < 3; j++) {
        acc.gV[j] += g.gV[j] / 3; acc.gB[j] += g.gB[j] / 3;
        acc.gW[j][0] += g.gW[j][0] / 3; acc.gW[j][1] += g.gW[j][1] / 3;
      }
      acc.gC += g.gC / 3;
    });
    return acc;
  }
  const avgLoss = () => SHOTS.reduce((a, s) => a + bce(forward(s.x).p, s.y), 0) / SHOTS.length;

  // ---- state ----
  const shotSel = get("bp-shot"), lrEl = get("bp-lr"), chal = get("ch-bp"), explain = get("bp-explain");
  let shotIdx = 0, phase = 0, grads = null, steps = 0, history = [avgLoss()], anim = null, raf = 0, trainLeft = 0;
  let selHidden = 0, justUpdated = false, layout = null;
  const lr = () => (lrEl ? +lrEl.value : 0.5);

  function resetAll() {
    stopAll();
    net = clone(INIT);
    phase = 0; grads = null; steps = 0; justUpdated = false;
    history = [avgLoss()];
    say("Start with <b>1 · Forward</b>: the network makes its guess for this shot.");
    refresh();
  }
  function say(html) { if (explain) explain.innerHTML = html; }

  // ---- drawing ----
  function computeLayout(w, ht) {
    const small = w < 560;
    const R = small ? 21 : 27;
    const colX = [small ? 46 : w * 0.13, w * 0.5, w - (small ? 56 : w * 0.15)];
    const ys = (n) => Array.from({ length: n }, (_, i) => ht * (n === 1 ? (small ? 0.53 : 0.5) : (small ? 0.23 : 0.17) + ((small ? 0.6 : 0.66) * i) / (n - 1)));
    return { small, R, layers: [ys(2).map((y) => ({ x: colX[0], y })), ys(3).map((y) => ({ x: colX[1], y })), ys(1).map((y) => ({ x: colX[2], y }))] };
  }
  function pill(ctx, c, x, y, text, col, bg) {
    ctx.font = `700 ${layout.small ? 10 : 11}px ${c.mono}`;
    const tw = ctx.measureText(text).width + 10;
    ctx.fillStyle = bg || c.surface; ctx.strokeStyle = col; ctx.lineWidth = 1.2;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(x - tw / 2, y - 9, tw, 18, 9); else ctx.rect(x - tw / 2, y - 9, tw, 18);
    ctx.fill(); ctx.stroke();
    ctx.fillStyle = col; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(text, x, y + 0.5);
  }

  const view = L.canvas(canvasEl, (ctx, w, ht, c) => {
    layout = computeLayout(w, ht);
    const shot = SHOTS[shotIdx];
    const f = forward(shot.x);
    const [IN, HID, OUT] = layout.layers;
    const R = layout.R;
    const now = performance.now();
    const t = anim ? Math.min(1, (now - anim.t0) / anim.dur) : 1;
    const backT = anim && anim.type === "back" ? t : phase >= 2 ? 1 : 0;   // 0..1 across both segments
    const fwdT = anim && anim.type === "fwd" ? t : 1;
    const known = phase >= 1 || (anim && anim.type === "fwd");
    const blame = c.c5;

    // ----- edges -----
    const edge = (a, b, wt, grad, seg, li, isSelEdge) => {
      const col = wt >= 0 ? c.c1 : c.c2;
      ctx.strokeStyle = justUpdated ? col : fade(col, phase >= 1 || anim ? 0.85 : 0.5);
      ctx.lineWidth = 1 + Math.min(6, Math.abs(wt) * (layout.small ? 1.2 : 1.6));
      ctx.beginPath(); ctx.moveTo(a.x + R, a.y); ctx.lineTo(b.x - R, b.y); ctx.stroke();
      // forward dots
      if (anim && anim.type === "fwd") {
        const tt = li === 0 ? L.clamp(fwdT * 2, 0, 1) : L.clamp(fwdT * 2 - 1, 0, 1);
        if (tt > 0 && tt < 1) {
          ctx.fillStyle = c.ink2;
          ctx.beginPath(); ctx.arc(L.lerp(a.x + R, b.x - R, tt), L.lerp(a.y, b.y, tt), 3.5, 0, Math.PI * 2); ctx.fill();
        }
      }
      // backward blame pulses: segment 0 = output->hidden (first half), segment 1 = hidden->input (second half)
      const segT = seg === 0 ? L.clamp(backT * 2, 0, 1) : L.clamp(backT * 2 - 1, 0, 1);
      if (anim && anim.type === "back" && segT > 0 && segT < 1 && Math.abs(grad) > 1e-9) {
        const px = L.lerp(b.x - R, a.x + R, segT), py = L.lerp(b.y, a.y, segT);
        ctx.fillStyle = blame; ctx.strokeStyle = c.surface; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(px, py, 4 + Math.min(6, Math.abs(grad) * 14), 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      }
      // label: gradient once blame has passed, otherwise the weight
      const lt = li === 0 ? 0.3 : 0.5;
      const lx = L.lerp(a.x + R, b.x - R, lt), ly = L.lerp(a.y, b.y, lt);
      const showGrad = segT >= 1 && phase >= 1 && grads;
      const showLabel = !layout.small || li === 1 || isSelEdge;
      if (!showLabel) return;
      if (showGrad) pill(ctx, c, lx, ly, "∇" + n2(grad), blame, c.surface);
      else if (!layout.small) pill(ctx, c, lx, ly, n2(wt), c.muted, c.surface);
    };
    IN.forEach((a, i) => HID.forEach((b, j) => {
      const g = grads ? grads.gW[j][i] : 0;
      edge(a, b, net.W[j][i], g, 1, 0, j === selHidden);
    }));
    HID.forEach((a, j) => edge(a, OUT[0], net.V[j], grads ? grads.gV[j] : 0, 0, 1, true));

    // ----- nodes -----
    const node = (n, txt, on, label, isSel) => {
      ctx.fillStyle = on ? c.accentSoft : c.surface2;
      ctx.strokeStyle = isSel ? c.c5 : on ? c.accent : c.line; ctx.lineWidth = isSel ? 3 : 2;
      ctx.beginPath(); ctx.arc(n.x, n.y, R, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.fillStyle = c.ink; ctx.font = `700 ${layout.small ? 12 : 14}px ${c.mono}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(txt, n.x, n.y + 1);
      ctx.fillStyle = c.ink2; ctx.font = `600 ${layout.small ? 10 : 11}px ${c.font}`; ctx.textBaseline = "top";
      ctx.fillText(label, n.x, n.y + R + 4);
    };
    IN.forEach((n, i) => node(n, shot.x[i].toFixed(1), true, ["speed", "angle"][i], false));
    const hidKnown = known && (anim && anim.type === "fwd" ? fwdT >= 0.5 : true);
    HID.forEach((n, j) => {
      node(n, hidKnown ? n2(f.h[j]) : "?", hidKnown && f.h[j] > 0, `h${j + 1}`, j === selHidden);
      if (phase >= 1 && grads && backT >= 0.5) {
        const dz = grads.dz[j];
        pill(ctx, c, n.x, n.y - R - 12, "blame " + n2(dz), dz === 0 ? c.muted : blame, c.surface);
      }
    });
    const outKnown = known && (anim && anim.type === "fwd" ? fwdT >= 1 : true);
    node(OUT[0], outKnown ? Math.round(f.p * 100) + "%" : "?", outKnown && f.p > 0.5, `target ${shot.y}`, false);
    if (outKnown && phase >= 1) {
      const O = OUT[0];
      pill(ctx, c, O.x, O.y + R + 28, "loss " + n3(bce(f.p, shot.y)), c.bad, c.surface);
      if (grads && backT > 0) pill(ctx, c, O.x, O.y - R - 12, "blame " + n2(grads.dOut), blame, c.surface);
    }
    ctx.fillStyle = c.muted; ctx.font = `700 ${layout.small ? 9.5 : 11}px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
    ["INPUT", "HIDDEN · ReLU", "OUTPUT"].forEach((s, k) => ctx.fillText(s, layout.layers[k][0].x, ht - 4));
    if (anim && anim.type === "back") {
      ctx.fillStyle = blame; ctx.font = `700 12px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
      ctx.fillText("◀ blame flowing backwards", w / 2, ht - 22);
    }
  });

  // ---- loss chart ----
  const lossCanvas = get("bp-loss");
  const lossView = lossCanvas ? L.canvas(lossCanvas, (ctx, w, h, c) => {
    const n = Math.max(20, history.length - 1);
    const ymax = Math.max(0.4, Math.ceil(Math.max(...history) * 10) / 10);
    const { sx, sy } = L.axes(ctx, w, h, c, { x: [0, n], y: [0, ymax], ticks: 4, pad: { l: 40, r: 12, t: 26, b: 30 }, xLabel: "updates", fmt: (v) => (v >= 10 ? v.toFixed(0) : +v.toFixed(2)) });
    ctx.strokeStyle = c.c3; ctx.lineWidth = 1; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(sx(0), sy(0.05)); ctx.lineTo(sx(n), sy(0.05)); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = c.c3; ctx.font = `11px ${c.font}`; ctx.textAlign = "right"; ctx.textBaseline = "bottom";
    ctx.fillText("goal 0.05", sx(n), sy(0.05) - 2);
    ctx.strokeStyle = c.accent; ctx.lineWidth = 2.5; ctx.beginPath();
    history.forEach((v, i) => { const X = sx(i), Y = sy(Math.min(v, ymax)); if (i) ctx.lineTo(X, Y); else ctx.moveTo(X, Y); });
    ctx.stroke();
    const last = history[history.length - 1];
    ctx.fillStyle = c.accent; ctx.beginPath(); ctx.arc(sx(history.length - 1), sy(Math.min(last, ymax)), 4, 0, Math.PI * 2); ctx.fill();
  }) : null;

  // ---- readouts ----
  function refresh() {
    const shot = SHOTS[shotIdx];
    const f = forward(shot.x);
    const set = (id, s) => { const el = get(id); if (el) el.textContent = s; };
    set("bp-pred", phase >= 1 ? n3(f.p) : "?");
    set("bp-target", String(shot.y));
    set("bp-lossv", phase >= 1 ? n3(bce(f.p, shot.y)) : "?");
    const a = avgLoss();
    set("bp-avg", n3(a));
    set("bp-steps", String(steps));
    const as = get("bp-avg-stat"); if (as) as.className = "stat " + (a < 0.05 ? "good" : "");
    L.challenge(chal, a < 0.05);
    view.redraw();
    if (lossView) lossView.redraw();
  }

  // ---- animation ----
  function loop() {
    raf = 0;
    if (trainLeft > 0) {
      applyGrads(batchGrads(), lr());
      steps++; trainLeft--; history.push(avgLoss());
      phase = 0; grads = null; justUpdated = true;
      refresh();
      if (trainLeft === 0) finishTrain();
      else raf = requestAnimationFrame(loop);
      return;
    }
    view.paintNow();
    if (!anim) return;
    if (performance.now() - anim.t0 >= anim.dur) { const done = anim.done; anim = null; done(); refresh(); return; }
    raf = requestAnimationFrame(loop);
  }
  function animate(type, dur, done) {
    if (L.reducedMotion()) { done(); refresh(); return; }
    anim = { type, t0: performance.now(), dur, done };
    if (!raf) raf = requestAnimationFrame(loop);
  }
  function stopAll() { if (raf) cancelAnimationFrame(raf); raf = 0; anim = null; trainLeft = 0; }

  function doForward() {
    if (anim || trainLeft) return;
    justUpdated = false; grads = null; phase = 0;
    animate("fwd", 1000, () => {
      phase = 1;
      const shot = SHOTS[shotIdx], f = forward(shot.x);
      say(`Prediction <b>${n3(f.p)}</b>, target <b>${shot.y}</b>. Loss = ${shot.y ? "−ln(p)" : "−ln(1 − p)"} = <b>${n3(bce(f.p, shot.y))}</b>. Now press <b>2 · Blame backwards</b>.`);
    });
  }
  function doBack() {
    if (anim || trainLeft) return;
    if (phase < 1) { say("Do <b>1 · Forward</b> first. We need a prediction before we can blame anyone!"); return; }
    grads = gradsFor(SHOTS[shotIdx]);
    animate("back", 1400, () => {
      phase = 2;
      const g = grads, j = selHidden;
      const dead = g.f.z.map((z, k) => (z <= 0 ? `h${k + 1}` : null)).filter(Boolean);
      say(`Output blame = p − y = <b>${n3(g.dOut)}</b>. h${j + 1}'s blame = ${n3(g.dOut)} × weight ${n2(net.V[j])}${g.f.z[j] > 0 ? "" : " × 0 (silent ReLU)"} = <b>${n3(g.dz[j])}</b>.` +
        (dead.length ? ` ${dead.join(", ")} ${dead.length > 1 ? "were" : "was"} silent, so ${dead.length > 1 ? "they get" : "it gets"} no blame.` : "") +
        ` Now press <b>3 · Update weights</b>.`);
    });
  }
  function doUpdate() {
    if (anim || trainLeft) return;
    if (phase < 2 || !grads) { say("First run <b>1 · Forward</b> and <b>2 · Blame backwards</b> so every weight knows its gradient."); return; }
    const before = bce(grads.f.p, SHOTS[shotIdx].y);
    const oldV = net.V[0];
    applyGrads(grads, lr());
    steps++; history.push(avgLoss());
    const after = bce(forward(SHOTS[shotIdx].x).p, SHOTS[shotIdx].y);
    say(`Every weight moved against its gradient (learning rate ${lr().toFixed(2)}). For example h1→out: ${n3(oldV)} − ${lr().toFixed(2)} × (${n3(grads.gV[0])}) = <b>${n3(net.V[0])}</b>. Loss on this shot: ${n3(before)} → <b>${n3(after)}</b>. Press <b>1 · Forward</b> to go again.`);
    phase = 0; grads = null; justUpdated = true;
    refresh();
  }
  function doTrain() {
    if (anim || trainLeft) return;
    const n = 20;
    if (L.reducedMotion()) {
      for (let i = 0; i < n; i++) { applyGrads(batchGrads(), lr()); steps++; history.push(avgLoss()); }
      phase = 0; grads = null; justUpdated = true; finishTrain(); refresh(); return;
    }
    trainLeft = n;
    say("Training: forward → blame → update on all three shots, 20 times…");
    if (!raf) raf = requestAnimationFrame(loop);
  }
  function finishTrain() {
    const a = avgLoss(), first = history[0];
    say(a > first
      ? `Uh-oh: the average loss went <b>up</b> to ${n3(a)}. The steps were too big and some ReLU neurons may have died (stuck at 0, getting no blame ever again). Try Reset and a smaller learning rate.`
      : `Average loss is now <b>${n3(a)}</b> (it started at ${n3(first)}). ${a < 0.05 ? "🎉 Below 0.05: the network has learned all three shots." : "Keep going!"}`);
  }

  const on = (id, fn) => { const el = get(id); if (el) el.addEventListener("click", fn); };
  on("bp-fwd", doForward); on("bp-back", doBack); on("bp-upd", doUpdate); on("bp-train", doTrain);
  on("bp-reset", resetAll);
  if (shotSel) shotSel.addEventListener("change", () => {
    if (anim) return;
    shotIdx = +shotSel.value; phase = 0; grads = null; justUpdated = false;
    say(`Now learning from <b>${SHOTS[shotIdx].name}</b>. Press <b>1 · Forward</b>.`);
    refresh();
  });

  L.pointer(canvasEl, {
    down(p) {
      if (!layout) return;
      layout.layers[1].forEach((n, j) => { if (Math.hypot(p.x - n.x, p.y - n.y) <= layout.R + 8) { selHidden = j; view.redraw(); } });
    },
  });

  resetAll();
})();
