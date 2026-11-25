/* Lesson: The Artificial Neuron — tea stall decision neuron with truth-table challenge. */
(function () {
  "use strict";
  const L = window.LearnAI;
  const canvasEl = document.getElementById("neuron-canvas");
  if (!L || !canvasEl) return;

  // ---- tiny colour helpers (canvas-safe rgba from theme colours) ----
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
  const sliders = { rain: get("w-rain"), money: get("w-money"), friends: get("w-friends"), bias: get("bias") };
  const out = { sum: get("n-sum"), dec: get("n-dec"), match: get("n-match"), matchStat: get("n-match-stat"), formula: get("n-formula") };
  const tbody = document.querySelector("#truth tbody");
  const chal = get("ch-neuron");

  const INPUTS = [
    { key: "rain", emoji: "🌧", name: "Rain" },
    { key: "money", emoji: "💰", name: "Money" },
    { key: "friends", emoji: "👫", name: "Friends" },
  ];
  const x = { rain: 1, money: 1, friends: 0 };
  const rule = (r, m, f) => (m && (!r || f) ? 1 : 0);   // money AND (no rain OR friends)

  const w = () => ({
    rain: +(sliders.rain ? sliders.rain.value : -2),
    money: +(sliders.money ? sliders.money.value : 3),
    friends: +(sliders.friends ? sliders.friends.value : 1.5),
    bias: +(sliders.bias ? sliders.bias.value : -0.5),
  });
  const sumFor = (W, r, m, f) => W.rain * r + W.money * m + W.friends * f + W.bias;
  const fmt = (v) => (Math.abs(v) < 1e-9 ? "0" : (Math.round(v * 100) / 100).toString()).replace("-", "−");

  // ---- truth table ----
  const rows = [];
  if (tbody) {
    for (let i = 0; i < 8; i++) {
      const r = (i >> 2) & 1, m = (i >> 1) & 1, f = i & 1;
      const tr = document.createElement("tr");
      tr.style.cursor = "pointer";
      tr.tabIndex = 0;
      tr.innerHTML = `<td>${r ? "yes" : "no"}</td><td>${m ? "yes" : "no"}</td><td>${f ? "yes" : "no"}</td>` +
        `<td>${rule(r, m, f) ? "☕ go" : "🏠 stay"}</td><td class="ns"></td><td class="ok"></td>`;
      const pick = () => { x.rain = r; x.money = m; x.friends = f; update(true); };
      tr.addEventListener("click", pick);
      tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
      tbody.append(tr);
      rows.push({ tr, r, m, f });
    }
  }

  // ---- layout ----
  let layout = null;
  function computeLayout(wd, ht) {
    const small = wd < 520;
    const R = small ? 19 : 24;
    const inX = small ? 34 : wd * 0.1 + 10;
    const sumX = wd * (small ? 0.46 : 0.45);
    const actX = wd * (small ? 0.7 : 0.69);
    const outX = wd - (small ? 36 : wd * 0.09 + 10);
    const midY = ht * (small ? 0.58 : 0.55);
    return {
      small, R,
      ins: INPUTS.map((inp, i) => ({ ...inp, x: inX, y: ht * (small ? 0.31 + i * 0.27 : 0.22 + i * 0.3) })),
      sum: { x: sumX, y: midY, r: small ? 24 : 30 },
      bias: { x: sumX, y: ht * (small ? 0.17 : 0.12), r: small ? 13 : 15 },
      act: { x: actX, y: midY, w: small ? 54 : 78, h: small ? 46 : 58 },
      out: { x: outX, y: midY },
    };
  }

  let anim = { raf: 0, t0: 0, active: false };
  const DURATION = 900;

  const view = L.canvas(canvasEl, (ctx, wd, ht, c) => {
    layout = computeLayout(wd, ht);
    const W = w();
    const z = sumFor(W, x.rain, x.money, x.friends);
    const go = z > 0;
    const S = layout.sum;
    const now = performance.now();
    const t = anim.active ? Math.min(1, (now - anim.t0) / DURATION) : 1;

    // edges input -> sum
    layout.ins.forEach((n) => {
      const wt = W[n.key], on = x[n.key] === 1;
      const col = wt > 0 ? c.c1 : wt < 0 ? c.c2 : c.muted;
      ctx.strokeStyle = on ? col : fade(col, 0.22);
      ctx.lineWidth = wt === 0 ? 1 : 1.5 + Math.abs(wt) * (layout.small ? 1.6 : 2.2);
      ctx.setLineDash(wt === 0 ? [4, 4] : []);
      ctx.beginPath(); ctx.moveTo(n.x + layout.R, n.y); ctx.lineTo(S.x - S.r, S.y); ctx.stroke();
      ctx.setLineDash([]);
      // weight label
      const lx = L.lerp(n.x + layout.R, S.x - S.r, 0.45), ly = L.lerp(n.y, S.y, 0.45);
      const label = "×" + fmt(wt);
      ctx.font = `600 ${layout.small ? 11 : 12}px ${c.font}`;
      const tw = ctx.measureText(label).width + 10;
      ctx.fillStyle = c.surface; ctx.strokeStyle = on ? col : c.line; ctx.lineWidth = 1;
      roundRect(ctx, lx - tw / 2, ly - 10, tw, 20, 10); ctx.fill(); ctx.stroke();
      ctx.fillStyle = on ? c.ink : c.muted; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(label, lx, ly + 0.5);
      // flowing dot
      if (on && wt !== 0 && t < 1) {
        const px = L.lerp(n.x + layout.R, S.x - S.r, t), py = L.lerp(n.y, S.y, t);
        ctx.fillStyle = col; ctx.beginPath(); ctx.arc(px, py, 3 + Math.min(4, Math.abs(wt)), 0, Math.PI * 2); ctx.fill();
      }
    });

    // bias edge
    const B = layout.bias;
    const bcol = W.bias > 0 ? c.c1 : W.bias < 0 ? c.c2 : c.muted;
    ctx.strokeStyle = bcol; ctx.lineWidth = W.bias === 0 ? 1 : 1 + Math.abs(W.bias) * 1.2;
    ctx.beginPath(); ctx.moveTo(B.x, B.y + B.r); ctx.lineTo(S.x, S.y - S.r); ctx.stroke();
    ctx.fillStyle = c.surface2; ctx.strokeStyle = bcol; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(B.x, B.y, B.r, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.fillStyle = c.ink; ctx.font = `700 12px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText("b", B.x, B.y);
    ctx.textAlign = "left"; ctx.font = `12px ${c.font}`; ctx.fillStyle = c.ink2;
    ctx.fillText("bias " + fmt(W.bias), B.x + B.r + 6, B.y);

    // input nodes
    layout.ins.forEach((n) => {
      const on = x[n.key] === 1;
      ctx.fillStyle = on ? c.accentSoft : c.surface2;
      ctx.strokeStyle = on ? c.accent : c.line; ctx.lineWidth = on ? 2.5 : 1.5;
      ctx.beginPath(); ctx.arc(n.x, n.y, layout.R, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.globalAlpha = on ? 1 : 0.45;
      ctx.font = `${layout.small ? 16 : 20}px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(n.emoji, n.x, n.y + 1);
      ctx.globalAlpha = 1;
      ctx.font = `600 ${layout.small ? 10.5 : 12}px ${c.font}`; ctx.fillStyle = on ? c.ink : c.muted;
      ctx.fillText(`${n.name} = ${on ? 1 : 0}`, n.x, n.y + layout.R + 11);
    });

    // sum node
    const glow = t < 1 ? 0.5 + 0.5 * Math.sin(t * Math.PI) : 0;
    ctx.fillStyle = c.surface; ctx.strokeStyle = c.ink2; ctx.lineWidth = 2 + glow * 2;
    ctx.beginPath(); ctx.arc(S.x, S.y, S.r, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.fillStyle = c.muted; ctx.font = `600 ${layout.small ? 10 : 11}px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText("Σ sum", S.x, S.y - (layout.small ? 8 : 10));
    ctx.fillStyle = c.ink; ctx.font = `700 ${layout.small ? 13 : 16}px ${c.mono}`;
    ctx.fillText(fmt(z), S.x, S.y + (layout.small ? 7 : 9));

    // arrow sum -> act
    const A = layout.act;
    arrow(ctx, S.x + S.r + 2, S.y, A.x - A.w / 2 - 4, A.y, c.muted);

    // activation box with step plot
    ctx.fillStyle = c.surface2; ctx.strokeStyle = c.line; ctx.lineWidth = 1;
    roundRect(ctx, A.x - A.w / 2, A.y - A.h / 2, A.w, A.h, 8); ctx.fill(); ctx.stroke();
    const zx = (v) => A.x + L.clamp(v, -4, 4) / 4 * (A.w / 2 - 6);
    const yTop = A.y - A.h / 2 + 9, yBot = A.y + A.h / 2 - 9;
    ctx.strokeStyle = c.accent; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(A.x - A.w / 2 + 6, yBot); ctx.lineTo(A.x, yBot); ctx.lineTo(A.x, yTop); ctx.lineTo(A.x + A.w / 2 - 6, yTop); ctx.stroke();
    ctx.fillStyle = go ? c.good : c.bad;
    ctx.beginPath(); ctx.arc(zx(z), go ? yTop : yBot, 4.5, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = c.muted; ctx.font = `${layout.small ? 10 : 11}px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "top";
    ctx.fillText("step: > 0 ?", A.x, A.y + A.h / 2 + 5);

    // arrow -> output
    const O = layout.out;
    arrow(ctx, A.x + A.w / 2 + 4, A.y, O.x - (layout.small ? 22 : 30), O.y, c.muted);
    ctx.font = `${layout.small ? 26 : 34}px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(go ? "☕" : "🏠", O.x, O.y - 6);
    ctx.font = `700 ${layout.small ? 12 : 14}px ${c.font}`; ctx.fillStyle = go ? c.good : c.bad;
    ctx.fillText(go ? "Go!" : "Stay", O.x, O.y + (layout.small ? 20 : 26));
  });

  function roundRect(ctx, x0, y0, w0, h0, r) {
    ctx.beginPath();
    ctx.moveTo(x0 + r, y0); ctx.arcTo(x0 + w0, y0, x0 + w0, y0 + h0, r); ctx.arcTo(x0 + w0, y0 + h0, x0, y0 + h0, r);
    ctx.arcTo(x0, y0 + h0, x0, y0, r); ctx.arcTo(x0, y0, x0 + w0, y0, r); ctx.closePath();
  }
  function arrow(ctx, x0, y0, x1, y1, col) {
    if (x1 <= x0) return;
    ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1 - 6, y1); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x1 - 7, y1 - 4); ctx.lineTo(x1 - 7, y1 + 4); ctx.closePath(); ctx.fill();
  }

  // ---- animation (short pulse after each change; stops itself) ----
  function pulse() {
    if (L.reducedMotion()) { view.redraw(); return; }
    anim.t0 = performance.now(); anim.active = true;
    if (!anim.raf) anim.raf = requestAnimationFrame(tick);
  }
  function tick() {
    anim.raf = 0;
    view.paintNow();
    if (performance.now() - anim.t0 < DURATION) anim.raf = requestAnimationFrame(tick);
    else { anim.active = false; view.paintNow(); }
  }

  // ---- update readouts + table ----
  function update(animate) {
    const W = w();
    const z = sumFor(W, x.rain, x.money, x.friends);
    if (out.sum) out.sum.textContent = fmt(z);
    if (out.dec) out.dec.textContent = z > 0 ? "☕ go" : "🏠 stay";
    if (out.formula) {
      out.formula.textContent = `sum = (${fmt(W.rain)}×${x.rain}) + (${fmt(W.money)}×${x.money}) + (${fmt(W.friends)}×${x.friends}) + (${fmt(W.bias)}) = ${fmt(z)}  →  ${z > 0 ? "above 0 → go" : "not above 0 → stay"}`;
    }
    let matched = 0;
    rows.forEach((row) => {
      const ns = sumFor(W, row.r, row.m, row.f) > 0 ? 1 : 0;
      const ok = ns === rule(row.r, row.m, row.f);
      if (ok) matched++;
      row.tr.querySelector(".ns").textContent = ns ? "☕ go" : "🏠 stay";
      const okCell = row.tr.querySelector(".ok");
      okCell.textContent = ok ? "✓" : "✗";
      okCell.style.color = ok ? "var(--good)" : "var(--bad)";
      okCell.style.fontWeight = "700";
      const current = row.r === x.rain && row.m === x.money && row.f === x.friends;
      row.tr.style.background = current ? "var(--accent-soft)" : "";
    });
    if (out.match) out.match.textContent = `${matched} / 8`;
    if (out.matchStat) out.matchStat.className = "stat " + (matched === 8 ? "good" : "");
    L.challenge(chal, matched === 8);
    if (animate) pulse(); else view.redraw();
  }

  Object.values(sliders).forEach((s) => s && s.addEventListener("input", () => update(true)));

  // tap inputs on the canvas
  L.pointer(canvasEl, {
    down(p) {
      if (!layout) return;
      for (const n of layout.ins) {
        if (Math.hypot(p.x - n.x, p.y - n.y) <= layout.R + 10) { x[n.key] = x[n.key] ? 0 : 1; update(true); return; }
      }
    },
    move(p) {
      if (!layout) return;
      const over = layout.ins.some((n) => Math.hypot(p.x - n.x, p.y - n.y) <= layout.R + 10);
      canvasEl.style.cursor = over ? "pointer" : "default";
    },
  });

  update(false);
})();
