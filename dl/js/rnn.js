/* Lesson: RNNs — unrolled toy RNN with fading memory vs gated (LSTM/GRU-style) memory. */
(function () {
  "use strict";
  const L = window.LearnAI;
  const mainEl = document.getElementById("rnn-canvas");
  if (!L || !mainEl) return;
  const memEl = document.getElementById("rnn-mem");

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
  const pct = (v) => (v >= 0.995 ? "100%" : v >= 0.1 ? Math.round(v * 100) + "%" : v >= 0.001 ? (v * 100).toFixed(1) + "%" : "<0.1%");

  // ---------- toy language knowledge ----------
  const LEX = {
    good: 1, great: 1, excellent: 1, tasty: 1, delicious: 1, love: 1, loved: 1, happy: 1, best: 1, amazing: 1, won: 0.9, win: 0.9,
    nice: 0.8, fresh: 0.7, kind: 0.7, honest: 0.7, sweet: 0.6, fast: 0.5, quick: 0.5, quickly: 0.5, clean: 0.6, friendly: 0.8,
    bad: -1, terrible: -1, awful: -1, worst: -1, hate: -1, hated: -1, sad: -1, rude: -1, lost: -0.8, lose: -0.8, dirty: -0.8,
    broken: -0.7, cold: -0.6, late: -0.6, slow: -0.5, tiring: -0.5, expensive: -0.5, crowded: -0.4, boring: -0.7,
  };
  const NEG = new Set(["not", "never", "no", "hardly"]);
  const TURN = new Set(["but", "however", "although", "though"]);
  const MAXW = 18;

  function tokenize(text) {
    return (text || "").toLowerCase().replace(/n't\b/g, " not").replace(/[^\p{L}\s]/gu, " ").split(/\s+/).filter(Boolean).slice(0, MAXW);
  }
  function analyse(words) {
    return words.map((w, i) => {
      let score = LEX[w] || 0;
      if (score && (NEG.has(words[i - 1]) || NEG.has(words[i - 2]))) score = -0.6 * score;   // "not bad" = mildly good
      const kind = score ? "sent" : NEG.has(w) ? "neg" : TURN.has(w) ? "turn" : "filler";
      return { w, score, kind };
    });
  }
  function embedding(word, score) {
    let hsh = 2166136261;
    for (const ch of word) { hsh ^= ch.codePointAt(0); hsh = Math.imul(hsh, 16777619) >>> 0; }
    const r = L.rng(hsh), v = [];
    for (let k = 0; k < 8; k++) v.push((r() * 2 - 1) * 0.55);
    if (score) for (let k = 0; k < 3; k++) v[k] = Math.sign(score) * (0.75 + 0.2 * r());
    return v;
  }
  // write strength z per word: memory = (1 - z) * old + z * new   (GRU-style mixing)
  function gate(tok, mode, keep) {
    if (mode === "rnn") return 1 - keep;
    return tok.kind === "sent" ? 0.6 : tok.kind === "turn" ? 0.85 : tok.kind === "neg" ? 0.3 : 0.05;
  }
  // shares[t][i] = how much of word i is in memory after reading word t (empty memory gets the rest)
  function simulate(toks, mode, keep) {
    const shares = [];
    let cur = [];
    toks.forEach((tok, t) => {
      const z = gate(tok, mode, keep);
      cur = cur.map((s) => s * (1 - z));
      cur.push(z);
      shares.push(cur.slice());
    });
    return shares;
  }
  const moodOf = (val) => (val > 0.15 ? 1 : val < -0.15 ? -1 : 0);
  const moodVal = (toks, sh) => sh.reduce((a, s, i) => a + s * toks[i].score, 0);
  function truthOf(toks) {
    let start = 0;
    toks.forEach((t, i) => { if (t.kind === "turn") start = i + 1; });
    const s = toks.slice(start).reduce((a, t) => a + t.score, 0);
    return s > 0 ? 1 : s < 0 ? -1 : 0;
  }
  const MOOD = { 1: "😀 positive", 0: "😐 unsure", "-1": "☹️ negative" };

  // ---------- state ----------
  const ui = {
    preset: get("rnn-preset"), text: get("rnn-text"), mode: get("rnn-mode"), keep: get("rnn-keep"),
    step: get("rnn-step"), play: get("rnn-play"), reset: get("rnn-reset"), chal: get("ch-rnn"),
  };
  const S = { toks: [], embs: [], n: 0, sel: -1, raf: 0, playing: false, lastT: 0 };
  const mode = () => (ui.mode ? ui.mode.value : "rnn");
  const keep = () => (ui.keep ? +ui.keep.value : 0.5);

  function load(text) {
    stopPlay();
    S.toks = analyse(tokenize(text));
    S.embs = S.toks.map((t) => embedding(t.w, t.score));
    S.n = 0; S.sel = -1;
    sizeCanvas();
    refresh();
  }
  function cur() { return simulate(S.toks, mode(), keep()); }

  // ---------- main (unrolled) canvas ----------
  let layout = null;
  function sizeCanvas() {
    const stage = mainEl.parentElement;
    const avail = stage ? stage.clientWidth : 600;
    const cw = avail < 500 ? 62 : 76;
    const need = 24 + Math.max(1, S.toks.length) * cw;
    mainEl.style.width = need > avail ? need + "px" : "100%";
    mainEl.style.height = "290px";
  }
  function wordColor(tok, c) {
    if (tok.kind === "sent") return tok.score > 0 ? c.c3 : c.c2;
    if (tok.kind === "neg") return c.c5;
    if (tok.kind === "turn") return c.c4;
    return c.muted;
  }

  const mainView = L.canvas(mainEl, (ctx, w, h, c) => {
    const toks = S.toks, n = toks.length;
    if (!n) {
      ctx.fillStyle = c.muted; ctx.font = `14px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText("Type a sentence or pick one above.", w / 2, h / 2); return;
    }
    const cw = Math.min(110, (w - 24) / n);
    const x0 = 12;
    const colX = (i) => x0 + cw * (i + 0.5);
    layout = { cw, x0, n };
    const sh = cur();
    const selStep = S.sel >= 0 ? S.sel : S.n - 1;
    const memAtSel = selStep >= 0 ? sh[selStep] : [];
    const boxW = Math.min(46, cw - 16), boxY = 124, boxH = 38;
    const sq = Math.min(16, cw * 0.28), sqH = 9;

    // selected column highlight
    if (selStep >= 0) { ctx.fillStyle = fade(c.accent, 0.08); ctx.fillRect(colX(selStep) - cw / 2, 0, cw, h); }

    // arrows between cells (memory flowing right)
    for (let i = 0; i < n - 1; i++) {
      const on = i + 1 < S.n;
      const xa = colX(i) + boxW / 2, xb = colX(i + 1) - boxW / 2;
      ctx.strokeStyle = on ? c.accent : c.line; ctx.lineWidth = on ? 2.5 : 1.5;
      ctx.beginPath(); ctx.moveTo(xa, boxY + boxH / 2); ctx.lineTo(xb - 5, boxY + boxH / 2); ctx.stroke();
      ctx.fillStyle = on ? c.accent : c.line;
      ctx.beginPath(); ctx.moveTo(xb, boxY + boxH / 2); ctx.lineTo(xb - 6, boxY + boxH / 2 - 4); ctx.lineTo(xb - 6, boxY + boxH / 2 + 4); ctx.closePath(); ctx.fill();
    }

    toks.forEach((tok, i) => {
      const X = colX(i), done = i < S.n;
      // memory vector strip (h_t) above the cell
      if (done) {
        const vec = new Array(8).fill(0);
        sh[i].forEach((s, j) => S.embs[j].forEach((v, k) => { vec[k] += s * v; }));
        for (let k = 0; k < 8; k++) {
          const v = L.clamp(vec[k], -1, 1);
          ctx.fillStyle = mixCol(c.surface2, v >= 0 ? c.c1 : c.c2, Math.min(1, Math.abs(v) * 1.3));
          ctx.fillRect(X - sq / 2, 22 + k * (sqH + 2), sq, sqH);
        }
        ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.strokeRect(X - sq / 2 - 1, 21, sq + 2, 8 * (sqH + 2));
        ctx.strokeStyle = c.muted; ctx.beginPath(); ctx.moveTo(X, boxY); ctx.lineTo(X, 22 + 8 * (sqH + 2) + 2); ctx.stroke();
      } else {
        ctx.strokeStyle = c.line; ctx.setLineDash([3, 3]); ctx.strokeRect(X - sq / 2 - 1, 21, sq + 2, 8 * (sqH + 2)); ctx.setLineDash([]);
      }
      // cell
      ctx.fillStyle = done ? c.accentSoft : c.surface2; ctx.strokeStyle = done ? c.accent : c.line; ctx.lineWidth = i === selStep ? 3 : 1.5;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(X - boxW / 2, boxY, boxW, boxH, 8); else ctx.rect(X - boxW / 2, boxY, boxW, boxH);
      ctx.fill(); ctx.stroke();
      ctx.fillStyle = done ? c.ink : c.muted; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      if (mode() === "rnn") { ctx.font = `700 11px ${c.font}`; ctx.fillText("RNN", X, boxY + boxH / 2); }
      else {
        const z = gate(tok, "lstm", keep());
        ctx.font = `700 10px ${c.font}`; ctx.fillText("✏️" + Math.round(z * 100) + "%", X, boxY + boxH / 2);
      }
      // word chip + arrow up
      const col = wordColor(tok, c);
      ctx.font = `600 ${cw < 70 ? 11 : 12.5}px ${c.font}`;
      const tw = Math.min(cw - 6, ctx.measureText(tok.w).width + 12);
      const chipY = 196;
      ctx.strokeStyle = done ? col : c.line; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(X, chipY - 12); ctx.lineTo(X, boxY + boxH + 6); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(X, boxY + boxH + 1); ctx.lineTo(X - 4, boxY + boxH + 8); ctx.lineTo(X + 4, boxY + boxH + 8); ctx.closePath();
      ctx.fillStyle = done ? col : c.line; ctx.fill();
      const remembered = i <= selStep && memAtSel[i] != null ? memAtSel[i] : null;
      const alphaChip = remembered == null ? 0.35 : 0.35 + 0.65 * Math.min(1, remembered * 2.5 + (i === selStep ? 1 : 0));
      ctx.globalAlpha = done ? Math.max(0.35, alphaChip) : 0.35;
      ctx.fillStyle = mixCol(c.surface, col, 0.22); ctx.strokeStyle = col;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(X - tw / 2, chipY - 12, tw, 24, 12); else ctx.rect(X - tw / 2, chipY - 12, tw, 24);
      ctx.fill(); ctx.stroke();
      ctx.fillStyle = c.ink; ctx.textBaseline = "middle";
      ctx.save(); ctx.beginPath(); ctx.rect(X - tw / 2 + 2, chipY - 12, tw - 4, 24); ctx.clip();
      ctx.fillText(tok.w, X, chipY + 0.5); ctx.restore();
      ctx.globalAlpha = 1;
      // remembered %
      if (remembered != null) {
        ctx.fillStyle = remembered < 0.05 ? c.bad : c.ink2; ctx.font = `600 10.5px ${c.mono}`; ctx.textBaseline = "top";
        ctx.fillText(pct(remembered), X, chipY + 18);
        const bw = cw - 18;
        ctx.fillStyle = c.surface2; ctx.fillRect(X - bw / 2, chipY + 34, bw, 5);
        ctx.fillStyle = col; ctx.fillRect(X - bw / 2, chipY + 34, bw * Math.min(1, remembered), 5);
      }
    });
    ctx.fillStyle = c.muted; ctx.font = `600 10.5px ${c.font}`; ctx.textAlign = "left"; ctx.textBaseline = "top";
    ctx.fillText("memory vector →", 6, 4);
    ctx.textBaseline = "bottom"; ctx.fillText("still remembered (at the highlighted step)", 6, h - 4);
  });

  // ---------- memory composition canvas ----------
  const memView = memEl ? L.canvas(memEl, (ctx, w, h, c) => {
    const selStep = S.sel >= 0 ? S.sel : S.n - 1;
    const bx = 16, bw = w - 32, by = 30, bh = 30;
    ctx.fillStyle = c.surface2; ctx.fillRect(bx, by, bw, bh);
    ctx.strokeStyle = c.line; ctx.strokeRect(bx, by, bw, bh);
    ctx.font = `600 11px ${c.font}`; ctx.textBaseline = "bottom"; ctx.textAlign = "left"; ctx.fillStyle = c.ink2;
    if (selStep < 0) { ctx.fillText("Memory is empty. Press \"Feed next word\".", bx, by - 6); return; }
    const sh = cur()[selStep];
    ctx.fillText(`Memory after "${S.toks[selStep].w}" (word ${selStep + 1}): who is in there?`, bx, by - 6);
    let x = bx;
    sh.forEach((s, i) => {
      const segW = s * bw;
      if (segW < 0.5) return;
      const tok = S.toks[i], col = wordColor(tok, c);
      ctx.fillStyle = tok.kind === "filler" ? mixCol(c.surface2, c.muted, i % 2 ? 0.35 : 0.55) : col;
      ctx.fillRect(x, by, segW, bh);
      ctx.strokeStyle = c.surface; ctx.lineWidth = 1; ctx.strokeRect(x, by, segW, bh);
      ctx.font = `600 11px ${c.font}`;
      const label = `${tok.w} ${Math.round(s * 100)}%`;
      if (ctx.measureText(label).width + 6 < segW) {
        ctx.fillStyle = tok.kind === "filler" ? c.ink : c.surface; ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(label, x + segW / 2, by + bh / 2);
      }
      x += segW;
    });
    const empty = 1 - sh.reduce((a, b) => a + b, 0);
    if (empty > 0.02) {
      ctx.fillStyle = c.muted; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.font = `11px ${c.font}`;
      ctx.fillText(`(empty ${Math.round(empty * 100)}%)`, x + (bx + bw - x) / 2, by + bh / 2);
    }
    // mood gauge
    const mv = moodVal(S.toks, sh);
    const gy = by + bh + 34, gx0 = bx + 60, gx1 = bx + bw - 60;
    ctx.strokeStyle = c.line; ctx.lineWidth = 6; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(gx0, gy); ctx.lineTo(gx1, gy); ctx.stroke(); ctx.lineCap = "butt";
    const gxm = (gx0 + gx1) / 2, band = ((gx1 - gx0) / 2) * 0.15;
    ctx.fillStyle = fade(c.muted, 0.25); ctx.fillRect(gxm - band, gy - 6, 2 * band, 12);
    const mx = gxm + L.clamp(mv, -1, 1) * (gx1 - gx0) / 2;
    const md = moodOf(mv);
    ctx.fillStyle = md > 0 ? c.c3 : md < 0 ? c.c2 : c.muted;
    ctx.beginPath(); ctx.arc(mx, gy, 8, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = c.ink2; ctx.font = `12px ${c.font}`; ctx.textBaseline = "middle";
    ctx.textAlign = "right"; ctx.fillText("☹️ sad", gx0 - 10, gy);
    ctx.textAlign = "left"; ctx.fillText("happy 😀", gx1 + 10, gy);
    ctx.textAlign = "center"; ctx.textBaseline = "top"; ctx.font = `600 11px ${c.font}`;
    ctx.fillText(`mood score ${mv >= 0 ? "+" : "−"}${Math.abs(mv).toFixed(2)}`, mx, gy + 12);
  }) : null;

  // ---------- readouts ----------
  function refresh() {
    const set = (id, s) => { const el = get(id); if (el) el.textContent = s; };
    const toks = S.toks, n = toks.length;
    const sh = cur();
    const selStep = S.sel >= 0 ? S.sel : S.n - 1;
    set("rnn-count", `${S.n} / ${n}`);
    if (selStep >= 0) {
      const f = sh[selStep][0];
      set("rnn-first", `"${toks[0].w}" ${pct(f)}`);
      const fs = get("rnn-first-stat"); if (fs) fs.className = "stat " + (f < 0.05 ? "bad" : "");
    } else set("rnn-first", "–");
    let key = -1;
    toks.forEach((t, i) => { if (t.score && (key < 0 || Math.abs(t.score) > Math.abs(toks[key].score))) key = i; });
    set("rnn-key", key < 0 ? "none" : selStep >= key ? `"${toks[key].w}" ${pct(sh[selStep][key])} left` : `"${toks[key].w}" (not read yet)`);
    const truth = truthOf(toks);
    set("rnn-truth", n ? MOOD[truth] : "–");
    if (selStep >= 0) {
      const pm = moodOf(moodVal(toks, sh[selStep]));
      set("rnn-pred", MOOD[pm]);
      const ps = get("rnn-pred-stat");
      if (ps) ps.className = "stat " + (S.n === n && selStep === n - 1 ? (pm === truth ? "good" : "bad") : "");
    } else set("rnn-pred", "–");
    // challenge: whole sentence read in gated mode; plain RNN wrong, gated right
    if (n && S.n === n && mode() === "lstm" && truth !== 0) {
      const rnnPred = moodOf(moodVal(toks, simulate(toks, "rnn", keep())[n - 1]));
      const lstmPred = moodOf(moodVal(toks, sh[n - 1]));
      L.challenge(ui.chal, rnnPred !== truth && lstmPred === truth);
    }
    if (ui.step) ui.step.disabled = S.n >= n;
    mainView.redraw(); if (memView) memView.redraw();
  }

  // ---------- controls ----------
  function feed() { if (S.n < S.toks.length) { S.n++; S.sel = -1; refresh(); } }
  function stopPlay() { S.playing = false; if (S.raf) cancelAnimationFrame(S.raf); S.raf = 0; if (ui.play) ui.play.textContent = "▶ Read it all"; }
  function playFrame(t) {
    S.raf = 0;
    if (!S.playing) return;
    if (t - S.lastT > 420) { S.lastT = t; feed(); }
    if (S.n >= S.toks.length) { stopPlay(); return; }
    S.raf = requestAnimationFrame(playFrame);
  }
  if (ui.step) ui.step.addEventListener("click", () => { stopPlay(); feed(); });
  if (ui.play) ui.play.addEventListener("click", () => {
    if (S.playing) { stopPlay(); return; }
    if (S.n >= S.toks.length) { S.n = 0; S.sel = -1; }
    if (L.reducedMotion()) { S.n = S.toks.length; S.sel = -1; refresh(); return; }
    S.playing = true; S.lastT = 0; ui.play.textContent = "⏸ Pause";
    S.raf = requestAnimationFrame(playFrame);
  });
  if (ui.reset) ui.reset.addEventListener("click", () => { stopPlay(); S.n = 0; S.sel = -1; refresh(); });
  if (ui.mode) ui.mode.addEventListener("change", refresh);
  if (ui.keep) ui.keep.addEventListener("input", refresh);
  if (ui.preset) ui.preset.addEventListener("change", () => {
    if (ui.preset.value === "custom") { if (ui.text) { ui.text.focus(); load(ui.text.value); } return; }
    if (ui.text) ui.text.value = ui.preset.value;
    load(ui.preset.value);
  });
  if (ui.text) ui.text.addEventListener("input", () => { if (ui.preset) ui.preset.value = "custom"; load(ui.text.value); });
  mainEl.addEventListener("click", (e) => {
    if (!layout) return;
    const r = mainEl.getBoundingClientRect();
    const i = Math.floor((e.clientX - r.left - layout.x0) / layout.cw);
    if (i >= 0 && i < S.n) { S.sel = i === S.n - 1 ? -1 : i; refresh(); }
  });
  new ResizeObserver(() => sizeCanvas()).observe(mainEl.parentElement || mainEl);

  const first = ui.preset ? ui.preset.value : "the tea at this stall is good";
  if (ui.text) ui.text.value = first;
  load(first);
})();
