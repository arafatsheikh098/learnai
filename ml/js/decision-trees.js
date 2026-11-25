/* Lesson 7 · Decision trees. Grow a Gini tree one split at a time on 2D "will this
 * street flood?" data. Left: the rectangles it carves. Right: the tree diagram with
 * Gini and counts per node. Max-depth slider, test-set toggle, path for a new street. */
(function () {
  "use strict";
  const L = window.LearnAI;
  if (!L) return;
  const $ = (id) => document.getElementById(id);
  const mapCv = $("tree-map"), treeCv = $("tree-diagram");
  if (!mapCv || !treeCv) return;
  const depthIn = $("tree-depth"), testIn = $("tree-test"), autoBtn = $("tree-auto"), ch = $("ch-tree");
  const setText = (id, v) => { const el = $(id); if (el) el.textContent = v; };
  const X_RANGE = [0, 200], Y_RANGE = [0, 5];
  const FEAT = { x: { short: "Rain", unit: "mm" }, y: { short: "Height", unit: "m" } };

  function gen(seed, n) {
    const r = L.rng(seed), D = [];
    for (let i = 0; i < n; i++) {
      const x = r.range(5, 195), y = r.range(0.2, 4.8);
      let c = (x > 70 && y < 2.5) || (x > 140 && y < 4) ? 1 : 0;
      if (r() < 0.08) c = 1 - c;
      D.push({ x, y, c });
    }
    return D;
  }
  const TRAIN = gen(8, 70), TEST = gen(108, 150);

  const gini = (idx) => {
    if (!idx.length) return 0;
    const p = idx.filter((i) => TRAIN[i].c).length / idx.length;
    return 1 - p * p - (1 - p) * (1 - p);
  };
  function bestSplit(idx) {
    let best = null;
    for (const f of ["x", "y"]) {
      const vals = [...new Set(idx.map((i) => TRAIN[i][f]))].sort((a, b) => a - b);
      for (let j = 0; j < vals.length - 1; j++) {
        const t = (vals[j] + vals[j + 1]) / 2;
        const Lx = idx.filter((i) => TRAIN[i][f] <= t), Rx = idx.filter((i) => TRAIN[i][f] > t);
        const g = (Lx.length * gini(Lx) + Rx.length * gini(Rx)) / idx.length;
        if (!best || g < best.g - 1e-12) best = { f, t, g, L: Lx, R: Rx };
      }
    }
    return best;
  }
  const makeNode = (idx, depth, box) => {
    const pos = idx.filter((i) => TRAIN[i].c).length;
    return { idx, depth, box, pos, neg: idx.length - pos, gini: gini(idx), cls: pos * 2 >= idx.length ? 1 : 0 };
  };

  let root, leaves, splits = 0, target = 0, maxDepth = 3, query = null, hoverNode = null, timer = 0;

  // best-first growth: split the leaf whose best question removes the most impurity
  function growOne() {
    let pick = null, pb = null, gain = 1e-9;
    for (const l of leaves) {
      if (l.depth >= maxDepth || l.idx.length < 2 || l.gini === 0) continue;
      if (l._best === undefined) l._best = bestSplit(l.idx);
      const b = l._best;
      if (!b) continue;
      const gn = l.idx.length * (l.gini - b.g);
      if (gn > gain) { gain = gn; pick = l; pb = b; }
    }
    if (!pick) return false;
    pick.f = pb.f; pick.t = pb.t;
    const bx = pick.box;
    const boxL = pb.f === "x" ? { ...bx, x1: pb.t } : { ...bx, y1: pb.t };
    const boxR = pb.f === "x" ? { ...bx, x0: pb.t } : { ...bx, y0: pb.t };
    pick.L = makeNode(pb.L, pick.depth + 1, boxL);
    pick.R = makeNode(pb.R, pick.depth + 1, boxR);
    leaves.splice(leaves.indexOf(pick), 1, pick.L, pick.R);
    splits++;
    return true;
  }
  function rebuild(n) {
    root = makeNode(TRAIN.map((_, i) => i), 0, { x0: X_RANGE[0], x1: X_RANGE[1], y0: Y_RANGE[0], y1: Y_RANGE[1] });
    leaves = [root]; splits = 0;
    while (splits < n && growOne()) { /* grow */ }
    target = splits;
  }
  function leafFor(p) {
    let n = root;
    while (n.L) n = p[n.f] <= n.t ? n.L : n.R;
    return n;
  }
  function pathFor(p) {
    const out = [];
    let n = root;
    while (n.L) {
      const yes = p[n.f] <= n.t;
      out.push({ node: n, yes });
      n = yes ? n.L : n.R;
    }
    return { steps: out, leaf: n };
  }
  const question = (n) => (n.f === "x" ? `Rain ≤ ${n.t.toFixed(0)} mm?` : `Height ≤ ${n.t.toFixed(1)} m?`);
  const accuracy = (D) => D.filter((p) => leafFor(p).cls === p.c).length / D.length;

  maxDepth = depthIn ? +depthIn.value : 3;
  rebuild(0); // build the stump before the canvases paint for the first time

  /* ---------- map canvas ---------- */
  let mapGeom = null;
  function drawMap(ctx, w, h, c) {
    const narrow = w < 380;
    const pad = narrow ? { l: 38, r: 10, t: 10, b: 40 } : { l: 42, r: 12, t: 10, b: 42 };
    const ax = L.axes(ctx, w, h, c, { x: X_RANGE, y: Y_RANGE, pad, ticks: 5, xLabel: "Rain in last 24 h (mm)", yLabel: "Height above khal (m)" });
    mapGeom = ax;
    const { sx, sy } = ax;
    const qLeaf = query ? leafFor(query) : null;
    leaves.forEach((l) => {
      const purity = Math.abs(l.pos - l.neg) / Math.max(1, l.idx.length);
      const hl = l === hoverNode || l === qLeaf;
      ctx.fillStyle = L.alpha(l.cls ? c.c1 : c.c2, (c.dark ? 0.08 : 0.07) + purity * (c.dark ? 0.12 : 0.18) + (hl ? 0.12 : 0));
      const X0 = sx(l.box.x0), X1 = sx(l.box.x1), Y0 = sy(l.box.y1), Y1 = sy(l.box.y0);
      ctx.fillRect(X0, Y0, X1 - X0, Y1 - Y0);
      if (hl) { ctx.strokeStyle = c.ink; ctx.lineWidth = 2; ctx.strokeRect(X0 + 1, Y0 + 1, X1 - X0 - 2, Y1 - Y0 - 2); }
    });
    // split lines, thicker for earlier (higher) questions
    (function lines(n) {
      if (!n.L) return;
      ctx.strokeStyle = c.ink; ctx.lineWidth = Math.max(1, 3 - n.depth * 0.6);
      ctx.beginPath();
      if (n.f === "x") { ctx.moveTo(sx(n.t), sy(n.box.y0)); ctx.lineTo(sx(n.t), sy(n.box.y1)); }
      else { ctx.moveTo(sx(n.box.x0), sy(n.t)); ctx.lineTo(sx(n.box.x1), sy(n.t)); }
      ctx.stroke();
      lines(n.L); lines(n.R);
    })(root);
    const showTest = testIn && testIn.checked;
    (showTest ? TEST : TRAIN).forEach((p) => {
      ctx.beginPath(); ctx.arc(sx(p.x), sy(p.y), narrow ? 3.6 : 4.2, 0, Math.PI * 2);
      if (showTest) { ctx.strokeStyle = p.c ? c.c1 : c.c2; ctx.lineWidth = 2; ctx.stroke(); }
      else { ctx.fillStyle = p.c ? c.c1 : c.c2; ctx.fill(); ctx.strokeStyle = c.surface; ctx.lineWidth = 1; ctx.stroke(); }
    });
    if (query) {
      const X = sx(query.x), Y = sy(query.y);
      ctx.strokeStyle = c.ink; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(X - 8, Y); ctx.lineTo(X + 8, Y); ctx.moveTo(X, Y - 8); ctx.lineTo(X, Y + 8); ctx.stroke();
    }
  }
  const mapView = L.canvas(mapCv, drawMap);

  /* ---------- tree diagram ---------- */
  let layout = [];
  function drawTree(ctx, w, h, c) {
    layout = [];
    // in-order leaf positions; parents centred over children
    const order = [];
    (function walk(n) { if (n.L) { walk(n.L); walk(n.R); } else order.push(n); })(root);
    let maxD = 0;
    (function md(n) { maxD = Math.max(maxD, n.depth); if (n.L) { md(n.L); md(n.R); } })(root);
    const padX = 8, top = 16, bottom = 48;
    const slot = (w - 2 * padX) / order.length;
    const levelH = maxD ? Math.min(70, (h - top - bottom - 30) / maxD) : 0;
    const pos = new Map();
    order.forEach((n, i) => pos.set(n, { x: padX + slot * (i + 0.5) }));
    (function place(n) {
      if (n.L) { place(n.L); place(n.R); pos.set(n, { x: (pos.get(n.L).x + pos.get(n.R).x) / 2 }); }
      pos.get(n).y = top + 14 + n.depth * levelH;
    })(root);
    const path = query ? new Set(pathFor(query).steps.map((s) => s.node).concat([leafFor(query)])) : new Set();
    // edges
    (function edges(n) {
      if (!n.L) return;
      const p = pos.get(n);
      [[n.L, "yes"], [n.R, "no"]].forEach(([k, lab]) => {
        const q = pos.get(k), on = path.has(n) && path.has(k);
        ctx.strokeStyle = on ? c.accent : c.line; ctx.lineWidth = on ? 3 : 1.5;
        ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y); ctx.stroke();
        if (levelH > 40 && Math.abs(q.x - p.x) > 26) {
          ctx.fillStyle = c.muted; ctx.font = `10px ${c.font}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
          ctx.fillText(lab, (p.x + q.x) / 2 + (lab === "yes" ? -8 : 8), (p.y + q.y) / 2);
        }
        edges(k);
      });
    })(root);
    // nodes
    const boxW = Math.min(108, slot * (maxD ? 1 : 1) - 6);
    const wide = boxW >= 74;
    (function nodes(n) {
      const p = pos.get(n), leaf = !n.L, on = path.has(n) || n === hoverNode;
      let bw, bh;
      if (wide || n === root && w > 200) {
        bw = Math.min(n.L ? Math.max(boxW, Math.min(116, w - 16)) : boxW, 116); bh = 34;
        if (n.L) bw = Math.min(116, Math.max(bw, 96));
      } else { bw = Math.max(14, Math.min(26, slot - 4)); bh = bw; }
      const x0 = L.clamp(p.x - bw / 2, 2, w - bw - 2), y0 = p.y - bh / 2;
      ctx.fillStyle = leaf ? L.alpha(n.cls ? c.c1 : c.c2, c.dark ? 0.35 : 0.22) : c.surface;
      ctx.strokeStyle = on ? c.accent : leaf ? (n.cls ? c.c1 : c.c2) : c.ink2; ctx.lineWidth = on ? 3 : 1.5;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(x0, y0, bw, bh, 7); else ctx.rect(x0, y0, bw, bh);
      ctx.fill(); ctx.stroke();
      ctx.fillStyle = c.ink; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      if (bh === 34) {
        ctx.font = `600 11px ${c.font}`;
        ctx.fillText(leaf ? (n.cls ? "🌊 Flooded" : "☀️ Dry") : question(n), x0 + bw / 2, y0 + 11);
        ctx.font = `10px ${c.font}`; ctx.fillStyle = c.ink2;
        ctx.fillText(`gini ${n.gini.toFixed(2)} · ${n.pos}🌊/${n.neg}☀️`, x0 + bw / 2, y0 + 25);
      } else {
        ctx.font = `700 9px ${c.font}`;
        ctx.fillText(leaf ? (n.cls ? "F" : "D") : (n.f === "x" ? "R" : "H"), x0 + bw / 2, y0 + bh / 2 + 0.5);
      }
      layout.push({ n, x0, y0, bw, bh });
      if (n.L) { nodes(n.L); nodes(n.R); }
    })(root);
    // detail line for hovered (or path) node
    const show = hoverNode || (query ? leafFor(query) : null) || root;
    ctx.fillStyle = c.ink2; ctx.font = `12px ${c.font}`; ctx.textAlign = "left"; ctx.textBaseline = "middle";
    const label = show.L ? `${question(show)} ` : `Leaf → ${show.cls ? "flooded" : "dry"}. `;
    let txt = `${label}Gini ${show.gini.toFixed(3)} · ${show.pos} flooded / ${show.neg} dry`;
    while (ctx.measureText(txt).width > w - 16 && txt.length > 10) txt = txt.slice(0, -2);
    ctx.fillText(txt, 8, h - 14);
    if (!wide && order.length > 1) {
      ctx.fillStyle = c.muted; ctx.font = `10px ${c.font}`; ctx.textAlign = "right";
      ctx.fillText("R = rain? · H = height? · F/D = leaf · tap a box", w - 8, h - 34);
    }
  }
  const treeView = L.canvas(treeCv, drawTree);

  function update() {
    setText("tree-splits", String(splits));
    setText("tree-leaves", String(leaves.length));
    const tr = accuracy(TRAIN), te = accuracy(TEST);
    setText("tree-train", Math.round(tr * 100) + "%");
    setText("tree-testacc", Math.round(te * 100) + "%");
    const st = $("tree-test-stat");
    if (st) { st.classList.toggle("good", te >= 0.85); st.classList.toggle("bad", te < 0.8); }
    if (query) {
      const { steps, leaf } = pathFor(query);
      const parts = steps.map((s) => `${question(s.node).replace("?", "")} → ${s.yes ? "yes" : "no"}`);
      parts.push(leaf.cls ? "🌊 flooded" : "☀️ dry");
      setText("tree-path", parts.join(" · "));
    }
    L.challenge(ch, leaves.length <= 4 && te >= 0.85);
    mapView.redraw(); treeView.redraw();
  }

  function stopAuto() { clearInterval(timer); timer = 0; if (autoBtn) autoBtn.textContent = "▶ Grow to max depth"; }

  L.pointer(mapCv, {
    down(p) {
      if (!mapGeom) return;
      const x = mapGeom.sx.invert(p.x), y = mapGeom.sy.invert(p.y);
      if (x < X_RANGE[0] || x > X_RANGE[1] || y < Y_RANGE[0] || y > Y_RANGE[1]) return;
      query = { x, y }; update();
    },
    move(p, e, isDown) {
      if (!mapGeom || !isDown) return;
      query = { x: L.clamp(mapGeom.sx.invert(p.x), X_RANGE[0], X_RANGE[1]), y: L.clamp(mapGeom.sy.invert(p.y), Y_RANGE[0], Y_RANGE[1]) };
      update();
    },
  });
  const nodeAt = (p) => { const hit = layout.find((b) => p.x >= b.x0 && p.x <= b.x0 + b.bw && p.y >= b.y0 && p.y <= b.y0 + b.bh); return hit ? hit.n : null; };
  L.pointer(treeCv, {
    down(p) { hoverNode = nodeAt(p); mapView.redraw(); treeView.redraw(); },
    move(p) {
      const n = nodeAt(p);
      treeCv.style.cursor = n ? "pointer" : "default";
      if (n && n !== hoverNode) { hoverNode = n; mapView.redraw(); treeView.redraw(); }
    },
    leave() { hoverNode = null; mapView.redraw(); treeView.redraw(); },
  });

  const on = (id, fn) => { const el = $(id); if (el) el.addEventListener("click", fn); };
  on("tree-grow", () => { stopAuto(); if (growOne()) target = splits; update(); });
  on("tree-auto", () => {
    if (timer) { stopAuto(); return; }
    if (autoBtn) autoBtn.textContent = "⏸ Pause";
    const tick = () => { if (growOne()) { target = splits; update(); } else { stopAuto(); update(); } };
    if (L.reducedMotion()) { while (growOne()) { /* all at once */ } target = splits; stopAuto(); update(); return; }
    tick();
    timer = setInterval(tick, 450);
  });
  on("tree-reset", () => { stopAuto(); rebuild(0); query = null; setText("tree-path", "tap the map to drop a street"); update(); });
  if (depthIn) depthIn.addEventListener("input", () => { stopAuto(); maxDepth = +depthIn.value; rebuild(target); update(); });
  if (testIn) testIn.addEventListener("change", () => mapView.redraw());

  update();
})();
