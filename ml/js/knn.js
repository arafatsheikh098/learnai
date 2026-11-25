/* Lesson 6 · k-nearest neighbours. Houses in a para support Abahani or Mohammedan.
 * Place a new house, see its k nearest neighbours vote, shade the predicted regions,
 * and watch an "unscaled" feature squash the neighbourhood circle into an oval. */
(function () {
  "use strict";
  const L = window.LearnAI;
  if (!L) return;
  const $ = (id) => document.getElementById(id);
  const cv = $("knn-canvas");
  if (!cv) return;
  const kIn = $("knn-k"), shadeIn = $("knn-shade"), unIn = $("knn-unscaled"), ch = $("ch-knn");
  const setText = (id, v) => { const el = $(id); if (el) el.textContent = v; };
  const NAMES = ["Abahani", "Mohammedan"];

  // houses: a wavy border between the two clubs, plus a few "rebel" houses
  const r = L.rng(5), H = [];
  for (let i = 0; i < 64; i++) {
    const x = r.range(0.3, 9.7), y = r.range(0.3, 9.7);
    let cls = y > 5 + 1.7 * Math.sin(x * 0.75 + 0.4) ? 1 : 0;
    if (r() < 0.1) cls = 1 - cls;
    H.push({ x, y, cls });
  }
  let q = { x: 3.2, y: 6.1 }, k = 3, geom = null, shadeCache = null;

  const scaleX = () => (unIn && unIn.checked ? 10 : 1);
  function neighbours(x, y, kk, skip = -1) {
    const s = scaleX();
    const d = [];
    for (let i = 0; i < H.length; i++) {
      if (i === skip) continue;
      d.push({ i, d: Math.hypot(s * (H[i].x - x), H[i].y - y) });
    }
    d.sort((a, b) => a.d - b.d);
    return d.slice(0, kk);
  }
  function vote(nb) {
    const v = [0, 0];
    nb.forEach((n) => v[H[n.i].cls]++);
    return { v, cls: v[1] > v[0] ? 1 : 0 };
  }
  function loo(kk) {
    let ok = 0;
    H.forEach((h, i) => { if (vote(neighbours(h.x, h.y, kk, i)).cls === h.cls) ok++; });
    return ok / H.length;
  }

  function draw(ctx, w, h, c) {
    const narrow = w < 460;
    const pad = narrow ? { l: 12, r: 12, t: 34, b: 14 } : { l: 16, r: 16, t: 34, b: 16 };
    // equal-aspect map: 10 × 10 units
    const size = Math.min(w - pad.l - pad.r, h - pad.t - pad.b);
    const ox = (w - size) / 2, oy = pad.t + (h - pad.t - pad.b - size) / 2;
    const sx = (x) => ox + (x / 10) * size, sy = (y) => oy + size - (y / 10) * size;
    sx.invert = (X) => ((X - ox) / size) * 10; sy.invert = (Y) => ((oy + size - Y) / size) * 10;
    geom = { sx, sy, ox, oy, size };

    ctx.fillStyle = c.surface2; ctx.fillRect(ox, oy, size, size);
    // shading (cached per size/k/scaling)
    if (shadeIn && shadeIn.checked) {
      const key = `${w}x${h}:${k}:${scaleX()}`;
      if (!shadeCache || shadeCache.key !== key) {
        const cell = narrow ? 7 : 8, cells = [];
        for (let X = ox; X < ox + size; X += cell) {
          for (let Y = oy; Y < oy + size; Y += cell) {
            const { v, cls } = vote(neighbours(sx.invert(X + cell / 2), sy.invert(Y + cell / 2), k));
            cells.push(X, Y, cls, Math.max(v[0], v[1]) / k);
          }
        }
        shadeCache = { key, cells, cell };
      }
      const { cells, cell } = shadeCache;
      for (let i = 0; i < cells.length; i += 4) {
        const share = cells[i + 3];
        ctx.fillStyle = L.alpha(cells[i + 2] ? c.c2 : c.c1, (c.dark ? 0.1 : 0.08) + (share - 0.5) * (c.dark ? 0.34 : 0.3));
        ctx.fillRect(cells[i], cells[i + 1], Math.min(cell, ox + size - cells[i]), Math.min(cell, oy + size - cells[i + 1]));
      }
    }
    // little road grid so it feels like a map
    ctx.strokeStyle = L.alpha(c.line, 0.9); ctx.lineWidth = 1;
    for (let g = 0; g <= 10; g += 2.5) {
      ctx.beginPath(); ctx.moveTo(sx(g), oy); ctx.lineTo(sx(g), oy + size); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(ox, sy(g)); ctx.lineTo(ox + size, sy(g)); ctx.stroke();
    }
    ctx.strokeStyle = c.line; ctx.strokeRect(ox, oy, size, size);

    const nb = neighbours(q.x, q.y, k);
    const res = vote(nb);
    // neighbourhood circle (an oval when units are mixed)
    const rad = nb.length ? nb[nb.length - 1].d : 0, s = scaleX();
    ctx.save();
    ctx.beginPath(); ctx.rect(ox, oy, size, size); ctx.clip();
    ctx.setLineDash([5, 4]); ctx.strokeStyle = c.ink2; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.ellipse(sx(q.x), sy(q.y), Math.max(1, (rad / s / 10) * size), Math.max(1, (rad / 10) * size), 0, 0, Math.PI * 2); ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();
    // lines to neighbours
    nb.forEach((n) => {
      const hh = H[n.i];
      ctx.strokeStyle = L.alpha(hh.cls ? c.c2 : c.c1, 0.9); ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(sx(q.x), sy(q.y)); ctx.lineTo(sx(hh.x), sy(hh.y)); ctx.stroke();
    });
    // houses (little house shapes)
    const nbSet = new Set(nb.map((n) => n.i));
    H.forEach((hh, i) => {
      const X = sx(hh.x), Y = sy(hh.y), s2 = narrow ? 5.5 : 6.5;
      ctx.beginPath();
      ctx.moveTo(X - s2, Y + s2); ctx.lineTo(X - s2, Y - s2 * 0.2); ctx.lineTo(X, Y - s2 * 1.2); ctx.lineTo(X + s2, Y - s2 * 0.2); ctx.lineTo(X + s2, Y + s2); ctx.closePath();
      ctx.fillStyle = hh.cls ? c.c2 : c.c1; ctx.fill();
      ctx.strokeStyle = nbSet.has(i) ? c.ink : c.surface; ctx.lineWidth = nbSet.has(i) ? 2.5 : 1.2; ctx.stroke();
    });
    // the new house: a star in the predicted colour
    const X = sx(q.x), Y = sy(q.y);
    ctx.beginPath();
    for (let i = 0; i < 10; i++) {
      const a = -Math.PI / 2 + (i * Math.PI) / 5, rr = i % 2 ? 6 : 14;
      ctx.lineTo(X + Math.cos(a) * rr, Y + Math.sin(a) * rr);
    }
    ctx.closePath();
    ctx.fillStyle = res.cls ? c.c2 : c.c1; ctx.fill(); ctx.strokeStyle = c.ink; ctx.lineWidth = 2; ctx.stroke();
    // top label
    ctx.font = `600 12px ${c.font}`; ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillStyle = c.ink2;
    if (!narrow) ctx.fillText(`k = ${k}: ${res.v[0]} Abahani vs ${res.v[1]} Mohammedan`, w - pad.r, 15);
  }
  const view = L.canvas(cv, draw);

  function update() {
    k = kIn ? +kIn.value : 3;
    const res = vote(neighbours(q.x, q.y, k)), r1 = vote(neighbours(q.x, q.y, 1));
    setText("knn-votes", `${res.v[0]} A · ${res.v[1]} M`);
    setText("knn-pred", NAMES[res.cls]);
    setText("knn-k1", NAMES[r1.cls]);
    const acc = loo(k);
    setText("knn-loo", Math.round(acc * 100) + "%");
    const st = $("knn-loo-stat");
    if (st) { st.classList.toggle("good", acc >= 0.85); st.classList.toggle("bad", acc < 0.75); }
    L.challenge(ch, k >= 9 && res.cls !== r1.cls);
    view.redraw();
  }

  L.pointer(cv, {
    down(p) { move(p); },
    move(p, e, isDown) { if (isDown) move(p); },
  });
  function move(p) {
    if (!geom) return;
    q = { x: L.clamp(geom.sx.invert(p.x), 0, 10), y: L.clamp(geom.sy.invert(p.y), 0, 10) };
    update();
  }
  if (kIn) kIn.addEventListener("input", update);
  if (shadeIn) shadeIn.addEventListener("change", () => view.redraw());
  if (unIn) unIn.addEventListener("change", update);
  update();
})();
