/* Lesson 2 · Data, features & labels. A table of Chattogram flats linked to a
 * scatter plot: hover a row or a dot, pick the X feature, and slide a train/test split. */
(function () {
  "use strict";
  const L = window.LearnAI;
  if (!L) return;
  const $ = (id) => document.getElementById(id);
  const cv = $("flat-canvas"), tbody = document.querySelector("#flat-table tbody");
  if (!cv || !tbody) return;

  const FLATS = [
    ["Agrabad", 850, 3.5, 2, 14000], ["Nasirabad", 1200, 2.0, 5, 22000], ["Khulshi", 1600, 2.5, 6, 32000],
    ["Halishahar", 900, 7.0, 3, 12000], ["Chawkbazar", 700, 1.5, 4, 13000], ["Muradpur", 1000, 1.8, 1, 17000],
    ["Bahaddarhat", 950, 4.0, 7, 14500], ["Panchlaish", 1400, 1.2, 3, 28000], ["Patenga", 1100, 12.0, 2, 13000],
    ["Oxygen", 800, 5.5, 5, 11000], ["Kotwali", 1250, 3.8, 8, 21000], ["Chandgaon", 1050, 6.5, 4, 14000],
  ].map(([area, size, dist, floor, rent]) => ({ area, size, dist, floor, rent }));

  const FEAT = {
    size: { label: "Size (sqft)", range: [500, 1750], fmt: (v) => v.toFixed(0) },
    dist: { label: "Distance to GEC Circle (km)", range: [0, 12.5], fmt: (v) => +v.toFixed(1) },
    floor: { label: "Floor number", range: [0, 10], fmt: (v) => v.toFixed(0) },
  };

  const xSel = $("flat-x"), split = $("flat-split"), splitOut = $("flat-split-out");
  const ch = $("ch-flats");
  let xKey = xSel ? xSel.value : "floor";
  let hot = -1, pinned = -1, order = [], nTest = 0, shuffleSeed = 3;
  let geom = null;

  function shuffle() {
    const r = L.rng(shuffleSeed);
    order = FLATS.map((_, i) => i);
    for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
  }
  const isTest = (i) => order.indexOf(i) < nTest;

  function corr(key) {
    const n = FLATS.length, xs = FLATS.map((f) => f[key]), ys = FLATS.map((f) => f.rent);
    const mx = xs.reduce((a, b) => a + b) / n, my = ys.reduce((a, b) => a + b) / n;
    let sxy = 0, sxx = 0, syy = 0;
    for (let k = 0; k < n; k++) { sxy += (xs[k] - mx) * (ys[k] - my); sxx += (xs[k] - mx) ** 2; syy += (ys[k] - my) ** 2; }
    return sxy / Math.sqrt(sxx * syy);
  }

  // build table rows
  FLATS.forEach((f, i) => {
    const tr = document.createElement("tr");
    tr.dataset.i = i;
    tr.innerHTML = `<td>${f.area}</td><td class="num">${f.size}</td><td class="num">${f.dist.toFixed(1)}</td><td class="num">${f.floor}</td><td class="num">${f.rent.toLocaleString("en-US")}</td><td><span class="tag"></span></td>`;
    tr.addEventListener("mouseenter", () => setHot(i));
    tr.addEventListener("mouseleave", () => setHot(-1));
    tr.addEventListener("click", () => { pinned = pinned === i ? -1 : i; setHot(i); });
    f.tr = tr;
    tbody.append(tr);
  });

  function setHot(i) {
    hot = i;
    const show = hot >= 0 ? hot : pinned;
    FLATS.forEach((f, k) => f.tr.classList.toggle("hot", k === show));
    view.redraw();
  }

  function draw(ctx, w, h, c) {
    const narrow = w < 460;
    const F = FEAT[xKey];
    const pad = narrow ? { l: 44, r: 12, t: 30, b: 40 } : { l: 56, r: 20, t: 30, b: 42 };
    const ax = L.axes(ctx, w, h, c, { x: F.range, y: [10000, 35000], pad, ticks: 5,
      xLabel: F.label, yLabel: "Rent (৳ per month)",
      fmt: (v) => (v >= 5000 ? (v / 1000).toFixed(0) + "k" : xKey === "size" ? v.toFixed(0) : String(+v.toFixed(1))) });
    geom = ax;
    const { sx, sy } = ax;
    // simple trend line (least squares on all rows) so the "pattern" is visible
    const n = FLATS.length, xs = FLATS.map((f) => f[xKey]), ys = FLATS.map((f) => f.rent);
    const mx = xs.reduce((a, b) => a + b) / n, my = ys.reduce((a, b) => a + b) / n;
    let sxy = 0, sxx = 0;
    for (let k = 0; k < n; k++) { sxy += (xs[k] - mx) * (ys[k] - my); sxx += (xs[k] - mx) ** 2; }
    const slope = sxy / sxx;
    ctx.save();
    ctx.beginPath(); ctx.rect(pad.l, pad.t, w - pad.l - pad.r, h - pad.t - pad.b); ctx.clip();
    ctx.setLineDash([5, 5]); ctx.strokeStyle = c.muted; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(sx(F.range[0]), sy(my + slope * (F.range[0] - mx))); ctx.lineTo(sx(F.range[1]), sy(my + slope * (F.range[1] - mx))); ctx.stroke();
    ctx.restore();

    const show = hot >= 0 ? hot : pinned;
    FLATS.forEach((f, i) => {
      const X = sx(f[xKey]), Y = sy(f.rent), test = isTest(i), r = i === show ? 9 : 6.5;
      ctx.beginPath(); ctx.arc(X, Y, r, 0, Math.PI * 2);
      if (test) { ctx.fillStyle = c.surface; ctx.fill(); ctx.strokeStyle = c.c2; ctx.lineWidth = 3; ctx.stroke(); }
      else { ctx.fillStyle = c.c1; ctx.fill(); ctx.strokeStyle = c.surface; ctx.lineWidth = 1.5; ctx.stroke(); }
    });
    if (show >= 0) {
      const f = FLATS[show], X = sx(f[xKey]), Y = sy(f.rent);
      ctx.strokeStyle = c.ink; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(X, Y, 12, 0, Math.PI * 2); ctx.stroke();
      const txt = `${f.area}: ${F.fmt(f[xKey])} → ৳${f.rent.toLocaleString("en-US")}`;
      ctx.font = `600 12px ${c.font}`;
      const tw = ctx.measureText(txt).width + 14;
      const bx = L.clamp(X - tw / 2, 4, w - tw - 4), by = Y - 40 < pad.t ? Y + 18 : Y - 40;
      ctx.fillStyle = c.ink; ctx.beginPath(); ctx.roundRect ? ctx.roundRect(bx, by, tw, 24, 6) : ctx.rect(bx, by, tw, 24); ctx.fill();
      ctx.fillStyle = c.surface; ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.fillText(txt, bx + 7, by + 12);
    }
    // legend for train / test
    ctx.font = `12px ${c.font}`; ctx.textBaseline = "middle"; ctx.textAlign = "right";
    const lx = w - pad.r;
    ctx.fillStyle = c.ink2; ctx.fillText("test", lx, 14);
    let tw = ctx.measureText("test").width;
    ctx.beginPath(); ctx.arc(lx - tw - 10, 14, 5, 0, 7); ctx.strokeStyle = c.c2; ctx.lineWidth = 2.5; ctx.stroke();
    ctx.fillText("train", lx - tw - 22, 14);
    const tw2 = ctx.measureText("train").width;
    ctx.beginPath(); ctx.arc(lx - tw - 32 - tw2, 14, 5, 0, 7); ctx.fillStyle = c.c1; ctx.fill();
  }

  const view = L.canvas(cv, draw);

  function update() {
    nTest = split ? +split.value : 0;
    if (splitOut) splitOut.textContent = `${nTest} flat${nTest === 1 ? "" : "s"} (${Math.round((100 * nTest) / FLATS.length)}%)`;
    FLATS.forEach((f, i) => {
      const tag = f.tr.querySelector(".tag"), t = isTest(i);
      tag.className = "tag " + (t ? "test" : "train");
      tag.textContent = t ? "test" : "train";
    });
    $("flat-tt").textContent = `${FLATS.length - nTest} / ${nTest}`;
    const r = corr(xKey), a = Math.abs(r);
    const word = a > 0.8 ? "strong" : a > 0.4 ? "medium" : "weak";
    $("flat-r").textContent = `${word} ${r >= 0 ? "↗" : "↘"} (r = ${r.toFixed(2)})`;
    const st = $("flat-r-stat");
    if (st) { st.classList.toggle("good", a > 0.8); st.classList.toggle("bad", a < 0.4); }
    L.challenge(ch, xKey === "size" && nTest === 3);
    view.redraw();
  }

  L.pointer(cv, {
    move(p) {
      if (!geom) return;
      let best = -1, bd = 16 * 16;
      FLATS.forEach((f, i) => { const d = (geom.sx(f[xKey]) - p.x) ** 2 + (geom.sy(f.rent) - p.y) ** 2; if (d < bd) { bd = d; best = i; } });
      if (best !== hot) setHot(best);
    },
    down(p) {
      this.move(p);
      pinned = hot;
      setHot(hot);
    },
    leave() { setHot(-1); },
  });

  if (xSel) xSel.addEventListener("change", () => { xKey = xSel.value; update(); });
  if (split) split.addEventListener("input", update);
  const sh = $("flat-shuffle");
  if (sh) sh.addEventListener("click", () => { shuffleSeed++; shuffle(); update(); });

  shuffle();
  update();
})();
