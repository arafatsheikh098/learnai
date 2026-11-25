/* Landing page: a real tiny neural network training live in the hero,
 * the lesson gallery (built from the course manifests) and scroll reveals. */
(function () {
  "use strict";
  const L = window.LearnAI;
  if (!L) return;

  // ======================================================================
  // 1. Live hero: a 2-16-16-1 tanh network learning shifting 2D patterns
  // ======================================================================
  const el = document.getElementById("live");
  if (el) liveHero(el);

  function liveHero(canvasEl) {
    const rand = L.rng(7);
    const N = 140;
    const SIZES = [2, 16, 16, 1];
    const PATTERNS = ["circle", "xor", "spiral", "moons"];
    const NAMES = { circle: "◎ circle", xor: "✕ XOR", spiral: "🌀 spiral", moons: "☾ two moons" };
    const ui = {
      epoch: document.getElementById("live-epoch"),
      acc: document.getElementById("live-acc"),
      pattern: document.getElementById("live-pattern"),
      picks: Array.from(document.querySelectorAll(".live-foot [data-cls]")),
    };

    // ---------- data ----------
    function make(kind) {
      const pts = [];
      const half = N / 2;
      for (let i = 0; i < N; i++) {
        const cls = i < half ? 1 : 0;
        const j = cls ? i : i - half;
        let x, y;
        if (kind === "circle") {
          const a = rand() * Math.PI * 2;
          const r = cls ? Math.sqrt(rand()) * 0.42 : 0.62 + rand() * 0.33;
          x = Math.cos(a) * r; y = Math.sin(a) * r;
        } else if (kind === "xor") {
          const sx = rand() < 0.5 ? -1 : 1;
          const sy = cls ? sx : -sx;                       // same sign => class 1
          x = sx * (0.1 + rand() * 0.8); y = sy * (0.1 + rand() * 0.8);
        } else if (kind === "spiral") {
          const t = j / half;
          const a = t * 1.75 * Math.PI + (cls ? 0 : Math.PI);
          const r = 0.1 + t * 0.82;
          x = Math.cos(a) * r + rand.normal() * 0.035; y = Math.sin(a) * r + rand.normal() * 0.035;
        } else { // moons
          const th = rand() * Math.PI;
          const mx = cls ? Math.cos(th) : 1 - Math.cos(th);
          const my = cls ? Math.sin(th) : 0.5 - Math.sin(th);
          x = (mx - 0.5) * 0.78 + rand.normal() * 0.04; y = (my - 0.25) * 0.95 + rand.normal() * 0.04;
        }
        pts.push({ x, y, cls });
      }
      return pts;
    }

    let patternIdx = 0;
    let points = make(PATTERNS[0]).map((p) => ({ ...p, fx: p.x, fy: p.y, tx: p.x, ty: p.y }));
    let morphT = 1;                                          // 1 = finished
    const userPts = [];

    // ---------- network ----------
    let W, B;
    function init() {
      W = []; B = [];
      for (let l = 1; l < SIZES.length; l++) {
        const nin = SIZES[l - 1], nout = SIZES[l];
        const w = new Float64Array(nin * nout);
        for (let k = 0; k < w.length; k++) w[k] = rand.normal() * Math.sqrt(1 / nin);
        W.push(w); B.push(new Float64Array(nout));
      }
    }
    init();
    const acts = SIZES.map((n) => new Float64Array(n));
    const deltas = SIZES.map((n) => new Float64Array(n));

    function forward(x, y) {
      acts[0][0] = x; acts[0][1] = y;
      for (let l = 1; l < SIZES.length; l++) {
        const a = acts[l - 1], out = acts[l], w = W[l - 1], b = B[l - 1];
        const nin = SIZES[l - 1], last = l === SIZES.length - 1;
        for (let o = 0; o < SIZES[l]; o++) {
          let z = b[o];
          for (let i = 0; i < nin; i++) z += w[o * nin + i] * a[i];
          out[o] = last ? 1 / (1 + Math.exp(-z)) : Math.tanh(z);
        }
      }
      return acts[SIZES.length - 1][0];
    }
    function trainOne(x, y, target, lr) {
      const p = forward(x, y);
      const Lst = SIZES.length - 1;
      deltas[Lst][0] = p - target;                           // BCE + sigmoid
      for (let l = Lst; l >= 1; l--) {
        const nin = SIZES[l - 1], w = W[l - 1], b = B[l - 1], a = acts[l - 1], d = deltas[l];
        if (l > 1) {
          const dp = deltas[l - 1];
          for (let i = 0; i < nin; i++) {
            let s = 0;
            for (let o = 0; o < SIZES[l]; o++) s += w[o * nin + i] * d[o];
            dp[i] = s * (1 - a[i] * a[i]);                   // tanh'
          }
        }
        for (let o = 0; o < SIZES[l]; o++) {
          const g = lr * d[o];
          b[o] -= g;
          for (let i = 0; i < nin; i++) w[o * nin + i] -= g * a[i];
        }
      }
    }
    const allPts = () => points.concat(userPts);
    let epoch = 0;
    function trainEpochs(n) {
      const pts = allPts();
      for (let e = 0; e < n; e++) {
        for (let k = pts.length - 1; k > 0; k--) { const j = (rand() * (k + 1)) | 0; [pts[k], pts[j]] = [pts[j], pts[k]]; }
        for (const p of pts) trainOne(p.x, p.y, p.cls, 0.03);
        epoch++;
      }
    }
    function accuracy() {
      const pts = allPts();
      let ok = 0;
      for (const p of pts) if ((forward(p.x, p.y) > 0.5 ? 1 : 0) === p.cls) ok++;
      return ok / pts.length;
    }

    // ---------- drawing ----------
    const G = { w: 64, h: 48 };
    const off = document.createElement("canvas");
    off.width = G.w; off.height = G.h;
    const offCtx = off.getContext("2d");
    const img = offCtx.createImageData(G.w, G.h);
    function rgb(css) {
      const m = /^#?([0-9a-f]{6})$/i.exec(css.trim());
      if (m) { const n = parseInt(m[1], 16); return [n >> 16, (n >> 8) & 255, n & 255]; }
      const r = css.match(/\d+(\.\d+)?/g);
      return r ? r.slice(0, 3).map(Number) : [128, 128, 128];
    }
    let K = 1;                       // pixels per data unit
    const toPx = (x, y, w, h) => [w / 2 + x * K, h / 2 - y * K];
    const toData = (px, py, w, h) => [(px - w / 2) / K, (h / 2 - py) / K];

    const view = L.canvas(canvasEl, (ctx, w, h, c) => {
      K = (h / 2) * 0.9;
      const A = rgb(c.c1), Bc = rgb(c.c2), S = rgb(c.surface);
      const d = img.data;
      for (let gy = 0; gy < G.h; gy++) {
        for (let gx = 0; gx < G.w; gx++) {
          const [x, y] = toData(((gx + 0.5) / G.w) * w, ((gy + 0.5) / G.h) * h, w, h);
          const p = forward(x, y);
          const col = p > 0.5 ? A : Bc;
          const s = Math.min(1, Math.abs(p - 0.5) * 2) * (c.dark ? 0.34 : 0.34);
          const o = (gy * G.w + gx) * 4;
          d[o] = S[0] + (col[0] - S[0]) * s; d[o + 1] = S[1] + (col[1] - S[1]) * s; d[o + 2] = S[2] + (col[2] - S[2]) * s; d[o + 3] = 255;
        }
      }
      offCtx.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(off, 0, 0, w, h);

      // faint axes
      ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.globalAlpha = 0.7;
      ctx.beginPath(); ctx.moveTo(w / 2, 0); ctx.lineTo(w / 2, h); ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2); ctx.stroke();
      ctx.globalAlpha = 1;

      const r = Math.max(3.5, Math.min(6, w / 110));
      for (const p of points) dot(ctx, ...toPx(p.x, p.y, w, h), r, p.cls ? c.c1 : c.c2, c.surface, false);
      for (const p of userPts) dot(ctx, ...toPx(p.x, p.y, w, h), r + 2, p.cls ? c.c1 : c.c2, c.surface, true, c.ink);
    });
    function dot(ctx, x, y, r, fill, stroke, ring, ink) {
      ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = fill; ctx.fill();
      ctx.lineWidth = 1.5; ctx.strokeStyle = stroke; ctx.stroke();
      if (ring) { ctx.beginPath(); ctx.arc(x, y, r + 3, 0, Math.PI * 2); ctx.strokeStyle = ink; ctx.lineWidth = 1.5; ctx.stroke(); }
    }

    // ---------- UI ----------
    let addCls = 1;
    ui.picks.forEach((b) => b.addEventListener("click", (e) => {
      e.stopPropagation();
      addCls = +b.dataset.cls;
      ui.picks.forEach((o) => o.setAttribute("aria-pressed", o === b ? "true" : "false"));
    }));
    let userHoldUntil = 0;
    canvasEl.addEventListener("click", (e) => {
      const r = canvasEl.getBoundingClientRect();
      const [x, y] = toData(e.clientX - r.left, e.clientY - r.top, view.w, view.h);
      userPts.push({ x, y, cls: addCls });
      if (userPts.length > 30) userPts.shift();
      userHoldUntil = performance.now() + 15000;           // let them watch their points get learned
      if (reduced) { trainEpochs(150); paintStats(); view.paintNow(); }
    });
    function paintStats() {
      if (ui.epoch) ui.epoch.textContent = epoch.toLocaleString();
      if (ui.acc) ui.acc.textContent = Math.round(accuracy() * 100) + "%";
      if (ui.pattern) ui.pattern.textContent = NAMES[PATTERNS[patternIdx]];
    }

    function nextPattern() {
      patternIdx = (patternIdx + 1) % PATTERNS.length;
      const next = make(PATTERNS[patternIdx]);
      points.forEach((p, i) => { p.fx = p.x; p.fy = p.y; p.tx = next[i].x; p.ty = next[i].y; p.cls = next[i].cls; });
      userPts.length = 0;
      morphT = 0;
      goodSince = 0; patternStart = performance.now();
    }

    // ---------- loop ----------
    const reduced = L.reducedMotion();
    if (reduced) {
      trainEpochs(1200); paintStats(); view.paintNow();
      return;
    }
    let running = true, visible = true, last = performance.now();
    let goodSince = 0, patternStart = performance.now(), statTick = 0;
    function frame(now) {
      if (!running) return;
      const dt = Math.min(64, now - last); last = now;
      if (morphT < 1) {
        morphT = Math.min(1, morphT + dt / 1100);
        const t = morphT < 0.5 ? 4 * morphT ** 3 : 1 - (-2 * morphT + 2) ** 3 / 2;   // easeInOutCubic
        for (const p of points) { p.x = L.lerp(p.fx, p.tx, t); p.y = L.lerp(p.fy, p.ty, t); }
      }
      trainEpochs(2);
      if ((statTick += dt) > 180) {
        statTick = 0;
        const acc = accuracy();
        paintStats();
        if (morphT >= 1 && now > userHoldUntil) {
          if (acc >= 0.97) { if (!goodSince) goodSince = now; } else goodSince = 0;
          if ((goodSince && now - goodSince > 2600) || now - patternStart > 22000) nextPattern();
        }
      }
      view.paintNow();
      requestAnimationFrame(frame);
    }
    function setRunning(on) {
      if (on === running) return;
      running = on;
      if (on) { last = performance.now(); requestAnimationFrame(frame); }
    }
    new IntersectionObserver((es) => { visible = es[0].isIntersecting; setRunning(visible && !document.hidden); }).observe(canvasEl);
    document.addEventListener("visibilitychange", () => setRunning(visible && !document.hidden));
    paintStats();
    requestAnimationFrame(frame);
  }

  // ======================================================================
  // 2. Gallery of lesson playgrounds
  // ======================================================================
  const gal = document.getElementById("gallery");
  if (gal && window.COURSES) {
    const tiles = [];
    for (const [id, c] of Object.entries(window.COURSES)) {
      c.lessons.forEach((l, i) => {
        const src = (t) => L.url(`assets/img/gallery/${id}-${l.slug}-${t}.webp`);
        const t = L.h("a", { class: "tile", href: L.url(`${id}/${l.slug}.html`), "data-course": id, style: `--tile-accent:var(--${id})` },
          L.h("div", { class: "shot" },
            L.h("img", { class: "light", src: src("light"), alt: `${l.title} interactive visual`, loading: "lazy", width: 640, height: 400 }),
            L.h("img", { class: "dark", src: src("dark"), alt: "", loading: "lazy", width: 640, height: 400 }),
            L.h("span", { class: "play" }, "▶ Play")),
          L.h("div", { class: "cap" },
            L.h("small", {}, `${id.toUpperCase()} · lesson ${i + 1}`),
            L.h("strong", {}, `${l.emoji} ${l.title}`),
            L.h("span", {}, l.summary)));
        tiles.push(t);
      });
    }
    gal.replaceChildren(...tiles);
    const tabs = Array.from(document.querySelectorAll(".tabs [data-filter]"));
    tabs.forEach((b) => b.addEventListener("click", () => {
      tabs.forEach((o) => o.setAttribute("aria-selected", o === b ? "true" : "false"));
      tiles.forEach((t) => { t.hidden = b.dataset.filter !== "all" && t.dataset.course !== b.dataset.filter; });
    }));
  }

  // ======================================================================
  // 3. Reveal sections on scroll
  // ======================================================================
  const reveals = document.querySelectorAll(".reveal");
  if ("IntersectionObserver" in window && !L.reducedMotion()) {
    const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }), { rootMargin: "0px 0px -8% 0px" });
    reveals.forEach((r) => io.observe(r));
  } else reveals.forEach((r) => r.classList.add("in"));
})();
