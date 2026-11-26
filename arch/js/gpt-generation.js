/* Lesson: How GPT Writes — a real (tiny) word-level trigram language model counted from
   an embedded corpus, with logits → softmax, temperature, top-k, top-p, greedy vs sampling,
   and a causal-mask matrix. Real GPTs compute the probabilities with a Transformer; the
   sampling step here is the same. */
(function () {
  "use strict";

  /* PURE-START */
  const CORPUS = `
the rain started early in chattogram today.
the rain fell on the tin roof all night.
the rain came down hard on the hills.
the rain stopped just before the match.
the rain made the road very muddy.
the rain was heavy and the streets were full of water.
the rain was light in the morning.
the rain was cold but the tea was hot.
heavy rain in chattogram makes the roads slow.
heavy rain fell on the market this evening.
in the monsoon the rain does not stop for days.
in the monsoon the hills turn very green.
in the monsoon the river rises fast.
in chattogram the rain can come without warning.
in chattogram the tea stalls open early.
in chattogram the hills meet the sea.
in chattogram people love fish and rice.
in the evening the tea stall is very busy.
in the evening we play cricket in the field.
in the evening my father reads the newspaper.
in the morning my mother makes tea for everyone.
in the morning the market is full of fresh fish.
in the morning the rickshaw pullers wait near the station.
the tea stall near the station opens at six.
the tea stall near our school sells hot singara.
the tea stall was full of people after the rain stopped.
the tea stall owner knows every customer by name.
the tea stall has a small radio for the cricket.
the tea was sweet and strong.
the tea was hot and the biscuits were fresh.
the tea at the stall costs ten taka.
the tea at the station is the best tea in town.
the tea seller pours the tea from very high.
a cup of hot tea is the best thing on a rainy day.
a cup of milk tea costs ten taka.
a cup of red tea with lemon is good for a cold.
my uncle drinks tea at the stall every morning.
my uncle runs a small tea stall near the river.
my uncle loves cricket more than anything.
my uncle drives a rickshaw in the old town.
my uncle says the rain will stop soon.
my father drinks tea before work.
my father takes the bus to work.
my father buys fish at the market on friday.
my mother cooks khichuri when it rains.
my mother cooks rice and fish for lunch.
my mother says the rickshaw is safer than the bus.
my sister goes to school by rickshaw.
my sister loves mangoes in the summer.
my sister reads books by the window when it rains.
my brother plays cricket every afternoon.
my brother hit a six in the last over.
my brother wants to be a cricket player.
my friend and i drink tea after class.
my friend lives near the river.
my grandmother tells stories when the power goes out.
we drink tea at the stall after school.
we play cricket in the field behind the school.
we play cricket on the street when it is dry.
we watched the cricket match at the tea stall.
we took a rickshaw to the station.
we took a boat across the river.
we ate khichuri and egg on a rainy day.
we waited for the rain to stop.
we went to the hills on friday.
we went to the sea beach in the evening.
the rickshaw puller covers his seat with plastic.
the rickshaw puller waits under the tree when it rains.
the rickshaw puller drinks tea at the corner stall.
the rickshaw is slow but it is cheap.
the rickshaw got stuck in the water.
the rickshaw took us to the market.
the rickshaw ride to school takes ten minutes.
the rickshaw bell rings all day in the old town.
a rickshaw is the best way to cross the old town.
the bus to dhaka leaves at night.
the bus was late because the rain was heavy.
the bus was full of students.
the bus stopped near the tea stall.
the train to dhaka was full.
the train left the station on time.
the boat carries fish from the sea.
the boat moved slowly on the river.
the boats come back to the river at dawn.
the fishermen go out to sea before the sun rises.
the fishermen bring fresh fish to the market.
the river is wide near the port.
the river is full of boats in the morning.
the river rises after heavy rain.
the karnaphuli river flows past the city.
the port of chattogram is very busy.
the ships wait outside the port.
the market sells fish and vegetables.
the market is crowded on friday.
the market smells of fresh fish and spices.
the hills are green after the rain and the air is cool.
the hills are full of tea gardens.
the hills look beautiful in the morning.
the sea is rough in the monsoon.
the sea beach is crowded in the evening.
the cricket match started after the rain stopped.
the cricket match was very close.
the cricket match ended in the last over.
the cricket ball went over the wall.
the cricket ball hit the tea stall roof.
the cricket team practised in the rain all morning.
the crowd cheered when the ball went for six.
the crowd at the stadium was very loud.
bangladesh won the match in the last over.
bangladesh played well even in the rain and won.
bangladesh needs six runs to win.
the captain hit the ball for six.
the bowler took two wickets in one over.
the field was wet after the rain so we played on the road.
the field behind the school is perfect for cricket.
the children play cricket in the lane.
the children run home when the rain starts.
the children love to play in the rain with paper boats.
the students wait for the bus near the tea stall.
the students drink tea after the exam.
the teacher asked us about the monsoon.
the teacher came late because the rain flooded the road.
the school was closed because of the flood.
the school is near the river.
the roads were full of water after the rain last night.
the roads are busy in the morning.
the streets were quiet after the rain stopped.
the city looks fresh after the rain in the morning.
the old town is busy in the evening.
the station is crowded when the train comes.
the power went out during the storm.
the storm came from the sea.
the wind was strong and the rain was heavy.
the clouds came over the hills.
the sky turned dark and the rain started.
the sun came out after the rain and we went outside.
the weather is hot and humid in summer.
summer is the season of mangoes.
mangoes are sweet in the summer.
mangoes and jackfruit are sold in the market.
the mango tree near our house is very old.
the jackfruit is big and sweet.
the singara at the stall is hot and spicy.
the biscuits at the tea stall are fresh.
the khichuri was hot and tasty.
the fish curry was spicy and good.
rice and fish are the best lunch.
hot tea and singara are perfect for a rainy day.
tea and rain are best friends in chattogram.
people sit at the tea stall and talk about cricket.
people sit at the tea stall and talk about the rain and the price of fish.
people walk slowly in the rain with big umbrellas.
people carry umbrellas in the monsoon.
an umbrella is useful in the monsoon.
my umbrella broke in the strong wind.
everyone talks about cricket at the tea stall.
everyone loves the tea at the corner stall.
the old man at the tea stall tells funny stories.
the old man reads the newspaper every morning.
the newspaper says more rain is coming.
the radio says bangladesh is winning.
more rain is coming this week.
it rained all night in chattogram.
it rained so much that the roads flooded.
it is raining again in chattogram.
it is time for tea.
it is too wet to play cricket.
it was a cold and rainy morning.
it was a hot day in the market.
the day was long and the rain did not stop.
the night was quiet after the storm.
the rain and the tea made everyone happy.
after the rain we played cricket in the mud.
after the rain the air smells fresh.
after the rain the frogs sing all night.
after school we drink tea and talk.
after school we play cricket until dark.
after the match we drank tea at the stall.
before the rain the sky turns grey.
before the match we drank tea for luck.
when it rains the tea stall gets busy.
when it rains the rickshaw fare goes up.
when it rains we stay inside and eat khichuri.
when the rain stops we go out to play.
when the power goes out we light a candle.
on rainy days the rickshaw fare is higher.
on friday the market is full of people.
on friday we play cricket all afternoon.
on the bus we talk about cricket.
on the hills the air is cool.
everyone says the tea here is the best.
nobody wants to walk when the rain is heavy.
nothing is better than tea on a rainy evening.
the tea stall owner opens the shop before the sun rises.
the tea stall owner boils milk in a big pot.
the tea stall sells bread and bananas too.
the tea stall near the hospital never closes.
my aunt makes the best pitha in winter.
my aunt lives in a small house near the hills.
my cousin drives a cng in the city.
my cousin and i watched the match on a small phone.
my grandfather drinks tea without sugar.
my grandfather remembers the big storm of his childhood.
my mother buys vegetables from the market every morning.
my mother says hot tea is good for a cold.
my father fixes the roof before the monsoon.
my father and my uncle talk about cricket for hours.
my brother lost his umbrella on the bus.
my brother and i fly kites on the roof in winter.
my sister draws boats and hills in her notebook.
we buy hot jilapi from the shop near the mosque.
we sit by the river and watch the boats.
we walked home in the rain and laughed.
we waited at the bus stop for an hour.
we cheered for bangladesh at the tea stall.
the rickshaw puller knows every lane in the old town.
the rickshaw puller sings while he rides.
the rickshaw puller asks for more money when it rains.
the rickshaw has a colourful hood and a loud bell.
the boat was full of mangoes and jackfruit.
the boat man sings old songs on the river.
the children make paper boats when it rains.
the children fly kites on the roof.
the children buy ice cream after school.
the cricket match was shown on the big screen.
the cricket ball was lost in the pond.
the fans painted their faces red and green.
the stadium was full for the big match.
bangladesh won the toss and chose to bat.
bangladesh scored three hundred runs.
the market sells hot jilapi in the evening.
the station has a small tea stall on every platform.
the hills near the city have many tea gardens.
the sea looks grey before a storm.
the flood water reached the main road.
the farmers are happy when the rain comes on time.
the rice fields turn green in the monsoon.
the road to the port is always busy.
the rain is good for the rice fields.
the rain is heavy in june and july.
the rain makes the tea taste better.
the rain kept us inside all day.
my uncle says tea tastes better when it rains.
my uncle drinks tea and watches the rain fall on the river.
`;
  const START = "<s>";
  function tokenize(text) {
    return text.toLowerCase().replace(/([.!?])/g, " $1 ").replace(/[^a-z0-9.!?'\s]/g, " ").split(/\s+/).filter(Boolean);
  }
  function train(corpus) {
    const tri = new Map(), bi = new Map(), uni = new Map();
    let N = 0;
    const sentences = corpus.trim().split("\n").map((s) => s.trim()).filter(Boolean);
    const add = (m, k, w) => { let e = m.get(k); if (!e) { e = new Map(); m.set(k, e); } e.set(w, (e.get(w) || 0) + 1); };
    sentences.forEach((s) => {
      const t = [START, START].concat(tokenize(s));
      for (let i = 2; i < t.length; i++) {
        add(tri, t[i - 2] + " " + t[i - 1], t[i]);
        add(bi, t[i - 1], t[i]);
        uni.set(t[i], (uni.get(t[i]) || 0) + 1); N++;
      }
    });
    const vocab = Array.from(uni.keys()).sort();
    return { tri, bi, uni, N, vocab, sentences: new Set(sentences.map((s) => tokenize(s).join(" "))) };
  }
  const sum = (m) => { let s = 0; m.forEach((v) => { s += v; }); return s; };
  /** Interpolated trigram → bigram → unigram probabilities over the whole vocabulary. */
  function nextProbs(M, ctx) {
    const a = ctx.length > 1 ? ctx[ctx.length - 2] : START, b = ctx.length ? ctx[ctx.length - 1] : START;
    const T3 = M.tri.get(a + " " + b), T2 = M.bi.get(b);
    let l3 = T3 ? 0.7 : 0, l2 = T2 ? (T3 ? 0.28 : 0.95) : 0, l1 = 1 - l3 - l2;
    const s3 = T3 ? sum(T3) : 1, s2 = T2 ? sum(T2) : 1;
    return M.vocab.map((w) => {
      const p = l3 * ((T3 && T3.get(w)) || 0) / s3 + l2 * ((T2 && T2.get(w)) || 0) / s2 + l1 * (M.uni.get(w) || 0) / M.N;
      return { w, p, logit: Math.log(p) };
    }).sort((x, y) => y.p - x.p);
  }
  /** Temperature, then top-k, then top-p (nucleus). Returns every candidate with its final probability (0 if filtered out). */
  function reshape(list, T, k, topP) {
    const t = Math.max(0.05, T);
    const mx = list[0].logit / t;
    const e = list.map((x) => Math.exp(x.logit / t - mx));
    const z = e.reduce((s, v) => s + v, 0);
    const out = list.map((x, i) => ({ w: x.w, p0: x.p, logit: x.logit, pT: e[i] / z, keep: true }));
    out.sort((x, y) => y.pT - x.pT);
    out.forEach((x, i) => { if (i >= k) x.keep = false; });
    let cum = 0;
    out.forEach((x) => { if (!x.keep) return; if (cum >= topP) x.keep = false; cum += x.pT; });
    const kz = out.reduce((s, x) => s + (x.keep ? x.pT : 0), 0);
    out.forEach((x) => { x.p = x.keep ? x.pT / kz : 0; });
    return out;
  }
  function pick(dist, rand, greedy) {
    if (greedy) return dist[0];
    let r = rand() * 1, acc = 0;
    for (const x of dist) { if (!x.keep) continue; acc += x.p; if (r < acc) return x; }
    return dist.find((x) => x.keep);
  }
  /* PURE-END */

  const L = window.LearnAI;
  if (!L) return;
  const get = (id) => document.getElementById(id);
  const set = (id, s) => { const el = get(id); if (el) el.textContent = s; };
  const M = train(CORPUS);
  const pct = (v) => (v >= 0.995 ? "100%" : v >= 0.1 ? (v * 100).toFixed(0) + "%" : v >= 0.001 ? (v * 100).toFixed(1) + "%" : "<0.1%");

  /* ===================== Viz 1: next-token sampler ===================== */
  const ui = {
    prompt: get("gen-prompt"), own: get("gen-own"), temp: get("gen-temp"), k: get("gen-k"), p: get("gen-p"), mode: get("gen-mode"),
    one: get("gen-one"), sent: get("gen-sent"), reset: get("gen-reset"), cmp: get("gen-cmp"), chips: get("gen-chips"), list: get("gen-list"),
    canvas: get("gen-canvas"), chal: get("ch-gen"),
  };
  const G = { seq: [], promptLen: 0, picks: [], dist: null, lastPick: null, history: [], same: false, surprise: false, rand: Math.random, done: false };
  // causal-mask view state (declared early: the sampler refreshes it)
  const mk = { canvas: get("mask-canvas"), chal: get("ch-mask") };
  const Mk = { row: -1, col: -1, sawFull: false, sawBlocked: false };
  let geom = null, maskView = null;
  const MASK_EXAMPLE = ["my", "uncle", "drinks", "tea", "at", "the", "stall", "."];
  const maskOwn = () => G.seq.length >= 5;
  const maskTokens = () => (maskOwn() ? G.seq.slice(-8) : MASK_EXAMPLE);
  if (ui.canvas && ui.chips && ui.temp && ui.k && ui.p) {
    const settings = () => ({ T: +ui.temp.value, k: +ui.k.value >= 50 ? Infinity : +ui.k.value, topP: +ui.p.value, greedy: ui.mode && ui.mode.value === "greedy" });
    function promptWords() {
      const v = ui.prompt ? ui.prompt.value : "the rain";
      const txt = v === "custom" ? (ui.own ? ui.own.value : "") : v;
      return tokenize(txt).filter((w) => w !== ".").slice(0, 8);
    }
    function resetSeq() { G.seq = promptWords(); G.promptLen = G.seq.length; G.picks = []; G.lastPick = null; G.done = false; refresh(); }
    function distNow() { const s = settings(); return reshape(nextProbs(M, G.seq), s.T, s.k, s.topP); }
    function step() {
      if (G.done || G.seq.length >= G.promptLen + 24) { G.done = true; return null; }
      const s = settings(), d = distNow(), x = pick(d, G.rand, s.greedy);
      G.seq.push(x.w); G.picks.push({ w: x.w, p0: x.p0, p: x.p }); G.lastPick = x;
      if (x.w === ".") G.done = true;
      return x;
    }
    function sentence() {
      if (G.done) resetSeq();
      while (!G.done && G.seq.length < G.promptLen + 24) step();
      G.done = true;
      const text = G.seq.join(" ").replace(/ \./g, ".");
      const minP = Math.min(...G.picks.map((x) => x.p0));
      G.history.unshift({ text, key: (ui.prompt ? ui.prompt.value : "") + "|" + text, minP, greedy: settings().greedy });
      if (G.history.length > 6) G.history.pop();
      if (G.history.length >= 3 && G.history.slice(0, 3).every((h) => h.key === G.history[0].key)) G.same = true;
      if (G.picks.length && minP < 0.03) G.surprise = true;
    }
    const view = L.canvas(ui.canvas, (ctx, w, h, c) => {
      const d = G.dist; if (!d) return;
      const show = d.slice(0, 10), rows = show.length;
      const top = 30, rowH = Math.min(26, (h - top - 26) / rows);
      const labW = 96, pctW = 58, barX = labW + 8, barW = Math.max(40, w - barX - pctW - 70);
      ctx.font = `600 11px ${c.font}`; ctx.fillStyle = c.muted; ctx.textAlign = "left"; ctx.textBaseline = "middle";
      ctx.fillText("next token", 8, 12); ctx.textAlign = "right"; ctx.fillText("probability after temperature · top-k · top-p", w - 8, 12);
      show.forEach((x, i) => {
        const y = top + i * rowH, cy = y + rowH / 2;
        const isPick = G.lastPick && G.lastPick.w === x.w && G.lastPickFresh;
        ctx.fillStyle = x.keep ? c.ink : c.muted; ctx.font = `${isPick ? 800 : 600} 13px ${c.font}`; ctx.textAlign = "right";
        ctx.fillText(x.w === "." ? "“.” (end)" : x.w, labW, cy);
        ctx.fillStyle = c.surface2; ctx.fillRect(barX, y + 3, barW, rowH - 6);
        const val = x.keep ? x.p : x.pT;
        ctx.fillStyle = x.keep ? (isPick ? c.c5 : c.accent) : c.line;
        ctx.fillRect(barX, y + 3, Math.max(1, barW * val), rowH - 6);
        if (!x.keep) { ctx.strokeStyle = c.muted; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(barX, cy); ctx.lineTo(barX + Math.max(6, barW * val), cy); ctx.stroke(); }
        ctx.fillStyle = x.keep ? c.ink : c.muted; ctx.font = `600 12px ${c.mono}`; ctx.textAlign = "left";
        ctx.fillText(x.keep ? pct(x.p) : "cut", barX + barW + 6, cy);
        ctx.fillStyle = c.muted; ctx.font = `11px ${c.mono}`;
        ctx.fillText(`logit ${x.logit.toFixed(1).replace("-", "−")}`, barX + barW + 6 + pctW - 14, cy);
      });
      const rest = d.slice(10), keptRest = rest.filter((x) => x.keep), restP = keptRest.reduce((s, x) => s + x.p, 0);
      ctx.fillStyle = c.muted; ctx.font = `11px ${c.font}`; ctx.textAlign = "left";
      ctx.fillText(`+ ${rest.length} more tokens: ${keptRest.length} still allowed, sharing ${pct(restP)}`, 8, h - 10);
    });
    function paintChips() {
      ui.chips.replaceChildren(...G.seq.map((wd, i) => {
        const s = document.createElement("span");
        const gen = i >= G.promptLen, pk = gen ? G.picks[i - G.promptLen] : null;
        s.className = "gtok" + (gen ? " gen" : "") + (i === G.seq.length - 1 && gen ? " last" : "") + (pk && pk.p0 < 0.03 ? " rare" : "");
        s.textContent = wd;
        if (pk) s.title = `chosen with probability ${pct(pk.p)} (it had ${pct(pk.p0)} before reshaping)`;
        return s;
      }));
      if (!G.done) { const n = document.createElement("span"); n.className = "gtok next"; n.textContent = "?"; ui.chips.append(n); }
    }
    function paintList() {
      if (!ui.list) return;
      ui.list.replaceChildren(...G.history.map((h) => {
        const li = document.createElement("li");
        li.innerHTML = `<span class="tag">${h.greedy ? "greedy" : "sampled"}</span> `;
        li.append(h.text);
        if (h.minP < 0.03) { const r = document.createElement("span"); r.className = "tag rare"; r.textContent = `surprise: a ${pct(h.minP)} pick`; li.append(" ", r); }
        return li;
      }));
    }
    function refresh() {
      G.dist = G.done ? null : distNow();
      const s = settings();
      const kept = G.dist ? G.dist.filter((x) => x.keep).length : 0;
      set("gen-kept", G.dist ? `${kept} of ${M.vocab.length}` : "–");
      set("gen-top", G.dist ? `${G.dist[0].w === "." ? "." : G.dist[0].w} (${pct(G.dist[0].p)})` : "sentence finished");
      set("gen-last", G.lastPick ? `${G.lastPick.w} (${pct(G.lastPick.p)})` : "–");
      set("gen-ctx", G.seq.length ? `“${G.seq.slice(-2).join(" ")}”` : "start of sentence");
      set("gen-same", G.same ? "✓" : "not yet"); set("gen-surp", G.surprise ? "✓" : "not yet");
      const a = get("gen-same-stat"), b = get("gen-surp-stat");
      if (a) a.classList.toggle("good", G.same); if (b) b.classList.toggle("good", G.surprise);
      set("gen-dec", s.greedy ? "greedy (always the top token)" : "sampling");
      if (G.same && G.surprise) L.challenge(ui.chal, true);
      paintChips(); paintList();
      if (G.dist) view.redraw(); else view.paintNow();
      maskRefresh();
    }
    G.lastPickFresh = false;
    if (ui.one) ui.one.addEventListener("click", () => { if (G.done) resetSeq(); step(); G.lastPickFresh = true; refresh(); G.lastPickFresh = false; });
    if (ui.sent) ui.sent.addEventListener("click", () => { sentence(); refresh(); });
    if (ui.reset) ui.reset.addEventListener("click", resetSeq);
    if (ui.prompt) ui.prompt.addEventListener("change", () => { if (ui.own) ui.own.hidden = ui.prompt.value !== "custom"; resetSeq(); });
    if (ui.own) ui.own.addEventListener("input", resetSeq);
    [ui.temp, ui.k, ui.p].forEach((el) => el.addEventListener("input", refresh));
    if (ui.mode) ui.mode.addEventListener("change", refresh);
    if (ui.cmp) ui.cmp.addEventListener("click", () => {
      const out = get("gen-cmp-out"); if (!out) return;
      const run = (greedy) => {
        const s = settings(); let seq = promptWords();
        const p0 = seq.length;
        while (seq.length < p0 + 24) { const x = pick(reshape(nextProbs(M, seq), s.T, s.k, s.topP), Math.random, greedy); seq.push(x.w); if (x.w === ".") break; }
        return seq.join(" ").replace(/ \./g, ".");
      };
      const rows = [true, true, true, false, false, false].map((g) => `<tr><td><span class="tag">${g ? "greedy" : "sampled"}</span></td><td>${run(g)}</td></tr>`);
      out.innerHTML = `<table><tbody>${rows.join("")}</tbody></table>`;
    });
    if (ui.own) ui.own.hidden = !ui.prompt || ui.prompt.value !== "custom";
    resetSeq();
  }

  /* ===================== Viz 2: causal mask ===================== */
  function maskRefresh() { if (maskView) { readMask(); maskView.redraw(); } }
  function readMask() {
    const t = maskTokens(), n = t.length;
    if (Mk.row >= n) Mk.row = n - 1;
    if (Mk.row < 0) { set("mask-row", "tap a row"); set("mask-sees", "–"); set("mask-hidden", "–"); return; }
    set("mask-row", `${Mk.row + 1}: “${t[Mk.row]}” (predicting what comes after it)`);
    set("mask-sees", t.slice(0, Mk.row + 1).join(" "));
    set("mask-hidden", Mk.row + 1 < n ? t.slice(Mk.row + 1).join(" ") : "nothing: it sees the whole text");
  }
  if (mk.canvas) {
    maskView = L.canvas(mk.canvas, (ctx, w, h, c) => {
      const t = maskTokens(), n = t.length;
      ctx.font = `600 12px ${c.font}`;
      const labW = Math.min(110, Math.max(...t.map((s) => ctx.measureText(s).width)) + 18);
      const cell = Math.min(52, (w - labW - 16) / n, (h - 86) / n), size = cell * n;
      const ox = labW + Math.max(0, (w - labW - size) / 2 - 30), oy = 54;
      geom = { ox, oy, cell, n };
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        const allowed = j <= i, x = ox + j * cell, y = oy + i * cell;
        const inRow = i === Mk.row;
        ctx.fillStyle = allowed ? (inRow ? c.accent : fadeHex(c.accent, 0.35)) : c.surface2;
        ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);
        if (i === Mk.row && j === Mk.col) { ctx.strokeStyle = allowed ? c.good : c.bad; ctx.lineWidth = 3; ctx.strokeRect(x + 2, y + 2, cell - 4, cell - 4); }
        if (cell > 26) {
          ctx.fillStyle = allowed ? (inRow ? c.surface : c.ink) : c.muted;
          ctx.font = `600 ${Math.min(12, cell * 0.3)}px ${c.mono}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
          ctx.fillText(allowed ? "✓" : "−∞", x + cell / 2, y + cell / 2);
        }
      }
      ctx.font = `600 12px ${c.font}`;
      t.forEach((s, i) => {
        ctx.fillStyle = i === Mk.row ? c.accent : c.ink2; ctx.textAlign = "right"; ctx.textBaseline = "middle";
        ctx.fillText(s, ox - 6, oy + (i + 0.5) * cell);
        ctx.save(); ctx.translate(ox + (i + 0.5) * cell, oy - 6); ctx.rotate(-Math.PI / 4);
        ctx.textAlign = "left"; ctx.fillStyle = c.ink2; ctx.fillText(s, 0, 0); ctx.restore();
      });
      ctx.fillStyle = c.muted; ctx.font = `11px ${c.font}`; ctx.textAlign = "left"; ctx.textBaseline = "top";
      ctx.fillText("row = position doing the looking · column = token it wants to see", 8, 4);
      ctx.fillStyle = c.ink2; ctx.textAlign = "right";
      ctx.fillText(maskOwn() ? "your text (last 8 tokens)" : "example sentence (write 5+ tokens above to use yours)", w - 8, h - 16);
    });
    L.pointer(mk.canvas, {
      down(p) {
        if (!geom) return;
        const i = Math.floor((p.y - geom.oy) / geom.cell), j = Math.floor((p.x - geom.ox) / geom.cell);
        if (i < 0 || i >= geom.n) return;
        Mk.row = i; Mk.col = j >= 0 && j < geom.n ? j : -1;
        if (i === geom.n - 1) Mk.sawFull = true;
        if (Mk.col > i) Mk.sawBlocked = true;
        const msg = get("mask-msg");
        const t = maskTokens();
        if (msg) msg.textContent = Mk.col < 0 ? "" : Mk.col > i ? `🚫 Blocked: “${t[Mk.col]}” comes after “${t[i]}”, so its score is set to −∞ and softmax gives it 0%.` : `✓ Allowed: “${t[i]}” may look at “${t[Mk.col]}”.`;
        if (Mk.sawFull && Mk.sawBlocked) L.challenge(mk.chal, true);
        readMask(); maskView.redraw();
      },
    });
    readMask();
  }
  function fadeHex(col, a) {
    const m = /^#([0-9a-f]{6})$/i.exec((col || "").trim());
    if (!m) return col;
    const n = parseInt(m[1], 16);
    return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
  }
})();
