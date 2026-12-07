"use strict";
// The table, laid out and animated like the desktop game (GUI/gui). Every card the player can see is one element that
// lasts as long as the card can be seen, so it really moves from place to place. `show(m)` plays the events of one
// update in order, then settles everything where the new board says it belongs. `ui()` redraws what can be clicked.
const Table = (() => {
  const BASE = 120, RATIO = 1.4, PILES = ["deck", "discard", "archive", "purged"], TOK_UP = 44;
  const PILE_NAME = { deck: "Deck", discard: "Discard", archive: "Archive", purged: "Purged" };
  const GEM = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 1 18 8 10 19 2 8Z" fill="#f2a93b"/><path d="M10 1 13 8 10 19 7 8Z" fill="#ffd27a"/></svg>';
  const KEY = '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="7.5" cy="12" r="5" fill="none" stroke="currentColor" stroke-width="3.2"/><path d="M12 12h10M18 12v5M21.500 12v4" fill="none" stroke="currentColor" stroke-width="3"/></svg>';
  const LOCK = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 7V5a4 4 0 0 1 8 0v2" fill="none" stroke="#e8c15a" stroke-width="2"/><rect x="2.500" y="7" width="11" height="8" rx="2" fill="#e8c15a"/></svg>';
  const cap = (s) => s[0].toUpperCase() + s.slice(1);

  let G, stage, layer, fx, ctx, refs = {}, stageFor = null, busy = false, again = false, skipping = false, rush = 1;
  let toks = new Map(), L = new Map(), shown = null, nextBack = 0;

  // ---------------------------------------------------------------- settings
  const saved = (k, d) => { try { const v = localStorage.getItem(k); return v === null ? d : v; } catch (e) { return d; } };
  const save = (k, v) => { try { localStorage.setItem(k, v); } catch (e) { /* private window */ } };
  let speed = Number(saved("kf-speed", matchMedia("(prefers-reduced-motion:reduce)").matches ? "0" : "1")), muted = saved("kf-muted", "0") === "1";
  const SPEEDS = [1, 2, 0, 0.5], speedName = () => (speed === 0 ? "No motion" : `Speed ${speed}×`);
  const audio = {};
  function sound(name) {
    if (muted || skipping || document.hidden) return;
    const a = (audio[name] = audio[name] || new Audio(`/sounds/${name}.wav`)).cloneNode();
    a.volume = 0.35; a.play().catch(() => {});
  }

  // ---------------------------------------------------------------- time
  const sleeps = new Set(), anims = new Set();
  const dur = (ms) => (skipping || document.hidden || speed === 0 ? 0 : ms / speed / rush);
  function wait(ms) {
    ms = dur(ms);
    if (ms <= 0) return Promise.resolve();
    return new Promise((r) => { const f = () => { clearTimeout(t); sleeps.delete(f); r(); }, t = setTimeout(f, ms); sleeps.add(f); });
  }
  function anim(e, frames, ms, opts = {}) {
    const d = dur(ms), delay = dur(opts.delay || 0);
    if (d <= 0) return Promise.resolve();
    const a = e.animate(frames, { duration: d, delay, easing: opts.ease || "cubic-bezier(.22,.8,.3,1)", fill: "backwards" });
    anims.add(a);
    return new Promise((r) => {
      const end = () => { clearTimeout(t); anims.delete(a); r(); }, t = setTimeout(end, d + delay + 120);
      a.finished.then(end, end);
    });
  }
  function skip() { if (!busy) return; skipping = true; [...sleeps].forEach((f) => f()); [...anims].forEach((a) => a.finish()); }

  // ---------------------------------------------------------------- where things are (stage units; cards by their centre)
  function geometry() {
    const g = baseGeometry();
    if (!game || !game.guided) return g;
    if (!g.tall) { g.coach = g.peek; delete g.peek; return g; } // the guide takes the card preview's place
    const dy = 250, down = (r) => { r[1] += dy; }; // a phone: the guide goes on top, everything else moves down
    for (const side of ["opp", "me"]) { down(g.lanes[side].cr); down(g.lanes[side].art); down(g.hud[side]); down(g.hand[side]); Object.values(g.piles[side]).forEach((p) => { p.y += dy; }); }
    [g.prompt, g.bar, g.menu].forEach(down);
    g.H += dy; g.coach = [8, 8, g.W - 16, dy - 16];
    return g;
  }
  function baseGeometry() {
    const iw = innerWidth, ih = innerHeight;
    if (iw < 900 && ih > iw) {
      const W = 760, k = iw / W, H = Math.max(1400, ih / k), x = 8, w = W - 16, free = H - 1400;
      const ys = { ohud: 124, oart: 198, ocr: 326, prompt: 546, mcr: 626, mart: 846, mhud: 974, hand: 1048, bar: 1256 + free / 2, piles: 1310 + free };
      const row = (y) => Object.fromEntries(PILES.map((p, i) => [p, { x: 52 + i * 88, y: y + 18 + 35, w: 50 }]));
      return { W, H, k, ox: 0, oy: 0, tall: true, cw: 144, aw: 80, hw: 136,
        lanes: { opp: { cr: [x, ys.ocr, w, 212], art: [x, ys.oart, w, 120] }, me: { cr: [x, ys.mcr, w, 212], art: [x, ys.mart, w, 120] } },
        hud: { opp: [x, ys.ohud, w, 68], me: [x, ys.mhud, w, 68] }, prompt: [x, ys.prompt, w, 72], bar: [x, ys.bar, w, 46],
        hand: { opp: [370, 10, 380, 100], me: [x, ys.hand, w, 204 + free / 2] }, piles: { opp: row(8), me: row(ys.piles - 10) }, menu: [370, ys.piles, 382, 80] };
    }
    const k = Math.min(iw / 1600, ih / 900), W = Math.max(1600, Math.min(2000, iw / k)), H = 900, x = 160, w = W - 470, cr = Math.round((w - 12) * 0.642);
    const lanes = (y) => ({ cr: [x, y, cr, 184], art: [x + cr + 12, y, w - cr - 12, 184] });
    const col = (top) => Object.fromEntries(PILES.map((p, i) => [p, { x: 80, y: top ? 20 + 35 + i * 89 : 894 - 35 - i * 89, w: 50 }]));
    return { W, H, k, ox: (iw - W * k) / 2, oy: (ih - H * k) / 2, tall: false, cw: 120, aw: 120, hw: 130,
      lanes: { opp: lanes(156), me: lanes(392) }, hud: { opp: [x, 108, w, 40], me: [x, 584, w, 40] }, prompt: [x, 346, w, 40], bar: [x, 857, w, 38],
      hand: { opp: [x, 6, w, 94], me: [x, 632, w, 220] }, piles: { opp: col(true), me: col(false) }, menu: [W - 300, 852, 292, 42],
      peek: [W - 300, 8, 292, 440], log: [W - 300, 456, 292, 388] };
  }
  const box = ([x, y, w, h]) => `left:${x}px;top:${y}px;width:${w}px;height:${h}px`;
  const mid = ([x, y, w, h]) => ({ x: x + w / 2, y: y + h / 2 });
  const heart = () => ({ x: G.prompt[0] + G.prompt[2] / 2, y: G.prompt[1] + G.prompt[3] / 2 }); // the middle of the table
  function row(n, [x, , w], cw, gap = 12) {
    const step = n > 1 ? Math.min(cw + gap, (w - cw - 16) / (n - 1)) : 0, x0 = x + w / 2 - (step * (n - 1)) / 2;
    return Array.from({ length: n }, (_, i) => x0 + i * step);
  }
  function layout(b, d) {
    const out = new Map();
    for (const side of ["opp", "me"]) {
      const p = b.players[side];
      for (const [kind, list, cw] of [["cr", p.creatures, G.cw], ["art", p.artifacts, G.aw]]) {
        const r = G.lanes[side][kind], xs = row(list.length, r, cw);
        list.forEach((c, i) => {
          const at = { x: xs[i], y: r[1] + r[3] / 2, w: cw, z: 10 + i * 4, card: c, where: "play" };
          out.set(c.iid, at);
          (c.upgrades || []).forEach((u, j) => {
            const card = b.upgrades[u], uw = Math.round((TOK_UP * cw) / 120);
            if (card) out.set(u, { x: at.x + cw / 2 - uw / 2 - 2, y: at.y - (cw * RATIO) / 2 + (uw * RATIO) / 2 + 2 + j * 26, w: uw, z: at.z + 1 + (j % 3), card, where: "upgrade" });
          });
        });
      }
    }
    const h = b.players.me.hand, r = G.hand.me, c = mid(r);
    if (d && d.kind === "MULLIGAN") {
      const xs = row(h.length, [G.prompt[0], 0, G.prompt[2], 0], G.tall ? 120 : 156, 8);
      h.forEach((card, i) => out.set(card.iid, { x: xs[i], y: heart().y, w: G.tall ? 120 : 152, z: 80 + i, card, where: "hand" }));
    } else {
      const step = h.length > 1 ? Math.min(G.hw * 0.72, (Math.min(900, r[2] - 20) - G.hw) / (h.length - 1)) : 0;
      h.forEach((card, i) => {
        const off = i - (h.length - 1) / 2, tilt = Math.max(-5, Math.min(5, off * 2));
        out.set(card.iid, { x: c.x + off * step, y: c.y + 4 + Math.min(8, Math.abs(off) * 2), w: G.hw, r: tilt, z: 40 + i, card, where: "hand" });
      });
    }
    const o = b.players.opp, backs = o.hand ? [] : [...toks.values()].filter((t) => t.back), n = o.hand ? o.hand.length : o.hand_count, ro = G.hand.opp;
    const xs = row(n, ro, 64, 6);
    for (let i = 0; i < n; i++) {
      const card = o.hand && o.hand[i], key = card ? card.iid : backs[i] ? backs[i].key : "b" + nextBack++;
      out.set(key, { x: xs[i], y: ro[1] + ro[3] / 2, w: 64, z: 5 + i, card, down: !card, where: "opphand" });
    }
    return out;
  }

  // ---------------------------------------------------------------- cards on the table
  const tf = (p) => `translate(${p.x - BASE / 2}px,${p.y - (BASE * RATIO) / 2}px) rotate(${p.r || 0}deg) scale(${p.w / BASE})`;
  function make(key, pos) {
    const img = el("img", { alt: "", draggable: "false" }), badges = el("div", { class: "badges" });
    const inner = el("div", { class: "in" }, el("div", { class: "face" }, img, badges), el("div", { class: "bk" })), lift = el("div", { class: "lift" }, inner);
    const t = { key, img, badges, inner, lift, pos: null, card: null, back: typeof key === "string" };
    t.e = el("button", { class: "tok", onclick: (ev) => { if (t.card) clickCard(t.card, ev); }, oncontextmenu: (ev) => { ev.preventDefault(); if (t.card) zoom(t.card.name, why(t.card)); },
      onmouseenter: () => t.card && peek(t.card.name, why(t.card)), onfocus: () => t.card && peek(t.card.name, why(t.card)) }, lift);
    toks.set(key, t); layer.append(t.e);
    put(t, pos); face(t, pos.card || null, pos.down !== false && !pos.card);
    return t;
  }
  function put(t, pos) { t.pos = { ...pos }; t.e.style.transform = tf(pos); t.e.style.zIndex = pos.z || 1; t.e.dataset.where = pos.where || ""; }
  async function move(t, pos, ms, opts = {}) {
    const from = anims.size && t.moving ? getComputedStyle(t.e).transform : tf(t.pos);
    put(t, { z: t.pos.z, where: t.pos.where, ...pos });
    if (opts.z) t.e.style.zIndex = opts.z;
    t.moving = (t.moving || 0) + 1;
    await anim(t.e, [{ transform: from }, { transform: tf(pos) }], ms, opts);
    t.moving--;
    if (opts.z && !t.moving) t.e.style.zIndex = t.pos.z || 1;
  }
  function drop(t) { t.e.remove(); if (toks.get(t.key) === t) toks.delete(t.key); }
  function face(t, card, down) {
    if (card) {
      t.card = card;
      if (t.name !== card.name) { t.name = card.name; t.img.src = art(card.name); t.img.alt = ""; }
    }
    t.e.classList.toggle("down", Boolean(down));
    t.e.tabIndex = down ? -1 : 0;
    t.e.setAttribute("aria-hidden", down ? "true" : "false");
  }
  function dress(t, card) {
    face(t, card, false);
    const out = [], add = (cls, text, title) => out.push(el("span", { class: "b " + cls, title }, text)), f = card.flags || [];
    if (card.flags && card.type === "Creature") {
      add("pow" + (card.damage ? " hurt" : ""), String(Math.max(0, (card.power || 0) - (card.damage || 0))), "Power left");
      const line = [];
      if (card.damage) line.push(el("span", { class: "dmg" }, "-" + card.damage));
      if (card.armor) line.push(el("span", { class: "arm", title: "Armor left" }, `A ${Math.max(0, card.armor - (card.armor_used || 0))}/${card.armor}`));
      if (card.power_counters) line.push(el("span", { class: "cnt", title: "+1 power counters" }, "+" + card.power_counters));
      if (line.length) out.push(el("span", { class: "b line" }, line));
    }
    if (card.flags) {
      const ae = (card.aember_captured || 0) + (card.aember_stored || 0);
      if (ae) add("aem", String(ae), card.aember_stored ? "Æmber on this card" : "Captured Æmber");
      if (card.under_count) add("und", `${card.under_count} under`, "Cards under this one");
      const pills = [];
      for (const k of ["elusive", "skirmish", "taunt", "poison", "versatile", "shielded"]) if (f.includes(k)) pills.push(el("span", { class: "kw " + k }, cap(k)));
      if (card.hazardous) pills.push(el("span", { class: "kw haz" }, "Hazardous " + card.hazardous));
      if (card.assault) pills.push(el("span", { class: "kw haz" }, "Assault " + card.assault));
      const side = t.pos && t.pos.y > heart().y ? "me" : "opp";
      if (t.pos && t.pos.where === "play" && card.own && card.own !== side) pills.push(el("span", { class: "kw own" }, card.own === "me" ? "Yours" : "Theirs"));
      if (pills.length) out.push(el("span", { class: "kws" }, pills));
      const st = [], up = card.type === "Upgrade";
      if (f.includes("stunned")) st.push(el("span", { class: "st stun" }, "Stunned"));
      if (!up && f.includes("exhausted")) st.push(el("span", { class: "st" }, "Exhausted"));
      if (st.length) out.push(el("span", { class: "sts" }, st));
    }
    t.badges.replaceChildren(...out);
    t.e.classList.toggle("tired", card.type !== "Upgrade" && f.includes("exhausted"));
  }

  // ---------------------------------------------------------------- effects
  let parts = [], running = false;
  function tick(now) {
    const dt = Math.min(0.05, (now - tick.last) / 1000 || 0.016); tick.last = now;
    ctx.clearRect(0, 0, G.W, G.H);
    parts = parts.filter((p) => (p.t += dt) < p.life);
    for (const p of parts) {
      p.vy += p.g * dt; p.x += p.vx * dt; p.y += p.vy * dt;
      const a = 1 - p.t / p.life;
      ctx.globalAlpha = a; ctx.fillStyle = p.c;
      if (p.sq) { ctx.save(); ctx.translate(p.x, p.y); ctx.rotate(p.t * p.sq); ctx.fillRect(-p.s, -p.s / 2, p.s * 2, p.s); ctx.restore(); }
      else { ctx.beginPath(); ctx.arc(p.x, p.y, p.s * a, 0, 7); ctx.fill(); }
    }
    ctx.globalAlpha = 1;
    if (parts.length) requestAnimationFrame(tick); else { running = false; ctx.clearRect(0, 0, G.W, G.H); }
  }
  function burst(at, colors, n = 18, v = 150, o = {}) {
    if (dur(1) === 0) return;
    for (let i = 0; i < n; i++) {
      const a = Math.random() * 6.283, s = v * (0.35 + Math.random() * 0.65);
      parts.push({ x: at.x + (Math.random() - 0.5) * (o.spread || 10), y: at.y + (Math.random() - 0.5) * (o.spread || 10), vx: Math.cos(a) * s, vy: Math.sin(a) * s - (o.up || 0), g: o.g || 0, s: (o.size || 4) * (0.6 + Math.random()), life: (o.life || 0.7) * (0.6 + Math.random() * 0.6), t: 0, c: colors[i % colors.length], sq: o.sq ? 3 + Math.random() * 6 : 0 });
    }
    if (!running) { running = true; tick.last = performance.now(); requestAnimationFrame(tick); }
  }
  const SPARK = ["#f2a93b", "#ffd27a", "#fff3d0"], EMBER = ["#e5484d", "#f2a93b", "#7a1f22"], VIOLET = ["#8b5cf6", "#b79bff", "#5b34b8"];
  function confetti() {
    const was = skipping; skipping = false;
    for (let i = 0; i < 8; i++) setTimeout(() => stage.isConnected && burst({ x: G.W * Math.random(), y: 60 }, ["#f2a93b", "#e5484d", "#46c18f", "#2f9bd6", "#8b5cf6"], 26, 260, { g: 380, size: 5, life: 2.2, sq: true, spread: 160 }), i * 160);
    skipping = was;
  }
  function floater(at, text, cls = "") {
    if (dur(1) === 0) return;
    const e = el("div", { class: "floater " + cls, style: `left:${at.x}px;top:${at.y}px` }, text);
    stage.append(e);
    anim(e, [{ transform: "translate(-50%,-50%) scale(.7)", opacity: 0 }, { transform: "translate(-50%,-80%) scale(1.15)", opacity: 1, offset: 0.2 }, { transform: "translate(-50%,-190%) scale(1)", opacity: 0 }], 1150, { ease: "ease-out" }).then(() => e.remove());
  }
  async function gems(from, to, n) {
    if (dur(1) === 0) return;
    await Promise.all(Array.from({ length: Math.min(6, Math.max(1, n)) }, async (_, i) => {
      const e = el("div", { class: "gem fly", html: GEM }), bend = 40 + Math.random() * 40;
      stage.append(e);
      const p = (q, s) => `translate(${q.x - 12}px,${q.y - 12}px) scale(${s})`;
      await anim(e, [{ transform: p(from, 0.6) }, { transform: p({ x: (from.x + to.x) / 2 + bend, y: (from.y + to.y) / 2 - bend }, 1.3) }, { transform: p(to, 0.8) }], 520, { delay: i * 70, ease: "ease-in-out" });
      e.remove();
    }));
  }
  async function banner(text, sub, color, ms = 900) {
    if (dur(1) === 0) return;
    const r = G.lanes.opp.cr, e = el("div", { class: "banner", style: `left:${heart().x}px;top:${r[1] + r[3] / 2}px;border-color:${color}` }, el("b", { style: "color:" + color }, text), sub ? el("span", {}, sub) : null);
    stage.append(e);
    await anim(e, [{ transform: "translate(calc(-50% - 500px),-50%)", opacity: 0 }, { transform: "translate(-50%,-50%)", opacity: 1, offset: 0.2 }, { transform: "translate(-50%,-50%)", opacity: 1, offset: 0.82 }, { transform: "translate(calc(-50% + 300px),-50%)", opacity: 0 }], ms, { ease: "ease-out" });
    e.remove();
  }
  const pop = (t, s = 1.15) => anim(t.lift, [{ transform: "none" }, { transform: `scale(${s})` }, { transform: "none" }], 360, { ease: "ease-in-out" });
  const shake = (t) => anim(t.lift, [0, -8, 8, -6, 5, -3, 0].map((x) => ({ transform: `translateX(${x}px)` })), 340, { ease: "linear" });
  function spot(e) { const r = e.getBoundingClientRect(), s = stage.getBoundingClientRect(); return { x: (r.left + r.width / 2 - s.left) / G.k, y: (r.top + r.height / 2 - s.top) / G.k }; }
  const purse = (side) => spot(refs[side].gem);
  function aember(side, by) {
    shown[side].aember = Math.max(0, shown[side].aember + by); hud(side);
    anim(refs[side].aem, [{ transform: "none" }, { transform: "scale(1.5)", color: by > 0 ? "#ffd27a" : "#ff8a8d" }, { transform: "none" }], 420);
  }

  // ---------------------------------------------------------------- piles and status bars
  const slot = (side, kind) => ({ ...G.piles[side][kind], z: 100, r: 0 });
  const pileCards = (side, kind) => (kind === "deck" ? null : game.board.players[side][kind]);
  function pile(side, kind) {
    const s = shown[side].piles[kind], r = refs[side][kind], open = kind !== "deck" && !(side === "opp" && kind === "archive");
    r.className = `pile ${kind}${s.n ? " full" : ""}${open ? " open" : ""}`;
    const who = side === "me" ? "Your" : "Opponent's";
    r.querySelector(".lab").textContent = `${PILE_NAME[kind]} ${s.n}`;
    const hide = kind === "deck" || !open, key = !s.n ? "" : hide ? "#" : s.top || "#", art_ = r.querySelector(".art");
    if (art_.dataset.k !== key) {
      art_.dataset.k = key;
      art_.replaceChildren(...(key === "" ? [] : key === "#" ? [el("div", { class: "bk flat" })] : [el("img", { src: art(key), alt: "" })]), ...(key && !open ? [el("span", { class: "lock", html: LOCK })] : []));
    }
    r.setAttribute("aria-label", `${who} ${PILE_NAME[kind].toLowerCase()}: ${s.n} card${s.n === 1 ? "" : "s"}`);
    r.title = open ? (s.n ? "Click to look through it" : "") : kind === "deck" ? "Nobody may look at a deck" : "Only your opponent may look at their archive";
    r.disabled = !open || !s.n;
  }
  function count(side, kind, by, top) {
    const s = shown[side].piles[kind];
    s.n = Math.max(0, s.n + by);
    if (top) s.top = top; else if (by < 0) s.top = null;
    pile(side, kind);
    if (by) anim(refs[side][kind].querySelector(".art"), [{ transform: "none" }, { transform: "scale(1.12)" }, { transform: "none" }], 240);
  }
  function fromBoard(b) {
    const one = (p) => ({ aember: p.aember, keys: p.keys, piles: {
      deck: { n: p.deck }, discard: { n: p.discard.length, top: p.discard.length ? p.discard[p.discard.length - 1].name : null },
      archive: { n: p.archive_count, top: p.archive && p.archive.length ? p.archive[p.archive.length - 1].name : null },
      purged: { n: p.purged.length, top: p.purged.length ? p.purged[p.purged.length - 1].name : null } } });
    return { me: one(b.players.me), opp: one(b.players.opp) };
  }
  function hud(side) {
    const b = game.board, p = b.players[side], r = refs[side], mine = side === "me", on = b.turn > 0 && b.my_turn === mine && !b.over, h = on && p.house;
    r.hud.classList.toggle("on", on);
    r.dot.style.background = h ? HOUSE[h] : "#4a4360";
    r.name.textContent = (mine ? "You" : game.bot.name + (game.bot.elo == null ? "" : ` (Elo ${game.bot.elo})`)) + (h ? " · " + h : "");
    r.first.classList.toggle("hidden", !(b.turn <= 2 && b.first === mine));
    r.aem.textContent = shown[side].aember;
    r.keys.forEach((k, i) => { const f = i < shown[side].keys; k.classList.toggle("f", f); k.title = f ? (p.forge_turns[i] ? `Forged on turn ${p.forge_turns[i]}` : "Forged") : "Not forged yet"; });
    r.keyWrap.setAttribute("aria-label", `${shown[side].keys} of 3 keys forged`);
    r.cost.textContent = p.can_forge ? `Key cost ${p.key_cost}` : "Can't forge a key";
    r.cost.classList.toggle("loss", !p.can_forge);
    r.chains.textContent = p.chains ? `${p.chains} chain${p.chains === 1 ? "" : "s"}` : "";
    r.effects.replaceChildren(...p.effects.map((e) => el("span", { class: "eff", title: "From " + e.source }, e.text)));
  }

  // ---------------------------------------------------------------- building the stage
  function buildPile(side, kind) {
    const s = G.piles[side][kind];
    return (refs[side][kind] = el("button", { class: "pile " + kind, style: `left:${s.x - 45}px;top:${s.y - 35 - 18}px`, onclick: () => pileModal(`${side === "me" ? "Your" : "Opponent's"} ${PILE_NAME[kind].toLowerCase()}${kind === "archive" || kind === "deck" ? "" : " pile"}`, pileCards(side, kind) || []) }, el("span", { class: "lab" }), el("span", { class: "art" })));
  }
  function buildHud(side) {
    const r = refs[side];
    r.dot = el("i", { class: "dot" }); r.name = el("b", { class: "nm" }); r.first = el("span", { class: "eff" }, "First player");
    r.gem = el("span", { class: "gem", html: GEM }); r.aem = el("b", { class: "aem" });
    r.keys = [0, 1, 2].map(() => el("span", { class: "key", html: KEY })); r.keyWrap = el("span", { class: "keys", role: "img" }, r.keys);
    r.cost = el("span", { class: "dim cost" }); r.chains = el("span", { class: "chains" }); r.effects = el("span", { class: "effs" });
    return (r.hud = el("div", { class: "hud", style: box(G.hud[side]) }, r.dot, r.name, r.first, el("span", { class: "purse", title: "Æmber" }, r.gem, r.aem), r.keyWrap, r.cost, r.chains, r.effects));
  }
  function build() {
    G = geometry();
    toks.forEach((t) => t.e.remove()); toks = new Map(); refs = { me: {}, opp: {} }; parts = [];
    fx = el("canvas", { class: "fx", width: G.W, height: G.H, style: `width:${G.W}px;height:${G.H}px` }); ctx = fx.getContext("2d");
    layer = el("div", { class: "cards" });
    const lanes = [];
    for (const side of ["opp", "me"]) for (const kind of ["cr", "art"]) lanes.push((refs[side][kind] = el("div", { class: "lanebg", style: box(G.lanes[side][kind]) }, el("span", {}, `${side === "me" ? "Your" : "Opponent's"} ${kind === "cr" ? "creatures" : "artifacts"}: none in play`))));
    refs.prompt = el("div", { class: "prompt", style: box(G.prompt), role: "status" });
    refs.bar = el("div", { class: "bar", style: box(G.bar) });
    refs.veil = el("div", { class: "veil hidden" });
    refs.ask = el("div", { class: "ask hidden" });
    refs.ghosts = el("div", {});
    refs.coach = G.coach ? el("div", { class: "coach", style: box(G.coach), role: "status", "aria-live": "polite" }) : null;
    refs.speed = btn(speedName(), nextSpeed, "tiny", { title: "Press 1, 2 or 3 for half, normal or double speed" });
    refs.mute = btn(muted ? "Sound off" : "Sound on", toggleMute, "tiny", { title: "Press M" });
    const menu = el("div", { class: "menu", style: box(G.menu) }, refs.speed, refs.mute, btn("Decks", decksModal, "tiny"), btn("Help", helpModal, "tiny"), G.tall ? btn("Log", logModal, "tiny") : null, (refs.bug = btn("Report bug", bugModal, "tiny")), (refs.leave = btn("Leave", leaveModal, "tiny")));
    const kids = [...lanes, ...["opp", "me"].flatMap((s) => [...PILES.map((k) => buildPile(s, k)), buildHud(s)]), refs.prompt, refs.bar, menu, refs.coach];
    refs.peek = null;
    if (!G.tall) {
      if (G.peek) refs.peek = el("div", { id: "peek", style: box(G.peek) }, el("p", { class: "dim small" }, "Point at a card to see it here. Right-click a card to enlarge it."));
      refs.log = el("div", { id: "log", role: "log", style: box(G.log) });
      kids.push(refs.peek, refs.log);
    }
    refs.logN = 0; refs.logOf = null;
    stage = el("div", { id: "stage", class: G.tall ? "tall" : "", style: `width:${G.W}px;height:${G.H}px;transform:translate(${Math.max(0, G.ox)}px,${Math.max(0, G.oy)}px) scale(${G.k})` }, kids, refs.veil, layer, refs.ghosts, refs.ask, fx);
    app.replaceChildren(el("div", { id: "game", class: G.tall ? "tall" : "", style: G.tall ? `height:${G.H * G.k}px` : "" }, stage));
    stageFor = game.id;
  }
  function peek(name, whyText) {
    if (!refs.peek || !CARDS[name]) return;
    refs.peek.replaceChildren(el("img", { src: art(name), alt: name }), el("div", { class: "t" }, whyText ? el("div", { class: "why" }, whyText) : null, fullText(name)));
  }
  function logLine(l) { return el("div", { class: l.c + (l.n ? " has" : ""), onmouseenter: () => l.n && peek(l.n), onclick: () => l.n && zoom(l.n) }, l.t); }
  function writeLog() {
    const e = refs.log;
    if (!e) return;
    if (refs.logOf !== game.id || refs.logN > game.log.length) { e.replaceChildren(); refs.logN = 0; refs.logOf = game.id; }
    const stick = e.scrollHeight - e.scrollTop - e.clientHeight < 60;
    for (; refs.logN < game.log.length; refs.logN++) e.append(logLine(game.log[refs.logN]));
    if (stick) e.scrollTop = e.scrollHeight;
  }
  function logModal() { openModal(el("div", { class: "box" }, el("h3", {}, "What happened"), el("div", { id: "log" }, game.log.map(logLine)), btn("Close", closeModal))); }
  function nextSpeed() { setSpeed(SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length]); }
  function setSpeed(v) { speed = v; save("kf-speed", v); if (refs.speed) refs.speed.textContent = speedName(); }
  function toggleMute() { muted = !muted; save("kf-muted", muted ? "1" : "0"); if (refs.mute) refs.mute.textContent = muted ? "Sound off" : "Sound on"; }

  // ---------------------------------------------------------------- what happens
  let B = null, OLD = null, queueLeft = [];
  function find(b, iid) {
    if (!b) return null;
    if (b.upgrades[iid]) return { card: b.upgrades[iid], zone: "play" };
    for (const side of ["me", "opp"]) for (const zone of ["hand", "archive", "discard", "purged", "creatures", "artifacts"]) {
      const card = (b.players[side][zone] || []).find((c) => c.iid === iid);
      if (card) return { card, zone, side };
    }
    return null;
  }
  const info = (iid) => (find(B, iid) || find(OLD, iid) || {}).card || null;
  const backs = () => [...toks.values()].filter((t) => t.back);
  const owner = (ev, t) => (t && t.card && t.card.own) || (ev.iid != null && info(ev.iid) && info(ev.iid).own) || ev.owner || ev.player || "me";
  // The element for the card an event is about: the one on the table, or one made where the card comes from.
  function actor(ev, from) {
    let t = ev.iid != null ? toks.get(ev.iid) : null;
    if (t) return t;
    const card = ev.iid != null ? info(ev.iid) : null, side = owner(ev);
    if (!from && !card && side === "me") return null;
    const spare = backs();
    if (from !== "deck" && side === "opp" && spare.length && (from === "hand" || spare.length > B.players.opp.hand_count)) {
      t = spare[Math.floor(Math.random() * spare.length)];
      toks.delete(t.key); t.back = false;
      t.key = ev.iid != null ? ev.iid : "x" + nextBack++;
      toks.set(t.key, t);
      if (card) { face(t, card, true); }
      return t;
    }
    const old = ev.iid != null && find(OLD, ev.iid), kind = !from && old && ["discard", "archive", "purged"].includes(old.zone) ? old.zone : "deck";
    count(side, kind, -1);
    t = make(ev.iid != null ? ev.iid : "x" + nextBack++, { ...slot(side, kind), down: true });
    t.back = false;
    if (card) face(t, card, kind === "deck");
    return t;
  }
  async function toPile(t, side, kind, ms, hidden) {
    if (hidden) face(t, t.card, true);
    await move(t, slot(side, kind), ms, { z: 200, ease: "ease-in-out" });
    drop(t);
    count(side, kind, 1, t.card && !hidden ? t.card.name : null);
  }
  const reflow = (ms = 300) => Promise.all([...L].map(([key, p]) => { const t = toks.get(key); return t && !t.away ? move(t, p, ms) : null; }));
  const refresh = (iid) => { const t = toks.get(iid), f = find(B, iid); if (t && f && f.card.flags) dress(t, f.card); return t; };
  const later = (iid) => queueLeft.some((e) => e.iid === iid);
  const at = (t) => ({ x: t.pos.x, y: t.pos.y });
  const you = (ev) => ev.player === "me";
  const who = (ev) => (you(ev) ? "You" : "Your opponent");

  const BEATS = {
    async draw(ev) {
      const side = ev.player, n = side === "me" ? (ev.iids || []).length || 0 : ev.n || 0;
      const jobs = [];
      for (let i = 0; i < n; i++) {
        const key = side === "me" ? ev.iids[i] : "b" + nextBack++;
        if (toks.has(key)) continue;
        const card = side === "me" ? info(key) : null, t = make(key, { ...slot(side, "deck"), down: true });
        if (card) face(t, card, true);
        t.lag = i;
        jobs.push(t);
      }
      if (side === "opp") L = layout(B, game.decision);
      await Promise.all(jobs.map(async (t) => {
        await wait(t.lag * 70);
        count(side, "deck", -1);
        if (t.lag % 2 === 0) sound("card_move");
        const p = L.get(t.key) || { ...mid(G.hand[side]), w: side === "me" ? G.hw : 64, z: 40 };
        if (side === "me") face(t, t.card, false);
        await move(t, p, 300, { z: 150, ease: "cubic-bezier(.3,1.35,.5,1)" });
      }));
    },
    async reshuffle(ev) {
      const side = ev.player || "me", s = slot(side, "discard"), d = slot(side, "deck"), n = shown[side].piles.discard.n;
      shown[side].piles.discard = { n: 0 }; pile(side, "discard");
      const fly = Array.from({ length: Math.min(8, n) }, () => { const t = make("x" + nextBack++, { ...s, down: true }); t.back = false; return t; });
      sound("card_move");
      await Promise.all(fly.map((t, i) => wait(i * 45).then(() => move(t, { ...d, r: 360 }, 420, { z: 150 })).then(() => drop(t))));
      burst(d, VIOLET, 14, 90);
      count(side, "deck", n);
    },
    async mulligan(ev) {
      const list = [...toks.values()].filter((t) => t.pos.where === (you(ev) ? "hand" : "opphand"));
      sound("card_move");
      await Promise.all(list.map((t, i) => wait(i * 50).then(() => toPile(t, ev.player, "deck", 300, true))));
    },
    async choose_house(ev) { const c = HOUSE[ev.house] || "#e8c15a"; hud(ev.player); await banner(`${you(ev) ? "You choose" : "Your opponent chooses"} ${ev.house}`, "", c); },
    async house_forced(ev) { await banner(`${who(ev)} must choose ${ev.house}`, ev.source ? "Because of " + ev.source : "", "#f0a35e", 1300); },
    async forge_skipped(ev) { await banner(`${who(ev)} can't forge a key`, ev.source ? "Because of " + ev.source : "", "#e5484d", 1300); },
    async forge_key(ev) {
      const side = ev.player, i = Math.max(0, (ev.keys || 1) - 1), k = refs[side].keys[i] || refs[side].keys[2], to = spot(k);
      const b = banner(`${you(ev) ? "You" : "Your opponent"} forged a key for ${ev.cost} Æmber!`, `${you(ev) ? "You now have" : "They now have"} ${ev.keys} of 3 keys`, "#e8c15a", 2200);
      aember(side, -(ev.cost || 0));
      await gems(purse(side), to, 6);
      sound("key_forge");
      shown[side].keys = ev.keys; hud(side);
      burst(to, ["#e8c15a", "#ffd27a", "#fff3d0"], 46, 240, { size: 5, life: 1.1 });
      floater(to, "Key forged!", "gold");
      anim(k, [{ transform: "none" }, { transform: "scale(2.2) rotate(-12deg)" }, { transform: "none" }], 900);
      await b;
    },
    async unforge(ev) { shown[ev.player].keys = ev.keys != null ? ev.keys : shown[ev.player].keys - 1; hud(ev.player); burst(spot(refs[ev.player].keyWrap), EMBER, 24); await wait(500); },
    async take_archive(ev) {
      const side = ev.player, n = shown[side].piles.archive.n, list = [];
      if (side === "me") for (const c of (OLD && OLD.players.me.archive) || []) { if (!toks.has(c.iid)) list.push(make(c.iid, { ...slot("me", "archive"), card: c, down: false })); }
      else { for (let i = 0; i < n; i++) list.push(make("b" + nextBack++, { ...slot("opp", "archive"), down: true })); L = layout(B, game.decision); }
      shown[side].piles.archive = { n: 0 }; pile(side, "archive");
      sound("card_move");
      await Promise.all(list.map((t, i) => wait(i * 70).then(() => move(t, L.get(t.key) || { ...mid(G.hand[side]), w: side === "me" ? G.hw : 64 }, 400, { z: 150 }))));
    },
    async play_card(ev) {
      const t = actor(ev, ev.from_deck_top ? "deck" : you(ev) ? null : "hand") || (CARDS[ev.card] && actor({ ...ev, iid: undefined }, "hand"));
      if (!t) return;
      const card = info(ev.iid) || (CARDS[ev.card] && { name: ev.card, house: CARDS[ev.card].house, type: ev.type, own: ev.player });
      sound("card_move");
      t.away = true;
      const rest = reflow(350);
      face(t, card, false);
      if (ev.type === "Action") {
        await move(t, { ...heart(), w: 190, r: 0, z: 200 }, 350, { z: 200 });
        await wait(700);
        const f = find(B, ev.iid);
        if (f && (f.zone === "discard" || f.zone === "purged") && !later(ev.iid)) await toPile(t, card.own || ev.player, f.zone, 350);
        else await move(t, { x: G.prompt[0] + G.prompt[2] - 52, y: heart().y, w: 84, z: 90 }, 300); // still doing something: wait beside the prompt
      } else {
        const r = G.lanes[ev.player][ev.type === "Artifact" ? "art" : "cr"], p = L.get(ev.iid) || { ...mid(r), w: ev.type === "Artifact" ? G.aw : G.cw, z: 30, where: "play" };
        await move(t, { r: 0, ...p }, 450, { z: 200 });
        refresh(ev.iid);
        burst({ x: p.x, y: p.y + (p.w * RATIO) / 2 - 8 }, ["#9c92ae", "#4a4360"], 10, 70, { spread: 70, size: 3, life: 0.5 });
      }
      t.away = false;
      await rest;
    },
    async put_into_play(ev) { const t = actor(ev); if (!t) return; face(t, info(ev.iid), false); const p = L.get(ev.iid); if (p) { sound("card_move"); await Promise.all([reflow(), move(t, p, 450, { z: 200 })]); refresh(ev.iid); } },
    async take_control(ev) { const t = toks.get(ev.iid), p = L.get(ev.iid); if (t && p) { sound("card_move"); await Promise.all([reflow(), move(t, p, 450, { z: 200 })]); refresh(ev.iid); } },
    async arise(ev) { for (const iid of ev.iids || []) { const t = actor({ ...ev, iid }); if (t) await BEATS.return_to_hand({ ...ev, iid }); } },
    async reap(ev) {
      const t = refresh(ev.iid);
      if (!t) return;
      if (ev.aember === 0) { await pop(t); return; } // captured by Ether Spider, or the reap became a steal
      sound("gain"); burst(at(t), SPARK, 22); floater(at(t), "+1 Æmber", "gold");
      await Promise.all([pop(t), gems(at(t), purse(ev.player || "me"), 1)]);
      aember(ev.player || "me", 1);
    },
    async fight(ev) {
      const a = toks.get(ev.attacker_iid), d = toks.get(ev.target_iid);
      if (!a || !d) return;
      const home = { ...a.pos };
      await move(a, { ...home, x: home.x + (d.pos.x - home.x) * 0.55, y: home.y + (d.pos.y - home.y) * 0.55 }, 260, { z: 210, ease: "ease-in" });
      sound("damage"); burst({ x: (a.pos.x + d.pos.x) / 2, y: (a.pos.y + d.pos.y) / 2 }, ["#fff3d0", "#e5484d"], 18, 180);
      await Promise.all([shake(d), move(a, home, 220, { z: 210 })]);
      refresh(ev.attacker_iid);
    },
    async damage(ev) { const t = refresh(ev.iid); if (!t) return; sound("damage"); floater(at(t), "-" + ev.amount, "red"); burst(at(t), EMBER, 10, 110); await shake(t); },
    async heal(ev) { const t = refresh(ev.iid); if (!t) return; floater(at(t), "+" + ev.amount, "green"); burst(at(t), ["#46c18f", "#a6f0cd"], 12, 90); await pop(t, 1.08); },
    async stun(ev) { const t = refresh(ev.iid); if (!t) return; floater(at(t), "Stunned", "violet"); await shake(t); },
    async power_counter(ev) { const t = refresh(ev.iid); if (!t) return; floater(at(t), `+${ev.amount || 1} power`, "green"); await pop(t, 1.1); },
    async use_action(ev) { const t = refresh(ev.iid); if (!t) return; sound("click"); burst(at(t), VIOLET, 16, 120); await pop(t); },
    async use_omni(ev) { await BEATS.use_action(ev); },
    async duration_effect(ev) { const t = toks.get(ev.iid); if (!t) return; burst(at(t), VIOLET, 18, 110); await wait(250); },
    async destroyed(ev) {
      const t = toks.get(ev.iid);
      if (!t) return;
      sound("destroy"); burst(at(t), EMBER, 26, 170, { spread: 60, up: 40 });
      const f = find(B, ev.iid), zone = later(ev.iid) ? null : f ? f.zone : null;
      const side = owner(ev, t);
      if (zone === "discard" || zone === "purged") { anim(t.inner, [{ filter: "none", opacity: 1 }, { filter: "brightness(2) sepia(1) hue-rotate(-30deg)", opacity: 1, offset: 0.25 }, { filter: "brightness(.5)", opacity: 0.4 }], 650, { ease: "ease-in" }); await toPile(t, side, zone, 650); }
      else await shake(t);
    },
    async purge(ev) { const t = actor(ev); if (!t) return; burst(at(t), VIOLET, 30, 130, { spread: 50 }); await anim(t.lift, [{ transform: "none" }, { transform: "rotate(200deg) scale(.6)" }], 300); await toPile(t, owner(ev, t), "purged", 300); },
    async discard(ev) { const t = actor(ev); if (!t) return; sound("card_move"); face(t, t.card, false); t.away = true; const r = reflow(); await toPile(t, owner(ev, t), "discard", 350); await r; },
    async discard_from_hand(ev) { if (ev.iid != null && !you(ev)) actor(ev, "hand"); await BEATS.discard(ev); },
    async discard_random(ev) { await BEATS.discard_from_hand(ev); },
    async archive(ev) {
      const t = actor(ev, ev.iid == null ? (backs().length > B.players.opp.hand_count ? "hand" : "deck") : null);
      if (!t) return;
      const side = owner(ev, t); sound("card_move"); t.away = true;
      const r = reflow(); await toPile(t, side, "archive", 350, side !== "me"); await r;
    },
    async return_to_hand(ev) {
      const t = actor(ev);
      if (!t) return;
      const side = owner(ev, t), p = L.get(ev.iid);
      sound("card_move");
      if (p && p.where !== "play") { if (!p.down) face(t, info(ev.iid), false); t.badges.replaceChildren(); t.e.classList.remove("tired"); await Promise.all([reflow(), move(t, p, 350, { z: 200 })]); return; }
      if (side === "me" || later(ev.iid)) return;
      face(t, t.card, true);
      await move(t, { ...mid(G.hand.opp), w: 64, r: 0 }, 350, { z: 200 });
      toks.delete(t.key); t.card = null; t.name = null; t.img.removeAttribute("src"); t.badges.replaceChildren(); t.e.classList.remove("tired"); // from here on it is just another card back
      t.back = true; t.key = "b" + nextBack++; toks.set(t.key, t);
    },
    async shuffle_into_deck(ev) { const t = actor(ev); if (!t) return; sound("card_move"); t.away = true; await toPile(t, owner(ev, t), "deck", 350, true); },
    async put_on_top(ev) { await BEATS.shuffle_into_deck(ev); },
    async put_on_bottom(ev) { await BEATS.shuffle_into_deck(ev); },
    async timetraveler_shuffle(ev) { await BEATS.shuffle_into_deck(ev); },
    async help_from_future_self(ev) { const t = actor(ev); if (t && L.get(ev.iid)) { face(t, info(ev.iid), false); await move(t, L.get(ev.iid), 350, { z: 200 }); } },
    async under_card(ev) { const t = toks.get(ev.iid); if (!t) return; burst(at(t), VIOLET, 10, 80); await anim(t.e, [{ opacity: 1 }, { opacity: 0 }], 300); drop(t); },
    async gain(ev) { if (!ev.amount) return; sound("gain"); const p = purse(ev.player); burst(p, SPARK, 16); floater(p, `+${ev.amount} Æmber`, "gold"); aember(ev.player, ev.amount); await wait(380); },
    async lose(ev) { if (!ev.amount) return; const p = purse(ev.player); floater(p, `-${ev.amount} Æmber`, "red"); aember(ev.player, -ev.amount); await wait(380); },
    async pay(ev) { await BEATS.lose(ev); },
    async steal(ev) {
      if (!ev.frm || !ev.to || !ev.amount) return;
      const a = purse(ev.frm), b = purse(ev.to);
      aember(ev.frm, -ev.amount); floater(a, `-${ev.amount} Æmber`, "red");
      await gems(a, b, ev.amount);
      sound("gain"); burst(b, SPARK, 16); floater(b, `+${ev.amount} Æmber`, "gold"); aember(ev.to, ev.amount);
    },
    async capture(ev) {
      const t = toks.get(ev.iid);
      if (!t || !ev.amount) return;
      const lost = ["me", "opp"].find((s) => B.players[s].aember < shown[s].aember);
      if (lost) { aember(lost, -Math.min(ev.amount, shown[lost].aember)); await gems(purse(lost), at(t), ev.amount); }
      sound("gain"); refresh(ev.iid); floater(at(t), `Captured ${ev.amount}`, "gold"); burst(at(t), SPARK, 14); await wait(200);
    },
    async capture_released(ev) { if (ev.player && ev.amount) await BEATS.gain(ev); },
    async place_aember(ev) { const t = refresh(ev.iid); if (!t) return; sound("gain"); floater(at(t), `+${ev.amount || 1} Æmber`, "gold"); burst(at(t), SPARK, 12); await wait(250); },
    async gain_chains(ev) { if (!ev.player) return; floater(spot(refs[ev.player].hud), `+${ev.n || 1} chain${ev.n === 1 ? "" : "s"}`, "red"); await wait(350); },
    async shortfall(ev) {
      const t = toks.get(ev.iid), p = t ? at(t) : heart();
      if (!ev.short) return;
      const e = el("div", { class: "short", style: `left:${p.x}px;top:${p.y}px` }, ev.short);
      stage.append(e);
      anim(e, [{ opacity: 0 }, { opacity: 1, offset: 0.1 }, { opacity: 1, offset: 0.85 }, { opacity: 0 }], 2200).then(() => e.remove());
      await wait(900);
    },
  };
  const TOGETHER = new Set(["damage", "heal", "destroyed", "stun", "power_counter", "discard", "discard_from_hand", "archive", "return_to_hand", "shuffle_into_deck", "purge"]);
  async function play(list) {
    for (let i = 0; i < list.length; ) {
      const k = list[i].k;
      let n = 1;
      if (TOGETHER.has(k)) while (i + n < list.length && list[i + n].k === k && !list.slice(i, i + n).some((e) => e.iid === list[i + n].iid)) n++;
      const run = list.slice(i, i + n);
      queueLeft = list.slice(i + n);
      i += n;
      try { if (BEATS[k]) await Promise.all(run.map((e, j) => wait(j * 110).then(() => BEATS[k](e)))); }
      catch (e) { console.error(e); } // one bad effect must never stop the game; settle() puts everything right
    }
    queueLeft = [];
  }
  async function settle(ms = 300) {
    L = layout(B, game.decision);
    const jobs = [];
    for (const t of [...toks.values()]) {
      t.away = false;
      const p = L.get(t.key);
      if (p) {
        if (p.card) dress(t, p.card); else face(t, null, true);
        const q = t.pos, same = Math.abs(q.x - p.x) < 0.5 && Math.abs(q.y - p.y) < 0.5 && Math.abs(q.w - p.w) < 0.5 && (q.r || 0) === (p.r || 0);
        if (same) put(t, p); else jobs.push(move(t, p, ms));
        if (p.card) dress(t, p.card);
        continue;
      }
      const f = typeof t.key === "number" ? find(B, t.key) : null;
      if (f && ["discard", "archive", "purged"].includes(f.zone)) jobs.push(toPile(t, f.side, f.zone, ms));
      else if (t.card && !f && t.pos.z === 90 && !B.over && B.turn === (OLD ? OLD.turn : B.turn)) continue; // an action still being resolved waits beside the prompt
      else jobs.push(anim(t.e, [{ opacity: 1 }, { opacity: 0 }], 200).then(() => drop(t)));
    }
    for (const [key, p] of L) if (!toks.has(key)) { const t = make(key, p); if (p.card) dress(t, p.card); anim(t.e, [{ opacity: 0 }, { opacity: 1 }], 250); }
    await Promise.all(jobs);
    for (const [key, p] of L) { const t = toks.get(key); if (t && p.card) t.card = p.card; }
    shown = fromBoard(B);
    for (const side of ["me", "opp"]) { hud(side); PILES.forEach((k) => pile(side, k)); }
    for (const side of ["me", "opp"]) { refs[side].cr.classList.toggle("some", B.players[side].creatures.length > 0); refs[side].art.classList.toggle("some", B.players[side].artifacts.length > 0); }
  }

  // ---------------------------------------------------------------- one update
  async function show(list, waiting, prev) {
    page = "game";
    if (!game.board) { app.replaceChildren(el("div", { class: "page" }, el("h2", { class: "dots" }, "Shuffling"))); stageFor = null; return; }
    busy = true;
    rush = waiting > 12 ? 4 : waiting > 5 ? 2 : 1;
    B = game.board; OLD = prev;
    const fresh = stageFor !== game.id || !stage || !stage.isConnected;
    if (fresh) {
      build();
      shown = prev || !list.length ? fromBoard(prev || B) : fromBoard(B);
      if (!prev && list.length) for (const s of ["me", "opp"]) { // a new game: everything starts in the decks
        const p = shown[s].piles, all = p.deck.n + B.players[s].hand_count + p.archive.n + p.discard.n + p.purged.n + B.players[s].creatures.length + B.players[s].artifacts.length;
        shown[s] = { aember: 0, keys: 0, piles: { deck: { n: all }, discard: { n: 0 }, archive: { n: 0 }, purged: { n: 0 } } };
      }
      for (const s of ["me", "opp"]) { hud(s); PILES.forEach((k) => pile(s, k)); }
    }
    const quick = fresh && !list.length, was = skipping;
    if (quick) skipping = true;
    ui(true); writeLog();
    L = layout(B, null);
    if (list.length) await play(list);
    await settle();
    if (quick) skipping = was;
    if (!waiting || game.decision) skipping = false;
    busy = false;
    if (again) { again = false; resize(); } else ui();
  }
  function resize() {
    if (page !== "game" || !game || !game.board || !stage || !stage.isConnected) return;
    if (busy) { again = true; return; }
    busy = true; skipping = true; B = game.board; OLD = null;
    build(); shown = fromBoard(B); writeLog();
    settle().then(() => { skipping = false; busy = false; ui(); });
  }
  let resizing = 0;
  addEventListener("resize", () => { clearTimeout(resizing); resizing = setTimeout(resize, 150); });

  // ---------------------------------------------------------------- what can be clicked
  function ui(quiet) {
    if (!stage || !stage.isConnected || !game || !game.board) return;
    const d = quiet || busy ? null : game.decision, b = game.board, multi = d && multiPick(d);
    stage.classList.toggle("asking", Boolean(d));
    for (const t of toks.values()) {
      const c = t.card, o = d && c ? optsFor(c.iid) : [], n = d && c ? picks.findIndex((i) => o.some((x) => x.i === i)) : -1, no = d && c && !o.length && why(c);
      t.e.classList.toggle("can", o.length > 0); t.e.classList.toggle("sel", n >= 0 || Boolean(d && d.kind === "CHOOSE_FLANK" && t.key === game.lastCard)); t.e.classList.toggle("no", Boolean(no)); t.e.classList.remove("hi");
      if (c) t.e.setAttribute("aria-label", c.name + ((c.flags || []).includes("exhausted") ? ", exhausted" : "") + (o.length ? ", can be chosen" : "") + (no ? ". " + no : ""));
      let m = t.lift.querySelector(".pick");
      if (n >= 0 && multi) { if (!m) t.lift.append((m = el("span", { class: "pick" }))); m.textContent = n + 1; } else if (m) m.remove();
    }
    refs.leave.classList.toggle("hidden", Boolean(b.over));
    refs.bug.classList.toggle("hidden", Boolean(b.over));
    prompt(d); coach(d); writeLog();
  }
  // The tutorial's guide: the step's pages one at a time, then what to do. Its moves light up only on the last page.
  function coach(d) {
    const e = refs.coach, g = d && d.guide, b = game.board;
    if (!e) return;
    const shown = g || game.lastGuide, head = el("div", { class: "small dim" }, shown ? `Tutorial · step ${shown.step} of ${shown.of}` : "Tutorial");
    if (b.over) { e.replaceChildren(head, el("div", { class: "txt" }, "The game is over.")); return; }
    if (!g) { // the opponent's turn, or our own move still moving
      e.replaceChildren(head, el("div", { class: "txt dim" }, b.my_turn && shown ? el("span", { html: shown.pages[shown.pages.length - 1] }) : "Your opponent's turn. Watch what they do."));
      return;
    }
    const n = g.pages.length, at = Math.min(guidePage, n - 1), last = at === n - 1;
    const turn = (by) => { guidePage = at + by; ui(); };
    e.replaceChildren(...[head, el("div", { class: "txt", html: g.pages[at] }), last ? el("div", { class: "task" }, g.task) : null,
      el("div", { class: "row" }, at > 0 ? btn("Back", () => turn(-1), "tiny") : null, last ? null : btn(`Next (${at + 1} of ${n})`, () => turn(1), "primary"),
        last && n > 1 ? el("span", { class: "small dim" }, "Only this move lights up.") : null)].filter(Boolean));
  }
  function nextPage() {
    const d = game && !busy ? game.decision : null;
    if (!d || !d.guide || guideReady(d)) return false;
    guidePage++; ui(); return true;
  }
  function prompt(d) {
    const b = game.board, r = refs;
    const chip = b.turn === 1 ? (b.first_turn_used ? "First turn: card limit used" : "First turn: 1 card to play or discard") : "";
    const left = el("span", { class: "left" }, el("b", {}, b.turn ? "Turn " + b.turn : "Setup"), chip ? el("span", { class: "eff" }, chip) : null);
    r.ask.classList.add("hidden"); r.ghosts.replaceChildren(); r.bar.replaceChildren(); r.veil.classList.add("hidden");
    r.prompt.classList.toggle("mine", Boolean(d));
    if (!d) {
      const q = b.over ? "Game over" : busy ? "" : game.thinking ? "Your opponent is thinking" : "One moment";
      r.prompt.replaceChildren(left, el("span", { class: "q" + (b.over || busy ? "" : " dots") }, q));
      if (b.over && !busy) r.bar.append(...[el("span", { class: "hint" }), game.bugReport ? btn("Write bug report", () => bugReport(game.bugReport)) : null, btn("Main page", () => { page = "lobby"; send({ type: "lobby" }); }, "primary")].filter(Boolean));
      else if (busy) r.bar.append(el("span", { class: "hint dim" }, G.tall ? "Tap the table to skip" : "Press Space to skip the animation"));
      return;
    }
    const multi = multiPick(d);
    let q = d.guide ? (guideReady(d) ? d.guide.task : `Read the guide ${G.tall ? "above" : "on the right"}, then click Next`) : { CHOOSE_ACTION: d.options.length === 1 ? "Nothing left to do. End your turn." : "Your turn: click a glowing card", CHOOSE_HOUSE: "Choose your house for this turn", MULLIGAN: "Keep this hand, or draw a new one?", TAKE_ARCHIVE: "Take your archived cards into your hand?", CHOOSE_FLANK: `Choose which end of your line ${(toks.get(game.lastCard) || {}).name || "it"} joins` }[d.kind] || d.prompt;
    if (d.source && !q.includes(d.source)) q = `${d.source}: ${q}`;
    if (multi) q += ` (${picks.length} of ${d.ordered ? d.options.length : d.max} chosen)`;
    r.prompt.replaceChildren(left, el("span", { class: "q" }, q));
    const hint = !game.rated && !game.guided && window.COACH[d.kind];
    r.bar.append(el("span", { class: "hint" + (hint ? " coach" : " dim") }, hint ? "Hint: " + hint : G.tall ? "" : "Right-click a card to enlarge it"));
    const loose = d.options.map((o, i) => ({ ...o, i })).filter((o) => live(d, o.i) && (d.ordered || o.iid == null || !onBoard(o.iid)));
    const asCards = loose.length > 0 && loose.every((o) => o.name) && !d.ordered && new Set(loose.map((o) => o.iid)).size === loose.length;
    const flank = d.kind === "CHOOSE_FLANK" && loose.length > 0 && loose.every((o) => /left|right/i.test(o.label));
    if (asCards) r.bar.append(btn(`Show ${loose.length} card${loose.length === 1 ? "" : "s"}`, () => cardChoice(loose), "primary"));
    else if (flank) ghosts(loose);
    else {
      // The tutorial shows the other houses (and the mulligan) too, greyed out: the choice is the lesson.
      const greyed = d.guide && guideReady(d) && (d.kind === "CHOOSE_HOUSE" || d.kind === "MULLIGAN");
      const rows = (greyed ? d.options.map((o, i) => ({ ...o, i })) : loose).filter((o) => !o.end);
      if (rows.length) ask(d, rows, q);
      for (const o of loose.filter((x) => x.end)) r.bar.append(btn(armed === o.i ? "Click again to end turn" : o.label, () => choose(o.i), armed === o.i ? "danger" : "primary"));
    }
    if (multi && picks.length) r.bar.append(btn("Undo", () => { picks.pop(); ui(); }));
    if (multi && !d.ordered) r.bar.append(btn(picks.length || d.min ? "Confirm" : "Choose none", () => submit(picks), "primary", { disabled: picks.length < d.min }));
    else if (d.multi && !d.ordered && d.min === 0 && !d.guide) r.bar.append(btn("Choose none", () => submit([])));
    if (asCards && game.shownFor !== d.id) { game.shownFor = d.id; setTimeout(() => { if (game && game.decision === d) cardChoice(loose); }, 60); }
  }
  function ask(d, rows, q) {
    const m = heart(), e = refs.ask, big = d.kind === "MULLIGAN";
    e.style.left = m.x + "px"; e.style.top = (big ? m.y + (G.tall ? 200 : 190) : m.y) + "px";
    e.className = "ask" + (big ? " under" : "");
    const light = (h, on) => { for (const t of toks.values()) t.e.classList.toggle("hi", Boolean(on && t.card && t.card.house === h && (t.pos.where === "hand" || (t.pos.where === "play" && t.pos.y > m.y)))); };
    const archive = d.kind === "TAKE_ARCHIVE" ? el("div", { class: "mini" }, game.board.players.me.archive.map((c) => el("img", { src: art(c.name), alt: c.name, title: c.name, onmouseenter: () => peek(c.name), onclick: () => zoom(c.name) }))) : null;
    e.replaceChildren(el("div", { class: "askq" }, q), d.note ? el("div", { class: "dim small", style: "text-align:center;margin:-4px 0 8px" }, d.note) : "", archive || "", el("div", { class: big || d.kind === "YES_NO" || d.kind === "TAKE_ARCHIVE" ? "pair" : "rows" }, rows.map((o) => {
      const n = picks.indexOf(o.i);
      return el("button", { class: (n >= 0 || (big && o.label.startsWith("Keep")) ? "primary " : "") + (o.house ? "hs" : ""), style: o.house ? "border-color:" + HOUSE[o.house] : "", disabled: !live(d, o.i), onclick: () => choose(o.i), onmouseenter: () => o.house && light(o.house, true), onmouseleave: () => o.house && light(o.house, false) },
        o.house ? el("i", { class: "dot", style: "background:" + HOUSE[o.house] }) : null, el("b", {}, (d.ordered && n >= 0 ? n + 1 + ". " : "") + o.label), o.detail ? el("span", { class: "dim small" }, o.detail) : null);
    })));
    refs.veil.classList.toggle("hidden", !big);
  }
  function ghosts(loose) {
    const r = G.lanes.me.cr, list = game.board.players.me.creatures.filter((c) => toks.has(c.iid)), y = r[1] + r[3] / 2, w = G.cw * 0.8, h = w * RATIO;
    const xs = list.map((c) => toks.get(c.iid).pos.x), lo = xs.length ? Math.min(...xs) : mid(r).x, hi = xs.length ? Math.max(...xs) : mid(r).x;
    for (const o of loose) {
      const left = /left/i.test(o.label);
      let x = !xs.length && loose.length === 1 ? lo : left ? lo - G.cw / 2 - w / 2 - 8 : hi + G.cw / 2 + w / 2 + 8;
      x = Math.max(r[0] + w / 2 + 2, Math.min(r[0] + r[2] - w / 2 - 2, x));
      refs.ghosts.append(el("button", { class: "ghost", style: box([x - w / 2, y - h / 2, w, h]), onclick: () => choose(o.i) }, left ? "Left flank" : "Right flank"));
    }
  }

  // ---------------------------------------------------------------- keys
  document.addEventListener("keydown", (e) => {
    if (page !== "game" || !game || /INPUT|TEXTAREA/.test(e.target.tagName) || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === " " && busy) { e.preventDefault(); skip(); return; }
    if ($("modal").childElementCount) return;
    if ((e.key === "Enter" || e.key === "ArrowRight") && !/BUTTON/.test(e.target.tagName) && nextPage()) { e.preventDefault(); return; }
    if ("123".includes(e.key)) setSpeed([0.5, 1, 2][e.key - 1]);
    else if (e.key === "m" || e.key === "M") toggleMute();
    else if (e.key === "d" || e.key === "D") decksModal();
    else if (e.key === "h" || e.key === "H") helpModal();
  });
  document.addEventListener("click", (e) => { if (busy && G && G.tall && e.target.closest("#stage") && !e.target.closest("button.tiny, .pile")) skip(); });

  return { show, ui, peek, confetti, skip, forget: () => { stageFor = null; }, state: () => ({ busy, tokens: toks.size, skipping }) };
})();
