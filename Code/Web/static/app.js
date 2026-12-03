"use strict";
const $ = (id) => document.getElementById(id), app = $("app");
const HOUSE = { Brobnar: "#b5501f", Dis: "#c01f63", Logos: "#1f78a8", Mars: "#b03427", Sanctum: "#8a6d1c", Shadows: "#377a51", Untamed: "#4a7630" };
let CARDS = {}, me = null, status = {}, ws = null, game = null, queue = null, page = "", picks = [], armed = null;
let pending = [], pumping = false, closedByUs = false, lastPick = "", reconnectDelay = 800, newCode = null;

// ---------------------------------------------------------------- helpers
function el(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "class") e.className = v;
    else if (k === "style") e.style.cssText = v;
    else if (k === "html") e.innerHTML = v; // only ever our own fixed text
    else if (v === true) e.setAttribute(k, "");
    else if (v !== false && v != null) e.setAttribute(k, v);
  }
  for (const c of kids.flat(3)) if (c != null && c !== false) e.append(c);
  return e;
}
const btn = (text, fn, cls = "", extra = {}) => el("button", { class: cls, onclick: fn, ...extra }, text);
const show = (...kids) => app.replaceChildren(...kids);
function toast(t) { const d = el("div", {}, t); $("toasts").append(d); setTimeout(() => d.remove(), 3500); }
function closeModal() { $("modal").classList.add("hidden"); $("modal").replaceChildren(); }
function openModal(box, dismiss = true) {
  $("modal").replaceChildren(box); $("modal").classList.remove("hidden");
  $("modal").onclick = (e) => { if (dismiss && e.target === $("modal")) closeModal(); };
}
function closeMenu() { const m = $("menu"); if (m) m.remove(); armed = null; }
async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || "Something went wrong.");
  return j;
}
const art = (name) => `/art/${CARDS[name].art}.png`;
const fullText = (name) => CARDS[name].text.replace("(Vanilla)", "No special text.") + (CARDS[name].errata ? "\n" + CARDS[name].errata : "");
function zoom(name, whyText) {
  if (!CARDS[name]) return;
  $("zoom").replaceChildren(el("img", { src: art(name), alt: name }), el("div", { class: "t" }, fullText(name)), el("div", { class: "why" }, whyText || ""), el("div", { class: "dim small" }, "Click anywhere to close"));
  $("zoom").classList.remove("hidden");
}
$("zoom").onclick = () => $("zoom").classList.add("hidden");
document.addEventListener("keydown", (e) => { if (e.key === "Escape") { $("zoom").classList.add("hidden"); closeMenu(); } });
document.addEventListener("click", (e) => { const m = $("menu"); if (m && !m.contains(e.target) && !e.target.closest(".card")) closeMenu(); });

function loadText(s) {
  if (!s || s.limit == null) return "";
  if (!s.net) return "The bots are waking up. This takes about 20 seconds.";
  return `${s.playing} of ${s.limit} seats in use` + (s.queued ? `, ${s.queued} waiting` : "");
}

// ---------------------------------------------------------------- pages
const header = (...right) => el("div", { class: "top" }, el("h1", {}, "KeyForge"), el("div", { class: "row" }, ...right));

function welcome() {
  page = "welcome";
  let level = null;
  const err = el("div", { class: "err", role: "alert" }), name = el("input", { class: "wide", maxlength: 20, placeholder: "Your name", "aria-label": "Your name" });
  const levels = el("div", { class: "levels" });
  for (const [k, t, d] of [["beginner", "Beginner", "New to KeyForge. Start with the tutorial."], ["intermediate", "Intermediate", "I know the rules."], ["advanced", "Advanced", "I've played a lot."]])
    levels.append(el("button", { onclick: (e) => { level = k; [...levels.children].forEach((c) => c.classList.toggle("on", c === e.currentTarget)); } }, el("b", {}, t), el("span", { class: "small dim" }, d)));
  const go = async () => {
    err.textContent = "";
    if (!level) { err.textContent = "Pick a level."; return; }
    try {
      const r = await api("/api/register", { name: name.value, level });
      me = r.me; newCode = r.code; page = level === "beginner" ? "tutorial" : "lobby"; connect();
      if (level === "beginner") tutorial(0); else lobby();
    } catch (e) { err.textContent = e.message; }
  };
  const oldName = el("input", { maxlength: 20, placeholder: "Name", "aria-label": "Name" }), code = el("input", { maxlength: 12, placeholder: "Return code", "aria-label": "Return code" }), err2 = el("div", { class: "err", role: "alert" });
  const back = async () => { try { const r = await api("/api/signin", { name: oldName.value, code: code.value }); me = r.me; page = ""; connect(); } catch (e) { err2.textContent = e.message; } };
  show(el("div", { class: "page" }, header(), el("p", {}, "Play KeyForge against computer opponents. The site works out how good you are (your Elo) by picking the right opponent each game."),
    el("div", { class: "box" }, el("h2", {}, "New here?"), name, el("p", {}, "How well do you know KeyForge?"), levels, btn("Start", go, "primary"), err),
    el("div", { class: "box" }, el("h3", {}, "Been here before?"), el("div", { class: "row" }, oldName, code, btn("Sign in", back)), err2),
    el("p", {}, btn("See the leaderboard", leaderboard, "link"))));
  name.addEventListener("keydown", (e) => { if (e.key === "Enter") go(); });
}

function ratingBox(r) {
  const note = r.games === 0 ? "This is only a starting guess. Play a game!" : r.plus_minus > 150 ? "Still a rough estimate. It gets better with every game." : "A good estimate.";
  return el("div", {}, el("div", { class: "elo" }, String(r.elo)), el("div", { class: "dim" }, `give or take ${r.plus_minus}, from ${r.games} rated game${r.games === 1 ? "" : "s"}`), el("div", { class: "small dim" }, note));
}

function lobby() {
  page = "lobby"; game = null; queue = null; pending = [];
  closeModal(); closeMenu();
  const recent = me.recent || [];
  show(el("div", { class: "page" }, header(el("span", {}, "Hi, " + me.name), btn("Sign out", signOut, "link")),
    newCode ? el("div", { class: "box" }, el("h3", {}, "Save your return code"), el("div", { class: "code" }, newCode), el("p", { class: "small dim" }, "You need it to use your name on another device. It's shown only this once."), btn("I saved it", () => { newCode = null; lobby(); })) : null,
    el("div", { class: "box" }, el("h2", {}, "Your Elo"), ratingBox(me.rating)),
    el("div", { class: "box" }, el("h2", {}, "Play a rated game"), el("p", {}, "You and the bot each get a random deck. The site picks the bot that will teach it the most about your Elo."),
      el("div", { class: "row" }, btn("Play", () => play(false), "primary"), el("span", { class: "dim small", id: "load" }, loadText(status))),
      el("p", { class: "small dim" }, "From turn 4 on, leaving counts as a loss. So does not moving for 5 minutes.")),
    el("div", { class: "box" }, el("h3", {}, "Learn"), el("div", { class: "row" }, btn("Tutorial", () => tutorial(0)), btn("Practice game (not rated)", () => play(true)), btn("Leaderboard", leaderboard))),
    recent.length ? el("div", { class: "box" }, el("h3", {}, "Your last games"), el("table", {}, recent.map((g) => el("tr", {},
      el("td", { class: g.score === 1 ? "win" : g.score === 0 ? "loss" : "dim" }, g.score === 1 ? "Win" : g.score === 0 ? "Loss" : g.score === 0.5 ? "Draw" : "No result"),
      el("td", {}, g.bot ? `${g.bot.name} (${g.bot.elo})` : "?"), el("td", { class: "dim" }, g.rated ? "rated" : "not rated"), el("td", { class: "n dim" }, g.turns + " turns"))))) : null));
}

async function signOut() {
  if (newCode && !confirm("You haven't saved your return code. Without it, you can't use this name again. Sign out anyway?")) return;
  await api("/api/logout", {}); closedByUs = true; if (ws) ws.close(); me = null; newCode = null; welcome();
}

async function leaderboard() {
  page = "leaderboard";
  let d;
  try { d = await api("/api/leaderboard"); } catch (e) { toast(e.message); return; }
  const rows = [...d.players, ...d.bots.map((b) => ({ name: b.name, elo: b.elo, bot: b.blurb }))].sort((a, b) => b.elo - a.elo);
  show(el("div", { class: "page" }, header(btn("Back", () => (me ? lobby() : welcome()))), el("div", { class: "box" }, el("h2", {}, "Leaderboard"),
    el("p", { class: "small dim" }, "Bots are in grey. 1500 is a bot that follows simple rules."),
    el("table", {}, el("tr", {}, el("th", {}, "Player"), el("th", { class: "n" }, "Elo"), el("th", { class: "n" }, "Give or take"), el("th", { class: "n" }, "Games")),
      rows.map((r) => el("tr", { class: r.bot ? "bot" : me && r.name === me.name ? "me" : "" }, el("td", {}, r.name + (r.bot ? ": " + r.bot : "")), el("td", { class: "n" }, String(r.elo)), el("td", { class: "n" }, r.bot ? "" : String(r.plus_minus)), el("td", { class: "n" }, r.bot ? "" : String(r.games))))))));
}

function queuePage() {
  page = "queue";
  show(el("div", { class: "page" }, header(), el("div", { class: "box" }, el("h2", {}, queue ? (queue.place === 1 ? "You're next in line" : `You're number ${queue.place} in line`) : "Finding your game..."),
    el("p", {}, "Your game starts by itself when there's room. Keep this page open."),
    el("p", { class: "dim small" }, queue ? loadText(queue.status) : ""),
    btn("Leave the line", () => send({ type: "unqueue" })))));
}

function tutorial(i) {
  page = "tutorial"; closeModal();
  const L = window.LESSONS[i], last = i === window.LESSONS.length - 1;
  const fb = el("p", { class: "small", role: "status" });
  const next = btn(last ? "Finish" : "Next", async () => {
    if (!last) return tutorial(i + 1);
    try { await api("/api/tutorial_done", {}); me.tutorial_done = true; } catch (e) { /* not important */ }
    tutorialEnd();
  }, "primary", { disabled: true });
  const answers = el("div", {}, L.a.map((t, k) => btn(t, (e) => {
    e.currentTarget.classList.add(k === L.ok ? "right" : "wrong");
    fb.textContent = k === L.ok ? "Right! " + L.why : "Not quite. Try again.";
    if (k === L.ok) next.disabled = false;
  })));
  show(el("div", { class: "page" }, header(btn("Skip the tutorial", lobby, "link")),
    el("div", { class: "meter" }, el("i", { style: `width:${(100 * (i + 1)) / window.LESSONS.length}%` })), el("p", { class: "small dim" }, `Lesson ${i + 1} of ${window.LESSONS.length}`),
    el("div", { class: "box" }, el("h2", {}, L.title), el("div", { class: L.card ? "lesson" : "" }, el("div", { html: L.html }),
      L.card ? el("div", { class: "pic" }, el("button", { class: "card", onclick: () => zoom(L.card), "aria-label": "Look at " + L.card }, el("img", { src: art(L.card), alt: L.card })), el("span", { class: "small dim" }, "Click to enlarge")) : null),
      el("div", { class: "quiz" }, el("b", {}, L.q), answers, fb)),
    el("div", { class: "row" }, i ? btn("Back", () => tutorial(i - 1)) : null, next)));
  window.scrollTo(0, 0);
}
function tutorialEnd() {
  show(el("div", { class: "page" }, header(), el("div", { class: "box" }, el("h2", {}, "You know the rules!"), el("p", {}, "Try a practice game next. It's against our weakest bot, with hints, and it doesn't count."),
    el("div", { class: "row" }, btn("Practice game", () => play(true), "primary"), btn("Go to the main page", lobby)))));
}

function play(tut) { queue = null; game = null; pending = []; queuePage(); send({ type: "play", tutorial: tut }); }

// ---------------------------------------------------------------- connection
function send(m) { if (ws && ws.readyState === 1) ws.send(JSON.stringify(m)); else toast("Not connected. Trying again..."); }
function connect() {
  closedByUs = false;
  if (ws) { ws.onclose = null; ws.onmessage = null; ws.close(); }
  ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws");
  ws.onopen = () => { reconnectDelay = 800; };
  ws.onmessage = (e) => handle(JSON.parse(e.data));
  ws.onclose = () => { if (!closedByUs && me) { toast("Connection lost. Reconnecting..."); setTimeout(connect, reconnectDelay); reconnectDelay = Math.min(10000, reconnectDelay * 2); } };
}
function handle(m) {
  if (m.status) { status = m.status; const l = $("load"); if (l) l.textContent = loadText(status); }
  if (m.type === "lobby") {
    me = m.me;
    if (["", "lobby", "queue"].includes(page) || (page === "game" && !$("modal").childElementCount)) lobby();
  } else if (m.type === "queue") { queue = m; if (page === "queue" || page === "") queuePage(); }
  else if (m.type === "notice") toast(m.text);
  else if (m.type === "game" || m.type === "over") { pending.push(m); pump(); }
}
// Bot moves are shown one at a time so they can be followed.
async function pump() {
  if (pumping) return;
  pumping = true;
  while (pending.length) {
    const m = pending.shift();
    if (m.type === "game") {
      if (!game || game.id !== m.id || m.log_from === 0) { game = { id: m.id, log: [], decks: null }; lastPick = ""; }
      Object.assign(game, { bot: m.bot, rated: m.rated, thinking: m.thinking, decision: m.decision });
      if (m.board) game.board = m.board;
      if (m.decks) game.decks = m.decks;
      game.log = game.log.slice(0, m.log_from).concat(m.log);
      picks = []; lastPick = ""; closeMenu(); closeModal();
      render();
      if (pending.length && !m.decision && m.log.length) await new Promise((r) => setTimeout(r, 750));
    } else { if (m.board && game) { game.board = m.board; game.decision = null; game.thinking = false; game.board.over = true; render(); } gameOver(m); }
  }
  pumping = false;
}

function gameOver(m) {
  me = { ...me, rating: m.after };
  const won = m.score === 1, title = m.score === null ? "No result" : won ? "You win!" : m.score === 0 ? "You lose" : "It's a draw";
  const reason = { "3 keys": won ? "You forged 3 keys." : "Your opponent forged 3 keys.", left: "You left the game.", idle: "You didn't move for 5 minutes.", "turn limit": "The game reached 200 turns.", crash: "Something broke on our side. Sorry! This game doesn't count." }[m.reason] || "";
  const d = m.after.elo - m.before.elo, change = d === 0 ? "Your Elo stayed the same." : `Your Elo went ${d > 0 ? "up" : "down"} by ${Math.abs(d)}.`;
  const toLobby = () => { closeModal(); page = "lobby"; send({ type: "lobby" }); };
  openModal(el("div", { class: "box" }, el("h2", {}, title), el("p", {}, reason), el("p", {}, `Your opponent was ${m.bot.name} (Elo ${m.bot.elo}). It ${m.bot.blurb.startsWith("a ") ? "is " : ""}${m.bot.blurb}.`),
    m.rated ? el("div", {}, ratingBox(m.after), el("p", {}, change)) : el("p", { class: "dim" }, "This game didn't change your Elo."),
    el("div", { class: "row" }, btn("Play a rated game", () => { closeModal(); play(false); }, "primary"), btn("Look at the board", closeModal), btn("Main page", toLobby))), false);
}

// ---------------------------------------------------------------- the board
function optsFor(iid) { const d = game.decision; return d ? d.options.map((o, i) => ({ ...o, i })).filter((o) => o.iid === iid) : []; }
function onBoard(iid) {
  const p = game.board.players, has = (l) => (l || []).some((c) => c.iid === iid);
  return has(p.me.hand) || ["me", "opp"].some((s) => has(p[s].creatures) || has(p[s].artifacts)) || Boolean(game.board.upgrades[iid]);
}
const multiPick = (d) => d.ordered || d.max > 1;
function choose(i) {
  const d = game.decision;
  if (!d || lastPick === game.id + ":" + d.id) return;
  if (d.options[i].end && d.options.length > 1 && armed !== i) { armed = i; render(); return; }
  armed = null;
  if (!multiPick(d)) return submit([i]);
  const at = picks.indexOf(i), most = d.ordered ? d.options.length : d.max;
  if (at >= 0) picks.splice(at, 1); else if (picks.length < most) picks.push(i);
  if (picks.length === most && (d.ordered || d.min === d.max)) return submit(picks);
  render();
}
function submit(list) {
  lastPick = game.id + ":" + game.decision.id;
  send({ type: "pick", id: game.decision.id, picks: list.slice() });
  closeMenu(); closeModal(); game.decision = null; game.thinking = false; picks = []; render();
}
function clickCard(c, ev) {
  const o = game.decision ? optsFor(c.iid) : [];
  if (!o.length) { zoom(c.name, why(c)); return; }
  if (game.decision.kind !== "CHOOSE_ACTION" && o.length === 1) return choose(o[0].i);
  closeMenu();
  const m = el("div", { id: "menu" }, el("b", { class: "small" }, c.name), o.map((x) => btn(x.short, (e) => {
    if (x.confirm && armed !== x.i) { armed = x.i; e.currentTarget.textContent = "Click again to discard"; e.currentTarget.className = "danger"; return; }
    choose(x.i);
  }, x.confirm ? "" : "primary")), btn("Read card", () => { closeMenu(); zoom(c.name, why(c)); }));
  document.body.append(m);
  const r = ev.currentTarget.getBoundingClientRect(), mr = m.getBoundingClientRect();
  const right = r.right + 6 + mr.width < innerWidth;
  m.style.left = Math.max(8, Math.min(innerWidth - mr.width - 8, right ? r.right + 6 : r.left - mr.width - 6)) + "px";
  m.style.top = Math.max(8, Math.min(innerHeight - mr.height - 8, r.top)) + "px";
}
function why(c) { const b = game.decision && game.decision.blocked; return (b && b[c.iid]) || ""; }
function chips(c) {
  const out = [], add = (t, cls = "") => out.push(el("span", { class: "chip " + cls }, t));
  if (c.type === "Creature") {
    add("Power " + (c.power || 0), "p");
    if (c.damage) add("Damage " + c.damage, "d");
    if (c.armor) add("Armor " + Math.max(0, c.armor - (c.armor_used || 0)), "a");
  }
  if (c.aember_captured) add("Æ " + c.aember_captured, "e");
  if (c.aember_stored) add("Æ stored " + c.aember_stored, "e");
  for (const f of c.flags || []) if (f !== "exhausted") add(f[0].toUpperCase() + f.slice(1), f === "stunned" ? "s" : "");
  if (c.hazardous) add("Hazardous " + c.hazardous);
  if (c.assault) add("Assault " + c.assault);
  if (c.under_count) add("Under it: " + c.under_count);
  return out.length ? el("div", { class: "chips" }, out) : null;
}
function cardEl(c, inPlay) {
  const d = game.decision, o = d ? optsFor(c.iid) : [], at = picks.findIndex((i) => o.some((x) => x.i === i)), blocked = why(c);
  const tired = inPlay && (c.flags || []).includes("exhausted");
  const cls = ["card", o.length ? "can" : "", at >= 0 ? "sel" : "", blocked && !o.length ? "no" : "", tired ? "tired" : ""].join(" ");
  const e = el("button", { class: cls, "aria-label": c.name + (tired ? ", exhausted" : "") + (blocked ? ". " + blocked : ""), onclick: (ev) => clickCard(c, ev),
    oncontextmenu: (ev) => { ev.preventDefault(); zoom(c.name, blocked); }, onmouseenter: () => peek(c.name, blocked), onfocus: () => peek(c.name, blocked) },
    el("img", { src: art(c.name), alt: "" }), inPlay ? chips(c) : null, at >= 0 && multiPick(d) ? el("span", { class: "pick" }, String(at + 1)) : null);
  const ups = (c.upgrades || []).map((i) => game.board.upgrades[i]).filter(Boolean);
  return ups.length ? el("div", { class: "host" }, e, el("div", { class: "upg" }, ups.map((u) => cardEl(u, false)))) : e;
}
function peek(name, whyText) {
  const p = $("peek");
  if (p && CARDS[name]) p.replaceChildren(el("img", { src: art(name), alt: name }), el("div", { class: "t" }, whyText ? el("div", { class: "why" }, whyText) : null, fullText(name)));
}
function pileModal(title, cards) {
  openModal(el("div", { class: "box" }, el("h3", {}, title), cards.length ? el("div", { class: "grid" }, cards.map((c) => el("figure", {}, el("button", { class: "card", onclick: () => zoom(c.name), "aria-label": c.name }, el("img", { src: art(c.name), alt: "" })), el("figcaption", {}, c.name)))) : el("p", { class: "dim" }, "Empty."), btn("Close", closeModal)));
}
function decksModal() {
  if (!game.decks) return;
  const one = (t, d) => el("div", {}, el("h3", {}, t), Object.entries(d).map(([h, names]) => {
    const n = {}; names.forEach((x) => (n[x] = (n[x] || 0) + 1));
    return el("div", {}, el("span", { class: "house", style: "background:" + HOUSE[h] }, h), el("p", { class: "small" }, Object.entries(n).map(([x, k]) => btn((k > 1 ? k + "× " : "") + x, () => zoom(x), "link small"))));
  }));
  openModal(el("div", { class: "box" }, one("Your deck", game.decks.me), one("Opponent's deck", game.decks.opp), btn("Close", closeModal)));
}
function hud(side, title) {
  const p = game.board.players[side], mine = side === "me", active = game.board.turn > 0 && game.board.my_turn === mine && !game.board.over;
  const pile = (t, key) => btn(`${t}: ${p[key].length}`, () => pileModal(`${mine ? "Your" : "Opponent's"} ${t.toLowerCase()} pile`, p[key]), "pile");
  return el("div", { class: "hud" + (active ? " on" : "") }, el("b", {}, title), el("span", { class: "keys" }, [0, 1, 2].map((i) => el("span", { class: i < p.keys ? "f" : "" })), `${p.keys} of 3 keys`),
    el("span", { class: "stat" }, el("b", {}, `${p.aember} Æmber`), p.key_cost === 6 ? "" : ` (key costs ${p.key_cost})`), p.chains ? el("span", { class: "stat" }, `${p.chains} chains`) : null,
    p.house && active ? el("span", { class: "house", style: "background:" + HOUSE[p.house] }, p.house) : null, !p.can_forge ? el("span", { class: "loss" }, "Can't forge") : null,
    el("span", { class: "dim small" }, `Deck: ${p.deck}`), pile("Discard", "discard"), p.purged.length ? pile("Purged", "purged") : null,
    mine ? (p.archive.length ? pile("Archive", "archive") : null) : p.archive_count ? el("span", { class: "dim small" }, `Archive: ${p.archive_count}`) : null,
    mine ? null : p.hand ? btn(`Hand (shown): ${p.hand.length}`, () => pileModal("Opponent's hand", p.hand), "pile") : el("span", { class: "backs", title: p.hand_count + " cards in hand" }, Array.from({ length: p.hand_count }, () => el("span", { class: "back" }))));
}
function lane(side) {
  const p = game.board.players[side];
  return el("div", { class: "lane" }, el("div", { class: "grp" }, p.creatures.length ? p.creatures.map((c) => cardEl(c, true)) : el("span", { class: "none" }, "No creatures")), p.artifacts.length ? el("div", { class: "grp" }, p.artifacts.map((c) => cardEl(c, true))) : null);
}
function promptBar() {
  const d = game.decision, bar = el("div", { id: "prompt", class: d ? "mine" : "" });
  if (!d) {
    if (game.board.over) bar.append("Game over", btn("Main page", () => { page = "lobby"; send({ type: "lobby" }); }));
    else bar.append(el("span", { class: "dots" }, game.thinking ? "Your opponent is thinking" : "One moment"));
    return bar;
  }
  const multi = multiPick(d);
  let q = { CHOOSE_ACTION: d.options.length === 1 ? "Nothing left to do. End your turn." : "Your turn: click a glowing card", CHOOSE_HOUSE: "Choose your house for this turn", MULLIGAN: "Keep this hand, or draw a new one?", TAKE_ARCHIVE: "Take your archived cards into your hand?" }[d.kind] || d.prompt;
  if (d.source && !q.startsWith(d.source)) q = `${d.source}: ${q}`;
  if (multi) q += ` (${picks.length} of ${d.ordered ? d.options.length : d.max} chosen)`;
  bar.append(el("span", { class: "q" }, q));
  const loose = d.options.map((o, i) => ({ ...o, i })).filter((o) => d.ordered || o.iid == null || !onBoard(o.iid));
  const asCards = loose.length > 0 && loose.every((o) => o.name) && !d.ordered && new Set(loose.map((o) => o.iid)).size === loose.length;
  if (asCards) bar.append(btn(`Show ${loose.length} card${loose.length === 1 ? "" : "s"}`, () => cardChoice(loose), "primary"));
  else for (const o of loose) {
    const at = picks.indexOf(o.i);
    const label = armed === o.i ? "Click again to end turn" : (d.ordered && at >= 0 ? at + 1 + ". " : "") + o.label;
    bar.append(btn(o.detail ? `${label} (${o.detail})` : label, () => choose(o.i), armed === o.i ? "danger" : at >= 0 || (o.end && d.options.length === 1) || (d.kind === "MULLIGAN" && o.label.startsWith("Keep")) ? "primary" : "", o.house ? { style: `border:2px solid ${HOUSE[o.house]}` } : {}));
  }
  if (multi && picks.length) bar.append(btn("Undo", () => { picks.pop(); render(); }));
  if (multi && !d.ordered) bar.append(btn(picks.length || d.min ? "Confirm" : "Choose none", () => submit(picks), "primary", { disabled: picks.length < d.min }));
  else if (d.multi && !d.ordered && d.min === 0) bar.append(btn("Choose none", () => submit([])));
  if (asCards && !game.shownFor) { game.shownFor = d.id; setTimeout(() => { if (game && game.decision === d) cardChoice(loose); }, 60); }
  return bar;
}
function cardChoice(loose) {
  const d = game.decision;
  if (!d) return;
  openModal(el("div", { class: "box" }, el("h3", {}, d.prompt + (d.max > 1 ? ` (${picks.length} of ${d.max} chosen)` : "")), el("div", { class: "grid" }, loose.map((o) => el("figure", {}, el("button", { class: "card can" + (picks.includes(o.i) ? " sel" : ""), "aria-label": o.name,
      onclick: () => { choose(o.i); if (game.decision === d) cardChoice(loose); }, oncontextmenu: (e) => { e.preventDefault(); zoom(o.name); } }, el("img", { src: art(o.name), alt: "" })), el("figcaption", {}, o.name)))),
    el("div", { class: "row" }, d.max > 1 ? btn(picks.length || d.min ? "Confirm" : "Choose none", () => submit(picks), "primary", { disabled: picks.length < d.min }) : d.min === 0 ? btn("Choose none", () => submit([])) : null, btn("Look at the board", closeModal))));
}
function render() {
  page = "game";
  if (!game || !game.board) { show(el("div", { class: "page" }, el("h2", { class: "dots" }, "Shuffling"))); return; }
  const d = game.decision, p = game.board.players;
  if (!d || game.shownFor !== d.id) game.shownFor = null;
  const log = $("log"), stick = !log || log.scrollHeight - log.scrollTop - log.clientHeight < 60, logAt = log ? log.scrollTop : 0;
  const keep = $("peek") ? [...$("peek").childNodes] : [], oldHand = document.querySelector(".hand"), handAt = oldHand ? oldHand.scrollLeft : 0;
  const tab = $("table"), tabAt = tab ? tab.scrollTop : 0;
  const hint = !game.rated && d && window.COACH[d.kind];
  show(el("div", { id: "game" },
    el("div", { id: "table" }, hud("opp", `${game.bot.name} (Elo ${game.bot.elo})`), lane("opp"), promptBar(), hint ? el("div", { class: "coach" }, el("b", {}, "Hint: "), hint) : null, lane("me"), hud("me", "You"),
      el("div", { class: "hand" }, p.me.hand.map((c) => cardEl(c, false)))),
    el("div", { id: "side" }, el("div", { id: "peek" }, keep.length ? keep : el("p", { class: "dim small" }, "Point at a card to see it here. Right-click to enlarge it.")),
      el("div", { id: "log", role: "log" }, game.log.map((l) => el("div", { class: l.c }, l.t))),
      el("div", { class: "row" }, btn("Decklists", decksModal), btn("How to play", helpModal), game.board.over ? null : btn("Leave", leaveModal)))));
  const nl = $("log"); nl.scrollTop = stick ? nl.scrollHeight : logAt;
  document.querySelector(".hand").scrollLeft = handAt; $("table").scrollTop = tabAt;
}
function helpModal() { openModal(el("div", { class: "box" }, el("h2", {}, "How to play"), window.LESSONS.map((l) => el("details", {}, el("summary", {}, l.title), el("div", { html: l.html }))), btn("Close", closeModal))); }
function leaveModal() {
  const counts = game.rated && game.board.turn >= 4;
  openModal(el("div", { class: "box" }, el("h3", {}, "Leave this game?"), el("p", {}, counts ? "This counts as a loss." : "This won't change your Elo."), el("div", { class: "row" }, btn("Leave", () => { closeModal(); send({ type: "leave" }); }, "danger"), btn("Keep playing", closeModal))));
}

(async function start() {
  try {
    CARDS = await api("/api/cards");
    const r = await api("/api/me");
    me = r.me; status = r.status;
    if (me) connect(); else welcome();
  } catch (e) { show(el("div", { class: "page" }, el("h2", {}, "The site isn't answering"), el("p", {}, "Please try again in a minute."))); }
})();
