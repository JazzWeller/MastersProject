"use strict";
const $ = (id) => document.getElementById(id), app = $("app");
const HOUSE = { Brobnar: "#d9622b", Dis: "#d0246e", Logos: "#2f9bd6", Mars: "#c0392b", Sanctum: "#d4af37", Shadows: "#4e9c6b", Untamed: "#5b8c3a" };
let CARDS = {}, me = null, status = {}, ws = null, game = null, queue = null, page = "", picks = [], armed = null;
let pending = [], pumping = false, closedByUs = false, lastPick = "", reconnectDelay = 800, away = null, lostSince = 0;
let guidePage = 0, guideSeen = {}; // the tutorial: which page of the guide is showing, and the steps already read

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
document.addEventListener("click", (e) => { const m = $("menu"); if (m && !m.contains(e.target) && !e.target.closest(".card, .tok")) closeMenu(); });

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
      me = r.me; page = level === "beginner" ? "tutorial" : "lobby"; connect();
      if (level === "beginner") tutorial(); else lobby();
    } catch (e) { err.textContent = e.message; }
  };
  const oldName = el("input", { maxlength: 20, placeholder: "Your name", "aria-label": "Your name from last time" }), err2 = el("div", { class: "err", role: "alert" });
  const back = async () => { try { const r = await api("/api/signin", { name: oldName.value }); me = r.me; page = ""; connect(); } catch (e) { err2.textContent = e.message; } };
  show(el("div", { class: "page" }, header(), el("p", {}, "Play KeyForge against computer opponents. The site works out how good you are (your Elo) by picking the right opponent each game."),
    el("div", { class: "box" }, el("h2", {}, "New here?"), name, el("p", {}, "How well do you know KeyForge?"), levels, btn("Start", go, "primary"), err),
    el("div", { class: "box" }, el("h3", {}, "Been here before?"), el("div", { class: "row" }, oldName, btn("Sign in", back)), err2),
    el("p", {}, btn("See the leaderboard", leaderboard, "link"))));
  name.addEventListener("keydown", (e) => { if (e.key === "Enter") go(); });
  oldName.addEventListener("keydown", (e) => { if (e.key === "Enter") back(); });
}

function ratingBox(r) {
  const note = r.games === 0 ? "This is only a starting guess. Play a game!" : r.plus_minus > 150 ? "Still a rough estimate. It gets better with every game." : "A good estimate.";
  return el("div", {}, el("div", { class: "elo" }, String(r.elo)), el("div", { class: "dim" }, `give or take ${r.plus_minus}, from ${r.games} rated game${r.games === 1 ? "" : "s"}`), el("div", { class: "small dim" }, note));
}

function lobby() {
  page = "lobby"; game = null; queue = null; pending = []; Table.forget();
  closeModal(); closeMenu();
  const recent = me.recent || [];
  show(el("div", { class: "page" }, header(el("span", {}, "Hi, " + me.name), btn("Sign out", signOut, "link")),
    el("div", { class: "box" }, el("h2", {}, "Your Elo"), ratingBox(me.rating)),
    el("div", { class: "box" }, el("h2", {}, me.rematch ? "Play your rematch" : "Play a rated game"),
      el("p", {}, me.rematch ? `Against ${me.rematch.name} again, with the two decks from your last game swapped. Over the pair, the luck of the decks cancels out.`
        : "You and the bot each get a real deck, the two of similar strength (SAS). Then comes a rematch with the decks swapped, so the luck of the decks cancels out. The site picks the bot that will teach it the most about your Elo."),
      el("div", { class: "row" }, btn(me.rematch ? "Play the rematch" : "Play", () => play("rated"), "primary"), el("span", { class: "dim small", id: "load" }, loadText(status))),
      el("p", { class: "small dim" }, "From turn 4 on, leaving counts as a loss. So does not moving for 5 minutes.")),
    el("div", { class: "box" }, el("h3", {}, "Learn"), el("div", { class: "row" }, btn("Tutorial", tutorial), btn("Practice game (not rated)", () => play("practice")), btn("Leaderboard", leaderboard))),
    recent.length ? el("div", { class: "box" }, el("h3", {}, "Your last games"), el("table", {}, recent.map((g) => el("tr", {},
      el("td", { class: g.score === 1 ? "win" : g.score === 0 ? "loss" : "dim" }, g.score === 1 ? "Win" : g.score === 0 ? "Loss" : g.score === 0.5 ? "Draw" : "No result"),
      el("td", {}, g.bot ? `${g.bot.name} (${g.bot.elo})` : "?"), el("td", { class: "dim" }, g.rated ? "rated" : "not rated"), el("td", { class: "n dim" }, g.turns + " turns"))))) : null));
}

async function signOut() {
  await api("/api/logout", {}); closedByUs = true; if (ws) ws.close(); me = null; welcome();
}

async function leaderboard() {
  page = "leaderboard";
  let d;
  try { d = await api("/api/leaderboard"); } catch (e) { toast(e.message); return; }
  const rows = [...d.players, ...d.bots.map((b) => ({ name: b.name, elo: b.elo, bot: b.blurb }))].sort((a, b) => b.elo - a.elo);
  show(el("div", { class: "page" }, header(btn("Back", () => (me ? lobby() : welcome()))), el("div", { class: "box" }, el("h2", {}, "Leaderboard"),
    el("p", { class: "small dim" }, "Bots are in grey. 0 is Guard, a bot that follows simple rules. Below 0 means weaker than Guard."),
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

function tutorial() {
  page = "tutorial"; closeModal();
  show(el("div", { class: "page" }, header(btn("Skip the tutorial", lobby, "link")),
    el("div", { class: "box" }, el("h2", {}, "Learn by playing"),
      el("p", {}, "The tutorial is a short game against a bot, with set cards. A guide on the table explains each step and tells you what to click, and you'll win by forging your third key."),
      el("p", {}, "It takes about 10 minutes and doesn't count for your Elo."),
      el("div", { class: "row" }, btn("Start the tutorial", () => play("guided"), "primary"), btn("Skip it", lobby)))));
  window.scrollTo(0, 0);
}

function play(mode) { queue = null; game = null; pending = []; queuePage(); send({ type: "play", mode }); }

// ---------------------------------------------------------------- connection
function send(m) { if (ws && ws.readyState === 1) ws.send(JSON.stringify(m)); else toast("Not connected. Trying again..."); }
function connect() {
  closedByUs = false;
  if (ws) { ws.onclose = null; ws.onmessage = null; ws.close(); }
  ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws");
  ws.onopen = () => { reconnectDelay = 800; lostSince = 0; };
  ws.onmessage = (e) => handle(JSON.parse(e.data));
  ws.onclose = () => {
    if (closedByUs || !me) return;
    lostSince = lostSince || Date.now();
    if (away && Date.now() - lostSince > 15000) { goAway(); return; } // the site restarted at a new address: the fixed page knows it
    toast("Connection lost. Reconnecting..."); setTimeout(connect, reconnectDelay); reconnectDelay = Math.min(10000, reconnectDelay * 2);
  };
}
function goAway() {
  closedByUs = true;
  show(el("div", { class: "page" }, el("h2", {}, "The site is restarting"), el("p", {}, "Taking you to its new address...")));
  setTimeout(() => location.replace(away), 600);
}
function handle(m) {
  if (m.status) { status = m.status; const l = $("load"); if (l) l.textContent = loadText(status); }
  if (m.type === "lobby") {
    me = m.me;
    if (["", "lobby", "queue"].includes(page) || (page === "game" && !$("modal").childElementCount)) lobby();
  } else if (m.type === "queue") { queue = m; if (page === "queue" || page === "") queuePage(); }
  else if (m.type === "notice") toast(m.text);
  else if (m.type === "moved") { away = m.url; goAway(); }
  else if (m.type === "game" || m.type === "over") { pending.push(m); pump(); }
}
// Updates are shown one at a time: each waits until the one before has finished moving.
async function pump() {
  if (pumping) return;
  pumping = true;
  while (pending.length) {
    const m = pending.shift();
    if (m.type === "game") {
      const prev = game && game.id === m.id && m.log_from > 0 ? game.board : null;
      if (!game || game.id !== m.id || m.log_from === 0) { game = { id: m.id, log: [], decks: null }; lastPick = ""; if (!prev) Table.forget(); }
      if (game.id !== guideSeen.game) guideSeen = { game: game.id };
      Object.assign(game, { bot: m.bot, rated: m.rated, guided: m.guided, thinking: m.thinking, decision: m.decision });
      const g = m.decision && m.decision.guide;
      if (g) { guidePage = guideSeen[g.key] ? g.pages.length - 1 : 0; guideSeen[g.key] = true; game.lastGuide = g; }
      if (m.board) game.board = m.board;
      if (m.decks) game.decks = m.decks;
      game.log = game.log.slice(0, m.log_from).concat(m.log);
      picks = []; lastPick = ""; armed = null; closeMenu(); closeModal();
      await Table.show(m.events || [], pending.length, prev);
    } else {
      if (m.board && game) {
        const prev = game.board;
        game.board = m.board; game.decision = null; game.thinking = false; game.board.over = true;
        await Table.show([], 0, prev);
        if (m.score === 1) { Table.confetti(); await new Promise((r) => setTimeout(r, 1200)); }
      }
      gameOver(m);
    }
  }
  pumping = false;
}

function gameOver(m) {
  me = { ...me, rating: m.after };
  if (m.reason === "bug" && m.bug) return bugReport(m);
  if (m.guided) return tutorialOver(m);
  const won = m.score === 1, title = m.score === null ? "No result" : won ? "You win!" : m.score === 0 ? "You lose" : "It's a draw";
  const reason = { "3 keys": won ? "You forged 3 keys." : "Your opponent forged 3 keys.", left: won || m.score === null ? "You left the game." : "You left the game, and your opponent won on its next turn.", idle: "You didn't move for 5 minutes." + (m.score === 0 ? " Your opponent won on its next turn." : ""), "turn limit": "The game reached 200 turns.", crash: "Something broke on our side. Sorry! This game doesn't count." }[m.reason] || "";
  const d = m.after.elo - m.before.elo, change = d === 0 ? "Your Elo stayed the same." : `Your Elo went ${d > 0 ? "up" : "down"} by ${Math.abs(d)}.`;
  const toLobby = () => { closeModal(); page = "lobby"; send({ type: "lobby" }); };
  const next = m.rematch_next ? el("p", {}, `Next comes the rematch: ${m.bot.name} again, with the decks swapped.`) : null;
  openModal(el("div", { class: "box" }, el("h2", {}, title), el("p", {}, reason), el("p", {}, `Your opponent was ${m.bot.name} (Elo ${m.bot.elo}). It ${m.bot.blurb.startsWith("a ") ? "is " : ""}${m.bot.blurb}.`),
    m.rated ? el("div", {}, ratingBox(m.after), el("p", {}, change)) : el("p", { class: "dim" }, "This game didn't change your Elo."), next,
    el("div", { class: "row" }, btn(m.rematch_next ? "Play the rematch" : "Play a rated game", () => { closeModal(); play("rated"); }, "primary"), btn("Look at the board", closeModal), btn("Main page", toLobby))), false);
}

function tutorialOver(m) {
  const won = m.score === 1, toLobby = () => { closeModal(); page = "lobby"; send({ type: "lobby" }); };
  if (won) me = { ...me, tutorial_done: true };
  openModal(el("div", { class: "box" }, el("h2", {}, won ? "You won your first game!" : "Tutorial stopped"),
    won ? el("div", { html: `<p>You forged 3 keys. Now you know the heart of KeyForge:</p><ul><li>Choose a house each turn, and play and use only that house.</li>
      <li>Reap to collect Æmber, and fight when it destroys something dangerous.</li><li>Keys are forged by themselves at the start of your turn, once you have 6 Æmber.</li>
      <li>When your opponent reaches 6, take some away before your turn ends.</li></ul><p>Next, try a practice game against our weakest bot, with hints. It doesn't count for your Elo.</p>` })
      : el("p", {}, "You can start the tutorial again from the main page."),
    el("div", { class: "row" }, won ? btn("Practice game", () => { closeModal(); play("practice"); }, "primary") : btn("Start again", () => { closeModal(); play("guided"); }, "primary"),
      btn("Play a rated game", () => { closeModal(); play("rated"); }), btn("Main page", toLobby))), false);
}

// ---------------------------------------------------------------- the board
// The tutorial allows only the move its guide asks for, and only once the guide's last page is showing.
const guideReady = (d) => !d || !d.guide || guidePage >= d.guide.pages.length - 1;
const live = (d, i) => !d || !d.guide || (guideReady(d) && d.guide.allow.includes(i));
function optsFor(iid) { const d = game.decision; return d ? d.options.map((o, i) => ({ ...o, i })).filter((o) => o.iid === iid && live(d, o.i)) : []; }
function onBoard(iid) {
  const p = game.board.players, has = (l) => (l || []).some((c) => c.iid === iid);
  return has(p.me.hand) || ["me", "opp"].some((s) => has(p[s].creatures) || has(p[s].artifacts)) || Boolean(game.board.upgrades[iid]);
}
const multiPick = (d) => d.ordered || d.max > 1;
function choose(i) {
  const d = game.decision;
  if (!d || lastPick === game.id + ":" + d.id) return;
  if (d.options[i].iid != null) game.lastCard = d.options[i].iid;
  if (d.options[i].end && d.options.filter((o, j) => live(d, j)).length > 1 && armed !== i) { armed = i; render(); return; }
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
function pileModal(title, cards) {
  openModal(el("div", { class: "box" }, el("h3", {}, title), cards.length ? el("div", { class: "grid" }, cards.map((c) => el("figure", {}, el("button", { class: "card", onclick: () => zoom(c.name), "aria-label": c.name }, el("img", { src: art(c.name), alt: "" })), el("figcaption", {}, c.name)))) : el("p", { class: "dim" }, "Empty."), btn("Close", closeModal)));
}
function decksModal() {
  if (!game.decks) return;
  const one = (t, d) => el("div", {}, el("h3", {}, t), Object.entries(d).map(([h, names]) => {
    const n = {}; names.forEach((x) => (n[x] = (n[x] || 0) + 1));
    return el("div", {}, el("span", { class: "house", style: "background:" + HOUSE[h] }, h), el("p", { class: "small" }, Object.entries(n).map(([x, k]) => btn((k > 1 ? k + "× " : "") + x, () => zoom(x), "link small"))));
  }));
  const nm = game.decks.names || {};
  const title = (t, s) => (nm[s] ? `${t}: ${nm[s].name} (SAS ${nm[s].sas})` : t);
  openModal(el("div", { class: "box" }, one(title("Your deck", "me"), game.decks.me), one(title("Opponent's deck", "opp"), game.decks.opp),
    game.decks.credit ? el("p", { class: "small dim" }, game.decks.credit + ".") : null, btn("Close", closeModal)));
}
function cardChoice(loose) {
  const d = game.decision;
  if (!d) return;
  openModal(el("div", { class: "box" }, el("h3", {}, d.prompt + (d.max > 1 ? ` (${picks.length} of ${d.max} chosen)` : "")), el("div", { class: "grid" }, loose.map((o) => el("figure", {}, el("button", { class: "card can" + (picks.includes(o.i) ? " sel" : ""), "aria-label": o.name,
      onclick: () => { choose(o.i); if (game.decision === d) cardChoice(loose); }, oncontextmenu: (e) => { e.preventDefault(); zoom(o.name); } }, el("img", { src: art(o.name), alt: "" })), el("figcaption", {}, o.name)))),
    el("div", { class: "row" }, d.max > 1 ? btn(picks.length || d.min ? "Confirm" : "Choose none", () => submit(picks), "primary", { disabled: picks.length < d.min }) : d.min === 0 ? btn("Choose none", () => submit([])) : null, btn("Look at the board", closeModal))));
}
const render = () => Table.ui();
function helpModal() { openModal(el("div", { class: "box" }, el("h2", {}, "How to play"), window.LESSONS.map((l) => el("details", {}, el("summary", {}, l.title), el("div", { html: l.html }))), btn("Close", closeModal))); }
function leaveModal() {
  const text = game.guided ? "You can start it again from the main page." : game.rated
    ? "Leaving ends your turn. If your opponent wins on its next turn, this counts as a loss; if not, it won't change your Elo."
    : "This won't change your Elo.";
  const leave = () => { closeModal(); send({ type: "leave" }); if (!game.guided) { game.decision = null; game.thinking = true; render(); } };
  openModal(el("div", { class: "box" }, el("h3", {}, game.guided ? "Leave the tutorial?" : "Leave this game?"),
    el("p", {}, text), el("div", { class: "row" }, btn("Leave", leave, "danger"), btn("Keep playing", closeModal))));
}

function bugModal() {
  openModal(el("div", { class: "box" }, el("h3", {}, "Report a bug?"),
    el("p", {}, "The game stops here and is saved exactly as it is now, so we can look at it. It won't count for your Elo" + (game.guided ? "." : ", win or lose.")),
    el("p", {}, "Then you can tell us what went wrong."),
    el("div", { class: "row" }, btn("Stop and report", () => { closeModal(); send({ type: "bug" }); }, "danger"), btn("Keep playing", closeModal))));
}
function bugReport(m) {
  const text = el("textarea", { class: "wide", rows: 7, maxlength: 4000, placeholder: "What happened, and what did you expect instead? For example: which card, what you clicked, and what the rules say should happen.", "aria-label": "What went wrong" });
  const err = el("div", { class: "err", role: "alert" });
  const toLobby = () => { closeModal(); page = "lobby"; send({ type: "lobby" }); };
  const sendIt = () => {
    if (!text.value.trim()) { err.textContent = "Please write a few words about the problem."; return; }
    send({ type: "bug_text", id: m.bug, text: text.value }); if (game) game.bugReport = null; toLobby();
  };
  openModal(el("div", { class: "box" }, el("h2", {}, "Report a bug"),
    el("p", {}, "The game is saved as it was when you pressed the button. It doesn't count for your Elo."),
    text, err,
    el("div", { class: "row" }, btn("Send report", sendIt, "primary"), btn("Look at the board", () => { closeModal(); if (game) { game.bugReport = m; Table.ui(); } }), btn("Skip", toLobby))), false);
  setTimeout(() => text.focus(), 50);
}

(async function start() {
  try {
    CARDS = await api("/api/cards");
    const r = await api("/api/me");
    me = r.me; status = r.status; away = r.away || null;
    if (me) connect(); else welcome();
  } catch (e) { show(el("div", { class: "page" }, el("h2", {}, "The site isn't answering"), el("p", {}, "Please try again in a minute."))); }
})();
