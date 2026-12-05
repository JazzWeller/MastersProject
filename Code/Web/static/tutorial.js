// The rules in short, for the Help button in a game. (The tutorial itself is a guided game: webplay/guided.py.)
"use strict";
window.LESSONS = [
  { title: "The goal: forge 3 keys",
    html: `<p>KeyForge is a card game for two players. <b>The first player to forge 3 keys wins.</b></p>
      <ul><li>You pay for keys with <b>Æmber</b> (say "amber").</li><li>A key normally costs <b>6 Æmber</b>.</li>
      <li>You forge at the <b>start of your turn</b>, if you have enough. It happens by itself.</li></ul>
      <p>There is no life total. You can't attack the other player directly. It's a race to 3 keys.</p>` },
  { title: "Your deck and its houses",
    html: `<p>Every deck has <b>36 cards from 3 houses</b>: 12 cards from each. There are 7 houses in this set.</p>
      <p>The symbol in a card's top left corner shows its house.</p>
      <p>On this site, both players get a <b>real deck</b> each game, the two of about the same strength. You can look at both decklists at any time.</p>` },
  { title: "Choose a house each turn",
    html: `<p>This is the heart of KeyForge. Each turn you <b>choose one of your three houses</b>.</p>
      <ul><li>This turn you may only play, use, or discard cards <b>of that house</b>.</li>
      <li>You may play <b>as many as you like</b>. Cards are free to play!</li></ul>
      <p>So pick the house that lets you do the most right now. Check your hand and your cards in play.</p>` },
  { title: "The four kinds of cards",
    html: `<ul><li><b>Creatures</b> stay in play. They collect Æmber and fight.</li><li><b>Artifacts</b> stay in play and have special uses.</li>
      <li><b>Actions</b> do something once, then go to your discard pile.</li><li><b>Upgrades</b> attach to a creature and change it.</li></ul>
      <p><b>Free Æmber:</b> some cards show amber drops on their left side. When you play the card, you gain 1 Æmber for each drop. Virtuous Works gives you 3!</p>` },
  { title: "Playing creatures",
    html: `<p>Your creatures stand in a line, called the <b>battleline</b>. A new creature goes on the <b>left or right end</b>. The two ends are called <b>flanks</b>.</p>
      <p>A creature enters play <b>exhausted</b> (tilted on this site). It must wait until your next turn to do anything.</p>
      <p><b>Power:</b> if a creature takes this much damage, it's destroyed.<br><b>Armor:</b> blocks this much damage each turn.</p>
      <p>On this site, both numbers are shown on each creature in play.</p>` },
  { title: "Using a creature: reap or fight",
    html: `<p>Each turn, a ready creature <b>of your chosen house</b> can do one of these. Then it's exhausted.</p>
      <ul><li><b>Reap:</b> gain 1 Æmber. Simple and strong!</li><li><b>Fight:</b> pick an enemy creature. Each one deals damage equal to its power to the other.</li>
      <li><b>Action:</b> use the "Action:" ability printed on it, if it has one.</li></ul>
      <p>Damage stays on a creature until it's healed or destroyed.</p>` },
  { title: "Special words on creatures",
    html: `<ul><li><b>Skirmish:</b> takes no damage back when it attacks.</li><li><b>Elusive:</b> the first time it's attacked each turn, neither creature is hurt.</li>
      <li><b>Taunt:</b> the creatures next to it can't be attacked, unless they have Taunt too.</li><li><b>Poison:</b> any fight damage it deals destroys the other creature.</li>
      <li><b>Assault:</b> deals extra damage just before it attacks.</li><li><b>Hazardous:</b> deals extra damage just before it's attacked.</li>
      <li><b>Stunned:</b> the next time it's used, it only loses the stun.</li></ul>
      <p>You don't need to memorize these. Right-click any card to read it.</p>` },
  { title: "Taking Æmber: steal and capture",
    html: `<ul><li><b>Steal:</b> move Æmber from your opponent to you.</li><li><b>Capture:</b> put your opponent's Æmber on one of your creatures. They can't spend it there.
      If that creature leaves play, they get it back.</li></ul>
      <p><b>Watch for 6!</b> If your opponent has 6 Æmber or more, they forge a key next turn. Try to take some before you end your turn.</p>` },
  { title: "Ending your turn",
    html: `<p>You may <b>discard</b> cards of your chosen house that you don't want. That makes room for new ones.</p>
      <p>When you end your turn:</p><ul><li>All your cards get <b>ready</b> again.</li><li>You draw until you hold <b>6 cards</b>.</li></ul>
      <p><b>Archive:</b> a face-down pile for later. After choosing a house, you may take the whole pile into your hand.</p>
      <p><b>Chains:</b> some strong cards give you chains. While you have them, you draw fewer cards.</p>` },
  { title: "The first turn",
    html: `<p>Whoever goes first starts with <b>7 cards</b>. The other player starts with <b>6</b>.</p>
      <ul><li>Don't like your first hand? You may <b>mulligan</b> once: shuffle it back and draw one fewer card.</li>
      <li>On the very first turn, the first player may play or discard <b>only one card</b>.</li></ul>
      <p>That's all you need. Tips for your first game:</p>
      <ul><li>Pick the house with the most cards you can use.</li><li>Reap often. Fight when it removes a dangerous creature.</li><li>Keep an eye on both Æmber totals.</li></ul>` },
];
// Hints shown in the practice game, by the kind of choice.
window.COACH = {
  MULLIGAN: "Look for several cards of the same house. Most hands are worth keeping.",
  CHOOSE_HOUSE: "Pick the house that lets you do the most. Count your cards in hand plus your ready cards in play.",
  TAKE_ARCHIVE: "Taking your archive is usually good. You get those cards back.",
  CHOOSE_ACTION: "Glowing cards can be used now. Play creatures and cards with free Æmber, and reap with ready creatures. End your turn when nothing useful is left.",
  CHOOSE_FLANK: "Choose which end of your line the creature joins.",
  CHOOSE_CARDS: "Pick what this effect should hit. Read the question carefully: it may help the card or hurt it.",
  CHOOSE_HOUSE_FOR_EFFECT: "Pick a house for this card's effect.",
  ORDER_EFFECTS: "Several things happen at once. Pick the order.",
  YES_NO: "This is optional. Choose Yes to use it.",
  CHOOSE_MODE: "This card offers a choice. Pick one.",
  CHOOSE_NUMBER: "Pick a number for this card's effect.",
};
