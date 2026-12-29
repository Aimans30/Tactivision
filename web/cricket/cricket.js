"use strict";

const $ = (selector) => document.querySelector(selector);

// All data is inserted as text nodes, never as HTML.
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function table(headings, rows, textColumns = [0]) {
  const cell = (tag, value, i) =>
    el(tag, { className: textColumns.includes(i) ? "text" : "" }, value ?? "–");
  return el("div", { className: "scroll" },
    el("table", {},
      el("thead", {}, el("tr", {}, ...headings.map((h, i) => cell("th", h, i)))),
      el("tbody", {}, ...rows.map((r) => el("tr", {}, ...r.map((v, i) => cell("td", v, i)))))));
}

const note = (text, className = "") => el("p", { className }, text);

async function get(path, params = {}) {
  const query = new URLSearchParams(Object.entries(params).filter(([, v]) => v !== ""));
  const response = await fetch(`/api/cricket/${path}?${query}`);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${response.status})`);
  }
  return response.json();
}

const filters = () => Object.fromEntries(new FormData($("#filters")));

// Only the latest request for a panel may write to it.
const latest = new Map();
async function show(target, load) {
  const token = Symbol();
  latest.set(target, token);
  target.replaceChildren(note("Loading…"));
  try {
    const nodes = await load();
    if (latest.get(target) === token) target.replaceChildren(...nodes);
  } catch (error) {
    if (latest.get(target) === token) target.replaceChildren(note(error.message, "error"));
  }
}

let selectedPlayer = null;

function linkButton(label, onClick) {
  return el("button", { type: "button", className: "link", onclick: onClick }, label);
}

function showPlayer(player) {
  selectedPlayer = player;
  show($("#playerStats"), async () => {
    const [batting, bowling] = await Promise.all([
      get(`players/${encodeURIComponent(player.player_id)}/batting`, filters()),
      get(`players/${encodeURIComponent(player.player_id)}/bowling`, filters()),
    ]);
    const format = (r) => `${r.format} (${r.team_type ?? "?"})`;
    return [
      el("h3", {}, `${player.name}: batting`),
      batting.length
        ? table(["Format", "M", "Inns", "NO", "Runs", "BF", "HS", "Avg", "SR", "50", "100", "4s", "6s"],
            batting.map((r) => [format(r), r.matches, r.innings, r.not_outs, r.runs, r.balls,
              `${r.highest}${r.highest_not_out ? "*" : ""}`, r.average, r.strike_rate, r.fifties,
              r.hundreds, r.fours, r.sixes]))
        : note("No batting innings for these filters."),
      el("h3", {}, `${player.name}: bowling`),
      bowling.length
        ? table(["Format", "M", "Inns", "Balls", "Mdns", "Runs", "Wkts", "Best", "Avg", "Econ", "SR", "5w"],
            bowling.map((r) => [format(r), r.matches, r.innings, r.balls, r.maidens, r.runs,
              r.wickets, r.best, r.average, r.economy, r.strike_rate, r.five_wickets]))
        : note("No bowling for these filters."),
    ];
  });
}

function showScorecard(matchId) {
  show($("#scorecard"), async () => {
    const card = await get(`matches/${encodeURIComponent(matchId)}`);
    const m = card.match;
    const nodes = [
      el("h3", {}, `${m.team1} v ${m.team2}, ${m.start_date}`),
      note(`${m.result_text}. ${[m.event_name, m.venue].filter(Boolean).join(", ")}`),
    ];
    for (const inn of card.innings) {
      const x = inn.extras;
      nodes.push(
        el("h3", {}, `${inn.batting_team}${inn.super_over ? " (super over)" : ""}: ` +
          `${inn.runs}/${inn.wickets}${inn.declared ? " dec" : ""} (${inn.overs} ov)`),
        table(["Batter", "Dismissal", "R", "B", "4s", "6s", "SR"],
          inn.batting.map((b) => [b.name, b.dismissal, b.runs, b.balls, b.fours, b.sixes, b.strike_rate]),
          [0, 1]),
        note(`Extras ${x.total} (b ${x.byes}, lb ${x.legbyes}, w ${x.wides}, nb ${x.noballs}, p ${x.penalty})`),
        table(["Bowler", "O", "M", "R", "W", "Wd", "Nb", "Econ"],
          inn.bowling.map((b) => [b.name, b.overs, b.maidens, b.runs, b.wickets, b.wides, b.noballs, b.economy])),
      );
    }
    return nodes;
  });
}

$("#playerSearch").addEventListener("submit", (event) => {
  event.preventDefault();
  const q = new FormData(event.target).get("q").trim();
  selectedPlayer = null;
  latest.delete($("#playerStats"));
  $("#playerStats").replaceChildren();
  show($("#playerHits"), async () => {
    const hits = await get("players", { q });
    if (!hits.length) return [note("No player found. Try initials and surname, such as “V Kohli”.")];
    return [table(["Player", "Teams", "Matches", "Seen"],
      hits.map((p) => [linkButton(p.name, () => showPlayer(p)), p.teams.join(", "), p.matches,
        `${p.first_match.slice(0, 4)}–${p.last_match.slice(0, 4)}`]), [0, 1])];
  });
});

function searchMatches() {
  const team = new FormData($("#matchSearch")).get("team").trim();
  show($("#matchList"), async () => {
    const matches = await get("matches", { ...filters(), team, limit: "25" });
    if (!matches.length) return [note("No matches for these filters.")];
    return [table(["Date", "Match", "Format", "Result"],
      matches.map((m) => [m.start_date,
        linkButton(`${m.team1} v ${m.team2}`, () => showScorecard(m.match_id)),
        m.format, m.result_text]), [0, 1, 3])];
  });
}

$("#matchSearch").addEventListener("submit", (event) => {
  event.preventDefault();
  searchMatches();
});

$("#filters").addEventListener("submit", (event) => event.preventDefault());
$("#filters").addEventListener("change", () => {
  if (selectedPlayer) showPlayer(selectedPlayer);
  searchMatches();
});

(async function init() {
  try {
    const s = await get("status");
    $("#attribution").textContent = s.attribution;
    $("#status").textContent = s.ready
      ? `${s.matches.toLocaleString()} matches, ${s.first_match} to ${s.last_match}. ${s.coverage_note}`
      : s.detail;
    if (s.ready) searchMatches();
  } catch (error) {
    $("#status").textContent = error.message;
  }
})();
