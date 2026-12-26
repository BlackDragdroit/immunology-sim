// The controls. Asks the server for pictures of the world and hands them to world.js.
//
// The live view shows one run, or two for a comparison: see `sides`. Both keep the same clock.

import { CHARTS, Charts } from "/charts.js";
import { Inspector } from "/inspector.js";
import { Experiment, Jobs, Match, Training } from "/lab.js";
import { Panel, get, set } from "/settings.js";
import { Side } from "/side.js";
import { unpack } from "/world.js";

const SPEEDS = [2, 5, 10, 20, 40, 80, 160]; // ticks per second
const PICTURES_PER_SECOND = 30; // faster runs skip ticks between pictures; movement is blended to 60
const STEP_SECONDS = 0.18; // how long a single tick takes to play while paused

const $ = (id) => document.getElementById(id);
const number = new Intl.NumberFormat("en");
const score = new Intl.NumberFormat("en", { minimumFractionDigits: 2, maximumFractionDigits: 2, signDisplay: "negative" }); // no -0.00
const percent = new Intl.NumberFormat("en", { style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1 });

let scenarios = [];
const drafts = new Map(); // scenario id -> its settings as changed by the user, see Side.draft
let view = "watch"; // or "compare", "experiment", "train"
let both = []; // the two sides that exist
let sides = []; // the ones in use: one, or A and B
let edited = null; // the side whose settings are on screen
let panel = null; // the settings on screen
let charts = null;
let inspector = null; // the close-up, see select()
let jobs = null, match = null, experiment = null, training = null; // see lab.js
let progress = 1; // from the picture `before` (0) to `now` (1)
let playing = true, wasPlaying = false; // the second one is for coming back to the live view
let asking = false; // pictures are on their way
let stepping = false;
let speed = 3;
let stale = true; // something changed, so draw even while paused
let attempt = 0; // counts starts, to ignore answers that belong to an older one
let round = 0; // counts starts that worked, to ignore pictures of older runs
let starting = false; // a request is on its way
let outdated = false; // a setting changed while paused, so the picture may be old

// Talking to the server

async function ask(path, request) {
  let response;
  try {
    response = await fetch(path, request && {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(request),
    });
  } catch {
    throw new Error("The simulation is not answering. Check that ui.py is still running.");
  }
  if (!response.ok) {
    const { error } = await response.json().catch(() => ({}));
    throw Object.assign(new Error(error ?? "The simulation stopped with an error. See its terminal window."), { status: response.status });
  }
  return response;
}

/** Starts new runs with the settings on screen. */
async function start() {
  const mine = ++attempt, all = [...sides];
  starting = true;
  const answers = await Promise.allSettled(all.map(async (side) => {
    const { settings } = side;
    side.sent = JSON.stringify(settings);
    const run = await (await ask("/api/start", { settings })).json();
    const first = unpack(await (await ask("/api/advance", { run: run.run, ticks: 0 })).arrayBuffer(), run.size);
    return [run, first];
  }));
  if (mine !== attempt) return;
  starting = false;
  const failed = answers.find(({ reason }) => reason)?.reason;
  if (!failed) {
    round++;
    all.forEach((side, i) => side.begin(...answers[i].value));
    asking = stepping = outdated = false;
    progress = 1;
    select(all[0], null);
    charts.start(all.map((side) => side.now.counts));
    describeRun();
    describeNow();
    wasPlaying = true;
    setPlaying(watching());
    hideProblem();
  } else if (all.every((side) => side.run) && answers.every(({ reason }) => !reason || reason.status === 400))
    all.forEach((side, i) => { side.refused = answers[i].reason ? { text: answers[i].reason.message } : null; });
  else showProblem(failed.message, start);
  describeSettings();
  sync(); // something may have changed in the meantime
}

const sync = () => sides.forEach(syncSide);

/** Hands changed settings to the running simulation, one request at a time. */
async function syncSide(side) {
  if (!side.run || starting || side.changing) return;
  const { settings } = side, text = JSON.stringify(settings);
  if (text === side.sent) return;
  const number = side.run.run;
  side.changing = true;
  side.sent = text;
  try {
    const { scores, ...answer } = await (await ask("/api/change", { run: number, settings })).json();
    if (side.run.run !== number) return;
    const old = side.run;
    side.run = answer;
    side.refused = null;
    outdated = true;
    if (side.finished) side.changedAfterEnd = true;
    if (scores) rescore(side, scores);
    const looks = ({ settings: { scoring }, patterns, ...others }) => JSON.stringify([scoring.penalty, others]);
    if (sides.includes(side) && looks(old) !== looks(side.run)) {
      describeRun();
      describeNow();
    }
  } catch (error) {
    if (side.run.run !== number) return;
    if (error.status === 410) start(); // the server was restarted
    else if (error.status) side.refused = { text: error.message, restart: error.status === 409 };
    else showProblem(error.message, () => { hideProblem(); side.sent = ""; sync(); });
  } finally {
    side.changing = false;
    describeSettings();
    sync();
  }
}

/** Another penalty changes the scores of all earlier ticks, too. */
function rescore(side, scores) {
  for (const picture of [side.now, side.next]) {
    if (!picture) continue;
    const { counts } = picture, { tick, steps } = counts;
    counts.score = scores[tick];
    if (steps) steps.score = scores.slice(tick - steps.score.length + 1, tick + 1);
  }
  charts.rescore(sides.indexOf(side), scores.slice(0, side.now.counts.tick + 1));
}

const ticksPerPicture = () => Math.max(1, Math.round(SPEEDS[speed] / PICTURES_PER_SECOND));

async function prepare(ticks) {
  const mine = round, all = [...sides];
  asking = true;
  try {
    const pictures = await Promise.all(all.map(async ({ run, world }) => {
      const answer = await ask("/api/advance", { run: run.run, ticks, look: world.selected });
      return unpack(await answer.arrayBuffer(), run.size);
    }));
    if (mine === round) all.forEach((side, i) => { side.next = pictures[i]; });
  } catch (error) {
    if (mine !== round) return;
    if (error.status === 410) return start(); // the server was restarted
    setPlaying(false);
    showProblem(error.message, () => { hideProblem(); setPlaying(true); });
  } finally {
    if (mine === round) asking = false;
  }
}

const watching = () => view === "watch" || view === "compare";
const finished = () => sides.every((side) => side.finished);

// The clock

let lastTime = 0;
function frame(time) {
  const seconds = Math.min((time - lastTime) / 1000, 0.1);
  lastTime = time;
  if (watching() && sides.every((side) => side.run)) {
    const ready = sides.every((side) => side.next);
    const ticks = Math.max(1, ...sides.map(({ before, now }) => now.counts.tick - before.counts.tick));
    if (progress < 1) {
      progress += seconds / (playing ? ticks / SPEEDS[speed] : STEP_SECONDS);
      stale = true;
    }
    if (progress >= 1 && ready) {
      progress = playing ? Math.min(progress - 1, 0.99) : 0;
      const wereFinished = finished();
      sides.forEach((side, i) => {
        side.turn();
        charts.add(i, side.now.counts);
        describeLook(side, side.now.counts.look);
      });
      stepping = false;
      describeNow();
      if (finished() !== wereFinished) setPlaying(playing);
      stale = true;
    } else progress = Math.min(progress, 1);
    const waiting = sides.some((side) => side.next);
    if (playing && !waiting && !asking && !finished()) prepare(ticksPerPicture());
    if (!playing && outdated && !asking && !waiting && progress >= 1) {
      outdated = false;
      prepare(0);
    }
    if (playing && finished() && progress >= 1) setPlaying(false);
    if (stale || playing) stale = sides.map((side) => side.world.draw(progress, seconds)).some(Boolean);
  }
  requestAnimationFrame(frame);
}

// Controls

function setPlaying(value) {
  const ended = sides.every((side) => side.run) && finished();
  playing = value && !ended;
  $("play").querySelector("use").setAttribute("href", playing ? "#icon-pause" : ended ? "#icon-restart" : "#icon-play");
  $("play").setAttribute("aria-label", playing ? "Pause" : ended ? "Play again" : "Play");
  $("step").disabled = ended;
}

function togglePlay() {
  if (finished()) restart();
  else setPlaying(!playing);
}

function step() {
  if (!sides[0].run || finished()) return;
  if (playing) return setPlaying(false); // the picture that is on its way still gets shown
  if (stepping || asking || sides.some((side) => side.next) || progress < 1) return;
  stepping = true;
  prepare(1);
}

const restart = () => panel && start();

function setSpeed(value) {
  speed = Math.min(Math.max(value, 0), SPEEDS.length - 1);
  $("speed").value = speed;
  $("speed-value").textContent = `${SPEEDS[speed]} ticks/s`;
  $("speed").setAttribute("aria-valuetext", `${SPEEDS[speed]} ticks per second`);
}

function showProblem(message, retry) {
  $("problem").querySelector("p").textContent = message;
  $("retry").hidden = !retry;
  $("retry").onclick = retry;
  $("problem").hidden = false;
}
const hideProblem = () => { $("problem").hidden = true; };

// The close-up

/** `target` is {machine}, {row, col} or null, as returned by world.pick(). */
async function select(side, target) {
  for (const one of both) one.world.selected = one === side ? target : null;
  stale = true;
  $("hint").hidden = !!target;
  if (!target) return inspector.hide();
  if (innerWidth > 860 && innerWidth <= 1120) showSettings(false); // both share the same place
  const number = side.run.run;
  try {
    const info = await (await ask("/api/look", { run: number, look: target })).json();
    if (side.run.run !== number) return;
    describeLook(side, info);
    $("inspector").scrollIntoView({ block: "nearest" });
  } catch (error) {
    // The next picture asks again and also shows what is wrong.
  }
}

/** Shows an answer, unless something else has been selected since. */
function describeLook(side, info) {
  const target = side.world.selected;
  if (!info || !target) return;
  if (target.machine !== undefined ? info.number !== target.machine : info.row !== target.row || info.col !== target.col) return;
  inspector.show(info, names([side]), side.letter);
}

const names = (shown) => (shown.every((side) => side.hasImplant)
  ? { cell: "Body cell", cells: "Body cells", pathogen: "Bacterium", pathogens: "Bacteria" }
  : { cell: "Healthy cell", cells: "Healthy cells", pathogen: "Pathogen", pathogens: "Pathogens" });

// The four views

function setView(name) {
  const wasWatching = watching();
  view = name;
  for (const button of $("views").children) button.setAttribute("aria-pressed", button.value === name);
  $("stage").hidden = $("side").hidden = document.querySelector("footer").hidden = !watching();
  $("experiment").hidden = name !== "experiment";
  $("train").hidden = name !== "train";
  $("training-note").hidden = name !== "train";
  $("restart-note").hidden = !watching();
  document.body.classList.toggle("lab-view", !watching());
  panel.setView(name);
  hideProblem();
  if (wasWatching && !watching()) {
    wasPlaying = playing;
    setPlaying(false);
  } else if (!wasWatching && watching()) {
    setPlaying(wasPlaying);
    stale = true;
  }
  if (name === "compare" && sides.length === 1) addSide();
  else if (name === "watch" && sides.length === 2) dropSide();
  else describeSettings();
}

/** Starts a comparison. B begins as a copy of A. Both are copies, so that `drafts` stays as it is until one of them is kept. */
function addSide() {
  const [a] = sides, b = both.find((side) => side !== a);
  b.scenario = a.scenario;
  a.draft = structuredClone(a.draft);
  b.draft = structuredClone(a.draft);
  b.run = null;
  arrange([a, b]);
  edit(b);
  start();
}

/** Ends the comparison. The side whose settings are on screen stays. */
function dropSide() {
  const kept = edited, place = sides.indexOf(kept);
  drafts.set(kept.scenario, kept.draft);
  if (inspector && !kept.world.selected) select(kept, null);
  arrange([kept]);
  if (sides[0].run && charts.runs.length > 1) {
    charts.keep(place);
    describeRun();
    describeNow();
    setPlaying(playing);
  }
  describeSettings();
}

function arrange(shown) {
  sides = shown;
  shown.forEach((side, i) => side.name(shown.length > 1 ? "AB"[i] : ""));
  $("sides").replaceChildren(...shown.map((side) => side.element));
  document.body.classList.toggle("two", shown.length > 1);
}

/** Shows the settings of this side in the panel. */
function edit(side) {
  edited = side;
  panel.load(side.draft.values, find(side.scenario).settings, side.draft.learning);
  side.draft.learning = panel.learning;
  closeForms();
  say("");
}

/** Both sides look at the same part of their worlds. */
let linking = false;
function viewMoved(side) {
  stale = true;
  if (linking || sides.length < 2 || !sides.includes(side)) return;
  linking = true;
  const { x, y, zoom } = side.world;
  sides.find((other) => other !== side).world.look(x, y, zoom);
  linking = false;
}

// Scenarios and settings

const find = (id) => scenarios.find((s) => s.id === id);

/** Opens a scenario. Changes made to it earlier are still there. */
function choose(id) {
  const { error, settings } = find(id);
  if (error) {
    showProblem(error);
    describeScenarios();
    return;
  }
  const other = sides.find((side) => side !== edited);
  if (!drafts.has(id)) drafts.set(id, { values: structuredClone(settings) });
  edited.scenario = id;
  edited.draft = other ? structuredClone(drafts.get(id)) : drafts.get(id);
  if (other) agree(edited.draft.values, other.draft.values);
  edit(edited);
  hideProblem();
  describeSettings();
  start();
}

/** Two scenarios side by side need the same world. The larger and the longer one of both fits both. */
function agree(fresh, old) {
  for (const key of panel.description.shared) {
    const most = key === "world.size" || key === "run.max_ticks";
    const value = most ? Math.max(get(fresh, key), get(old, key)) : get(old, key);
    set(fresh, key, value);
    set(old, key, value);
  }
}

function settingsChanged() {
  edited.draft.learning = panel.learning;
  for (const side of sides)
    if (side !== edited) for (const key of panel.description.shared) set(side.draft.values, key, get(panel.values, key));
  say("");
  describeSettings();
  sync();
}

function resetAll() {
  drafts.delete(edited.scenario);
  choose(edited.scenario);
}

/** Opens settings that came out of a training. */
function watchDesign(settings) {
  edited.draft = { values: structuredClone(settings) };
  edit(edited);
  drafts.set(edited.scenario, edited.draft);
  wasPlaying = true;
  setView("watch");
  start();
  say("This is the evolved design. Save it if you want to keep it.");
}

function useValues(values, text) {
  panel.use(values);
  say(text);
}

function closeForms() {
  $("save-form").hidden = $("delete-form").hidden = true;
}

function say(text, problem = false) {
  $("settings-message").textContent = text;
  $("settings-message").className = problem ? "problem" : "";
  $("settings-message").hidden = !text;
}

let replaceName = null; // the name for which "replace" was already offered

async function save(event) {
  event.preventDefault();
  const name = $("name").value.trim();
  const replace = name === replaceName || `own/${name}` === edited.scenario;
  try {
    listScenarios(await (await ask("/api/save", { name, settings: edited.settings, replace })).json());
  } catch (error) {
    if (error.status === 409) {
      replaceName = name;
      return say(`${error.message} Press Save again to replace it.`, true);
    }
    return say(error.message, true);
  }
  // The changes now live in the saved scenario.
  drafts.delete(edited.scenario);
  edited.scenario = `own/${name}`;
  edited.draft = { values: structuredClone(find(edited.scenario).settings) };
  drafts.set(edited.scenario, sides.length > 1 ? structuredClone(edited.draft) : edited.draft);
  edit(edited);
  closeForms();
  say(`Saved as “${name}”.`);
  describeSettings();
}

async function remove() {
  const gone = edited.scenario, { name } = find(gone);
  try {
    listScenarios(await (await ask("/api/delete", { name })).json());
  } catch (error) {
    return say(error.message, true);
  }
  drafts.delete(gone);
  for (const side of sides) if (side.scenario === gone) side.scenario = scenarios[0].id;
  choose(edited.scenario);
  say(`“${name}” is deleted.`);
}

function listScenarios(list) {
  scenarios = list;
  $("scenarios").replaceChildren(...scenarios.filter((s) => !s.own).map(({ id, name }) => {
    const button = document.createElement("button");
    button.type = "button";
    button.value = id;
    button.textContent = name;
    button.onclick = () => id !== edited.scenario && choose(id);
    return button;
  }));
  const own = scenarios.filter((s) => s.own);
  $("own").hidden = !own.length;
  $("own").replaceChildren(new Option("My scenarios", ""), ...own.map(({ id, name }) => new Option(name, id)));
  $("own").firstElementChild.hidden = true; // only a title, not a choice
}

function describeScenarios() {
  const { own } = find(edited.scenario);
  for (const button of $("scenarios").children) button.setAttribute("aria-pressed", button.value === edited.scenario);
  $("own").classList.toggle("chosen", own);
  $("own").value = own ? edited.scenario : "";
}

/** The buttons above the settings, the note below them, and everything that depends on settings. */
function describeSettings() {
  const { own, name, summary } = find(edited.scenario), two = sides.length > 1;
  $("reset").disabled = !panel.isChanged;
  $("delete").hidden = !own;
  $("editing").hidden = !two;
  [...$("editing").querySelectorAll("button")].forEach((button, i) => button.setAttribute("aria-pressed", sides[i] === edited));
  describeScenarios();
  $("summary").textContent = own ? `Your own scenario “${name}”.` : summary;
  $("about").hidden = two;
  $("match").hidden = !two;
  if (view === "experiment") experiment.show();
  if (view === "train") training.show();
  if (two) describeDifferences();
  if (!sides.every((side) => side.run)) return;
  panel.patterns = edited.run.patterns;
  const waiting = watching() ? [...new Set(sides.flatMap((side) => panel.waiting(side.run.settings, side.settings)))] : [];
  const problem = sides.find((side) => side.refused);
  let text = "";
  if (problem) text = `${two ? `${problem.letter}: ` : ""}${problem.refused.text.replace(/\.?$/, ".")}`;
  else if (waiting.length === 1) text = `“${waiting[0]}” waits for a restart.`;
  else if (waiting.length) text = `${waiting.length} changes wait for a restart.`;
  else if (watching() && finished() && sides.some((side) => side.changedAfterEnd)) text = "This run is over. Restart to try the new settings.";
  $("settings-bottom").hidden = !text;
  $("settings-bottom").classList.toggle("problem", !!problem);
  $("settings-bottom").querySelector("p").textContent = text;
  $("apply").hidden = !watching() || (!!problem && !problem.refused.restart);
}

const letters = () => sides.map(({ letter }) => Object.assign(document.createElement("dd"), { className: `letter ${letter}`, textContent: letter }));

function describeDifferences() {
  const [a, b] = sides.map((side) => side.settings), found = panel.differences(a, b);
  $("same").hidden = found.length > 0;
  const row = (name, ...cells) => {
    const element = document.createElement("div");
    element.append(Object.assign(document.createElement("dt"), { textContent: name }), ...cells);
    return element;
  };
  const text = (value) => Object.assign(document.createElement("dd"), { textContent: value });
  $("differences").replaceChildren(...(found.length ? [row("", ...letters())] : []), ...found.map(([name, ...both]) => row(name, ...both.map(text))));
  match.show(!found.length);
}

function showSettings(open) {
  $("settings").hidden = !open;
  document.querySelector("main").classList.toggle("wide", !open);
  $("toggle-settings").setAttribute("aria-expanded", open);
}

// Texts

/** Fills a list with one line per row: [id, name, colour, note], and one value for every side.
 *  Adds a chart if there is one for the id. */
function fillList(list, rows) {
  const top = document.createElement("div");
  top.append(document.createElement("dt"), ...letters());
  list.replaceChildren(...(sides.length > 1 ? [top] : []), ...rows.map(([id, name, swatch, note]) => {
    const row = document.createElement("div");
    const add = (tag, text, className) => {
      const element = document.createElement(tag);
      if (text) element.textContent = text;
      if (className) element.className = className;
      row.append(element);
      return element;
    };
    if (swatch) add("span", "", `swatch ${swatch}`);
    add("dt", name);
    sides.forEach((_, i) => {
      const value = add("dd");
      if (id) value.id = `count-${id}-${i}`;
    });
    if (note) add("dd", note, "note");
    if (CHARTS.includes(id)) add("dd", "", "note").append(charts.make(id));
    return row;
  }));
}

function describeRun() {
  const runs = sides.map((side) => side.run), implant = sides.some((side) => side.hasImplant);
  const { cells, pathogens } = names(sides), onlyImplants = sides.every((side) => side.hasImplant);

  fillList($("legend"), [
    ["healthy", cells, "healthy", onlyImplants ? "They grow into empty places." : "The tissue to protect."],
    ["pathogens", pathogens, "pathogen", "They copy themselves into neighbouring places."],
    ["active_machines", "Machines at work", "machine", "They attack what fits their receptors."],
    runs.some((run) => run.memory) && ["memory_machines", "Memory machines", "memory", "They rest until an alarm wakes them."],
    runs.some((run) => run.alarm) && [null, "Alarm signal", "alarm", "Released by cells that pathogens destroy. Attracts machines."],
    implant && [null, "Slime", "slime", "Protects crowded bacteria from attacks."],
  ].filter(Boolean));
  fillList($("totals"), [
    ["pathogens_killed", `${pathogens} killed`],
    ["healthy_lost_to_pathogens", `${cells} lost to ${pathogens.toLowerCase()}`],
    ["healthy_killed_by_machines", `${cells} killed by mistake`],
  ]);
  const { penalty } = runs[0].settings.scoring;
  const share = penalty === 1 ? "the share" : `${number.format(penalty)} times the share`;
  fillList($("score"), [["score", "Score so far", null,
    `1 point if no ${pathogens.toLowerCase()} are left, minus ${share} of ${cells.toLowerCase()} killed by mistake.`]]);
  $("implant").hidden = !implant;
  fillList($("implant-shares"), [["share-healthy", "Body cells"], ["share-pathogen", "Bacteria"], ["share-bare", "Bare"]]);

  // What only happens in B gets a line without a text, because there is no room for more.
  const marks = new Map();
  runs.forEach((run, i) => {
    run.infections.slice(1).forEach((tick) => marks.has(tick) || marks.set(tick, [i ? "" : "Second infection", "infection"]));
    run.doses.forEach((tick, dose) => marks.has(tick) || marks.set(tick, [i ? "" : dose ? "New machines" : "Machines arrive", "dose"]));
  });
  $("marks").replaceChildren(...[...marks].map(([tick, [text, className]]) => {
    const mark = document.createElement("span");
    mark.className = className;
    mark.textContent = text;
    mark.style.left = `${(100 * tick) / runs[0].max_ticks}%`;
    return mark;
  }));
  $("timeline").setAttribute("aria-valuemax", runs[0].max_ticks);
}

/** What is going on, in one sentence. */
function phase({ run, now: { counts } }) {
  const { tick } = counts;
  if (counts.finished) {
    const killed = number.format(counts.healthy_killed_by_machines);
    const outcome = counts.pathogens ? "Time is up and the pathogens survived" : "The infection is cleared";
    return `${outcome}. Healthy cells killed by mistake: ${killed}.`;
  }
  const infection = run.infections.findLastIndex((t) => t === 0 || t < tick);
  const dose = run.doses[infection];
  if (!counts.pathogens) {
    if (infection + 1 < run.infections.length) return `Cleared. The second infection comes at tick ${run.infections[infection + 1]}.`;
    if (counts.active_machines) return "Cleared, but the machines at work can still hit healthy cells.";
    return "Cleared. Healthy cells are filling the gaps.";
  }
  const fresh = infection ? "The pathogen is back." : "The infection spreads.";
  if (dose !== undefined && tick < dose) return `${fresh} ${infection ? "New machines" : "Machines"} arrive at tick ${dose}.`;
  if (counts.active_machines) return "The machines are fighting the infection.";
  return "No machines are left. The infection spreads.";
}

const put = (element, text) => { if (element && element.textContent !== text) element.textContent = text; };

function describeNow() {
  sides.forEach((side, i) => {
    const { counts } = side.now, { run } = side;
    for (const name of ["pathogens_killed", "healthy_lost_to_pathogens", "healthy_killed_by_machines"])
      put($(`count-${name}-${i}`), number.format(counts[name]));
    const shares = { healthy: counts.healthy_on_implant / run.implant_squares, pathogen: counts.pathogens_on_implant / run.implant_squares };
    shares.bare = Math.max(0, 1 - shares.healthy - shares.pathogen);
    for (const [name, value] of Object.entries(shares)) put($(`count-share-${name}-${i}`), side.hasImplant ? percent.format(value) : "–");
    if (side.hasImplant && sides.length === 1) {
      $("implant-bar").children[0].style.width = `${100 * shares.healthy}%`;
      $("implant-bar").children[1].style.width = `${100 * shares.pathogen}%`;
    }
    put(side.phase, phase(side));
  });
  $("implant-bar").hidden = sides.length > 1;
  describeCharts();
  const tick = Math.max(...sides.map((side) => side.now.counts.tick)), { max_ticks } = sides[0].run;
  put($("phase"), sides.length > 1 ? "A and B start from the same world." : phase(sides[0]));
  $("tick").textContent = `Tick ${tick} of ${max_ticks}`;
  $("timeline").firstElementChild.style.transform = `scaleX(${Math.min(1, tick / max_ticks)})`;
  $("timeline").setAttribute("aria-valuenow", tick);
}

/** The charts, and the numbers beside them: for now, or for the tick under the pointer. */
function describeCharts() {
  const past = charts.hover !== null;
  for (const name of CHARTS) sides.forEach((side, i) => {
    const place = $(`count-${name}-${i}`), value = past ? charts.value(i, name) : side.now.counts[name];
    if (!place) return;
    place.textContent = value === undefined ? "" : name === "score" ? score.format(value) : number.format(value);
    place.classList.toggle("past", past);
  });
  $("when").textContent = past ? `In the world${sides.length > 1 ? "s" : ""} at tick ${charts.hover}` : `In the world${sides.length > 1 ? "s" : ""} now`;
  charts.draw(sides.flatMap(({ run }) => [...run.infections, ...run.doses]));
}

// Buttons and keys

$("play").onclick = togglePlay;
$("step").onclick = step;
$("restart").onclick = restart;
$("speed").max = SPEEDS.length - 1;
$("speed").oninput = (event) => setSpeed(Number(event.target.value));
$("zoom-in").onclick = () => sides[0].world.zoomBy(1.6); // the other side follows, see viewMoved()
$("zoom-out").onclick = () => sides[0].world.zoomBy(1 / 1.6);
$("zoom-fit").onclick = () => sides[0].world.fit();
$("inspector-close").onclick = () => select(sides[0], null);
for (const button of $("views").children) button.onclick = () => button.value !== view && setView(button.value);
$("editing").querySelectorAll("button").forEach((button, i) => {
  button.onclick = () => { edit(sides[i]); describeSettings(); };
});
$("toggle-settings").onclick = () => showSettings($("settings").hidden);
$("own").onchange = () => choose($("own").value);
$("reset").onclick = resetAll;
$("apply").onclick = restart;
$("save").onclick = () => {
  closeForms();
  const { own, name } = find(edited.scenario);
  replaceName = null;
  $("save-form").hidden = false;
  $("name").value = own ? name : "";
  $("name").focus();
};
$("save-form").onsubmit = save;
$("save-cancel").onclick = () => { closeForms(); say(""); };
$("delete").onclick = () => {
  closeForms();
  $("delete-form").querySelector("p").textContent = `Delete “${find(edited.scenario).name}”? This cannot be undone.`;
  $("delete-form").hidden = false;
};
$("delete-yes").onclick = remove;
$("delete-no").onclick = closeForms;

const KEYS = {
  " ": togglePlay, ArrowRight: step, r: restart, R: restart,
  ArrowUp: () => setSpeed(speed + 1), ArrowDown: () => setSpeed(speed - 1),
  "+": () => sides[0].world.zoomBy(1.6), "=": () => sides[0].world.zoomBy(1.6), "-": () => sides[0].world.zoomBy(1 / 1.6), 0: () => sides[0].world.fit(),
  Escape: () => sides[0].run && select(sides[0], null),
};
addEventListener("keydown", (event) => {
  const { target } = event;
  if (!KEYS[event.key] || !watching() || event.ctrlKey || event.metaKey || event.altKey) return;
  if (target.matches("input, select") || (event.key === " " && target.matches("button"))) return; // they need these keys
  event.preventDefault();
  KEYS[event.key]();
});
// After a mouse click, Space should play and pause again instead of repeating the click.
addEventListener("click", (event) => {
  if (event.detail) event.target.closest?.("button, input[type=range], input[type=checkbox]")?.blur();
});

async function begin() {
  setSpeed(speed);
  try {
    both = [0, 1].map(() => new Side(viewMoved, select));
  } catch (error) {
    return showProblem(error.message);
  }
  charts = new Charts(describeCharts);
  inspector = new Inspector($("inspector"));
  new ResizeObserver(() => sides.length && sides.every((side) => side.run) && describeCharts()).observe($("side"));
  for (const { canvas } of both) canvas.addEventListener("webglcontextlost", () => {
    setPlaying(false);
    showProblem("The graphics card was reset.", () => location.reload());
  });
  try {
    listScenarios(await (await ask("/api/scenarios")).json());
    panel = new Panel($("groups"), await (await ask("/api/panel")).json(), settingsChanged);
  } catch (error) {
    return showProblem(error.message, () => location.reload());
  }
  panel.onNewWorld = () => watching() && start();
  arrange([both[0]]);
  [edited] = sides;
  showSettings(innerWidth > 1120);

  jobs = new Jobs(ask, () => describeSettings());
  const settings = () => edited.settings;
  match = new Match($("match"), jobs, () => ({ a: sides[0].settings, b: sides[1].settings }));
  choose(scenarios[0].id);
  experiment = new Experiment($("experiment"), jobs, panel, settings, useValues);
  training = new Training($("train"), jobs, panel, settings, watchDesign);
  setView("watch");
  requestAnimationFrame(frame);
  jobs.look().catch(() => {}); // a test may still be running from before the page was reloaded
}
begin();
