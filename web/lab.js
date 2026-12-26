// Everything that needs many runs: the test of A against B, experiments and training.
// The work happens in jobs.py. This file starts it, shows how far it is, and shows the results.

import { Plot } from "/plot.js";
import { buys, fromField, get, set, toField, withUnit } from "/settings.js";

const ASK_EVERY = 400; // milliseconds between two looks at a running job
const RULE_COLOURS = { ONE: "--rule-one", OR: "--rule-or", AND: "--rule-and" };

const number = new Intl.NumberFormat("en");
const decimals = new Intl.NumberFormat("en", { minimumFractionDigits: 2, maximumFractionDigits: 2, signDisplay: "negative" });
const percent = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 });
const score = (value) => decimals.format(value);
const share = (value) => percent.format(value);
const plusMinus = ([value, margin], text) => `${text(value)} ± ${text(margin)}`;

function make(tag, className, ...children) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  element.append(...children);
  return element;
}

function button(text, onclick, className = "") {
  return Object.assign(make("button", className, text), { type: "button", onclick });
}

/** `rows` are lists of cells. The first cell of each row is its heading. */
function table(headings, rows) {
  const cells = (tag, texts) => texts.map((text) => make(tag, "", ...[text].flat()));
  return make("div", "table", make("table", "",
    ...(headings.some(Boolean) ? [make("thead", "", make("tr", "", ...cells("th", headings)))] : []),
    make("tbody", "", ...rows.map(([first, ...others]) => make("tr", "", ...cells("th", [first]), ...cells("td", others)))),
  ));
}

/** Knows the last job of every kind and keeps asking while one is running. */
export class Jobs {
  constructor(ask, changed) {
    this.ask = ask;
    this.changed = changed;
    this.last = {};
    this.lost = false; // the server does not answer
  }

  get running() {
    return Object.values(this.last).find((job) => job.state === "running");
  }

  async look(path = "/api/jobs", request) {
    this.last = await (await this.ask(path, request)).json();
    this.lost = false;
    this.changed();
    this.keepLooking();
  }

  async keepLooking() {
    if (this.waiting) return;
    this.waiting = true;
    while (this.running) {
      await new Promise((done) => setTimeout(done, ASK_EVERY));
      try {
        this.last = await (await this.ask("/api/jobs")).json();
        this.lost = false;
      } catch {
        this.lost = true;
      }
      this.changed();
    }
    this.waiting = false;
  }
}

/** A start button that turns into a progress bar with a stop button. */
class Launcher {
  constructor(jobs, kind, path, startText, request) {
    Object.assign(this, { jobs, kind, path, request });
    this.start = button(startText, () => this.begin(), "main");
    this.stop = button("Stop", () => this.send("/api/stop", {}));
    this.bar = make("div", "progress", make("i"));
    this.bar.setAttribute("role", "progressbar");
    this.bar.setAttribute("aria-label", "Progress");
    this.text = make("p", "help");
    this.text.setAttribute("role", "status");
    this.element = make("div", "launcher", this.start, this.stop, this.bar, this.text);
  }

  get job() {
    return this.jobs.last[this.kind];
  }

  begin() {
    this.send(this.path, this.request());
  }

  async send(path, request) {
    this.problem = "";
    this.start.disabled = this.stop.disabled = true;
    try {
      await this.jobs.look(path, request);
    } catch (error) {
      this.problem = error.message;
      this.jobs.changed();
    }
  }

  /** `blocked` says why it cannot start now. `step` says what a running job is doing. */
  show(blocked = "", step = "") {
    const { job } = this, running = job?.state === "running", other = this.jobs.running && !running;
    this.start.hidden = running;
    this.stop.hidden = this.bar.hidden = !running;
    this.start.disabled = !!blocked || other;
    this.stop.disabled = false;
    this.text.className = "help";
    if (running) {
      this.bar.firstElementChild.style.transform = `scaleX(${job.progress})`;
      this.bar.setAttribute("aria-valuenow", Math.round(100 * job.progress));
      this.text.textContent = this.jobs.lost ? "The simulation is not answering. Check that ui.py is still running."
        : [step, this.timeLeft(job)].filter(Boolean).join(" · ");
      return;
    }
    const problem = this.problem || (job?.state === "failed" && job.problem);
    if (problem) this.text.className = "problem-text";
    this.text.textContent = problem || (other ? "Another test or training is still running." : blocked)
      || (job?.state === "stopped" ? "Stopped before the end." : "");
  }

  timeLeft({ progress, seconds }) {
    if (seconds < 3 || progress < 0.02) return "Starting";
    const left = (seconds * (1 - progress)) / progress;
    return left < 90 ? `About ${Math.max(5, Math.ceil(left / 5) * 5)} s left` : `About ${Math.round(left / 60)} min left`;
  }
}

/** Whether a result still belongs to what would be asked now. */
const isCurrent = (job, request) => JSON.stringify(job.request) === JSON.stringify(request);

// A against B

export class Match {
  /** `request` returns { a, b } with the settings of both sides. */
  constructor(root, jobs, request) {
    this.request = request;
    this.launcher = new Launcher(jobs, "compare", "/api/compare", "Test A and B", request);
    this.intro = make("p", "help");
    this.result = make("div", "match-result");
    root.append(this.intro, this.launcher.element, this.result);
  }

  show(areSame) {
    const now = this.request(), { job } = this.launcher;
    this.intro.textContent = `One world can be luck. The test runs both in ${number.format(now.a.scoring.worlds)} worlds.`;
    this.launcher.show(areSame ? "First change something in A or B." : "");
    const { result } = job ?? {};
    this.result.hidden = !result || job.state !== "done";
    if (this.result.hidden) return;
    const old = !isCurrent(job, now);
    const text = `${job.id} ${old}`;
    if (text === this.shown) return;
    this.shown = text;
    const { sides: [a, b], difference: [mean, margin], worlds } = result;
    const clear = Math.abs(mean) > margin;
    this.result.replaceChildren(
      make("h3", "", clear ? `${mean > 0 ? "B" : "A"} is better` : "No clear difference"),
      make("p", "", clear
        ? `Its score is ${score(Math.abs(mean))} higher on average, give or take ${score(margin)}.`
        : `The scores differ by ${score(Math.abs(mean))}, give or take ${score(margin)}. That can be luck.`),
      table([`${number.format(worlds)} worlds`, "A", "B"], [
        ["Score", score(a.score[0]), score(b.score[0])],
        ["Infections cleared", share(a.cleared[0]), share(b.cleared[0])],
        ["Healthy cells killed by mistake", share(a.killed[0]), share(b.killed[0])],
      ]),
      ...(old ? [make("p", "help", "The settings have changed since this test.")] : []),
    );
  }
}

// One setting, many values

export class Experiment {
  /** `settings` returns the current ones, `use` takes { key: value } into the panel. */
  constructor(root, jobs, panel, settings, use) {
    Object.assign(this, { root, panel, settings, use });
    const { shared, only_training } = panel.description;
    const allowed = ({ key, kind }) => (kind === "number" || kind === "share") && (!shared.includes(key) || key.startsWith("world") || key.startsWith("run"));
    this.select = make("select", "", ...panel.groups.filter(({ id }) => !only_training.includes(id)).flatMap((group) => {
      const options = group.settings.filter(allowed).map(({ key, name }) => new Option(name, key));
      return options.length ? [Object.assign(make("optgroup", "", ...options), { label: group.name })] : [];
    }));
    this.select.value = "machine.threshold";
    this.select.onchange = () => { this.suggest(); this.show(); };
    const field = (value) => {
      const input = Object.assign(make("input"), { type: "number", step: "any", value });
      input.onchange = () => this.show();
      return input;
    };
    [this.low, this.high, this.count] = [field(), field(), field(9)];
    this.rules = Object.assign(make("input"), { type: "checkbox", checked: true });
    this.rules.setAttribute("role", "switch");
    this.rules.onchange = () => this.show();
    this.units = [make("span", "unit"), make("span", "unit")];
    const labelled = (text, ...parts) => make("label", "field", make("span", "", text), make("span", "", ...parts));
    this.size = make("p", "help");
    this.launcher = new Launcher(jobs, "experiment", "/api/experiment", "Run experiment", () => this.request());
    this.result = make("div", "results");
    root.append(
      make("h2", "", "What does one setting do?"),
      make("p", "intro", "The experiment tries many values of one setting, each in many worlds. Everything else stays as it is in the settings."),
      make("div", "form", labelled("Setting", this.select), labelled("From", this.low, this.units[0]),
        labelled("To", this.high, this.units[1]), labelled("Values", this.count), labelled("One line per attack rule", this.rules)),
      this.size, this.launcher.element, this.result,
    );
    this.plots = {
      score: new Plot({ title: "Score", note: "Cleared infections, minus the penalty for killed healthy cells.", yText: score }),
      cleared: new Plot({ title: "Infections cleared", note: "Share of the worlds without pathogens at the end.", yText: share, bounds: [0, 1] }),
      killed: new Plot({ title: "Healthy cells killed by mistake", note: "Share of all healthy cells at the start.", yText: share, limits: [0, 0.01], bounds: [0, 1] }),
    };
    this.suggest();
  }

  get setting() {
    return this.panel.setting(this.select.value);
  }

  /** The highest value that fits the other settings. */
  highest(setting, settings) {
    if (setting.key === "implant.radius") return Math.min(setting.high, Math.ceil(settings.world.size / 2) - 1);
    if (setting.key === "second_infection.tick") return Math.min(setting.high, settings.run.max_ticks - 1);
    return setting.high;
  }

  /** A range that is likely to be interesting. */
  suggest() {
    const { setting } = this, settings = this.settings(), value = get(settings, setting.key);
    let { low } = setting, high = this.highest(setting, settings);
    if (setting.key === "machine.threshold") low = 8;
    else if (setting.curve > 1 && value > 0) high = Math.min(high, Number((3 * value).toPrecision(1)));
    this.low.value = toField(setting, low);
    this.high.value = toField(setting, high);
    this.units.forEach((unit) => { unit.textContent = setting.unit; });
  }

  request() {
    const { setting } = this;
    const read = (field, other) => fromField(setting, field.value === "" ? toField(setting, other) : Number(field.value));
    const count = Math.min(Math.max(Math.round(Number(this.count.value)) || 9, 2), 25);
    return {
      settings: this.settings(), key: setting.key, low: read(this.low, setting.low), high: read(this.high, setting.high),
      count, all_rules: this.rules.checked,
    };
  }

  show() {
    const { setting, launcher: { job } } = this, now = this.request();
    this.low.value = toField(setting, now.low);
    this.high.value = toField(setting, now.high);
    this.count.value = now.count;
    const count = setting.whole ? Math.min(now.count, now.high - now.low + 1) : now.count;
    const lines = now.all_rules ? 3 : 1, { worlds } = now.settings.scoring;
    this.size.textContent = `${count} values${lines > 1 ? " × 3 attack rules" : ""} × ${number.format(worlds)} worlds = ${number.format(count * lines * worlds)} runs. `
      + "You can change “Worlds per test” in the settings, under “Score”.";
    const group = this.panel.groups.find((g) => g.settings.includes(setting));
    this.launcher.show(now.low >= now.high ? "“From” must be below “To”."
      : this.panel.isOn(group, now.settings) ? "" : `“${setting.name}” only matters while “${group.name}” is on.`);
    this.result.hidden = job?.state !== "done";
    if (this.result.hidden) return;
    const old = !isCurrent({ request: this.relevant(job.request) }, this.relevant(now)), text = `${job.id} ${old}`;
    if (text === this.shown) return;
    this.shown = text;
    this.describe(job, old);
  }

  /** The request without the values that the experiment itself replaces, so "Use it" does not make a result look old. */
  relevant(request) {
    const settings = structuredClone(request.settings);
    if (this.panel.setting(request.key).kind !== "share") set(settings, request.key, null);
    if (request.all_rules) settings.machine.rule = null;
    return { ...request, settings };
  }

  describe({ request, result }, old) {
    const setting = this.panel.setting(result.key), rules = this.panel.setting("machine.rule").options;
    const xText = (value) => (setting.unit === "%" ? withUnit(setting, value) : number.format(value));
    for (const [name, plot] of Object.entries(this.plots)) {
      plot.xText = xText;
      plot.show(result.lines.map(({ rule, points }) => ({
        name: rules[rule], colour: RULE_COLOURS[rule],
        points: points.filter((point) => point[name]).map((point) => [point.value, ...point[name]]),
      })), setting.name);
    }
    const best = result.lines.filter((line) => line.best).map(({ rule, best }) => {
      const key = make("i");
      key.style.background = `var(${RULE_COLOURS[rule]})`;
      const take = button("Use it", () => this.use({ "machine.rule": rule, [result.key]: best.value },
        `“${setting.name}” is now ${withUnit(setting, best.value)}, attack rule: ${rules[rule]}.`));
      return [[key, rules[rule]], withUnit(setting, best.value), plusMinus(best.score, score), share(best.cleared[0]), share(best.killed[0]), take];
    });
    const failed = result.lines.flatMap(({ rule, points }) => points.filter((p) => p.problem).map((p) => [rule, p]));
    const all = result.lines.flatMap(({ rule, points }) => points.filter((p) => p.score).map((p) =>
      [rules[rule], withUnit(setting, p.value), plusMinus(p.score, score), plusMinus(p.cleared, share), plusMinus(p.killed, share)]));
    const columns = ["Attack rule", setting.name, "Score", "Cleared", "Healthy killed"];
    this.result.replaceChildren(
      ...(old ? [make("p", "help", "These results belong to other settings than the ones chosen now.")] : []),
      make("div", "plots", ...Object.values(this.plots).map((plot) => plot.element)),
      make("section", "", make("h3", "", "Best values"),
        make("p", "help", `The best of many values was partly lucky. So these numbers come from ${number.format(result.worlds)} new worlds.`),
        table([...columns, ""], best)),
      ...(failed.length ? [make("p", "help", `Not possible: ${failed.map(([rule, p]) =>
        `${withUnit(setting, p.value)}${request.all_rules ? ` with ${rules[rule]}` : ""}`).join(", ")}. ${failed[0][1].problem}`)] : []),
      make("details", "", make("summary", "", "All numbers"), table(columns, all)),
    );
  }
}

// Training

export class Training {
  /** `watch` opens settings in the live view. */
  constructor(root, jobs, panel, settings, watch) {
    Object.assign(this, { root, panel, settings, watch });
    this.launcher = new Launcher(jobs, "training", "/api/train", "Start training", () => ({ settings: this.settings() }));
    this.size = make("p", "help");
    this.progress = new Plot({
      title: "Practice", note: "Practice scores also give some credit for holding an infection down without clearing it.",
      xName: "Generation", yText: score,
    });
    this.leader = make("p", "leader");
    this.live = make("div", "results", make("div", "plots single", this.progress.element), this.leader);
    this.curve = new Plot({
      title: "Real test of the best designs", note: "Each one in 120 worlds. A gap between the lines means that they learned their practice pathogens by heart.",
      xName: "Generation", yText: score,
    });
    this.result = make("div", "results");
    root.append(
      make("h2", "", "Let machines learn"),
      make("p", "intro", "Training starts with random designs. The best ones are kept and copied with small changes, again and again. "
        + "They practise on some pathogens. Others are held back for the final test."),
      this.size, this.launcher.element, this.live, this.result,
    );
  }

  inShort(design) {
    return `${this.panel.setting("machine.rule").options[design.rule]}, threshold ${design.threshold}`;
  }

  show() {
    const { job } = this.launcher, settings = this.settings(), { training: t } = settings;
    this.size.textContent = `${number.format(t.generations)} generations × ${number.format(t.population)} designs × ${number.format(t.worlds)} worlds `
      + `= ${number.format(t.generations * t.population * t.worlds)} runs. You can change all of this in the settings.`;
    const news = job?.news ?? [], total = job?.request.settings.training.generations;
    const step = !news.length ? "" : news.length < total ? `Generation ${news.length} of ${total}` : "Final test";
    this.launcher.show("", step);
    this.live.hidden = !news.length;
    const text = `${job?.id} ${job?.state} ${news.length}`;
    if (text === this.shown) return;
    this.shown = text;
    if (news.length) {
      this.progress.show([["Best design", "best", "--rule-one"], ["Typical design", "typical", "--rule-or"]].map(([name, key, colour]) => (
        { name, colour, points: news.map((g) => [g.number, g[key], 0]) })));
      this.leader.textContent = `Best design of generation ${news.length}: ${this.inShort(news.at(-1).design)}.`;
    }
    this.result.hidden = job?.state !== "done";
    if (!this.result.hidden) this.describe(job);
  }

  describe({ request, result }) {
    const { design, bits, table: rows } = result, { budget } = request.settings;
    this.leader.textContent = "";
    this.curve.show([["Pathogens it practised on", "known", "--rule-one"], ["Unseen members of the same families", "unseen", "--rule-or"]].map(([name, key, colour]) => (
      { name, colour, points: result.curve.map((g) => [g.number, ...g[key]]) })));
    const names = { "Used in training": "Practice pathogens", "Unseen members": "Unseen members", "Unseen families": "Unseen families" };
    const designs = { Evolved: "The evolved design", "Given the enemy's markers": "Knows the pathogen from the start", "Attacks what isn't healthy": "Attacks everything that isn't healthy" };
    const cell = ({ score: [mean, margin], cleared, killed }) => {
      const bar = make("div", "score-bar", make("i"));
      bar.firstElementChild.style.width = `${100 * Math.min(Math.max(mean, 0), 1)}%`;
      return [make("strong", "", plusMinus([mean, margin], score)), bar, make("small", "", `cleared ${share(cleared[0])}, killed ${share(killed[0])}`)];
    };
    const facts = [
      ["Attack rule", this.panel.setting("machine.rule").options[design.rule]],
      ["Threshold", withUnit(this.panel.setting("machine.threshold"), design.threshold)],
      ...["speed_share", "lifetime_share", "accuracy_share"].map((name) => {
        const setting = this.panel.setting(`machine.${name}`);
        return [setting.name, `${Math.round(100 * design[name])}% of the budget: ${buys(budget, setting.key, design[name])}`];
      }),
    ];
    const known = (name) => name.replace(/^./, (first) => first.toUpperCase());
    this.result.replaceChildren(
      make("section", "", make("h3", "", "Final test"),
        make("p", "help", "Average scores. 1 is perfect, and doing nothing scores 0. The two designs below the evolved one are made by hand, as a comparison."),
        table(["", ...rows[0].sets.map((set) => names[set.name])], rows.map((row) => [designs[row.name], ...row.sets.map(cell)]))),
      make("div", "plots single", this.curve.element),
      make("div", "columns",
        make("section", "", make("h3", "", "The evolved design"), table(["", ""], facts)),
        make("section", "", make("h3", "", "What its receptors fit"),
          make("p", "help", "Matching bits out of 16. About 8 is pure chance."),
          table(["", "Receptor 1", "Receptor 2"], bits.map(([name, ...both]) => [known(name), ...both.map(String)])))),
      make("div", "launcher", button("Watch it fight", () => this.watch(result.settings), "main"),
        make("p", "help", "Opens the evolved design against a pathogen it has never met. Save it there if you want to keep it.")),
    );
  }
}
