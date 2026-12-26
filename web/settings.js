// The settings panel. ui.py describes the settings (see panel.py); this file only shows them.
//
// `values` always holds what the panel shows, in the same form as the settings files.
// Switching off "Multiplying and memory" keeps its values here; effective() then leaves them out.

const STEPS = 400; // positions of a slider with a curve
const OWN = "own"; // as in panel.py
const SVG = "http://www.w3.org/2000/svg";
const plain = new Intl.NumberFormat("en", { maximumSignificantDigits: 4, useGrouping: false });

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const clean = (value) => Number(value.toPrecision(10)); // 0.07 instead of 0.07000000000000001
const limit = (value, { low, high }) => Math.min(Math.max(value, low), high);

function make(tag, properties = {}, ...children) {
  const element = document.createElement(tag);
  for (const [name, value] of Object.entries(properties)) {
    if (name in element && !name.startsWith("aria")) element[name] = value;
    else element.setAttribute(name, value);
  }
  element.append(...children);
  return element;
}

function icon(name) {
  const svg = document.createElementNS(SVG, "svg"), use = document.createElementNS(SVG, "use");
  svg.setAttribute("aria-hidden", "true");
  use.setAttribute("href", `#icon-${name}`);
  svg.append(use);
  return svg;
}

export function get(settings, key) {
  const [section, name] = key.split(".");
  return name ? settings[section][name] : settings[section];
}

export function set(settings, key, value) {
  const [section, name] = key.split(".");
  if (name) settings[section][name] = value;
  else settings[section] = value;
}

/** The settings of a draft { values, learning } as the simulation should get them. */
export function effective({ values, learning }) {
  const settings = structuredClone(values);
  if (!learning || !settings.alarm.enabled) settings.learning.multiply = settings.learning.remember = 0;
  return settings;
}

const isPercent = ({ unit }) => unit === "%";
/** A number as the fields show it: 8 instead of 0.08 for 8%. fromField() is the opposite. */
export const toField = (setting, value) => clean(isPercent(setting) ? value * 100 : value);
export function fromField(setting, value) {
  return limit(setting.whole ? Math.round(value) : clean(isPercent(setting) ? value / 100 : value), setting);
}
export function withUnit(setting, value) {
  const text = plain.format(toField(setting, value));
  return isPercent(setting) ? `${text}%` : `${text} ${setting.unit ?? ""}`.trim();
}

/** Any value of a setting in words. */
export function inWords(setting, value) {
  if (setting.options) return Array.isArray(value) ? setting.options[OWN] : setting.options[value];
  if (setting.kind === "pair") return value.map((v) => withUnit(setting, v)).join(" to ");
  return withUnit(setting, value);
}

/** What a share of the design budget is worth. */
export function buys({ speed, lifetime, misread }, key, share) {
  const buy = ([low, high]) => low + share * (high - low);
  if (key === "machine.speed_share") return `${plain.format(Number(buy(speed).toPrecision(3)))} steps per tick`;
  if (key === "machine.lifetime_share") return `${Math.round(buy(lifetime))} ticks at work`;
  return `misreads ${plain.format(Number((100 * buy(misread)).toPrecision(3)))}% of the bits`;
}

export class Panel {
  /** `changed` is called after every change made by the user. */
  constructor(root, description, changed) {
    const { groups } = (this.description = description);
    this.root = root;
    this.groups = groups;
    this.sections = new Map(); // group id -> element
    this.changed = changed;
    this.rows = new Map(); // key -> { setting, element, reset, show() }
    this.switches = new Map(); // group id -> { group, input, fieldset, note }
    this.patterns = {}; // the random patterns of the world on screen
    root.replaceChildren(...groups.map((group, i) => this.makeGroup(group, i)));
  }

  /** Shows a scenario. `base` holds the values that "reset" goes back to. */
  load(values, base, learning) {
    this.values = values;
    this.base = base;
    this.learning = learning ?? this.learns(values);
    this.show();
  }

  learns(settings) {
    return settings.learning.multiply > 0 || settings.learning.remember > 0;
  }

  isOn(group, values = this.values) {
    if (group.needs && !this.isOn(this.groups.find((g) => g.id === group.needs), values)) return false;
    if (!group.switch) return true;
    if (group.switch === "learning") return values === this.values ? this.learning : this.learns(values);
    return get(values, group.switch);
  }

  setting(key) {
    return this.rows.get(key).setting;
  }

  /** Training has settings of its own and has no use for some of the others. */
  setView(view) {
    const { only_training, not_for_training } = this.description, training = view === "train";
    for (const [id, section] of this.sections) section.hidden = only_training.includes(id) && !training;
    for (const key of not_for_training) this.rows.get(key).element.inert = training;
  }

  /** Names of everything that is not the same in two settings, with both values in words. */
  differences(a, b) {
    const found = [];
    const add = (name, both) => { if (both[0] !== both[1]) found.push([name, ...both]); };
    for (const group of this.groups) {
      const on = [a, b].map((settings) => this.isOn(group, settings));
      if (group.switch) add(group.name, on.map((is) => (is ? "On" : "Off")));
      if (!on[0] || !on[1]) continue; // the values play no role in one of them
      for (const setting of group.settings) {
        const values = [a, b].map((settings) => get(settings, setting.key));
        if (same(...values)) continue;
        const words = values.map((value) => inWords(setting, value));
        add(setting.name, words[0] === words[1] ? ["Pattern 1", "Pattern 2"] : words);
      }
    }
    return found;
  }

  differs(key) {
    return !same(get(this.values, key), get(this.base, key));
  }

  /** Whether anything is different from the scenario. */
  get isChanged() {
    return !same(this.values, this.base) || this.learning !== this.learns(this.base);
  }

  /** Names of the settings that only a restart can bring into a run with these settings. */
  waiting(running, settings) {
    const names = [];
    for (const group of this.groups) {
      if (group.switch && !group.switch_live && get(settings, group.switch) !== get(running, group.switch))
        names.push(group.name);
      if (!this.isOn(group, settings)) continue; // its values do not matter
      for (const { key, name, live } of group.settings)
        if (!live && !same(get(settings, key), get(running, key))) names.push(name);
    }
    return names;
  }

  put(key, value) {
    set(this.values, key, value);
    this.show(key);
    this.changed();
  }

  /** Sets several values at once: { key: value }. */
  use(values) {
    for (const [key, value] of Object.entries(values)) {
      if (this.setting(key).kind === "share") this.share(key, value, this.shares().map((k) => [k, get(this.values, k)]));
      else set(this.values, key, value);
    }
    this.show();
    this.changed();
  }

  /** Updates everything on screen. The slider that is being moved stays where the hand put it. */
  show(moving) {
    for (const [key, row] of this.rows) {
      row.show(get(this.values, key), key === moving);
      row.reset.style.visibility = this.differs(key) ? "visible" : "hidden";
    }
    for (const { group, input, fieldset, note } of this.switches.values()) {
      const needed = group.needs && this.groups.find((g) => g.id === group.needs);
      const possible = !needed || this.isOn(needed);
      input.checked = group.switch === "learning" ? this.learning : get(this.values, group.switch);
      input.disabled = !possible;
      fieldset.disabled = !this.isOn(group);
      note.textContent = possible ? group.note : `Only works while “${needed.name}” is on.`;
    }
  }

  // Building the page

  makeGroup(group) {
    const isOpen = ["pathogen", "training"].includes(group.id); // at the start
    const body = make("fieldset", { id: `group-${group.id}`, hidden: !isOpen });
    const heading = make("button", { type: "button", "aria-expanded": isOpen, "aria-controls": body.id },
      icon("open"), group.name);
    const open = (value) => {
      body.hidden = !value;
      heading.setAttribute("aria-expanded", value);
    };
    heading.onclick = () => open(body.hidden);
    const top = make("div", { className: "group-top" }, make("h3", {}, heading));
    const note = make("p", { className: "help", textContent: group.note ?? "" });
    if (group.note) body.append(note);
    body.append(...group.settings.map((setting) => this.makeRow(setting)));
    if (group.switch) {
      const input = make("input", { type: "checkbox", role: "switch", "aria-label": group.name });
      input.onchange = () => {
        this.flip(group, input.checked);
        if (input.checked) open(true);
      };
      if (!group.switch_live) top.append(this.restartMark());
      top.append(input);
      this.switches.set(group.id, { group, input, fieldset: body, note });
    }
    const section = make("section", {}, top, body);
    this.sections.set(group.id, section);
    return section;
  }

  flip(group, on) {
    if (group.switch === "learning") {
      this.learning = on;
      if (on && !this.learns(this.values)) // it was off in the scenario, so there are no values yet
        for (const [key, value] of Object.entries(group.on)) set(this.values, key, get(this.values, key) || value);
    } else set(this.values, group.switch, on);
    this.show();
    this.changed();
  }

  restartMark() {
    return make("span", { className: "restart-mark", title: "Needs a restart", role: "img", "aria-label": "Needs a restart" },
      icon("restart"));
  }

  makeRow(setting) {
    const { key, name, help, kind, live } = setting;
    const id = `set-${key.replace(".", "-")}`;
    const makers = {
      number: this.makeNumber, share: this.makeNumber, seed: this.makeSeed,
      pair: this.makePair, choice: this.makeChoice, markers: this.makeMarkers,
    };
    const { controls, below = [], show } = makers[kind].call(this, setting, id);
    const reset = make("button", { type: "button", className: "reset", title: "Back to the scenario's value", "aria-label": `Reset ${name}` },
      icon("undo"));
    reset.onclick = () => this.resetRow(setting);
    const label = make("label", { htmlFor: id, id: `${id}-label` }, name);
    const top = make("div", { className: "setting-top" }, label);
    if (!live) top.append(this.restartMark());
    top.append(reset, ...controls);
    const element = make("div", { className: "setting" }, top, ...below, make("p", { className: "help", id: `${id}-help` }, help));
    this.rows.set(key, { setting, element, reset, show });
    return element;
  }

  resetRow(setting) {
    // The three shares only make sense together.
    const keys = setting.kind === "share" ? this.shares() : [setting.key];
    for (const key of keys) set(this.values, key, structuredClone(get(this.base, key)));
    this.show();
    this.changed();
  }

  shares() {
    return [...this.rows.values()].filter(({ setting }) => setting.kind === "share").map(({ setting }) => setting.key);
  }

  /** A slider and a field for the exact number. Both call `put` with the new value. */
  makeSlider(setting, id, label, put) {
    const { low, high, unit, curve, whole } = setting;
    const direct = curve === 1 && (whole || isPercent(setting)); // every position is one step
    const step = whole ? 1 : 0.01;
    const toPosition = (value) => (direct ? value / step : STEPS * ((value - low) / (high - low)) ** (1 / curve));
    const fromPosition = (position) => {
      if (direct) return clean(position * step);
      const value = low + (high - low) * (position / STEPS) ** curve;
      // Round numbers are easier to read and to remember.
      const rounded = whole ? Math.round(value) : Number(value.toPrecision(2));
      return limit(whole && rounded > 100 ? Math.round(rounded / 10) * 10 : rounded, setting);
    };
    const slider = make("input", {
      type: "range", min: direct ? low / step : 0, max: direct ? Math.round(high / step) : STEPS, step: 1,
      "aria-label": label, "aria-describedby": `${id}-help`,
    });
    const field = make("input", { type: "number", id, step: "any", min: toField(setting, low), max: toField(setting, high), inputMode: "decimal" });
    const speak = (value) => slider.setAttribute("aria-valuetext", `${plain.format(toField(setting, value))} ${unit}`);
    slider.oninput = () => put(fromPosition(Number(slider.value)), slider);
    field.onchange = () => {
      // An empty or unreadable field goes back to the last value.
      if (field.value === "") this.show();
      else put(fromField(setting, Number(field.value)), field);
    };
    field.onkeydown = (event) => { if (event.key === "Enter") field.blur(); };
    return {
      slider, field, unit: make("span", { className: "unit", textContent: unit }),
      show: (value, moving) => {
        if (!moving) slider.value = toPosition(value);
        speak(value);
        const text = plain.format(toField(setting, value));
        if (field.value !== text) field.value = text;
      },
    };
  }

  makeNumber(setting, id) {
    const isShare = setting.kind === "share";
    let started = null; // the shares before the hand began to move this slider
    const part = this.makeSlider(setting, id, setting.name, (value, source) => {
      this.held = source === part.slider ? part.slider : null;
      if (!isShare) return this.put(setting.key, value);
      started ??= this.shares().map((key) => [key, get(this.values, key)]);
      this.balance(setting.key, value, started);
      if (source !== part.slider) started = null;
    });
    part.slider.addEventListener("change", () => { started = null; });
    const worth = isShare ? [make("p", { className: "buys" })] : [];
    return {
      controls: [part.field, part.unit], below: [part.slider, ...worth],
      show: (value, moving) => {
        part.show(value, moving && this.held === part.slider);
        if (isShare) worth[0].textContent = buys(this.values.budget, setting.key, value);
      },
    };
  }

  /** Takes from the other two shares, or gives to them, in proportion to what they had. */
  balance(key, value, started) {
    this.share(key, value, started);
    this.put(key, get(this.values, key));
  }

  share(key, value, started) {
    const mine = Math.round(value * 100), rest = 100 - mine;
    const [[first, a], [second, b]] = started.filter(([other]) => other !== key);
    const part = Math.round(a + b > 0 ? (rest * a) / (a + b) : rest / 2);
    set(this.values, first, part / 100);
    set(this.values, second, (rest - part) / 100);
    set(this.values, key, mine / 100);
  }

  makePair(setting, id) {
    const parts = ["none", "all"].map((amount, i) => {
      const part = this.makeSlider(setting, i ? `${id}-all` : id, `${setting.name}, with ${amount} of the budget`, (value, source) => {
        this.held = source === part.slider ? part.slider : null;
        const both = [...get(this.values, setting.key)];
        both[i] = value;
        this.put(setting.key, both);
      });
      part.field.setAttribute("aria-label", `${setting.name}, with ${amount} of the budget`);
      part.line = make("div", { className: "pair" }, make("span", {}, i ? "All" : "None"), part.slider, part.field, part.unit);
      return part;
    });
    return {
      controls: [], below: parts.map((part) => part.line),
      show: (values, moving) => parts.forEach((part, i) => part.show(values[i], moving && this.held === part.slider)),
    };
  }

  makeSeed(setting, id) {
    const field = make("input", { type: "number", id, min: setting.low, max: setting.high, step: 1, inputMode: "numeric", "aria-describedby": `${id}-help` });
    field.onchange = () => {
      if (field.value === "") this.show();
      else this.put(setting.key, limit(Math.round(Number(field.value)), setting));
    };
    field.onkeydown = (event) => { if (event.key === "Enter") field.blur(); };
    const fresh = make("button", { type: "button", textContent: "New world" });
    fresh.onclick = () => this.newWorld();
    return {
      controls: [], below: [make("div", { className: "seed" }, field, fresh)],
      show: (value) => { field.value = value; },
    };
  }

  makeChoice(setting, id) {
    const select = make("select", { id, "aria-describedby": `${id}-help` },
      ...Object.entries(setting.options).map(([value, text]) => make("option", { value, textContent: text })));
    select.onchange = () => this.put(setting.key, select.value);
    return { controls: [], below: [select], show: (value) => { select.value = value; } };
  }

  makeMarkers(setting, id) {
    const { below: [select] } = this.makeChoice(setting, id);
    const own = make("div", { className: "patterns" });
    const buttons = setting.parts.map((name, part) => {
      const bits = Array.from({ length: 16 }, (_, i) => {
        const button = make("button", { type: "button", "aria-label": `${name}, bit ${i + 1}` });
        button.onclick = () => {
          const values = [...get(this.values, setting.key)];
          values[part] ^= 1 << (15 - i);
          this.put(setting.key, values);
        };
        return button;
      });
      own.append(make("span", {}, name), make("div", { role: "group", "aria-label": name }, ...bits));
      return bits;
    });
    select.onchange = () => {
      // An own pattern starts as the one in the world on screen.
      this.put(setting.key, select.value === OWN ? [...(this.patterns[setting.key] ?? [0, 0])] : select.value);
    };
    return {
      controls: [], below: [select, own],
      show: (value) => {
        const isOwn = Array.isArray(value);
        select.value = isOwn ? OWN : value;
        own.hidden = !isOwn;
        if (isOwn) buttons.forEach((bits, part) => bits.forEach((button, i) => {
          button.setAttribute("aria-pressed", ((value[part] >> (15 - i)) & 1) === 1);
        }));
      },
    };
  }

  newWorld() {
    this.put("seed", Math.floor(Math.random() * 100000));
    this.onNewWorld();
  }
}
