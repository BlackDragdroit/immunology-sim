// One run on the screen: its settings, its pictures and its world. A comparison has two of them.

import { effective } from "/settings.js";
import { World } from "/world.js";

export class Side {
  /** `onView` and `onPick` are told which side it was. */
  constructor(onView, onPick) {
    const make = (tag, className) => Object.assign(document.createElement(tag), { className });
    this.element = make("div", "side");
    this.canvas = make("canvas", "world");
    this.canvas.tabIndex = 0;
    this.canvas.setAttribute("role", "img");
    this.canvas.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && this.run) onPick(this, this.world.pick(this.world.width / 2, this.world.height / 2));
    });
    const ring = make("div", "ring");
    ring.hidden = true;
    ring.setAttribute("aria-hidden", "true");
    this.label = make("p", "side-label");
    this.phase = document.createElement("span");
    this.element.append(this.canvas, ring, this.label);
    this.world = new World(this.canvas, ring, () => onView(this), (target) => onPick(this, target));

    this.scenario = null; // the id of the chosen one
    this.draft = null; // { values, learning }: its settings with the changes made by the user
    this.run = null; // description of the current run, see Run.describe() in ui.py
    this.before = this.now = this.next = null; // pictures: the last one, the current one, one in advance
    this.changing = false; // changed settings are on their way to the server
    this.sent = ""; // the settings that the server has already seen
    this.refused = null; // why it did not accept them
    this.changedAfterEnd = false;
  }

  /** Its place in the comparison: "A", "B", or "" if there is only one. */
  name(letter) {
    this.letter = letter;
    const chip = Object.assign(document.createElement("b"), { className: `letter ${letter}`, textContent: letter });
    this.label.replaceChildren(chip, this.phase);
    this.label.hidden = !letter;
    this.canvas.setAttribute("aria-label",
      `The simulated tissue${letter && ` of ${letter}`}. The counts beside it describe what it shows. Press Enter for a close-up of the middle.`);
  }

  get settings() {
    return effective(this.draft);
  }

  begin(run, first) {
    this.run = run;
    this.before = this.now = first;
    this.next = this.refused = null;
    this.changedAfterEnd = false;
    this.world.start(run.size, run.implant_radius);
    this.world.show(first, first);
  }

  /** Moves on to the next picture. */
  turn() {
    [this.before, this.now, this.next] = [this.now, this.next, null];
    this.world.show(this.before, this.now);
  }

  get finished() {
    return !!this.now?.counts.finished;
  }

  get hasImplant() {
    return this.run.implant_radius !== null;
  }
}
