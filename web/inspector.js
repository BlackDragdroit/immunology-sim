// The close-up of one cell or machine. The answers come from immunosim/explain.py.

const number = new Intl.NumberFormat("en");
const plural = (n, one, many) => `${number.format(n)} ${n === 1 ? one : many}`;

function make(tag, className, ...children) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  element.append(...children);
  return element;
}

function chance(value) {
  const percent = 100 * value;
  if (percent < 0.1) return percent === 0 ? "0%" : "less than 0.1%";
  if (percent > 99.9 && percent < 100) return "more than 99.9%";
  return `${percent < 10 || (percent > 99 && percent < 100) ? percent.toFixed(1) : Math.round(percent)}%`;
}

/** Why the two receptors lead to this decision, as one sentence. */
function decision({ yes: [first, second], fits }, rule) {
  const result = fits ? "so the machine attacks." : "so the machine leaves it alone.";
  if (rule === "ONE") return `Receptor 1 says ${first ? "yes" : "no"}, ${result}`;
  if (first === second) return `Both receptors say ${first ? "yes" : "no"}, ${result}`;
  const says = (answer) => (first === answer ? 1 : 2);
  if (rule === "OR") return `Receptor ${says(true)} says yes, and one yes is enough, ${result}`;
  return `Receptor ${says(false)} says no, and both are needed, ${result}`;
}

/** Marker and receptor on top of each other. Bits that agree are bright. */
function bits(marker, receptor) {
  const row = make("div", "bits");
  row.setAttribute("aria-hidden", "true");
  for (let bit = 15; bit >= 0; bit--) {
    const above = (marker >> bit) & 1, below = (receptor >> bit) & 1;
    row.append(make("span", above === below ? "same" : "", make("i", above ? "on" : ""), make("i", below ? "on" : "")));
  }
  return row;
}

function comparison(title, info, { rule, threshold, misread, shield }, slime) {
  const block = make("div", "comparison", make("h3", "", title));
  for (const i of rule === "ONE" ? [0] : [0, 1]) {
    const answer = make("strong", info.yes[i] ? "yes" : "no", info.yes[i] ? "Yes" : "No");
    block.append(
      make("p", "pair-title", `Marker ${i + 1} and receptor ${i + 1}`, answer),
      bits(info.markers[i], info.receptors[i]),
      make("p", "help", `${info.matches[i]} of 16 bits fit, ${threshold} are needed.`),
    );
  }
  block.append(make("p", "decision", decision(info, rule)));
  const reasons = [misread > 0 && "misread bits", slime && shield > 0 && "slime"].filter(Boolean);
  if (reasons.length)
    block.append(make("p", "help", `Counting ${reasons.join(" and ")}, it attacks ${chance(info.chance)} of the times it lands here.`));
  return block;
}

function describeSquare(info, names) {
  const { kind, design, best } = info;
  if (kind === "empty") {
    const text = info.on_implant ? "Nobody holds this part of the implant yet." : "The cell that lived here is gone.";
    return { title: info.on_implant ? "Bare implant" : "Empty place", swatch: "bare", body: [make("p", "", text)] };
  }
  const isPathogen = kind === "pathogen";
  const origin = isPathogen ? "the pathogen that started the infection" : "the healthy pattern";
  const body = [make("p", "help", info.changed
    ? `${info.changed} of its 32 marker bits differ from ${origin}.`
    : `Its markers are exactly like ${origin}.`)];
  if (info.slime) body.push(make("p", "help", `It sits under slime, which stops ${chance(design.shield)} of the attacks.`));
  if (!info.at_work) body.unshift(make("p", "decision", "No machines are at work right now."));
  else {
    const fitting = info.fitting
      ? `${number.format(info.fitting)} of ${plural(info.at_work, "machine", "machines")} at work ${info.fitting === 1 ? "fits" : "fit"} it.`
      : `None of the ${plural(info.at_work, "machine", "machines")} at work fits it.`;
    body.unshift(make("p", "decision", fitting));
    const title = `${info.fitting ? "Best fit" : "Closest"}: machine ${best.number}`;
    body.push(comparison(title, best, design, info.slime));
  }
  return { title: isPathogen ? names.pathogen : names.cell, swatch: kind, body };
}

function describeMachine(info, names) {
  if (info.gone) return { title: `Machine ${info.number}`, swatch: "machine", body: [make("p", "", "Its lifetime is over, so it is gone.")] };
  const life = info.resting
    ? "It rests as memory, because it or the machine it was copied from attacked near an alarm. A strong alarm wakes it."
    : `It works for ${plural(info.ticks_left, "more tick", "more ticks")}.`;
  const past = info.veteran && !info.resting ? " It, or the machine it was copied from, has already attacked near an alarm." : "";
  const fits = info.pathogens
    ? `Fits ${number.format(info.pathogens_fitting)} of ${plural(info.pathogens, names.pathogen.toLowerCase(), names.pathogens.toLowerCase())}`
    : `Fits no ${names.pathogens.toLowerCase()}, because none are left,`;
  const healthy = `${number.format(info.healthy_fitting)} of ${plural(info.healthy, names.cell.toLowerCase(), names.cells.toLowerCase())}`;
  return {
    title: info.resting ? `Memory machine ${info.number}` : `Machine ${info.number}`,
    swatch: info.resting ? "memory" : "machine",
    body: [
      make("p", "decision", `${fits} and ${healthy}.`),
      make("p", "help", `${life}${past} Its receptors never change.`),
      comparison(`The ${info.pathogens ? "most common" : "first"} ${names.pathogen.toLowerCase()}${info.pathogens ? " now" : ""}`, info.against_pathogen, info.design),
      comparison("The healthy pattern", info.against_healthy, info.design),
    ],
  };
}

export class Inspector {
  constructor(root) {
    this.root = root;
  }

  /** `letter` is A or B in a comparison. */
  show(info, names, letter) {
    const text = JSON.stringify([info, names, letter]);
    if (text === this.shown) return;
    this.shown = text;
    const { title, swatch, body } = info.type === "machine" ? describeMachine(info, names) : describeSquare(info, names);
    const chip = this.root.querySelector(".letter");
    chip.className = `letter ${letter}`;
    chip.textContent = letter;
    chip.hidden = !letter;
    this.root.querySelector(".swatch").className = `swatch ${swatch}`;
    this.root.querySelector("h2").textContent = title;
    this.root.querySelector(".body").replaceChildren(...body);
    this.root.hidden = false;
  }

  hide() {
    this.shown = null;
    this.root.hidden = true;
  }
}
