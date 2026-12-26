// Small line charts over time. All of them share the same time axis and the same pointer.
// They show one run in the colour of what is counted, or two in the colours of A and B.

const LABEL = 14; // room for the highest value above the line, in CSS pixels
const SHORTEST = 40; // ticks that the axis shows at least
const COLOURS = {
  healthy: "--healthy-line", pathogens: "--pathogen", active_machines: "--machine",
  memory_machines: "--memory", score: "--ink",
};
export const CHARTS = Object.keys(COLOURS);
const short = new Intl.NumberFormat("en", { maximumFractionDigits: 2 });

/** A round number at or a little above the value, so that the scale does not change all the time. */
function roundUp(value) {
  const unit = 10 ** Math.floor(Math.log10(Math.max(value, 1)));
  return [1, 1.5, 2, 3, 4, 5, 6, 8, 10].map((step) => step * unit).find((step) => step >= value);
}

export class Charts {
  /** `onHover` is called when the pointer picks another tick. */
  constructor(onHover) {
    this.onHover = onHover;
    this.hover = null; // the tick under the pointer
    const style = getComputedStyle(document.documentElement);
    this.colours = Object.fromEntries(CHARTS.map((name) => [name, style.getPropertyValue(COLOURS[name]).trim()]));
    this.letters = ["--a", "--b"].map((name) => style.getPropertyValue(name).trim());
    this.line = style.getPropertyValue("--line").trim();
    this.soft = style.getPropertyValue("--soft").trim();
    this.font = `11px ${getComputedStyle(document.body).fontFamily}`;
  }

  /** `sides` has the first counts of every run. */
  start(sides) {
    this.runs = sides.map((counts) => Object.fromEntries(CHARTS.map((name) => [name, [counts[name]]])));
    this.hover = null;
  }

  /** Goes on with only one of the runs. */
  keep(side) {
    this.runs = [this.runs[side]];
  }

  rescore(side, scores) {
    this.runs[side].score = scores;
  }

  /** The last tick of the longest run. */
  get last() {
    return Math.max(...this.runs.map((run) => run.healthy.length)) - 1;
  }

  /** Adds the ticks since the last picture, ending with the tick in `counts`. */
  add(side, { tick, steps }) {
    for (const name of CHARTS) {
      const values = this.runs[side][name], fresh = steps[name];
      fresh.forEach((value, i) => { values[tick - fresh.length + 1 + i] = value; });
    }
  }

  make(name) {
    const canvas = document.createElement("canvas");
    canvas.id = `chart-${name}`;
    canvas.className = "chart";
    canvas.setAttribute("aria-hidden", "true"); // the number beside it says the same
    const point = (event) => {
      const { last } = this;
      const at = Math.round((event.offsetX / canvas.clientWidth) * Math.max(last, SHORTEST));
      this.pointAt(Math.min(Math.max(at, 0), last));
    };
    canvas.addEventListener("pointermove", point);
    canvas.addEventListener("pointerdown", point);
    for (const type of ["pointerleave", "pointercancel"]) canvas.addEventListener(type, () => this.pointAt(null));
    return canvas;
  }

  pointAt(tick) {
    if (tick === this.hover) return;
    this.hover = tick;
    this.onHover();
  }

  value(side, name) {
    return this.runs[side][name][this.hover];
  }

  /** `marks` are ticks with an event, like the arrival of machines. */
  draw(marks) {
    for (const name of CHARTS) {
      const canvas = document.getElementById(`chart-${name}`);
      if (canvas?.clientWidth) this.drawOne(canvas, name, marks);
    }
  }

  drawOne(canvas, name, marks) {
    const runs = this.runs.map((run) => run[name]), { last } = this;
    const colours = runs.length > 1 ? this.letters : [this.colours[name]];
    const width = canvas.clientWidth, height = canvas.clientHeight, ratio = Math.min(devicePixelRatio, 2);
    if (canvas.width !== Math.round(width * ratio)) canvas.width = Math.round(width * ratio);
    if (canvas.height !== Math.round(height * ratio)) canvas.height = Math.round(height * ratio);
    const pen = canvas.getContext("2d");
    pen.setTransform(ratio, 0, 0, ratio, 0, 0);
    pen.clearRect(0, 0, width, height);

    let low = 0, high = 0;
    for (const values of runs) for (const value of values) {
      if (value < low) low = value;
      if (value > high) high = value;
    }
    high = name === "score" ? 1 : roundUp(high);
    if (low < 0) low = Math.floor(low * 4) / 4;
    const right = width - 4, bottom = height - 3;
    const x = (tick) => (tick / Math.max(last, SHORTEST)) * right;
    const y = (value) => bottom - ((value - low) / (high - low)) * (bottom - LABEL);
    const stroke = (colour, thickness, path) => {
      pen.strokeStyle = colour;
      pen.lineWidth = thickness;
      pen.beginPath();
      path();
      pen.stroke();
    };

    for (const level of new Set([low, 0, high]))
      stroke(this.line, 1, () => { pen.moveTo(0, Math.round(y(level)) + 0.5); pen.lineTo(width, Math.round(y(level)) + 0.5); });
    for (const mark of marks)
      if (mark > 0 && mark <= last) stroke(this.line, 1, () => { pen.moveTo(x(mark), LABEL); pen.lineTo(x(mark), bottom); });
    pen.font = this.font;
    pen.fillStyle = this.soft;
    pen.fillText(low < 0 ? `${short.format(low)} to ${short.format(high)}` : short.format(high), 0, LABEL - 4);

    // More ticks than pixels: draw the lowest and highest value of each pixel, so that no peak gets lost.
    const line = (values) => {
      const last = values.length - 1;
      const group = Math.max(1, Math.floor(last / (width * 2)));
      let begun = false;
      const to = (tick, value) => {
        if (begun) pen.lineTo(x(tick), y(value));
        else pen.moveTo(x(tick), y(value));
        begun = true;
      };
      for (let from = 0; from <= last; from += group) {
        if (group === 1) {
          if (values[from] !== undefined) to(from, values[from]);
          continue;
        }
        const part = values.slice(from, from + group).filter((value) => value !== undefined);
        if (part.length) {
          to(from, Math.min(...part));
          to(from, Math.max(...part));
        }
      }
      if (group > 1) to(last, values[last]);
    };
    pen.lineJoin = "round";
    runs.forEach((values, i) => stroke(colours[i], 2, () => line(values)));
    const dot = (values, i, tick) => {
      if (values[tick] === undefined) return;
      pen.fillStyle = colours[i];
      pen.beginPath();
      pen.arc(x(tick), y(values[tick]), 3, 0, 7);
      pen.fill();
    };
    if (this.hover === null) return runs.forEach((values, i) => dot(values, i, values.length - 1));
    stroke(this.soft, 1, () => { pen.moveTo(x(this.hover), LABEL); pen.lineTo(x(this.hover), bottom); });
    runs.forEach((values, i) => dot(values, i, this.hover));
  }
}
