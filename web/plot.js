// Line plots for the results of tests and training, with 95% margins as shading.

const SVG = "http://www.w3.org/2000/svg";
const HEIGHT = 248, LEFT = 44, RIGHT = 14, TOP = 10, BOTTOM = 44; // CSS pixels

function draw(tag, properties, ...children) {
  const element = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(properties)) element.setAttribute(name, value);
  element.append(...children);
  return element;
}

function make(tag, className, ...children) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  element.append(...children);
  return element;
}

/** Round numbers that cover the range. */
function ticks(low, high) {
  const rough = (high - low) / 4, unit = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 2.5, 5, 10].map((n) => n * unit).find((n) => n >= rough * 0.999);
  const first = Math.floor(low / step + 1e-9), last = Math.ceil(high / step - 1e-9);
  return Array.from({ length: last - first + 1 }, (_, i) => Number(((first + i) * step).toPrecision(8)));
}

export class Plot {
  /** `xText` and `yText` turn values into words. The axis always shows `limits` and never goes beyond `bounds`. */
  constructor({ title, note = "", xName, xText = String, yText, limits = [0, 1], bounds = [-Infinity, 1] }) {
    Object.assign(this, { xName, xText, yText, limits, bounds });
    this.lines = [];
    this.at = null; // the x value under the pointer
    this.legend = make("div", "plot-legend");
    this.area = make("div", "plot-area");
    this.tip = make("div", "plot-tip");
    this.tip.hidden = true;
    this.element = make("figure", "plot", make("figcaption", "", make("h3", "", title)), this.legend, this.area);
    if (note) this.element.firstElementChild.append(make("p", "help", note));
    this.area.addEventListener("pointermove", (event) => this.point(event));
    this.area.addEventListener("pointerdown", (event) => this.point(event));
    for (const type of ["pointerleave", "pointercancel"]) this.area.addEventListener(type, () => { this.at = null; this.draw(); });
    new ResizeObserver(() => this.draw()).observe(this.area);
  }

  /** `lines` are { name, colour, points: [[x, y, margin]] }. */
  show(lines, xName = this.xName) {
    this.lines = lines.filter((line) => line.points.length);
    this.xName = xName;
    this.at = null;
    this.legend.hidden = lines.length < 2;
    this.legend.replaceChildren(...lines.map(({ name, colour }) => {
      const key = make("i");
      key.style.background = `var(${colour})`;
      return make("span", "", key, name);
    }));
    this.draw();
  }

  point(event) {
    if (!this.lines.length) return;
    const place = event.clientX - this.area.getBoundingClientRect().left;
    const at = this.xs.reduce((best, x) => (Math.abs(this.x(x) - place) < Math.abs(this.x(best) - place) ? x : best));
    if (at === this.at) return;
    this.at = at;
    this.draw();
  }

  draw() {
    const width = this.area.clientWidth;
    if (!width) return;
    const all = this.lines.flatMap((line) => line.points);
    this.xs = [...new Set(all.map(([x]) => x))].sort((a, b) => a - b);
    const xs = this.xs.length ? this.xs : [0, 1];
    const levels = ticks(
      Math.max(this.bounds[0], Math.min(this.limits[0], ...all.map(([, y, margin = 0]) => y - margin))),
      Math.min(this.bounds[1], Math.max(this.limits[1], ...all.map(([, y]) => y))),
    );
    const [low, high] = [levels[0], levels.at(-1)], first = xs[0], last = xs.at(-1);
    const x = (this.x = (value) => (last === first ? (LEFT + width - RIGHT) / 2 : LEFT + ((value - first) / (last - first)) * (width - LEFT - RIGHT)));
    const y = (value) => HEIGHT - BOTTOM - ((Math.min(Math.max(value, low), high) - low) / (high - low)) * (HEIGHT - BOTTOM - TOP);
    const svg = draw("svg", { width, height: HEIGHT, role: "img", "aria-label": this.element.querySelector("h3").textContent });

    for (const level of levels) {
      svg.append(draw("line", { x1: LEFT, x2: width - RIGHT, y1: y(level), y2: y(level), class: level === 0 ? "zero" : "" }));
      svg.append(draw("text", { x: LEFT - 8, y: y(level) + 4, "text-anchor": "end" }, this.yText(level)));
    }
    // Only as many labels as there is room for.
    const longest = Math.max(1, ...this.xs.map((value) => this.xText(value).length));
    const room = 7 * longest + 14, every = Math.ceil(this.xs.length / Math.max(2, Math.floor((width - LEFT) / room)));
    let end = -Infinity;
    this.xs.forEach((value, i) => {
      if (i % every || x(value) - end < room * 0.8) return;
      end = x(value);
      svg.append(draw("text", { x: x(value), y: HEIGHT - BOTTOM + 18, "text-anchor": "middle" }, this.xText(value)));
    });
    svg.append(draw("text", { x: (LEFT + width - RIGHT) / 2, y: HEIGHT - 6, "text-anchor": "middle" }, this.xName));
    if (this.at !== null) svg.append(draw("line", { x1: x(this.at), x2: x(this.at), y1: TOP, y2: HEIGHT - BOTTOM, class: "pointer" }));
    for (const { colour, points } of this.lines) {
      const style = `--colour: var(${colour})`;
      const path = (list) => list.map(([px, py]) => `${x(px).toFixed(1)},${y(py).toFixed(1)}`).join(" ");
      if (points.some(([, , margin]) => margin)) {
        const edge = [...points.map(([px, py, m]) => [px, py + m]), ...points.map(([px, py, m]) => [px, py - m]).reverse()];
        svg.append(draw("polygon", { points: path(edge), style }));
      }
      svg.append(draw("polyline", { points: path(points), style }));
    }
    const dots = this.xs.length * 14 < width; // too many would hide the line
    for (const { colour, points } of this.lines) for (const [px, py] of points)
      if (dots || px === this.at || points.length === 1)
        svg.append(draw("circle", { cx: x(px), cy: y(py), r: px === this.at ? 5 : 4, style: `--colour: var(${colour})` }));
    this.area.replaceChildren(svg, this.tip);
    this.describe(width);
  }

  /** The numbers under the pointer. */
  describe(width) {
    this.tip.hidden = this.at === null;
    if (this.at === null) return;
    this.tip.replaceChildren(make("strong", "", `${this.xName}: ${this.xText(this.at)}`), ...this.lines.flatMap((line) => {
      const point = line.points.find(([x]) => x === this.at);
      if (!point) return [];
      const key = make("i");
      key.style.background = `var(${line.colour})`;
      const margin = point[2] ? ` ± ${this.yText(point[2])}` : "";
      return [make("span", "", key, line.name, make("b", "", `${this.yText(point[1])}${margin}`))];
    }));
    const place = this.x(this.at), left = place > width / 2;
    this.tip.style.left = left ? "" : `${place + 12}px`;
    this.tip.style.right = left ? `${width - place + 12}px` : "";
  }
}
