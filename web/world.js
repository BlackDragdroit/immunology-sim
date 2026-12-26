// Draws the world on the graphics card. Knows nothing about the rules, only how things look.

const EMPTY = 0, HEALTHY = 1, PATHOGEN = 2, SLIME = 4; // as in core.py and ui.py
const MAX_SQUARE = 90; // largest size of one square on screen, in CSS pixels
const calm = matchMedia("(prefers-reduced-motion: reduce)");

const TISSUE_VERTEX = `#version 300 es
void main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0, 0, 1); }`;

const TISSUE_FRAGMENT = `#version 300 es
precision highp float;
uniform sampler2D cells;   // per square: before, now, flash of a killed pathogen, flash of a killed healthy cell
uniform sampler2D fields;  // alarm before, alarm now, pathogen glow before, pathogen glow now
uniform vec2 view, centre;
uniform float scale, size, progress, time, radius, detail;
out vec4 color;

vec2 random(vec2 p) {
  vec3 a = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
  a += dot(a, a.yzx + 33.33);
  return fract((a.xx + a.yz) * a.zy);
}
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(random(i).x, random(i + vec2(1, 0)).x, f.x),
             mix(random(i + vec2(0, 1)).x, random(i + 1.0).x, f.x), f.y);
}

vec3 paint(int square, vec2 world, vec2 luck, float middle, float border, vec3 bare) {
  bool slimy = square >= 4;
  int kind = square % 4;
  if (kind == 0) return bare;
  // A thin dark gap between cells. From far away it would only flicker, so it fades out.
  float gap = mix(1.0, smoothstep(0.02, 0.09, border), detail);
  float core = smoothstep(0.30, 0.10, middle);
  if (kind == 1) {
    vec3 body = mix(vec3(0.045, 0.165, 0.235), vec3(0.075, 0.245, 0.33), luck.x);
    float rim = smoothstep(0.20, 0.07, border) * detail;
    return (body + vec3(0.05, 0.16, 0.20) * rim + vec3(0.09, 0.26, 0.32) * core * detail) * mix(0.35, 1.0, gap);
  }
  vec3 body = mix(vec3(0.80, 0.25, 0.07), vec3(1.0, 0.44, 0.15), luck.x) + vec3(0.25, 0.28, 0.16) * core * detail;
  if (!slimy) return body * mix(0.3, 1.0, gap);
  // Slime is one wet film, so it hides the gaps between the cells below it.
  float wave = noise(world * 0.9 + vec2(time * 0.12, 0)) * 0.6 + noise(world * 2.3 - vec2(0, time * 0.1)) * 0.4;
  float shine = smoothstep(0.60, 0.80, wave);
  return mix(body * mix(0.8, 1.0, gap), vec3(0.50, 0.50, 0.12), 0.62) + vec3(0.42, 0.45, 0.26) * shine;
}

void main() {
  vec2 world = vec2(gl_FragCoord.x - view.x * 0.5, view.y * 0.5 - gl_FragCoord.y) / scale + centre;
  if (any(lessThan(world, vec2(0))) || any(greaterThanEqual(world, vec2(size)))) {
    color = vec4(0.027, 0.043, 0.059, 1);
    return;
  }
  // Every square gets an irregular cell around a slightly shifted middle point.
  vec2 home = floor(world), nearest = home, to_nearest = vec2(9), to_second = vec2(9);
  float near = 99.0, second = 99.0;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    vec2 square = home + vec2(x, y);
    vec2 to = square + 0.5 + (random(mod(square, size)) - 0.5) * 0.62 - world;
    float d = dot(to, to);
    if (d < near) { second = near; to_second = to_nearest; near = d; to_nearest = to; nearest = square; }
    else if (d < second) { second = d; to_second = to; }
  }
  float border = dot(0.5 * (to_nearest + to_second), normalize(to_second - to_nearest));
  vec2 square = mod(nearest, size), luck = random(square + 71.0);
  vec4 cell = texelFetch(cells, ivec2(square), 0);
  int before = int(cell.r * 255.0 + 0.5), now = int(cell.g * 255.0 + 0.5);

  vec2 from_middle = square - floor(size * 0.5);
  vec2 exact = world - floor(size * 0.5) - 0.5;
  float distance = length(exact);
  vec3 bare = vec3(0.016, 0.026, 0.034);
  if (radius > 0.0 && dot(from_middle, from_middle) <= radius * radius) {
    // Turned metal: fine rings and a soft reflection.
    float angle = atan(exact.y, exact.x);
    bare = vec3(0.20, 0.225, 0.245) + (random(vec2(floor(distance * 2.5), 3.0)).x - 0.5) * 0.022
         + 0.10 * pow(abs(cos(angle - 0.9)), 10.0);
  }

  float middle = sqrt(near);
  vec3 result = mix(paint(before, world, luck, middle, border, bare),
                    paint(now, world, luck, middle, border, bare), smoothstep(0.0, 1.0, progress));
  float infected = mix(float(before % 4 == 2), float(now % 4 == 2), progress);

  vec4 field = texture(fields, world / size);
  float alarm = mix(field.r, field.g, progress), glow = mix(field.b, field.a, progress);
  result += vec3(0.42, 0.13, 0.80) * alarm * mix(0.62, 0.10, infected);
  result += vec3(0.62, 0.17, 0.03) * glow * mix(0.55, 0.15, infected);
  result += vec3(1.0, 0.86, 0.62) * cell.b * smoothstep(0.75, 0.0, middle);
  result += vec3(0.45, 0.80, 1.0) * cell.a * smoothstep(0.75, 0.0, middle);
  if (radius > 0.0) {
    float ring = 1.0 - smoothstep(0.6, 1.8, abs(distance - radius - 0.5) * scale);
    result = mix(result, vec3(0.72, 0.80, 0.85), ring * 0.7);
  }
  color = vec4(result, 1);
}`;

const MACHINE_VERTEX = `#version 300 es
layout(location = 0) in vec4 path;    // from x, y to x, y
layout(location = 1) in vec4 looks;   // visible at the start, at the end, 1 for memory, turn
uniform vec2 view, centre;
uniform float scale, size, progress, smallest;
out float visible, memory, dot_size;
out vec2 turn;
void main() {
  // Leaving on one side means coming back on the other.
  vec2 at = (mod(mix(path.xy, path.zw, progress), size) - centre) * scale / (view * 0.5);
  gl_Position = vec4(at.x, -at.y, 0, 1);
  dot_size = max(smallest, scale * 0.27);
  gl_PointSize = dot_size * 5.0;
  visible = mix(looks.x, looks.y, progress);
  memory = looks.z;
  turn = vec2(cos(looks.w), sin(looks.w));
}`;

const MACHINE_FRAGMENT = `#version 300 es
precision highp float;
in float visible, memory, dot_size;
in vec2 turn;
uniform float close_up;
out vec4 color;
float arm(vec2 p, vec2 a, vec2 b) {
  vec2 ab = b - a;
  return length(p - a - ab * clamp(dot(p - a, ab) / dot(ab, ab), 0.0, 1.0));
}
void main() {
  vec2 p = (gl_PointCoord - 0.5) * 5.0;  // 1 = radius of the body
  float edge = 1.2 / dot_size, shape;
  vec3 tint;
  if (memory > 0.5) {
    shape = (abs(p.x) + abs(p.y) - 1.35) * 0.707;
    tint = vec3(1.0, 0.78, 0.20);
  } else {
    p = mat2(turn, -turn.y, turn.x) * p;
    shape = length(p) - 0.9;
    // Its two receptors, only drawn when there is room for them.
    float arms = min(arm(p, vec2(0.35, 0.7), vec2(0.75, 1.55)), arm(p, vec2(-0.35, 0.7), vec2(-0.75, 1.55))) - 0.2;
    shape = mix(shape, min(shape, arms), close_up);
    tint = mix(vec3(0.87, 0.97, 1.0), vec3(0.55, 0.78, 0.86), smoothstep(0.5, 0.2, length(p)) * close_up);
  }
  float body = 1.0 - smoothstep(-edge, edge, shape);
  float outline = 1.0 - smoothstep(-edge, edge, shape - 0.38);
  float halo = 0.16 * exp(-2.2 * max(shape, 0.0));
  float cover = max(body, outline * 0.72);
  color = vec4(tint * (body + halo * (1.0 - cover)) + vec3(0.01, 0.03, 0.045) * (cover - body), cover) * visible;
}`;

/** Where a machine stands within its square, so that crowds do not stand in rows. */
const spot = (number) => [0.22 + 0.56 * ((number * 0.618034) % 1), 0.22 + 0.56 * ((number * 0.754878) % 1)];

/** The same numbers as random() in the shader, to know which irregular cell is where. */
function random(x, y) {
  const fract = (value) => value - Math.floor(value);
  let a = fract(x * 0.1031), b = fract(y * 0.103), c = fract(x * 0.0973);
  const more = a * (b + 33.33) + b * (c + 33.33) + c * (a + 33.33);
  a += more; b += more; c += more;
  return [fract((a + b) * c), fract((a + c) * b)];
}

/** Unpacks what ui.py's Run.picture() packed. */
export function unpack(buffer, size) {
  const length = new DataView(buffer).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)));
  let at = 4 + length;
  const next = (Type, count) => {
    const values = new Type(buffer, at, count);
    at += values.byteLength;
    return values;
  };
  const n = header.machines;
  return {
    counts: header,
    numbers: next(Uint32Array, n), rows: next(Uint16Array, n), cols: next(Uint16Array, n),
    squares: next(Uint8Array, size * size), alarm: next(Uint8Array, size * size), resting: next(Uint8Array, n),
  };
}

/** How many pathogens are around each square, smoothed. The edges wrap around. */
function blur(squares, size) {
  let from = Float32Array.from(squares, (s) => (s % SLIME === PATHOGEN ? 255 : 0));
  for (let pass = 0; pass < 4; pass++) { // sideways and, by swapping rows and columns, up and down
    const to = new Float32Array(from.length);
    for (let row = 0; row < size; row++) {
      let sum = 0;
      for (let k = -2; k <= 2; k++) sum += from[row * size + ((k + size) % size)];
      for (let col = 0; col < size; col++) {
        to[col * size + row] = sum / 5;
        sum += from[row * size + ((col + 3) % size)] - from[row * size + ((col - 2 + size) % size)];
      }
    }
    from = to;
  }
  return from;
}

export class World {
  /** `ring` marks the selected cell or machine, `onPick` is told about clicks. */
  constructor(canvas, ring, onView, onPick) {
    this.canvas = canvas;
    this.ring = ring;
    this.onPick = onPick;
    this.selected = null;
    this.onView = onView; // called when the view changed, so that a paused world is drawn again
    const gl = (this.gl = canvas.getContext("webgl2", { alpha: false, antialias: false }));
    if (!gl) throw new Error("This browser cannot draw the world because WebGL 2 is missing or switched off.");
    this.tissue = this.program(TISSUE_VERTEX, TISSUE_FRAGMENT);
    this.dots = this.program(MACHINE_VERTEX, MACHINE_FRAGMENT);
    this.cellsTexture = this.texture(gl.NEAREST);
    this.fieldsTexture = this.texture(gl.LINEAR);
    this.noPoints = gl.createVertexArray();
    this.points = gl.createVertexArray();
    this.pointBuffer = gl.createBuffer();
    gl.bindVertexArray(this.points);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.pointBuffer);
    for (const place of [0, 1]) {
      gl.enableVertexAttribArray(place);
      gl.vertexAttribPointer(place, 4, gl.FLOAT, false, 32, place * 16);
    }
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    this.zoom = 1;
    this.follow();
  }

  program(vertex, fragment) {
    const gl = this.gl, program = gl.createProgram();
    for (const [type, code] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, code);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS) && !gl.isContextLost())
        throw new Error(`The graphics card could not prepare the world: ${gl.getShaderInfoLog(shader)}`);
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    const places = {};
    const count = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS) ?? 0;
    for (let i = 0; i < count; i++) {
      const { name } = gl.getActiveUniform(program, i);
      places[name] = gl.getUniformLocation(program, name);
    }
    return { program, places };
  }

  texture(filter) {
    const gl = this.gl, texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    return texture;
  }

  upload(texture, bytes) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, this.size, this.size, 0, gl.RGBA, gl.UNSIGNED_BYTE, bytes);
  }

  /** A new world. Keeps the zoom if the size stays the same. */
  start(size, radius) {
    if (size !== this.size) {
      this.size = size;
      this.fit();
    }
    this.radius = radius ?? 0;
    this.cells = new Uint8Array(size * size * 4);
    this.fields = new Uint8Array(size * size * 4);
    this.flashes = [new Float32Array(size * size), new Float32Array(size * size)];
    this.glow = null;
  }

  /** Moves on to the next picture. draw() then blends from `before` to `now`. */
  show(before, now) {
    const { cells, fields, flashes } = this;
    this.before = before;
    this.now = now;
    const glowBefore = this.glow ?? blur(before.squares, this.size);
    this.glow = blur(now.squares, this.size);
    for (let i = 0; i < now.squares.length; i++) {
      const old = before.squares[i], fresh = now.squares[i];
      cells[4 * i] = old;
      cells[4 * i + 1] = fresh;
      fields[4 * i] = before.alarm[i];
      fields[4 * i + 1] = now.alarm[i];
      fields[4 * i + 2] = glowBefore[i];
      fields[4 * i + 3] = this.glow[i];
      if (fresh === EMPTY && old !== EMPTY && !calm.matches) flashes[old === HEALTHY ? 1 : 0][i] = 1;
    }
    this.upload(this.fieldsTexture, fields);
    this.setMachines(before, now);
  }

  setMachines(before, now) {
    const known = new Map();
    before.numbers.forEach((number, i) => known.set(number, i));
    const values = [];
    const add = (x0, y0, x1, y1, start, end, resting, number) => {
      const [dx, dy] = spot(number);
      values.push(x0 + dx, y0 + dy, x1 + dx, y1 + dy, start, end, resting, (number * 2.399) % 6.283);
    };
    const towards = (from, to) => this.towards(from, to);
    now.numbers.forEach((number, i) => {
      const x = now.cols[i], y = now.rows[i], resting = now.resting[i], old = known.get(number);
      if (old === undefined) {
        add(x, y, x, y, 0, 1, resting, number); // released, or a new copy
        return;
      }
      known.delete(number);
      const x0 = before.cols[old], y0 = before.rows[old];
      const jumped = (resting || before.resting[old]) && (x !== x0 || y !== y0);
      if (jumped || resting !== before.resting[old]) {
        add(x0, y0, x0, y0, 1, 0, before.resting[old], number);
        add(x, y, x, y, 0, 1, resting, number);
      } else add(x0, y0, towards(x0, x), towards(y0, y), 1, 1, resting, number);
    });
    for (const [number, i] of known) // their lifetime is over
      add(before.cols[i], before.rows[i], before.cols[i], before.rows[i], 1, 0, before.resting[i], number);
    this.pointCount = values.length / 8;
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.pointBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(values), gl.DYNAMIC_DRAW);
  }

  /** The shortest way from one row or column to another, which may lead across the edge. */
  towards(from, to) {
    const half = this.size / 2;
    return to - from > half ? to - this.size : from - to > half ? to + this.size : to;
  }

  /** Where machine number i of the current picture is drawn at the moment. */
  whereIs(i, progress, old = this.before.numbers.indexOf(this.now.numbers[i])) {
    const { before, now, size } = this, [dx, dy] = spot(now.numbers[i]);
    let x = now.cols[i], y = now.rows[i];
    if (old >= 0 && !now.resting[i] && !before.resting[old]) { // memory jumps instead of walking
      x = before.cols[old] + (this.towards(before.cols[old], x) - before.cols[old]) * progress;
      y = before.rows[old] + (this.towards(before.rows[old], y) - before.rows[old]) * progress;
    }
    return [(x + dx + size) % size, (y + dy + size) % size];
  }

  /** What is at this place of the canvas: {machine}, {row, col} or null outside the world. */
  pick(px, py) {
    const { now, size, scale } = this;
    if (!now) return null;
    const x = this.x + (px - this.width / 2) / scale, y = this.y + (py - this.height / 2) / scale;
    if (x < 0 || y < 0 || x >= size || y >= size) return null;
    let nearest = Math.max(7, scale * 0.3) / scale, machine = null;
    const known = new Map();
    this.before.numbers.forEach((number, i) => known.set(number, i));
    for (let i = 0; i < now.numbers.length; i++) {
      const [mx, my] = this.whereIs(i, this.progress, known.get(now.numbers[i]) ?? -1);
      const distance = Math.hypot(mx - x, my - y);
      if (distance < nearest) { nearest = distance; machine = now.numbers[i]; }
    }
    if (machine !== null) return { machine };
    let cell = null, closest = 99;
    for (let row = Math.floor(y) - 1; row <= y + 1; row++) for (let col = Math.floor(x) - 1; col <= x + 1; col++) {
      const [mx, my] = this.middle(row, col);
      const distance = Math.hypot(mx - x, my - y);
      if (distance < closest) { closest = distance; cell = { row: (row + size) % size, col: (col + size) % size }; }
    }
    return cell;
  }

  /** The middle of the irregular cell in this square, as drawn by the shader. */
  middle(row, col) {
    const [a, b] = random((col + this.size) % this.size, (row + this.size) % this.size);
    return [col + 0.5 + (a - 0.5) * 0.62, row + 0.5 + (b - 0.5) * 0.62];
  }

  /** Puts the ring around the selected cell or machine. */
  placeRing(progress) {
    const { selected, ring } = this;
    let at = null, size = 1.5;
    if (selected?.machine !== undefined) {
      const i = this.now.numbers.indexOf(selected.machine);
      if (i >= 0) at = this.whereIs(i, progress);
      size = 1.1;
    } else if (selected) at = this.middle(selected.row, selected.col);
    ring.hidden = !at;
    if (!at) return;
    const width = Math.max(20, size * this.scale);
    const x = (at[0] - this.x) * this.scale + this.width / 2, y = (at[1] - this.y) * this.scale + this.height / 2;
    ring.style.width = ring.style.height = `${width}px`;
    ring.style.transform = `translate(${x - width / 2}px, ${y - width / 2}px)`;
  }

  /** Draws one frame. Returns true while flashes are still fading. */
  draw(progress, seconds) {
    if (!this.cells || !this.canvas.width) return false;
    const { gl, canvas, cells } = this;
    this.progress = progress;
    this.placeRing(progress);
    const fading = Math.exp(-seconds / 0.16);
    let flashing = false;
    this.flashes.forEach((flash, channel) => {
      for (let i = 0; i < flash.length; i++) {
        if (flash[i] === 0) { cells[4 * i + 2 + channel] = 0; continue; }
        cells[4 * i + 2 + channel] = flash[i] * 255;
        flash[i] = flash[i] < 0.02 ? 0 : flash[i] * fading;
        flashing = true;
      }
    });
    this.upload(this.cellsTexture, cells);
    if (!calm.matches) this.time = ((this.time ?? 0) + seconds) % 1000;

    const ratio = this.ratio, scale = this.scale * ratio;
    gl.viewport(0, 0, canvas.width, canvas.height);
    const use = ({ program, places }, numbers) => {
      gl.useProgram(program);
      gl.uniform2f(places.view, canvas.width, canvas.height);
      gl.uniform2f(places.centre, this.x, this.y);
      gl.uniform1f(places.scale, scale);
      gl.uniform1f(places.progress, progress);
      for (const [name, value] of Object.entries(numbers)) gl.uniform1f(places[name], value);
    };
    const ramp = (low, high) => Math.min(1, Math.max(0, (this.scale - low) / (high - low)));

    use(this.tissue, { size: this.size, time: this.time ?? 0, radius: this.radius, detail: 0.35 + 0.65 * ramp(4, 12) });
    gl.uniform1i(this.tissue.places.cells, 0);
    gl.uniform1i(this.tissue.places.fields, 1);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.fieldsTexture);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.cellsTexture);
    gl.bindVertexArray(this.noPoints);
    gl.disable(gl.BLEND);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    use(this.dots, { size: this.size, smallest: 2.1 * ratio, close_up: ramp(14, 24) });
    gl.bindVertexArray(this.points);
    gl.enable(gl.BLEND);
    gl.drawArrays(gl.POINTS, 0, this.pointCount);
    return flashing;
  }

  // Zooming and moving

  /** CSS pixels per square. */
  get scale() {
    return this.fitted * this.zoom;
  }

  resize() {
    const { width, height } = this.canvas.getBoundingClientRect();
    this.ratio = Math.min(devicePixelRatio, 2);
    this.canvas.width = Math.round(width * this.ratio);
    this.canvas.height = Math.round(height * this.ratio);
    this.width = width;
    this.height = height;
    this.look(this.x, this.y, this.zoom);
  }

  fit() {
    this.look(this.size / 2, this.size / 2, 1);
  }

  look(x, y, zoom) {
    if (!this.size || !this.width) return;
    this.fitted = Math.max(1, Math.min(this.width, this.height) - 24) / this.size;
    this.zoom = Math.min(Math.max(zoom || 1, 1), Math.max(1, MAX_SQUARE / this.fitted));
    // Stay inside the world. If it fits on the screen, keep it in the middle.
    const inside = (value, pixels) => {
      const half = pixels / 2 / this.scale - 12 / this.scale;
      return half * 2 >= this.size ? this.size / 2 : Math.min(Math.max(value, half), this.size - half);
    };
    this.x = inside(x ?? this.size / 2, this.width);
    this.y = inside(y ?? this.size / 2, this.height);
    this.onView();
  }

  /** Zooms, keeping the place under the pointer where it is. */
  zoomBy(factor, px = this.width / 2, py = this.height / 2) {
    const dx = px - this.width / 2, dy = py - this.height / 2;
    const x = this.x + dx / this.scale, y = this.y + dy / this.scale;
    const zoom = Math.min(Math.max(this.zoom * factor, 1), Math.max(1, MAX_SQUARE / this.fitted));
    this.look(x - dx / (this.fitted * zoom), y - dy / (this.fitted * zoom), zoom);
  }

  follow() {
    new ResizeObserver(() => this.resize()).observe(this.canvas);
    const held = new Map(); // fingers or mouse buttons that are down
    let pressed = null; // where, as long as it can still become a click
    this.canvas.addEventListener("wheel", (event) => {
      event.preventDefault();
      const lines = event.deltaMode === 1 ? 33 : 1;
      this.zoomBy(Math.exp(-event.deltaY * lines * 0.0016), event.offsetX, event.offsetY);
    }, { passive: false });
    this.canvas.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      this.canvas.setPointerCapture(event.pointerId);
      held.set(event.pointerId, [event.offsetX, event.offsetY]);
      pressed = held.size === 1 ? [event.offsetX, event.offsetY] : null;
    });
    this.canvas.addEventListener("pointermove", (event) => {
      const last = held.get(event.pointerId);
      if (!last) return;
      const at = [event.offsetX, event.offsetY];
      if (pressed) {
        if (Math.hypot(at[0] - pressed[0], at[1] - pressed[1]) < 4) return; // a shaky click is not a drag
        pressed = null;
      }
      held.set(event.pointerId, at);
      const other = [...held].find(([id]) => id !== event.pointerId)?.[1];
      if (other) { // two fingers: zoom around the one that stays
        const spread = (p) => Math.max(1, Math.hypot(p[0] - other[0], p[1] - other[1]));
        this.zoomBy(spread(at) / spread(last), other[0], other[1]);
      } else this.look(this.x - (at[0] - last[0]) / this.scale, this.y - (at[1] - last[1]) / this.scale, this.zoom);
    });
    this.canvas.addEventListener("pointerup", () => {
      if (pressed) this.onPick(this.pick(...pressed));
      pressed = null;
    });
    for (const name of ["pointerup", "pointercancel"])
      this.canvas.addEventListener(name, (event) => held.delete(event.pointerId));
    this.canvas.addEventListener("dblclick", () => this.fit());
  }
}
