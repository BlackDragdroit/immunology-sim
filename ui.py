"""The user interface. Opens in your browser, but runs only on this computer.

    python ui.py

Runs the simulation and sends pictures of it to the page in web/. Contains no rules.
"""

import argparse
import json
import re
import sys
import threading
import webbrowser
from collections import OrderedDict
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PureWindowsPath

import numpy as np

import jobs
import panel
from immunosim.config import DEFAULT_PATH, load_config, save_config
from immunosim.explain import explain_machine, explain_square
from immunosim.scoring import score_so_far
from immunosim.simulation import Simulation

PORT = 8420
MAX_RUNS = 16  # the server remembers this many; a page needs one or two
MAX_TICKS_PER_REQUEST = 1000
MAX_VALUES = 25  # of one setting in an experiment
ALARM_FULL = 0.1  # alarm signal per square that is drawn at full strength
CHARTS = ("healthy", "pathogens", "active_machines", "memory_machines")  # drawn over time, like the score
SLIME = 4  # added to the number of a square that is under slime

WEB = Path(__file__).parent / "web"
OWN_SCENARIOS = DEFAULT_PATH.parent / "own"  # the ones saved from the page
FILES = {  # everything the browser may load
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
    "/charts.js": ("charts.js", "text/javascript"),
    "/inspector.js": ("inspector.js", "text/javascript"),
    "/lab.js": ("lab.js", "text/javascript"),
    "/plot.js": ("plot.js", "text/javascript"),
    "/settings.js": ("settings.js", "text/javascript"),
    "/side.js": ("side.js", "text/javascript"),
    "/world.js": ("world.js", "text/javascript"),
}
SCENARIOS = {
    "basic": {
        "name": "Basic infection",
        "file": "default.toml",
        "summary": "One pathogen spreads through healthy tissue. All machines already know what it looks like.",
    },
    "memory": {
        "name": "Mutation and memory",
        "file": "memory.toml",
        "summary": "Every machine has its own random receptors. Those that attack near an alarm multiply, "
        "and some stay as memory. Later, the same pathogen comes back.",
    },
    "implant": {
        "name": "Implant",
        "file": "implant.toml",
        "summary": "Bacteria and body cells race to cover a bare implant. Crowded bacteria hide under slime.",
    },
}


class RequestError(Exception):
    """Something is wrong with what the page asked for."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class Run:
    """One simulation shown on one page."""

    def __init__(self, config):
        self.sim = Simulation(config)
        self.lock = threading.Lock()

    def describe(self):
        """What only changes when a setting changes."""
        c = self.sim.config
        infections = [0, c.second_infection.tick] if c.second_infection.enabled else [0]
        return {
            "settings": asdict(c),
            "size": c.world.size,
            "max_ticks": c.run.max_ticks,
            "infections": infections,
            "doses": [t + c.machine.release_tick for t in infections] if c.machine.count else [],
            "implant_radius": c.implant.radius if c.implant.enabled else None,
            "implant_squares": int(np.count_nonzero(self.sim.implant)),
            "alarm": c.alarm.enabled,
            "memory": c.learning.remember > 0 or len(self.sim.memory_machines) > 0,
            # The random patterns of this world, as a start for own ones:
            "patterns": {
                "world.template": self.sim.template.tolist(),
                "pathogen.markers": self.sim.pathogen.tolist(),
                "machine.receptors": self.sim.pathogen.tolist(),
                "second_infection.markers": self.sim.second_pathogen.tolist(),
            },
        }

    def advance(self, ticks):
        """Returns the counts of every tick, because the page shows fewer pictures than ticks."""
        first = len(self.sim.history)
        for _ in range(ticks):
            if self.sim.finished:
                break
            self.sim.step()
        counts = self.sim.history[first:]
        steps = {name: [getattr(c, name) for c in counts] for name in CHARTS}
        return steps | {"score": [score_so_far(self.sim, c) for c in counts]}

    def look(self, target):
        """The close-up of a machine or a square."""
        if "machine" in target:
            return explain_machine(self.sim, whole_number(target, "machine", 1, 2**53))
        last = self.sim.config.world.size - 1
        return explain_square(self.sim, whole_number(target, "row", 0, last), whole_number(target, "col", 0, last))

    def picture(self, steps=None, target=None):
        """The world as bytes: header length, header, squares, alarm, machines. Read by world.js."""
        sim = self.sim
        working, resting = sim.active_machines, sim.memory_machines
        machines = np.concatenate([working, resting])
        header = asdict(sim.history[-1]) | {
            "score": score_so_far(sim, sim.history[-1]),
            "finished": bool(sim.finished),
            "machines": len(machines),
            "steps": steps,
            "look": target and self.look(target),
        }
        text = json.dumps(header).encode()
        text += b" " * (-len(text) % 4)  # the numbers after it must start at a multiple of 4
        # The square root keeps weak signals visible.
        alarm = np.sqrt(np.clip(sim.alarm / ALARM_FULL, 0, 1)) * 255
        return b"".join([
            len(text).to_bytes(4, "little"),
            text,
            machines["number"].astype("<u4").tobytes(),
            machines["row"].astype("<u2").tobytes(),
            machines["col"].astype("<u2").tobytes(),
            (sim.kind + SLIME * sim.slime.astype(np.uint8)).tobytes(),
            alarm.astype(np.uint8).tobytes(),
            machines["resting"].astype(np.uint8).tobytes(),
        ])


class Runs:
    """The most recently used runs."""

    def __init__(self):
        self._runs = OrderedDict()
        self._next = 1
        self._lock = threading.Lock()

    def add(self, run):
        with self._lock:
            number = self._next
            self._next += 1
            self._runs[number] = run
            while len(self._runs) > MAX_RUNS:
                self._runs.popitem(last=False)
        return number

    def get(self, number):
        with self._lock:
            if number not in self._runs:
                raise RequestError(410, "This run is no longer open.")
            self._runs.move_to_end(number)
            return self._runs[number]


def own_scenario_name(request):
    """The name also becomes the name of a file, so only harmless ones are allowed."""
    name = request.get("name")
    name = name.strip() if isinstance(name, str) else ""
    if not re.fullmatch(r"[\w -]{1,40}", name) or PureWindowsPath(name).is_reserved():
        raise RequestError(400, "Use a name with up to 40 letters, digits, spaces or dashes.")
    return name


def read_settings(request):
    try:
        return panel.read(request.get("settings"))
    except ValueError as error:
        raise RequestError(400, panel.in_plain_words(str(error)))


def read_target(request):
    """What the page wants a close-up of: {"machine": number}, {"row": ..., "col": ...} or nothing."""
    target = request.get("look")
    if target is not None and not isinstance(target, dict):
        raise RequestError(400, "look must name a machine or a square.")
    return target


def whole_number(request, name, low, high):
    value = request.get(name)
    if type(value) is not int or not low <= value <= high:
        raise RequestError(400, f"{name} must be a whole number from {low} to {high}.")
    return value


def as_json(value):
    return "application/json", json.dumps(value).encode()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keeps the connection open between pictures

    def do_GET(self):
        self._answer(self._get)

    def do_POST(self):
        self._answer(self._post)

    def _answer(self, action):
        try:
            # Other websites must not be able to reach the simulation through the browser.
            port = self.server.server_port
            if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
                raise RequestError(403, "Only this computer may use the simulation.")
            kind, body = action()
            status = 200
        except RequestError as error:
            status, (kind, body) = error.status, as_json({"error": str(error)})
            self.close_connection = True  # there may be an unread rest of the request
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _get(self):
        if self.path == "/api/scenarios":
            return as_json(self._scenarios())
        if self.path == "/api/panel":
            return as_json(panel.describe())
        if self.path == "/api/jobs":
            return as_json(self.server.jobs.snapshots())
        if self.path not in FILES:
            raise RequestError(404, "Not found.")
        name, kind = FILES[self.path]
        return f"{kind}; charset=utf-8", (WEB / name).read_bytes()

    def _post(self):
        # Browsers only let other websites send this type after asking us first, which we never allow.
        if self.headers.get("Content-Type") != "application/json":
            raise RequestError(415, "Requests must be JSON.")
        length = self.headers.get("Content-Length", "")
        if not length.isdecimal() or int(length) > 100_000:
            raise RequestError(400, "The request is too long or has no length.")
        try:
            request = json.loads(self.rfile.read(int(length)))
        except ValueError:
            request = None
        if not isinstance(request, dict):
            raise RequestError(400, "The request is not readable.")
        actions = {
            "/api/start": self._start, "/api/advance": self._advance, "/api/look": self._look, "/api/change": self._change,
            "/api/save": self._save, "/api/delete": self._delete,
            "/api/compare": self._compare, "/api/experiment": self._experiment, "/api/train": self._train,
            "/api/stop": self._stop,
        }
        if self.path not in actions:
            raise RequestError(404, "Not found.")
        return actions[self.path](request)

    def _scenarios(self):
        """All scenarios with their settings, or with an error if a file cannot be read."""
        paths = [(id, s["name"], s["summary"], DEFAULT_PATH.parent / s["file"]) for id, s in SCENARIOS.items()]
        for path in sorted(self.server.own_scenarios.glob("*.toml"), key=lambda path: path.stem.lower()):
            paths.append((f"own/{path.stem}", path.stem, "Your own scenario.", path))
        shown = []
        for id, name, summary, path in paths:
            entry = {"id": id, "name": name, "summary": summary, "own": id.startswith("own/")}
            try:
                entry["settings"] = asdict(load_config(path))
            except (ValueError, TypeError, KeyError, AttributeError, OSError) as error:
                entry["error"] = f"The file {path.name} cannot be used: {error}"
            shown.append(entry)
        return shown

    def _start(self, request):
        config = read_settings(request)
        try:
            run = Run(config)
        except ValueError as error:  # no receptors left after the check for healthy cells
            raise RequestError(400, panel.in_plain_words(str(error)))
        return as_json({"run": self.server.runs.add(run), **run.describe()})

    def _change(self, request):
        """Use new settings in a run. Those that need a restart are only checked."""
        number = whole_number(request, "run", 1, 2**53)
        run = self.server.runs.get(number)
        config = read_settings(request)
        with run.lock:
            penalty = run.sim.config.scoring.penalty
            try:
                run.sim.change(config)
            except ValueError as error:
                raise RequestError(409, f"{panel.in_plain_words(str(error))}. Restart to use the new settings.")
            answer = {"run": number, **run.describe()}
            if config.scoring.penalty != penalty:  # the whole chart changes
                answer["scores"] = [score_so_far(run.sim, counts) for counts in run.sim.history]
            return as_json(answer)

    def _save(self, request):
        name, config = own_scenario_name(request), read_settings(request)
        path = self.server.own_scenarios / f"{name}.toml"
        if path.exists() and request.get("replace") is not True:
            raise RequestError(409, f"There already is a scenario called “{name}”.")
        path.parent.mkdir(exist_ok=True)
        save_config(config, path, f"{name}: a scenario saved from the UI.")
        return as_json(self._scenarios())

    def _delete(self, request):
        (self.server.own_scenarios / f"{own_scenario_name(request)}.toml").unlink(missing_ok=True)
        return as_json(self._scenarios())

    def _advance(self, request):
        """Run some ticks (0 is fine) and return a picture of the world after them."""
        run = self.server.runs.get(whole_number(request, "run", 1, 2**53))
        ticks = whole_number(request, "ticks", 0, MAX_TICKS_PER_REQUEST)
        target = read_target(request)
        with run.lock:
            return "application/octet-stream", run.picture(run.advance(ticks), target)

    def _look(self, request):
        run = self.server.runs.get(whole_number(request, "run", 1, 2**53))
        with run.lock:
            return as_json(run.look(read_target(request) or {}))

    # Long jobs. The page asks /api/jobs how they are doing.

    def _begin(self, kind, job, request):
        """Starts a job from jobs.py and sends back the first look at it."""
        if not self.server.jobs.start(kind, *job, request):
            raise RequestError(409, "Another test or training is still running. Stop it first or wait until it is done.")
        return as_json(self.server.jobs.snapshots())

    def _compare(self, request):
        a, b = request.get("a"), request.get("b")
        return self._begin(
            "compare", jobs.comparison(read_settings({"settings": a}), read_settings({"settings": b})), {"a": a, "b": b}
        )

    def _experiment(self, request):
        """One setting ("key") with values from "low" to "high", for one or all attack rules."""
        config, setting = read_settings(request), panel.SETTINGS.get(request.get("key"))
        if not setting or setting["kind"] not in ("number", "share") or setting["key"].startswith(panel.SHARED_SECTIONS):
            raise RequestError(400, "An experiment needs a setting that is a number.")
        low, high = request.get("low"), request.get("high")
        for value in (low, high):
            try:
                panel.check(setting, value)
            except ValueError as error:
                raise RequestError(400, str(error))
        if low >= high:
            raise RequestError(400, "The first value must be below the last one.")
        values = jobs.steps(low, high, whole_number(request, "count", 2, MAX_VALUES), setting["whole"])
        job = jobs.experiment(config, setting["key"], values, request.get("all_rules") is True)
        return self._begin("experiment", job, request)

    def _train(self, request):
        try:
            job = jobs.training(read_settings(request), asdict)
        except ValueError as error:  # something does not fit into the smaller training worlds
            raise RequestError(400, f"In the smaller training worlds, {panel.in_plain_words(str(error))}.")
        return self._begin("training", job, request)

    def _stop(self, _):
        self.server.jobs.stop()
        return as_json(self.server.jobs.snapshots())

    def log_message(self, *_):
        pass  # one line per picture would flood the terminal


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows, this would let two programs use the same port at once.
    allow_reuse_address = sys.platform != "win32"

    def __init__(self, port, own_scenarios=OWN_SCENARIOS):
        super().__init__(("127.0.0.1", port), Handler)
        self.own_scenarios = own_scenarios
        self.runs = Runs()
        self.jobs = jobs.Jobs()

    def handle_error(self, request, client_address):
        # Closing or reloading the page cuts connections, which is normal.
        if not isinstance(sys.exception(), ConnectionError):
            super().handle_error(request, client_address)


def main():
    parser = argparse.ArgumentParser(description="Artificial immune system in your browser")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--no-browser", action="store_true", help="only start, without opening the page")
    options = parser.parse_args()

    print("Preparing the simulation...", flush=True)
    warm_up = Run(load_config(DEFAULT_PATH.parent / SCENARIOS["implant"]["file"]))  # the first tick loads the compiled rules, which takes a moment
    warm_up.advance(1)
    warm_up.picture()
    try:
        server = Server(options.port)
    except OSError:
        raise SystemExit(
            f"Port {options.port} is taken. The UI may already be running in another terminal; "
            f"otherwise try: python ui.py --port {options.port + 1}"
        )
    address = f"http://localhost:{options.port}"
    print(f"Running at {address}\nPress Ctrl+C here to stop.", flush=True)
    if not options.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        server.jobs.stop()


if __name__ == "__main__":
    main()
