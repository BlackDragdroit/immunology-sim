"""Talks to the UI's server like the page does."""

import http.client
import json
import threading
from dataclasses import asdict, fields, replace

import numpy as np
import pytest

from immunosim import core
from immunosim.config import DEFAULT_PATH, SECTIONS, load_config
from immunosim.scoring import World, evaluate, score_so_far
from immunosim.simulation import LIVE, Simulation
from panel import GROUPS, OWN, SETTINGS, read
from ui import FILES, MAX_RUNS, SCENARIOS, SLIME, Server


@pytest.fixture(scope="module")
def port(tmp_path_factory):
    server = Server(0, tmp_path_factory.mktemp("scenarios") / "own")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_port
    server.jobs.stop()
    server.shutdown()
    server.server_close()


def ask(port, method, path, request=None, **headers):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    body = request if request is None or isinstance(request, bytes) else json.dumps(request)
    connection.request(method, path, body, {"Content-Type": "application/json"} | headers)
    response = connection.getresponse()
    data = response.read()
    connection.close()
    return response.status, data


def settings_of(scenario):
    """As the page gets them: lists instead of tuples."""
    return json.loads(json.dumps(asdict(load_config(DEFAULT_PATH.parent / SCENARIOS[scenario]["file"]))))


def with_value(settings, key, value):
    section, _, name = key.partition(".")
    return settings | {section: settings[section] | {name: value} if name else value}


def start(port, scenario, **values):
    status, data = ask(port, "POST", "/api/start", {"settings": settings_of(scenario) | values})
    assert status == 200, data
    return json.loads(data)


def advance(port, run, ticks, size):
    """Unpacks a picture the same way as world.js."""
    status, data = ask(port, "POST", "/api/advance", {"run": run, "ticks": ticks})
    assert status == 200
    length = int.from_bytes(data[:4], "little")
    header = json.loads(data[4 : 4 + length])
    at, parts = 4 + length, []
    n, squares = header["machines"], size * size
    for kind, count in (("<u4", n), ("<u2", n), ("<u2", n), ("u1", squares), ("u1", squares), ("u1", n)):
        assert at % np.dtype(kind).itemsize == 0  # JavaScript cannot read numbers from other places
        parts.append(np.frombuffer(data, kind, count, at))
        at += parts[-1].nbytes
    assert at == len(data)
    return header, *parts


def test_page_and_scenarios_load(port):
    for path in FILES:
        status, data = ask(port, "GET", path)
        assert status == 200 and data
    status, data = ask(port, "GET", "/api/scenarios")
    assert [s["id"] for s in json.loads(data)][: len(SCENARIOS)] == list(SCENARIOS)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_pictures_show_the_real_simulation(port, scenario):
    info = start(port, scenario)
    sim = Simulation(load_config(DEFAULT_PATH.parent / SCENARIOS[scenario]["file"]))
    assert info["settings"]["seed"] == sim.config.seed
    for ticks in (0, 150, 100):
        header, numbers, rows, cols, squares, alarm, resting = advance(port, info["run"], ticks, info["size"])
        for _ in range(ticks):
            if not sim.finished:
                sim.step()
        assert header["tick"] == sim.tick
        assert header["pathogens"] == sim.history[-1].pathogens
        squares = squares.reshape(sim.kind.shape)
        assert (squares % SLIME == sim.kind).all()
        assert ((squares >= SLIME) == sim.slime).all()
        assert ((alarm > 0) <= (sim.alarm.ravel() > 0)).all()
        assert resting.sum() == len(sim.memory_machines)
        shown = {number: (row, col) for number, row, col in zip(numbers.tolist(), rows, cols)}
        expected = [*sim.active_machines, *sim.memory_machines]
        assert shown == {m["number"]: (m["row"], m["col"]) for m in expected}


def test_charts_get_every_tick_and_the_score(port):
    info = start(port, "memory")
    sim = Simulation(read(settings_of("memory")))
    for ticks in (0, 70, 33):
        header = advance(port, info["run"], ticks, info["size"])[0]
        counts = [sim.step() for _ in range(ticks)]
        assert header["steps"]["pathogens"] == [c.pathogens for c in counts]
        assert header["steps"]["memory_machines"] == [c.memory_machines for c in counts]
        assert len(header["steps"]["score"]) == ticks
    killed = header["healthy_killed_by_machines"] / sim.history[0].healthy
    assert header["score"] == header["steps"]["score"][-1] == (header["pathogens"] == 0) - killed


def test_the_final_score_is_the_one_used_for_comparing_designs(port):
    config = read(settings_of("basic"))
    info = start(port, "basic")
    end = advance(port, info["run"], 1000, info["size"])[0]
    result = evaluate(config, [World(config.seed)])
    assert end["finished"] and end["score"] == pytest.approx(result.scores(config.scoring.penalty)[0])


def test_close_ups_come_with_pictures_and_on_their_own(port):
    run = start(port, "basic")["run"]
    for look in ({"machine": 1}, {"row": 64, "col": 64}):
        status, data = ask(port, "POST", "/api/advance", {"run": run, "ticks": 5, "look": look})
        shown = json.loads(data[4 : 4 + int.from_bytes(data[:4], "little")])["look"]
        assert status == 200 and look.items() <= {"machine": shown.get("number"), **shown}.items()
        assert json.loads(ask(port, "POST", "/api/look", {"run": run, "look": look})[1]) == shown


@pytest.mark.parametrize(
    "look", [None, {}, [1], "x", {"machine": "1"}, {"machine": 0}, {"row": 1}, {"row": 128, "col": 0}, {"row": -1, "col": 0}]
)
def test_strange_close_ups_are_refused(port, look):
    run = start(port, "basic")["run"]
    assert ask(port, "POST", "/api/look", {"run": run, "look": look})[0] == 400


def test_a_seed_gives_another_world_and_repeats_it(port):
    def world(seed):
        info = start(port, "basic", seed=seed)
        return advance(port, info["run"], 100, info["size"])[4].tobytes()

    assert world(5) == world(5) != world(6)


def test_runs_stop_at_the_end(port):
    info = start(port, "basic")
    end = advance(port, info["run"], 1000, info["size"])[0]
    assert end["finished"]
    assert advance(port, info["run"], 10, info["size"])[0]["tick"] == end["tick"]


def test_old_runs_are_forgotten(port):
    first = start(port, "basic")
    for _ in range(MAX_RUNS):
        start(port, "basic")
    assert ask(port, "POST", "/api/advance", {"run": first["run"], "ticks": 1})[0] == 410


@pytest.mark.parametrize(
    "path, request_body, status",
    [
        ("/api/start", {}, 400),
        ("/api/start", {"settings": ["basic"]}, 400),
        ("/api/start", {"settings": {"seed": 1}}, 400),
        ("/api/start", b"not json", 400),
        ("/api/start", [], 400),
        ("/api/advance", {"run": 10_000, "ticks": 1}, 410),
        ("/api/advance", {"run": [1], "ticks": 1}, 400),
        ("/api/other", {}, 404),
    ],
)
def test_bad_requests_are_refused(port, path, request_body, status):
    answer, data = ask(port, "POST", path, request_body)
    assert answer == status
    assert json.loads(data)["error"]


def test_ticks_must_be_sensible(port):
    run = start(port, "basic")["run"]
    for ticks in (-1, 1.5, "1", None, 10**9):
        assert ask(port, "POST", "/api/advance", {"run": run, "ticks": ticks})[0] == 400


def test_other_websites_cannot_use_it(port):
    assert ask(port, "GET", "/", Host="evil.example")[0] == 403
    assert ask(port, "POST", "/api/start", {"settings": settings_of("basic")}, **{"Content-Type": "text/plain"})[0] == 415
    assert ask(port, "GET", "/../ui.py")[0] == 404


def test_slime_does_not_clash_with_the_kinds():
    assert SLIME > max(core.EMPTY, core.HEALTHY, core.PATHOGEN)


# Settings


def test_every_setting_is_in_the_panel():
    expected = {"seed"}
    for section, kind in SECTIONS.items():
        expected |= {f"{section}.{f.name}" for f in fields(kind)}
    switches = {g["switch"] for g in GROUPS if g.get("switch") not in (None, "learning")}
    assert SETTINGS.keys() | switches == expected
    assert len(expected) == 60


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_the_panel_accepts_the_scenarios(scenario):
    assert read(settings_of(scenario)) == load_config(DEFAULT_PATH.parent / SCENARIOS[scenario]["file"])


@pytest.mark.parametrize("key", [k for k, s in SETTINGS.items() if s["kind"] != "share"])
def test_both_ends_of_every_slider_work(key):
    setting = SETTINGS[key]
    settings = settings_of("implant")
    if setting["kind"] in ("choice", "markers"):
        values = [option for option in setting["options"] if option != OWN]
        if setting["kind"] == "markers":
            values.append([0x1234, 0xFFFF])
    else:
        values = [setting["low"], setting["high"]]
        if setting["kind"] == "pair":
            values = [values, values[::-1]]
    # Make room, so that this setting is the only thing that could be wrong.
    settings["second_infection"] |= {"enabled": True, "tick": 5}
    if key == "world.size":
        settings["implant"]["radius"] = 10
    if key == "implant.radius":
        settings["world"]["size"] = 256
        settings["implant"] |= {"bacteria": 1, "body_cells": 1}
    if key == "machine.threshold":  # a low one leaves no varied receptors that are safe
        settings["machine"]["receptors"] = "copy_pathogen"
    if key == "learning.self_margin":
        settings["machine"]["threshold"] = 16
    if key == "training.population":
        settings["training"]["survivors"] = 1
    if key == "training.survivors":
        settings["training"]["population"] = 300
    if key == "second_infection.tick":
        settings["run"]["max_ticks"] = 5000
        values = [1, 4999]
    for value in values:
        sim = Simulation(read(with_value(settings, key, value)))
        for _ in range(3):
            sim.step()


@pytest.mark.parametrize(
    "key, value",
    [
        ("seed", -1), ("seed", True), ("seed", 1.5), ("seed", 2**32),
        ("world.size", 100_000), ("world.size", 64.5), ("world.size", None),
        ("pathogen.growth_rate", 1.5), ("pathogen.growth_rate", "0.1"), ("pathogen.growth_rate", float("nan")),
        ("machine.rule", "XOR"), ("machine.rule", ["ONE"]),
        ("pathogen.markers", OWN), ("pathogen.markers", [1]), ("pathogen.markers", [1, 70_000]),
        ("pathogen.markers", "varied"),
        ("budget.speed", 3), ("budget.speed", [1, 2, 3]), ("budget.speed", [1, float("inf")]),
        ("alarm.enabled", 1), ("machine.speed_share", 0.9),
        ("implant.radius", 90), ("scoring.worlds", "many"), ("alarm", None), ("alarm", {"enabled": True}),
    ],
)
def test_impossible_settings_are_refused(port, key, value):
    settings = with_value(settings_of("implant"), key, value)
    status, data = ask(port, "POST", "/api/start", {"settings": settings})
    assert status == 400
    assert json.loads(data)["error"]


def test_errors_use_the_names_from_the_panel(port):
    settings = with_value(settings_of("implant"), "world.size", 64)
    error = json.loads(ask(port, "POST", "/api/start", {"settings": settings})[1])["error"]
    assert error == "“Implant radius” must be below half of “World size”"


def test_a_change_reaches_the_running_simulation(port):
    settings = settings_of("memory")
    info = start(port, "memory")
    advance(port, info["run"], 30, info["size"])
    wanted = with_value(with_value(settings, "pathogen.growth_rate", 0), "world.size", 64)
    status, data = ask(port, "POST", "/api/change", {"run": info["run"], "settings": wanted})
    changed = json.loads(data)
    assert status == 200
    assert changed["settings"] == with_value(settings, "pathogen.growth_rate", 0)  # the size has to wait
    sim = Simulation(read(settings))
    for _ in range(30):
        sim.step()
    sim.change(read(wanted))
    for _ in range(20):
        sim.step()
    assert (advance(port, info["run"], 20, info["size"])[4] % SLIME == sim.kind.ravel()).all()


def test_a_new_penalty_changes_all_earlier_scores(port):
    settings = settings_of("memory")
    info = start(port, "memory")
    advance(port, info["run"], 100, info["size"])
    status, data = ask(port, "POST", "/api/change",
                       {"run": info["run"], "settings": with_value(settings, "scoring.penalty", 5)})
    scores = json.loads(data)["scores"]
    header, *_ = advance(port, info["run"], 0, info["size"])
    assert status == 200 and len(scores) == 101 and scores[-1] == header["score"]
    status, data = ask(port, "POST", "/api/change",
                       {"run": info["run"], "settings": with_value(settings, "scoring.penalty", 5)})
    assert "scores" not in json.loads(data)


def test_changes_that_clash_with_the_running_world_are_explained(port):
    info = start(port, "memory")
    wanted = with_value(with_value(settings_of("memory"), "second_infection.tick", 100), "run.max_ticks", 200)
    status, data = ask(port, "POST", "/api/change", {"run": info["run"], "settings": wanted})
    assert status == 409 and "Restart" in json.loads(data)["error"]
    assert ask(port, "POST", "/api/change", {"run": 10_000, "settings": wanted})[0] == 410


def test_own_scenarios_can_be_saved_replaced_and_deleted(port):
    def own():
        return {s["name"]: s for s in json.loads(ask(port, "GET", "/api/scenarios")[1]) if s["own"]}

    settings = with_value(settings_of("implant"), "pathogen.markers", [1, 2])
    assert ask(port, "POST", "/api/save", {"name": " Größe 2 ", "settings": settings})[0] == 200
    assert own()["Größe 2"]["settings"] == settings
    other = with_value(settings, "seed", 99)
    assert ask(port, "POST", "/api/save", {"name": "Größe 2", "settings": other})[0] == 409
    assert own()["Größe 2"]["settings"] == settings
    assert ask(port, "POST", "/api/save", {"name": "Größe 2", "settings": other, "replace": True})[0] == 200
    assert own()["Größe 2"]["settings"] == other
    assert ask(port, "POST", "/api/delete", {"name": "Größe 2"})[0] == 200
    assert not own()


@pytest.mark.parametrize("name", ["", "  ", "../default", "a/b", "a\\b", "C:x", "nul", "a.toml", "x" * 41, "a\nb", None, 3])
def test_strange_names_are_refused(port, name):
    for path in ("/api/save", "/api/delete"):
        assert ask(port, "POST", path, {"name": name, "settings": settings_of("basic")})[0] == 400


def test_receptors_that_cannot_exist_are_explained(port):
    settings = with_value(settings_of("implant"), "machine.threshold", 2)
    status, data = ask(port, "POST", "/api/start", {"settings": settings})
    assert status == 400 and "Raise “Threshold” or lower “Safety distance”" in json.loads(data)["error"]


def test_a_broken_scenario_does_not_hide_the_others(tmp_path):
    for name, text in {"broken": "seed = ", "empty": "", "odd": "seed = 1\nworld = 3"}.items():
        (tmp_path / f"{name}.toml").write_text(text)
    server = Server(0, tmp_path)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        shown = json.loads(ask(server.server_port, "GET", "/api/scenarios")[1])
    finally:
        server.shutdown()
        server.server_close()
    assert [("error" in s) for s in shown] == [False] * len(SCENARIOS) + [True] * 3


# Changing a run


CHANGES = {
    "pathogen": {"growth_rate": 0.2, "mutation_rate": 0.05},
    "machine": {"rule": "OR", "threshold": 12, "speed_share": 0.6, "lifetime_share": 0.1, "accuracy_share": 0.3},
    "budget": {"speed": (2.0, 12.0), "lifetime": (20, 300), "misread": (0.2, 0.05)},
    "alarm": {"enabled": False, "range": 4.0, "fade": 0.1, "follow": 0.9, "detection": 0.05},
    "learning": {"multiply": 0.5, "danger": 0.1, "max_copies": 100, "remember": 0.9, "travel": 0.5},
    "implant": {"cell_growth": 0.3, "invasion": 0.9, "slime_neighbours": 1, "shield": 0.2},
    "run": {"max_ticks": 150},
    "scoring": {"penalty": 3.0},
}


@pytest.mark.parametrize("section", LIVE)
def test_changing_at_once_is_like_starting_with_the_new_settings(section):
    """The strongest check there is: nothing from the old settings may be left behind."""
    assert CHANGES[section].keys() == set(LIVE[section])
    old = load_config(DEFAULT_PATH.parent / "implant.toml")
    old = replace(old, machine=replace(old.machine, receptors=(0x1234, 0x5678)), run=replace(old.run, max_ticks=300))
    if section == "alarm":  # learning needs it
        old = replace(old, learning=replace(old.learning, multiply=0.0, remember=0.0))
    new = replace(old, **{section: replace(getattr(old, section), **CHANGES[section])})
    changed, fresh = Simulation(old), Simulation(new)
    changed.change(new)
    assert changed.config == new
    assert changed.run() == fresh.run()
    assert (changed.kind == fresh.kind).all() and (changed.markers == fresh.markers).all()
    assert (changed.machines == fresh.machines).all()
    if section == "scoring":  # it only judges what happened
        counts = fresh.history[-1]
        assert score_so_far(changed, counts) == score_so_far(fresh, counts) < score_so_far(Simulation(old), counts)
    else:
        assert changed.run() != Simulation(old).run()


def test_changing_nothing_changes_nothing():
    config = load_config(DEFAULT_PATH.parent / "memory.toml")
    changed, untouched = Simulation(config), Simulation(config)
    while not untouched.finished:
        assert changed.step() == untouched.step()
        changed.change(config)
    assert (changed.machines == untouched.machines).all()


def test_copies_survive_when_their_room_shrinks():
    config = load_config(DEFAULT_PATH.parent / "memory.toml")
    sim = Simulation(config)
    for _ in range(150):
        sim.step()
    before = len(sim.machines)
    assert before > 2 * config.machine.count
    sim.change(replace(config, learning=replace(config.learning, max_copies=0)))
    assert len(sim.machines) == before
    for _ in range(100):
        sim.step()
    assert len(sim.machines) <= before


def test_switching_the_alarm_off_clears_it():
    config = load_config(DEFAULT_PATH.parent / "memory.toml")
    sim = Simulation(config)
    for _ in range(60):
        sim.step()
    assert sim.alarm.any()
    sim.change(replace(
        config, alarm=replace(config.alarm, enabled=False), learning=replace(config.learning, multiply=0.0, remember=0.0)
    ))
    sim.step()
    assert not sim.alarm.any()
