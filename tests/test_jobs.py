"""Checks the tests of many worlds, experiments and training, alone and through the UI's server."""

import json
import multiprocessing
import threading
import time
from dataclasses import asdict, replace

import pytest

from immunosim.config import RULES, load_config
from immunosim.evolution import shrink
from immunosim.experiments import (
    SHARES, compare_two, measure, sweep, train_and_test, training_effort, with_value,
)
from immunosim.scoring import World, evaluate, evaluate_all, mean_and_margin, with_design
from immunosim.simulation import Simulation
from jobs import Jobs, steps, training
from test_ui import ask, settings_of
from ui import Server


class Here:
    """Runs everything right here instead of in other processes."""

    map = staticmethod(map)


@pytest.fixture
def small():
    """Tiny worlds."""
    c = load_config()
    return replace(
        c,
        world=replace(c.world, size=32),
        machine=replace(c.machine, count=40),
        run=replace(c.run, max_ticks=60),
        scoring=replace(c.scoring, worlds=12),
        training=replace(c.training, generations=3, population=6, survivors=2, worlds=3, world_size=24),
        families=replace(c.families, count=2, training_members=3, unseen_members=2, unseen_families=3),
    )


def test_an_experiment_gives_the_same_numbers_as_compare_py(small):
    result = sweep(small, "machine.threshold", [9, 12], RULES, Here)
    worlds = [World(seed) for seed in range(small.seed, small.seed + 12)]
    for line in result["lines"]:
        for point in line["points"]:
            expected = evaluate(with_design(small, line["rule"], point["value"]), worlds)
            assert point["score"] == [pytest.approx(n) for n in mean_and_margin(expected.scores(1))]
            assert point["cleared"][0] == expected.cleared.mean()


def test_the_best_value_is_scored_on_new_worlds(small):
    line = sweep(small, "machine.threshold", [4, 8, 12], ["AND"], Here)["lines"][0]
    best = max(line["points"], key=lambda point: point["score"][0])["value"]
    assert line["best"]["value"] == best
    fresh = [World(seed) for seed in range(small.seed + 12, small.seed + 24)]
    assert line["best"]["score"][0] == pytest.approx(
        evaluate(with_design(small, "AND", best), fresh).scores(1).mean()
    )


def test_impossible_values_do_not_spoil_an_experiment(small):
    small = replace(small, machine=replace(small.machine, receptors="varied"))
    points = sweep(small, "machine.threshold", [0, 12], ["AND"], Here)["lines"][0]["points"]
    assert "problem" in points[0] and "score" in points[1]
    points = sweep(replace(small, implant=replace(small.implant, enabled=True, radius=5, bacteria=1, body_cells=1)),
                   "implant.radius", [5, 20], ["AND"], Here)["lines"][0]["points"]
    assert "score" in points[0] and "problem" in points[1]
    with pytest.raises(ValueError):
        sweep(small, "machine.threshold", [0, 1], ["AND"], Here)


def test_comparing_equal_settings_finds_no_difference(small):
    result = compare_two(small, small, Here)
    assert result["difference"] == [0, 0]
    assert result["sides"][0] == result["sides"][1]


def test_the_difference_belongs_to_pairs_of_worlds(small):
    other = with_value(small, "machine.threshold", 2)
    result = compare_two(small, other, Here)
    a, b = evaluate_all([small, other], [World(seed) for seed in range(small.seed, small.seed + 12)])
    mean, margin = mean_and_margin(b.scores(1) - a.scores(1))
    assert result["difference"] == [pytest.approx(mean), pytest.approx(margin)]
    assert mean < 0  # machines that attack everything are worse


def test_own_patterns_are_used_in_many_worlds(small):
    own = replace(small, world=replace(small.world, template=(0x1234, 0xABCD)), pathogen=replace(small.pathogen, markers=(1, 2)))
    result, = measure([own], range(3), Here)
    for seed, killed in enumerate(result.killed):
        sim = Simulation(replace(own, seed=seed))
        assert killed == sim.run().healthy_killed_by_machines / sim.history[0].healthy


@pytest.mark.parametrize("name", SHARES)
@pytest.mark.parametrize("value", [0, 0.3, 1])
def test_shares_still_add_up(small, name, value):
    machine = with_value(small, f"machine.{name}", value).machine
    assert getattr(machine, name) == value
    assert sum(getattr(machine, other) for other in SHARES) == pytest.approx(1)


def test_steps():
    assert steps(8, 16, 9, True) == list(range(8, 17))
    assert steps(0, 3, 9, True) == [0, 1, 2, 3]
    assert steps(0, 0.3, 4, False) == [0, 0.1, 0.2, 0.3]


def test_training_worlds_shrink_the_implant_too():
    config = load_config("config/implant.toml")
    small = shrink(config, 64)
    assert small.implant.radius / 64 == pytest.approx(config.implant.radius / config.world.size, abs=0.02)


def test_the_expected_effort_of_a_training_is_right(small):
    done = []

    class Counting:
        @staticmethod
        def map(function, configs, chunks):
            done.extend(len(chunk) * config.world.size**2 for config, chunk in zip(configs, chunks))
            return map(function, configs, chunks)

    report = train_and_test(small, Counting)
    assert sum(done) == training_effort(small)
    assert len(report.history) == 3


# Through the server


@pytest.fixture(scope="module")
def port(tmp_path_factory):
    server = Server(0, tmp_path_factory.mktemp("scenarios") / "own")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_port
    server.jobs.stop()
    server.shutdown()
    server.server_close()


def post(port, path, request):
    status, data = ask(port, "POST", path, request)
    return status, json.loads(data)


def wait_for(port, kind):
    end = time.monotonic() + 60
    while (job := json.loads(ask(port, "GET", "/api/jobs")[1])[kind])["state"] == "running":
        assert 0 <= job["progress"] < 1 and time.monotonic() < end
        time.sleep(0.05)
    return job


def as_page(config):
    return json.loads(json.dumps(asdict(config)))


@pytest.fixture
def page(small):
    """Settings as the page would send them. The panel does not allow fewer worlds."""
    return as_page(replace(small, training=replace(small.training, world_size=24)))


def test_a_comparison_through_the_server(port, small, page):
    other = as_page(with_value(small, "machine.threshold", 2))
    status, jobs = post(port, "/api/compare", {"a": page, "b": other})
    assert status == 200 and jobs["compare"]["kind"] == "compare"
    job = wait_for(port, "compare")
    assert job["state"] == "done" and job["progress"] == 1
    assert job["request"] == {"a": page, "b": other}
    assert job["result"] == json.loads(json.dumps(compare_two(small, with_value(small, "machine.threshold", 2), Here)))


def test_an_experiment_through_the_server(port, page):
    request = {"settings": page, "key": "pathogen.mutation_rate", "low": 0, "high": 0.2, "count": 3, "all_rules": False}
    assert post(port, "/api/experiment", request)[0] == 200
    result = wait_for(port, "experiment")["result"]
    assert [point["value"] for point in result["lines"][0]["points"]] == [0, 0.1, 0.2]
    assert [line["rule"] for line in result["lines"]] == [page["machine"]["rule"]]


def test_training_through_the_server(port, small, page):
    assert post(port, "/api/train", {"settings": page})[0] == 200
    job = wait_for(port, "training")
    report = train_and_test(small, Here)
    assert [g["number"] for g in job["news"]] == [1, 2, 3]
    result = job["result"]
    assert tuple(result["design"]["receptors"]) == report.best.receptors
    assert len(result["table"]) == 3 and len(result["table"][0]["sets"]) == 3
    # The page can open the design like any other settings.
    status, info = post(port, "/api/start", {"settings": result["settings"]})
    assert status == 200 and info["patterns"]["pathogen.markers"] == list(report.sets.unseen_members[0])


def test_jobs_can_be_stopped_and_only_one_runs(port):
    long = settings_of("memory")
    long["scoring"]["worlds"] = 2000
    assert post(port, "/api/compare", {"a": long, "b": long})[0] == 200
    status, answer = post(port, "/api/train", {"settings": long})
    assert status == 409 and "still running" in answer["error"]
    time.sleep(1.5)  # so that worker processes are busy
    began = time.monotonic()
    status, jobs = post(port, "/api/stop", {})
    assert status == 200 and jobs["compare"]["state"] == "stopped" and jobs["compare"]["result"] is None
    assert time.monotonic() - began < 5
    assert not multiprocessing.active_children()


@pytest.mark.parametrize("change", [
    {"key": "machine.rule"}, {"key": "nothing"}, {"key": None}, {"key": "scoring.penalty"}, {"key": "training.worlds"},
    {"low": 12, "high": 8}, {"low": -1}, {"high": "16"}, {"count": 1}, {"count": 1000}, {"settings": {}},
])
def test_strange_experiments_are_refused(port, page, change):
    request = {"settings": page, "key": "machine.threshold", "low": 8, "high": 16, "count": 9, "all_rules": True}
    status, answer = post(port, "/api/experiment", request | change)
    assert status == 400 and answer["error"]


def test_a_job_that_cannot_work_says_why(port, page):
    page["machine"] |= {"receptors": "varied"}
    assert post(port, "/api/experiment", {
        "settings": page, "key": "machine.threshold", "low": 0, "high": 1, "count": 2, "all_rules": False,
    })[0] == 200
    job = wait_for(port, "experiment")
    assert job["state"] == "failed" and "Threshold" in job["problem"]


def test_the_last_result_stays_until_the_next_one():
    jobs = Jobs()
    assert jobs.start("compare", lambda job: 42, 1, {})
    while jobs.snapshots()["compare"]["state"] == "running":
        time.sleep(0.02)
    assert jobs.snapshots()["compare"]["result"] == 42
    assert callable(training(load_config(), asdict)[0])
