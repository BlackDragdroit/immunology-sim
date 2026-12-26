"""Checks the score and the comparison of designs."""

from dataclasses import replace

import numpy as np
import pytest

from immunosim.config import load_config
from immunosim.simulation import Simulation
from immunosim.scoring import (
    WORLDS_PER_JOB,
    Results,
    World,
    best_threshold,
    evaluate,
    evaluate_all,
    make_pool,
    mean_and_margin,
    with_design,
)


@pytest.fixture
def config():
    """The default settings on a smaller, faster grid."""
    base = load_config()
    return replace(
        base,
        world=replace(base.world, size=32),
        machine=replace(base.machine, count=40),
        run=replace(base.run, max_ticks=100),
    )


def worlds(count):
    return [World(seed) for seed in range(count)]


def results(cleared, killed):
    cleared = np.array(cleared, dtype=float)
    return Results(cleared, np.array(killed, dtype=float), pathogens=1 - cleared)


def test_score_formula():
    result = results([1, 1, 0], [0.0, 0.5, 0.5])
    assert result.scores(1) == pytest.approx([1, 0.5, -0.5])
    assert result.scores(0) == pytest.approx([1, 1, 0])
    assert result.scores(4) == pytest.approx([1, -1, -2])


def test_always_attacking_clears_everything_and_kills_almost_everything(config):
    config = with_design(replace(config, machine=replace(config.machine, count=2000)), "ONE", 0)
    result = evaluate(config, worlds(3))
    assert (result.cleared == 1).all()
    assert (result.killed > 0.9).all()
    assert (result.killed <= 1).all()


def test_no_machines_means_no_kills_and_nothing_cleared(config):
    result = evaluate(replace(config, machine=replace(config.machine, count=0)), worlds(3))
    assert (result.cleared == 0).all()
    assert (result.killed == 0).all()


def test_parallel_and_serial_runs_agree(config):
    configs = [with_design(config, "ONE", 14), with_design(config, "AND", 12)]
    many = worlds(WORLDS_PER_JOB + 5)  # does not divide evenly into jobs
    serial = evaluate_all(configs, many)
    with make_pool(2) as pool:
        parallel = evaluate_all(configs, many, pool)
    for i, design in enumerate(configs):
        direct = evaluate(design, many)
        for other in (serial[i], parallel[i]):
            assert (other.cleared == direct.cleared).all()
            assert (other.killed == direct.killed).all()


def test_a_world_can_fix_the_body_and_the_pathogen(config):
    fixed = World(5, template=(1, 2), pathogen=(3, 4)).apply(config)
    sim = Simulation(fixed)
    assert tuple(sim.template) == (1, 2)
    assert tuple(sim.pathogen) == (3, 4)
    assert set(sim.machines["receptor_1"]) == {3} and set(sim.machines["receptor_2"]) == {4}  # copy_pathogen


def test_margin():
    mean, margin = mean_and_margin(np.array([0.0, 1.0] * 50))
    assert mean == 0.5
    assert margin == pytest.approx(0.0985, abs=0.0005)


def test_best_threshold_depends_on_the_penalty():
    table = {
        ("ONE", 10): results([1, 1], [0.6, 0.6]),
        ("ONE", 15): results([1, 0], [0.0, 0.0]),
        ("AND", 12): results([1, 1], [0.0, 0.0]),  # a different rule must not interfere
    }
    assert best_threshold(table, "ONE", 0) == 10
    assert best_threshold(table, "ONE", 1) == 15


@pytest.mark.parametrize("bad", [{"penalty": -1}, {"worlds": 1}])
def test_bad_scoring_settings_are_rejected(config, bad):
    with pytest.raises(ValueError):
        replace(config.scoring, **bad)
