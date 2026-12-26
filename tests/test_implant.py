"""Checks the implant: healing, the race for the surface, slime and the starting set-up."""

from dataclasses import replace

import numpy as np
import pytest

from immunosim import core
from immunosim.config import DEFAULT_PATH, load_config
from immunosim.simulation import Simulation
from test_rules import make_grid, make_machines, make_rules


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def config():
    """The milestone 5 settings on a smaller, faster grid."""
    base = load_config(DEFAULT_PATH.parent / "implant.toml")
    return replace(
        base,
        world=replace(base.world, size=48),
        machine=replace(base.machine, count=100),
        implant=replace(base.implant, radius=15, bacteria=5, body_cells=5),
        run=replace(base.run, max_ticks=500),
    )


def change(config, section, **changes):
    return replace(config, **{section: replace(getattr(config, section), **changes)})


# Growing back


def test_healthy_cells_only_grow_into_empty_neighbours(rng):
    kind, markers = make_grid(20, core.EMPTY)
    kind[10, 10] = core.HEALTHY
    markers[10, 10] = 5, 9
    kind[10, 11] = core.PATHOGEN
    core.regrow(kind, markers, 1.0, rng)
    new = np.argwhere(kind == core.HEALTHY)
    assert (np.abs(new - 10) <= 1).all()  # new cells do not grow in the same tick
    for _ in range(300):
        core.regrow(kind, markers, 1.0, rng)
    assert (kind == core.HEALTHY).sum() == 399
    assert kind[10, 11] == core.PATHOGEN  # never pushed out
    healthy = kind == core.HEALTHY
    assert (markers[healthy] == (5, 9)).all()  # copies look like their parent


def test_healthy_cells_grow_as_fast_as_pathogens_at_the_same_rate(rng):
    grown = {core.HEALTHY: 0, core.PATHOGEN: 0}
    for start in grown:
        for _ in range(3000):
            kind, markers = make_grid(5, core.EMPTY)
            kind[2, 2] = start
            if start == core.HEALTHY:
                core.regrow(kind, markers, 0.3, rng)
            else:
                core.spread(kind, markers, np.zeros((5, 5)), make_rules(growth_rate=0.3), rng)
            grown[start] += (kind == start).sum() - 1
    assert grown[core.HEALTHY] / 3000 == pytest.approx(0.3, abs=0.03)
    assert grown[core.PATHOGEN] / 3000 == pytest.approx(0.3, abs=0.03)


@pytest.mark.parametrize("invasion", [0.0, 0.2, 1.0])
def test_healthy_cells_hold_their_place(rng, invasion):
    taken = 0
    for _ in range(3000):
        kind, markers = make_grid(5, core.HEALTHY)
        kind[2, 2] = core.PATHOGEN
        alarm = np.zeros((5, 5))
        overrun = core.spread(kind, markers, alarm, make_rules(invasion=invasion, signal=1.0), rng)
        assert overrun == (kind == core.PATHOGEN).sum() - 1 == alarm.sum()  # held places stay silent
        taken += overrun
    assert taken / 3000 == pytest.approx(invasion, abs=0.03)


def test_invasion_does_not_slow_growth_into_empty_squares(rng):
    kind, markers = make_grid(5, core.EMPTY)
    kind[2, 2] = core.PATHOGEN
    core.spread(kind, markers, np.zeros((5, 5)), make_rules(invasion=0.0), rng)
    assert (kind == core.PATHOGEN).sum() == 2


# Slime


def test_slime_needs_a_crowd_on_the_implant():
    kind, _ = make_grid(20, core.EMPTY)
    kind[9:12, 9:12] = core.PATHOGEN  # on the implant, in the middle
    kind[0:3, 0:3] = core.PATHOGEN  # outside
    rules = make_rules(implant_radius=5, slime_neighbours=6)
    slimy = [(r, c) for r in range(20) for c in range(20) if core.is_slimy(kind, r, c, rules)]
    assert slimy == [(10, 10)]
    edges = make_rules(implant_radius=5, slime_neighbours=5)
    assert core.is_slimy(kind, 9, 10, edges) and not core.is_slimy(kind, 9, 9, edges)


@pytest.mark.parametrize("shield, radius", [(0.0, 9), (0.75, 9), (1.0, 9), (1.0, 0)])
def test_slime_stops_attacks_on_the_implant(rng, shield, radius):
    kills = 0
    for _ in range(2000):
        kind, markers = make_grid(20, core.PATHOGEN)
        rules = make_rules(threshold=0, implant_radius=radius, slime_neighbours=6, shield=shield)
        kills += core.move_and_attack(kind, markers, np.zeros((20, 20)), make_machines(1, row=12), 1, 0, rules, rng)[1]
    assert kills / 2000 == pytest.approx(1 - shield if radius else 1, abs=0.04)


def test_slime_does_not_protect_healthy_cells(rng):
    kind, markers = make_grid(20, core.HEALTHY)
    rules = make_rules(threshold=0, implant_radius=9, slime_neighbours=0, shield=1.0)
    assert core.move_and_attack(kind, markers, np.zeros((20, 20)), make_machines(1), 1, 0, rules, rng)[0] == 1


def test_slime_is_reported_for_display(config):
    sim = Simulation(change(config, "machine", count=0))
    assert not sim.slime.any()  # single bacteria have no slime yet
    while sim.tick < 150:
        sim.step()
    assert sim.slime.any()
    assert (sim.kind[sim.slime] == core.PATHOGEN).all() and sim.implant[sim.slime].all()
    assert not Simulation(change(config, "implant", shield=0.0, slime_neighbours=0)).slime.any()


# Whole runs


def test_start_of_the_race(config):
    sim = Simulation(config)
    start = sim.history[0]
    assert start.pathogens == start.pathogens_on_implant == 5
    assert start.healthy_on_implant == 5
    assert (sim.kind[~sim.implant] == core.HEALTHY).all()
    assert (sim.markers[sim.kind == core.PATHOGEN] == sim.pathogen).all()
    assert sim.implant.sum() == pytest.approx(np.pi * 15**2, rel=0.03)


def test_more_bacteria_leave_the_rest_of_the_start_unchanged(config):
    few, many = Simulation(config), Simulation(change(config, "implant", bacteria=50))
    assert (few.kind == core.HEALTHY).sum() == (many.kind == core.HEALTHY).sum()
    assert ((few.kind == core.HEALTHY) == (many.kind == core.HEALTHY)).all()
    assert (many.kind[few.kind == core.PATHOGEN] == core.PATHOGEN).all()


def test_same_seed_and_skipping_give_the_same_result(config):
    for seed in range(3):
        slow, fast = (Simulation(replace(config, seed=seed)) for _ in range(2))
        slow.run()
        fast.skip_to_end()
        assert slow.history[-1] == fast.history[-1]
        assert (slow.kind == fast.kind).all()


def test_every_square_is_accounted_for(config):
    sim = Simulation(config)
    while not sim.finished:
        counts = sim.step()
        assert counts.healthy_on_implant + counts.pathogens_on_implant <= sim.implant.sum()
        assert counts.healthy + counts.pathogens <= sim.kind.size


def test_without_bacteria_healthy_cells_cover_the_implant(config):
    sim = Simulation(change(change(config, "implant", bacteria=0), "machine", count=0))
    assert not sim.finished  # keeps going until the surface is covered
    end = sim.run()
    assert end.healthy == sim.kind.size
    assert end.tick < config.run.max_ticks


def test_without_machines_bacteria_win_only_if_they_can_invade(config):
    def survivors(invasion):
        sim = Simulation(change(change(config, "implant", invasion=invasion), "machine", count=0))
        return sim.run().healthy / sim.history[0].healthy

    assert survivors(0.0) >= 1
    assert survivors(1.0) < 0.1


def test_a_run_ends_even_if_no_healthy_cell_is_left(config):
    machines = change(config, "machine", receptors=(0, 0), threshold=0, count=2000)
    sim = Simulation(change(machines, "learning", multiply=0.0, remember=0.0))
    sim.run()
    assert sim.finished


def test_without_the_implant_its_settings_change_nothing():
    base = load_config()
    base = change(base, "world", size=48)
    other = change(base, "implant", radius=3, bacteria=1, cell_growth=1.0, invasion=0.0, shield=1.0, slime_neighbours=0)
    a, b = Simulation(base).skip_to_end(), Simulation(other).skip_to_end()
    assert a == b
    assert a.healthy_on_implant == a.pathogens_on_implant == 0


@pytest.mark.parametrize(
    "changes, message",
    [
        (dict(radius=24), "below half"),
        (dict(bacteria=700, body_cells=100), "do not fit"),
        (dict(invasion=1.5), "between 0 and 1"),
        (dict(slime_neighbours=9), "from 0 to 8"),
        (dict(bacteria=-1), "cannot be negative"),
    ],
)
def test_impossible_settings_are_rejected(config, changes, message):
    with pytest.raises(ValueError, match=message):
        change(config, "implant", **changes)
