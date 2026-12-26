"""Checks mutation, varied machines, multiplying, memory and the second infection."""

from dataclasses import replace

import numpy as np
import pytest

from immunosim import core
from immunosim.config import DEFAULT_PATH, load_config
from immunosim.markers import BITS, make_varied_receptors
from immunosim.simulation import Simulation
from test_rules import make_grid, make_machines, make_rules

ATTACK_ALL = dict(threshold=0, signal=1.0, multiply=1.0)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def config():
    """The milestone 4 settings on a smaller, faster grid."""
    base = load_config(DEFAULT_PATH.parent / "memory.toml")
    return replace(
        base,
        world=replace(base.world, size=48),
        machine=replace(base.machine, count=100),
        second_infection=replace(base.second_infection, tick=250),
        run=replace(base.run, max_ticks=500),
    )


def change(config, section, **changes):
    return replace(config, **{section: replace(getattr(config, section), **changes)})


# Mutation


def test_copies_mutate_at_the_requested_rate(rng):
    kind, markers = make_grid(100, core.EMPTY)
    kind[::3, ::3] = core.PATHOGEN
    parents = kind == core.PATHOGEN
    flips, copies = 0, 0
    for _ in range(20):
        new_kind, new_markers = kind.copy(), markers.copy()
        core.spread(new_kind, new_markers, np.zeros((100, 100)), make_rules(mutation_rate=0.05), rng)
        assert (new_markers[parents] == 0).all()  # only copies mutate, never the parent
        children = (new_kind == core.PATHOGEN) & ~parents
        flips += np.bitwise_count(new_markers[children]).sum()
        copies += children.sum()
    assert flips / (copies * 2 * BITS) == pytest.approx(0.05, rel=0.05)


def test_pathogens_become_diverse_only_with_mutation(config):
    def strains(rate):
        sim = Simulation(change(change(config, "pathogen", mutation_rate=rate), "machine", count=0))
        for _ in range(100):
            sim.step()
        return len(np.unique(sim.markers[sim.kind == core.PATHOGEN], axis=0))

    assert strains(0.0) == 1
    assert strains(0.02) > 5


# Varied receptors


@pytest.mark.parametrize("rule", ["ONE", "OR", "AND"])
def test_no_varied_machine_attacks_the_healthy_pattern(rng, rule):
    template = np.array([0xA3F0, 0x1C2B], dtype=np.uint16)
    receptors = make_varied_receptors(template, 500, rule, 9, rng)
    assert receptors.shape == (500, 2)
    assert len(np.unique(receptors, axis=0)) > 490
    table = core.flip_table(0.0)
    code = {"ONE": core.ONE, "OR": core.OR, "AND": core.AND}[rule]
    assert not any(core.should_attack(*r, *template, 9, code, table, rng) for r in receptors)


def test_impossible_self_check_is_reported(rng):
    with pytest.raises(ValueError, match="healthy"):
        make_varied_receptors(np.array([1, 2], dtype=np.uint16), 10, "OR", 0, rng)


# Multiplying


def attack_everything(rng, alarm_level, room=1000, kind=core.HEALTHY, **changes):
    grid, markers = make_grid(20, kind)
    machines = make_machines(1, room=room, receptors=(3, 4))
    rules = make_rules(**(ATTACK_ALL | dict(speed=10.0) | changes))
    alarm = np.full((20, 20), alarm_level)
    healthy, pathogens, total = core.move_and_attack(grid, markers, alarm, machines, 1, 7, rules, rng)
    return healthy + pathogens, machines[:total]


@pytest.mark.parametrize("kind", [core.HEALTHY, core.PATHOGEN])
def test_attacks_in_an_alarm_zone_make_copies_whatever_was_hit(rng, kind):
    attacks, machines = attack_everything(rng, alarm_level=1.0, kind=kind)
    assert attacks > 3
    assert len(machines) == 1 + attacks
    assert machines["veteran"].all()
    copies = machines[1:]
    assert (copies["receptor_1"] == 3).all() and (copies["receptor_2"] == 4).all()
    assert (copies["start"] == 8).all()  # they start in the next tick, with a full lifetime
    assert (copies["expiry"] == 108).all()


def test_no_copies_outside_an_alarm_zone(rng):
    attacks, machines = attack_everything(rng, alarm_level=0.001)
    assert attacks > 3
    assert len(machines) == 1
    assert not machines["veteran"].any()


def test_copies_stop_when_there_is_no_room(rng):
    _, machines = attack_everything(rng, alarm_level=1.0, room=2)
    assert len(machines) == 3


@pytest.mark.parametrize("multiply", [0.3, 1.0, 2.5])
def test_copies_per_attack(rng, multiply):
    runs = [attack_everything(rng, alarm_level=1.0, multiply=multiply) for _ in range(500)]
    copies = sum(len(machines) - 1 for _, machines in runs)
    assert copies / sum(attacks for attacks, _ in runs) == pytest.approx(multiply, rel=0.08)


# Memory


def test_only_some_veterans_are_remembered(rng):
    machines = make_machines(3000, expiry=10)
    machines["veteran"][:2000] = True
    machines["receptor_1"] = np.arange(3000)
    assert core.retire(machines, 3000, 20, 9, make_rules(remember=0.3), rng) == 3000  # not expired yet
    kept = core.retire(machines, 3000, 20, 10, make_rules(remember=0.3), rng)
    assert kept / 2000 == pytest.approx(0.3, abs=0.04)
    assert machines[:kept]["resting"].all()
    assert (machines[:kept]["receptor_1"] < 2000).all()
    assert core.retire(machines, kept, 20, 5000, make_rules(remember=0.3), rng) == kept  # they stay


def test_resting_machines_are_harmless_until_an_alarm_wakes_them(rng):
    kind, markers = make_grid(20, core.HEALTHY)
    machines = make_machines(50)
    machines["resting"] = True
    rules = make_rules(travel=0.5, **ATTACK_ALL)
    alarm = np.zeros((20, 20))
    for tick in range(50):
        assert core.move_and_attack(kind, markers, alarm, machines, 50, tick, rules, rng) == (0, 0, 50)
    assert machines["resting"].all()
    alarm[:] = 1.0
    core.move_and_attack(kind, markers, alarm, machines, 50, 50, rules, rng)
    assert not machines["resting"].any()
    assert (machines["start"] == 51).all() and (machines["expiry"] == 151).all()
    assert core.move_and_attack(kind, markers, alarm, machines, 50, 51, rules, rng)[0] > 0


def test_memory_machines_descend_from_the_released_ones(config):
    sim = Simulation(config)
    released = {tuple(m) for m in sim.machines[["receptor_1", "receptor_2"]].tolist()}
    for _ in range(config.second_infection.tick):
        sim.step()
    memory = sim.memory_machines
    assert len(memory) > 0
    assert {tuple(m) for m in memory[["receptor_1", "receptor_2"]].tolist()} <= released


# Second infection


def test_second_infection_arrives_on_time_with_the_right_markers(config):
    config = change(change(config, "machine", count=0), "pathogen", growth_rate=0.0)
    config = change(config, "second_infection", tick=5, markers=(7, 9))
    sim = Simulation(config)
    start = sim.history[0]
    for _ in range(5):
        sim.step()
    assert sim.history[-1].pathogens == start.pathogens
    sim.step()
    now = sim.history[-1]
    assert now.pathogens > start.pathogens
    assert (sim.markers[sim.kind == core.PATHOGEN] == (7, 9)).all(axis=1).sum() == start.pathogens
    assert now.healthy_lost_to_pathogens == start.healthy - now.healthy


def test_run_waits_for_the_second_infection(config):
    config = change(config, "pathogen", growth_rate=0.0)
    config = change(change(config, "machine", rule="ONE", threshold=0, count=3000, receptors=(0, 0)), "learning", max_copies=0)
    sim = Simulation(config)
    sim.run()
    assert next(c.tick for c in sim.history[1:] if c.pathogens == 0) < config.second_infection.tick
    assert sim.tick > config.second_infection.tick + config.machine.release_tick


def test_similarity_of_the_second_pathogen(config):
    def shared(**changes):
        sims = [Simulation(replace(change(config, "second_infection", **changes), seed=s)) for s in range(60)]
        return np.mean([16 - np.bitwise_count(s.pathogen ^ s.second_pathogen) for s in sims])

    assert shared(change=0.0) == 16
    assert shared(change=0.1) == pytest.approx(14.4, abs=0.4)
    # Unrelated, but both copy 8 bits of the same body: 8 + 1/8 of 16 agree on average.
    assert shared(markers="new") == pytest.approx(10, abs=0.6)


# Whole runs


@pytest.mark.parametrize("seed", range(4))
def test_skipping_to_the_end_gives_the_same_result(config, seed):
    slow, quick = (Simulation(replace(config, seed=seed)) for _ in range(2))
    assert slow.run() == quick.skip_to_end()
    assert (slow.kind == quick.kind).all()
    assert (slow.markers == quick.markers).all()
    # "number" only serves the display, and copies made while skipping get theirs at the end.
    for field in set(slow.machines.dtype.names) - {"number"}:
        assert (slow.machines[field] == quick.machines[field]).all()
    assert slow.finished and quick.finished


def test_every_healthy_cell_is_accounted_for(config):
    sim = Simulation(config)
    start = sim.history[0].healthy
    end = sim.run()
    assert end.healthy == start - end.healthy_killed_by_machines - end.healthy_lost_to_pathogens


def test_learning_does_not_change_the_world(config):
    a, b = Simulation(config), Simulation(change(config, "learning", multiply=0.0, remember=0.0))
    assert (a.markers == b.markers).all()
    assert (a.second_pathogen == b.second_pathogen).all()
    assert (a.second_place == b.second_place).all()


def test_memory_speeds_up_the_second_infection(config):
    """The point of the milestone, as an average over many worlds."""
    def ticks_to_clear(remember):
        ticks = []
        for seed in range(40):
            sim = Simulation(replace(change(config, "learning", remember=remember), seed=seed))
            sim.run()
            start = config.second_infection.tick
            ticks.append(next((c.tick - start for c in sim.history[start + 1 :] if c.pathogens == 0), 250))
        return np.mean(ticks)

    assert ticks_to_clear(0.5) < 0.8 * ticks_to_clear(0.0)


@pytest.mark.parametrize(
    "section, bad",
    [
        ("learning", {"multiply": -1}),
        ("learning", {"remember": 1.5}),
        ("learning", {"danger": 0}),
        ("pathogen", {"mutation_rate": 2}),
        ("second_infection", {"markers": "typo"}),
        ("second_infection", {"tick": 10_000}),
        ("alarm", {"enabled": False}),  # nothing would tell machines when to multiply
    ],
)
def test_bad_settings_are_rejected(config, section, bad):
    with pytest.raises(ValueError):
        change(config, section, **bad)


def test_every_machine_keeps_its_own_number(config):
    sim = Simulation(config)
    receptors, copies = {}, 0
    while not sim.finished:
        sim.step()
        numbers = sim.machines["number"]
        assert numbers.min(initial=1) > 0 and len(set(numbers)) == len(numbers)
        for number, *pair in sim.machines[["number", "receptor_1", "receptor_2"]].tolist():
            copies += number not in receptors
            assert receptors.setdefault(number, pair) == pair  # receptors never change
    assert copies > 2 * config.machine.count  # both doses, and copies made during the run
