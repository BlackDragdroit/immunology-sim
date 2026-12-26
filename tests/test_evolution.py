"""Checks pathogen families and evolutionary training."""

from dataclasses import replace

import numpy as np
import pytest

from immunosim import evolution
from immunosim.config import load_config
from immunosim.evolution import mutate, random_design, shrink, train, training_scores
from immunosim.families import make_pathogen_sets, make_worlds
from immunosim.scoring import Results, evaluate


@pytest.fixture
def config():
    """A tiny, fast training setup."""
    base = load_config()
    return replace(
        base,
        world=replace(base.world, size=32),
        machine=replace(base.machine, count=40),
        run=replace(base.run, max_ticks=60),
        training=replace(base.training, generations=3, population=8, survivors=2, worlds=4, world_size=24),
    )


@pytest.fixture
def sets(config):
    return make_pathogen_sets(config)


def test_test_pathogens_are_never_in_the_training_set(sets):
    training = set(sets.training)
    assert training.isdisjoint(sets.unseen_members)
    assert training.isdisjoint(sets.unseen_families)


def test_set_sizes(config, sets):
    f = config.families
    assert len(sets.training) == f.count * f.training_members
    assert len(sets.unseen_members) == f.count * f.unseen_members
    assert len(sets.unseen_families) == f.unseen_families


def test_members_resemble_their_own_family(config, sets):
    differing = np.bitwise_count(
        np.array(sets.unseen_members, dtype=np.uint16).reshape(config.families.count, -1, 2)
        ^ np.array(sets.patterns, dtype=np.uint16)[:, None]
    )
    assert differing.mean() < 2  # of 16 bits, with 5% variation


def test_worlds_use_every_pathogen_equally(sets):
    worlds = make_worlds(sets.template, sets.training, 2 * len(sets.training), np.random.default_rng(0))
    used = [world.pathogen for world in worlds]
    assert all(used.count(p) == 2 for p in sets.training)
    assert len({world.seed for world in worlds}) == len(worlds)
    assert {world.template for world in worlds} == {sets.template}


def test_partial_credit():
    def results(pathogens):
        pathogens = np.array(pathogens, dtype=float)
        return Results((pathogens == 0) * 1.0, np.array([0.1] * 4), pathogens)

    untreated = results([200, 200, 200, 200])
    scores = training_scores(results([0, 50, 200, 300]), untreated, penalty=1)
    # Cleared, three quarters smaller, no effect, no effect.
    assert scores == pytest.approx([1 - 0.1, 0.375 - 0.1, -0.1, -0.1])


def test_shrinking_keeps_the_machine_density(config):
    small = shrink(load_config(), 64)
    assert small.world.size == 64
    assert small.machine.count == 125  # a quarter of 500


def test_random_designs_and_mutants_respect_the_rules(config):
    rng = np.random.default_rng(0)
    design = random_design(config.machine, rng)
    for _ in range(300):  # MachineConfig itself rejects a broken budget or threshold
        design = mutate(design, config.training, rng)
        assert design.count == config.machine.count
        assert design.release_tick == config.machine.release_tick


def test_mutation_rate_is_respected(config):
    rng = np.random.default_rng(0)
    design = replace(config.machine, receptors=(0, 0))
    children = [mutate(design, config.training, rng) for _ in range(3000)]
    flipped = np.bitwise_count(np.array([c.receptors for c in children])).mean() / 16
    assert flipped == pytest.approx(config.training.bit_flip, rel=0.1)


def test_training_is_repeatable_and_never_touches_test_pathogens(config, sets, monkeypatch):
    seen = set()
    original = evolution.evaluate_all

    def spy(configs, worlds, pool):
        seen.update(world.pathogen for world in worlds)
        return original(configs, worlds, pool)

    monkeypatch.setattr(evolution, "evaluate_all", spy)
    monkeypatch.setattr(evolution, "FINAL_WORLDS", 5)
    first = train(config, sets)
    assert seen <= set(sets.training)
    assert len(first[1]) == config.training.generations
    assert first[0].count == config.machine.count  # back to the full-size world
    assert train(config, sets) == first


def test_training_finds_an_obvious_improvement(config, sets, monkeypatch):
    """With a huge penalty, designs that spare healthy cells must win."""
    monkeypatch.setattr(evolution, "FINAL_WORLDS", 5)
    config = replace(config, scoring=replace(config.scoring, penalty=50))
    best, _ = train(config, sets)
    worlds = make_worlds(sets.template, sets.training, 5, np.random.default_rng(1))
    assert evaluate(replace(config, machine=best), worlds).killed.mean() < 0.05
