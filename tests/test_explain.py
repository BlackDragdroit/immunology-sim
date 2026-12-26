"""The explanations must say the same as the rules that really decide."""

from dataclasses import replace

import numba as nb
import numpy as np
import pytest

from immunosim import core
from immunosim.config import DEFAULT_PATH, load_config
from immunosim.explain import combine, count_matches, explain_machine, explain_square, yes_chances
from immunosim.simulation import RULE_CODES, Simulation


@nb.njit
def share_of_attacks(receptors, markers, threshold, rule, misread, tries, rng):
    table = core.flip_table(misread)
    attacks = 0
    for _ in range(tries):
        attacks += core.should_attack(
            receptors[0], receptors[1], markers[0], markers[1], threshold, rule, table, rng
        )
    return attacks / tries


@pytest.mark.parametrize("rule", RULE_CODES)
@pytest.mark.parametrize("misread", [0.0, 0.05, 0.3])
def test_chances_agree_with_the_real_rules(rule, misread):
    rng = np.random.default_rng(1)
    tries = 100_000
    for threshold in (0, 7, 10, 13, 16):
        chances = yes_chances(threshold, misread)
        for flips in (0, 0x0007, 0x00FF):
            receptors = np.array([0x1234, 0xABCD])
            markers = np.array([0x1234 ^ flips, 0xABCD ^ 0x0011])
            first, second = count_matches(receptors, markers)
            expected = combine(chances[first], chances[second], rule)
            seen = share_of_attacks(receptors, markers, threshold, RULE_CODES[rule], misread, tries, rng)
            assert seen == pytest.approx(expected, abs=5 * (expected * (1 - expected) / tries) ** 0.5 + 1e-9)


def running(name, ticks):
    sim = Simulation(load_config(DEFAULT_PATH.parent / f"{name}.toml"))
    for _ in range(ticks):
        sim.step()
    return sim


def test_a_cell_is_compared_with_the_machine_that_fits_best():
    sim = running("memory", 80)
    machines = sim.active_machines
    for row, col in np.argwhere(sim.kind != core.EMPTY)[::1500]:
        info = explain_square(sim, int(row), int(col))
        assert info["kind"] == ("pathogen" if sim.kind[row, col] == core.PATHOGEN else "healthy")
        matches = [
            [16 - (int(m[f"receptor_{i + 1}"]) ^ int(sim.markers[row, col, i])).bit_count() for i in (0, 1)]
            for m in machines
        ]
        assert info["at_work"] == len(machines)
        assert info["fitting"] == sum(min(pair) >= sim.config.machine.threshold for pair in matches)  # the AND rule
        best = info["best"]
        assert best["matches"] in matches
        assert best["fits"] == (min(best["matches"]) >= sim.config.machine.threshold)
        assert best["fits"] or info["fitting"] == 0


def test_a_machine_knows_how_much_of_the_world_it_fits():
    sim = running("memory", 80)
    for machine in sim.active_machines[::150]:
        info = explain_machine(sim, int(machine["number"]))
        for kind, name in ((core.PATHOGEN, "pathogens"), (core.HEALTHY, "healthy")):
            cells = sim.markers[sim.kind == kind]
            fits = np.ones(len(cells), dtype=bool)
            for i in (0, 1):
                fits &= 16 - np.bitwise_count(cells[:, i] ^ np.uint16(machine[f"receptor_{i + 1}"])) >= 10
            assert (info[name], info[f"{name}_fitting"]) == (len(cells), fits.sum())
        assert info["ticks_left"] == machine["expiry"] - sim.tick
        assert info["against_healthy"]["markers"] == sim.template.tolist()


def test_the_most_common_pathogen_is_used():
    sim = running("memory", 5)
    sim.kind[:] = core.HEALTHY
    sim.kind[0, :3] = core.PATHOGEN
    sim.markers[0, :3] = [[5, 65535], [40000, 7], [40000, 7]]
    number = int(sim.machines["number"][0])
    assert explain_machine(sim, number)["against_pathogen"]["markers"] == [40000, 7]
    sim.kind[0, :3] = core.EMPTY
    info = explain_machine(sim, number)
    assert info["pathogens"] == 0 and info["against_pathogen"]["markers"] == sim.pathogen.tolist()


def test_slime_lowers_the_chance():
    sim = running("implant", 60)
    row, col = (int(v) for v in np.argwhere(sim.slime)[0])
    slimy = explain_square(sim, row, col)
    sim.change(replace(sim.config, implant=replace(sim.config.implant, shield=0.0)))
    free = explain_square(sim, row, col)
    assert slimy["slime"] and not free["slime"]
    assert slimy["best"]["chance"] == pytest.approx(0.05 * free["best"]["chance"])


def test_mutations_are_counted():
    sim = running("memory", 1)
    row, col = (int(v) for v in np.argwhere(sim.kind == core.PATHOGEN)[0])
    sim.markers[row, col] = sim.pathogen ^ np.array([0b101, 0b1], dtype=np.uint16)
    assert explain_square(sim, row, col)["changed"] == 3


def test_empty_places_and_missing_machines():
    sim = running("implant", 0)
    row, col = (int(v) for v in np.argwhere(sim.kind == core.EMPTY)[0])
    info = explain_square(sim, row, col)
    assert info["kind"] == "empty" and info["on_implant"] and "best" not in info
    assert explain_machine(sim, 10**6)["gone"]
    row, col = (int(v) for v in np.argwhere(sim.kind == core.HEALTHY)[0])
    assert explain_square(sim, row, col)["best"] is None  # the machines have not arrived yet


def test_looking_changes_nothing():
    watched, alone = running("memory", 0), running("memory", 0)
    while not alone.finished:
        alone.step()
        assert watched.step() == alone.history[-1]
        explain_square(watched, 60, 60)
        explain_machine(watched, 1)
    assert (watched.markers == alone.markers).all()
