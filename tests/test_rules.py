"""Checks single rules in isolation: markers, receptors, spreading, attacking."""

import numpy as np
import pytest

from immunosim import core
from immunosim.config import AlarmConfig
from immunosim.markers import make_healthy, make_pathogen, matching_bits

NO_MISREADS = core.flip_table(0.0)
RULES = {"ONE": core.ONE, "OR": core.OR, "AND": core.AND}


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def pair(a, b):
    return np.array([a, b], dtype=np.uint16)


def make_rules(**changes):
    """Plain rules: no mutation, no alarm, no learning, and machines that never misread."""
    plain = dict(
        growth_rate=1.0, mutation_rate=0.0, patch_radius=1, second_tick=core.NEVER, second_row=0,
        second_col=0, second_marker_1=0, second_marker_2=0, signal=0.0, drift_passes=1, drift_share=0.1,
        fade=0.02, follow=0.0, detection=0.0, rule=core.ONE, threshold=16, speed=1.0, misread=0.0,
        lifetime=100, multiply=0.0, danger=0.01, remember=0.0, travel=0.0, max_ticks=100,
        cell_growth=0.0, invasion=1.0, implant_radius=0, slime_neighbours=6, shield=0.0,
    )
    return core.Rules(**(plain | changes))


def make_machines(count, room=0, row=5, col=5, receptors=(0, 0), expiry=100):
    machines = np.zeros(count + room, dtype=core.MACHINE)
    machines["row"], machines["col"], machines["expiry"] = row, col, expiry
    machines["receptor_1"], machines["receptor_2"] = receptors
    return machines


def make_grid(size, kind):
    return np.full((size, size), kind, dtype=np.uint8), np.zeros((size, size, 2), dtype=np.uint16)


def test_matching_bits():
    assert matching_bits(np.uint16(0xFFFF), np.uint16(0xFFFF)) == 16
    assert matching_bits(np.uint16(0xFFFF), np.uint16(0x0000)) == 0
    assert matching_bits(np.uint16(0b1011), np.uint16(0b0010)) == 14


def test_healthy_cells_vary_by_the_requested_amount(rng):
    template = pair(0xA3F0, 0x1C2B)
    cells = make_healthy(template, (200, 200), 0.05, rng)
    differing_bits = np.bitwise_count(cells ^ template).mean()
    assert differing_bits == pytest.approx(16 * 0.05, rel=0.03)


@pytest.mark.parametrize("disguise", [0, 8, 16])
def test_disguise_raises_similarity_to_healthy(rng, disguise):
    template = pair(0xA3F0, 0x1C2B)
    pathogens = np.array([make_pathogen(template, disguise, rng) for _ in range(2000)])
    shared = 16 - np.bitwise_count(pathogens ^ template)
    assert shared.min() >= disguise
    # Copied bits always agree, random ones half the time.
    assert shared.mean() == pytest.approx(disguise + (16 - disguise) / 2, abs=0.15)


@pytest.mark.parametrize(
    "rule, both, only_first, only_second, neither",
    [
        ("ONE", True, True, False, False),
        ("OR", True, True, True, False),
        ("AND", True, False, False, False),
    ],
)
def test_rules(rng, rule, both, only_first, only_second, neither):
    receptors = pair(0xFFFF, 0xFFFF)

    def attack(first, second):
        return core.should_attack(*receptors, *pair(first, second), 14, RULES[rule], NO_MISREADS, rng)

    assert attack(0xFFFF, 0xFFFF) == both
    assert attack(0xFFFF, 0x0000) == only_first
    assert attack(0x0000, 0xFFFF) == only_second
    assert attack(0x0000, 0x0000) == neither


def test_threshold_is_inclusive(rng):
    marker = np.uint16(0xFFFC)  # agrees with 0xFFFF in exactly 14 bits
    assert core.receptor_matches(np.uint16(0xFFFF), marker, 14, NO_MISREADS, rng)
    assert not core.receptor_matches(np.uint16(0xFFFF), marker, 15, NO_MISREADS, rng)


@pytest.mark.parametrize("rule, expected", [("OR", 0.998), ("ONE", 0.957), ("AND", 0.916)])
def test_misreads_give_the_calculated_hit_rate(rng, rule, expected):
    """The worked example from the plan: threshold 14, 5% misreads, perfect receptors."""
    markers = pair(0xA3F0, 0x1C2B)
    table = core.flip_table(0.05)
    hits = [
        core.should_attack(*markers, *markers, 14, RULES[rule], table, rng) for _ in range(20_000)
    ]
    assert np.mean(hits) == pytest.approx(expected, abs=0.008)


@pytest.mark.parametrize("misread", [0.0, 0.05, 0.5, 1.0])
def test_flip_table_matches_reading_bit_by_bit(rng, misread):
    table = core.flip_table(misread)
    wrong = (rng.random((100_000, 16)) < misread).sum(axis=1)
    expected = [(wrong <= k).mean() for k in range(17)]
    assert table == pytest.approx(expected, abs=0.006)


def test_every_bit_is_misread_equally_often(rng):
    """A single-bit difference must be hidden or revealed equally often at any position."""
    table = core.flip_table(0.05)
    rates = [
        np.mean([
            core.receptor_matches(np.uint16(0), np.uint16(1 << bit), 16, table, rng)
            for _ in range(20_000)
        ])
        for bit in range(16)
    ]
    # Reads as a perfect match only if exactly this bit is misread.
    assert rates == pytest.approx([0.05 * 0.95**15] * 16, abs=0.007)


def test_neighbours_are_the_8_surrounding_squares_and_wrap(rng):
    seen = {core.random_neighbour(0, 0, 10, rng) for _ in range(1000)}
    assert seen == {(r, c) for r in (9, 0, 1) for c in (9, 0, 1)} - {(0, 0)}


@pytest.mark.parametrize("target, expected_overrun", [(core.HEALTHY, 1), (core.EMPTY, 0)])
def test_pathogens_spread_into_healthy_and_empty_squares(rng, target, expected_overrun):
    kind, markers = make_grid(5, target)
    kind[2, 2] = core.PATHOGEN
    markers[2, 2] = (7, 9)
    alarm = np.zeros((5, 5))
    overrun = core.spread(kind, markers, alarm, make_rules(signal=1.0), rng)
    assert overrun == expected_overrun
    infected = kind == core.PATHOGEN
    assert infected.sum() == 2  # the new copy has to wait for the next tick
    assert (markers[infected] == (7, 9)).all()
    # Only a destroyed healthy cell raises the alarm, in its own square.
    assert alarm.sum() == expected_overrun
    assert alarm[2, 2] == 0


def test_attack_empties_the_square_and_machine_carries_on(rng):
    kind, markers = make_grid(20, core.PATHOGEN)
    healthy, pathogens, _ = core.move_and_attack(
        kind, markers, np.zeros((20, 20)), make_machines(1), 1, 0, make_rules(rule=core.AND, speed=50.0), rng
    )
    assert healthy == 0
    assert pathogens > 1
    assert (kind == core.EMPTY).sum() == pathogens


def test_machines_leave_non_matching_cells_alone(rng):
    kind, markers = make_grid(20, core.HEALTHY)
    machines = make_machines(1, receptors=(0xFFFF, 0xFFFF))
    rules = make_rules(rule=core.OR, threshold=1, speed=50.0)
    result = core.move_and_attack(kind, markers, np.zeros((20, 20)), machines, 1, 0, rules, rng)
    assert result == (0, 0, 1)
    assert (kind == core.HEALTHY).all()


def test_alarm_drifts_evenly_across_the_edges_and_fades():
    alarm = np.zeros((21, 21))
    alarm[0, 0] = 1.0
    core.drift_and_fade(alarm, 3, 0.25, 0.1)
    assert alarm.sum() == pytest.approx(0.9)  # drifting loses nothing, fading takes 10%
    centred = np.roll(alarm, (10, 10), axis=(0, 1))
    assert centred == pytest.approx(centred.T)
    assert centred == pytest.approx(centred[::-1, ::-1])
    assert centred[10, 10] == centred.max()


@pytest.mark.parametrize("reach, fade", [(4, 0.02), (8, 0.02), (8, 0.1)])
def test_alarm_range_is_the_distance_from_the_settings(reach, fade):
    """A steady line of damage gives a signal that drops to 1/e over the range."""
    alarm = np.zeros((8 * reach, 8 * reach))
    settings = AlarmConfig(range=reach, fade=fade)
    for _ in range(600):
        alarm[0] += 1
        core.drift_and_fade(alarm, *settings.drift, fade)
    assert alarm[2 * reach, 0] / alarm[reach, 0] == pytest.approx(np.exp(-1), rel=0.06)


def signal_slope(size):
    """A signal that gets stronger from left to right."""
    return np.tile(np.arange(size, dtype=float), (size, 1))


def average_step_right(alarm, detection, rng, start=50):
    return np.mean([core.follow_alarm(start, start, alarm, detection, rng)[1] - start for _ in range(5000)])


def test_machines_move_towards_a_stronger_alarm(rng):
    assert average_step_right(signal_slope(100), 0.0, rng) > 0.3


def test_machines_do_not_notice_weak_signals(rng):
    assert average_step_right(signal_slope(100), 1000.0, rng) == pytest.approx(0, abs=0.04)


def test_machines_wander_evenly_without_a_signal(rng):
    assert average_step_right(np.zeros((100, 100)), 0.0, rng) == pytest.approx(0, abs=0.04)
