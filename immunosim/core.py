"""The fast rules of the world. No graphics and no settings files in here.

inline="always" builds small functions directly into the loops, which is faster.
"""

from typing import NamedTuple

import numba as nb
import numpy as np

from .markers import BITS, matching_bits

EMPTY, HEALTHY, PATHOGEN = 0, 1, 2
ONE, OR, AND = 0, 1, 2
NEVER = -1

# One row per machine.
MACHINE = np.dtype(
    [
        ("row", np.int64),
        ("col", np.int64),
        ("receptor_1", np.int64),
        ("receptor_2", np.int64),
        ("start", np.int64),  # first tick at work
        ("expiry", np.int64),  # first tick no longer at work
        ("veteran", np.bool_),  # has attacked inside an alarm zone, or is a copy of one that did
        ("resting", np.bool_),  # memory: harmless until an alarm wakes it
        ("number", np.int64),  # to recognise it in the next tick; new copies start with 0
    ],
    align=True,
)


class Rules(NamedTuple):
    """All settings the compiled code needs."""

    growth_rate: float
    mutation_rate: float
    patch_radius: int
    second_tick: int  # when the second infection arrives, or NEVER
    second_row: int
    second_col: int
    second_marker_1: int
    second_marker_2: int
    signal: float  # alarm released per destroyed cell, 0 if the alarm is off
    drift_passes: int
    drift_share: float
    fade: float
    follow: float
    detection: float
    rule: int
    threshold: int
    speed: float
    misread: float
    lifetime: int
    multiply: float  # copies per attack inside an alarm zone
    danger: float
    remember: float
    travel: float
    cell_growth: float  # chance that a healthy cell grows into an empty square, 0 without an implant
    invasion: float  # how easily pathogens overrun a healthy cell, compared with an empty square
    implant_radius: int
    slime_neighbours: int
    shield: float  # chance that slime stops an attack, 0 without an implant
    max_ticks: int


@nb.njit(cache=True, inline="always")
def random_neighbour(row, col, size, rng):
    """One of the 8 squares around this one. Edges wrap around."""
    k = int(rng.random() * 8)
    if k >= 4:
        k += 1  # skip 4, which is the square itself
    return (row + k // 3 - 1) % size, (col + k % 3 - 1) % size


@nb.njit(cache=True)
def drift_and_fade(alarm, passes, share, fade):
    """The alarm signal drifts evenly in all directions, and some of it fades away.

    In every pass, each square gives `share` of its signal to each side,
    first up and down, then left and right.
    """
    size = alarm.shape[0]
    keep = 1 - 2 * share
    halfway = np.empty_like(alarm)
    for _ in range(passes):
        for row in range(size):
            above, below = (row - 1) % size, (row + 1) % size
            for col in range(size):
                halfway[row, col] = keep * alarm[row, col] + share * (alarm[above, col] + alarm[below, col])
        for row in range(size):
            for col in range(1, size - 1):
                alarm[row, col] = keep * halfway[row, col] + share * (halfway[row, col - 1] + halfway[row, col + 1])
            for col in (0, size - 1):  # edges wrap around
                left, right = (col - 1) % size, (col + 1) % size
                alarm[row, col] = keep * halfway[row, col] + share * (halfway[row, left] + halfway[row, right])
    alarm *= 1 - fade


@nb.njit(cache=True, inline="always")
def follow_alarm(row, col, alarm, detection, rng):
    """Sniff two random neighbouring squares and pick the one with the stronger alarm.

    Signals below the detection limit are not noticed, which leaves a random step.
    """
    size = alarm.shape[0]
    row_a, col_a = random_neighbour(row, col, size, rng)
    row_b, col_b = random_neighbour(row, col, size, rng)
    if alarm[row_b, col_b] >= detection and alarm[row_b, col_b] > alarm[row_a, col_a]:
        return row_b, col_b
    return row_a, col_a


@nb.njit(cache=True)
def flip_table(chance):
    """Entry k is the probability that at most k of 16 bits flip, if each flips with this chance."""
    table = np.ones(BITS + 1)
    total = 0.0
    ways = 1.0  # how many ways there are to pick k of the 16 bits
    for k in range(BITS):
        total += ways * chance**k * (1 - chance) ** (BITS - k)
        table[k] = total
        ways = ways * (BITS - k) / (k + 1)
    return table


@nb.njit(cache=True, inline="always")
def random_flips(table, rng):
    """Which bits flip. Used for misread bits and for mutations."""
    # Draw how many bits flip, then which ones. Same odds as testing each of the
    # 16 bits on its own, but with far fewer random numbers.
    luck = rng.random()
    count = 0
    while count < BITS and luck >= table[count]:
        count += 1
    flips = 0
    while count > 0:
        bit = 1 << int(rng.random() * BITS)
        if not flips & bit:
            flips |= bit
            count -= 1
    return flips


@nb.njit(cache=True)
def infect(kind, markers, row, col, radius, marker_1, marker_2):
    """Place a round patch of pathogens. Returns how many healthy cells it replaced."""
    size = kind.shape[0]
    replaced = 0
    for r in range(-radius, radius + 1):
        for c in range(-radius, radius + 1):
            if r * r + c * c > radius * radius:
                continue
            to_row, to_col = (row + r) % size, (col + c) % size
            if kind[to_row, to_col] == HEALTHY:
                replaced += 1
            kind[to_row, to_col] = PATHOGEN
            markers[to_row, to_col, 0] = marker_1
            markers[to_row, to_col, 1] = marker_2
    return replaced


@nb.njit(cache=True)
def spread(kind, markers, alarm, rules, rng):
    """Each pathogen may copy itself into a neighbouring healthy or empty square.

    Every marker bit of the copy may flip: a mutation.
    A healthy cell that is overrun releases alarm signal.
    Returns how many healthy cells were overrun.
    """
    size = kind.shape[0]
    table = flip_table(rules.mutation_rate)
    overrun = 0
    # Fixed at the start of the tick, so new copies wait until the next one.
    sources = np.argwhere(kind == PATHOGEN)
    for i in range(len(sources)):
        if rng.random() >= rules.growth_rate:
            continue
        row, col = sources[i, 0], sources[i, 1]
        to_row, to_col = random_neighbour(row, col, size, rng)
        if kind[to_row, to_col] == PATHOGEN:
            continue
        if kind[to_row, to_col] == HEALTHY:
            if rules.invasion < 1 and rng.random() >= rules.invasion:
                continue  # the healthy cell holds its place
            overrun += 1
            alarm[to_row, to_col] += rules.signal
        kind[to_row, to_col] = PATHOGEN
        for m in range(2):
            flips = random_flips(table, rng) if rules.mutation_rate > 0 else 0
            markers[to_row, to_col, m] = markers[row, col, m] ^ flips
    return overrun


@nb.njit(cache=True)
def regrow(kind, markers, chance, rng):
    """Healthy cells copy themselves into neighbouring empty squares, but never push anyone out."""
    size = kind.shape[0]
    gaps = np.argwhere(kind == EMPTY)
    # Asking each gap for one random neighbour is as likely to fill it as asking every
    # healthy cell where it wants to grow, but there are far fewer gaps than cells.
    parents = np.full((len(gaps), 2), NEVER)
    for i in range(len(gaps)):
        if rng.random() < chance:
            row, col = random_neighbour(gaps[i, 0], gaps[i, 1], size, rng)
            if kind[row, col] == HEALTHY:
                parents[i, 0], parents[i, 1] = row, col
    # Filled only now, so new cells wait until the next tick before they grow.
    for i in range(len(gaps)):
        if parents[i, 0] != NEVER:
            row, col = gaps[i, 0], gaps[i, 1]
            kind[row, col] = HEALTHY
            for m in range(2):
                markers[row, col, m] = markers[parents[i, 0], parents[i, 1], m]


@nb.njit(cache=True)
def is_slimy(kind, row, col, rules):
    """Pathogens on the implant that are crowded by other pathogens sit under slime (a biofilm)."""
    size = kind.shape[0]
    centre = size // 2
    if (row - centre) ** 2 + (col - centre) ** 2 > rules.implant_radius**2:
        return False
    crowd = -1  # do not count the square itself
    for r in range(-1, 2):
        for c in range(-1, 2):
            crowd += kind[(row + r) % size, (col + c) % size] == PATHOGEN
    return crowd >= rules.slime_neighbours


@nb.njit(cache=True)
def slime_map(kind, rules):
    """Which pathogens are protected by slime at the moment, for display."""
    slime = np.zeros(kind.shape, dtype=np.bool_)
    if rules.shield > 0:
        for row, col in np.argwhere(kind == PATHOGEN):
            slime[row, col] = is_slimy(kind, row, col, rules)
    return slime


@nb.njit(cache=True, inline="always")
def receptor_matches(receptor, marker, threshold, table, rng):
    """Read a marker, misreading some bits, and compare it with the receptor."""
    return matching_bits(receptor, np.int64(marker) ^ random_flips(table, rng)) >= threshold


@nb.njit(cache=True, inline="always")
def should_attack(receptor_1, receptor_2, marker_1, marker_2, threshold, rule, table, rng):
    """Combine the two receptors with the ONE, OR or AND rule."""
    first = receptor_matches(receptor_1, marker_1, threshold, table, rng)
    # Only read the second marker if it can still change the answer.
    if rule == ONE or (rule == OR and first) or (rule == AND and not first):
        return first
    return receptor_matches(receptor_2, marker_2, threshold, table, rng)


@nb.njit(cache=True)
def retire(machines, count, size, tick, rules, rng):
    """Remove expired machines. Some veterans stay behind as resting memory machines.

    Returns the new number of machines.
    """
    kept = 0
    for i in range(count):
        if not machines[i].resting and machines[i].expiry <= tick:
            if not (machines[i].veteran and rng.random() < rules.remember):
                continue
            machines[i].resting = True
            # The blood carries it to a random place.
            machines[i].row = int(rng.random() * size)
            machines[i].col = int(rng.random() * size)
        if kept != i:
            machines[kept] = machines[i]
        kept += 1
    return kept


@nb.njit(cache=True)
def patrol(machine, alarm, tick, rules, rng):
    """A resting machine sometimes travels to a random place. An alarm there wakes it up."""
    size = alarm.shape[0]
    if rng.random() < rules.travel:
        machine.row = int(rng.random() * size)
        machine.col = int(rng.random() * size)
    if alarm[machine.row, machine.col] >= rules.danger:
        machine.resting = False
        machine.start = tick + 1
        machine.expiry = tick + 1 + rules.lifetime


@nb.njit(cache=True)
def move_and_attack(kind, markers, alarm, machines, count, tick, rules, rng):
    """Walk every machine at work and check each square it lands on.

    Returns (healthy cells killed, pathogens killed, new number of machines).
    """
    size = kind.shape[0]
    table = flip_table(rules.misread)
    healthy_killed = 0
    pathogens_killed = 0
    total = count  # copies are added at the end and start work in the next tick
    for i in range(count):
        machine = machines[i]
        if machine.resting:
            patrol(machine, alarm, tick, rules, rng)
            continue
        if not machine.start <= tick < machine.expiry:
            continue
        steps = int(rules.speed)
        if rng.random() < rules.speed - steps:
            steps += 1
        row, col = machine.row, machine.col
        for _ in range(steps):
            if rules.follow > 0 and rng.random() < rules.follow:
                row, col = follow_alarm(row, col, alarm, rules.detection, rng)
            else:
                row, col = random_neighbour(row, col, size, rng)
            if kind[row, col] == EMPTY:
                continue
            if rules.shield > 0 and kind[row, col] == PATHOGEN and is_slimy(kind, row, col, rules):
                if rng.random() < rules.shield:
                    continue  # the slime hides the markers
            if not should_attack(
                machine.receptor_1, machine.receptor_2, markers[row, col, 0], markers[row, col, 1],
                rules.threshold, rules.rule, table, rng,
            ):
                continue
            if kind[row, col] == HEALTHY:
                healthy_killed += 1
            else:
                pathogens_killed += 1
            kind[row, col] = EMPTY
            # A machine cannot tell what it hit. The alarm is its only hint that this was an enemy.
            if rules.signal > 0 and alarm[row, col] >= rules.danger:
                machine.veteran = True
                copies = int(rules.multiply)
                if rules.multiply > copies and rng.random() < rules.multiply - copies:
                    copies += 1
                for _ in range(min(copies, len(machines) - total)):
                    machines[total] = machine
                    machines[total].number = 0
                    machines[total].row = row
                    machines[total].col = col
                    machines[total].start = tick + 1
                    machines[total].expiry = tick + 1 + rules.lifetime
                    total += 1
        machine.row, machine.col = row, col
    return healthy_killed, pathogens_killed, total


@nb.njit(cache=True)
def one_tick(kind, markers, alarm, machines, count, tick, totals, rules, spread_rng, machine_rng):
    """Everything that happens in one tick. Returns the new number of machines.

    Adds to totals: healthy killed by machines, healthy lost to pathogens, pathogens killed.
    """
    if tick == rules.second_tick:
        totals[1] += infect(
            kind, markers, rules.second_row, rules.second_col, rules.patch_radius,
            rules.second_marker_1, rules.second_marker_2,
        )
    totals[1] += spread(kind, markers, alarm, rules, spread_rng)
    if rules.cell_growth > 0:
        regrow(kind, markers, rules.cell_growth, spread_rng)
    if rules.signal > 0:
        drift_and_fade(alarm, rules.drift_passes, rules.drift_share, rules.fade)
    count = retire(machines, count, len(kind), tick, rules, machine_rng)
    healthy, pathogens, count = move_and_attack(
        kind, markers, alarm, machines, count, tick, rules, machine_rng
    )
    totals[0] += healthy
    totals[2] += pathogens
    return count


@nb.njit(cache=True)
def is_finished(kind, machines, count, tick, rules):
    """True once nothing can happen any more, or time is up."""
    if tick >= rules.max_ticks:
        return True
    if tick <= rules.second_tick:
        return False
    # After the infection is cleared, machines can still kill healthy cells, so keep
    # going until they expire. Stopping early would hide that damage.
    for i in range(count):
        if not machines[i].resting and machines[i].expiry > tick:
            return False
    if np.any(kind == PATHOGEN):
        return False
    # Healthy cells may still be filling the gaps.
    return not (rules.cell_growth > 0 and np.any(kind == EMPTY) and np.any(kind == HEALTHY))


@nb.njit(cache=True)
def run_to_end(kind, markers, alarm, machines, count, tick, totals, rules, spread_rng, machine_rng):
    """All remaining ticks in one go, for training. Returns (last tick, number of machines)."""
    while not is_finished(kind, machines, count, tick, rules):
        count = one_tick(kind, markers, alarm, machines, count, tick, totals, rules, spread_rng, machine_rng)
        tick += 1
    return tick, count
