"""Creates the 16-bit surface markers and counts matching bits."""

import numba as nb
import numpy as np

BITS = 16
MAX_ROUNDS = 1000  # how often to redraw receptors before giving up


def random_bit_flips(shape, chance, rng):
    """16-bit masks in which each bit is 1 with the given chance."""
    bits = rng.random((*shape, BITS)) < chance
    return (bits * (1 << np.arange(BITS))).sum(axis=-1).astype(np.uint16)


def make_template(rng):
    """The two markers that healthy cells are based on."""
    return rng.integers(0, 1 << BITS, size=2, dtype=np.uint16)


def make_healthy(template, shape, variation, rng):
    """Two markers per cell: the template with a few bits flipped."""
    return template ^ random_bit_flips((*shape, 2), variation, rng)


def make_pathogen(template, disguise, rng):
    """Two markers that copy `disguise` bits of the template; the rest are random.

    Random bits agree with the template half the time by luck.
    """
    markers = rng.integers(0, 1 << BITS, size=2, dtype=np.uint16)
    for i in range(2):
        copied_bits = rng.choice(BITS, size=disguise, replace=False)
        mask = np.uint16(sum(1 << int(bit) for bit in copied_bits))
        markers[i] = (markers[i] & ~mask) | (template[i] & mask)
    return markers


def make_member(pattern, variation, rng):
    """A member of a pathogen family: the family's pattern with a few bits flipped."""
    return pattern ^ random_bit_flips((2,), variation, rng)


def make_varied_receptors(template, count, rule, safe_threshold, rng):
    """Random receptors for every machine, without those that would attack healthy cells.

    A machine is thrown away if its receptors match the healthy template at
    `safe_threshold`, like young T cells that react to the body's own cells.
    """
    kept = np.empty((0, 2), dtype=np.uint16)
    for _ in range(MAX_ROUNDS):
        receptors = rng.integers(0, 1 << BITS, size=(max(count, 1000), 2), dtype=np.uint16)
        matches = BITS - np.bitwise_count(receptors ^ template) >= safe_threshold
        if rule == "ONE":
            attacks_healthy = matches[:, 0]
        elif rule == "OR":
            attacks_healthy = matches.any(axis=1)
        else:
            attacks_healthy = matches.all(axis=1)
        kept = np.concatenate([kept, receptors[~attacks_healthy]])
        if len(kept) >= count:
            return kept[:count]
    raise ValueError(
        "Almost every random receptor would attack healthy cells. "
        "Raise machine.threshold or lower learning.self_margin."
    )


@nb.njit(cache=True)
def matching_bits(a, b):
    """How many of the 16 bits are equal."""
    different = (np.int64(a) ^ np.int64(b)) & 0xFFFF
    count = BITS
    while different:
        different &= different - 1  # clears the lowest 1 bit
        count -= 1
    return count
