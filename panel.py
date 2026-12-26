"""What the settings panel of the UI shows: names, explanations and the range of every slider.

Contains no rules and no values. Those are in config/ and immunosim/.
"""

import math
import re
from dataclasses import fields

from immunosim.config import (
    COPY_PATHOGEN, FROM_FIRST, NEW, RANDOM, SECTIONS, VARIED, Config, config_from_dict,
)
from immunosim.simulation import LIVE

MAX_SEED = 2**32 - 1
OWN = "own"  # the choice "my own pattern" for markers, which are then two 16-bit numbers


def number(key, name, help, low, high, unit="", curve=1, whole=False):
    """A slider. A curve above 1 gives small values more room on it. "%" shows 0.08 as 8%."""
    return dict(kind="number", key=key, name=name, help=help, low=low, high=high, unit=unit, curve=curve, whole=whole)


def share(key, name, help):
    return dict(kind="share", key=key, name=name, help=help, low=0, high=1, unit="%", curve=1, whole=False)


def pair(key, name, help, low, high, unit="", curve=1):
    """Two sliders: the value at a budget share of 0% and the one at 100%."""
    return number(key, name, help, low, high, unit, curve) | {"kind": "pair"}


def choice(key, name, help, options):
    return dict(kind="choice", key=key, name=name, help=help, options=options)


def markers(key, name, help, options, parts):
    """Either one of the options or an own pattern of two times 16 bits."""
    return dict(
        kind="markers", key=key, name=name, help=help, options=options | {OWN: "My own pattern"}, parts=parts
    )


# Pathogen families and training play no role in a single run, so the page only shows them for training.
OUTSIDE_RUNS = ("families", "training")
# Training finds these by itself or makes its own:
NOT_FOR_TRAINING = (
    "machine.rule", "machine.threshold", "machine.receptors",
    "machine.speed_share", "machine.lifetime_share", "machine.accuracy_share",
    "learning.self_margin", "world.template", "pathogen.markers",
)
# Two settings side by side always have these in common. Otherwise it would not be the same world.
SHARED = ("seed", "world.size", "run.max_ticks")
SHARED_SECTIONS = ("scoring", *OUTSIDE_RUNS)

GROUPS = [
    {
        "id": "training",
        "name": "Training",
        "note": "Designs that do well are kept and copied with small changes, again and again.",
        "settings": [
            number("training.generations", "Generations", "Rounds of testing, keeping the best and copying them.",
                   1, 200, curve=2, whole=True),
            number("training.population", "Designs per generation", "How many different designs compete in every round.",
                   4, 300, curve=2, whole=True),
            number("training.survivors", "Kept designs",
                   "The best ones, which are copied for the next round. Must be fewer than there are designs.",
                   1, 100, curve=2, whole=True),
            number("training.worlds", "Worlds per design",
                   "How often each design is tested per round. More worlds mean less luck, but take longer.",
                   1, 200, curve=2, whole=True),
            number("training.world_size", "Size of training worlds",
                   "Smaller worlds are faster. The number of machines shrinks along with them.",
                   16, 128, "squares", whole=True),
            number("training.bit_flip", "Changes to receptors", "Chance for each receptor bit to flip in a copy.",
                   0, 0.5, "%", 2),
            number("training.threshold_step", "Changes to the threshold", "Chance that it moves by 1 bit in a copy.",
                   0, 1, "%"),
            number("training.rule_change", "Changes to the attack rule", "Chance that a copy picks a new rule.",
                   0, 1, "%"),
            number("training.budget_step", "Changes to the budget", "Typical shift of each budget share in a copy.",
                   0, 0.5, "%", 2),
        ],
    },
    {
        "id": "families",
        "name": "Pathogen families",
        "note": "Members of a family look alike. Machines train on some members and are tested on others.",
        "settings": [
            number("families.count", "Families", "How many different ones the machines train on.", 1, 10, whole=True),
            number("families.member_variation", "Difference between members",
                   "Chance for each marker bit to differ from the pattern of the family.", 0.01, 0.5, "%", 2),
            number("families.training_members", "Members to train on", "Per family.", 1, 100, curve=2, whole=True),
            number("families.unseen_members", "Members only for the test",
                   "Per family. The machines never meet them in training.", 1, 100, curve=2, whole=True),
            number("families.unseen_families", "New families for the test",
                   "One pathogen from each of these completely unknown families.", 1, 200, curve=2, whole=True),
        ],
    },
    {
        "id": "world",
        "name": "World and time",
        "settings": [
            dict(
                kind="seed", key="seed", name="World number", low=0, high=MAX_SEED,
                help="Decides all the luck. The same number and settings always give exactly the same run.",
            ),
            number("world.size", "World size", "Squares along each side. A bigger world takes longer to fill.",
                   32, 256, whole=True),
            number("run.max_ticks", "Longest run", "The run stops after this many ticks, even if pathogens are left.",
                   10, 5000, "ticks", 2, whole=True),
            number("world.healthy_variation", "Variety of healthy cells",
                   "How often a bit on a healthy cell differs from the healthy pattern. "
                   "More variety makes mistakes more likely.",
                   0, 0.5, "%", 2),
            markers("world.template", "Healthy pattern", "The two markers that all healthy cells are based on.",
                    {RANDOM: "Random"}, ["Marker 1", "Marker 2"]),
        ],
    },
    {
        "id": "pathogen",
        "name": "Pathogen",
        "settings": [
            number("pathogen.growth_rate", "Growth", "Chance per tick that a pathogen copies itself into a neighbour square.",
                   0, 1, "%", 2),
            number("pathogen.mutation_rate", "Mutation",
                   "Chance for each marker bit to flip when a pathogen copies itself. "
                   "Mutants can escape the machines.",
                   0, 0.5, "%", 3),
            number("pathogen.disguise", "Disguise",
                   "Bits per marker copied from healthy cells. More disguise makes the pathogen harder to tell apart.",
                   0, 16, "of 16 bits", whole=True),
            number("pathogen.patch_radius", "Patch radius",
                   "Size of the infection at the start. On an implant, only the second infection uses it.",
                   0, 20, "squares", whole=True),
            markers("pathogen.markers", "Pathogen pattern", "The two markers of the first pathogen.",
                    {RANDOM: "Random, with the disguise above"}, ["Marker 1", "Marker 2"]),
        ],
    },
    {
        "id": "machine",
        "name": "Machines",
        "settings": [
            number("machine.threshold", "Threshold",
                   "Bits that must fit before a receptor says yes. Low is aggressive, high is cautious.",
                   0, 16, "of 16 bits", whole=True),
            choice("machine.rule", "Attack rule", "Which of the two receptors must say yes before a machine attacks.",
                   {"ONE": "Only receptor 1", "OR": "Either one (OR)", "AND": "Both (AND)"}),
            markers("machine.receptors", "Receptors",
                    "Varied gives every machine its own random receptors and throws away those that fit healthy cells.",
                    {COPY_PATHOGEN: "Already know the pathogen", VARIED: "Varied"}, ["Receptor 1", "Receptor 2"]),
            number("learning.self_margin", "Safety distance",
                   "Only for varied receptors: machines within this many bits of attacking the healthy pattern "
                   "are thrown away.",
                   0, 8, "bits", whole=True),
            number("machine.count", "Number of machines", "How many are released per infection.",
                   0, 5000, curve=2, whole=True),
            number("machine.release_tick", "Delay", "Ticks between an infection and the arrival of its machines.",
                   0, 500, "ticks", 2, whole=True),
        ],
    },
    {
        "id": "budget",
        "name": "Design budget",
        "note": "Speed, lifetime and accuracy share one budget. More of one means less of the others.",
        "settings": [
            share("machine.speed_share", "Speed", "Faster machines check more squares."),
            share("machine.lifetime_share", "Lifetime", "Machines that last longer do more, good and bad."),
            share("machine.accuracy_share", "Accuracy", "Accurate machines misread fewer bits."),
            pair("budget.speed", "What speed buys", "Steps per tick with none and with all of the budget.",
                 0, 30, "steps", 2),
            pair("budget.lifetime", "What lifetime buys", "Ticks at work with none and with all of the budget.",
                 0, 2000, "ticks", 2),
            pair("budget.misread", "What accuracy buys",
                 "Chance to misread each bit with none and with all of the budget.", 0, 0.5, "%", 2),
        ],
    },
    {
        "id": "alarm",
        "name": "Alarm signal",
        "note": "Cells that pathogens destroy release a signal. Machines smell it and come closer.",
        "switch": "alarm.enabled",
        "settings": [
            number("alarm.follow", "Following", "How many steps follow the signal. The others are random.", 0, 1, "%"),
            number("alarm.range", "Range", "How far the signal drifts before it gets weak.", 1, 30, "squares", 2),
            number("alarm.fade", "Fading", "Share of the signal that disappears per tick.", 0.001, 0.3, "%", 2),
            number("alarm.detection", "Weakest noticed signal",
                   "Machines ignore anything weaker. A destroyed cell releases 1 unit.", 0, 0.1, "units", 3),
        ],
    },
    {
        "id": "learning",
        "name": "Multiplying and memory",
        "note": "Machines that attack where the alarm is strong copy themselves, and some stay as memory.",
        "switch": "learning",  # not a setting of its own: off means multiply and remember are 0
        "needs": "alarm",
        "on": {"learning.multiply": 2.0, "learning.remember": 0.3, "learning.max_copies": 2000},
        "settings": [
            number("learning.multiply", "Copies per attack", "How many copies a machine makes after such an attack.",
                   0, 10, "copies"),
            number("learning.max_copies", "Room for copies", "How many copies fit into the world at once. Worn-out machines make room again.",
                   0, 20000, "copies", 2, whole=True),
            number("learning.danger", "Alarm needed", "How strong the signal must be to multiply or to wake up memory.",
                   0.0001, 1, "units", 4),
            number("learning.remember", "Memory",
                   "Share of the successful machines that stay and rest when their lifetime is over.", 0, 1, "%"),
            number("learning.travel", "Travelling",
                   "Chance per tick that a resting memory machine moves to a random place.", 0, 1, "%", 2),
        ],
    },
    {
        "id": "second",
        "name": "Second infection",
        "note": "A new patch appears later at a random place, and a new group of machines follows it.",
        "switch": "second_infection.enabled",
        "settings": [
            number("second_infection.tick", "Arrival", "When it comes. Must be before the end of the longest run.",
                   1, 5000, "ticks", 2, whole=True),
            markers("second_infection.markers", "Second pathogen", "Memory only helps if it looks like the first one.",
                    {FROM_FIRST: "Like the first one", NEW: "A new, unrelated one"}, ["Marker 1", "Marker 2"]),
            number("second_infection.change", "Difference",
                   "Only for “Like the first one”: chance for each marker bit to be different.", 0, 0.5, "%", 2),
        ],
    },
    {
        "id": "implant",
        "name": "Implant",
        "note": "A bare surface in the middle. Bacteria and body cells race to cover it.",
        "switch": "implant.enabled",
        "settings": [
            number("implant.radius", "Implant radius", "Must be below half of the world size.",
                   1, 127, "squares", whole=True),
            number("implant.bacteria", "Bacteria at the start", "Single bacteria scattered over the implant.",
                   0, 1000, curve=2, whole=True),
            number("implant.body_cells", "Body cells at the start", "Single healthy cells scattered over the implant.",
                   0, 1000, curve=2, whole=True),
            number("implant.cell_growth", "Growth of body cells",
                   "Chance per tick that a body cell grows into an empty neighbour square.", 0, 1, "%", 2),
            number("implant.invasion", "Pushing out body cells",
                   "How easily bacteria overrun a body cell, compared with taking an empty square.", 0, 1, "%"),
            number("implant.slime_neighbours", "Crowd needed for slime",
                   "Bacteria with this many others around them are covered by slime.", 0, 8, "of 8", whole=True),
            number("implant.shield", "Protection by slime", "Chance that the slime stops an attack.", 0, 1, "%"),
        ],
    },
    {
        "id": "scoring",
        "name": "Score",
        "note": "The score is 1 if the infection is cleared, minus a penalty for healthy cells killed by mistake.",
        "settings": [
            number("scoring.penalty", "Penalty for mistakes",
                   "How bad it is to kill healthy cells. This is a value judgement, not a fact.", 0, 20, "times", 2),
            number("scoring.worlds", "Worlds per test",
                   "How many worlds each setting is tested in. More worlds mean less luck, but take longer.",
                   10, 2000, "worlds", 2, whole=True),
        ],
    },
]
SETTINGS = {setting["key"]: setting for group in GROUPS for setting in group["settings"]}


def describe():
    """The panel as the page needs it, including which settings can change during a run."""
    live = {f"{section}.{name}" for section, names in LIVE.items() for name in names}
    # These don't change a run at all, so none has to restart.
    live |= {key for key in SETTINGS if key == "scoring.worlds" or key.startswith(OUTSIDE_RUNS)}
    groups = [
        group | {
            "settings": [setting | {"live": setting["key"] in live} for setting in group["settings"]],
            "switch_live": group.get("switch") in live or group["id"] == "learning",
        }
        for group in GROUPS
    ]
    shared = [key for key in SETTINGS if key in SHARED or key.startswith(SHARED_SECTIONS)]
    return {
        "groups": groups, "live": sorted(live), "shared": shared,
        "only_training": OUTSIDE_RUNS, "not_for_training": NOT_FOR_TRAINING,
    }


def in_plain_words(message):
    """Replaces names from the settings files with the ones in the panel."""
    def name(match):
        return f"“{SETTINGS[match[0]]['name']}”" if match[0] in SETTINGS else match[0]

    return re.sub(r"\w+\.\w+", name, message)


def _is_number(value, whole=False):
    return type(value) is int or (not whole and type(value) is float and math.isfinite(value))


def check(setting, value):
    """Raises an error unless the page could have produced this value."""
    kind, name = setting["kind"], f"“{setting['name']}”"
    if kind in ("choice", "markers"):
        own = (
            kind == "markers" and isinstance(value, list) and len(value) == 2
            and all(type(v) is int and 0 <= v <= 0xFFFF for v in value)
        )
        if not own and not (isinstance(value, str) and value in setting["options"] and value != OWN):
            raise ValueError(f"{name} must be one of the choices.")
        return
    values = value if kind == "pair" else [value]
    whole = kind == "seed" or setting.get("whole", False)
    if not isinstance(values, list) or len(values) != (2 if kind == "pair" else 1):
        raise ValueError(f"{name} needs two numbers.")
    low, high = setting["low"], setting["high"]
    if not all(_is_number(v, whole) and low <= v <= high for v in values):
        if setting.get("unit") == "%":
            low, high = f"{100 * low:g}%", f"{100 * high:g}%"
        raise ValueError(f"{name} must be a {'whole ' if whole else ''}number from {low} to {high}.")


def read(raw) -> Config:
    """Turns the settings sent by the page into a Config. Raises ValueError if they make no sense."""
    if not isinstance(raw, dict) or raw.keys() != {"seed", *SECTIONS}:
        raise ValueError("The settings are incomplete.")
    check(SETTINGS["seed"], raw["seed"])
    for section, kind in SECTIONS.items():
        values = raw[section]
        if not isinstance(values, dict) or values.keys() != {f.name for f in fields(kind)}:
            raise ValueError("The settings are incomplete.")
        for name, value in values.items():
            key = f"{section}.{name}"
            if key in SETTINGS:
                check(SETTINGS[key], value)
            elif type(value) is not bool:  # only the switches are not in SETTINGS
                raise ValueError(f"{key} must be on or off.")
    return config_from_dict(raw)
