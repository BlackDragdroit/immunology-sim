# Artificial immune system

**How cautious should an artificial defender be?**

If it attacks too easily, it destroys the tissue it should protect. If it is too careful, the
infection wins. This project simulates that trade-off: tiny machines patrol a piece of tissue,
read the markers of every cell they meet and decide whether to attack.

![Bacteria and body cells race to cover an implant while machines attack the bacteria](docs/watch.jpg)

Everything here is abstract. The pathogens are made-up bit patterns, and the project contains no
real organisms or molecules. It is a playground for ideas, not a medical model.

## Quick start

You need [Python](https://www.python.org/downloads/) 3.11 (the version this was built and tested with).

**Windows (PowerShell)**

```powershell
git clone https://github.com/BlackDragdroit/immunology-sim.git
cd immunology-sim
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe ui.py
```

**Linux and macOS** (should work, but only Windows has been tested)

```bash
git clone https://github.com/BlackDragdroit/immunology-sim.git
cd immunology-sim
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python ui.py
```

The page opens in your browser at `http://localhost:8420`. The first start takes longer, because the
simulation is compiled once. Everything runs on your own computer, and the page can only be reached
from there.

## What you can do

| View | What it is for |
|---|---|
| **Watch** | See an infection live. Click any cell or machine to see how its decision is made, bit by bit. |
| **Compare** | Run two settings side by side in the same world, then test both in 200 worlds to rule out luck. |
| **Experiment** | Try many values of one setting and see what it does to the score. |
| **Train** | Let machine designs evolve, then test them on pathogens they have never met. |

All 60 settings can be changed in the page, many of them while the simulation runs. There are three
scenarios to start with: a basic infection, mutating pathogens with memory, and an implant.

### Compare

Both worlds start the same. The machines in B need fewer matching bits before they attack. They clear
the infection too, but destroy most of the healthy tissue on the way.

![Two worlds side by side: the less cautious machines have destroyed most healthy cells](docs/compare.jpg)

### Experiment

Machines with random receptors, tested at nine thresholds and with all three attack rules. That is
5,400 simulated runs.

![Score for different thresholds, with one line per attack rule](docs/experiment.jpg)

## How it works

The world is a grid whose edges wrap around. Time passes in ticks.

- **Markers.** Every healthy cell and every pathogen carries two markers of 16 bits each. Healthy
  cells are all similar, but not identical. A pathogen copies some of its bits from healthy cells
  as a disguise.
- **Receptors.** Every machine has two receptors of 16 bits each. Receptor 1 reads marker 1 and
  receptor 2 reads marker 2. A receptor says yes if enough bits fit. That number is the **threshold**.
- **Attack rule.** `ONE` listens only to receptor 1, `OR` needs one yes and `AND` needs both.
- **Design budget.** Speed, lifetime and accuracy share one budget, so a machine cannot be good at
  everything.
- **Alarm signal.** Cells destroyed by pathogens release a signal that drifts and fades. Machines
  walk towards it. Cells killed by machines stay silent.
- **Mutation.** Pathogens can change when they copy themselves and may escape the machines this way.
- **Multiplying and memory.** Machines that attack near an alarm can make copies of themselves, and
  some stay behind as resting memory machines. Receptors never change during a run.
- **Implant.** Bacteria and body cells race to cover a bare surface. Crowded bacteria hide under slime.

**Score = 1 if the infection is cleared, minus penalty × share of healthy cells killed by machines.**
A machine that does nothing scores 0.

## What came out so far

These results hold for this model with its default settings, not for real immune systems. Margins and
all numbers are in [`results/`](results).

**1. If you know the enemy, be as cautious as possible.** Machines that are given the pathogen's
markers clear every infection at every threshold tested, so extra caution costs nothing. Needing both
receptors (`AND`) spares the most healthy cells. At threshold 14, `AND` kills 4% of them, `ONE` 28% and
`OR` 46%.

![Infections cleared, healthy cells killed and score for each rule and threshold](results/comparison.png)

**2. If you don't know the enemy, the best caution lies in the middle.** With random receptors and the
`AND` rule, the best threshold is 10 of 16 bits (score 0.94). At 8 the machines kill 20% of the healthy
cells, and at 12 they never clear both infections. The other rules have their best value in the middle
too, as the experiment picture above shows.

**3. Variety beats mutation.** When each marker bit has a 10% chance to flip in every copy, machines
that all know the original pathogen never clear the infection. Machines with random receptors still
clear 97%.

**4. Memory helps against the same enemy and its relatives.** The second infection is cleared after
58 ticks instead of 97. Against an unrelated pathogen there is no clear difference.

![Two infections in a row, mutation and caution with memory](results/memory.png)

**5. Evolved machines learn families, not enemies in general.** They score 0.97 on pathogens they
trained with and 0.94 on new members of the same families, but only 0.30 on completely new families.
A simple hand-made design that attacks everything that doesn't look healthy still scores 0.94 there.

![Learning curve and final test](results/training.png)

**6. The machines decide the race for the implant.** After 800 ticks, body cells cover 98% of it with
machines and 16% without.

![The race for the implant under different conditions](results/implant.png)

## Run the experiments without the page

Each script also accepts your own settings file, for example `python compare.py my_settings.toml`.
Use the Python from `.venv`, as above.

| Command | Question | Writes to `results/` |
|---|---|---|
| `python compare.py` | Which rule and threshold are best? | `comparison.png`, `comparison.csv` |
| `python train.py` | Can machines learn to recognise pathogens? | `training.png`, `training.csv`, `best_design.toml` |
| `python memory.py` | What do mutation and memory change? | `memory.png`, `memory.csv` |
| `python implant.py` | Who wins the race for the implant? | `implant.png`, `implant.csv` |

They overwrite the files that are already there. `results/without_alarm/` holds earlier results with
the alarm signal switched off.

## Settings and scenarios

The scenarios are the files in [`config/`](config), and every setting in them has a comment. Scenarios you
save in the page go to `config/own/`. You can also copy a settings file there yourself and reload the page.

The same seed with the same settings always gives exactly the same run.

## Project structure

```
immunosim/     the simulation: rules, scoring, evolution. No graphics.
  core.py        the fast rules of the world, compiled with Numba
config/        the three scenarios
ui.py          local web server for the page
panel.py       names, ranges and explanations of all settings
jobs.py        long tests and trainings in the background
web/           the page itself: plain JavaScript and WebGL, no build step
compare.py, train.py, memory.py, implant.py    experiments as scripts
tests/         automatic tests
```

To run the tests:

```powershell
.\.venv\Scripts\python.exe -m pytest
```
