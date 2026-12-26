"""Long jobs of the UI: they run in the background, report how far they are and can be stopped."""

import math
import multiprocessing
import threading
import time
import traceback

from immunosim.config import RULES
from immunosim.experiments import (
    against_unseen_pathogen, compare_two, effort, shared_bits, summary, sweep, sweep_effort,
    train_and_test, training_effort,
)
from immunosim.scoring import make_pool
from panel import in_plain_words


class Stopped(Exception):
    pass


class Job:
    """One job. The page only ever sees snapshots of it."""

    def __init__(self, number, kind, work, total, request):
        self.number, self.kind, self.request = number, kind, request
        self._work, self._total, self._done = work, total, 0
        self.state = "running"  # then "done", "stopped" or "failed"
        self.result = self.problem = None
        self.news = []  # results that are already known while the job is running
        self._started, self._ended = time.monotonic(), None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        pool = make_pool()
        self._pool = pool
        try:
            result = self._work(self)
            self._end("done", result=result)
        except ValueError as error:
            self._end("failed", problem=in_plain_words(str(error)).rstrip(".") + ".")
        except Exception:  # also ends up here when stop() took the worker processes away
            if self.state == "running":
                traceback.print_exc()
            self._end("failed", problem="It stopped with an error. See the terminal window of the simulation.")
        finally:
            pool.shutdown(cancel_futures=True)

    def _end(self, state, result=None, problem=None):
        if self.state == "running":
            self.result, self.problem, self._ended = result, problem, time.monotonic()
            self.state = state

    def map(self, function, configs, worlds):
        """Like the map of a pool. The experiments use the job as their pool, so it sees all progress."""
        for config, chunk, result in zip(configs, worlds, self._pool.map(function, configs, worlds)):
            if self.state != "running":
                raise Stopped
            self._done += effort(config, len(chunk))
            yield result

    def stop(self):
        self._end("stopped")
        # Without this, simulations that already started would first run to their end.
        while self._thread.is_alive():
            for process in multiprocessing.active_children():
                process.terminate()
            self._thread.join(0.1)

    def snapshot(self):
        return {
            "id": self.number, "kind": self.kind, "state": self.state, "request": self.request,
            "progress": 1 if self.state == "done" else min(self._done / self._total, 0.999),
            "seconds": (self._ended or time.monotonic()) - self._started,
            "news": list(self.news), "result": self.result, "problem": self.problem,
        }


class Jobs:
    """Runs one job at a time and remembers the last one of every kind."""

    def __init__(self):
        self._last = {}
        self._number = 0
        self._lock = threading.Lock()

    def start(self, kind, work, total, request):
        """Returns False if another job is still running."""
        with self._lock:
            if any(job.state == "running" for job in self._last.values()):
                return False
            self._number += 1
            self._last[kind] = Job(self._number, kind, work, total, request)
            return True

    def stop(self):
        with self._lock:
            for job in self._last.values():
                if job.state == "running":
                    job.stop()

    def snapshots(self):
        return {kind: job.snapshot() for kind, job in list(self._last.items())}


# The three kinds of jobs. Each returns (work, total effort) for Jobs.start.


def comparison(a, b):
    total = effort(a, a.scoring.worlds) + effort(b, a.scoring.worlds)
    return lambda job: compare_two(a, b, job), total


def experiment(config, key, values, all_rules):
    rules = RULES if all_rules else (config.machine.rule,)
    return lambda job: sweep(config, key, values, rules, job), sweep_effort(config, key, values, rules)


def steps(low, high, count, whole):
    """Evenly spread values. Whole numbers are not repeated, so there may be fewer."""
    values = [low + (high - low) * i / (count - 1) for i in range(count)]
    # Rounding removes endings like 0.30000000000000004.
    return list(dict.fromkeys(math.floor(v + 0.5) if whole else float(f"{v:.6g}") for v in values))


def _design(design):
    names = ("rule", "threshold", "receptors", "speed_share", "lifetime_share", "accuracy_share")
    return {name: getattr(design, name) for name in names}


def training(config, as_settings):
    def work(job):
        def tell(generation):
            job.news.append({
                "number": generation.number, "best": generation.best_score,
                "typical": generation.median_score, "design": _design(generation.best),
            })

        report = train_and_test(config, job, tell)
        return {
            "design": _design(report.best),
            "bits": [[name, *bits] for name, bits in shared_bits(report.best, report.sets).items()],
            "curve": [
                {"number": number, "known": [float(n) for n in known], "unseen": [float(n) for n in unseen]}
                for number, (known, unseen) in report.curve.items()
            ],
            "table": [
                {"name": name, "sets": [
                    {"name": set_name} | summary(result, config.scoring.penalty)
                    for set_name, result in by_set.items()
                ]}
                for name, by_set in report.table.items()
            ],
            "settings": as_settings(against_unseen_pathogen(config, report)),
        }

    return work, training_effort(config)
