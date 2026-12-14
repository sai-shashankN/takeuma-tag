"""Per-step variant of the v4.2 walker, with a constant-schedule identity check."""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np

import step_multistep as ms

K = 10
SCHEDULE_KEYS = ("margin", "swing_s", "body_lean", "land_pitch", "catch_gain", "v_ref")
BASE = ms.event.HERE / "step-part24-search" / "best.json"
OUT = ms.event.HERE / "oracle-identity"


def base_params():
    """Read the search winner and fix the horizon for the oracle."""
    return dict(json.loads(BASE.read_text())["params"], horizon_s=10.)


def constant_schedule(params):
    return np.tile([params[key] for key in SCHEDULE_KEYS], (K, 1))


class ScheduledMultiStep(ms.MultiStep):
    def __init__(self, ref, params, repaired, p, *, schedule):
        super().__init__(ref, params, repaired, p)
        self.schedule = schedule

    def init_catch(self, d, com, tips):
        # The touchdown used the outgoing row. Stance and the next swing use the new row.
        row = self.schedule[min(len(self.steps), K - 1)]
        self.p.update(zip(SCHEDULE_KEYS, map(float, row)))
        super().init_catch(d, com, tips)


def run(ref, frozen, seed, params, schedule, record=False):
    schedule = np.asarray(schedule, dtype=float)
    if schedule.shape != (K, len(SCHEDULE_KEYS)) or not np.isfinite(schedule).all():
        raise ValueError(f"expected a finite {K} x {len(SCHEDULE_KEYS)} schedule")
    # The first-step capture planner also takes margin through the base run's constructor.
    initial = dict(params)
    initial.update(zip(SCHEDULE_KEYS, map(float, schedule[0])))
    return ms.run(ref, frozen, seed, initial, record=record,
                  controller=partial(ScheduledMultiStep, schedule=schedule))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    params = base_params()
    schedule = constant_schedule(params)
    ref, frozen = ms.fp.load_inputs()
    if ms.event.STRAP_VERSION != "v4.2":
        raise ValueError("the schedule identity check requires the v4.2 model")
    runs = []
    for seed in range(4):
        base, _ = ms.run(ref, frozen, seed, params)
        result, trace = run(ref, frozen, seed, params, schedule, record=True)
        if (result["steps"], result["end_s"]) != (base["steps"], base["end_s"]):
            raise SystemExit(f"seed {seed}: constant schedule diverged from the base walker")
        print(f"seed {seed}: {result['n_steps']} catches, {result['end_s']:.3f} s, exact match")
        runs.append((result, trace))
    args.out.mkdir(parents=True, exist_ok=True)
    ms.event.OUT = args.out
    best, trace = max(runs, key=lambda item: (item[0]["n_steps"], item[0]["end_s"]))
    ms.event.publish(ref, "constant-best", trace,
                     f"The constant schedule matches the base walk with {best['n_steps']} catches "
                     f"and ends at {best['end_s']:.3f} seconds on start {best['seed']}.")


if __name__ == "__main__":
    main()
