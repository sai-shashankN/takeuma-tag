"""Score motor EMA choices on the same 120 v12 validation starts."""

import argparse
import hashlib
import json
import shutil
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from audit_v12_distance import numpy_actor
from forward_step import write_json
from lift_v7_rules import VALIDATION_SEEDS, wilson_lcb
from step_v12 import StepTaskV12


_actors = {}
_tasks = {}


def copy_checkpoints(run, destination):
    evals = sorted(run.glob("eval-*.json"))
    for path in reversed(evals):
        label = path.stem.removeprefix("eval-")
        latest = run / f"ppo-{label}.zip"
        try:
            evaluation = json.loads(path.read_bytes())
            latest_copy = destination / latest.name
            best_copy = destination / "best.zip"
            shutil.copyfile(latest, latest_copy)
            shutil.copyfile(run / "best.zip", best_copy)
            for copy in (latest_copy, best_copy):
                with ZipFile(copy) as archive:
                    archive.getinfo("policy.pth")
                    if archive.testzip() is not None:
                        raise ValueError("incomplete checkpoint")
            return {"latest": latest_copy, "best": best_copy}, evaluation
        except (OSError, ValueError, KeyError, RuntimeError, BadZipFile):
            continue  # A live run can still be writing its newest checkpoint or report.
    raise ValueError("no completed v12 evaluation and checkpoint pair found")


def init(paths, use_numpy):
    if use_numpy:
        _actors.update({key: numpy_actor(path) for key, path in paths.items()})
    else:
        from step_policy import load_actor

        for key, path in paths.items():
            model = load_actor(path)
            _actors[key] = lambda obs, model=model: model.predict(obs, deterministic=True)[0]


def rollout(job):
    key, alpha, distance, seed = job
    if alpha not in _tasks:
        _tasks[alpha] = StepTaskV12(residual_ema=alpha)
    task = _tasks[alpha]
    legs = [task.m.jnt_dofadr[j] for j in range(task.m.njnt)
            if any(word in (task.m.joint(j).name or "") for word in ("hip", "knee", "ankle"))]
    obs, _ = task.reset(np.random.default_rng(seed), {"distance_mm": distance})
    angular, leg, tilt, raw_change, motor_change = [], [], [], [], []
    prev_action = prev_motor = None
    while True:
        action = _actors[key](obs)
        obs, _, done, trunc, info = task.step(action)
        motor = task.previous[:-1].copy()
        w = float(np.linalg.norm(task.d.cvel[task.rig.body, :3]))
        angular.append(w)
        leg.append(float(np.sqrt(np.mean(task.d.qvel[legs] ** 2))))
        tilt.append(info["torso_actual_tilt_deg"])
        if prev_action is not None:
            raw_change.append(float(np.sqrt(np.mean((action - prev_action) ** 2))))
            motor_change.append(float(np.sqrt(np.mean((motor - prev_motor) ** 2))))
        prev_action, prev_motor = action.copy(), motor
        if done or trunc:
            break
    return dict(seed=seed, checkpoint=key, alpha=alpha, success=info["step_success"], fell=info["fell"],
                ticks=len(angular), torso_rms_rad_s=float(np.sqrt(np.mean(np.square(angular)))),
                torso_peak_rad_s=max(angular), leg_rms_rad_s=float(np.mean(leg)), tilt_mean_deg=float(np.mean(tilt)),
                tilt_peak_deg=max(tilt), raw_delta_rms=float(np.mean(raw_change or [0.])),
                applied_motor_delta_rms=float(np.mean(motor_change or [0.])))


MEANS = ("torso_rms_rad_s", "leg_rms_rad_s", "tilt_mean_deg", "raw_delta_rms", "applied_motor_delta_rms")
PEAKS = ("torso_peak_rad_s", "tilt_peak_deg")


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["checkpoint"], row["alpha"]].append(row)
    return [
        dict(checkpoint=key, alpha=alpha, count=len(group), successes=sum(r["success"] for r in group),
             falls=sum(r["fell"] for r in group), wilson_lcb=wilson_lcb(sum(r["success"] for r in group), len(group)),
             **{name: float(np.mean([r[name] for r in group])) for name in MEANS},
             **{name: max(r[name] for r in group) for name in PEAKS})
        for (key, alpha), group in groups.items()
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--distance", type=float, help="default is latest completed evaluation's next rung")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--alphas", type=float, nargs="+", default=(0., .5))
    parser.add_argument("--numpy", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or not all(0. <= a <= 1. for a in args.alphas):
        parser.error("positive worker count and EMA coefficients in [0, 1] required")
    if args.distance is not None and not 0. <= args.distance <= 60.:
        parser.error("distance must be in [0, 60] mm")
    with tempfile.TemporaryDirectory(prefix="takeuma-jitter-") as scratch:
        files, latest_eval = copy_checkpoints(args.run, Path(scratch))
        distance = latest_eval["next_distance_mm"] if args.distance is None else args.distance
        hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in files.items()}
        duplicate = hashes["best"] == hashes["latest"]
        paths = {"latest": files["latest"]} if duplicate else files
        print(f"Replay {files['latest'].name} and best.zip at {distance} mm, same checkpoint={duplicate}", flush=True)
        jobs = [(key, alpha, distance, seed) for key in paths for alpha in args.alphas for seed in VALIDATION_SEEDS]
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                                 initializer=init, initargs=(paths, args.numpy)) as pool:
            rows = list(pool.map(rollout, jobs, chunksize=3))
        if duplicate:
            rows.extend([{**row, "checkpoint": "best"} for row in rows])
        summary = summarize(rows)
        write_json(args.out, {"distance_mm": distance, "latest": files["latest"].name, "same_checkpoint": duplicate,
                              "sha256": hashes, "evaluator": "numpy" if args.numpy else "sb3",
                              "metrics": summary, "cases": rows})
        for row in summary:
            print(row, flush=True)


if __name__ == "__main__":
    main()
