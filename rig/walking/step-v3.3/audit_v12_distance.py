"""Replay the promotion checkpoint at nearby distances and measure reference changes."""

import argparse
import io
import json
import pickle
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from math import pi
from multiprocessing import get_context
from pathlib import Path
from zipfile import ZipFile

import mujoco
import numpy as np

from forward_step import write_json
from lift_v7_rules import VALIDATION_SEEDS, wilson_lcb
from step_v12 import StepTaskV12


def numpy_actor(path):
    """Read only the supported v12 CPU actor tensors from a trusted local checkpoint."""
    with ZipFile(path) as ck:
        kwargs = json.loads(ck.read("data"))["policy_kwargs"]
        weights_file = ck.read("policy.pth")
    with ZipFile(io.BytesIO(weights_file)) as archive:
        prefix = next(p.removesuffix("data.pkl") for p in archive.namelist() if p.endswith("data.pkl"))

        class Weights(pickle.Unpickler):
            def find_class(self, module, name):
                if (module, name) == ("collections", "OrderedDict"):
                    return OrderedDict
                if (module, name) == ("torch", "FloatStorage"):
                    return np.float32
                if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                    return self.tensor
                raise pickle.UnpicklingError(f"unsupported checkpoint tensor type {module}.{name}")

            @staticmethod
            def tensor(data, offset, shape, stride, *_):
                return np.lib.stride_tricks.as_strided(data[offset:], shape,
                    tuple(s * data.itemsize for s in stride), writeable=False)

            def persistent_load(self, value):
                tag, dtype, key, _, count = value
                if tag != "storage":
                    raise pickle.UnpicklingError("unsupported checkpoint storage")
                return np.frombuffer(archive.read(prefix + "data/" + key), dtype=dtype, count=count)

        weights = Weights(io.BytesIO(archive.read(prefix + "data.pkl"))).load()
    layers = ("mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net")
    w, b = weights[layers[0] + ".weight"], weights[layers[0] + ".bias"]
    width = kwargs["teacher_width"]
    original, added = w[:, :width].copy(), w[:, width:].copy()

    def predict(obs):
        x = np.tanh((original @ obs[:width] + b) + added @ obs[width:])
        for layer in layers[1:]:
            x = weights[layer + ".weight"] @ x + weights[layer + ".bias"]
            if layer != "action_net":
                x = np.tanh(x)
        return x.clip(-1., 1.)

    return predict


class AuditedTask(StepTaskV12):
    def adjust_reference(self, offset, q_ref, v_ref, u_ref):
        before = q_ref.copy(), v_ref.copy(), u_ref.copy()
        super().adjust_reference(offset, q_ref, v_ref, u_ref)
        self.reference_sample = before, (q_ref.copy(), v_ref.copy(), u_ref.copy())


_predict = None
_tasks = {}


def init(checkpoint, use_numpy):
    global _predict
    if use_numpy:
        _predict = numpy_actor(checkpoint)
    else:
        from step_policy import load_actor

        actor = load_actor(checkpoint)
        _predict = lambda obs: actor.predict(obs, deterministic=True)[0]


def get_task(continuous, measured):
    key = continuous, measured
    if key not in _tasks:
        task_type = AuditedTask if measured else StepTaskV12
        _tasks[key] = task_type(continuous=continuous)
    return _tasks[key]


def ref_delta(task, base, moved):
    q0, v0, u0 = base
    q1, v1, u1 = moved
    delta = np.empty(task.m.nv)
    mujoco.mj_differentiatePos(task.m, delta, 1., q0, q1)
    linear = [i for j in range(task.m.njnt) if task.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
              for i in range(task.m.jnt_dofadr[j], task.m.jnt_dofadr[j] + 3)]
    angular = np.ones(task.m.nv, dtype=bool)
    angular[linear] = False
    vel = v1 - v0
    # This is the LQR position target change, before palm-force feedforward, clipping and residuals.
    return {"position_mm": float(1000. * np.max(np.abs(delta[linear]))),
            "angle_deg": float((180. / pi) * np.max(np.abs(delta[angular]))),
            "target_velocity_m_s": float(np.max(np.abs(vel[linear]))),
            "target_velocity_rad_s": float(np.max(np.abs(vel[angular]))),
            "servo_target_rad": float(np.max(np.abs(u1 - u0)))}


def rollout(task, seed, distance, detailed=False):
    obs, _ = task.reset(np.random.default_rng(seed), {"distance_mm": distance})
    trace = []
    while True:
        action = _predict(obs)
        clock = task.clock()
        obs, _, done, trunc, info = task.step(action)
        if detailed:
            before, moved = task.reference_sample
            trace.append({"window_s": clock, "phase": info["step_phase"], "native_phase": task.phase,
                          "phase_observation": obs[-5:].tolist(), "remaining": float(obs[-6]),
                          "cap_N": info["right_cap_N"], "shoe_N": info["right_shoe_N"],
                          "tip_forward_mm": 1000. * info["forward_m"], "tip_clearance_mm": info["clearance_mm"],
                          "torso_deg": info["torso_actual_tilt_deg"], "pull_N": task.pull_force,
                          "fell": info["fell"], "reference": ref_delta(task, before, moved)})
        if done or trunc:
            return {"seed": seed, "distance_mm": distance, "success": info["step_success"],
                    "legacy_success": info["legacy_target_replanted"], "fell": info["fell"],
                    "last_window_s": clock, "last_phase": info["step_phase"],
                    "start_carry_s": task.start_carry, "landing_error_mm": (
                        None if info["step_landing_error_m"] is None else 1000. * info["step_landing_error_m"]),
                    "trace": trace}


def paired(job):
    seed, mode = job
    output = []
    if mode == "trace":
        for continuous in (False, True):
            distances = (0., .1, 1., 5.)
            for distance in distances:
                data = rollout(get_task(continuous, True), seed, distance, detailed=True)
                output.append({**data, "continuous": continuous})
    else:
        for continuous, distance in ((False, 0.), (False, 5.), (True, 1.)):
            data = rollout(get_task(continuous, False), seed, distance)
            output.append({**data, "continuous": continuous})
    return output


def summarize_traces(traces):
    result = []
    for row in traces:
        zero = next(case for case in traces if case["distance_mm"] == 0. and case["seed"] == row["seed"]
                    and case["continuous"] == row["continuous"])
        ticks = row["trace"]
        same_ticks = list(zip(zero["trace"], ticks))
        result.append({"seed": row["seed"], "distance_mm": row["distance_mm"], "continuous": row["continuous"],
                       "max_reference_delta": {key: max(tick["reference"][key] for tick in ticks)
                                               for key in ticks[0]["reference"]},
                       "max_pull_delta_N": max(abs(a["pull_N"] - b["pull_N"]) for a, b in same_ticks),
                       "max_phase_observation_delta": max(float(np.max(np.abs(
                           np.array(a["phase_observation"]) - b["phase_observation"]))) for a, b in same_ticks),
                       "max_clock_observation_delta": max(abs(a["remaining"] - b["remaining"]) for a, b in same_ticks),
                       "start_carry_s": row["start_carry_s"], "fell": row["fell"],
                       "last_window_s": row["last_window_s"], "last_phase": row["last_phase"]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--numpy", action="store_true", help="read the standard v12 CPU actor without Torch")
    parser.add_argument("--trace-only", action="store_true", help="skip the full 120-seed validation")
    parser.add_argument("--validation-count", type=int, default=len(VALIDATION_SEEDS))
    args = parser.parse_args()
    if args.workers < 1 or not 1 <= args.validation_count <= len(VALIDATION_SEEDS):
        parser.error("need positive workers and 1–120 validation cases")
    seeds = VALIDATION_SEEDS[:args.validation_count]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                             initializer=init, initargs=(args.checkpoint, args.numpy)) as pool:
        traces = [row for rows in pool.map(paired, [(s, "trace") for s in VALIDATION_SEEDS[:3]]) for row in rows]
        for seed in VALIDATION_SEEDS[:3]:
            legacy, continuous = [r["trace"] for r in traces if r["seed"] == seed and r["distance_mm"] == 0.]
            assert legacy == continuous, f"zero-distance replay changed at seed {seed}"
        summary = summarize_traces(traces)
        write_json(args.out, {"trace_summary": summary, "traces": traces})
        for row in summary:
            print({"trace": row}, flush=True)
        if not args.trace_only:
            data = [row for rows in pool.map(paired, [(s, "validation") for s in seeds], chunksize=3) for row in rows]
            groups = []
            for continuous, distance in ((False, 0.), (False, 5.), (True, 1.)):
                cases = [r for r in data if r["continuous"] == continuous and r["distance_mm"] == distance]
                full = sum(r["success"] for r in cases)
                row = {"continuous": continuous, "distance_mm": distance, "count": len(cases),
                       "successes": full, "falls": sum(r["fell"] for r in cases),
                       "wilson_lcb": wilson_lcb(full, len(cases))}
                groups.append(row)
                print({"validation": row}, flush=True)
            write_json(args.out, {"trace_summary": summary, "traces": traces,
                                  "validation": groups, "cases": data})


if __name__ == "__main__":
    main()
