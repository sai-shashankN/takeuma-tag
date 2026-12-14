"""Measure touchdown and vault motion in the stock CPU walker."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np

import step_event as event
import step_frozen_plant as fp
import step_multistep as ms

MID_S = .150
RISE_S = .300
HORIZON_S = 10.
SEEDS = range(8)
SIDE_NAMES = ("left", "right")


class VaultDiagnostics(ms.MultiStep):
    def __init__(self, ref, params, repaired, p):
        super().__init__(ref, params, repaired, p)
        self.catches = []
        self.tracking = []
        self.sample = mujoco.MjData(ref.m)
        self.knees = [int(ref.m.joint(f"{side}_knee").qposadr[0]) for side in SIDE_NAMES]
        self.gravity = abs(float(ref.m.opt.gravity[2]))

    def back_lean(self, data, side):
        axis = data.xmat[self.ref.pole[side]].reshape(3, 3)[:, 2]
        return float(np.degrees(np.arctan2(-axis[0], axis[2])))

    def knee_flexion(self, data, side):
        return float(-np.degrees(data.qpos[self.knees[side]]))

    def advance(self, d, com, v, tips, shoes, caps):
        count = len(self.steps)
        super().advance(d, com, v, tips, shoes, caps)
        if len(self.steps) == count:
            return

        t, side, tip_x, _ = self.steps[-1]
        support_x = float(tips[1 - side, 0])
        lean = self.back_lean(d, side)
        x_cp = float(com[0] + v[0] * np.sqrt(com[2] / self.gravity))
        for row in self.tracking:
            if row["next_catch_s"] is None:
                row["next_catch_s"] = t

        row = dict(catch=count + 1, touchdown_s=t, planted_side=SIDE_NAMES[side],
                   tip_x_m=tip_x, previous_support_tip_x_m=support_x, step_length_m=tip_x - support_x,
                   tip_ahead_of_com_m=tip_x - float(com[0]), tip_ahead_of_cp_m=tip_x - x_cp,
                   touchdown_back_lean_deg=lean, peak_back_lean_150ms_deg=lean,
                   vx_touchdown_mps=float(v[0]), vx_150ms_mps=None, dv_mps=None,
                   z_touchdown_m=float(com[2]), z_peak_observed_m=float(com[2]),
                   z_min_observed_m=float(com[2]), rise_300ms_m=None, net_z_change_300ms_m=None,
                   knee_flexion_touchdown_deg=self.knee_flexion(d, side),
                   knee_flexion_150ms_deg=None, next_catch_s=None, observed_s=0.)
        self.catches.append(row)
        self.tracking.append(row)

    def observe_substep(self, data, dt):
        if not self.tracking:
            return

        # Recompute positions for the integrated state without touching the
        # walker's live data, whose kinematics still belong to the prior substep.
        sample = self.sample
        sample.qpos[:] = data.qpos
        sample.qvel[:] = data.qvel
        mujoco.mj_kinematics(self.ref.m, sample)
        mujoco.mj_comPos(self.ref.m, sample)
        z = float(sample.subtree_com[self.ref.rider, 2])
        active = []
        for row in self.tracking:
            age = float(data.time - row["touchdown_s"])
            row["observed_s"] = age
            side = SIDE_NAMES.index(row["planted_side"])
            if age <= MID_S + 1e-9:
                row["peak_back_lean_150ms_deg"] = max(row["peak_back_lean_150ms_deg"],
                                                       self.back_lean(sample, side))
            if row["vx_150ms_mps"] is None and age >= MID_S - 1e-9:
                _, v = event.com_state(self.ref, sample)
                row["vx_150ms_mps"] = float(v[0])
                row["dv_mps"] = row["vx_touchdown_mps"] - float(v[0])
                row["knee_flexion_150ms_deg"] = self.knee_flexion(sample, side)
            row["z_peak_observed_m"] = max(row["z_peak_observed_m"], z)
            row["z_min_observed_m"] = min(row["z_min_observed_m"], z)
            if age >= RISE_S - 1e-9:
                row["rise_300ms_m"] = row["z_peak_observed_m"] - row["z_touchdown_m"]
                row["net_z_change_300ms_m"] = z - row["z_touchdown_m"]
            else:
                active.append(row)
        self.tracking = active


def load_worker():
    global inputs
    inputs = fp.load_inputs()
    if inputs[0].model_path.name != "takeuma_v4.2.xml":
        raise ValueError("The vault diagnostic requires takeuma_v4.2.xml")


def run_case(params, seed, replay):
    ref, frozen = inputs
    walker = None

    def build(*args):
        nonlocal walker
        walker = VaultDiagnostics(*args)
        return walker

    result, trace = ms.run(ref, frozen, seed, params, record=replay, controller=build)
    if len(walker.catches) != result["n_steps"]:
        raise RuntimeError(f"Missing touchdown samples for seed {seed}")
    result["catches"] = walker.catches
    return result, trace


def summarize(catches):
    def mean(values):
        return float(np.mean(values)) if values else None

    def values(key):
        return [row[key] for row in catches if row[key] is not None]

    braking = values("dv_mps")
    rise = values("rise_300ms_m")
    return dict(
        catches=len(catches), dv_samples=len(braking), rise_samples=len(rise),
        mean_step_length_m=mean(values("step_length_m")),
        mean_tip_ahead_of_cp_m=mean(values("tip_ahead_of_cp_m")),
        mean_dv_mps=mean(braking),
        braking_fraction=mean([dv > 0 for dv in braking]),
        mean_rise_m=mean(rise), mean_net_z_change_300ms_m=mean(values("net_z_change_300ms_m")),
        mean_touchdown_lean_deg=mean(values("touchdown_back_lean_deg")),
        mean_peak_lean_150ms_deg=mean([row["peak_back_lean_150ms_deg"] for row in catches
                                     if row["dv_mps"] is not None]),
        mean_knee_flexion_td_deg=mean(values("knee_flexion_touchdown_deg")),
        mean_knee_change_150ms_deg=mean([row["knee_flexion_150ms_deg"] - row["knee_flexion_touchdown_deg"]
                                        for row in catches if row["knee_flexion_150ms_deg"] is not None]),
        ahead_of_cp_fraction=mean([row["tip_ahead_of_cp_m"] > 0 for row in catches]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("best", nargs="+", type=Path, help="One or more best.json snapshots")
    parser.add_argument("--out", type=Path, default=Path("vault-diag"))
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--replays", action="store_true", help="Publish the best CPU replay for each walker")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    configs = [(path, json.loads(path.read_text())) for path in args.best]
    # Parent folder names keep direct best.json inputs from sharing output names.
    labels = [path.parent.name if path.stem == "best" else path.stem for path, _ in configs]
    if len(set(labels)) != len(labels):
        parser.error("best.json inputs must resolve to distinct output names")
    if args.replays:
        render_ref, _ = fp.load_inputs()
        event.OUT = args.out

    summaries = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                             initializer=load_worker) as pool:
        for label, (source, config) in zip(labels, configs):
            params = dict(config["params"], horizon_s=HORIZON_S)
            runs = [pool.submit(run_case, params, seed, args.replays) for seed in SEEDS]
            pairs = [run.result() for run in runs]
            rows = [row for row, _ in pairs]
            catches = [catch for row in rows for catch in row["catches"]]
            summary = dict(round=config.get("round"), seeds=len(rows),
                           mean_catches=float(np.mean([row["n_steps"] for row in rows])),
                           **summarize(catches),
                           repeat_catches=summarize([row for row in catches if row["catch"] > 1]))
            summaries[label] = summary
            event.write_json(args.out / f"{label}.json", dict(source=str(source), snapshot=config, params=params,
                                                               summary=summary, runs=rows))
            print(label, json.dumps(summary), flush=True)

            if args.replays:
                best, trace = max(pairs, key=lambda pair: (pair[0]["n_steps"], not pair[0]["fell"],
                                                           -pair[0]["peak_vx"]))
                ending = "before falling" if best["fell"] else "by the end of the run"
                caption = (f"The {label.replace('-', ' ')} settings make {best['n_steps']} catches "
                           f"in {best['end_s']:.2f} seconds {ending} on seed {best['seed']}.")
                event.publish(render_ref, label, trace, caption)

    event.write_json(args.out / "summary.json", summaries)


if __name__ == "__main__":
    main()
