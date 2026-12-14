"""Test a fixed swing target and a stance roll governor against the production walker."""

import argparse
import json
from pathlib import Path

import numpy as np

from step_multistep_reach2 import SwingAudit, event, fp, ms, panel_summary

HERE = Path(__file__).resolve().parent
OUT = HERE / "step-part34"
BASELINE = HERE / "step-part32" / "input.json"
GOVERNOR = dict(first_tip_vx=.35, walking_floor=.20, response_s=.14)


class RollAudit(SwingAudit):
    def __init__(self, ref, params, repaired, p):
        super().__init__(ref, params, repaired, p)
        self.governor = self.p.get("roll_governor")
        self.previous_tip_vx = GOVERNOR["first_tip_vx"]
        if self.governor:
            self.previous_tip_vx = self.governor["first_tip_vx"]
        self.events = []
        self.cycles = []
        self.active = None
        self.min_walking_speed = None
        self.speed_stop = None

    def advance(self, d, com, v, tips, shoes, caps):
        count = len(self.swing_ticks)
        super().advance(d, com, v, tips, shoes, caps)
        if count < len(self.swing_ticks):
            row = self.swing_ticks[-1]
            tip = row["tip_x"]
            if self.active is None:
                first = row["attempt"] == 1
                swing_s = .20 if first else self.p["swing_s"]
                lower = row["stance_x"] + self.p["min_step"]
                upper = row["stance_x"] + self.p["max_step"]
                if first:
                    lower = max(lower, self.first_origin + .10)
                    upper = min(upper, self.first_origin + .18)
                reach_x = tip + self.previous_tip_vx * swing_s
                target = float(np.clip(min(row["capture_x"], reach_x), lower, upper))
                self.active = dict(
                    catch=row["catch"], lift_t=row["t"], lift_tip_x=tip,
                    max_tip_x=tip, last_tip_x=tip, last_t=row["t"],
                    v_tip_achieved=self.previous_tip_vx, t_swing=swing_s,
                    reach_at_lift_x=reach_x, fixed_target_x=target, accepted=False,
                )
                self.cycles.append(self.active)

            cycle = self.active
            first_tick = row["t"] == cycle["lift_t"]
            target = cycle["fixed_target_x"] if self.governor else row["goal_x"]
            vx_limit = float(ms.OMEGA * (target - com[0]))
            support = tips[1 - row["side"]]
            roll_deg = float(np.degrees(np.arctan2(com[0] - support[0], com[2] - support[2])))
            row.update(
                cp_x=row["capture_x"], reachable_x=cycle["reach_at_lift_x"], step_target=target,
                body_vx=row["com_vx"], roll_deg=roll_deg, tip_minus_step_target=tip - target,
                walking_speed=row["com_vx"], vx_limit=vx_limit,
            )
            cycle.update(max_tip_x=max(cycle["max_tip_x"], tip), last_tip_x=tip, last_t=row["t"])
            if first_tick or row["accepted"]:
                self.events.append(dict(event="lift" if first_tick else "touchdown", **row))
            if row["accepted"]:
                cycle["accepted"] = True
                self.previous_tip_vx = max(0., (tip - cycle["lift_tip_x"]) / (row["t"] - cycle["lift_t"]))
                self.active = None

        if self.steps:
            vx = float(v[0])
            if self.min_walking_speed is None or vx < self.min_walking_speed:
                self.min_walking_speed = vx
            if self.governor and vx < self.governor["walking_floor"]:
                self.speed_stop = dict(t=float(d.time), speed_mps=vx, catches=len(self.steps), phase=self.phase)
                self.failure = "walking speed below floor"

    def targets(self, t, com, v):
        share, pitch, angles, com_target = super().targets(t, com, v)
        if not self.governor or self.active is None:
            return share, pitch, angles, com_target

        target = self.active["fixed_target_x"]
        if self.phase == "swing":
            f = event.c2_move(np.clip((t - self.enter) / .20, 0., 1.))
            self.cap_targets[1, 0] = self.first_origin + f * (target - self.first_origin)
        elif self.phase == "plant":
            self.cap_targets[1, 0] = target
        elif self.phase == "ms_swing":
            f = event.c2_move(np.clip((t - self.ms_enter) / self.p["swing_s"], 0., 1.))
            side = 1 - self.stance
            self.cap_targets[side, 0] = self.swing_start[0] + f * (target - self.swing_start[0])
        elif self.phase == "ms_plant":
            f = event.c2_move(np.clip((t - self.ms_enter) / self.p["descent_s"], 0., 1.))
            self.cap_targets[1 - self.stance, 0] = self.descent_from[0] + f * (target - self.descent_from[0])

        vx = float(v[0])
        vx_limit = float(ms.OMEGA * (target - com[0]))
        if vx > vx_limit:
            # Keep the stock stance load and pole targets. Soften forward pitch
            # and use the stock 30 mm CoM correction budget to take out speed.
            if vx > 0.:
                pitch *= float(np.clip(vx_limit / vx, 0., 1.))
            correction = max(-.030, self.governor["response_s"] * (vx_limit - vx))
            com_target[0] = min(com_target[0], com[0] + correction)
        return share, pitch, angles, com_target


def run_panel(ref, frozen, params):
    rows, replays = [], []
    for seed in range(8):
        def build(*args):
            nonlocal walker
            walker = RollAudit(*args)
            return walker

        walker = None
        row, replay = ms.run(ref, frozen, seed, params, record=True, controller=build)
        landings = [tick for tick in walker.events if tick["event"] == "touchdown"]
        assert len(landings) == row["n_steps"]
        for cycle in walker.cycles:
            cycle["max_advance_mm"] = 1000. * (cycle["max_tip_x"] - cycle["lift_tip_x"])
            cycle["net_advance_mm"] = 1000. * (cycle["last_tip_x"] - cycle["lift_tip_x"])
        row.update(shortfall_mm=[1000. * (tick["cp_x"] - tick["tip_x"]) for tick in landings],
                   events=walker.events, cycles=walker.cycles, swing_ticks=walker.swing_ticks,
                   first_lean=walker.swing, speed_stop=walker.speed_stop,
                   min_walking_speed=walker.min_walking_speed)
        record_floor_contacts(row)
        speeds = [max(0., tick["com_vx"] - .60) for tick in replay if tick["t"] > 1.]
        row["over_speed"] = float(np.mean(speeds)) if speeds else 0.
        rows.append(row)
        replays.append(replay)
        print(seed, row["n_steps"], round(row["end_s"], 3), row["speed_stop"], "tilt", row["tilt_fail"], flush=True)
    return rows, replays


def record_floor_contacts(row):
    cycles = {c["catch"]: c for c in row["cycles"]}
    logged = {(e["t"], e["side"], e["event"]) for e in row["events"]}
    crossings = {(e["t"], e["side"]) for e in row["reach_events"] if e["crossing"]}
    for tick in row["swing_ticks"]:
        if (tick["t"], tick["side"]) in crossings and (tick["t"], tick["side"], "touchdown") not in logged:
            row["events"].append(dict(event="floor_contact", **tick))
    for tick in row["events"]:
        cycle = cycles[tick["catch"]]
        tick["reach_at_lift_x"] = cycle["reach_at_lift_x"]
        tick["reachable_x"] = tick["tip_x"] + cycle["v_tip_achieved"] * cycle["t_swing"]
        tick["v_tip_achieved"] = cycle["v_tip_achieved"]
    row["events"].sort(key=lambda tick: tick["t"])


def summarize(rows, horizon, walking_floor):
    data = panel_summary(rows, horizon)
    data["pre_catch2_tilt_seeds"] = [r["seed"] for r in rows if r["tilt_fail"] and r["n_steps"] < 2]
    data["tilt_seeds"] = [r["seed"] for r in rows if r["tilt_fail"]]
    data["speed_floor_seeds"] = [r["seed"] for r in rows
                                if r["min_walking_speed"] is not None and r["min_walking_speed"] >= walking_floor]
    data["minimum_walking_speed"] = min((r["min_walking_speed"] for r in rows
                                        if r["min_walking_speed"] is not None), default=None)
    data["capability_by_catch"] = {}
    for catch in sorted({c["catch"] for r in rows for c in r["cycles"]}):
        cycles = [c for r in rows for c in r["cycles"] if c["catch"] == catch]
        completed = [c for c in cycles if c["accepted"]]
        data["capability_by_catch"][str(catch)] = dict(
            launched=len(cycles), completed=len(completed),
            max_observed_mm=max(c["max_advance_mm"] for c in cycles),
            max_completed_mm=max((c["max_advance_mm"] for c in completed), default=None),
        )
    return data


def publish(ref, label, rows, replays, description):
    row, replay = max(zip(rows, replays), key=lambda pair: (pair[0]["n_steps"], pair[0]["end_s"]))
    ending = ("before falling" if row["fell"] else
              "before dropping below walking pace" if row["speed_stop"] else "before the end of the run")
    caption = (f"{description} records {row['n_steps']} catches in "
               f"{row['end_s']:.2f} seconds {ending}.")
    event.publish(ref, label, replay, caption)


def compare_pair(ref, frozen, params, governor):
    baseline, baseline_replay = run_panel(ref, frozen, params)
    trial, trial_replay = run_panel(ref, frozen, dict(params, roll_governor=governor))
    assert all(a["first_lean"] == b["first_lean"] for a, b in zip(baseline, trial))
    base = summarize(baseline, params["horizon_s"], governor["walking_floor"])
    result = summarize(trial, params["horizon_s"], governor["walking_floor"])
    second = next((r for r in result["shortfall_per_catch"] if r["catch"] == 2), None)
    new_tilts = sorted(set(result["pre_catch2_tilt_seeds"]) - set(base["pre_catch2_tilt_seeds"]))
    gate = dict(
        catch2_shortfall=second is not None and second["median_mm"] < 50.,
        mean_catches=result["mean_catches"] > 3.25,
        four_catch_seeds=result["reached"]["4"] >= 2,
        no_new_pre_catch2_tilt=not new_tilts,
        walking_speed=len(result["speed_floor_seeds"]) == len(trial),
    )
    for label, data in (
        ("baseline", baseline), ("roll-governor", trial),
        ("summary", dict(baseline=base, trial=result, gate=gate, passed=all(gate.values()),
                         new_pre_catch2_tilt_seeds=new_tilts)),
    ):
        event.write_json(OUT / f"{label}.json", data)
    event.OUT = OUT
    publish(ref, "baseline-best", baseline, baseline_replay, "Original walker")
    publish(ref, "best", trial, trial_replay, "Walker with a forward roll governor")


def gpu_comparison(ref, frozen, params, governor):
    import gpu_multistep as gpu
    from step_search_multistep import score
    from validate_multistep import compare, summarize as summarize_gpu

    if not gpu.torch.cuda.is_available() or not gpu.wp.is_cuda_available():
        raise SystemExit("A CUDA device is required for this comparison.")
    rows, _ = run_panel(ref, frozen, dict(params, roll_governor=governor))
    device = gpu.MultiStepRollout(len(rows))
    result = device.run(gpu.params_matrix([params] * len(rows)), list(range(len(rows))), record_phase=False)
    cases = []
    for i, row in enumerate(rows):
        row["score"] = score(row)
        cases.append(compare(row, gpu.gpu_row(result, i, seed=i)))
    summary = summarize_gpu(cases)
    event.write_json(OUT / "gpu-comparison.json", dict(summary=summary, cases=cases))
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=BASELINE)
    parser.add_argument("--gpu-parity", action="store_true", help="Compare the CPU candidate with the current GPU walker")
    args = parser.parse_args()
    config = json.loads(args.params.read_text())
    params = config["params"]
    governor = config.get("roll_governor", GOVERNOR)
    OUT.mkdir(exist_ok=True)
    ref, frozen = fp.load_inputs()
    assert ref.model_path.name == "takeuma_v4.2.xml"
    if args.gpu_parity:
        gpu_comparison(ref, frozen, params, governor)
    else:
        event.write_json(OUT / "params.json", dict(params=params, roll_governor=governor))
        compare_pair(ref, frozen, params, governor)


if __name__ == "__main__":
    main()
