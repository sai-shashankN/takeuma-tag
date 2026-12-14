"""Test swing-leg drive and a measured reach gate on the production walker."""

import argparse
import json
from pathlib import Path

import numpy as np

from step_multistep_reach4 import (
    BASELINE, GOVERNOR, RollAudit, event, fp, ms, publish, record_floor_contacts, summarize,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "step-part35"
DEFAULTS = dict(
    torque_scales=[1.5, 1.25, 1.0], cap_scale=1.25, touchdown_tolerance_m=.010,
    minimum_travel_ratio=.80, low_saturation=.20, roll_governor_enabled=False,
)
DRIVE_PHASES = ("swing", "plant", "ms_swing", "ms_plant")


class SwingAuthority(RollAudit):
    def __init__(self, ref, params, repaired, p):
        super().__init__(ref, params, repaired, p)
        self.authority = self.p.get("swing_authority")
        self.contact_ready = False
        self.saw_floor_crossing = False
        self.cap_expired = False
        self.authority_stop = None
        self.drive_masks = tuple(
            np.isin(self.act_names, [f"{side}_{joint}" for joint in ("hip_pitch", "knee", "ankle_pitch")])
            for side in ("left", "right")
        )

    def limited(self):
        return self.authority and self.active and self.active["catch"] <= len(self.authority["torque_scales"])

    def nominal_budget(self, catch):
        if catch == 1:
            return self.arm_lead + .20 + max(self.descent_s, self.p["soft_s"])
        return self.p["swing_s"] + self.p["descent_s"] + self.p["reach_descent_s"]

    def advance(self, d, com, v, tips, shoes, caps):
        cycle = self.active
        t = float(d.time)
        self.contact_ready = False
        self.cap_expired = False
        if self.limited():
            side = cycle["side"]
            clearance = float(tips[side, 2] - self.ref.r - self.floor_z)
            self.saw_floor_crossing |= self.swing_ticks[-1]["clearance_m"] > 0. >= clearance
            self.cap_expired = t - cycle["lift_t"] >= cycle["time_cap_s"] - 1e-9
            self.contact_ready = (self.cap_expired
                                  or tips[side, 0] >= cycle["fixed_target_x"] - self.authority["touchdown_tolerance_m"])
            # The usual zero crossing may have happened before the x gate. A
            # cap still carrying load at the floor can now qualify as a contact.
            if self.contact_ready and self.saw_floor_crossing and clearance <= 0. and caps[side] > 0.:
                if self.stance is None:
                    self.last_clearance = 1e-9
                else:
                    self.prev_clear = 1e-9

        super().advance(d, com, v, tips, shoes, caps)

        if self.active is not None and self.active is not cycle:
            new = self.active
            row = self.swing_ticks[-1]
            nominal = self.nominal_budget(new["catch"])
            cap = self.authority["cap_scale"] * nominal if self.limited() else None
            new.update(
                side=row["side"], nominal_time_s=nominal, time_cap_s=cap,
                commanded_target_x=row["step_target"], body_vx_lift=row["body_vx"],
                roll_lift_deg=row["roll_deg"], saturation_samples=0, saturated_samples=0,
                drive_ticks=0, saturated_ticks=0, max_backward_lean_deg=0.,
            )
            self.saw_floor_crossing = False

        if cycle is None:
            return
        if cycle["accepted"]:
            cycle["end_reason"] = ("time_cap_contact" if self.cap_expired else "target_contact") if cycle["time_cap_s"] else "stock_contact"
            if self.authority and cycle["time_cap_s"] and self.low_authority(cycle):
                self.authority_stop = "low_travel_low_saturation"
        elif self.cap_expired:
            cycle["end_reason"] = "time_cap_without_contact"
            self.authority_stop = cycle["end_reason"]
        if self.authority_stop:
            self.failure = self.authority_stop

    def touchdown_detected(self, d, tips, caps):
        if self.limited() and not self.contact_ready:
            return False
        return super().touchdown_detected(d, tips, caps)

    def contact_allowed(self, swing_frac):
        return (not self.limited() or self.contact_ready) and super().contact_allowed(swing_frac)

    def targets(self, t, com, v):
        if self.authority and self.authority["roll_governor_enabled"]:
            return super().targets(t, com, v)
        # Reuse the production vertical reference and timing with the fixed
        # horizontal target. Bypass the stance-pitch and CoM feedback.
        targets = ms.MultiStep.targets(self, t, com, v)
        if not self.authority or self.active is None:
            return targets
        target = self.active["fixed_target_x"]
        if self.phase == "swing":
            blend = event.c2_move(np.clip((t - self.enter) / .20, 0., 1.))
            self.cap_targets[1, 0] = self.first_origin + blend * (target - self.first_origin)
        elif self.phase == "plant":
            self.cap_targets[1, 0] = target
        elif self.phase == "ms_swing":
            blend = event.c2_move(np.clip((t - self.ms_enter) / self.p["swing_s"], 0., 1.))
            side = 1 - self.stance
            self.cap_targets[side, 0] = self.swing_start[0] + blend * (target - self.swing_start[0])
        elif self.phase == "ms_plant":
            blend = event.c2_move(np.clip((t - self.ms_enter) / self.p["descent_s"], 0., 1.))
            self.cap_targets[1 - self.stance, 0] = (
                self.descent_from[0] + blend * (target - self.descent_from[0])
            )
        return targets

    def add_task_torque(self, d, requested):
        super().add_task_torque(d, requested)
        if self.active is None or self.phase not in DRIVE_PHASES:
            return
        cycle = self.active
        mask = self.drive_masks[cycle["side"]]
        if self.limited():
            requested[mask] *= self.authority["torque_scales"][cycle["catch"] - 1]
        saturated = np.abs(requested[mask]) >= self.ref.flim[mask] - 1e-9
        cycle["saturation_samples"] += int(saturated.size)
        cycle["saturated_samples"] += int(np.count_nonzero(saturated))
        cycle["drive_ticks"] += 1
        cycle["saturated_ticks"] += int(np.any(saturated))

    def observe_substep(self, data, dt):
        if self.active is None:
            return
        for side, tip in enumerate(self.ref.tip):
            if data.geom_xpos[tip, 2] < .03:
                axis = data.xmat[self.ref.pole[side]].reshape(3, 3)[:, 2]
                backward = float(np.degrees(np.arctan2(-axis[0], axis[2])))
                self.active["max_backward_lean_deg"] = max(self.active["max_backward_lean_deg"], backward)

    @staticmethod
    def travel(cycle):
        commanded = cycle["commanded_target_x"] - cycle["lift_tip_x"]
        achieved = cycle["last_tip_x"] - cycle["lift_tip_x"]
        saturation = (cycle["saturated_samples"] / cycle["saturation_samples"]
                      if cycle["saturation_samples"] else None)
        return commanded, achieved, saturation

    def low_authority(self, cycle):
        commanded, achieved, saturation = self.travel(cycle)
        return (commanded > 0. and achieved / commanded < self.authority["minimum_travel_ratio"]
                and saturation is not None and saturation < self.authority["low_saturation"])


def finalize_cycles(walker, result):
    last_ticks = {tick["catch"]: tick for tick in walker.swing_ticks}
    for cycle in walker.cycles:
        last = last_ticks[cycle["catch"]]
        commanded, achieved, saturation = walker.travel(cycle)
        if "end_reason" not in cycle:
            if result["tilt_fail"]:
                cycle["end_reason"] = "backward_lean_trip"
            elif result["fell"]:
                cycle["end_reason"] = "body_trip"
            elif walker.speed_stop:
                cycle["end_reason"] = "walking_speed_floor"
            else:
                cycle["end_reason"] = "run_ended"
        cycle.update(
            commanded_mm=1000. * commanded, achieved_mm=1000. * achieved,
            max_advance_mm=1000. * (cycle["max_tip_x"] - cycle["lift_tip_x"]),
            achieved_over_commanded=achieved / commanded if commanded > 0. else None,
            t_swing_used_s=(cycle["last_t"] if cycle["accepted"] else result["end_s"]) - cycle["lift_t"],
            swing_actuator_saturation=saturation,
            swing_ticks_with_saturation=(cycle["saturated_ticks"] / cycle["drive_ticks"]
                                         if cycle["drive_ticks"] else None),
            body_vx_touchdown=last["body_vx"] if cycle["accepted"] else None,
            body_vx_last=last["body_vx"], walking_speed=last["walking_speed"],
            roll_end_deg=last["roll_deg"],
            tip_minus_step_target_mm=1000. * (cycle["last_tip_x"] - cycle["commanded_target_x"]),
            low_travel_low_saturation=bool(walker.authority and cycle["time_cap_s"] and walker.low_authority(cycle)),
        )


def panel(ref, frozen, params):
    rows, replays = [], []
    for seed in range(8):
        def build(*args):
            nonlocal walker
            walker = SwingAuthority(*args)
            return walker

        walker = None
        row, replay = ms.run(ref, frozen, seed, params, record=True, controller=build)
        finalize_cycles(walker, row)
        landings = [tick for tick in walker.events if tick["event"] == "touchdown"]
        assert len(landings) == row["n_steps"]
        speeds = [max(0., tick["com_vx"] - .60) for tick in replay if tick["t"] > 1.]
        row.update(
            shortfall_mm=[1000. * (e["cp_x"] - e["tip_x"]) for e in landings],
            events=walker.events, cycles=walker.cycles, swing_ticks=walker.swing_ticks,
            first_lean=walker.swing, speed_stop=walker.speed_stop, authority_stop=walker.authority_stop,
            min_walking_speed=walker.min_walking_speed, over_speed=float(np.mean(speeds)) if speeds else 0.,
        )
        record_floor_contacts(row)
        rows.append(row)
        replays.append(replay)
        print(seed, row["n_steps"], round(row["end_s"], 3), row["speed_stop"], row["authority_stop"],
              [(s["catch"], s["end_reason"], round(s["achieved_mm"], 1)) for s in row["cycles"]], flush=True)
    return rows, replays


def compare_pair(ref, frozen, params, settings, governor):
    baseline, base_replay = panel(ref, frozen, params)
    trial, trial_replay = panel(ref, frozen, dict(params, swing_authority=settings, roll_governor=governor))
    assert all(a["first_lean"] == b["first_lean"] for a, b in zip(baseline, trial))
    base = summarize(baseline, params["horizon_s"], governor["walking_floor"])
    result = summarize(trial, params["horizon_s"], governor["walking_floor"])
    second = next((r for r in result["shortfall_per_catch"] if r["catch"] == 2), None)
    new_tilts = sorted(set(result["pre_catch2_tilt_seeds"]) - set(base["pre_catch2_tilt_seeds"]))
    gate = dict(
        catch2_shortfall=second is not None and second["median_mm"] < 50.,
        mean_catches=result["mean_catches"] > 3.25,
        four_catch_seeds=result["reached"]["4"] >= 2,
        no_pre_catch2_tilt=not result["pre_catch2_tilt_seeds"],
        walking_speed=len(result["speed_floor_seeds"]) == len(trial),
    )
    for label, data in (
        ("baseline", baseline), ("swing-authority", trial),
        ("summary", dict(baseline=base, trial=result, gate=gate, passed=all(gate.values()),
                         new_pre_catch2_tilt_seeds=new_tilts,
                         low_authority_seeds=[r["seed"] for r in trial
                                              if any(c["low_travel_low_saturation"] for c in r["cycles"])],
                         no_walk_seeds=[r["seed"] for r in trial if r["min_walking_speed"] is None])),
    ):
        event.write_json(OUT / f"{label}.json", data)
    event.OUT = OUT
    publish(ref, "baseline-best", baseline, base_replay, "Original walker")
    chosen, replay = max(zip(trial, trial_replay), key=lambda item: (item[0]["n_steps"], item[0]["end_s"]))
    caption = (f"The stronger swing makes {chosen['n_steps']} catches in {chosen['end_s']:.2f} seconds "
               f"{'before falling' if chosen['fell'] else 'before the swing test stops'}.")
    event.publish(ref, "best", replay, caption)


def gpu_comparison(ref, frozen, params, settings, governor):
    import gpu_multistep as gpu
    from step_search_multistep import score
    from validate_multistep import compare, summarize as summarize_gpu

    if not gpu.torch.cuda.is_available() or not gpu.wp.is_cuda_available():
        raise SystemExit("A CUDA device is required for this comparison.")
    rows, _ = panel(ref, frozen, dict(params, swing_authority=settings, roll_governor=governor))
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
    settings = config.get("swing_authority", DEFAULTS)
    governor = config.get("roll_governor", GOVERNOR)
    OUT.mkdir(exist_ok=True)
    ref, frozen = fp.load_inputs()
    assert ref.model_path.name == "takeuma_v4.2.xml"
    if args.gpu_parity:
        gpu_comparison(ref, frozen, params, settings, governor)
    else:
        event.write_json(OUT / "params.json", dict(params=params, swing_authority=settings, roll_governor=governor))
        compare_pair(ref, frozen, params, settings, governor)


if __name__ == "__main__":
    main()
