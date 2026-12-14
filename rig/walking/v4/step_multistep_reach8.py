"""Test touchdown-start lean feedback and a bounded capture-point lift gate."""

import argparse
import json
from pathlib import Path

import numpy as np

import step_event as event
import step_frozen_plant as fp
import step_multistep as ms
from step_multistep_reach2 import panel_summary

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "step-part24-search" / "best.json"
OUT = HERE / "reach8"
SEEDS = range(8)
DEFAULT_LIMITER = dict(target_margin_m=.20, lift_margin_m=.12, lift_vx_mps=.05,
                       max_extra_stance_s=.30, pace_ceiling_mps=.60,
                       lean_gain_rad_per_m=1.4, lean_rate_deg_s=100.,
                       max_braking_lean_scale=.5)


class TouchdownLean(ms.MultiStep):
    def __init__(self, ref, params, repaired, p, limiter):
        super().__init__(ref, params, repaired, p)
        self.limiter = limiter
        self.gravity = abs(float(ref.m.opt.gravity[2]))
        self.lifts = []
        self.shortfalls = []
        self.height_shortfalls = []
        self.last_command = None
        self.first_lean = None
        self.first_eligible_lift_t = None
        self.stall = False

    def capture_point(self, com, vx):
        return float(com[0] + vx * np.sqrt(com[2] / self.gravity))

    def init_catch(self, d, com, tips):
        super().init_catch(d, com, tips)
        self.first_eligible_lift_t = None
        self.stall = False

    def advance(self, d, com, v, tips, shoes, caps):
        attempts, catches = self.attempts, len(self.steps)
        stance = 0 if self.stance is None else self.stance
        self.now = float(d.time)
        self.vx = float(v[0])
        super().advance(d, com, v, tips, shoes, caps)
        x_cp = self.capture_point(com, self.vx)
        if self.attempts > attempts:
            tip_x = float(tips[stance, 0])
            lift = dict(catch=catches + 1, t=float(d.time), stance_side=stance,
                        x_cp=x_cp, tip_x=tip_x, margin_m=x_cp - tip_x, vx=float(v[0]),
                        pitch_deg=float(event.pitch(d.xmat[self.ref.rider])),
                        lean_command_deg=self.last_command["lean_command_deg"],
                        stall=int(self.stall), first_eligible_lift_t=self.first_eligible_lift_t,
                        extra_stance_s=(self.now - self.first_eligible_lift_t
                                        if self.first_eligible_lift_t is not None else 0.),
                        before_lift=self.last_command)
            self.lifts.append(lift)
            if attempts == 0:
                self.first_lean = self.swing.copy()
        if len(self.steps) > catches:
            tip_x = self.steps[-1][2]
            # Use the previous rounds' capture-point metric for the gate.
            shortfall = float(1000. * (com[0] + v[0] / ms.OMEGA - tip_x))
            height_shortfall = 1000. * (x_cp - tip_x)
            self.shortfalls.append(shortfall)
            self.height_shortfalls.append(height_shortfall)
            self.lifts[-1].update(touchdown_t=float(d.time), shortfall_mm=shortfall,
                                  height_shortfall_mm=height_shortfall)

    def pickup_allowed(self, com, stance_tip):
        # In pickup this hook runs once the stock support and hand lead qualify.
        if self.limiter is None or self.phase != "ms_pickup":
            return super().pickup_allowed(com, stance_tip)
        if self.first_eligible_lift_t is None:
            self.first_eligible_lift_t = self.now
        settings = self.limiter
        margin = self.capture_point(com, self.vx) - stance_tip[0]
        ready = margin >= settings["lift_margin_m"] and self.vx > settings["lift_vx_mps"]
        expired = self.now - self.first_eligible_lift_t >= settings["max_extra_stance_s"] - 1e-9
        self.stall = bool(expired and not ready)
        return ready or self.stall

    def targets(self, t, com, v):
        share, pitch, pole_angles, com_target = super().targets(t, com, v)
        stock_pitch = pitch
        command = dict(t=t, phase=self.phase)
        if self.phase in ("ms_load", "ms_pickup"):
            tip_x = float(self.ref.rig.d.geom_xpos[self.ref.tip[self.stance], 0])
            x_cp = self.capture_point(com, v[0])
            margin = x_cp - tip_x
            command.update(tip_x=tip_x, x_cp=x_cp, margin_m=margin, vx=float(v[0]))
            if self.limiter is not None:
                settings = self.limiter
                error = settings["target_margin_m"] - margin
                pitch_scale = self.p["body_lean"] * np.deg2rad(self.lean) * (1. - .48 * self.split)
                target = np.clip(settings["lean_gain_rad_per_m"] * error,
                                 -settings["max_braking_lean_scale"] * pitch_scale, 1.5 * pitch_scale)
                previous = np.deg2rad(self.last_command["lean_command_deg"])
                pace_limited = v[0] > settings["pace_ceiling_mps"]
                if pace_limited:
                    target = min(target, previous)
                rate_step = np.deg2rad(settings["lean_rate_deg_s"]) * (t - self.last_command["t"])
                pitch = float(previous + np.clip(target - previous, -rate_step, rate_step))
                command.update(error_m=error, lean_target_deg=float(np.degrees(target)),
                               pace_limited=bool(pace_limited))
        self.last_command = dict(command, lean_command_deg=float(np.degrees(pitch)),
                                 stock_lean_deg=float(np.degrees(stock_pitch)))
        return share, pitch, pole_angles, com_target


def panel(ref, frozen, params, limiter):
    rows, replays = [], []
    for seed in SEEDS:
        def build(*args):
            nonlocal walker
            walker = TouchdownLean(*args, limiter=limiter)
            return walker

        walker = None
        row, replay = ms.run(ref, frozen, seed, params, record=True, controller=build)
        assert len(walker.shortfalls) == row["n_steps"]
        catch2 = walker.shortfalls[1] if row["n_steps"] >= 2 else None
        for lift in walker.lifts:
            lift["catch2_shortfall_mm"] = catch2
        overspeed = [max(0., tick["com_vx"] - .60) for tick in replay if tick["t"] > 1.]
        row.update(shortfall_mm=walker.shortfalls, height_shortfall_mm=walker.height_shortfalls,
                   lifts=walker.lifts, first_lean=walker.first_lean,
                   over_speed=float(np.mean(overspeed)) if overspeed else 0.)
        print(seed, row["n_steps"], row["shortfall_mm"][1:2], row["walk_vx_range"], flush=True)
        rows.append(row)
        replays.append(replay)
    return rows, replays


def summarize(rows, horizon):
    result = panel_summary(rows, horizon)
    for field, source in (("catch2_shortfall_mm", "shortfall_mm"),
                          ("catch2_height_shortfall_mm", "height_shortfall_mm")):
        measured = [r[source][1] for r in rows if r["n_steps"] >= 2]
        result[field] = float(np.median(measured)) if measured else None
    speeds = [r["walk_vx_range"] for r in rows if r["walk_vx_range"] is not None]
    repeat_lifts = [[lift for lift in r["lifts"] if lift["catch"] > 1] for r in rows]
    result.update(
        six_catch_seeds=sum(r["n_steps"] >= 6 for r in rows),
        speed_pass_seeds=[r["seed"] for r in rows if r["walk_vx_range"]
                          and .20 <= r["walk_vx_range"][0] <= r["walk_vx_range"][1] <= .60],
        walking_speed_range=[min(x[0] for x in speeds), max(x[1] for x in speeds)] if speeds else None,
        pre_catch2_tilt_seeds=[r["seed"] for r in rows if r["tilt_fail"] and r["n_steps"] < 2],
        lift_margin_pass_seeds=[r["seed"] for r, lifts in zip(rows, repeat_lifts)
                                if lifts and all(.12 <= lift["margin_m"] <= .30 for lift in lifts)],
        second_lift_margin_pass_seeds=[r["seed"] for r, lifts in zip(rows, repeat_lifts)
                                       if lifts and .12 <= lifts[0]["margin_m"] <= .30],
        stalls=sum(lift["stall"] for lifts in repeat_lifts for lift in lifts),
    )
    return result


def cpu_gate(ref, frozen, params, limiter):
    print("Stock walker", flush=True)
    baseline, _ = panel(ref, frozen, params, None)
    print("Touchdown lean and lift gate", flush=True)
    rows, replays = panel(ref, frozen, params, limiter)
    assert all(a["first_lean"] == b["first_lean"] and a["steps"][:1] == b["steps"][:1]
               for a, b in zip(baseline, rows))
    base = summarize(baseline, params["horizon_s"])
    trial = summarize(rows, params["horizon_s"])
    shortfall = trial["catch2_shortfall_mm"]
    gate = dict(mean_catches=trial["mean_catches"] >= 5.5,
                catch2_shortfall=shortfall is not None and shortfall < 50.,
                six_catch_seeds=trial["six_catch_seeds"] >= 3,
                walking_speed=len(trial["speed_pass_seeds"]) == len(rows),
                lift_margin=len(trial["lift_margin_pass_seeds"]) >= 6,
                no_pre_catch2_tilt=not trial["pre_catch2_tilt_seeds"])
    stop = dict(mean_catches=trial["mean_catches"] < 5.1,
                catch2_shortfall=shortfall is not None and shortfall > 118.)
    event.write_json(OUT / "summary.json", dict(baseline=base, trial=trial, gate=gate,
                                                passed=all(gate.values()), stop=stop))
    event.write_json(OUT / "per-lift.json", dict(baseline=baseline, trial=rows))
    event.OUT = OUT
    row, replay = max(zip(rows, replays), key=lambda item: (item[0]["n_steps"], item[0]["end_s"]))
    ending = "before falling" if row["fell"] else "before the run ends"
    event.publish(ref, "best", replay, f"Seed {row['seed']} makes {row['n_steps']} catches "
                  f"in {row['end_s']:.2f} seconds {ending} with the capture-point lift gate.")


def gpu_comparison(ref, frozen, params, limiter):
    import gpu_multistep as gpu
    from step_search_multistep import score
    from validate_multistep import compare, summarize as summarize_gpu

    if not gpu.torch.cuda.is_available() or not gpu.wp.is_cuda_available():
        raise SystemExit("A CUDA device is required for this comparison.")
    rows, _ = panel(ref, frozen, params, limiter)
    device = gpu.MultiStepRollout(len(rows))
    result = device.run(gpu.params_matrix([params] * len(rows)), list(SEEDS), record_phase=False)
    cases = []
    for i, row in enumerate(rows):
        row["score"] = score(row)
        cases.append(dict(seed=row["seed"], **compare(row, gpu.gpu_row(result, i, seed=row["seed"]))))
    summary = summarize_gpu(cases)
    event.write_json(OUT / "gpu-comparison.json", dict(summary=summary, cases=cases))
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=SOURCE)
    parser.add_argument("--gpu-parity", action="store_true",
                        help="Compare the CPU candidate with the current GPU walker")
    args = parser.parse_args()
    config = json.loads(args.params.read_text())
    params = config["params"]
    limiter = DEFAULT_LIMITER | config.get("touchdown_lean", {})
    OUT.mkdir(exist_ok=True)
    ref, frozen = fp.load_inputs()
    assert ref.model_path.name == "takeuma_v4.2.xml"
    if args.gpu_parity:
        gpu_comparison(ref, frozen, params, limiter)
    else:
        snapshot = dict(config, touchdown_lean=limiter)
        event.write_json(OUT / "params.json", snapshot)
        cpu_gate(ref, frozen, params, limiter)


if __name__ == "__main__":
    main()
