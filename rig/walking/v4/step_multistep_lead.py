"""Swing with the pole top carried forward: drive the swing pole toward a world-frame forward pitch
(hand moves with the tip) instead of only the tip. A/B against the clearance-hold walker (bodytrack4, 220 ms)."""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent / "vault-reach"))
import step_event as event
import step_multistep as ms
import step_multistep_bodytrack4 as bt

OUT = Path(__file__).resolve().parent / "lead"
ARM = dict(pitch=None, weight_from=.0)


class Lead(bt.BodyTrack):
    def targets(self, t, com, v):
        share, body_pitch, angles, com_target = super().targets(t, com, v)
        if ARM["pitch"] is not None and self.stance is not None and self.phase in ("ms_swing", "ms_plant"):
            sw = 1 - self.stance
            ax0 = self.pole0_axis[sw]
            mount_world = np.arctan2(ax0[0], ax0[2])
            want = np.deg2rad(ARM["pitch"]) - mount_world          # world forward pitch -> mount-relative
            age = t - self.swing_t0
            f = event.c2_move(np.clip(age / max(self.p["swing_s"], .05), 0., 1.))
            angles[sw] = (1. - f) * self.measured_pole_angle(sw) + f * want
        return share, body_pitch, angles, com_target


def case(params, pitch, seed):
    ARM["pitch"] = pitch
    bt.SWING_TMOUT = .22
    ref, frozen = bt.inputs
    holder = {}
    def build(*a):
        holder["w"] = Lead(*a); return holder["w"]
    result, trace = ms.run(ref, frozen, seed, params, record=True, controller=build)
    w = holder["w"]
    for s in w.swings:
        s["release_reason"] = s["release_reason"] or "run_ended_before_release"
    result.update(arm=pitch, swing_timeout_s=.22, swings=w.swings, fall_trace=w.fall_trace(result),
                  max_back_hold_s=w.max_back_dwell, first_back_guard_trip=w.first_back_trip)
    return result, trace


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pitches", default="none,0,4,8")
    ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    params = json.loads((Path(__file__).resolve().parent / "vault-reach/input.json").read_text())["params"]
    arms = [None if x == "none" else float(x) for x in a.pitches.split(",")]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn"), initializer=bt.init_worker) as pool:
        pairs = [j.result() for j in [pool.submit(case, params, p, s) for p in arms for s in bt.SEEDS]]
    out = []
    for p in arms:
        rows = [r for r, _ in pairs if r["arm"] == p]
        s = bt.summarize(rows, .22)
        keep = {k: s[k] for k in ("mean_catches", "catches_by_seed", "median_second_gap_m", "median_repeat_gap_m",
                                  "back_guard_trips", "max_grounded_back_lean_deg", "mean_stance_dv_mps", "fall_causes")}
        keep["mean_end_s"] = float(np.mean([r["end_s"] for r in rows]))
        out.append(dict(pole_pitch_deg=p, **keep)); print(json.dumps(out[-1]), flush=True)
    event.write_json(OUT / "lead-ab.json", out)
    best_arm = max(out, key=lambda o: (o["mean_catches"], o["mean_end_s"]))["pole_pitch_deg"]
    r, tr = max((x for x in pairs if x[0]["arm"] == best_arm), key=lambda x: (x[0]["n_steps"], x[0]["end_s"]))
    bt.init_worker(); event.OUT = OUT
    event.publish(bt.inputs[0], "lead-best", tr, f"Pole top carried forward (target {best_arm} deg): seed {r['seed']} makes {r['n_steps']} catches, up {r['end_s']:.1f} s.")


if __name__ == "__main__":
    main()
