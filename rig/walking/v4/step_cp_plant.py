"""Iteration 4 (hand-built): aim the plant at the PREDICTED touchdown capture point.

Part 7c aimed at the capture point measured when the swing was triggered (vx ~0.12 m/s), and the 0.20 m minimum step clamp
then decided the plant. By touchdown the body moves at ~0.38 m/s, so the capture point is ~100 mm further on and the rider
topples forward over a pole planted behind it. Here the target is re-aimed every tick of the pull/swing from the LIPM
prediction about the stance (left) tip:  xi_td = x_L + (xi_now - x_L) * exp(omega * T_remaining)  plus a margin m,
and frozen when the descent starts. Gates added: peak strap tension, CoM over the new tip after transfer, stance pole pitch.

python step_cp_plant.py            # margin grid on the part 7c frozen parameters, 12-seed gate, GIF + qpos
"""
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context

import mujoco
import numpy as np

import step_event as event
import step_frozen_plant as fp
from step_capture import OMEGA

OUT = event.HERE / "step-part8"
MARGINS = (0., .02, .04, .06)
DESCENT = .06
PULL_GUESS = .06
FAST_S = None
BACK_PITCH = 0.        # rad, pendulum swing about the hand: new pole lands top-back (negative)
BACK_HOLD_S = .25
REAR_LIFT_DELAY = None   # s after touchdown; None keeps part 7c's no-lift


class CapturePlant(fp.FrozenPlant):
    def __init__(self, ref, params, repaired):
        super().__init__(ref, params[:-1], repaired)
        self.margin = float(params[-1])
        self.aim_log = []
        self.fast_s = FAST_S

    def allow_rear_lift(self):
        return REAR_LIFT_DELAY is not None

    def rear_ready(self, capture, tips, caps):
        if REAR_LIFT_DELAY is None or self.touch is None:
            return False
        return self.ref.rig.d.time - self.touch["t"] >= REAR_LIFT_DELAY

    def targets(self, t, com, v):
        share, pitch, angles, com_target = super().targets(t, com, v)
        if BACK_PITCH:
            if self.phase == "swing":
                f = event.c2_move(np.clip((t - self.enter) / fp.SWING_S, 0., 1.))
                angles[1] = BACK_PITCH * f
            elif self.phase == "plant":
                angles[1] = BACK_PITCH
            elif self.phase == "transfer":
                g = event.c2_move(np.clip((t - self.touch["t"]) / BACK_HOLD_S, 0., 1.))
                angles[1] = (1. - g) * BACK_PITCH + g * angles[1]
        if self.phase == "transfer" and self.fast_s:
            fast = event.c2_move(np.clip((t - self.touch["t"]) / self.fast_s, 0., 1.))
            share = max(share, .9 * fast)
            self.load_share = float(share)
        return share, pitch, angles, com_target

    def advance(self, d, com, v, tips, shoes, caps):
        super().advance(d, com, v, tips, shoes, caps)
        if self.phase in ("pull", "swing"):
            t = float(d.time)
            age = t - self.enter
            remaining = (max(self.arm_lead - age, 0.) + fp.SWING_S if self.phase == "pull"
                         else max(fp.SWING_S - age, 0.)) + self.descent_s
            x_l = float(tips[0, 0])
            xi = float(com[0] + v[0] / OMEGA)
            xi_td = x_l + (xi - x_l) * np.exp(OMEGA * remaining)
            origin = self.cap0[1, 0]
            goal = float(np.clip(xi_td + self.margin, origin + .20, origin + .45))
            old = self.step
            self.right_goal[0] = goal
            self.step = goal - origin
            self.height = min(self.height * self.step / max(old, 1e-3), np.interp(self.step, [.20, .45], [.028, .055]))
            self.planned_x = goal
            self.aim_log.append((t, xi, xi_td, goal))


def tilt_deg(m, d, body):
    ax = d.xmat[body].reshape(3, 3)[:, 2]
    return float(np.degrees(np.arctan2(ax[0], ax[2])))


def run(ref, frozen, margin, seed, record=False):
    params = np.r_[frozen, DESCENT, 0., margin]
    ctrl = CapturePlant(ref, params, True)
    ctrl.initial_goal_x = float(ctrl.right_goal[0])
    case, trace = event.simulate(ref, params[:-1], seed, record=True, controller_factory=lambda *_: ctrl)
    m = ref.m
    d = mujoco.MjData(m)
    pole_r = m.body("right_pole").id
    td = ctrl.contact
    # post-touchdown metrics from the recorded states
    after = [r for r in trace if td and r["t"] >= td["time_s"]]
    ahead, pitch = [], []
    for r in after:
        d.qpos[:] = r["q"]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        ahead.append(float(d.subtree_com[1, 0] - d.geom_xpos[ref.tip[1], 0]))
        pitch.append(tilt_deg(m, d, pole_r))
    xi_td = ctrl.aim_log[-1][2] if ctrl.aim_log else None
    out = dict(seed=seed, margin_m=margin, fell=bool(case["fell"]), touchdown=td is not None,
               td_x_m=td["actual_x_m"] if td else None, xi_td_pred_m=xi_td,
               td_minus_xi_mm=1000 * (td["actual_x_m"] - xi_td) if td and xi_td is not None else None,
               td_vx=td["actual_vx_mps"] if td else None,
               step_m=float(ctrl.step), peak_strap_N=float(max(case.get("peak_strap_tension_N") or [0.])),
               max_com_ahead_mm=1000 * max(ahead) if ahead else None,
               end_com_ahead_mm=1000 * ahead[-1] if ahead else None,
               pitch_td_deg=pitch[0] if pitch else None, pitch_end_deg=pitch[-1] if pitch else None,
               peak_vx=case.get("peak_vx"), end_s=case.get("end_s"))
    return out, (trace if record else None)


def load():
    ref, frozen = fp.load_inputs()
    return ref, frozen


def init_worker():
    global REF, FROZEN
    REF, FROZEN = load()


def trial(task):
    margin, seed = task
    return run(REF, FROZEN, margin, seed)[0]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    event.OUT = OUT
    seeds = list(event.SEEDS)
    with ProcessPoolExecutor(max_workers=16, mp_context=get_context("spawn"), initializer=init_worker) as pool:
        rows = list(pool.map(trial, [(mg, s) for mg in MARGINS for s in seeds]))
    (OUT / "margin-grid.json").write_text(json.dumps(rows, indent=1))
    for mg in MARGINS:
        r = [x for x in rows if x["margin_m"] == mg]
        def med(k):
            v = [x[k] for x in r if x[k] is not None]
            return round(float(np.median(v)), 1) if v else None
        print(f"m={mg*1000:3.0f}mm  falls {sum(x['fell'] for x in r)}/12  td {sum(x['touchdown'] for x in r)}  "
              f"td-xi {med('td_minus_xi_mm')}mm  step {med('step_m')}  td vx {med('td_vx')}  "
              f"pitch td {med('pitch_td_deg')} end {med('pitch_end_deg')}  CoM ahead max {med('max_com_ahead_mm')} "
              f"end {med('end_com_ahead_mm')}mm  strap {med('peak_strap_N')}N  peak vx {med('peak_vx')}", flush=True)
    best = min(MARGINS, key=lambda mg: (sum(x["fell"] for x in rows if x["margin_m"] == mg),
                                        np.median([abs(x["end_com_ahead_mm"] or 999) for x in rows if x["margin_m"] == mg])))
    ref, frozen = load()
    r, trace = run(ref, frozen, best, seeds[0], record=True)
    caption = (f"Iteration 4: plant aimed at the predicted touchdown capture point + {best*1000:.0f} mm; "
               f"{'falls' if r['fell'] else 'stands'}, pole {r['pitch_td_deg']:+.0f} deg at touchdown, {r['pitch_end_deg']:+.0f} deg at the end.")
    fp.event.publish(ref, "cp-plant-best", trace, caption)
    print("rendered", best, caption)


if __name__ == "__main__":
    main()
