"""Hand-led swing for the v4.3 rider (lift-off straps only), the way the owner rides takeuma.

The hand is the pendulum pivot and lifts the pole; the foot stays seated on its footrest, presses down on it, and drives the pole
forward through it. Nothing pulls the footrest up, so the lift-off straps stay slack.

On top of step_multistep.MultiStep (the alternating walker), every tick adds:
  - footrest press: each foot pushes on its footrest along the footrest normal, stance feet with their share of the body weight
    and the swing foot lightly (feedforward through the leg Jacobian, as the unstrapped v4 controller did);
  - hand lift: the swing-side hand carries the pole's weight plus that light foot press, and a PD force at the palm steers the pole
    tip along its planned arc (cap target), so the pole follows the plan instead of being dragged by the leg.

Run with TAKEUMA_STRAP_MODEL=v4.3.   python step_handlift.py   # 8-start panel, GIF + caption + qpos of the best run
"""
import json
import os

import mujoco
import numpy as np

import step_event as event
import step_multistep as ms

OUT = event.HERE / "step-part22"
H = dict(press_stance=100., press_load=350., press_swing=80., hand_kp=400., hand_kd=25., hand_mass=3.0, hand_max=320.,
         leg_soft=.15)
SWING_PHASES = ("pull", "swing", "plant", "ms_pickup", "ms_swing", "ms_plant")


class HandLift(ms.MultiStep):
    def __init__(self, ref, params, repaired, p=None):
        p = dict(p or {})
        self.h = dict(H, **{k: p.pop(k) for k in list(p) if k in H})
        super().__init__(ref, params, repaired, p)
        self.pole_weight = float(ref.m.body_subtreemass[ref.pole[0]]) * 9.81
        self.log_hand = []

    def swing_side(self):
        if self.phase not in SWING_PHASES:
            return None
        return 1 if self.stance is None else 1 - self.stance

    def scale_tracking_gains(self, kp, kv):
        """Soften the swing leg's position tracking so it follows the footrest instead of lifting it."""
        sw = self.swing_side()
        if sw is None or self.h["leg_soft"] >= 1.:
            return
        name = ("left_", "right_")[sw]
        leg = np.array([n.startswith(name) for n in self.act_names]) & ~self.arm_mask
        kp[leg] *= self.h["leg_soft"]
        kv[leg] *= max(self.h["leg_soft"], .3)

    def hand_pull(self, d, t):
        f, m, h = self.ref, self.m, self.h
        out = np.zeros(len(f.act_dof))
        sw = self.swing_side()
        share = float(getattr(self, "load_share", .5))
        for side in range(2):
            portion = share if side == 1 else 1. - share
            press = h["press_swing"] if side == sw else h["press_stance"] + h["press_load"] * portion
            shoe = d.geom_xpos[f.shoe[side]]
            normal = d.geom_xmat[f.peg[side]].reshape(3, 3)[:, 2]
            jac = event.point_jac(m, d, f.foot[side], shoe) - event.point_jac(m, d, f.pole[side], shoe)
            out -= (jac.T @ (normal * press))[f.act_dof]
        self.arm_pull_N = 0.
        if sw is not None:
            name = ("left", "right")[sw]
            palm = d.site(f"{name}_palm").xpos
            pj = event.point_jac(m, d, m.body(f"{name}_hand").id, palm)
            tj = np.empty((3, m.nv))
            mujoco.mj_jacGeom(m, d, tj, None, f.tip[sw])
            cap = d.geom_xpos[f.tip[sw]] - [0., 0., f.r]
            err = self.cap_targets[sw] - cap
            vel = tj @ d.qvel
            force = h["hand_mass"] * (h["hand_kp"] * err - h["hand_kd"] * vel)
            force[2] += self.pole_weight + h["press_swing"]
            force = np.clip(force, -h["hand_max"], h["hand_max"])
            mask = self.arm_mask & np.array([n.startswith(name + "_") for n in self.act_names])
            out += mask * (pj.T @ force)[f.act_dof]
            self.arm_pull_N = float(force[2])
            self.log_hand.append((round(float(d.time), 3), sw, *np.round(force, 1), round(1000 * float(np.linalg.norm(err)), 1)))
        return out


def run(ref, frozen, seed, p=None, record=False):
    return ms.run(ref, frozen, seed, p, record, controller=HandLift)


def seat_metrics(ref, trace):
    """Largest shoe lift off and slide along its footrest (relative to the mounted seat), from a recorded trace."""
    m = ref.m
    d = mujoco.MjData(m)
    rel0, lift, slide = {}, 0., 0.
    for i, row in enumerate(trace):
        if i % 4:
            continue
        d.qpos[:] = row["q"]
        mujoco.mj_kinematics(m, d)
        for s in range(2):
            R = d.geom_xmat[ref.peg[s]].reshape(3, 3)
            rel = R.T @ (d.geom_xpos[ref.shoe[s]] - d.geom_xpos[ref.peg[s]])
            rel0.setdefault(s, rel)
            dr = rel - rel0[s]
            lift, slide = max(lift, float(dr[2])), max(slide, float(np.hypot(dr[0], dr[1])))
    return 1000 * lift, 1000 * slide


def main(seeds=range(8), p=None):
    assert os.environ.get("TAKEUMA_STRAP_MODEL") == "v4.3", "run with TAKEUMA_STRAP_MODEL=v4.3"
    import step_frozen_plant as fp
    OUT.mkdir(parents=True, exist_ok=True)
    event.OUT = OUT
    ref, frozen = fp.load_inputs()
    base = json.load(open(event.HERE / "step-part20" / "best.json"))["params"]
    p = dict(base, horizon_s=10., v_gain=0., lean_gain=0., **(p or {}))
    rows = []
    for s in seeds:
        r, trace = run(ref, frozen, s, p, record=True)
        lift, slide = seat_metrics(ref, trace)
        r.update(seat_lift_mm=lift, seat_slide_mm=slide)
        rows.append(r)
        print(json.dumps({k: r[k] for k in ("seed", "n_steps", "end_s", "fell", "peak_strap_N", "seat_lift_mm", "seat_slide_mm")}), flush=True)
    best = max(rows, key=lambda r: (r["n_steps"], r["end_s"]))
    r, trace = run(ref, frozen, best["seed"], p, record=True)
    cap = (f"Hand-led swing on v4.3 (lift-off straps): {r['n_steps']} catches, {'falls' if r['fell'] else 'up'} at {r['end_s']:.1f} s, "
           f"strap peak {r['peak_strap_N']:.0f} N (slack = 0).")
    event.publish(ref, "handlift-best", trace, cap)
    (OUT / "panel.json").write_text(json.dumps(dict(params=p, rows=rows), indent=1, default=float))
    print("rendered:", cap)


if __name__ == "__main__":
    main()
