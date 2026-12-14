"""Is the structure the problem? Two cheap CPU checks on the v4.2 rider.

1. Pose feasibility for every saved owner pose (owner-poses/pose-*.json, broken ones skipped):
   - static torque: inverse dynamics with zero velocity and acceleration; each actuated joint's required torque as a
     fraction of its actuator force limit (> 100 % = the pose can't even be held still);
   - frozen hold: put the rider in the pose under gravity, hold every joint at the pose with its position actuator,
     run 0.6 s and report how far the body moves and whether it falls. Poses mid-step are moving poses, so falling
     here is expected for them; it says how long the shape survives without momentum.
2. Reach map: from the mounted pose, drag each stilt tip over a grid of targets (forward x, height z) with the posing
   tool's solver, the other tip planted and the shoes welded, and record where it gets and which joint limits stop it.

Writes owner-poses/feasibility.json and reach-map.json (+ a PNG of the reach map).
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "rig" / "tools"))
import pose_rig as P  # noqa: E402

POSES = Path(__file__).resolve().parent / "owner-poses"


def build():
    mount = json.loads(P.MOUNT.read_text())
    spec = mujoco.MjSpec.from_file(str(P.MODEL))
    P.add_handles(spec, None)
    spec.add_key(name="mounted", qpos=mount["qpos"], ctrl=mount["ctrl"])
    m = spec.compile()
    return m, mujoco.MjData(m), mount


def limits_hit(m, d, tol_deg=1.5):
    return [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and m.jnt_limited[j]
            and min(abs(d.qpos[m.jnt_qposadr[j]] - m.jnt_range[j])) < np.radians(tol_deg)]


def feasibility(m, d):
    out = []
    act = [(a, int(m.actuator_trnid[a, 0])) for a in range(m.nu) if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT]
    for f in sorted(POSES.glob("pose-*.json")):
        rec = json.loads(f.read_text())
        if max(v["shoe_stilt_gap_mm"] for v in rec["poles"].values()) > 5:
            continue
        q = np.array(rec["qpos"])
        d.qpos[:] = q; d.qvel[:] = 0; d.qacc[:] = 0
        mujoco.mj_forward(m, d)
        # frozen hold under gravity
        d.qpos[:] = q; d.qvel[:] = 0
        for a, j in act:
            d.ctrl[a] = np.clip(q[m.jnt_qposadr[j]], *m.actuator_ctrlrange[a])
        mujoco.mj_forward(m, d)
        base0 = d.qpos[:3].copy(); com0 = d.subtree_com[1].copy()
        fell_at = None
        lim = np.array([m.actuator_forcerange[a, 1] if m.actuator_forcelimited[a] else np.inf for a in range(m.nu)])
        peak = np.zeros(m.nu); sat = np.zeros(m.nu); n = int(.6 / m.opt.timestep)
        for k in range(n):
            mujoco.mj_step(m, d)
            frac = np.abs(d.actuator_force) / lim
            peak = np.maximum(peak, frac); sat += frac > .98
            up = d.xmat[1].reshape(3, 3)[2, 2]
            if fell_at is None and (up < np.cos(np.pi / 6) or d.subtree_com[1][2] < 1.0):
                fell_at = round((k + 1) * m.opt.timestep, 3)
        out.append(dict(pose=rec["index"], note=rec["note"],
                        top_torque=[dict(joint=m.actuator(a).name, peak_frac=round(float(peak[a]), 2),
                                         saturated_time_frac=round(float(sat[a] / n), 2)) for a in np.argsort(-sat - peak)[:4]],
                        over_limit=[m.actuator(a).name for a in range(m.nu) if sat[a] / n > .2],
                        hold_0p6s=dict(fell_at_s=fell_at, com_moved_m=np.round(d.subtree_com[1] - com0, 3).tolist(),
                                       base_moved_m=round(float(np.linalg.norm(d.qpos[:3] - base0)), 3))))
    return out


def reach_map(m, d, xs=np.arange(-.30, .81, .10), zs=np.arange(.02, .27, .04)):
    hb = {n: m.body(P.HANDLES[n][0]).id for n in P.HANDLES}
    hl = {n: P.handle_local(m, n) for n in P.HANDLES}
    out = {}
    for side in ("right", "left"):
        name = f"{side}_tip"
        rows = []
        for x in xs:
            for z in zs:
                mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
                L = P.Loop(m, d)
                hold = {n: P.effector(m, d, n) for n in P.HANDLES}
                start = hold[name].copy()
                goal = np.array([start[0] + x, start[1], max(z, P.FLOOR_TIP_Z)])
                for k in range(160):
                    tgt = start + (goal - start) * min(1., (k + 1) / 60)
                    tasks = [(hb[n], hl[n], tgt if n == name else hold[n], 10. if n == name else P.HANDLES[n][3])
                             for n in P.HANDLES]
                    before = d.qpos.copy(); d0 = np.linalg.norm(tgt - P.effector(m, d, name))
                    P.ik_solve(m, d, L, tasks, iters=3)
                    if (max(np.linalg.norm(L.residual(d, i)[0][:3]) for i in range(2)) > 5e-3 or not P.floor_ok(m, d)
                            or np.linalg.norm(tgt - P.effector(m, d, name)) > d0 + 1e-4):
                        d.qpos[:] = before; mujoco.mj_forward(m, d)
                got = P.effector(m, d, name)
                err = float(np.linalg.norm(goal - got))
                rows.append(dict(dx=round(float(x), 2), z=round(float(z), 2), reached=err < .01, err_m=round(err, 3),
                                 got_dx=round(float(got[0] - start[0]), 3), got_z=round(float(got[2]), 3),
                                 limits=limits_hit(m, d)))
        out[side] = rows
    return out


def main():
    m, d, _ = build()
    feas = feasibility(m, d)
    (POSES / "feasibility.json").write_text(json.dumps(feas, indent=1))
    for r in feas:
        print(f"pose {r['pose']:03d} {r['note'][:28]:28s} top torque {r['top_torque'][0]['joint']} "
              f"peak {100 * r['top_torque'][0]['peak_frac']:.0f}% (saturated {100 * r['top_torque'][0]['saturated_time_frac']:.0f}% of the time)  saturated >20% {r['over_limit']}  frozen: fell at "
              f"{r['hold_0p6s']['fell_at_s']} s, CoM moved {r['hold_0p6s']['com_moved_m']}")
    if os.environ.get('SKIP_REACH'):
        return
    rm = reach_map(m, d)
    (POSES / "reach-map.json").write_text(json.dumps(rm, indent=1))
    from collections import Counter
    for side, rows in rm.items():
        ok = [r for r in rows if r["reached"]]
        print(f"{side} tip: reached {len(ok)}/{len(rows)}; max lift at dx=0: "
              f"{max([r['got_z'] for r in rows if r['dx'] == 0.0]):.3f} m; max forward on the floor: "
              f"{max([r['got_dx'] for r in rows if r['z'] <= .03]):.2f} m; "
              f"limits stopping it: {Counter(l for r in rows if not r['reached'] for l in r['limits']).most_common(5)}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, (side, rows) in zip(axs, rm.items()):
            for r in rows:
                ax.plot([r["dx"], r["got_dx"]], [r["z"], r["got_z"]], color="#bbb", lw=.7)
                ax.scatter(r["got_dx"], r["got_z"], s=14, color="#2a7" if r["reached"] else "#c33")
            ax.set_title(f"{side} stilt tip from the mounted pose (green reached, red stopped)")
            ax.set_xlabel("forward from its start (m)"); ax.grid(alpha=.3)
        axs[0].set_ylabel("tip height (m)")
        fig.tight_layout(); fig.savefig(POSES / "reach-map.png", dpi=110)
    except Exception as exc:
        print("plot skipped:", exc)


if __name__ == "__main__":
    main()
