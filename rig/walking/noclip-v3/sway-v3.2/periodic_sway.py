"""Periodic LQR sway on v3.3. 2026-12-08.

1. Run the exact-contact pose sway (seed_run.PoseSway, standing gains) until it settles and record one cycle of
   (qpos, qvel, ctrl, warmstart) at the control rate: a dynamically consistent orbit with contacts held.
2. Periodic Riccati along that orbit (sway.periodic_gains) -> time-varying gains.
3. Replay for 60 s from the orbit and score it (sway.replay); optional held-out kicks mid-sway.
Continuation: --source an earlier orbit .npz to record the next orbit with the periodic controller at a larger
command scale instead of the standing-gain seed."""
import argparse, json, os, sys
from pathlib import Path
import mujoco, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("SWAY_BASE_GAIN", "1")
from seed_run import PoseSway, com_y, fall, HOLD, HELD_OUT, read
from sway import periodic_gains, replay


def record(design, knots, frequency, drive, settle):
    rig = PoseSway(design, knots, frequency, drive, "knot")
    m, d = rig.model, rig.data
    mujoco.mj_resetData(m, d); d.qpos[:] = rig.initial; mujoco.mj_forward(m, d)
    start = round(rig.start / rig.period); begin = start + round(settle / rig.period)
    begin += (rig.cycle - (begin - start) % rig.cycle) % rig.cycle      # start the recording at sway phase 0
    records = []
    for k in range(begin + rig.cycle + 1):
        rig.targets()
        if k >= begin:
            feet, caps, _ = rig.loads()
            records.append((d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.qacc_warmstart.copy(), float(d.time),
                            com_y(rig), feet, caps))
        if k == begin + rig.cycle: break
        for _ in range(HOLD): mujoco.mj_step(m, d)
        if fall(rig): return rig, None
    return rig, records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--controller", type=Path, required=True); p.add_argument("--knots", type=Path, required=True)
    p.add_argument("--frequency", type=float, default=.5); p.add_argument("--drive", type=float, required=True)
    p.add_argument("--settle", type=float, default=24.); p.add_argument("--seconds", type=float, default=60.)
    p.add_argument("--kicks", action="store_true"); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gif", type=Path)
    a = p.parse_args()
    design, knots = read(a.controller), read(a.knots)["knots"]
    rig, records = record(design, knots, a.frequency, a.drive, a.settle)
    if records is None:
        print(json.dumps({"drive": a.drive, "seed_fell": True})); return
    ys = np.array([r[5] for r in records]); caps = np.array([r[7] for r in records])
    print(json.dumps({"drive": a.drive, "orbit_amplitude_mm": float(np.ptp(ys) * 500), "orbit_cap_min_N": float(caps.min()),
                      "orbit_peak_share": float((caps.max(1) / caps.sum(1)).max()),
                      "closure_q": float(np.abs(records[0][0] - records[-1][0]).max())}), flush=True)
    gains = periodic_gains(rig, design, records)
    report, trace = replay(rig, records, gains, (0., 0.), a.seconds)
    print(json.dumps(report), flush=True)
    result = {"orbit_drive": a.drive, "nominal": report}
    if a.kicks and not report["fell"]:
        result["held_out"] = [replay(rig, records, gains, np.asarray(k), 24.)[0] for k in HELD_OUT[1:]]
        for r in result["held_out"]:
            print("  kick", json.dumps({x: r[x] for x in ("kick_m_s", "fell", "cap_min_N", "cap_drift_mm", "shoe_local_drift_mm")}), flush=True)
    np.savez_compressed(a.out.with_suffix(".npz"), qpos=np.array([r[0] for r in records]), qvel=np.array([r[1] for r in records]),
                        ctrl=np.array([r[2] for r in records]), warm=np.array([r[3] for r in records]), gain=gains)
    a.out.write_text(json.dumps(result, indent=1, default=float))
    if a.gif:
        replay(rig, records, gains, (0., 0.), 10., a.gif)


if __name__ == "__main__":
    main()


def periodic_gains_footed(rig, design, records, shoe_weight=1e5, cap_weight=3e4, sweeps=12):
    """sway.periodic_gains plus a cost on each shoe's position (x, y) and yaw on its block, so the controller
    actively holds the feet where they are instead of letting them ratchet."""
    from arch09_mpc import tick_jacobian
    from tvlqr_lift import cost as standing_cost
    from seed_run import contact_residual
    m = rig.model; n = 2 * m.nv; scratch = mujoco.MjData(m); probe = mujoco.MjData(m)
    rows = [0, 1, 5, 6, 7, 11]          # left shoe x, y, yaw; right shoe x, y, yaw (pad frame)
    dynamics = []
    for q, v, u, warm, t, *_ in records[:-1]:
        a, b = tick_jacobian(m, scratch, q, v, u, warm, t)
        Q = standing_cost(rig, q, design, 1e4, 1e5)
        base = contact_residual(rig, probe, q)
        J = np.zeros((len(base), m.nv))
        for i in range(m.nv):
            qq = q.copy(); st = np.zeros(m.nv); st[i] = 1e-6; mujoco.mj_integratePos(m, qq, st, 1.)
            J[:, i] = (contact_residual(rig, probe, qq) - base) / 1e-6
        Js = J[rows]; Jc = J[[-6, -5, -3, -2]]           # cap floor points x, y
        Q[:m.nv, :m.nv] += shoe_weight * Js.T @ Js + cap_weight * Jc.T @ Jc
        dynamics.append((a, b, Q))
    R = np.eye(m.nu) * design["effort_weight"]
    gains = [None] * len(dynamics); P = np.eye(n)
    for _ in range(sweeps):
        for k in range(len(dynamics) - 1, -1, -1):
            a, b, Q = dynamics[k]
            K = np.linalg.solve(R + b.T @ P @ b, b.T @ P @ a)
            P = Q + a.T @ P @ (a - b @ K); P = .5 * (P + P.T); gains[k] = K
    return np.asarray(gains)
