"""Grow the sway orbit by continuation (2026-12-08): scale the current orbit about the standing pose,
stabilise the scaled reference with the footed periodic LQR, run it, re-record the real (dynamically consistent)
cycle as the new orbit, recompute gains, and test it for 60 s. Repeat with a larger scale."""
import json, os, sys
from pathlib import Path
import mujoco, numpy as np
os.environ.setdefault("SWAY_BASE_GAIN", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from seed_run import PoseSway, read, com_y, fall, HOLD
from sway import replay
from periodic_sway import periodic_gains_footed


def scaled(rig, records, s):
    m = rig.model; out = []
    for q, v, u, w, *_ in records:
        dq = np.zeros(m.nv); mujoco.mj_differentiatePos(m, dq, 1., rig.q0, q)
        qs = rig.q0.copy(); mujoco.mj_integratePos(m, qs, dq, s)
        out.append((qs, s * v, rig.u0 + s * (u - rig.u0), w, 0., 0., None, None))
    return out


def rerecord(rig, records, gains, cycles=8):
    """Run the periodic controller from the reference and return the last full cycle actually executed."""
    m, d = rig.model, rig.data; L = len(gains)
    q, v, u, w, *_ = records[0]
    mujoco.mj_resetData(m, d); d.qpos[:], d.qvel[:], d.qacc_warmstart[:] = q, v, w; d.ctrl[:] = u; mujoco.mj_forward(m, d)
    err = np.zeros(m.nv); tape = []
    for k in range(cycles * L + 1):
        i = k % L; qr, vr, ur, *_ = records[i]
        mujoco.mj_differentiatePos(m, err, 1., qr, d.qpos)
        d.ctrl[:] = np.clip(ur + np.clip(-gains[i] @ np.r_[err, d.qvel - vr], -.3, .3), *m.actuator_ctrlrange.T)
        if k >= (cycles - 1) * L:
            feet, caps, _ = rig.loads()
            tape.append((d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.qacc_warmstart.copy(), float(d.time), com_y(rig), feet, caps))
        if k == cycles * L: break
        for _ in range(HOLD): mujoco.mj_step(m, d)
        if fall(rig): return None
    return tape


def main():
    d0 = Path("rig/walking/noclip-v3")
    design = read(d0 / "standing-v3.3/ctrl-b.json"); knots = read(d0 / "weight-transfer-v3.2/transfer-left-right-55/schedule.json")["knots"]
    z = np.load(d0 / "sway-v3.3/p15.npz"); rig = PoseSway(design, knots, .5, 15., "knot")
    orbit = [(q, v, u, w, 0., 0., None, None) for q, v, u, w in zip(z["qpos"], z["qvel"], z["ctrl"], z["warm"])]
    step = float(sys.argv[1]) if len(sys.argv) > 1 else 1.2
    for it in range(int(sys.argv[2]) if len(sys.argv) > 2 else 6):
        ref = scaled(rig, orbit, step)
        g = periodic_gains_footed(rig, design, ref, 2e5, 3e4)
        new = rerecord(rig, ref, g)
        if new is None:
            print(json.dumps({"iter": it, "scale": step, "fell_while_rerecording": True}), flush=True); break
        g = periodic_gains_footed(rig, design, new, 2e5, 3e4)
        rep, tr = replay(rig, new, g, (0., 0.), 60.)
        per = len(new) - 1; shoe = tr[:, 7] * 1000
        caps = np.array([r[7] for r in new]); ys = np.array([r[5] for r in new])
        info = {"iter": it, "orbit_amp_mm": float(np.ptp(ys) * 500), "orbit_peak_share": float((caps.max(1) / caps.sum(1)).max()),
                "orbit_cap_min_N": float(caps.min()), "fell": rep["fell"], "end_s": rep["end_s"], "cap_min_N": rep["cap_min_N"],
                "peak_share": rep["peak_share"], "cap_drift_mm": rep["cap_drift_mm"],
                "shoe_net_creep_mm": float(shoe[-per:].mean() - shoe[:per].mean()) if not rep["fell"] else None,
                "shoe_max_mm": rep["shoe_local_drift_mm"], "clip": rep["max_actuator_clip_rad"]}
        print(json.dumps(info), flush=True)
        if rep["fell"]: break
        orbit = new
        np.savez_compressed(d0 / f"sway-v3.3/orbit-{it}.npz", qpos=np.array([r[0] for r in new]), qvel=np.array([r[1] for r in new]),
                            ctrl=np.array([r[2] for r in new]), warm=np.array([r[3] for r in new]), gain=g)


if __name__ == "__main__":
    main()
