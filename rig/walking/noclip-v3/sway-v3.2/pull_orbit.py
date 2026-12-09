"""Pull-aware periodic sway (version A). 2026-12-08.
At each sway peak the swing hand pulls its pole up with force F, delivered through the swing arm's position
actuators as feedforward: tau = J_palm(arm dofs)^T F -> delta ctrl = tau / kp. Ramp 0.15 s, hold 0.35 s, release 0.3 s.
The orbit is re-recorded with the pull in the reference and periodic gains are recomputed on it, so the LQR plans
around the pull instead of rejecting it. Continuation in F."""
import json, os, sys
from pathlib import Path
import mujoco, numpy as np
os.environ.setdefault("SWAY_BASE_GAIN", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from seed_run import PoseSway, read, com_y, fall, HOLD
from periodic_sway import periodic_gains_footed

RAMP, HOLDT, RELEASE = .15, .35, .30


def pull_profile(rig, records, force):
    """Per-orbit-index ctrl offsets that make the swing hand push its pole up with `force` at each sway peak."""
    m = rig.model; s = mujoco.MjData(m); L = len(records) - 1; period = rig.period
    ys = []
    for r in records[:L]:
        s.qpos[:] = r[0]; mujoco.mj_kinematics(m, s); mujoco.mj_comPos(m, s); ys.append(s.subtree_com[0, 1])
    peaks = {"right": int(np.argmax(ys)), "left": int(np.argmin(ys))}   # CoM over the left cap -> right hand pulls
    kp = m.actuator_gainprm[:, 0] * m.actuator_gear[:, 0]
    dofs = m.jnt_dofadr[m.actuator_trnid[:, 0]]
    du = np.zeros((L + 1, m.nu)); jac = np.zeros((3, m.nv)); weight = np.zeros(L + 1)
    for swing, pk in peaks.items():
        arm = [a for a in range(m.nu) if m.joint(m.actuator_trnid[a, 0]).name.startswith(swing) and
               any(k in m.joint(m.actuator_trnid[a, 0]).name for k in ("shoulder", "elbow"))]
        palm = m.site(f"{swing}_palm").id
        for i in range(L + 1):
            tt = ((i - pk + L // 2) % L - L // 2) * period + RAMP + HOLDT / 2     # time since the pull started
            a = 0. if tt < 0 else min(1., tt / RAMP) if tt < RAMP else 1. if tt < RAMP + HOLDT else max(0., 1. - (tt - RAMP - HOLDT) / RELEASE)
            if a <= 0: continue
            s.qpos[:] = records[i][0]; mujoco.mj_kinematics(m, s); mujoco.mj_comPos(m, s)
            mujoco.mj_jacSite(m, s, jac, None, palm)
            tau = jac[:, dofs[arm]].T @ np.array([0., 0., force * a])
            du[i, arm] += tau / kp[arm]
    return du, peaks


def run_ref(rig, ref, gains, cycles, record_last=True):
    m, d = rig.model, rig.data; L = len(gains)
    q, v, u, w, *_ = ref[0]
    mujoco.mj_resetData(m, d); d.qpos[:], d.qvel[:], d.qacc_warmstart[:] = q, v, w; d.ctrl[:] = u; mujoco.mj_forward(m, d)
    err = np.zeros(m.nv); tape = []; log = []
    for k in range(cycles * L + 1):
        i = k % L; qr, vr, ur, *_ = ref[i]
        mujoco.mj_differentiatePos(m, err, 1., qr, d.qpos)
        d.ctrl[:] = np.clip(ur + np.clip(-gains[i] @ np.r_[err, d.qvel - vr], -.3, .3), *m.actuator_ctrlrange.T)
        feet, caps, _ = rig.loads()
        log.append((d.time, i, *caps, *feet))
        if record_last and k >= (cycles - 1) * L:
            tape.append((d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.qacc_warmstart.copy(), float(d.time), com_y(rig), feet, caps))
        if k == cycles * L: break
        for _ in range(HOLD): mujoco.mj_step(m, d)
        if fall(rig): return None, np.array(log)
    return tape, np.array(log)


def main():
    d0 = Path("rig/walking/noclip-v3")
    design = read(d0 / "standing-v3.3/ctrl-b.json"); knots = read(d0 / "weight-transfer-v3.2/transfer-left-right-55/schedule.json")["knots"]
    z = np.load(d0 / "sway-v3.3/orbit-0.npz"); rig = PoseSway(design, knots, .5, 15., "knot")
    base = [(q, v, u, w, 0., 0., None, None) for q, v, u, w in zip(z["qpos"], z["qvel"], z["ctrl"], z["warm"])]
    orbit = base; gains = z["gain"]
    for F in [float(x) for x in sys.argv[1:]]:
        du, peaks = pull_profile(rig, base, F)
        ref = [(q, v, u + du[i], w, *rest) for i, (q, v, u, w, *rest) in enumerate(orbit)]
        g = periodic_gains_footed(rig, design, ref, 2e5, 3e4)
        new, _ = run_ref(rig, ref, g, 8)
        if new is None:
            print(json.dumps({"F": F, "fell_rerecording": True}), flush=True); break
        g = periodic_gains_footed(rig, design, new, 2e5, 3e4)
        tape, log = run_ref(rig, new, g, 30, record_last=False)
        fell = tape is None
        L = len(g); t, idx, cl, cr, fl, fr = log.T
        # swing loads in the pull hold windows, last 10 cycles
        stats = {}
        for swing, pk in peaks.items():
            sel = (np.abs(((idx - pk + L // 2) % L) - L // 2) * rig.period <= HOLDT / 2) & (t > t[-1] - 10 * L * rig.period)
            cap = (cr if swing == "right" else cl)[sel]; sh = (fr if swing == "right" else fl)[sel]
            if len(cap): stats[swing] = {"cap_mean": float(cap.mean()), "cap_min": float(cap.min()), "shoe_mean": float(sh.mean()), "shoe_min": float(sh.min())}
        print(json.dumps({"F": F, "fell": fell, "end_s": float(t[-1]), "swing_in_hold": stats}), flush=True)
        if fell: break
        orbit = new
        np.savez_compressed(d0 / f"sway-v3.3/pull-{int(F)}.npz", qpos=np.array([r[0] for r in new]), qvel=np.array([r[1] for r in new]),
                            ctrl=np.array([r[2] for r in new]), warm=np.array([r[3] for r in new]), gain=g, du=du)


if __name__ == "__main__":
    main()
