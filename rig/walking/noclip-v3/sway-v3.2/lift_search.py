"""Step B: a parameterised weight-shift + hand-pull lift from the steady sway, searched with CMA-ES.
2026-12-08.

Start: the footed periodic sway orbit (sway-v3.3/orbit-0.npz, 0.5 Hz, +-26 mm), 1.0 s before the left-stance peak.
The reference = orbit + an extra sideways CoM shift toward the stance cap (exact-contact pose table, raised-cosine
bump) + a small fore-aft lean, and the swing (right) hand pulls its pole up through the arm actuators (feedforward).
The orbit's periodic gains keep stabilising. One lift, then `post` seconds more to see it settle back into the sway.

Parameters x (8): shift_mm, shift_lead_s, shift_dur_s, pull_N, pull_lead_s, pull_hold_s, release_s, foreaft_mm."""
import json, os, sys
from pathlib import Path
import mujoco, numpy as np
os.environ.setdefault("SWAY_BASE_GAIN", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
D0 = Path("rig/walking/noclip-v3")
LO = np.array([0., -.5, .3, 0., -.5, .1, .1, -15., 0.])
HI = np.array([40., .3, 1.2, 80., .2, .5, .4, 15., 25.])
NAMES = ["shift_mm", "shift_lead_s", "shift_dur_s", "pull_N", "pull_lead_s", "pull_hold_s", "release_s", "foreaft_mm", "lift_mm"]
_CTX = {}
SHOE_W = float(os.environ.get("LIFT_SHOE_W", ".3"))
WIN = float(os.environ.get("LIFT_WIN", "0"))   # >0: score a fixed window (s) after the pull ramp


def context():
    if _CTX:
        return _CTX
    from seed_run import PoseSway, read
    design = read(D0 / "standing-v3.3/ctrl-b.json")
    knots = read(D0 / "weight-transfer-v3.2/transfer-left-right-55/schedule.json")["knots"]
    tab = np.load(D0 / "sway-v3.3/pose-table.npz")
    rig = PoseSway(design, knots, .5, 15., "knot", (tab["off"], tab["qpos"]))
    z = np.load(D0 / "sway-v3.3/orbit-0.npz")
    m = rig.model; s = mujoco.MjData(m); L = len(z["gain"])
    ys = []
    for q in z["qpos"][:L]:
        s.qpos[:] = q; mujoco.mj_kinematics(m, s); mujoco.mj_comPos(m, s); ys.append(s.subtree_com[0, 1])
    peak = int(np.argmax(ys))                       # CoM over the left cap: left stance, right swing
    kp = m.actuator_gainprm[:, 0] * m.actuator_gear[:, 0]
    arm = [a for a in range(m.nu) if m.joint(m.actuator_trnid[a, 0]).name.startswith("right") and
           any(k in m.joint(m.actuator_trnid[a, 0]).name for k in ("shoulder", "elbow"))]
    _CTX.update(rig=rig, z=z, L=L, peak=peak, kp=kp, arm=arm, palm=m.site("right_palm").id,
                dofs=m.jnt_dofadr[m.actuator_trnid[:, 0]], lift=lift_direction(rig, z["qpos"][peak]))
    return _CTX


def lift_direction(rig, q):
    """Per metre: the least (weighted) motion that raises the right cap straight up while the right shoe stays on its
    block (rising with it), both palms stay on their grips, and the left cap and shoe stay put."""
    from seed_run import contact_residual
    m = rig.model; s = mujoco.MjData(m)
    base = contact_residual(rig, s, q); J = np.zeros((len(base), m.nv))
    for i in range(m.nv):
        qq = q.copy(); st = np.zeros(m.nv); st[i] = 1e-6; mujoco.mj_integratePos(m, qq, st, 1.)
        J[:, i] = (contact_residual(rig, s, qq) - base) / 1e-6
    b = np.zeros(len(base)); b[-1] = 1.                          # right cap floor point z
    w = np.ones(m.nv); w[:6] = 66.; w[[11, 12, 13, 19, 20, 21]] = 10.; Wi = np.diag(1. / w)
    return Wi @ J.T @ np.linalg.solve(J @ Wi @ J.T, b)


def bump(t, centre, dur):
    x = (t - centre) / dur
    return .5 * (1 + np.cos(2 * np.pi * x)) if abs(x) < .5 else 0.


def pull_level(t, start, ramp, hold, release):
    s = t - start
    if s < 0 or s > ramp + hold + release:
        return 0.
    return float(np.clip(min(s / ramp, 1., (ramp + hold + release - s) / release), 0., 1.))


def rollout(x, gif=None, post=2.5):
    from seed_run import fall, HOLD
    c = context(); rig, z, L = c["rig"], c["z"], c["L"]; m, d = rig.model, rig.data
    shift, slead, sdur, F, plead, phold, prel, fa, lift = x
    period = rig.period; t_peak = 1.0; ramp = .15
    i0 = (c["peak"] - round(t_peak / period)) % L
    mujoco.mj_resetData(m, d)
    d.qpos[:], d.qvel[:], d.qacc_warmstart[:] = z["qpos"][i0], z["qvel"][i0], z["warm"][i0]; d.ctrl[:] = z["ctrl"][i0]
    mujoco.mj_forward(m, d)
    err = np.zeros(m.nv); jac = np.zeros((3, m.nv)); w = np.zeros(6)
    rt, rs, rp = rig.tips[1], rig.shoes[1], rig.pads[1]; lt = rig.tips[0]
    T = t_peak + .8 + post; n = round(T / period)
    hold_lo = t_peak + plead + ramp; hold_hi = hold_lo + (WIN if WIN > 0 else phold)   # WIN: fixed scoring window
    caps_in, shoes_in, lifted, frames = [], [], [], []
    renderer = None
    if gif:
        from PIL import Image, ImageDraw, ImageFont
        renderer = mujoco.Renderer(m, width=640, height=450); font = ImageFont.load_default(size=15); nxt = 0.
    fell = False; end = T; last_caps = (0., 0.)
    for k in range(n):
        t = k * period; i = (i0 + k) % L
        b = bump(t, t_peak + slead, sdur)
        a = shift / 1000. * b
        da = (shift / 1000. * bump(t + 1e-3, t_peak + slead, sdur) - a) / 1e-3
        dq = rig.dq_at(a); slope = (rig.dq_at(a + 1e-4) - rig.dq_at(a - 1e-4)) / 2e-4
        dq[0] += fa / 1000. * b                         # fore-aft lean of the rider base
        lvl = pull_level(t, t_peak + plead, ramp, phold, prel)
        h = lift / 1000. * lvl; dh = lift / 1000. * (pull_level(t + 1e-3, t_peak + plead, ramp, phold, prel) - lvl) / 1e-3
        dq = dq + h * c["lift"]
        q_ref = z["qpos"][i].copy(); mujoco.mj_integratePos(m, q_ref, dq, 1.)
        v_ref = z["qvel"][i] + da * slope + dh * c["lift"]
        u_ref = z["ctrl"][i] + dq[6:22]
        if lvl > 0 and F > 0:
            mujoco.mj_jacSite(m, d, jac, None, c["palm"])
            tau = jac[:, c["dofs"][c["arm"]]].T @ np.array([0., 0., F * lvl])
            u_ref = u_ref.copy(); u_ref[c["arm"]] += tau / c["kp"][c["arm"]]
        mujoco.mj_differentiatePos(m, err, 1., q_ref, d.qpos)
        d.ctrl[:] = np.clip(u_ref + np.clip(-z["gain"][i] @ np.r_[err, d.qvel - v_ref], -.3, .3), *m.actuator_ctrlrange.T)
        for _ in range(HOLD):
            mujoco.mj_step(m, d)
        cap = sh = capl = 0.
        for j in range(d.ncon):
            con = d.contact[j]; g = (con.geom1, con.geom2)
            if rt in g:
                mujoco.mj_contactForce(m, d, j, w); cap += w[0]
            elif lt in g:
                mujoco.mj_contactForce(m, d, j, w); capl += w[0]
            elif rs in g and rp in g:
                mujoco.mj_contactForce(m, d, j, w); sh += w[0]
        if hold_lo <= t <= hold_hi:
            caps_in.append(cap); shoes_in.append(sh)
            lifted.append(float(d.geom_xpos[rt][2] - m.geom_size[rt][2]))
        last_caps = (capl, cap)
        if renderer and t >= nxt:
            nxt += .05; renderer.update_scene(d, camera="profile"); fr = Image.fromarray(renderer.render())
            dr = ImageDraw.Draw(fr); dr.rectangle((0, 0, fr.width, 28), fill="#18252b")
            dr.text((10, 6), f"t {t:4.2f}s  caps L/R {capl:.0f}/{cap:.0f} N  right shoe {sh:.0f} N" +
                    ("  RIGHT HAND PULLING" if lvl > 0 else ""), font=font, fill="white")
            frames.append(fr)
        if fall(rig):
            fell = True; end = t; break
    if renderer:
        renderer.close(); frames[0].save(gif, save_all=True, append_images=frames[1:], duration=50, loop=0)
    caps_in = np.array(caps_in) if caps_in else np.array([1e3])
    shoes_in = np.array(shoes_in) if shoes_in else np.array([0.])
    cost = (np.maximum(caps_in - 5., 0.).mean()
            + SHOE_W * np.maximum(20. - shoes_in, 0.).mean() + .3 * np.maximum(shoes_in - 40., 0.).mean()
            + .02 * F)
    if fell:
        cost += 1000. + 300. * (T - end)
    elif min(last_caps) < 20.:
        cost += 200.
    return {"cost": float(cost), "fell": fell, "end_s": float(end), "cap_mean": float(caps_in.mean()),
            "cap_min": float(caps_in.min()), "cap_below5_frac": float((caps_in < 5).mean()),
            "unloaded_s": float(_longest(caps_in < 5) * rig.period),
            "shoe_mean": float(shoes_in.mean()), "shoe_min": float(shoes_in.min()),
            "cap_lift_mm": float(1000 * max(lifted)) if lifted else 0., "final_caps": [float(v) for v in last_caps]}


def _longest(mask):
    best = run = 0
    for v in mask:
        run = run + 1 if v else 0; best = max(best, run)
    return best


def evaluate(u):
    x = LO + (HI - LO) * np.clip(u, 0., 1.)
    try:
        return rollout(x)
    except Exception as e:
        return {"cost": 1e5, "error": repr(e)}


def cmaes(n_iter, pop, sigma, seed, out, start=None):
    from multiprocessing import Pool
    rng = np.random.default_rng(seed); nd = len(LO)
    mean = np.full(nd, .5); mean[3] = .3
    if start is not None:
        mean = (np.asarray(start) - LO) / (HI - LO)
    C = np.eye(nd); ps = np.zeros(nd); pc = np.zeros(nd)
    mu = pop // 2; wts = np.log(mu + .5) - np.log(np.arange(1, mu + 1)); wts /= wts.sum(); mueff = 1 / (wts ** 2).sum()
    cs = (mueff + 2) / (nd + mueff + 5); ds = 1 + 2 * max(0, np.sqrt((mueff - 1) / (nd + 1)) - 1) + cs
    cc = (4 + mueff / nd) / (nd + 4 + 2 * mueff / nd); c1 = 2 / ((nd + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((nd + 2) ** 2 + mueff))
    chi = np.sqrt(nd) * (1 - 1 / (4 * nd) + 1 / (21 * nd * nd))
    best = (1e9, None, None); hist = []
    with Pool(min(pop, 14)) as pool:
        for it in range(n_iter):
            evals, B = np.linalg.eigh(C); Dv = np.sqrt(np.maximum(evals, 1e-12))
            zs = rng.standard_normal((pop, nd)); ys = zs @ (B * Dv).T; xs = mean + sigma * ys
            res = pool.map(evaluate, list(xs))
            costs = np.array([r["cost"] for r in res]); order = np.argsort(costs)
            if costs[order[0]] < best[0]:
                best = (float(costs[order[0]]), (LO + (HI - LO) * np.clip(xs[order[0]], 0, 1)).tolist(), res[order[0]])
            old = mean; mean = wts @ xs[order[:mu]]
            ys_mu = (xs[order[:mu]] - old) / sigma
            invsq = B @ np.diag(1 / Dv) @ B.T
            ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * invsq @ ((mean - old) / sigma)
            hs = float(np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * (it + 1))) < (1.4 + 2 / (nd + 1)) * chi)
            pc = (1 - cc) * pc + hs * np.sqrt(cc * (2 - cc) * mueff) * (mean - old) / sigma
            C = ((1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hs) * cc * (2 - cc) * C)
                 + cmu * (ys_mu.T * wts) @ ys_mu)
            sigma *= np.exp((cs / ds) * (np.linalg.norm(ps) / chi - 1))
            hist.append({"iter": it, "best_cost": best[0], "gen_best": float(costs[order[0]]),
                         "gen_median": float(np.median(costs)), "sigma": float(sigma)})
            info = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in best[2].items()}
            print(json.dumps({**hist[-1], "best": dict(zip(NAMES, np.round(best[1], 3).tolist())), "best_info": info}),
                  flush=True)
            out.write_text(json.dumps({"best_cost": best[0], "best_x": dict(zip(NAMES, best[1])), "best_info": best[2],
                                       "history": hist}, indent=1))
    return best


if __name__ == "__main__":
    if sys.argv[1] == "one":
        x = np.array([float(v) for v in sys.argv[2:11]])
        print(json.dumps(rollout(x, gif=sys.argv[11] if len(sys.argv) > 11 else None)))
    else:
        start = None
        if len(sys.argv) > 7:
            start = list(json.loads(Path(sys.argv[7]).read_text())["best_x"].values())
            if len(start) < len(LO):
                start = start + [float(os.environ.get("LIFT_START_MM", "10"))]
        cmaes(int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), Path(sys.argv[6]), start)
