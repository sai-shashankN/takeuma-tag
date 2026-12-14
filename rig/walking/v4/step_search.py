"""CEM search of one forward pendulum step (right pole) on v4.1.

Step template, following real takeuma technique: weight rolls onto the left pole while the body keeps moving
forward; the right hand lifts the pole a little so the tip clears the floor; the foot drives it forward like a
pendulum; it lands just short of vertical and the weight flows onto it. Poses come from the IK (caps placed,
shoes seated, CoM target), torques from the force-target statics, tracking from per-knot LQR gains.

python step_search.py search --gens 30 --pop 24 --workers 12 --out step-a
python step_search.py render step-a/best.json step-a/best.gif
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import mujoco

HERE = Path(__file__).resolve().parent
TICK = .012
SHOE_TOTAL = 573.
SWING_SHOE_N = 30.
H_MIN = .0015

# name, low, high
PARAMS = [
    ("s_lat", .80, 1.05),      # CoM lateral fraction toward the left cap at lift-off
    ("fwd_pre", -.02, .06),    # CoM forward of the start at lift-off (m)
    ("L", .05, .25),           # step length of the right cap (m)
    ("h", .005, .030),         # swing clearance at mid-swing (m)
    ("fwd_td", .0, 1.),        # CoM forward at touchdown, as a fraction of L
    ("lat_td", .6, 1.05),      # CoM lateral fraction toward the left cap at touchdown
    ("T_shift", 1.0, 4.0),
    ("T_swing", .25, .80),
    ("T_xfer", .5, 2.0),
    ("swing_shoe", 20., 150.),  # right foot load on its footrest during the swing (N): the foot drives the pole
]
# direct motor offsets (rad) on the joints that drift or drive the swing, at 4 times: end of shift, mid-swing,
# touchdown, end of transfer (zero at the start of the shift, linear in between)
OFFSET_JOINTS = ["left_hip_yaw", "right_hip_yaw", "left_hip_roll", "right_hip_roll", "left_ankle_roll",
                 "left_ankle_pitch", "right_hip_pitch", "right_knee"]
OFFSET_TIMES = ("shift", "mid", "td", "end")
OFFSET_MAX = .12
PARAMS += [(f"off_{j}_{k}", -OFFSET_MAX, OFFSET_MAX) for k in OFFSET_TIMES for j in OFFSET_JOINTS]
NAMES = [p[0] for p in PARAMS]
LO = np.array([p[1] for p in PARAMS])
HI = np.array([p[2] for p in PARAMS])
N_SHIFT, N_SWING, N_XFER = 6, 6, 6
SETTLE, TAIL = .3, 2.0
COMPLIANT_ARM = True


def smooth(x):
    x = min(max(x, 0.), 1.)
    return x * x * (3. - 2. * x)


class StepPlanner:
    def __init__(self):
        import pickle
        from v4_ref import Ref
        cache = pickle.load(open(HERE / "plan-cache.pkl", "rb"))
        self.f = f = Ref(mount=(cache["q0"], cache["u0"]))
        f._kin(f.q0)
        self.com0 = f.d.subtree_com[f.rider, :2].copy()
        self.tipL = f.tip0[0].copy()
        self.tipR = f.tip0[1].copy()
        self.mass_w = SHOE_TOTAL

    def knot(self, q, right_shoe, right_cap):
        f = self.f
        tau = f.statics(q, right_shoe, right_cap)["tau"]
        return dict(q=q.copy(), u=f.ctrl(q, tau), tau=tau, right_cap=right_cap,
                    sat=float(np.max(np.abs(tau) / f.flim)))

    def ik(self, q, com, right_xyz, h):
        f = self.f
        saved = f.tip0.copy()
        f.tip0 = np.array([self.tipL, right_xyz])
        try:
            q, err = f.ik(q.copy(), com, h)
        finally:
            f.tip0 = saved
        return q, err

    def plan(self, p):
        """Knots and times for parameter dict p. Returns list of (t, knot)."""
        f = self.f
        c0, cL = self.com0, self.tipL[:2]
        lat = lambda s: c0[1] + s * (cL[1] - c0[1])
        target = self.tipR.copy()
        target[0] += p["L"]
        com_lift = np.array([c0[0] + p["fwd_pre"], lat(p["s_lat"])])
        com_td = np.array([c0[0] + p["fwd_td"] * p["L"], lat(p["lat_td"])])
        com_end = np.array([c0[0] + .5 * p["L"], .5 * (cL[1] + target[1])])
        q = f.q0.copy()
        knots, t, worst = [], SETTLE, 0.
        for i, s in enumerate(np.linspace(0., 1., N_SHIFT)):
            com = c0 + smooth(s) * (com_lift - c0)
            q, e = self.ik(q, com, self.tipR, 0.)
            w = abs(com[1] - cL[1]) / abs(c0[1] - cL[1]) * .5     # right share of the shoe load
            knots.append((t + s * p["T_shift"], self.knot(q, max(SWING_SHOE_N, SHOE_TOTAL * w), True)))
            worst = max(worst, e)
        t += p["T_shift"]
        for s in np.linspace(0., 1., N_SWING)[1:]:
            x = smooth(s)
            right = self.tipR + np.array([x * p["L"], 0., 0.])
            h = H_MIN + (p["h"] - H_MIN) * np.sin(np.pi * s) if s < 1. else H_MIN
            com = com_lift + x * (com_td - com_lift)
            q, e = self.ik(q, com, right, h)
            knots.append((t + s * p["T_swing"], self.knot(q, p.get("swing_shoe", SWING_SHOE_N), False)))
            worst = max(worst, e)
        t += p["T_swing"]
        for s in np.linspace(0., 1., N_XFER)[1:]:
            com = com_td + smooth(s) * (com_end - com_td)
            q, e = self.ik(q, com, target, 0.)
            w = abs(com[1] - cL[1]) / abs(target[1] - cL[1])
            knots.append((t + s * p["T_xfer"], self.knot(q, max(SWING_SHOE_N, SHOE_TOTAL * w), True)))
            worst = max(worst, e)
        # the force-target statics occasionally return a spike at one pose (e.g. 250 N.m on a wrist while both
        # neighbours are under the limit): replace such isolated spikes by the mean of the neighbours
        for i in range(1, len(knots) - 1):
            k, a, b = knots[i][1], knots[i - 1][1], knots[i + 1][1]
            if k["sat"] > 1.2 and a["sat"] < 1. and b["sat"] < 1.:
                k["tau"] = .5 * (a["tau"] + b["tau"])
                k["u"] = f.ctrl(k["q"], k["tau"])
                k["sat"] = float(np.max(np.abs(k["tau"]) / f.flim))
        return knots, target, worst

    def gains(self, knots):
        import v4_lift as L
        return [L.lqr_gain(self.f, k, right_contact=k["right_cap"]) for _, k in knots]


def ref_at(m, knots, t):
    if t <= knots[0][0]:
        k = knots[0][1]
        return k["q"], np.zeros(m.nv), k["u"], 0
    for i in range(len(knots) - 1):
        t0, k0 = knots[i]
        t1, k1 = knots[i + 1]
        if t < t1:
            fr = (t - t0) / (t1 - t0)
            dq = np.empty(m.nv)
            mujoco.mj_differentiatePos(m, dq, 1., k0["q"], k1["q"])
            q = k0["q"].copy()
            mujoco.mj_integratePos(m, q, dq, fr)
            return q, dq / (t1 - t0), (1 - fr) * k0["u"] + fr * k1["u"], i + (1 if fr > .5 else 0)
    k = knots[-1][1]
    return k["q"], np.zeros(m.nv), k["u"], len(knots) - 1


def offsets_fn(m, p):
    """ctrl offset vector as a function of time, from the off_* parameters (zero if absent)."""
    ids = [m.actuator(j).id for j in OFFSET_JOINTS]
    t1 = SETTLE + p["T_shift"]
    times = [SETTLE, t1, t1 + .5 * p["T_swing"], t1 + p["T_swing"], t1 + p["T_swing"] + p["T_xfer"]]
    vals = [np.zeros(len(ids))] + [np.array([p.get(f"off_{j}_{k}", 0.) for j in OFFSET_JOINTS]) for k in OFFSET_TIMES]

    def at(t):
        out = np.zeros(m.nu)
        out[ids] = np.array([np.interp(t, times, [v[i] for v in vals]) for i in range(len(ids))])
        return out
    return at


def rollout(planner, knots, gains, target, frames=None, clip=.30, offset=None):
    f = planner.f
    m = f.m
    d = mujoco.MjData(m)
    f.rig.d = d                                   # loads() reads the rig's data
    d.qpos[:], d.ctrl[:] = f.q0, f.u0
    mujoco.mj_forward(m, d)
    sub = round(TICK / m.opt.timestep)
    t_end = knots[-1][0] + TAIL
    err = np.empty(m.nv)
    t, fell, swing_end = 0., False, knots[N_SHIFT + N_SWING - 2][0]
    shoe_off = 0.
    arm = np.array([a for a in range(m.nu) if m.actuator(a).name.startswith("right_")
                    and any(k in m.actuator(a).name for k in ("shoulder", "elbow", "wrist"))])
    while t < t_end:
        q, qd, u, i = ref_at(m, knots, t)
        mujoco.mj_differentiatePos(m, err, 1., q, d.qpos)
        fb = np.clip(gains[i] @ np.r_[err, d.qvel - qd], -clip, clip)
        ctrl = u - fb + (offset(t) if offset else 0.)
        if COMPLIANT_ARM and not knots[i][1]["right_cap"]:
            # swing: the right arm and wrist carry the pole as torque sources (target = measured angle + planned
            # torque / kp), so they don't fight the right leg through the rigid pole and unseat the foot
            ctrl[arm] = d.qpos[f.rig.qadr[arm]] + knots[i][1]["tau"][arm] / f.kp[arm]
        d.ctrl[:] = np.clip(ctrl, f.rig.lo, f.rig.hi)
        for _ in range(sub):
            mujoco.mj_step(m, d)
        t += TICK
        if frames is not None:
            frames(d, t)
        up = d.xmat[f.rider, 8]
        if up < np.cos(np.radians(30.)) or d.subtree_com[f.rider, 2] < 1.0:
            fell = True
            break
        shoes, caps, _ = f.rig.loads()
        if knots[N_SHIFT - 1][0] < t < swing_end and shoes[1] < 5.:
            shoe_off += TICK
    shoes, caps, _ = f.rig.loads()
    land = float(np.linalg.norm(d.geom_xpos[f.tip[1], :2] - target[:2]))
    com = d.subtree_com[f.rider]
    vel = float(np.linalg.norm(d.cvel[f.rider][3:5]))
    yaw = float(np.degrees(np.arctan2(d.xmat[f.rider, 3], d.xmat[f.rider, 0])))
    fwd = float(com[0] - planner.com0[0])
    return dict(fell=fell, t=t, t_end=t_end, land_mm=1000 * land, capL=float(caps[0]), capR=float(caps[1]),
                shoeR=float(shoes[1]), fwd_mm=1000 * fwd, vel=vel, yaw=yaw, shoe_off_s=shoe_off)


def score(r, p):
    if r["fell"]:
        return -100. + 50. * r["t"] / r["t_end"]
    s = 20.
    s -= min(r["land_mm"] / 5., 30.)
    s -= 20. * min(r["vel"], 2.)
    s -= .3 * abs(r["yaw"])
    s -= 40. * r["shoe_off_s"]
    s += 10. * min(r["capR"] / 200., 1.) + 5. * min(r["capL"] / 200., 1.)
    s += .05 * r["fwd_mm"]
    return s


_P = None


def _init():
    global _P
    import warnings
    warnings.filterwarnings("ignore")
    _P = StepPlanner()


def evaluate(x):
    p = dict(zip(NAMES, np.clip(x, LO, HI)))
    try:
        knots, target, ik_err = _P.plan(p)
        gains = _P.gains(knots)
        r = rollout(_P, knots, gains, target, offset=offsets_fn(_P.f.m, p))
    except Exception as e:                       # bad parameter combination
        return -200., dict(error=repr(e))
    r["ik_err_mm"] = 1000 * ik_err
    r["sat"] = max(k["sat"] for _, k in knots)
    return score(r, p) - 5. * max(0., r["sat"] - 1.), r


def search(a):
    out = HERE / a.out
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(a.seed)
    mu = (LO + HI) / 2
    if a.init:
        prev = json.loads(Path(a.init).read_text())["params"]
        mu = np.array([prev.get(n, (lo + hi) / 2) for n, lo, hi in PARAMS])
    sd = (HI - LO) / 4
    best, n_elite = (-1e9, None, None), max(2, a.pop // 4)
    log = open(out / "search.log", "a", encoding="utf-8")
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        for g in range(a.gens):
            X = np.clip(mu + sd * rng.standard_normal((a.pop, len(NAMES))), LO, HI)
            X[0] = mu
            res = list(ex.map(evaluate, X))
            S = np.array([s for s, _ in res])
            order = np.argsort(-S)
            elite = X[order[:n_elite]]
            mu = elite.mean(0)
            sd = np.maximum(.7 * sd + .3 * elite.std(0), (HI - LO) * .01)
            if S[order[0]] > best[0]:
                best = (float(S[order[0]]), X[order[0]], res[order[0]][1])
                (out / "best.json").write_text(json.dumps(dict(score=best[0], params=dict(zip(NAMES, best[1].tolist())),
                                                             result=best[2]), indent=1), "utf-8")
            r = res[order[0]][1]
            line = (f"gen {g} best {S[order[0]]:.1f} (all-time {best[0]:.1f}) falls {int(sum(1 for _, rr in res if rr.get('fell', True)))}/{a.pop} "
                    f"| fell {r.get('fell')} land {r.get('land_mm', -1):.0f}mm capR {r.get('capR', 0):.0f} fwd {r.get('fwd_mm', 0):.0f}mm "
                    f"yaw {r.get('yaw', 0):.1f} shoe_off {r.get('shoe_off_s', 0):.2f}s sat {r.get('sat', 0):.2f}")
            print(line, flush=True)
            log.write(line + "\n"); log.flush()


def render(a):
    from PIL import Image
    _init()
    spec = json.loads(Path(a.spec).read_text())
    p = {n: spec["params"].get(n, 0.) for n in NAMES}
    knots, target, _ = _P.plan(p)
    gains = _P.gains(knots)
    m = _P.f.m
    imgs = []
    with mujoco.Renderer(m, width=640, height=480) as rr:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance, cam.azimuth, cam.elevation = 3.6, -120, -8

        def grab(d, t):
            if round(t / TICK) % 3 == 0:
                cam.lookat[:] = [d.subtree_com[_P.f.rider, 0], 0., .95]
                rr.update_scene(d, camera=cam)
                imgs.append(Image.fromarray(rr.render()))
        r = rollout(_P, knots, gains, target, frames=grab, offset=offsets_fn(m, p))
    imgs[0].save(a.gif, save_all=True, append_images=imgs[1:], duration=36, loop=0)
    print(a.gif, len(imgs), "frames", json.dumps(r))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("search")
    s.add_argument("--gens", type=int, default=30)
    s.add_argument("--pop", type=int, default=24)
    s.add_argument("--workers", type=int, default=12)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="step-a")
    s.add_argument("--init")
    r = sp.add_parser("render")
    r.add_argument("spec")
    r.add_argument("gif")
    e = sp.add_parser("one")
    a = ap.parse_args()
    if a.cmd == "search":
        search(a)
    elif a.cmd == "render":
        render(a)
    else:
        import time
        _init()
        t = time.time()
        print(evaluate((LO + HI) / 2), round(time.time() - t, 1), "s")


if __name__ == "__main__":
    main()
