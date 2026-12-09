"""Run the sway seed controller (standing LQR tracking a sinusoidal knot-direction setpoint) for a long time,
and score it on the milestone-1 gate. 2026-12-07 (continuing v3-07)."""
import argparse, json, sys
from pathlib import Path
import mujoco, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sway import SeedSway, com_y, footprint, fall, HOLD, HELD_OUT, read
from contact_geometry import cap_floor_point
from standing_lqr import LqrStanding


def contact_residual(rig, data, q):
    """Shoe pose on its block (6 per side), palm-grip connect gaps (3 per side) and cap floor point (3 per side)."""
    m = rig.model
    data.qpos[:] = q
    mujoco.mj_kinematics(m, data)
    out = []
    for shoe, pad in zip(rig.shoes, rig.pads):
        R = data.geom_xmat[pad].reshape(3, 3)
        rel = R.T @ data.geom_xmat[shoe].reshape(3, 3)
        out += list(R.T @ (data.geom_xpos[shoe] - data.geom_xpos[pad]))
        out += [rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]]
    for e in range(m.neq):
        if m.eq_type[e] == mujoco.mjtEq.mjEQ_CONNECT:
            b1, b2 = m.eq_obj1id[e], m.eq_obj2id[e]
            if m.eq_objtype[e] == mujoco.mjtObj.mjOBJ_SITE:   # palm site <-> grip site
                out += list(data.site_xpos[b1] - data.site_xpos[b2])
            else:
                a1, a2 = m.eq_data[e, :3], m.eq_data[e, 3:6]
                out += list(data.xpos[b1] + data.xmat[b1].reshape(3, 3) @ a1 - data.xpos[b2] - data.xmat[b2].reshape(3, 3) @ a2)
    for tip in rig.tips:
        out += list(cap_floor_point(m, data, tip, rig.floor))
    return np.asarray(out)


def constrain(rig, dq, eps=1e-6):
    """Project a sway direction so that, to first order, shoes stay put on their blocks, palms stay on the grips
    and caps neither slide nor lift (they may roll)."""
    m = rig.model
    scratch = mujoco.MjData(m)
    base = contact_residual(rig, scratch, rig.q0)
    J = np.zeros((len(base), m.nv))
    for i in range(m.nv):
        q = rig.q0.copy()
        step = np.zeros(m.nv); step[i] = eps
        mujoco.mj_integratePos(m, q, step, 1.)
        J[:, i] = (contact_residual(rig, scratch, q) - base) / eps
    return dq - np.linalg.pinv(J, rcond=1e-8) @ (J @ dq)


class ConstrainedSway(SeedSway):
    def __init__(self, design, knots, frequency, drive, mode, gain=1.):
        super().__init__(design, knots, frequency, drive, mode)
        old = self.dq.copy()
        self.dq = constrain(self, old) * gain
        self.du = self.dq[6:22] + gain * (self.du - old[6:22])


class PoseSway(SeedSway):
    """Sway along exact contact-preserving poses (sway_direction.sway_poses): drive = CoM sideways amplitude in mm."""
    def __init__(self, design, knots, frequency, drive, mode, table=None):
        super().__init__(design, knots, frequency, drive, mode)
        from sway_direction import sway_poses
        offs = np.linspace(-.05, .05, 21)
        if table is None:
            pos = sway_poses(self, offs[10:]); neg = sway_poses(self, -offs[10:])
            table = (np.r_[neg[0][:0:-1], pos[0]], np.r_[neg[1][:0:-1], pos[1]])
        self.table_off, qs = table
        self.table_dq = np.array([self._diff(q) for q in qs])
        self.amp = drive / 1000.
        import os
        if os.environ.get("SWAY_BASE_GAIN"):
            self.sway_gain = self.base_gain.copy()
        assert self.amp <= .05 + 1e-9, "table covers +-50 mm"

    def _diff(self, q):
        out = np.zeros(self.model.nv); mujoco.mj_differentiatePos(self.model, out, 1., self.q0, q); return out

    def dq_at(self, a):
        return np.array([np.interp(a, self.table_off, self.table_dq[:, j]) for j in range(self.model.nv)])

    def targets(self, policy=None):
        d, m = self.data, self.model
        if d.time < self.start - 1e-8:
            return LqrStanding.targets(self, policy)
        elapsed = max(0., d.time - self.start)
        w = min(1., elapsed / 2.); smooth = w * w * (3. - 2. * w)
        phase = self.omega * elapsed
        a = self.amp * smooth * np.sin(phase)
        da = self.amp * (smooth * self.omega * np.cos(phase) + 3. * w * (1. - w) * np.sin(phase))
        dq = self.dq_at(a); slope = (self.dq_at(a + 1e-4) - self.dq_at(a - 1e-4)) / 2e-4
        self.q_cmd[:] = self.q0; mujoco.mj_integratePos(m, self.q_cmd, dq, 1.)
        self.v_cmd[:] = da * slope
        self.u_cmd = self.u0 + dq[6:22] + (1. - smooth) * self.u_offset
        self.scratch.qpos[:] = self.q_cmd; mujoco.mj_kinematics(m, self.scratch)
        self.support_cmd = self.scratch.geom_xpos[self.tips, :2].mean(axis=0)
        self.gain = (1. - smooth) * self.base_gain + smooth * self.sway_gain
        alpha = self.period / (self.period + self.velocity_filter)
        self.filtered_goal += alpha * (self.v_cmd - self.filtered_goal)
        self.filtered -= self.filtered_goal / (1. - alpha)
        previous = d.ctrl.copy()
        LqrStanding.targets(self, policy)
        self.filtered += self.filtered_goal
        if not self.started:
            self.u_offset = previous - d.ctrl; d.ctrl[:] = previous; self.started = True


_TABLE = {}
def make_rig(kind, design, knots, frequency, drive, mode):
    if kind == "pose":
        rig = PoseSway(design, knots, frequency, drive, mode, _TABLE.get("t"))
        if "t" not in _TABLE:
            _TABLE["t"] = (rig.table_off, np.array(list(_qs(rig))))
        return rig
    return (ConstrainedSway if kind == "constrained" else SeedSway)(design, knots, frequency, drive, mode)


def _qs(rig):
    for dq in rig.table_dq:
        q = rig.q0.copy(); mujoco.mj_integratePos(rig.model, q, dq, 1.); yield q


def run(design, knots, drive, frequency, seconds, kick=(0., 0.), kick_at=None, gif=None, mode="knot", constrained=False):
    rig = make_rig(constrained if isinstance(constrained, str) else ("constrained" if constrained else "seed"), design, knots, frequency, drive, mode)
    m, d = rig.model, rig.data
    mujoco.mj_resetData(m, d); d.qpos[:] = rig.initial; mujoco.mj_forward(m, d)
    caps0 = shoes0 = None; trace = []; frames = []; renderer = None
    if gif:
        from PIL import Image, ImageDraw, ImageFont
        renderer = mujoco.Renderer(m, width=640, height=450); font = ImageFont.load_default(size=15); nxt = 0.
    end = rig.start + seconds; fell = False; kicked = False
    while d.time < end:
        rig.targets()
        for _ in range(HOLD): mujoco.mj_step(m, d)
        if kick_at is not None and not kicked and d.time >= kick_at:
            d.qvel[:2] += kick; kicked = True
        if d.time >= rig.start:
            if caps0 is None: caps0, shoes0 = footprint(rig)
            feet, caps, _ = rig.loads(); cxy, sxy = footprint(rig)
            trace.append((d.time, com_y(rig), *caps, *feet, np.linalg.norm(cxy - caps0, axis=1).max(),
                          np.linalg.norm(sxy - shoes0, axis=1).max(),
                          float(np.max(np.abs(d.ctrl - np.clip(d.ctrl, *m.actuator_ctrlrange.T))))))
        if renderer and d.time >= nxt:
            nxt += .05; renderer.update_scene(d, camera="profile"); f = Image.fromarray(renderer.render())
            feet, caps, _ = rig.loads(); dr = ImageDraw.Draw(f); dr.rectangle((0, 0, f.width, 28), fill="#18252b")
            dr.text((10, 6), f"t {d.time:4.1f}s  L/R cap {caps[0]:.0f}/{caps[1]:.0f} N   L/R shoe {feet[0]:.0f}/{feet[1]:.0f} N",
                    font=font, fill="white"); frames.append(f)
        if fall(rig): fell = True; break
    if renderer:
        renderer.close(); frames[0].save(gif, save_all=True, append_images=frames[1:], duration=50, loop=0)
    a = np.asarray(trace); t, y, L, R, fl, fr, cs, ss, clip = a.T
    steady = t > rig.start + 4.
    win = steady & (t > t[-1] - 4. / frequency)
    M = np.column_stack((np.sin(rig.omega * (t[win] - rig.start)), np.cos(rig.omega * (t[win] - rig.start)), np.ones(win.sum())))
    ph_y = np.linalg.lstsq(M, y[win], rcond=None)[0]; ph_l = np.linalg.lstsq(M, (L - R)[win], rcond=None)[0]
    lag = float(np.degrees(np.arctan2(ph_l[1], ph_l[0]) - np.arctan2(ph_y[1], ph_y[0])))
    lag = (lag + 180) % 360 - 180
    share = np.maximum(L, R) / np.maximum(L + R, 1.)
    return {"drive": drive, "frequency_hz": float(rig.omega / 2 / np.pi), "fell": fell, "end_s": float(t[-1]),
            "kick": list(kick), "amplitude_mm": float(np.hypot(*ph_y[:2]) * 1000),
            "cap_min_N": float(np.minimum(L, R)[steady].min()), "peak_share": float(share[steady].max()),
            "feet_min_N": [float(fl[steady].min()), float(fr[steady].min())],
            "cap_drift_mm": float(cs.max() * 1000), "shoe_drift_mm": float(ss.max() * 1000),
            "load_vs_com_lag_deg": lag, "clip": float(clip.max())}, a


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--controller", type=Path, required=True); p.add_argument("--knots", type=Path, required=True)
    p.add_argument("--drive", type=float, nargs="+", required=True); p.add_argument("--frequency", type=float, default=.5)
    p.add_argument("--seconds", type=float, default=60.); p.add_argument("--kicks", action="store_true")
    p.add_argument("--gif", type=Path); p.add_argument("--out", type=Path); p.add_argument("--kind", default="seed", choices=("seed", "constrained", "pose"))
    a = p.parse_args(); design, knots = read(a.controller), read(a.knots)["knots"]; results = []
    for drive in a.drive:
        r, _ = run(design, knots, drive, a.frequency, a.seconds, gif=a.gif, constrained=a.kind); print(json.dumps(r), flush=True); results.append(r)
        if a.kicks and not r["fell"]:
            for kick in HELD_OUT[1:]:
                k, _ = run(design, knots, drive, a.frequency, 24., kick=np.asarray(kick), kick_at=5.004 + 12.5, constrained=a.kind)
                print("  kick", json.dumps({x: k[x] for x in ("kick", "fell", "cap_min_N", "peak_share", "shoe_drift_mm")}), flush=True)
                results.append(k)
    if a.out: a.out.write_text(json.dumps(results, indent=1))
