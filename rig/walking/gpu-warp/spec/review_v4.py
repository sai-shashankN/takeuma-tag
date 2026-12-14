"""Fit the v4 mount and run short, fixed-controller model-review probes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from contact_geometry import cap_floor_point


HERE = Path(__file__).resolve().parent
RIG = HERE.parents[1]
SOURCE = RIG / "takeuma_standing.xml"
MODEL = RIG / "takeuma_v4.1.xml"
SEED = HERE.parent / "noclip-v3" / "standing-v3.3" / "equilibrium-v33.json"
SIDES = ("left", "right")
TICK = .012
LS_ITERATIONS = 4


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class ReviewRig:
    def __init__(self, model_path=None):
        self.m = mujoco.MjModel.from_xml_path(str(MODEL if model_path is None else model_path))
        self.d = mujoco.MjData(self.m)
        self.floor = self.m.geom("floor").id
        self.tips, self.shoes, self.pads, self.shafts = (
            [self.m.geom(f"{side}_{suffix}").id for side in SIDES] for suffix in ("tip", "shoe", "peg", "shaft")
        )
        joints = self.m.actuator_trnid[:, 0]
        self.qadr = self.m.jnt_qposadr[joints]
        self.dofs = self.m.jnt_dofadr[joints]
        self.kp = self.m.actuator_gainprm[:, 0]
        self.lo, self.hi = self.m.actuator_ctrlrange.T
        self.weight = float(self.m.body_subtreemass[0] * -self.m.opt.gravity[2])
        self.wrench = np.zeros(6)
        self.distance_ray = np.zeros(6)

    def seed_pose(self):
        old = mujoco.MjModel.from_xml_path(str(SOURCE))
        saved = json.loads(SEED.read_text(encoding="utf-8"))
        q = self.m.qpos0.copy()
        q[:7] = saved["qpos"][:7]
        for address, joint in zip(self.qadr, self.m.actuator_trnid[:, 0]):
            name = self.m.joint(int(joint)).name
            if "_wrist_" not in name and "_hip_yaw" not in name:
                q[address] = saved["qpos"][old.joint(name).qposadr[0]]
        return q

    def place(self, q, u):
        self.d.qpos[:], self.d.qvel[:], self.d.ctrl[:], self.d.qacc_warmstart[:] = q, 0., u, 0.
        mujoco.mj_forward(self.m, self.d)

    def cap_points(self):
        return np.array([cap_floor_point(self.m, self.d, cap, self.floor) for cap in self.tips])

    def loads(self):
        shoe_normal, tips, moment = (np.zeros(2) for _ in range(3))
        for i, c in enumerate(self.d.contact):
            pair = {c.geom1, c.geom2}
            for side, (shoe, pad, tip, shaft) in enumerate(zip(self.shoes, self.pads, self.tips, self.shafts)):
                if pair == {shoe, pad}:
                    mujoco.mj_contactForce(self.m, self.d, i, self.wrench)
                    frame = self.d.geom_xmat[pad].reshape(3, 3)
                    force = float(self.wrench[:3] @ c.frame.reshape(3, 3) @ frame[:, 2])
                    force = max(0., force if c.geom1 == pad else -force)
                    pole = self.d.geom_xpos[shaft]
                    axis = self.d.geom_xmat[shaft].reshape(3, 3)[:, 2]
                    crossing = pole + axis * ((c.pos - pole) @ frame[:, 2]) / (axis @ frame[:, 2])
                    moment[side] += force * ((crossing - c.pos) @ frame[:, 0])
                    shoe_normal[side] += force
                elif pair == {tip, self.floor}:
                    mujoco.mj_contactForce(self.m, self.d, i, self.wrench)
                    tips[side] += abs(self.wrench[:3] @ c.frame.reshape(3, 3)[:, 2])
        return shoe_normal, tips, moment / np.maximum(shoe_normal, 1.)

    def leg_gaps(self):
        return np.array([mujoco.mj_geomDistance(self.m, self.d, shaft, int(self.m.body(f"{side}_{part}").geomadr[0]),
                                               1., self.distance_ray)
                         for shaft in self.shafts for side in SIDES for part in ("shin", "thigh")])

    def seat_tilt(self):
        return np.array([(self.d.geom_xmat[pad].reshape(3, 3).T @ self.d.geom_xmat[shoe].reshape(3, 3))[2, :2]
                         for pad, shoe in zip(self.pads, self.shoes)])

    def solve_pose(self, q, residual, iterations):
        basis = np.eye(self.m.nv)[:, 2:]

        def move(pose, delta):
            out = pose.copy()
            mujoco.mj_integratePos(self.m, out, basis @ delta, 1.)
            return out

        damping = .01
        eps = 1e-6
        offsets = np.eye(basis.shape[1]) * eps
        for _ in range(iterations):
            r = residual(q)
            jac = np.column_stack([(residual(move(q, c)) - residual(move(q, -c))) / (2. * eps) for c in offsets])
            lhs, gradient = jac.T @ jac, jac.T @ r
            for _ in range(14):
                delta = np.linalg.solve(lhs + damping * np.eye(len(gradient)), -gradient)
                delta *= min(1., .045 / max(1e-12, np.max(np.abs(delta))))
                trial = move(q, delta)
                candidate = residual(trial)
                if candidate @ candidate < r @ r:
                    q = trial
                    damping = max(damping / 3., 1e-5)
                    break
                damping *= 8.
            else:
                break
            if np.linalg.norm(delta) < 1e-8:
                break
        return q

    def fit(self, q, cap_xy, right_height=None, shift=0.):
        """Fit zero-velocity force balance, using inverse dynamics for servo preload."""
        m, d = self.m, self.d
        seed = q.copy()
        pose_error = np.empty(m.nv)
        feet_goal = np.array([.885 * 66. * 9.81 / 2] * 2)
        feet_goal += shift * np.array([160., 30. - feet_goal[1]])

        def residual(pose):
            q_joint = pose[self.qadr]
            self.place(pose, q_joint)
            d.qacc[:] = 0.
            mujoco.mj_inverse(m, d)
            balance = d.qfrc_inverse[:6].copy()
            ctrl = q_joint + d.qfrc_inverse[self.dofs] / self.kp
            feet, caps, cop = self.loads()
            points = self.cap_points()
            weighted_support = ((1. + shift) * points[0, :2] + (1. - shift) * points[1, :2]) / 2.
            mujoco.mj_differentiatePos(m, pose_error, 1., seed, pose)
            r = np.r_[balance, (feet - feet_goal) / 3.,
                      (d.subtree_com[0, :2] - weighted_support) / .0015,
                      (points[:, :2] - cap_xy).ravel() / .002,
                      (cop - np.clip(cop, .095, .125)) / .002,
                      self.seat_tilt().ravel() / .008,
                      np.maximum(.005 - self.leg_gaps(), 0.) / .001,
                      (ctrl - np.clip(ctrl, self.lo, self.hi)) / .002, 2. * pose_error]
            if right_height is None:
                r = np.r_[r, (caps[0] - caps[1]) / 3.]
            else:
                r = np.r_[r, (points[1, 2] - right_height) / .0004]
            return r, ctrl

        q = self.solve_pose(q, lambda pose: residual(pose)[0], 110)
        r, u = residual(q)
        return q, u, float(np.linalg.norm(r))

    def describe(self, q, u):
        self.place(q, u)
        shoes, caps, cop = self.loads()
        points = self.cap_points()
        force = np.zeros(self.m.nv)
        mujoco.mj_mulM(self.m, self.d, force, self.d.qacc)
        toe_gaps = [1000. * mujoco.mj_geomDistance(self.m, self.d, shoe, shaft, 1., self.distance_ray)
                    for shoe, shaft in zip(self.shoes, self.shafts)]
        return dict(shoe_N=shoes.tolist(), cap_N=caps.tolist(), cop_mm=(1000. * cop).tolist(),
                    cap_xyz_m=points.tolist(), minimum_shaft_leg_gap_mm=float(1000. * min(self.leg_gaps())),
                    toe_shaft_gap_mm=toe_gaps,
                    sole_tilt_deg=np.degrees(self.seat_tilt()).tolist(),
                    com_m=self.d.subtree_com[0].tolist(), force_residual_max=float(np.max(np.abs(force))),
                    ctrl_margin_rad=float(np.min(np.minimum(u - self.lo, self.hi - u))))

    def gain(self, q, u):
        self.place(q, u)
        nv = self.m.nv
        a, b = np.empty((2 * nv, 2 * nv)), np.empty((2 * nv, self.m.nu))
        mujoco.mjd_transitionFD(self.m, self.d, 1e-6, True, a, b, None, None)
        zoh = np.vstack((np.hstack((a, b)), np.hstack((np.zeros((self.m.nu, 2 * nv)), np.eye(self.m.nu)))))
        zoh = np.linalg.matrix_power(zoh, round(TICK / self.m.opt.timestep))
        a, b = zoh[:2 * nv, :2 * nv], zoh[:2 * nv, 2 * nv:]
        weights = np.r_[[150, 150, 350, 100, 100, 45], np.full(nv - 6, 1.5),
                        [10, 10, 10, 2, 2, 1], np.full(nv - 6, .04)]
        cost = np.diag(weights)
        effort = np.eye(self.m.nu) * .4
        p = cost.copy()
        for _ in range(1600):
            k = np.linalg.solve(effort + b.T @ p @ b, b.T @ p @ a)
            next_p = cost + a.T @ p @ (a - b @ k)
            if np.max(np.abs(next_p - p)) < 1e-6:
                break
            p = (next_p + next_p.T) / 2.
        return k


def render(rig, q, u):
    from PIL import Image

    rig.place(q, u)
    with mujoco.Renderer(rig.m, width=900, height=700) as renderer:
        for name, aim, distance, azimuth, elevation in (
                ("front", [.1, 0, .99], 3.35, 180, -3),
                ("side", [.1, 0, .99], 3.35, -90, -3),
                ("three-quarter", [.1, 0, .99], 3.35, -135, -8),
                ("foot-close-up", [.02, .02, .24], 1.03, -128, -24)):
            camera = mujoco.MjvCamera()
            camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            camera.lookat[:], camera.distance, camera.azimuth, camera.elevation = aim, distance, azimuth, elevation
            renderer.update_scene(rig.d, camera=camera)
            Image.fromarray(renderer.render()).save(HERE / f"model-{name}.png")


def lift_knots(rig, q, u):
    """Quasi-static script from double support to a left stance and right cap lift."""
    rig.place(q, u)
    points = rig.cap_points()
    height = points[1, 2]
    knots = [(q, u, np.zeros(rig.m.nv), rig.gain(q, u))]
    fit_reports = []
    for shift in np.linspace(.1, 1., 10):
        # Unload first. Delay actual clearance until the shift nears the stance cap.
        if shift <= .7:
            goal = height * (1. - shift / .7)
        else:
            goal = .008 * (shift - .7) / .3
        last = q
        q, u, cost = rig.fit(q, points[:, :2], goal, shift)
        delta = np.zeros(rig.m.nv)
        mujoco.mj_differentiatePos(rig.m, delta, 1., last, q)
        metrics = rig.describe(q, u)
        fit_reports.append(dict(shift=float(shift), solve_cost=cost, **metrics))
        try:
            gain = rig.gain(q, u)
            gain_source = "local"
        except np.linalg.LinAlgError:
            gain = knots[-1][3]
            gain_source = "previous"
        fit_reports[-1]["gain_source"] = gain_source
        knots.append((q, u, delta, gain))
        print("lift knot", round(shift, 2), "cost", round(cost, 3),
              "right shoe/cap", round(metrics["shoe_N"][1], 1), round(metrics["cap_N"][1], 1),
              "clearance mm", round(1000. * metrics["cap_xyz_m"][1][2], 1), flush=True)
    return knots, fit_reports


def reference(rig, knots, t, lift):
    q, u, _, gain = knots[0]
    if not lift:
        return q, u, np.zeros(rig.m.nv), gain
    rise, hold, start = 1.2, .24, .6
    since = t - start
    if since < rise:
        progress, speed = since / rise, 1. / rise
    elif since < rise + hold:
        progress, speed = 1., 0.
    else:
        progress, speed = 1. - (since - rise - hold) / rise, -1. / rise
    if not 0. < progress < 1.:
        speed = 0.
    width = len(knots) - 1
    mix = float(np.clip(progress, 0., 1.)) * width
    a = min(int(mix), width - 1)
    f = mix - a
    q0, u0, _, k0 = knots[a]
    q1, u1, delta, k1 = knots[a + 1]
    qref = q0.copy()
    mujoco.mj_integratePos(rig.m, qref, delta, f)
    return qref, (1. - f) * u0 + f * u1, width * speed * delta, (1. - f) * k0 + f * k1


def rollout(rig, knots, iterations, dt, lift):
    m, d = rig.m, rig.d
    m.opt.timestep, m.opt.iterations = dt, iterations
    substeps = round(TICK / dt)
    assert np.isclose(TICK, substeps * dt)
    mujoco.mj_resetData(m, d)
    rig.place(knots[0][0], knots[0][1])
    start = rig.cap_points()
    error = np.empty(m.nv)
    rows, contacts = [], []
    for tick in range(round((4.2 if lift else 3.) / TICK)):
        t = tick * TICK
        q, u, speed, k = reference(rig, knots, t, lift)
        mujoco.mj_differentiatePos(m, error, 1., q, d.qpos)
        ctrl = u - np.clip(k @ np.r_[error, d.qvel - speed], -.30, .30)
        d.ctrl[:] = np.clip(ctrl, rig.lo, rig.hi)
        max_iterations = 0
        for _ in range(substeps):
            mujoco.mj_step(m, d)
            shoes, caps, _ = rig.loads()
            points = rig.cap_points()
            max_iterations = max(max_iterations, int(np.max(d.solver_niter)))
            contacts.append([d.time, *shoes, *caps, 1000. * points[1, 2]])
        up = d.xmat[m.body("rider").id].reshape(3, 3)[2, 2]
        tilt = float(np.degrees(np.arccos(np.clip(up, -1., 1.))))
        cap_motion = 1000. * (points[:, :2] - start[:, :2])
        rows.append([d.time, *shoes, *caps, 1000. * points[1, 2], *cap_motion.ravel(), tilt, max_iterations])
        if not np.isfinite(d.qpos).all() or d.qpos[2] < .82 or tilt > 45.:
            break
    return np.array(rows), np.array(contacts)


def longest_run(mask, seconds):
    padded = np.r_[False, mask, False]
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    return float(np.max(changes[1::2] - changes[::2], initial=0) * seconds)


def summarize(rows, contacts, dt, baseline):
    common = min(len(rows), len(baseline))
    delta = rows[:common, 6:10] - baseline[:common, 6:10]
    drift = np.linalg.norm(delta.reshape(-1, 2, 2), axis=2)
    unloaded = (contacts[:, 4] < 5.) & (contacts[:, 5] > 2.)
    right_shoe = contacts[:, 2]
    in_band = unloaded & (right_shoe >= 20.) & (right_shoe <= 40.)
    dips = unloaded & (right_shoe < 20.)
    return dict(duration_s=float(rows[-1, 0]), compared_s=float(rows[common - 1, 0]),
                peak_tilt_deg=float(np.max(rows[:, 10])), max_right_clearance_mm=float(np.max(rows[:, 5])),
                left_cap_max_travel_mm=float(np.max(np.linalg.norm(rows[:, 6:8], axis=1))),
                max_cap_drift_vs_baseline_mm=float(np.max(drift)),
                rms_cap_drift_vs_baseline_mm=float(np.sqrt(np.mean(drift**2))),
                shoe_force_rms_vs_baseline_N=np.sqrt(np.mean((rows[:common, 1:3] - baseline[:common, 1:3])**2, axis=0)).tolist(),
                shoe_force_min_N=contacts[:, 1:3].min(axis=0).tolist(),
                shoe_force_max_N=contacts[:, 1:3].max(axis=0).tolist(),
                unloaded_s=float(dt * np.count_nonzero(unloaded)),
                longest_unloaded_s=longest_run(unloaded, dt),
                right_shoe_unloaded_range_N=[float(right_shoe[unloaded].min()), float(right_shoe[unloaded].max())]
                if np.any(unloaded) else None,
                unloaded_in_20_40_N_s=float(dt * np.count_nonzero(in_band)),
                longest_in_20_40_N_s=longest_run(in_band, dt),
                longest_below_20_N_s=longest_run(dips, dt),
                longest_below_1_N_s=longest_run(unloaded & (right_shoe < 1.), dt),
                max_solver_iterations=int(np.max(rows[:, 11])))


def sweep(rig, knots, fits):
    summary = []
    for lift in (False, True):
        label = "lift" if lift else "standing"
        baseline = None
        for dt in (.002, .004):
            for iterations in (60, 10, 6, 4):
                rows, contacts = rollout(rig, knots, iterations, dt, lift)
                if baseline is None:
                    baseline = rows
                info = summarize(rows, contacts, dt, baseline)
                name = f"{label}-{iterations}iter-{dt * 1000:.0f}ms"
                summary.append(dict(case=name, iterations=iterations, timestep_ms=dt * 1000., **info))
                for suffix, values, columns in (
                    ("ticks", rows, ("time_s", "left_shoe_N", "right_shoe_N", "left_cap_N", "right_cap_N",
                                     "right_clearance_mm", "left_dx_mm", "left_dy_mm", "right_dx_mm", "right_dy_mm",
                                     "tilt_deg", "max_solver_iterations")),
                    ("substeps", contacts, ("time_s", "left_shoe_N", "right_shoe_N", "left_cap_N", "right_cap_N",
                                           "right_clearance_mm")),
                ):
                    with (HERE / f"{name}-{suffix}.csv").open("w", newline="", encoding="utf-8") as handle:
                        writer = csv.writer(handle)
                        writer.writerow(columns)
                        writer.writerows(values)
                print(name, "clear mm", round(info["max_right_clearance_mm"], 2),
                      "band s", info["unloaded_in_20_40_N_s"], "drift mm", round(info["max_cap_drift_vs_baseline_mm"], 2),
                      flush=True)
    write_json(HERE / "solver-sweep.json", dict(ls_iterations=LS_ITERATIONS, control_tick_s=TICK,
                                               standing_duration_s=3., lift_duration_s=4.2, lift_knots=fits,
                                               cases=summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stills", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    rig = ReviewRig()
    rig.m.opt.ls_iterations = LS_ITERATIONS
    seed = rig.seed_pose()
    rig.place(seed, seed[rig.qadr])
    cap_xy = rig.cap_points()[:, :2]
    q, u, cost = rig.fit(seed, cap_xy)
    standing = rig.describe(q, u)
    write_json(HERE / "mount.json", dict(model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
                                       qpos=q.tolist(), ctrl=u.tolist(), cost=cost, static=standing))
    print("mount", cost, standing, flush=True)
    if args.stills:
        render(rig, q, u)
    if args.sweep:
        knots, fits = lift_knots(rig, q, u)
        sweep(rig, knots, fits)


if __name__ == "__main__":
    main()
