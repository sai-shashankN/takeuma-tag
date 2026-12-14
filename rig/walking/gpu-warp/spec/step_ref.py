"""Build one v4.1 pendulum-step reference and evaluate feedforward and phase LQR."""
import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import mink
import mujoco
import numpy as np
from scipy.interpolate import CubicHermiteSpline

from review_v4 import HERE, MODEL, write_json
from v4_lift import TICK
from v4_ref import Ref

PHASES = ("shift", "unload", "swing", "touchdown", "transfer")
ENDS = np.cumsum([60, 10, 50, 8, 60])
STEP = .15
SHOE_LOAD = 110.
APEX = .012
SEEDS = tuple(range(12))


@dataclass(frozen=True)
class StepShape:
    reach_x: float = STEP
    reach_y: float = 0.
    transfer_x: float = .075
    transfer_y: float = 0.
    press: float = 0.
    touchdown_press: float = 0.
    touchdown_shoe: float = SHOE_LOAD
    transfer_shoe: float = 286.5
    swing_pre_shift: float = 0.
    forward_pitch_deg: float = 0.
    carry_com_forward: bool = False
    stance_wrist_effort: float = 1.
    velocity_feedforward: float = 0.
    torque_cap: bool = False
    phase_ends: tuple = tuple(int(i) for i in ENDS)


def smooth(x):
    return x*x*(3.-2.*x)


class CapPoint(mink.FrameTask):
    """World translation equality with free pole orientation."""
    def __init__(self, geom):
        super().__init__(geom, "geom", 1., 0.)

    def compute_error(self, configuration):
        return configuration.data.geom_xpos[self.frame_name] - self.target

    def compute_jacobian(self, configuration):
        jac = np.empty((3, configuration.nv))
        mujoco.mj_jacGeom(configuration.model, configuration.data, jac, None, self.frame_name)
        return jac


def reference_targets(f, index, origin, shape):
    ends = shape.phase_ends
    phase_index = min(int(np.searchsorted(ends, index, side="right")), 4)
    phase = PHASES[phase_index]
    first = 0 if phase_index == 0 else ends[phase_index-1]
    x = (index-first)/(ends[phase_index]-first)
    s = smooth(x)
    left, right = f.tip0
    height0 = right[2]-f.r
    lateral = left[1]-origin[1]
    if phase == "shift":
        advance, height, com_x, com_y, load = 0., height0, .025*s, .86*s, 286.5+(SHOE_LOAD-286.5)*s
    elif phase == "unload":
        advance, height, com_x, com_y, load = 0., height0+(.005-height0)*s, .025+.012*s, .86+.14*s, SHOE_LOAD
    elif phase == "swing":
        advance, height = shape.reach_x*s, .005+(APEX-.005)*np.sin(np.pi*x)**2
        com_x, com_y, load = .037+.083*s, 1.-.18*s, SHOE_LOAD
        com_y -= shape.swing_pre_shift*smooth(max(0., 2.*x-1.))
    elif phase == "touchdown":
        advance, height = shape.reach_x, .005+(height0-shape.touchdown_press-.005)*s
        com_x, com_y = .120+.010*s, .82-.04*s
        com_y -= shape.swing_pre_shift
        load = SHOE_LOAD+(shape.touchdown_shoe-SHOE_LOAD)*s
    else:
        advance, height = shape.reach_x, height0-shape.touchdown_press-(shape.press-shape.touchdown_press)*s
        com_x = .130+(shape.transfer_x-.130)*s
        start_y = .78-shape.swing_pre_shift
        com_y = start_y+(shape.transfer_y-start_y)*s
        load = shape.touchdown_shoe+(shape.transfer_shoe-shape.touchdown_shoe)*s
    y = shape.reach_y*(s if phase == "swing" else float(phase in ("touchdown", "transfer")))
    return phase, right + [advance, y, height-height0], origin + [com_x, lateral*com_y, 0.], load


def make_reference(f, shape=StepShape()):
    m = f.m
    config = mink.Configuration(m, f.q0)
    f._kin(f.q0)
    com0 = f.d.subtree_com[f.rider].copy()
    caps = [CapPoint(geom) for geom in f.tip]
    caps[0].target = f.tip0[0]
    seats = [mink.RelativeFrameTask(f"{side}_shoe", "geom", f"{side}_peg", "geom", 1., 1.)
             for side in ("left", "right")]
    for task, (pos, rotation) in zip(seats, f.rel0):
        task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(rotation), pos))
    com = mink.ComTask([35., 55., 5.])
    torso = mink.FrameTask("rider", "body", 0., [1.5, 1.5, 3.])
    torso.set_target_from_configuration(config)
    torso_start = config.get_transform_frame_to_world("rider", "body")
    torso_forward = mink.SE3.from_rotation_and_translation(
        mink.SO3.from_y_radians(np.deg2rad(shape.forward_pitch_deg)), torso_start.translation())
    pole = mink.FrameTask("right_pole", "body", 0., [1., 4., 2.])
    pole0 = config.get_transform_frame_to_world("right_pole", "body").rotation()
    palm = mink.FrameTask("right_palm", "site", [.9, 1.5, .5], 0.)
    palm.set_target_from_configuration(config)
    posture = mink.PostureTask(m, .10)
    posture.set_target_from_configuration(config)
    actuator_joints = m.actuator_trnid[:, 0]
    velocities = {m.joint(int(j)).name: 4. if any(k in m.joint(int(j)).name for k in ("wrist", "shoulder", "elbow")) else 3.
                  for j in actuator_joints}
    bounds = np.r_[[1., 1., .6, 2., 2., 2.], [velocities[m.joint(j).name] for j in range(1, m.njnt)]]
    limits = [mink.ConfigurationLimit(m), mink.VelocityLimit(m, {j: .97*v for j, v in velocities.items()}),
              mink.FreeJointVelocityLimit(m, max_linear_velocity=.97*bounds[:3], max_angular_velocity=.97*bounds[3:6])]
    table = {key: [] for key in ("q", "u", "tau", "mode", "phase", "cap_target", "com_target",
                                "shoe_target_N", "static_shoe_N", "seat_error", "cap_error", "velocity_ratio",
                                "force_residual", "right_pole_axis")}
    ends = shape.phase_ends
    if shape.carry_com_forward:
        forward = CubicHermiteSpline(
            np.asarray(ends[1:])*TICK, [.037, .135, .168, shape.transfer_x], [0., .22, .12, 0.])
    effort = None
    if shape.stance_wrist_effort != 1.:
        effort = np.ones(m.nu)
        effort[m.actuator("left_wrist_pitch").id] = shape.stance_wrist_effort
    for i in range(ends[-1]+1):
        phase, right, com_target, shoe = reference_targets(f, i, com0, shape)
        if shape.carry_com_forward and i >= ends[1]:
            com_target[0] = com0[0]+float(forward(i*TICK))
        if shape.forward_pitch_deg:
            blend_pitch = smooth(float(np.clip((i-(ends[0]-10))/25.,0.,1.)))
            torso.set_target(torso_start.interpolate(torso_forward, blend_pitch))
            torso.set_orientation_cost([2.5, 7., 3.])
        caps[1].target = right
        com.set_target(com_target)
        # Forward tip motion is specified independently of the palm. The constant
        # shoe-in-peg transform carries the foot with the pole through the swing.
        if phase == "unload":
            blend = .35*smooth((i-ends[0])/(ends[1]-ends[0]))
        elif phase == "swing":
            blend = .35+.65*smooth((i-ends[1])/(ends[2]-ends[1]))
        else:
            blend = float(phase in ("touchdown", "transfer"))
        lean = pole0.interpolate(mink.SO3.from_y_radians(np.deg2rad(-3.)), blend)
        pole.set_target(mink.SE3.from_rotation(lean))
        before = config.q.copy()
        if i:
            tasks = [com, torso, posture, pole]
            if phase == "swing":
                tasks.append(palm)
            delta = mink.solve_ik(config, tasks, TICK, "daqp", damping=1e-5, safety_break=True,
                                  constraints=[*caps, *seats], limits=limits)
            config.integrate_inplace(delta, TICK)
            # Project the small nonlinear integration residual back to the hard manifold.
            for _ in range(4):
                if max(np.linalg.norm(c.compute_error(config)) for c in (*caps, *seats)) < 2e-8:
                    break
                correction = mink.solve_ik(config, [], TICK, "daqp", damping=1.,
                                           constraints=[*caps, *seats], limits=limits)
                config.integrate_inplace(correction, TICK)
        dq = np.empty(m.nv)
        mujoco.mj_differentiatePos(m, dq, TICK, before, config.q)
        ratio = float(np.max(np.abs(dq)/bounds))
        config.check_limits(safety_break=True)
        errors = np.array([t.compute_error(config) for t in seats])
        cap_error = np.array([t.compute_error(config) for t in caps])
        if max(np.max(np.abs(errors)), np.max(np.abs(cap_error))) > 1e-6 or ratio > 1.00001:
            raise RuntimeError(f"invalid hard-constrained knot at {i} {phase}: rate ratio {ratio}")
        mode = "double" if right[2] <= f.r else "left"
        statics = f.statics(config.q, shoe, mode == "double", rcond=1e-5, effort_weights=effort)
        tau = statics["tau"] if i else f.kp*(f.u0-f.q0[f.rig.qadr])
        for key, value in zip(table, (config.q.copy(), f.ctrl(config.q, tau), tau, mode, phase,
                                      np.stack((f.tip0[0], right)), com_target, shoe, statics["shoe1"][2],
                                      errors, cap_error, ratio, statics["residual"],
                                      config.data.xmat[f.pole[1]].reshape(3, 3)[:, 2].copy())):
            table[key].append(value)
    table = {key: np.asarray(value) for key, value in table.items()}
    raw = table["tau"].copy()
    saturation = np.abs(raw)/f.flim
    peak = saturation.max(axis=1)
    same = (table["mode"][1:-1] == table["mode"][:-2]) & (table["mode"][1:-1] == table["mode"][2:])
    spikes = np.flatnonzero((peak[1:-1] > 1.2) & (peak[:-2] < 1.) & (peak[2:] < 1.) & same)+1
    for i in spikes:
        table["tau"][i] = .5*(raw[i-1]+raw[i+1])
        table["u"][i] = f.ctrl(table["q"][i], table["tau"][i])
    table.update(t=np.arange(len(raw))*TICK, raw_tau=raw, raw_saturation=saturation,
                 saturation=np.abs(table["tau"])/f.flim, smoothed_knots=spikes,
                 actuator_names=np.array([m.actuator(i).name for i in range(m.nu)]),
                 model_sha256=np.array(hashlib.sha256(MODEL.read_bytes()).hexdigest()))
    table["v"] = np.empty((len(raw), m.nv))
    for i in range(len(raw)):
        a, b = max(0, i-1), min(len(raw)-1, i+1)
        mujoco.mj_differentiatePos(m, table["v"][i], (b-a)*TICK, table["q"][a], table["q"][b])
    if shape.velocity_feedforward or shape.torque_cap:
        damping_torque = -m.actuator_biasprm[:, 2] * table["v"][:, f.act_dof]
        requested = table["tau"] + shape.velocity_feedforward*damping_torque
        table["servo_tau_request"] = requested
        if shape.torque_cap:
            requested = np.clip(requested, -f.flim, f.flim)
        table["u"] = np.clip(table["q"][:, f.rig.qadr] + requested/f.kp, f.rig.lo, f.rig.hi)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE/"step-part1")
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mount = json.loads((HERE/"mount-v4.1.json").read_text())
    if mount["model_sha256"] != hashlib.sha256(MODEL.read_bytes()).hexdigest():
        raise RuntimeError("model and mount hash differ")
    f = Ref((mount["qpos"], mount["ctrl"]))
    table = make_reference(f)
    np.savez_compressed(args.out/"step-reference.npz", **table)
    print("reference", len(table["t"]), "knots, max rate ratio", table["velocity_ratio"].max(),
          "peak saturation", table["saturation"].max(), flush=True)
    if not args.reference_only:
        from step_baseline import evaluate
        evaluate(f, table, args.out)


if __name__ == "__main__":
    main()
