"""Twist-resisting grip: a bounded torsional spring-damper between each hand and its pole.

Why (JOURNAL.md, "Pole twist"): the grasp is a point <connect> (palm <-> grip), which transmits no torque about
the pole's long axis. Once a tip leaves the floor nothing holds the pole's twist: in the first lift the right
pole spun about 20 degrees in 60 ms, landed twisted and kept swinging (-30 .. +59 degrees), turning the footrest
under the foot. The closed-loop modes after touchdown were dominated by that twist. A hand wrapped around a
bamboo pole resists twisting; I initially modelled only that (pitch and roll stay free through the
point connect), as equal and opposite torques about the pole's current shaft axis, from the hand-relative twist
measured against the mounted pose (so no preload at mount), capped like a grip's torque limit.

The torque is added in MuJoCo's passive-force callback, so every physics substep and every finite-difference
perturbation used by the LQR linearization recomputes it from the trial state.

Tilt (decision 9): with only the twist held, an airborne pole hangs from the palm point and pendulums:
pressing the shoe onto the footrest just rotated the pole about the palm (tilt at touchdown 12-68 deg, the shoe
never kept load). A wrist also resists bending the pole away from the forearm, so optional "tilt_stiffness",
"tilt_damping" and "tilt_cap" add a bounded spring-damper on the pole's swing (pitch/roll about the palm) relative
to the hand, from the same mounted-pose zero; the cap bounds the norm of the tilt torque.

Enabled per controller: a design JSON with "twist_grip": {"stiffness": k, "damping": c, "cap": tau} turns it
on for every rig built for that controller (LqrStanding reads it), and `configure()` sets it for scripts.
"""

import mujoco
import numpy as np

SIDES = ("left", "right")
CONFIG = None          # {"stiffness": N m/rad, "damping": N m s/rad, "cap": N m} or None
_RIGS = {}             # model address -> list of (hand body, pole body, rest relative rotation, config)


def configure(config):
    """Set the grip used by rigs built from now on (None disables)."""
    global CONFIG
    CONFIG = dict(config) if config else None


def load_model(path):
    """Compile a model with the passive callback switched off. With a Python callback installed, compiling a new
    model fails ("engine error: Python exception raised"): the binding cannot wrap a model that is still being
    compiled when the compiler's forward pass calls back."""
    mujoco.set_mjcb_passive(None)
    try:
        return mujoco.MjModel.from_xml_path(str(path))
    finally:
        if _RIGS:
            mujoco.set_mjcb_passive(_passive)


def attach(rig):
    """Register a rig's model with the current CONFIG, using its mounted pose as the zero-twist reference."""
    m = rig.model
    if CONFIG is None:
        _RIGS.pop(m._address, None)
        return
    d = mujoco.MjData(m)
    d.qpos[:] = rig.initial
    mujoco.mj_kinematics(m, d)
    pairs = []
    for side in SIDES:
        hand = int(m.site_bodyid[m.site(f"{side}_palm").id])
        pole = m.body(f"{side}_pole").id
        rest = d.xmat[hand].reshape(3, 3).T @ d.xmat[pole].reshape(3, 3)
        pairs.append((hand, pole, rest.copy()))
    # Keep a reference to the model: otherwise a freed model's address can be reused by a new model while it is
    # still compiling, and the callback would run on it with this stale entry (seen as a compile-time exception).
    _RIGS[m._address] = (pairs, dict(CONFIG), m)
    mujoco.set_mjcb_passive(_passive)


def twist(m, d, hand, pole, rest):
    """Hand-relative twist of the pole about its shaft (pole local z), rad."""
    rel = d.xmat[hand].reshape(3, 3).T @ d.xmat[pole].reshape(3, 3)
    e = rest.T @ rel  # rotation since mount, in the pole frame
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, e.reshape(-1))
    return 2. * np.arctan2(quat[3], quat[0])


def tilt(m, d, hand, pole, rest):
    """Hand-relative swing of the pole since mount, as a world-frame rotation vector perpendicular to the shaft."""
    rel = d.xmat[hand].reshape(3, 3).T @ d.xmat[pole].reshape(3, 3)
    e = rest.T @ rel
    quat, vec = np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(quat, e.reshape(-1))
    mujoco.mju_quat2Vel(vec, quat, 1.)
    vec[2] = 0.  # pole-frame x/y only: the twist is handled separately
    return d.xmat[pole].reshape(3, 3) @ vec


_vel = np.zeros(6)
_jac = np.zeros((3, 0))


def _passive(m, d):
    entry = _RIGS.get(m._address)
    if entry is None:
        return
    pairs, cfg, owner = entry
    if owner is not m and getattr(owner, "_address", None) != m._address:
        return
    global _jac
    if _jac.shape[1] != m.nv:
        _jac = np.zeros((3, m.nv))
    for hand, pole, rest in pairs:
        axis = d.xmat[pole].reshape(3, 3)[:, 2]
        angle = twist(m, d, hand, pole, rest)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, pole, _vel, 0)
        omega = _vel[:3].copy()
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, hand, _vel, 0)
        omega -= _vel[:3]
        rate = float(omega @ axis)
        tau = float(np.clip(-cfg["stiffness"] * angle - cfg["damping"] * rate, -cfg["cap"], cfg["cap"]))
        torque = tau * axis
        if cfg.get("tilt_stiffness"):
            swing = omega - rate * axis
            bend = -cfg["tilt_stiffness"] * tilt(m, d, hand, pole, rest) - cfg.get("tilt_damping", 0.) * swing
            size = float(np.linalg.norm(bend))
            if size > cfg["tilt_cap"]:
                bend *= cfg["tilt_cap"] / size
            torque = torque + bend
        mujoco.mj_jacBody(m, d, None, _jac, pole)
        d.qfrc_passive[:] += _jac.T @ torque
        mujoco.mj_jacBody(m, d, None, _jac, hand)
        d.qfrc_passive[:] -= _jac.T @ torque
