"""Pose the v4.2 stilt rider by hand: a 3D viewer plus a slider panel with one slider per joint.

python rig/tools/pose_rig.py

Slider panel:
  joint sliders    set each joint angle (degrees, within the joint's limits). While paused, each shoe stays on its
                   stilt: move a leg joint and that side's arm follows to keep the stilt on the shoe; move an arm joint
                   and that side's leg follows (that's a lift). Every slider value is also the joint's motor target,
                   so after Run the motors try to hold the pose.
  Run / Pause      start or freeze physics (it starts paused)
  Reset            back to the mounted pose on the stilts
  Gravity          tick to turn gravity on or off
  Saved states     pick one to jump back to it (the panel opens on your latest saved state)
  Undo / Redo      Ctrl+Z / Ctrl+Y (or Ctrl+Shift+Z) in the panel; Z / Y in the 3D view
  Grab 1-9, 0        select a handle even when it's hidden inside the body (buttons or number keys in the panel);
                   then Ctrl + right-drag in 3D, or nudge it 1 cm per press with the arrow keys in the panel:
                   Left/Right = back/forward, Up/Down = up/down, Shift+Up/Down = sideways
  note + Save      saves the pose in order (rig/walking/v4/owner-poses/pose-NNN.json + .png) with the note and the
                   numbers: joint angles, stilt tilts, tip positions, centre of mass vs tips, shoe-stilt gap
3D viewer: drag to orbit, right-drag to pan, scroll to zoom; Ctrl + right-drag on a body pushes it while running.
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")     # offscreen screenshots; the viewer window uses its own GL

import json
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import ttk

import mujoco
import mujoco.viewer
import numpy as np

RIG = Path(__file__).resolve().parents[1]
MODEL = RIG / "takeuma_v4.2.xml"
MOUNT = RIG / "walking" / "v4" / "mount-v4.2.json"
SAVE_DIR = RIG / "walking" / "v4" / "owner-poses"
ARM = ["shoulder_roll", "shoulder_pitch", "elbow", "wrist_pitch", "wrist_roll"]
LEG = ["hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll"]


class Loop:
    """Keeps each shoe on its stilt while posing (the pole hangs off the hand; the shoe is welded to the pole)."""

    def __init__(self, m, d):
        self.m = m
        self.foot = [m.body(f"{s}_foot").id for s in ("left", "right")]
        self.pole = [m.body(f"{s}_pole").id for s in ("left", "right")]
        self.rel = []
        for f, p in zip(self.foot, self.pole):        # shoe pose in the pole frame at the mounted pose
            R = d.xmat[p].reshape(3, 3)
            q = np.zeros(4); mujoco.mju_negQuat(q, d.xquat[p])
            qr = np.zeros(4); mujoco.mju_mulQuat(qr, q, d.xquat[f])
            self.rel.append((R.T @ (d.xpos[f] - d.xpos[p]), qr))
        self.dofs = {}
        self.blocked = ""
        for i, s in enumerate(("left", "right")):
            for group, names in (("arm", ARM), ("leg", LEG)):
                self.dofs[(i, group)] = [m.jnt_dofadr[m.joint(f"{s}_{n}").id] for n in names]

    def move(self, d, j, q, step_deg=1.0):
        """Set joint j to q in small steps, re-closing that side's shoe-stilt loop after each step."""
        m = self.m
        name = m.joint(j).name
        side = 0 if name.startswith("left") else 1
        follower = "arm" if name.split("_", 1)[1] in LEG else "leg"
        a = m.jnt_qposadr[j]
        q0 = float(d.qpos[a])
        n = max(1, int(np.ceil(abs(q - q0) / np.radians(step_deg))))
        self.blocked = ""
        e = self.residual(d, side)[0]
        for k in range(1, n + 1):
            keep = d.qpos.copy()
            d.qpos[a] = q0 + (q - q0) * k / n
            e = self.solve(d, side, follower)
            if np.linalg.norm(e[:3]) > 3e-3 or np.linalg.norm(e[3:]) > np.radians(2):
                # the follower limb can't keep the shoe on the stilt any further: stop at the last reachable step
                d.qpos[:] = keep
                mujoco.mj_forward(m, d)
                e = self.residual(d, side)[0]
                stuck = [m.joint(f"{('left', 'right')[side]}_{n_}").name
                         for n_ in (ARM if follower == "arm" else LEG)
                         if m.jnt_limited[m.joint(f"{('left', 'right')[side]}_{n_}").id]
                         and min(abs(d.qpos[m.jnt_qposadr[m.joint(f"{('left', 'right')[side]}_{n_}").id]]
                                     - m.jnt_range[m.joint(f"{('left', 'right')[side]}_{n_}").id])) < np.radians(1.5)]
                self.blocked = (f"{name} stopped at {np.degrees(d.qpos[a]):.1f} deg: the stilt can't follow"
                                + (f" ({', '.join(stuck)} at its limit)" if stuck else ""))
                break
        return e

    def residual(self, d, side):
        f, p = self.foot[side], self.pole[side]
        relp, relq = self.rel[side]
        target = d.xpos[p] + d.xmat[p].reshape(3, 3) @ relp
        qt = np.zeros(4); mujoco.mju_mulQuat(qt, d.xquat[p], relq)
        qf = np.zeros(4); mujoco.mju_negQuat(qf, d.xquat[f])
        qe = np.zeros(4); mujoco.mju_mulQuat(qe, qt, qf)
        rot = np.zeros(3); mujoco.mju_quat2Vel(rot, qe, 1.)
        return np.concatenate([target - d.xpos[f], rot]), target

    def solve(self, d, side, group, iters=40):
        m = self.m
        dofs = self.dofs[(side, group)]
        jnt = [int(np.where(m.jnt_dofadr == a)[0][0]) for a in dofs]
        for _ in range(iters):
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            e, target = self.residual(d, side)
            if np.linalg.norm(e[:3]) < 2e-4 and np.linalg.norm(e[3:]) < 2e-3:
                break
            jp1 = np.zeros((3, m.nv)); jr1 = np.zeros((3, m.nv)); jp2 = np.zeros((3, m.nv)); jr2 = np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, jp1, jr1, target, self.pole[side])
            mujoco.mj_jac(m, d, jp2, jr2, d.xpos[self.foot[side]], self.foot[side])
            J = np.vstack([jp1 - jp2, jr1 - jr2])[:, dofs]
            W = np.diag([1, 1, 1, .3, .3, .3])                 # positions matter more than small twists
            A = J.T @ W @ J + 1e-4 * np.eye(len(dofs))
            dq = -np.linalg.solve(A, J.T @ W @ e)
            for j, step in zip(jnt, np.clip(dq, -.2, .2)):
                a = m.jnt_qposadr[j]
                d.qpos[a] += step
                if m.jnt_limited[j]:
                    d.qpos[a] = np.clip(d.qpos[a], *m.jnt_range[j])
        mujoco.mj_forward(m, d)
        return self.residual(d, side)[0]


# Grab handles: name -> (body, local point, colour, weight when held still)
HANDLES = {
    "pelvis":      ("rider",      (0., 0., 0.),    (.95, .75, .10, .9), .1),     # between the two hip joints
    "chest":       ("rider",      (0., 0., .34),   (1., .60, .20, .9), .03),     # drag with the pelvis held = bend at the hips
    "head":        ("rider",      (.013, 0., .62), (.95, .45, .10, .9), .05),
    "left_tip":    ("left_pole",  None,            (.20, .60, 1., .9), 3e3),
    "right_tip":   ("right_pole", None,            (.20, .90, .40, .9), 3e3),
    "left_hand":   ("left_pole",  (0., 0., 0.),    (.20, .60, 1., .9), 0.),
    "right_hand":  ("right_pole", (0., 0., 0.),    (.20, .90, .40, .9), 0.),
    "left_knee":   ("left_shin",  (0., 0., 0.),    (.60, .80, 1., .9), 0.),
    "right_knee":  ("right_shin", (0., 0., 0.),    (.60, 1., .70, .9), 0.),
    "left_elbow":  ("left_forearm",  (0., 0., 0.), (.75, .55, 1., .9), 0.),
    "right_elbow": ("right_forearm", (0., 0., 0.), (.55, 1., .85, .9), 0.),
    "left_ankle":  ("left_foot",  (0., 0., 0.),    (.40, .40, 1., .9), 0.),
    "right_ankle": ("right_foot", (0., 0., 0.),    (.30, .80, .30, .9), 0.),
}
FLOOR_TIP_Z = .023


def add_handles(spec, m_plain):
    """Add one draggable marker (mocap body, no collisions) per handle to the tool's own copy of the model."""
    for name, (body, local, rgba, _) in HANDLES.items():
        b = spec.worldbody.add_body(name=f"handle_{name}", mocap=True)
        b.add_geom(name=f"handle_{name}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[.05, 0, 0], rgba=list(rgba),
                   contype=0, conaffinity=0, density=0)


def handle_local(m, name):
    body, local, _, _ = HANDLES[name]
    if local is None:                                   # the stilt tip
        return np.array(m.geom_pos[m.geom(name).id])
    return np.array(local)


def effector(m, d, name):
    b = m.body(HANDLES[name][0]).id
    return d.xpos[b] + d.xmat[b].reshape(3, 3) @ handle_local(m, name)


SETTINGS = {"planar": True}          # "No turning": keep poses in the forward-back plane
TWIST = ("hip_yaw", "hip_roll", "ankle_roll", "shoulder_roll", "wrist_roll")


def extra_damping(m):
    """Resistance to turning and sideways motion (root yaw/roll, sideways slide, twist joints) in 'No turning' mode."""
    damp = np.zeros(m.nv)
    if SETTINGS["planar"]:
        damp[1] = 1e2                    # sideways slide of the body
        damp[3] = damp[5] = 1e3          # body roll and yaw (spinning around)
        for j in range(m.njnt):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and m.joint(j).name.split("_", 1)[1] in TWIST:
                damp[m.jnt_dofadr[j]] = 10.
    return damp


def floor_ok(m, d, tip_slack=.006, body_slack=.005):
    """False if anything is pushed into the floor: a stilt tip more than 6 mm (it rests ~3 mm in), any other part 5 mm."""
    floor = m.geom("floor").id
    tips = {m.geom("left_tip").id, m.geom("right_tip").id}
    for c in d.contact[:d.ncon]:
        if floor in (c.geom1, c.geom2):
            other = c.geom2 if c.geom1 == floor else c.geom1
            if m.body(m.geom_bodyid[other]).name.startswith("handle_"):
                continue
            if c.dist < -(tip_slack if other in tips else body_slack):
                return False
    return True


def ik_solve(m, d, loop, tasks, iters=8, weld_cleanup=True):
    """Whole-body pose solve: both shoes stay welded to their stilts (hard), then every task
    (body, local point, target, weight) pulls its point toward its target. Joints move first; the floating body
    moves only when it has to. Steps are clamped so nothing can fly off."""
    damp = np.full(m.nv, 1e-3)
    damp[:6] = 5e-2
    damp += extra_damping(m)
    for _ in range(iters):
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        rows, rhs, w = [], [], []
        for side in range(2):
            e, tgt = loop.residual(d, side)
            jp1 = np.zeros((3, m.nv)); jr1 = np.zeros((3, m.nv)); jp2 = np.zeros((3, m.nv)); jr2 = np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, jp1, jr1, tgt, loop.pole[side])
            mujoco.mj_jac(m, d, jp2, jr2, d.xpos[loop.foot[side]], loop.foot[side])
            rows += [jp1 - jp2, jr1 - jr2]; rhs += [-e[:3], -e[3:]]; w += [1e4] * 3 + [3e3] * 3
        for body, local, target, weight in tasks:
            if weight <= 0:
                continue
            point = d.xpos[body] + d.xmat[body].reshape(3, 3) @ local
            err = target - point
            n = np.linalg.norm(err)
            if n > .01:
                err *= .01 / n
            jp = np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, jp, None, point, body)
            rows.append(jp); rhs.append(err); w += [weight] * 3
        A = np.vstack(rows); b = np.concatenate(rhs); W = np.asarray(w)
        dq = np.linalg.solve(A.T @ (W[:, None] * A) + np.diag(damp), A.T @ (W * b))
        if not np.all(np.isfinite(dq)):
            break
        # scale the whole step (keeps the weld-consistent direction): body <= 1 cm / ~1 deg, joints <= ~3 deg
        scale = min(1., .01 / (np.abs(dq[:3]).max() + 1e-12), .02 / (np.abs(dq[3:6]).max() + 1e-12),
                    .05 / (np.abs(dq[6:]).max() + 1e-12))
        mujoco.mj_integratePos(m, d.qpos, dq * scale, 1.)
        for j in range(m.njnt):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and m.jnt_limited[j]:
                a = m.jnt_qposadr[j]
                d.qpos[a] = np.clip(d.qpos[a], *m.jnt_range[j])
    if tasks and weld_cleanup:
        ik_solve(m, d, loop, [], iters=4, weld_cleanup=False)   # close the shoe-stilt welds exactly
        return
    mujoco.mj_forward(m, d)


def drag_solve(m, d, loop, body, localpos, target, pins, iters=8):
    """Drag any body point (no handle); pinned tips stay put."""
    tasks = [(m.body(HANDLES[f"{('left', 'right')[side]}_tip"][0]).id,
              handle_local(m, f"{('left', 'right')[side]}_tip"), pin, 3e3) for side, pin in pins.items()]
    tasks.append((body, np.asarray(localpos), np.asarray(target), 1.))
    ik_solve(m, d, loop, tasks, iters)


def numbers(m, d, loop):
    out = {"joints_deg": {}, "poles": {}, "com": [round(float(x), 4) for x in d.subtree_com[m.body("rider").id]]}
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            out["joints_deg"][m.joint(j).name] = round(float(np.degrees(d.qpos[m.jnt_qposadr[j]])), 2)
    com = d.subtree_com[m.body("rider").id]
    for i, s in enumerate(("left", "right")):
        ax = d.xmat[loop.pole[i]].reshape(3, 3)[:, 2]
        tip = d.geom_xpos[m.geom(f"{s}_tip").id]
        e = loop.residual(d, i)[0]
        out["poles"][s] = {
            "lean_forward_deg": round(float(np.degrees(np.arctan2(ax[0], ax[2]))), 2),   # + = top ahead of tip
            "lean_sideways_deg": round(float(np.degrees(np.arctan2(ax[1], ax[2]))), 2),
            "tip_xyz": [round(float(x), 4) for x in tip],
            "tip_on_ground": bool(tip[2] < .03),
            "com_ahead_of_tip_m": round(float(com[0] - tip[0]), 4),
            "shoe_stilt_gap_mm": round(1000 * float(np.linalg.norm(e[:3])), 2),
        }
    out["tips_right_minus_left_x_m"] = round(out["poles"]["right"]["tip_xyz"][0] - out["poles"]["left"]["tip_xyz"][0], 4)
    return out


def main():
    mount = json.loads(MOUNT.read_text())
    spec = mujoco.MjSpec.from_file(str(MODEL))
    add_handles(spec, None)
    spec.add_key(name="mounted", qpos=mount["qpos"], ctrl=mount["ctrl"])
    m = spec.compile()
    handle_of = {m.body(f"handle_{n}").id: n for n in HANDLES}          # handle body id -> handle name
    hbody = {n: m.body(HANDLES[n][0]).id for n in HANDLES}
    hlocal = {n: handle_local(m, n) for n in HANDLES}
    hmocap = {n: m.body_mocapid[m.body(f"handle_{n}").id] for n in HANDLES}

    def snap_handles(skip=None):
        for n in HANDLES:
            if n != skip:
                d.mocap_pos[hmocap[n]] = effector(m, d, n)
    d = mujoco.MjData(m)
    g0 = m.opt.gravity.copy()
    mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
    loop = Loop(m, d)
    snap_handles(); mujoco.mj_forward(m, d)
    renderer = mujoco.Renderer(m, 720, 960)

    joints = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    act_of = {int(m.actuator_trnid[a, 0]): a for a in range(m.nu) if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT}
    state = {"paused": True, "syncing": False}

    root = tk.Tk()
    root.title("Takeuma rig: joint sliders")
    bar = tk.Frame(root); bar.pack(fill="x")
    run_btn = tk.Button(bar, width=8); run_btn.pack(side="left", padx=4, pady=4)
    grav = tk.BooleanVar(value=True)
    pin_tips = tk.BooleanVar(value=True)
    states_bar = tk.Frame(root); states_bar.pack(fill="x")
    tk.Label(states_bar, text="Saved states:").pack(side="left", padx=4)
    states_cb = ttk.Combobox(states_bar, state="readonly", width=40); states_cb.pack(side="left", padx=4, pady=4)
    save_bar = tk.Frame(root); save_bar.pack(fill="x")
    tk.Label(save_bar, text="Note:").pack(side="left", padx=4)
    note = tk.Entry(save_bar, width=30); note.pack(side="left", padx=4, pady=4)
    saved_lbl = tk.Label(save_bar, text="", fg="#2a7"); saved_lbl.pack(side="right", padx=4)
    hist = {"stack": [], "i": -1, "last": (None, 0.)}      # undo history of (qpos, ctrl)
    pending_select = []
    grab_bar = tk.Frame(root); grab_bar.pack(fill="x")
    tk.Label(grab_bar, text="Grab:").pack(side="left", padx=4)
    grab_bar2 = tk.Frame(root); grab_bar2.pack(fill="x")
    tk.Label(grab_bar2, text="          ").pack(side="left", padx=4)
    gap_lbl = tk.Label(root, text="", anchor="w"); gap_lbl.pack(fill="x", padx=6)
    body = tk.Frame(root); body.pack(fill="both", expand=True)
    sliders = {}
    viewer = {}
    drag = {}
    shown = {}

    def set_label():
        run_btn.config(text="Pause" if not state["paused"] else "Run")

    def toggle():
        state["paused"] = not state["paused"]; set_label()

    def sync_ctrl():
        for j, a in act_of.items():
            q = d.qpos[m.jnt_qposadr[j]]
            lo, hi = m.actuator_ctrlrange[a]
            d.ctrl[a] = float(np.clip(q, lo, hi)) if m.actuator_ctrllimited[a] else q

    def pull_sliders():
        for j, s in sliders.items():
            val = round(float(np.degrees(d.qpos[m.jnt_qposadr[j]])) * 2) / 2     # the slider's 0.5 deg grid
            shown[j] = val
            s.set(val)
        gaps = [1000 * np.linalg.norm(loop.residual(d, i)[0][:3]) for i in range(2)]
        gap_lbl.config(text=f"shoe-stilt gap: left {gaps[0]:.1f} mm, right {gaps[1]:.1f} mm"
                            + ("   (out of reach: the follower joints hit their limits)" if max(gaps) > 5 else ""))

    def handle_step(name, target, hold, base0):
        """One solver step pulling handle `name` toward target while the other handles hold still."""
        if name.endswith("_tip"):
            cur = effector(m, d, name)
            if cur[2] <= FLOOR_TIP_Z + .002 and target[2] <= FLOOR_TIP_Z + .002:
                target = np.array([cur[0], cur[1], FLOOR_TIP_Z])   # pushed into the floor: it sticks, no sliding
        d.mocap_pos[hmocap[name]] = target
        tasks = []
        for n, (_, _, _, wt) in HANDLES.items():
            if n == name:
                tasks.append((hbody[n], hlocal[n], target, 10.))
            elif n.endswith("_tip") and not pin_tips.get():
                continue
            else:
                tasks.append((hbody[n], hlocal[n], hold[n], wt))
        d.qvel[:] = 0
        before = d.qpos.copy()
        dist0 = np.linalg.norm(target - effector(m, d, name))
        ik_solve(m, d, loop, tasks, iters=3)
        if (max(np.linalg.norm(loop.residual(d, i)[0][:3]) for i in range(2)) > 5e-3
                or not floor_ok(m, d)
                or np.linalg.norm(target - effector(m, d, name)) > dist0 + 1e-4
                or not np.all(np.isfinite(d.qpos))
                or np.linalg.norm(d.qpos[:3] - base0[:3]) > .8):
            d.qpos[:] = before; mujoco.mj_forward(m, d)       # never leave a shoe off its stilt
            return False
        return True

    selected = {"name": None}
    grab_btns = {}

    def select_handle(name):
        selected["name"] = name
        for n, btn in grab_btns.items():
            btn.config(relief="sunken" if n == name else "raised")
        pending_select.append(name)               # applied to the 3D view's selection on its next frame
        saved_lbl.config(text=f"selected {name.replace('_', ' ')}: Ctrl + right-drag in 3D, or arrow keys here")

    def nudge(dx, dy, dz):
        if SETTINGS["planar"]:
            dy = 0.
        name = selected["name"]
        if name is None or not state["paused"]:
            return
        start = effector(m, d, name)
        target = start + np.array([dx, dy, dz])
        if name.endswith("_tip"):
            target[2] = max(target[2], FLOOR_TIP_Z)
        hold = {n: effector(m, d, n) for n in HANDLES}
        base0 = d.qpos[:7].copy()
        with viewer["v"].lock():
            for _ in range(40):
                if not handle_step(name, target, hold, base0):
                    break
                if np.linalg.norm(target - effector(m, d, name)) < 5e-4:
                    break
            snap_handles(); mujoco.mj_forward(m, d)
        sync_ctrl(); pull_sliders(); push(tag=("nudge", name))

    def push(tag=None):
        """Record the current pose for undo. Quick repeats of the same slider merge into one step."""
        now = time.time()
        snap = (d.qpos.copy(), d.ctrl.copy())
        last_tag, last_t = hist["last"]
        if tag is not None and tag == last_tag and now - last_t < .8 and hist["i"] >= 0:
            hist["stack"][hist["i"]] = snap
        else:
            del hist["stack"][hist["i"] + 1:]
            hist["stack"].append(snap); hist["i"] += 1
            del hist["stack"][:-300]; hist["i"] = len(hist["stack"]) - 1
        hist["last"] = (tag, now)

    def apply(qpos, ctrl):
        d.qpos[:] = qpos; d.ctrl[:] = ctrl; d.qvel[:] = 0
        mujoco.mj_forward(m, d); snap_handles(); mujoco.mj_forward(m, d); pull_sliders()

    def undo(*_):
        if hist["i"] > 0:
            hist["i"] -= 1; apply(*hist["stack"][hist["i"]]); hist["last"] = (None, 0.)
            saved_lbl.config(text=f"undo ({hist['i']}/{len(hist['stack']) - 1})")

    def redo(*_):
        if hist["i"] < len(hist["stack"]) - 1:
            hist["i"] += 1; apply(*hist["stack"][hist["i"]]); hist["last"] = (None, 0.)
            saved_lbl.config(text=f"redo ({hist['i']}/{len(hist['stack']) - 1})")

    def saved_states():
        out = []
        for f in sorted(SAVE_DIR.glob("pose-*.json")):
            try:
                rec = json.loads(f.read_text())
            except Exception:
                continue
            broken = max(v["shoe_stilt_gap_mm"] for v in rec["poles"].values()) > 5
            out.append((f"{rec['index']:03d}  {rec['note']}" + ("  (broken: shoe off stilt)" if broken else ""), rec, broken))
        return out

    def refresh_states(select_last=False):
        items = saved_states()
        states_cb["values"] = [label for label, _, _ in items]
        if select_last and items:
            states_cb.current(len(items) - 1)
        return items

    def load_state(*_):
        items = saved_states()
        k = states_cb.current()
        if 0 <= k < len(items):
            state["paused"] = True; set_label()
            apply(np.array(items[k][1]["qpos"]), np.array(items[k][1]["ctrl"]))
            push()
            note.delete(0, "end")
            saved_lbl.config(text=f"loaded {items[k][0][:3]}")

    def reset():
        mujoco.mj_resetDataKeyframe(m, d, 0); snap_handles(); mujoco.mj_forward(m, d); pull_sliders(); push()

    def on_slide(j, val):
        # Tk calls this later for values the panel set itself; only a real hand move differs from what we showed
        if abs(float(val) - shown.get(j, 1e9)) < .26:
            return
        shown[j] = float(val)
        q = np.radians(float(val))
        if state["paused"]:
            d.qvel[:] = 0
            before = d.qpos.copy()
            loop.move(d, j, q)
            snap_handles()
            mujoco.mj_forward(m, d)
            if max(np.linalg.norm(loop.residual(d, i)[0][:3]) for i in range(2)) > 5e-3 or not floor_ok(m, d):
                d.qpos[:] = before; mujoco.mj_forward(m, d)        # never leave a shoe off its stilt
            sync_ctrl()
            pull_sliders()
            push(tag=("slider", j))
            if loop.blocked:
                gap_lbl.config(text=loop.blocked, fg="#c33")
            else:
                gap_lbl.config(fg="black")
        elif j in act_of:
            a = act_of[j]
            lo, hi = m.actuator_ctrlrange[a]
            d.ctrl[a] = float(np.clip(q, lo, hi)) if m.actuator_ctrllimited[a] else q

    def on_gravity():
        m.opt.gravity[:] = g0 if grav.get() else 0.

    def save():
        SAVE_DIR.mkdir(parents=True, exist_ok=True)
        n = max([int(f.stem.split("-")[1]) for f in SAVE_DIR.glob("pose-*.json")] + [0]) + 1
        stem = SAVE_DIR / f"pose-{n:03d}"
        rec = {"index": n, "note": note.get().strip() or f"state {n}", "saved": datetime.now().isoformat(timespec="seconds"),
               "paused": state["paused"], "gravity": bool(grav.get()), "sim_time_s": round(float(d.time), 3),
               **numbers(m, d, loop), "qpos": d.qpos.tolist(), "ctrl": d.ctrl.tolist(), "model": MODEL.name}
        stem.with_suffix(".json").write_text(json.dumps(rec, indent=1))
        try:
            cam = viewer["v"].cam if "v" in viewer else -1
            renderer.update_scene(d, camera=cam)
            from PIL import Image
            Image.fromarray(renderer.render()).save(stem.with_suffix(".png"))
        except Exception as exc:                     # the numbers matter more than the picture
            print("screenshot failed:", exc, flush=True)
        saved_lbl.config(text=f"saved pose-{n:03d}")
        note.delete(0, "end")
        refresh_states(select_last=True)

    run_btn.config(command=toggle)
    tk.Button(bar, text="Reset", width=8, command=reset).pack(side="left", padx=4)
    tk.Checkbutton(bar, text="Gravity", variable=grav, command=on_gravity).pack(side="left", padx=8)
    tk.Checkbutton(bar, text="Keep planted tips fixed", variable=pin_tips).pack(side="left", padx=8)
    see = tk.BooleanVar(value=True)
    body_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] != 0 and not m.body(m.geom_bodyid[g]).name.startswith("handle_")]
    alpha0 = {g: float(m.geom_rgba[g][3]) for g in body_geoms}

    def on_see():
        for g in body_geoms:
            m.geom_rgba[g][3] = .35 if see.get() else alpha0[g]

    tk.Checkbutton(bar, text="See-through body", variable=see, command=on_see).pack(side="left", padx=8)
    planar = tk.BooleanVar(value=True)
    tk.Checkbutton(bar, text="No turning", variable=planar,
                   command=lambda: SETTINGS.update(planar=bool(planar.get()))).pack(side="left", padx=8)
    on_see()
    tk.Label(root, text="3D view handles (coloured balls): double-click one, then Ctrl + right-drag it. Yellow = pelvis (between the hips), "
                        "orange = head (tilts the body), blue/green = left/right stilt tip, hand (stilt top) and knee. "
                        "Other handles hold still while you drag one. Running: Ctrl + right-drag pushes the body.", anchor="w", justify="left",
             wraplength=540, fg="#555").pack(fill="x", padx=6)
    tk.Button(save_bar, text="Save state", command=save).pack(side="left", padx=4)
    tk.Button(bar, text="Undo", width=6, command=undo).pack(side="left", padx=2)
    tk.Button(bar, text="Redo", width=6, command=redo).pack(side="left", padx=2)
    states_cb.bind("<<ComboboxSelected>>", load_state)

    def delete_state():
        items = saved_states()
        k = states_cb.current()
        if not 0 <= k < len(items):
            return
        label = items[k][0]
        from tkinter import messagebox
        if not messagebox.askyesno("Delete state", f"Delete saved state\n\n{label}?\n\n(It's moved to owner-poses/deleted/, "
                                                   "so it can be recovered.)"):
            return
        trash = SAVE_DIR / "deleted"; trash.mkdir(exist_ok=True)
        stem = SAVE_DIR / f"pose-{items[k][1]['index']:03d}"
        for ext in (".json", ".png"):
            f = stem.with_suffix(ext)
            if f.exists():
                f.rename(trash / f.name)
        refresh_states(); states_cb.set("")
        saved_lbl.config(text=f"deleted {label[:3]}")

    tk.Button(states_bar, text="Delete", command=delete_state).pack(side="left", padx=4)
    short = {"pelvis": "pelvis", "chest": "chest", "head": "head", "left_tip": "L tip", "right_tip": "R tip", "left_hand": "L top",
             "right_hand": "R top", "left_knee": "L knee", "right_knee": "R knee", "left_elbow": "L elbow",
             "right_elbow": "R elbow", "left_ankle": "L ankle", "right_ankle": "R ankle"}
    for k, n in enumerate(HANDLES, 1):
        b = tk.Button(grab_bar if k <= 6 else grab_bar2, text=(f"{k % 10} " if k <= 10 else "") + short[n], command=lambda n=n: select_handle(n), padx=3)
        b.pack(side="left", padx=1, pady=2)
        grab_btns[n] = b
        if k <= 10:
            root.bind_all(str(k % 10), lambda e, n=n: select_handle(n) if not isinstance(e.widget, tk.Entry) else None)
    step = .01
    for seq, dv in (("<Left>", (-step, 0, 0)), ("<Right>", (step, 0, 0)), ("<Up>", (0, 0, step)), ("<Down>", (0, 0, -step)),
                    ("<Shift-Up>", (0, step, 0)), ("<Shift-Down>", (0, -step, 0))):
        root.bind_all(seq, lambda e, dv=dv: None if isinstance(e.widget, (tk.Entry, ttk.Combobox, tk.Scale)) else nudge(*dv))
    for seq, fn in (("<Control-z>", undo), ("<Control-Z>", redo), ("<Control-y>", redo), ("<Control-Shift-z>", redo),
                    ("<Control-Shift-Z>", redo)):
        root.bind_all(seq, fn)

    sides = {"left": tk.LabelFrame(body, text="left"), "right": tk.LabelFrame(body, text="right")}
    for f in sides.values():
        f.pack(side="left", fill="both", padx=4, pady=4)
    for j in joints:
        name = m.joint(j).name
        side = "left" if name.startswith("left") else "right"
        lo, hi = (np.degrees(m.jnt_range[j]) if m.jnt_limited[j] else (-180., 180.))
        s = tk.Scale(sides[side], label=name.split("_", 1)[1], from_=float(lo), to=float(hi), resolution=0.5,
                     orient="horizontal", length=260, command=lambda v, j=j: on_slide(j, v))
        s.pack(fill="x")
        sliders[j] = s

    reset(); set_label()
    items = refresh_states()
    good = [k for k, (_, _, broken) in enumerate(items) if not broken]
    if good:                                        # continue from where you left off
        states_cb.current(good[-1]); load_state()
    keyq = []

    def on_key(key):                                # 3D view: Z = undo, Y = redo (runs on the viewer's thread)
        if key in (90, 89):
            keyq.append(key)

    with mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False, key_callback=on_key) as v:
        viewer["v"] = v
        frame = 1 / 60

        def tick():
            if not v.is_running():
                root.destroy(); return
            t0 = time.time()
            ended = False
            reset_note = False
            with v.lock():
                pert = v.perturb
                while pending_select:
                    n_ = pending_select.pop(0)
                    pert.select = m.body(f"handle_{n_}").id
                    pert.skinselect = -1
                grabbing = bool(pert.active) and pert.select > 0
                if state["paused"]:
                    if grabbing and int(pert.select) in handle_of and int(pert.active) & 1:
                        # Blender-style handle: the held handle follows the mouse, every other handle holds still
                        name = handle_of[int(pert.select)]
                        if not drag.get("on") or drag.get("handle") != name:
                            drag.update(on=True, handle=name, body=None, ref0=np.array(pert.refpos),
                                        start=effector(m, d, name), base0=d.qpos[:7].copy(),
                                        hold={n: effector(m, d, n) for n in HANDLES})
                        move = np.array(pert.refpos) - drag["ref0"]
                        if SETTINGS["planar"]:
                            move[1] = 0.                       # no sideways in No-turning mode
                        if np.all(np.isfinite(move)):
                            nrm = np.linalg.norm(move)
                            if nrm > .8:
                                move *= .8 / nrm
                            target = drag["start"] + move
                            if name.endswith("_tip"):
                                target[2] = max(target[2], FLOOR_TIP_Z)        # tips can't go into the floor
                            handle_step(name, target, drag["hold"], drag["base0"])
                            snap_handles(skip=name)
                    elif grabbing and int(pert.select) not in handle_of:
                        b = int(pert.select)
                        lp = np.array(pert.localpos)
                        grab = d.xpos[b] + d.xmat[b].reshape(3, 3) @ lp
                        if not drag.get("on") or drag.get("body") != b:
                            tips = [m.geom(f"{s_}_tip").id for s_ in ("left", "right")]
                            drag.update(on=True, body=b, grab0=grab.copy(), ref0=np.array(pert.refpos),
                                        base0=d.qpos[:7].copy(),
                                        pins=({i: d.geom_xpos[g].copy() for i, g in enumerate(tips)
                                               if d.geom_xpos[g][2] < .03} if pin_tips.get() else {}))
                        # follow how far the mouse moved since the grab, never an absolute point; at most 0.6 m
                        move = np.array(pert.refpos) - drag["ref0"]
                        if SETTINGS["planar"]:
                            move[1] = 0.                       # no sideways in No-turning mode
                        if np.all(np.isfinite(move)) and int(pert.active) & 1:
                            nrm = np.linalg.norm(move)
                            if nrm > .6:
                                move *= .6 / nrm
                            d.qvel[:] = 0
                            before = d.qpos.copy()
                            drag_solve(m, d, loop, b, lp, drag["grab0"] + move, drag["pins"], iters=3)
                            if max(np.linalg.norm(loop.residual(d, i)[0][:3]) for i in range(2)) > 5e-3 or not floor_ok(m, d):
                                d.qpos[:] = before; mujoco.mj_forward(m, d)   # never leave a shoe off its stilt
                            # safety: the body may not wander more than 0.6 m from where the drag started
                            if (not np.all(np.isfinite(d.qpos))
                                    or np.linalg.norm(d.qpos[:3] - drag["base0"][:3]) > .6):
                                d.qpos[:7] = drag["base0"]
                                mujoco.mj_forward(m, d)
                    else:
                        ended = drag.get("on", False)
                        drag["on"] = False
                        snap_handles()
                        mujoco.mj_forward(m, d)
                else:
                    drag["on"] = False
                    d.xfrc_applied[:] = 0
                    if grabbing:
                        mujoco.mjv_applyPerturbForce(m, d, pert)
                    for _ in range(max(1, round(frame / m.opt.timestep))):
                        mujoco.mj_step(m, d)
                    snap_handles()
                    # safety: if the physics blows up or he's flung away, go back to the mounted pose and pause
                    if not np.all(np.isfinite(d.qpos)) or np.linalg.norm(d.qpos[:2] - np.array(mount["qpos"][:2])) > 3:
                        mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
                        state["paused"] = True; set_label(); reset_note = True
            if ended:
                sync_ctrl(); pull_sliders(); push()
            while keyq:
                undo() if keyq.pop(0) == 90 else redo()
            if reset_note:
                pull_sliders(); gap_lbl.config(text="He was flung away; reset to the mounted pose and paused.", fg="#c33")
            v.sync()
            root.after(max(1, int(1000 * (frame - (time.time() - t0)))), tick)

        root.protocol("WM_DELETE_WINDOW", lambda: (v.close(), root.destroy()))
        root.after(10, tick)
        root.mainloop()


if __name__ == "__main__":
    main()
