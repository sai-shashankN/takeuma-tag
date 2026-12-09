"""Solve the v3.1 mount geometry (footrest blocks, rubber caps), keeping the v2 arm pose.

Unknowns: hip pitch and ankle pitch. The pole line passes through the palm and TOE_GAP ahead of the toe at sole
height; its tilt follows. Conditions: shoes level; whole-system CoM (rider + both poles) over the caps' actual
support points (lowest point of the rotated ellipsoid). Prints POSE, MOUNT_TILT and the footrest block pose in the
pole frame (front end FRONT ahead of the shaft axis, block level, top PRELOAD above the sole so the foot is seated)."""
import itertools, math, sys
from pathlib import Path
import mujoco, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import standing_reset as sr

TOE_GAP = .0204                    # v3.3 foot brace: toe 0.1 mm clear of the leaning shaft at the mount (no preloaded toe contact at t=0)
FRONT, HALF = .055, np.array([.125, .055, .020])   # block: 250 mm long, shaft 55 mm behind its front end
PRELOAD = .0003                    # block top 0.3 mm above the sole: the foot starts seated
UNKNOWN = [1, 3]
rig = sr.Standing(); m, d = rig.model, rig.data
shoe, palm, body = m.geom("left_shoe").id, rig.palms[0], rig.body
pole = m.body("left_pole").id
rider_mass, pole_mass = m.body_subtreemass[body], m.body_subtreemass[pole]

def rot(t):
    return np.array([[math.cos(t), 0., math.sin(t)], [0., 1., 0.], [-math.sin(t), 0., math.cos(t)]])

def geometry(pose):
    d.qpos[:] = 0; d.qpos[3] = 1; d.qpos[2] = 1.35
    d.qpos[rig.joints] = np.r_[pose, sr.MIRROR * pose]
    mujoco.mj_forward(m, d)
    R, c, s = d.geom_xmat[shoe].reshape(3, 3), d.geom_xpos[shoe], m.geom_size[shoe]
    corners = np.array([c + R @ (np.array(g) * s) for g in itertools.product((-1, 1), repeat=3)])
    P = d.site_xpos[palm].copy()
    toe, sole = corners[:, 0].max(), corners[:, 2].min()
    theta = math.atan2(P[0] - toe - TOE_GAP, P[2] - sole)
    support = P + sr.cap_support(m, theta)
    pole_com = P + rot(theta) @ m.body_ipos[pole]
    com = (rider_mass * d.subtree_com[body][0] + 2 * pole_mass * pole_com[0]) / (rider_mass + 2 * pole_mass)
    return R, P, toe, sole, theta, support, com

def residual(pose):
    R, P, toe, sole, theta, support, com = geometry(pose)
    return np.array([R[2, 0], com - support[0]])

pose = sr.POSE.copy()
for it in range(60):
    r = residual(pose)
    if np.abs(r).max() < 1e-7:
        break
    J = np.column_stack([(residual(np.where(np.arange(8) == k, pose + 1e-6, pose)) - r) / 1e-6 for k in UNKNOWN])
    pose[UNKNOWN] -= np.clip(np.linalg.lstsq(J, r, rcond=None)[0], -.05, .05)
R, P, toe, sole, theta, support, com = geometry(pose)
top = sole + PRELOAD
zc = top - HALF[2]
axis = P + (P[2] - zc) / math.cos(theta) * np.array([-math.sin(theta), 0, -math.cos(theta)])
centre = axis + np.array([FRONT - HALF[0], 0, 0])
local = rot(theta).T @ (centre - P)
lo, hi = m.jnt_range[m.actuator_trnid[:8, 0]].T
shaft_at_sole = P[0] - (P[2] - sole) * math.tan(theta)
print("iterations", it, "residual", np.round(residual(pose), 8))
print("POSE", np.round(pose, 4).tolist(), "within ranges", bool(np.all((pose >= lo) & (pose <= hi))))
print(f"MOUNT_TILT {theta:.4f} rad ({math.degrees(theta):.2f} deg)")
print(f"palm {np.round(P, 3).tolist()}  toe x {toe:.4f}  sole z {sole:.4f}  shaft axis at sole x {shaft_at_sole:.4f}")
print(f"toe to shaft surface {1000 * (shaft_at_sole - toe - .020):.1f} mm; foot on block from x {centre[0] - HALF[0]:.3f} "
      f"to {min(toe, centre[0] + HALF[0]):.3f} ({1000 * (min(toe, centre[0] + HALF[0]) - (centre[0] - HALF[0])):.0f} mm of sole)")
print(f"cap support x {support[0]:.4f}, system CoM x {com:.4f}")
print(f'BLOCK pos="{local[0]:.4f} 0 {local[2]:.4f}" euler="0 {-theta:.4f} 0"')
