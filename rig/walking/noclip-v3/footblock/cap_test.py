"""Unit test of one rubber cap on the floor, using the cap geom and the cap-floor <pair> from takeuma_standing.xml.

A pole carrying half the rider's weight (33.6 kg) stands on its cap, upright and tilted ~8.4 deg (the mount tilt),
with its top held horizontally by a stiff spring (like the hand). Reports the compression, whether the cap skids or
twists, and the steady normal force. Then a sideways push at the top that should be well under the grip limit, and
a twist torque, to check that the cap holds."""
import re
from pathlib import Path
import mujoco, numpy as np

ROOT = Path(__file__).resolve().parents[3]
xml = (ROOT / "takeuma_standing.xml").read_text()
cap = re.search(r'<geom name="left_tip".*?/>', xml, re.S).group(0)
pair = re.search(r'<pair geom1="left_tip" geom2="floor".*?/>', xml, re.S).group(0)
TILT = .1468


def build(tilt):
    return mujoco.MjModel.from_xml_string(f"""
<mujoco><option timestep=".002" integrator="implicitfast" cone="elliptic" iterations="60"/>
<worldbody><geom name="floor" type="plane" size="2 2 .1" contype="1" conaffinity="14"/>
<body name="pole" pos="0 0 2" euler="0 {tilt} 0"><freejoint/>
  <geom type="capsule" fromto="0 0 -1.587 0 0 .182" size=".02" mass="33.6" contype="0" conaffinity="0"/>
  {cap}
</body></worldbody><contact>{pair}</contact></mujoco>""")


def run(tilt, push=0., twist=0., seconds=1.5):
    m = build(tilt); d = mujoco.MjData(m)
    g = m.geom("left_tip").id
    # drop height so the cap just touches
    mujoco.mj_forward(m, d)
    R = d.geom_xmat[g].reshape(3, 3); S = R @ np.diag(m.geom_size[g])
    low = d.geom_xpos[g][2] - np.sqrt(np.sum((S.T @ [0, 0, 1]) ** 2))
    d.qpos[2] -= low; mujoco.mj_forward(m, d)
    top0, start, yaw0, sink = None, None, None, []
    for i in range(round(seconds / m.opt.timestep)):
        top = d.xpos[1] + d.xmat[1].reshape(3, 3) @ np.array([0, 0, .182])
        if top0 is None: top0 = top.copy()
        f = np.r_[-6000 * (top[:2] - top0[:2]) - 300 * (d.qvel[:2] + np.cross(d.qvel[3:], top - d.xpos[1])[:2]), 0.]
        if d.time > .8: f[1] += push
        d.xfrc_applied[1] = np.r_[f, np.cross(top - d.xipos[1], f) + [0, 0, twist if d.time > .8 else 0.]]
        mujoco.mj_step(m, d)
        if abs(d.time - .8) < 1e-9:
            start, yaw0 = d.geom_xpos[g][:2].copy(), d.qpos[6:7].copy()
        if d.time > .6 and d.ncon:
            sink.append(-min(c.dist for c in d.contact[:d.ncon]))
    w = np.zeros(6); normal = 0.
    for i in range(d.ncon):
        mujoco.mj_contactForce(m, d, i, w); normal += w[0]
    slid = 1000 * np.linalg.norm(d.geom_xpos[g][:2] - start)
    quat = d.qpos[3:7]; yaw = np.degrees(2 * np.arctan2(quat[3], quat[0]))
    return normal, 1000 * np.mean(sink), 1000 * np.max(sink), slid, yaw, d.ncon


for tilt in (0., TILT):
    for push, twist, label in ((0, 0, "hold"), (150, 0, "150 N sideways push at the top"), (0, 3, "3 N m twist")):
        n, mean_sink, max_sink, slid, yaw, ncon = run(tilt, push, twist)
        print(f"tilt {np.degrees(tilt):4.1f} deg  {label:32s} normal {n:6.1f} N  compression {mean_sink:.2f} mm "
              f"(max {max_sink:.2f})  cap moved {slid:.2f} mm  yaw {yaw:+.2f} deg  contacts {ncon}")
