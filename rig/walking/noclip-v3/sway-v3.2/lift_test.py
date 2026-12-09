"""Scripted hand-pull lift from the steady sway (step 1). 2026-12-08.
The swing hand pulls its pole up: +F on the pole at the palm point and -F on the hand (an internal arm force,
equal and opposite), ramped 0.15 s, held 0.35 s, released 0.15 s, centred on the sway peak where the stance side
carries most load. The periodic sway LQR keeps running underneath. Reports swing cap/shoe loads, chatter, CoM error."""
import json, os, sys
from pathlib import Path
import mujoco, numpy as np
os.environ.setdefault("SWAY_BASE_GAIN", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from seed_run import PoseSway, read, com_y, fall, HOLD


def run(force, orbit="orbit-0.npz", lifts=1, ramp=.15, hold=.35, seconds=20., gif=None, lead=0.):
    d0 = Path("rig/walking/noclip-v3")
    design = read(d0 / "standing-v3.3/ctrl-b.json"); knots = read(d0 / "weight-transfer-v3.2/transfer-left-right-55/schedule.json")["knots"]
    z = np.load(d0 / "sway-v3.3" / orbit); rig = PoseSway(design, knots, .5, 15., "knot")
    m, d = rig.model, rig.data; L = len(z["gain"]); period = rig.period
    qs, vs, us, ws, G = z["qpos"], z["qvel"], z["ctrl"], z["warm"], z["gain"]
    # orbit phase of the peak load on each side
    scratch = mujoco.MjData(m); share = []
    for q in qs[:L]:
        scratch.qpos[:] = q; mujoco.mj_kinematics(m, scratch); mujoco.mj_comPos(m, scratch)
        share.append(scratch.subtree_com[0, 1])
    y = np.array(share); peak = {"left": int(np.argmax(y)), "right": int(np.argmin(y))}   # CoM toward +y = over left cap
    palm = {s: m.site(f"{s}_palm").id for s in ("left", "right")}
    pole = {s: m.body(f"{s}_pole").id for s in ("left", "right")}
    # the arm muscles pull between the shoulder (torso) and the hand: the reaction lands on the torso at the shoulder
    upper = {s: int(m.jnt_bodyid[m.joint(f"{s}_shoulder_roll").id]) for s in ("left", "right")}
    hand = {s: int(m.body_parentid[upper[s]]) for s in ("left", "right")}
    tip = dict(zip(("left", "right"), rig.tips)); shoe = dict(zip(("left", "right"), rig.shoes)); pad = dict(zip(("left", "right"), rig.pads))
    mujoco.mj_resetData(m, d); d.qpos[:], d.qvel[:], d.qacc_warmstart[:] = qs[0], vs[0], ws[0]; d.ctrl[:] = us[0]; mujoco.mj_forward(m, d)
    # schedule lifts: first one at cycle 3, alternating sides
    events = []; side = "left"
    for n in range(lifts):
        stance = side; swing = "right" if stance == "left" else "left"
        centre = (3 + n // 2 + (n % 2) * .5) * L if False else (3 * L + n * (L // 2))
        k_peak = 3 * L + n * L // 2
        # align to the stance peak within that half cycle
        k_peak = (k_peak // L) * L + peak[stance] + (L if (k_peak // L) * L + peak[stance] < k_peak - L // 4 else 0)
        events.append((swing, (k_peak * period) - (ramp + hold / 2) + lead))
        side = swing
    err = np.zeros(m.nv); w = np.zeros(6); trace = []; frames = []; renderer = None
    if gif:
        from PIL import Image, ImageDraw, ImageFont
        renderer = mujoco.Renderer(m, width=640, height=450); font = ImageFont.load_default(size=15); nxt = 0.
    fell = False
    t0 = d.time
    for k in range(round(seconds / period)):
        i = k % L
        mujoco.mj_differentiatePos(m, err, 1., qs[i], d.qpos)
        d.ctrl[:] = np.clip(us[i] + np.clip(-G[i] @ np.r_[err, d.qvel - vs[i]], -.3, .3), *m.actuator_ctrlrange.T)
        for _ in range(HOLD):
            tt = d.time - t0; d.xfrc_applied[:] = 0.; active = None
            for swing, start in events:
                s = tt - start
                if 0 <= s <= 2 * ramp + hold:
                    a = min(1., s / ramp, (2 * ramp + hold - s) / ramp); f = np.array([0, 0, force * a])
                    p = d.site_xpos[palm[swing]]
                    d.xfrc_applied[pole[swing], :3] += f; d.xfrc_applied[pole[swing], 3:] += np.cross(p - d.xipos[pole[swing]], f)
                    sp = d.xpos[upper[swing]]
                    d.xfrc_applied[hand[swing], :3] -= f; d.xfrc_applied[hand[swing], 3:] -= np.cross(sp - d.xipos[hand[swing]], f)
                    active = swing
            mujoco.mj_step(m, d)
            loads = {}
            for s_ in ("left", "right"):
                cn = sn = 0.
                for c in range(d.ncon):
                    con = d.contact[c]; g = {con.geom1, con.geom2}
                    if tip[s_] in g or shoe[s_] in g and pad[s_] in g:
                        mujoco.mj_contactForce(m, d, c, w)
                        if tip[s_] in g: cn += w[0]
                        else: sn += w[0]
                loads[s_] = (cn, sn)
            gap = {s_: float(d.geom_xpos[tip[s_]][2] - m.geom_size[tip[s_]][2]) for s_ in ("left", "right")}
            trace.append((d.time - t0, active or "", loads["left"][0], loads["right"][0], loads["left"][1], loads["right"][1],
                          com_y(rig), gap["left"], gap["right"]))
        if renderer and d.time - t0 >= nxt:
            nxt += .05; renderer.update_scene(d, camera="profile"); fr = Image.fromarray(renderer.render())
            dr = ImageDraw.Draw(fr); dr.rectangle((0, 0, fr.width, 28), fill="#18252b")
            dr.text((10, 6), f"t {d.time - t0:4.1f}s  cap L/R {loads['left'][0]:.0f}/{loads['right'][0]:.0f} N  shoe L/R {loads['left'][1]:.0f}/{loads['right'][1]:.0f} N"
                    + (f"  {active} hand pulling" if active else ""), font=font, fill="white"); frames.append(fr)
        if fall(rig): fell = True; break
    if renderer:
        renderer.close(); frames[0].save(gif, save_all=True, append_images=frames[1:], duration=50, loop=0)
    out = {"force_N": force, "fell": fell, "end_s": trace[-1][0], "lifts": []}
    T = np.array([r[0] for r in trace])
    for swing, start in events:
        win = (T >= start + ramp) & (T <= start + ramp + hold)
        idx = np.flatnonzero(win)
        if not len(idx): continue
        cap = np.array([trace[j][2 if swing == "left" else 3] for j in idx]); sh = np.array([trace[j][4 if swing == "left" else 5] for j in idx])
        out["lifts"].append({"swing": swing, "start_s": round(start, 3), "cap_mean_N": float(cap.mean()), "cap_max_N": float(cap.max()),
                             "cap_rms_N": float(np.sqrt((cap ** 2).mean())), "cap_zero_frac": float((cap < .5).mean()),
                             "shoe_min_N": float(sh.min()), "shoe_mean_N": float(sh.mean()), "shoe_max_N": float(sh.max())})
    return out


if __name__ == "__main__":
    f = float(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    print(json.dumps(run(f, lifts=n, seconds=float(sys.argv[3]) if len(sys.argv) > 3 else 14.)))
