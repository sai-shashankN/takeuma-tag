"""Render a two-rider game (real_match.py replay) as a GIF: camera follows the midpoint of the two riders."""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_gif import save  # noqa: E402

MODEL = Path(__file__).resolve().parents[1] / "takeuma_v4.2-arena2.xml"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("replay"); p.add_argument("out")
    p.add_argument("--fps", type=float, default=10.); p.add_argument("--size", type=int, default=480)
    p.add_argument("--label", default=""); p.add_argument("--budget-mb", type=float, default=3.)
    a = p.parse_args()
    z = np.load(a.replay)
    q, t = z["qpos"], z["t"]
    m = mujoco.MjModel.from_xml_path(str(MODEL)); d = mujoco.MjData(m)
    ra, rb = m.body("rider").id, m.body("b_rider").id
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation = -120., -35.
    imgs, dist = [], None
    with mujoco.Renderer(m, width=a.size, height=a.size) as r:
        r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        for tt in np.arange(0, t[-1], 1. / a.fps):
            i = int(np.clip(np.searchsorted(t, tt), 0, len(q) - 1))
            d.qpos[:] = q[i]; mujoco.mj_forward(m, d)
            mid = .5 * (d.xpos[ra] + d.xpos[rb]); sep = np.linalg.norm(d.xpos[ra, :2] - d.xpos[rb, :2])
            want = max(5., 1.6 * sep + 3.)
            dist = want if dist is None else dist + .1 * (want - dist)
            cam.lookat[:] = (mid[0], mid[1], .8); cam.distance = dist
            r.update_scene(d, camera=cam)
            img = Image.fromarray(r.render())
            ImageDraw.Draw(img).text((8, 8), f"{a.label}  t {tt:4.1f} s   gap {sep:.1f} m", fill="white")
            imgs.append(img)
    print(save(imgs, a.out, a.fps, a.budget_mb), len(imgs), "frames")


if __name__ == "__main__":
    main()
