"""Render a small README GIF from a qpos replay (.npz with qpos, t), under a size budget.

  python rig/tools/render_gif.py REPLAY.npz OUT.gif [--start 2] [--seconds 5] [--view side|front|three-quarter]
         [--label TEXT] [--budget-mb 2.0] [--compare OTHER.npz --compare-label TEXT]

Shadows and reflections are off (they add frame-to-frame noise that GIF compresses badly); frames are taken
straight from the replay at the GIF frame rate; colours are reduced until the file fits the budget.
"""
import argparse
import io
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "rig" / "takeuma_v4.2.xml"
VIEWS = {"side": (-90., -8.), "front": (180., -8.), "three-quarter": (-130., -12.)}


def frames(npz, start, seconds, fps, view, size, label):
    z = np.load(npz, allow_pickle=True)
    q, t = z["qpos"], z["t"]
    m = mujoco.MjModel.from_xml_path(str(MODEL))
    d = mujoco.MjData(m)
    rider = m.body("rider").id
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 3.3
    cam.azimuth, cam.elevation = VIEWS[view]
    times = np.arange(start, min(start + seconds, t[-1]), 1. / fps)
    out = []
    with mujoco.Renderer(m, width=size, height=size) as r:
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        for tt in times:
            i = int(np.clip(np.searchsorted(t, tt), 0, len(q) - 1))
            d.qpos[:] = q[i]
            mujoco.mj_forward(m, d)
            heading = np.degrees(np.arctan2(d.xmat[rider][3], d.xmat[rider][0]))
            cam.azimuth = VIEWS[view][0] + heading
            cam.lookat[:] = (*d.xpos[rider, :2], .95)
            r.update_scene(d, camera=cam)
            img = Image.fromarray(r.render())
            if label:
                ImageDraw.Draw(img).text((8, 8), label, fill="white")
            out.append(img)
    return out


def save(images, path, fps, budget_mb):
    for colors in (128, 96, 64, 48, 32):
        pal = [im.convert("RGB").quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
               for im in images]
        buf = io.BytesIO()
        pal[0].save(buf, format="GIF", save_all=True, append_images=pal[1:], duration=round(1000 / fps),
                    loop=0, optimize=True, disposal=1)
        if buf.tell() <= budget_mb * 1e6 or colors == 32:
            Path(path).write_bytes(buf.getvalue())
            return colors, buf.tell()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("replay"); p.add_argument("out")
    p.add_argument("--start", type=float, default=2.); p.add_argument("--seconds", type=float, default=5.)
    p.add_argument("--fps", type=float, default=12.); p.add_argument("--size", type=int, default=400)
    p.add_argument("--view", choices=VIEWS, default="three-quarter"); p.add_argument("--label", default="")
    p.add_argument("--compare"); p.add_argument("--compare-label", default="")
    p.add_argument("--budget-mb", type=float, default=2.)
    a = p.parse_args()
    size = a.size // 2 * 2 if not a.compare else a.size * 3 // 4
    images = frames(a.replay, a.start, a.seconds, a.fps, a.view, size, a.label)
    if a.compare:
        other = frames(a.compare, a.start, a.seconds, a.fps, a.view, size, a.compare_label)
        n = min(len(images), len(other))
        both = []
        for x, y in zip(images[:n], other[:n]):
            c = Image.new("RGB", (2 * size, size)); c.paste(x, (0, 0)); c.paste(y, (size, 0)); both.append(c)
        images = both
    colors, nbytes = save(images, a.out, a.fps, a.budget_mb)
    Image.fromarray(np.asarray(images[0].convert("RGB"))).save(Path(a.out).with_suffix(".png"))
    print(f"{a.out}: {len(images)} frames, {colors} colours, {nbytes / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
