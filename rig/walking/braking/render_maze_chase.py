"""Render a paired maze replay to a top-down GIF using CPU MuJoCo."""
import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from maze_grid import PERIOD_X, PORTAL_X, TUNNEL_ROW
from render_maze import FRAME_INTERVAL, HEIGHT, MAX_FRAMES, WIDTH

MAX_BYTES = 6_000_000
RUNNER_COLOR = (.13, .69, 1., 1.)
CHASER_COLOR = (1., .31, .22, 1.)
RUNNER_DOT, CHASER_DOT, POINT_DOT = "#21b0ff", "#ff4f38", "#ffc129"
DOT_PALETTE = list(bytes.fromhex("21b0ffff4f38ffc129"))


def save_gif(output, frames, times):
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(".tmp.gif")
    for width, colors, stride in ((WIDTH, 80, 1), (352, 64, 1), (272, 48, 2), (208, 32, 4), (160, 24, 8)):
        indices = [*range(0, len(frames) - 1, stride), len(frames) - 1]
        size = (width, round(width * HEIGHT / WIDTH))
        selected = []
        for i in indices:
            frame = frames[i].resize(size, Image.Resampling.LANCZOS)
            palette = frame.quantize(colors=colors - 3)
            entries = palette.getpalette()[:3 * (colors - 3)] + DOT_PALETTE
            palette.putpalette(entries)
            selected.append(frame.quantize(palette=palette, dither=Image.Dither.NONE))
        durations = np.diff(np.rint(times[indices] * 100).astype(int)) * 10
        selected[0].save(pending, save_all=True, append_images=selected[1:],
                         duration=[*durations.tolist(), 800], loop=0, optimize=True)
        if pending.stat().st_size < MAX_BYTES:
            pending.replace(output)
            return
    raise RuntimeError(f"Could not render {output.name} below {MAX_BYTES} bytes")


def render(episode, output):
    os.environ.setdefault("MUJOCO_GL", "egl")
    if os.environ["MUJOCO_GL"] == "egl":
        os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
        mesa = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")
        if os.environ["LIBGL_ALWAYS_SOFTWARE"] == "1" and mesa.is_file():
            os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(mesa)
    import mujoco

    with np.load(episode, allow_pickle=False) as trace:
        runner, chaser, t = (trace[key] for key in ("runner_qpos", "chaser_qpos", "t"))
        points, collection = (trace[key] for key in ("point_xy", "collected_at"))
        model = mujoco.MjModel.from_xml_path(str(trace["runner_model"].item()))
        chaser_model = mujoco.MjModel.from_xml_path(str(trace["chaser_model"].item()))

    data = mujoco.MjData(model)
    chaser_data = mujoco.MjData(chaser_model)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth, camera.elevation, camera.distance = 90., -90., 84.
    camera.lookat[:] = (0., 0., 0.)
    opt, perturb = mujoco.MjvOption(), mujoco.MjvPerturb()
    dynamic = mujoco.mjtCatBit.mjCAT_DYNAMIC
    rider = model.body("rider").id
    north = model.geom("floor").size[1] - 2 * TUNNEL_ROW
    stride = max(1, round(FRAME_INTERVAL / (t[1] - t[0])), int(np.ceil(len(t) / MAX_FRAMES))) if len(t) > 1 else 1
    indices = np.array([*range(0, len(t) - 1, stride), len(t) - 1])
    frames = []

    def set_pose(m, d, poses, i):
        valid = np.flatnonzero(np.isfinite(poses[:i + 1]).all(-1)) if not np.isfinite(poses[i]).all() else [i]
        if len(valid):
            d.qpos[:] = poses[valid[-1]]
        mujoco.mj_forward(m, d)

    with mujoco.Renderer(model, width=WIDTH, height=HEIGHT, max_geom=2 * model.ngeom + 100) as renderer:
        for i in indices:
            set_pose(model, data, runner, i)
            set_pose(chaser_model, chaser_data, chaser, i)
            renderer.update_scene(data, camera=camera)
            scene = renderer.scene
            scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            for j in range(scene.ngeom):
                if scene.geoms[j].category == dynamic:
                    scene.geoms[j].rgba[:] = RUNNER_COLOR
                    scene.geoms[j].emission = .15
            first = scene.ngeom
            mujoco.mjv_addGeoms(chaser_model, chaser_data, opt, perturb, dynamic, scene)
            for j in range(first, scene.ngeom):
                scene.geoms[j].rgba[:] = CHASER_COLOR
                scene.geoms[j].emission = .15

            live = collection > t[i]
            rxy, cxy = data.xpos[rider, :2], chaser_data.xpos[rider, :2]
            delta = cxy - rxy
            if north - 2 < rxy[1] <= north and north - 2 < cxy[1] <= north:
                delta[0] = (delta[0] + PORTAL_X) % PERIOD_X - PORTAL_X
            frame = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(frame)
            view = mujoco.mjv_averageCamera(*scene.camera)
            right = np.cross(view.forward, view.up)
            focal = HEIGHT * view.frustum_near / (view.frustum_top - view.frustum_bottom)

            def marker(xy, radius, color):
                offset = np.array([*xy, 0.]) - view.pos
                scale = focal / (offset @ view.forward)
                x = WIDTH / 2 + scale * (offset @ right)
                y = HEIGHT / 2 - scale * (offset @ view.up)
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline="#101a24", width=1)

            for point in points[live]:
                marker(point, 3, POINT_DOT)
            marker(rxy, 6, RUNNER_DOT)
            marker(cxy, 5, CHASER_DOT)
            draw.rectangle((0, 0, WIDTH, 26), fill="#151c25")
            draw.text((9, 7), f"{t[i]:06.2f} s    Points left {int(live.sum())}    Distance {np.linalg.norm(delta):.2f} m",
                      fill="white")
            draw.text((327, 7), "Runner", fill=RUNNER_DOT)
            draw.text((389, 7), "Chaser", fill=CHASER_DOT)
            frames.append(frame)
    save_gif(output, frames, t[indices])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.episode, args.output)
