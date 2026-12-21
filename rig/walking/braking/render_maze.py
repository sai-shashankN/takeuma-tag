"""Render a maze episode to a top-down GIF using CPU MuJoCo."""
import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from render_chase import MAX_BYTES

WIDTH, HEIGHT = 472, 512
FRAME_INTERVAL = .08
MAX_FRAMES = 1200


def save_gif(output, frames, times):
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(".tmp.gif")
    for width, colors, stride in ((WIDTH, 96, 1), (352, 64, 1), (272, 48, 2), (208, 32, 4),
                                  (160, 32, 8), (120, 24, 16)):
        indices = list(range(0, len(frames) - 1, stride)) + [len(frames) - 1]
        size = (width, round(width * HEIGHT / WIDTH))
        selected = [frames[i].resize(size, Image.Resampling.LANCZOS).quantize(colors=colors)
                    for i in indices]
        durations = np.diff(np.rint(times[indices] * 100).astype(int)) * 10
        selected[0].save(pending, save_all=True, append_images=selected[1:],
                         duration=[*durations.tolist(), 800], loop=0, optimize=True)
        if pending.stat().st_size < MAX_BYTES:
            pending.replace(output)
            return
    raise RuntimeError(f"Could not render {output.name} below {MAX_BYTES} bytes")


def render(episode, output):
    # Use software EGL by default on CPU-only hosts. gpu-env.sh can select NVIDIA EGL.
    os.environ.setdefault("MUJOCO_GL", "egl")
    if os.environ["MUJOCO_GL"] == "egl":
        os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
        mesa = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")
        if mesa.is_file():
            os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", str(mesa))
    import mujoco

    with np.load(episode, allow_pickle=False) as trace:
        qpos, motion, t = (trace[key] for key in ("qpos", "motion", "t"))
        points, collection = (trace[key] for key in ("point_xy", "collected_at"))
        model = mujoco.MjModel.from_xml_path(str(trace["model"].item()))

    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth, camera.elevation = 90., -90.
    camera.lookat[:] = (0., 0., 0.)
    camera.distance = 84.
    rider = model.body("rider").id
    if len(t) > 1:
        stride = max(1, round(FRAME_INTERVAL / (t[1] - t[0])), int(np.ceil(len(t) / MAX_FRAMES)))
    else:
        stride = 1
    indices = np.array([*range(0, len(t) - 1, stride), len(t) - 1])
    identity = np.eye(3).ravel()
    yellow = np.array([1., .71, .13, 1.], dtype=np.float32)
    blue = np.array([.15, .75, 1., .95], dtype=np.float32)
    frames = []

    with mujoco.Renderer(model, width=WIDTH, height=HEIGHT, max_geom=model.ngeom + len(points) + 100) as renderer:
        for i in indices:
            data.qpos[:] = qpos[i]
            if not np.isfinite(data.qpos).all():
                data.qpos[:] = qpos[max(j for j in range(i) if np.isfinite(qpos[j]).all())]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            scene = renderer.scene
            live = collection > t[i]

            def marker(pos, size, rgba):
                mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                    np.full(3, size), pos, identity, rgba)
                scene.ngeom += 1

            for x, y in points[live]:
                marker(np.array([x, y, .28]), .28, yellow)
            xy = data.xpos[rider, :2]
            marker(np.array([*xy, .12]), .46, blue)
            frame = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 0, WIDTH, 25), fill="#151c25")
            v, w = motion[i]
            draw.text((9, 6), f"{t[i]:06.2f} s    Points {int((~live).sum())}/{len(points)}"
                              f"    v {v:+.2f} m/s    w {w:+.2f} rad/s", fill="white")
            frames.append(frame)

    save_gif(output, frames, t[indices])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.episode, args.output)
