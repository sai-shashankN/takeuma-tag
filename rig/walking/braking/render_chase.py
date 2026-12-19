"""Render a recorded braking evaluation episode to a chase GIF."""
import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

MAX_BYTES = 8_000_000


def save_gif(path, frames, times):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp.gif")
    # Prefer the original resolution and timing. Reduce size before dropping frames.
    for width, colors, stride in ((320, 64, 1), (256, 48, 1), (192, 32, 1), (160, 32, 2)):
        indices = list(range(0, len(frames) - 1, stride)) + [len(frames) - 1]
        images = []
        for i in indices:
            frame = frames[i]
            if frame.width != width:
                frame = frame.resize((width, width), Image.Resampling.LANCZOS)
            images.append(frame.quantize(colors=colors))
        # GIF timing has 10 ms resolution. Round timestamps before taking differences.
        durations = np.diff(np.rint(times[indices] * 100).astype(int)) * 10
        images[0].save(pending, save_all=True, append_images=images[1:],
                       duration=[*durations.tolist(), 800], loop=0)
        if pending.stat().st_size < MAX_BYTES:
            pending.replace(path)
            return
    raise ValueError(f"Could not render {path.name} below {MAX_BYTES} bytes")


def render(episode, output):
    # Prefer Mesa software EGL so replay need not use the training GPU.
    os.environ.setdefault("MUJOCO_GL", "egl")
    if os.environ["MUJOCO_GL"] == "egl":
        os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
        mesa = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")
        if mesa.is_file():
            os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", str(mesa))
    import mujoco

    with np.load(episode, allow_pickle=False) as trace:
        qpos, runner, cmd, times = (trace[key] for key in ("qpos", "runner_xy", "cmd", "t"))
        model = mujoco.MjModel.from_xml_path(str(trace["model"].item()))
        outcome = trace["outcome"].item()
    data = mujoco.MjData(model)
    rider = model.body("rider").id
    floor = model.geom("floor").id
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth, camera.elevation = 90., -68.
    frames = []
    with mujoco.Renderer(model, width=320, height=320) as renderer:
        for pose, xy, (speed, turn), t in zip(qpos, runner, cmd, times, strict=True):
            data.qpos[:] = pose
            mujoco.mj_forward(model, data)
            rider_xy = data.xpos[rider, :2]
            delta = xy - rider_xy
            camera.lookat[:] = (*(rider_xy + 0.45 * delta), 0.55)
            camera.distance = max(3.6, 1.65 * np.linalg.norm(delta) + 1.)
            renderer.update_scene(data, camera=camera)
            scene = renderer.scene
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                np.full(3, 0.23), np.array([*xy, data.geom_xpos[floor, 2] + 0.31]),
                                np.eye(3).ravel(), np.array([1., 0.32, 0.04, 1.], dtype=np.float32))
            scene.ngeom += 1
            frame = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 0, 320, 39), fill="#151c25")
            draw.text((8, 5), f"{t:05.2f} s   |   {outcome.upper()}", fill="white")
            draw.text((8, 21), f"v {speed:+.2f} m/s   w {turn:+.2f} rad/s", fill="white")
            draw.text((312, 21), "Runner", anchor="rt", fill="#ff9b54")
            frames.append(frame)
    save_gif(output, frames, times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.episode, args.output)
