"""Render two consecutive stilt steps from one continuously simulated state."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from benchmark_balance import get_policy
from chained_probe import Continuation
from replay import BACKGROUND, MUTED, TEXT


WIDTH, HEIGHT = 900, 465
TOP, BOTTOM = 55, 49
FPS = 25


def render(first, tuning, output, baseline):
    result = json.loads(tuning.read_text(encoding="utf-8-sig"))["best"]
    actor = Continuation(baseline, get_policy(first))
    model, data = actor.model, actor.data
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [.12, .0, .56]
    camera.distance = 2.45
    camera.azimuth = 133
    camera.elevation = -15
    title_font = ImageFont.load_default(size=24)
    label_font = ImageFont.load_default(size=16)
    frames = []
    anchor = {}
    step_time = 0.0
    with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        def draw_frame(stage):
            active = actor.robot.tip_ids[0 if stage == "right" else 1]
            renderer.update_scene(data, camera=camera)
            scene = renderer.scene
            for kind, size, pos, rgba in (
                (mujoco.mjtGeom.mjGEOM_CYLINDER, [.020, .001, .001], [*anchor[stage], .003], [.28, .90, .75, .70]),
                (mujoco.mjtGeom.mjGEOM_SPHERE, [.018] * 3, data.subtree_com[actor.robot.rider], [1., .70, .13, 1.]),
            ):
                mujoco.mjv_initGeom(
                    scene.geoms[scene.ngeom], kind, np.array(size), np.array(pos), np.eye(3).ravel(),
                    np.array(rgba, dtype=np.float32),
                )
                scene.ngeom += 1
            canvas = Image.new("RGB", (WIDTH, TOP + HEIGHT + BOTTOM), BACKGROUND)
            ink = ImageDraw.Draw(canvas)
            ink.text((14, 13), "Takeuma Tag  /  Two continuous steps", font=title_font, fill=TEXT)
            ink.text((WIDTH - 14, 21), f"{data.time:04.1f} s", anchor="ra", font=label_font, fill=TEXT)
            canvas.paste(Image.fromarray(renderer.render()), (0, TOP))
            drift = np.linalg.norm(data.geom_xpos[active, :2] - anchor[stage]) * 1000
            phase = "1  Right stilt forward" if stage == "right" else "2  Left stilt forward"
            ink.text((14, TOP + HEIGHT + 14), phase, font=label_font, fill=TEXT)
            ink.text((WIDTH - 14, TOP + HEIGHT + 14), f"{drift:.0f} mm current support drift",
                     anchor="ra", font=label_font, fill=MUTED)
            return canvas

        def observe(_, stage):
            nonlocal step_time
            active = actor.robot.tip_ids[0 if stage == "right" else 1]
            if stage not in anchor:
                anchor[stage] = data.geom_xpos[active, :2].copy()
            if data.time + 1e-7 < step_time:
                return
            frames.append(draw_frame(stage))
            step_time += 1 / FPS

        verification = actor.verify(result, observer=observe)
        if not verification["passed"]:
            raise RuntimeError("This chain did not pass in continuous replay")
        frames.append(draw_frame("left"))

    palette = frames[len(frames) // 2].quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    indexed = [frame.quantize(palette=palette) for frame in frames]
    indexed[0].save(output, save_all=True, append_images=indexed[1:], optimize=True,
                    duration=[1000 // FPS] * (len(indexed) - 1) + [1250], loop=0)
    second = verification["second_step"]
    print(f"Continuous replay, second advance {second['second_tip_advance_m'] * 1000:.1f} mm.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("tuning", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path(__file__).with_name("step-policy.json"))
    args = parser.parse_args()
    render(args.first, args.tuning, args.output, args.baseline)


if __name__ == "__main__":
    main()
