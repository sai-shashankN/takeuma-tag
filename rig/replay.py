"""Render a side-by-side MuJoCo replay of the scripted and learned controllers."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from recovery import CONTROL_STEPS, Recovery, Start, load


WIDTH, HEIGHT = 480, 360
FPS = 20
GUTTER = 6
HEADER = 66
FOOTER = 39
BACKGROUND = "#141b22"
TEXT = "#f1f4f5"
MUTED = "#a9b6be"
ACCENTS = ("#e2b678", "#65d9c4")


class Replay:
    def __init__(self, scenario, takeover, weights=None):
        self.engine = Recovery(scenario, takeover)
        self.weights = weights
        self.learning = False
        self.fell = False
        # Cache the same landing state used by the headless evaluation.
        self.engine.restore_start(Start("nominal"))
        self.engine.reset()

    def advance(self, target):
        e = self.engine
        tolerance = e.model.opt.timestep / 2
        while e.data.time + tolerance < target:
            if self.weights is None or e.data.time + tolerance < e.takeover_seconds:
                e.probe.step()
            else:
                if not self.learning:
                    e.restore_start(Start("nominal"))
                    self.learning = True
                tick = round((e.data.time - e.takeover_seconds) / e.model.opt.timestep)
                phase = tick % CONTROL_STEPS
                if phase == 0:
                    e.apply(self.weights)
                steps = min(CONTROL_STEPS - phase, round((target - e.data.time) / e.model.opt.timestep))
                mujoco.mj_step(e.model, e.data, nstep=steps)
            _, _, grounded = e.probe.contacts()
            self.fell |= bool(grounded or e.data.xpos[e.rider, 2] < 0.50 or e.data.xmat[e.rider, 8] < 0.65)

    def frame(self, renderer, camera):
        e = self.engine
        renderer.update_scene(e.data, camera=camera)
        scene = renderer.scene
        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
            np.full(3, 0.019), e.data.subtree_com[e.rider], np.eye(3).ravel(),
            np.array([1.0, 0.70, 0.13, 1.0], dtype=np.float32),
        )
        scene.ngeom += 1
        return Image.fromarray(renderer.render())


def make_replay(checkpoint_path, output, seconds):
    checkpoint, weights = load(checkpoint_path)
    scenario = checkpoint.get("scenario", "step")
    takeover = checkpoint.get("takeover_s")
    scripted = Replay(scenario, takeover)
    learned = Replay(scenario, takeover, weights)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.04, 0.0, 0.57]
    camera.distance = 2.45
    camera.azimuth = 125
    camera.elevation = -13
    title_font = ImageFont.load_default(size=23)
    label_font = ImageFont.load_default(size=15)
    frames = []
    with mujoco.Renderer(scripted.engine.model, height=HEIGHT, width=WIDTH) as renderer:
        for t in np.linspace(0, seconds, round(seconds * FPS) + 1):
            canvas = Image.new("RGB", (2 * WIDTH + GUTTER, HEADER + HEIGHT + FOOTER), BACKGROUND)
            draw = ImageDraw.Draw(canvas)
            title = "Post-step balance" if scenario == "step" else "Mounted balance"
            draw.text((14, 8), f"Takeuma Tag  /  {title}", font=title_font, fill=TEXT)
            draw.text((2 * WIDTH + GUTTER - 14, 18), f"{t:04.1f} s", anchor="ra",
                      font=label_font, fill=TEXT)
            for index, (replay, label) in enumerate(zip((scripted, learned), ("Scripted", "Learned"))):
                x = index * (WIDTH + GUTTER)
                color = ACCENTS[index]
                draw.text((x + 14, 42), label, font=label_font, fill=color)
                replay.advance(t)
                canvas.paste(replay.frame(renderer, camera), (x, HEADER))
                status = "Fell" if replay.fell else "Upright"
                mode = "Motor corrections active" if replay.learning else "Scripted joint targets"
                draw.text((x + 14, HEADER + HEIGHT + 7), f"{status}  /  {mode}",
                          font=label_font, fill=MUTED)
                draw.rectangle((x, canvas.height - 3, x + round((WIDTH - 1) * t / seconds),
                                canvas.height - 1), fill=color)
            frames.append(canvas)
    palette = frames[len(frames) // 2].quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    indexed = [frame.quantize(palette=palette) for frame in frames]
    indexed[0].save(output, save_all=True, append_images=indexed[1:], optimize=True,
                    duration=[1000 // FPS] * (len(indexed) - 1) + [1150], loop=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=float, default=6.0)
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds < 2:
        parser.error("--seconds must be finite and at least 2")
    make_replay(args.checkpoint, args.output, args.seconds)


if __name__ == "__main__":
    main()
