"""Render verified continuous MuJoCo stilt steps."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from balance_lab import Trial
from benchmark_balance import get_policy
from recovery import Start
from replay import BACKGROUND, MUTED, TEXT
from third_step import verify
from walk_benchmark import metrics, read_actor
from walk_curriculum import load_tuning


WIDTH, SCENE_HEIGHT, HEIGHT = 840, 420, 540
FPS = 25
PHASES = {"right": (0, "Right stilt forward"), "left": (1, "Left stilt forward"),
          "right_again": (0, "Right stilt forward again"), "left_again": (1, "Left stilt forward again")}


class Replay:
    def __init__(self, stack, title):
        self.stack = stack
        self.title = title
        self.frames = []
        self.renderer = None
        self.camera = mujoco.MjvCamera()
        self.camera.distance = 2.27
        self.camera.azimuth = 157
        self.camera.elevation = -14
        self.title_font = ImageFont.load_default(size=25)
        self.label_font = ImageFont.load_default(size=17)
        self.anchor = {}
        self.next_frame = 0.0

    def observe(self, chain, phase):
        support = chain.robot.tip_ids[PHASES[phase][0]]
        if phase not in self.anchor:
            self.anchor[phase] = chain.data.geom_xpos[support, :2].copy()
        if chain.data.time + 1.e-8 < self.next_frame:
            return
        self.frames.append(self.draw(chain, phase))
        self.next_frame += 1 / FPS

    def draw(self, chain, phase, outcome=None):
        data, robot = chain.data, chain.robot
        if self.renderer is None:
            self.renderer = self.stack.enter_context(mujoco.Renderer(chain.model, height=SCENE_HEIGHT, width=WIDTH))
        support_index, label = PHASES[phase]
        anchor = self.anchor[phase]
        self.camera.lookat[:] = [min(.39, max(.08, .08 + data.time * .041)), .02, .56]
        self.renderer.update_scene(data, camera=self.camera)
        scene = self.renderer.scene
        for kind, size, pos, color in (
            (mujoco.mjtGeom.mjGEOM_CYLINDER, [.037, .001, .001], [*anchor, .003], [.22, .86, .72, .85]),
            (mujoco.mjtGeom.mjGEOM_SPHERE, [.016] * 3, data.subtree_com[robot.rider], [1., .72, .22, 1.]),
        ):
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], kind, np.array(size), np.array(pos),
                               np.eye(3).ravel(), np.array(color, dtype=np.float32))
            scene.ngeom += 1
        frame = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
        frame.paste(Image.fromarray(self.renderer.render()), (0, 55))
        ink = ImageDraw.Draw(frame)
        ink.text((18, 13), self.title, font=self.title_font, fill=TEXT)
        ink.text((WIDTH - 18, 19), f"{data.time:.2f} s", font=self.label_font, anchor="ra", fill=MUTED)
        drift = 1000 * np.linalg.norm(data.geom_xpos[robot.tip_ids[support_index], :2] - anchor)
        tips, pegs, _ = robot.probe.contacts()
        loaded = sum(tips[side] > 10 and pegs[side] > 10 for side in tips)
        ink.text((18, 484), label, font=self.label_font, fill=TEXT)
        ink.text((WIDTH - 18, 484), f"{loaded}/2 tips and pegs loaded", font=self.label_font, anchor="ra", fill=MUTED)
        ink.text((18, 508), outcome or f"{drift:.0f} mm current support drift", font=self.label_font, fill="#74dac2")
        return frame

    def save(self, output):
        palette = self.frames[-1].quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        frames = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in self.frames]
        frames[0].save(output, save_all=True, append_images=frames[1:], loop=0, optimize=True,
                       duration=[1000 // FPS] * (len(frames) - 1) + [1400])
        print(f"Wrote {len(frames)} frames to {output}")


def render(args):
    tuning = load_tuning(args.tuning)
    count = "Four" if args.fourth else ("Three" if args.third else "Two")
    title = f"Takeuma Tag  /  {count} continuous steps"
    with ExitStack() as stack:
        replay = Replay(stack, title)
        if args.third or args.fourth:
            def observe(chain, phase):
                nonlocal last_chain
                last_chain = chain
                replay.observe(chain, phase)

            last_chain = None
            args.feedback = args.second
            destination, args.output = args.output, args.fourth or args.third
            args.seed, args.variations, args.strength, args.grip = 786102, 0, 0., 0.
            result = verify(args, tuning, observe)
            name, stage = ("fourth", "left_again") if args.fourth else ("third", "right_again")
            if not result[f"{name}_strict"]:
                raise ValueError(f"The {name} step did not pass continuous verification")
            step = result["cases"][0][name]
            outcome = (f"{name.title()} step passed  |  {1000 * step['advance_m']:.0f} mm forward  |  "
                       f"{step['final_mounted_s']:.2f} s both pegs loaded")
            replay.frames.append(replay.draw(last_chain, stage, outcome))
        else:
            destination = args.output
            trial = Trial(Start("nominal"))
            chain = read_actor(args.second)[1](args.baseline, get_policy(args.first), trial)
            row = metrics(chain.verify(tuning, observer=replay.observe), chain)
            if not row["passed"]:
                raise ValueError("The second step did not pass continuous verification")
            advance = 1000 * row["second_step"]["second_tip_advance_m"]
            gap = 1000 * row["capture_distance_m"]
            outcome = f"Second step passed  |  {advance:.0f} mm forward  |  {gap:.0f} mm capture-point gap"
            replay.frames.append(replay.draw(chain, "left", outcome))
        replay.save(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    rig = Path(__file__).resolve().parent
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", type=Path, default=rig / "plant-profile.json")
    parser.add_argument("--baseline", type=Path, default=rig / "step-policy.json")
    parser.add_argument("--tuning", type=Path, default=rig / "chained-tune.json")
    parser.add_argument("--second", type=Path)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--third", type=Path)
    phase.add_argument("--fourth", type=Path)
    render(parser.parse_args())


if __name__ == "__main__":
    main()
