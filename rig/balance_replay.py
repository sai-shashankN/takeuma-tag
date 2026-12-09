"""Render a paired replay showing the support stilt and its permitted drift."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from balance_lab import ACTION_SIZE, Trial, action_for
from benchmark_balance import get_policy
from landing_search import DEFAULT, LandingEpisode
from recovery import Start
from replay import ACCENTS, BACKGROUND, GUTTER, HEADER, HEIGHT, MUTED, TEXT, WIDTH


FPS = 25
FOOTER = 54


class Replay:
    def __init__(self, baseline, seconds, policy, gain, profile):
        self.env = LandingEpisode(baseline, seconds, 1.5, gain)
        self.env.sample_support_each_substep = True
        self.policy = policy
        self.env.configure(profile)
        self.trial = Trial(Start("nominal"))
        self.observation = self.env.reset(self.trial)
        self.prefix_end = self.env.start_time
        self.env.robot.reset()
        self.started = False
        self.drift = 0.0

    def advance(self, target):
        env = self.env
        dt = env.robot.model.opt.timestep
        while env.elapsed < min(target, self.prefix_end) - dt / 2:
            env.raw_step()
        if target >= self.prefix_end and not self.started:
            self.observation = env.reset(self.trial)
            self.started = True
        while self.started and not env.fell and env.elapsed + env.robot.dt <= target + 1e-8:
            self.observation, _, _, _ = env.step(action_for(self.policy, self.observation, env.elapsed))
        xy = env.robot.data.geom_xpos[env.tip_ids[0], :2]
        self.drift = max(self.drift, float(np.linalg.norm(xy - env.robot.origin[0])),
                         env.support_drift if self.started else 0.0)

    def draw(self, renderer, camera):
        d = self.env.robot.data
        renderer.update_scene(d, camera=camera)
        scene = renderer.scene
        origin = self.env.robot.origin[0]
        for shape, size, pos, color in (
            (mujoco.mjtGeom.mjGEOM_CYLINDER, [.020, .001, .001], [*origin, .003], [.25, .93, .75, .64]),
            (mujoco.mjtGeom.mjGEOM_SPHERE, [.018] * 3, d.subtree_com[self.env.rider], [1., .70, .13, 1.]),
        ):
            mujoco.mjv_initGeom(
                scene.geoms[scene.ngeom], shape, np.asarray(size), np.asarray(pos),
                np.eye(3).ravel(), np.asarray(color, dtype=np.float32),
            )
            scene.ngeom += 1
        return Image.fromarray(renderer.render())


def render(baseline, candidate, output, seconds):
    old = Replay(baseline, seconds, lambda _: np.zeros(ACTION_SIZE), 1.0, DEFAULT)
    new = Replay(baseline, seconds, *get_policy(candidate))
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.04, 0.0, .58]
    camera.distance = 2.40
    camera.azimuth = 130
    camera.elevation = -17
    title = ImageFont.load_default(size=22)
    label = ImageFont.load_default(size=15)
    width = 2 * WIDTH + GUTTER
    frames = []
    with mujoco.Renderer(old.env.robot.model, height=HEIGHT, width=WIDTH) as renderer:
        for t in np.linspace(0, seconds, round(seconds * FPS) + 1):
            frame = Image.new("RGB", (width, HEADER + HEIGHT + FOOTER), BACKGROUND)
            ink = ImageDraw.Draw(frame)
            ink.text((14, 9), "Takeuma Tag  /  One planted step", font=title, fill=TEXT)
            ink.text((width - 14, 17), f"{t:04.1f} s", anchor="ra", font=label, fill=TEXT)
            for column, (player, heading) in enumerate(zip((old, new), ("Earlier checkpoint", "Refined landing"))):
                x = column * (WIDTH + GUTTER)
                ink.text((x + 14, 42), heading, font=label, fill=ACCENTS[column])
                player.advance(t)
                frame.paste(player.draw(renderer, camera), (x, HEADER))
                status = "Fell" if player.started and player.env.fell else "Upright"
                drift = f"{player.drift * 1000:.0f} mm support drift"
                ink.text((x + 14, HEADER + HEIGHT + 8), f"{status}  /  {drift}", font=label, fill=TEXT)
                ink.text((x + 14, HEADER + HEIGHT + 30), "Green circle marks the 20 mm limit.",
                         font=label, fill=MUTED)
            frames.append(frame)
    palette = frames[len(frames) // 2].quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    frames = [f.quantize(palette=palette) for f in frames]
    frames[0].save(output, save_all=True, append_images=frames[1:], optimize=True,
                   duration=[1000 // FPS] * (len(frames) - 1) + [1200], loop=0)
    return old.drift, new.drift


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path(__file__).with_name("step-policy.json"))
    parser.add_argument("--seconds", type=float, default=5)
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds < 2:
        parser.error("the replay horizon must be finite and at least two seconds")
    old, new = render(args.baseline, args.candidate, args.output, args.seconds)
    print(f"Nominal support drift: earlier {old * 1000:.1f} mm, refined {new * 1000:.1f} mm.")


if __name__ == "__main__":
    main()
