"""Render the rebuilt rider from the side, with measured foot loads."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from continuous_train import read
from standing_reset import SHAPE, Standing


def render(args):
    if args.lqr:
        from standing_lqr import LqrStanding
        rig, controller, policy = LqrStanding(read(args.lqr)), None, None
        seconds = args.seconds or 10.
    else:
        rig = Standing()
        controller = read(args.checkpoint) if args.checkpoint else None
        policy = np.asarray(controller["weights"]) if controller else np.zeros(SHAPE)
        seconds = args.seconds or (controller["duration_s"] if controller else 3.)
    push = tuple(args.push)
    frames = []
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [.06, 0., 1.03]
    camera.distance, camera.azimuth, camera.elevation = 3.2, -73., -10.
    with mujoco.Renderer(rig.model, width=840, height=540) as renderer:
        next_frame = min(.25, seconds / 2) if args.output.suffix.lower() == ".png" else 0.

        def observe(arena, sample):
            nonlocal next_frame
            time, share, left, right, *_ = sample
            if time < next_frame or (frames and args.output.suffix.lower() == ".png"):
                return
            next_frame += 1 / 24
            renderer.update_scene(arena.data, camera=camera)
            frame = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 0, frame.width, 64), fill="#17221e")
            font = ImageFont.load_default(size=21)
            if args.lqr:
                title = f"Standing reset  /  LQR controller  /  start {push[0]:+.3f}, {push[1]:+.3f} m/s"
            elif controller:
                title = f"Standing reset  /  Generation {controller['generation']}"
            else:
                title = "Standing reset  /  Untrained pose"
            draw.text((18, 8), title, font=font, fill="#edf0e7")
            draw.text((18, 36), f"{time:.2f} s    Footrests {left:.0f} N left  /  {right:.0f} N right  ·  {share:.0%} of body weight",
                      font=ImageFont.load_default(size=15), fill="#c0d4c6")
            frames.append(frame)

        rig.run(policy, seconds, push, observer=observe)
    if args.output.suffix.lower() == ".png":
        frames[0].save(args.output)
    else:
        frames[0].save(args.output, save_all=True, append_images=frames[1:], duration=42, loop=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--lqr", type=Path, help="LQR controller JSON from standing_lqr.py")
    parser.add_argument("--push", type=float, nargs=2, default=(0., 0.), help="initial fore-aft and lateral velocity, m/s")
    args = parser.parse_args()
    if args.output.suffix.lower() not in {".png", ".gif"}:
        parser.error("Output must be a PNG or GIF")
    render(args)


if __name__ == "__main__":
    main()
