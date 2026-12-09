"""Render the same landing with fixed motor targets and with standing feedback."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from PIL import Image

from balance_lab import Trial
from recovery import Start
from sequence_lab import lineage, options, play
from standing_handoff import GAIN_SHAPE, hold, read_controller
from walk_curriculum import load_tuning
from walk_replay import FPS, HEIGHT, PHASES, WIDTH, Replay


def record(args, tuning, route, name, weights, transfer, ramp=0.):
    earlier, chain = play(args, tuning, route, Trial(Start("nominal")))
    if not earlier["passed"]:
        raise ValueError("The common walking lead-in did not pass")
    PHASES["handoff"] = (0, "Standing handoff")
    with ExitStack() as stack:
        replay = Replay(stack, name)
        replay.next_frame = float(chain.data.time)
        replay.observe(chain, "handoff")
        row = hold(chain, weights, args.seconds, observer=lambda c: replay.observe(c, "handoff"),
                   transfer=transfer, ramp=ramp)
        if row["passed"]:
            status = f"Held for {row['duration_s']:.2f} s  |  {1000 * row['max_tip_drift_m']:.1f} mm max tip drift"
        elif row["fell"]:
            status = f"Fell after {row['duration_s']:.2f} s"
        else:
            status = "Standing gate missed"
        replay.frames.append(replay.draw(chain, "handoff", status))
        return replay.frames, row


def render(args):
    tuning = load_tuning(args.tuning)
    route = lineage(args.prefix)
    weights, transfer, ramp = read_controller(args.controller)
    fixed, old = record(args, tuning, route, "Frozen motor targets", np.zeros(GAIN_SHAPE), None)
    active, new = record(args, tuning, route, "Standing feedback", weights, transfer, ramp)
    if not new["passed"]:
        raise ValueError("The feedback hold did not pass live verification")
    frames = []
    for i in range(max(len(fixed), len(active))):
        figure = Image.new("RGB", (WIDTH * 2, HEIGHT))
        figure.paste(fixed[min(i, len(fixed) - 1)], (0, 0))
        figure.paste(active[min(i, len(active) - 1)], (WIDTH, 0))
        frames.append(figure)
    palette = frames[-1].quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    indexed[0].save(args.output, save_all=True, append_images=indexed[1:], loop=0, optimize=True,
                    duration=[1000 // FPS] * (len(indexed) - 1) + [1650])
    print(f"Rendered {len(frames)} frames. Fixed hold {old['duration_s']:.2f} s, "
          f"feedback hold {new['duration_s']:.2f} s.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser, fixtures=False)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("controller", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=float, default=3.)
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds < .5:
        parser.error("the comparison needs at least 0.5 seconds")
    render(args)


if __name__ == "__main__":
    main()
