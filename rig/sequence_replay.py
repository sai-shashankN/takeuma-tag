"""Render an alternating Takeuma sequence after live physics verification."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import mujoco

from balance_lab import Trial, starts
from benchmark_balance import get_policy
from landing_planner import load_library, run
from recovery import Start
from sequence_lab import lineage, options, play
from walk_curriculum import load_tuning
from walk_replay import PHASES, SCENE_HEIGHT, WIDTH, Replay


def render(args):
    tuning = load_tuning(args.tuning)
    if args.planner_library:
        report = json.loads(args.checkpoint.read_text(encoding="utf-8-sig"))
        if not 0 <= args.case < len(report["cases"]):
            raise ValueError("The requested replay case is outside the planning report")
        case = report["cases"][args.case]
        count = 1 + len(case["route"])
        if count < 3:
            raise ValueError("The selected report case has no completed walking plan")
    else:
        route = lineage(args.checkpoint)
        count = len(route) + 2
        trials = tuple(starts(args.seed, args.variations, args.strength, args.grip))
        if not 0 <= args.case < len(trials):
            raise ValueError("The requested replay case is outside the verification suite")
    names = {}
    if not 1 <= args.from_step <= count:
        raise ValueError("The requested starting step is outside the replay")
    for number in range(1, count + 1):
        name = f"step_{number}"
        side = "Right" if number % 2 else "Left"
        PHASES[name] = (1 - number % 2, f"Step {number}  |  {side} stilt forward")
        names[number] = name
    with ExitStack() as stack:
        if args.show_attempt:
            title = f"Takeuma Tag  /  Step {count} training attempt"
        elif args.from_step > 1:
            title = "Takeuma Tag  /  Swing detail"
        else:
            title = f"Takeuma Tag  /  {count} continuous steps"
        replay = Replay(stack, title)
        last_chain = None

        def observe(number, chain):
            nonlocal last_chain
            if replay.renderer is None:
                replay.renderer = stack.enter_context(mujoco.Renderer(chain.model, height=SCENE_HEIGHT, width=WIDTH))
            if number < args.from_step:
                return
            if last_chain is None:
                replay.next_frame = float(chain.data.time)
            last_chain = chain
            replay.observe(chain, names[number])

        if args.planner_library:
            trial = Trial(Start(**case["start"]), case["grip_scale"])
            args.search_seed = 0
            row = run(args, get_policy(args.first), tuning, load_library(args.planner_library), trial,
                      observe, prescribed=case["route"])
            if not row["first_two"]["passed"] or len(row["later"]) != count - 2 or not all(
                    step["strict"] for step in row["later"]):
                raise ValueError("The recorded plan did not pass live replay verification")
            step = row["later"][-1]
            last = count
        else:
            row, _ = play(args, tuning, route, trials[args.case], observer=observe)
            if not row["passed"] and not args.show_attempt:
                raise ValueError("The requested sequence did not pass live replay verification")
            if not row["steps"]:
                raise ValueError("The requested sequence never reached a later swing")
            step = row["steps"][-1]
            last = 2 + len(row["steps"])
        if last < args.from_step or last_chain is None:
            raise ValueError("The requested starting step never ran")
        status = "passed" if step["strict"] else ("fell" if step["fell"] else "missed the landing gate")
        outcome = (f"Step {last} {status}  |  {1000 * step['advance_m']:.0f} mm forward  |  "
                   f"{step['final_mounted_s']:.2f} s both pegs loaded")
        replay.frames.append(replay.draw(last_chain, names[last], outcome))
        replay.save(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", type=int, default=0)
    parser.add_argument("--from-step", type=int, default=1, help="start rendering at this swing, after simulating the lead-in")
    parser.add_argument("--show-attempt", action="store_true", help="show a failed training swing with its measured outcome")
    parser.add_argument("--planner-library", type=Path, help="render a live rerun of a saved planning report")
    render(parser.parse_args())


if __name__ == "__main__":
    main()
