"""Parallel CEM, held-out gates and replay for the v11 forward step."""

import argparse
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np

from forward_step import BOUNDS, POLICY_BOUNDS, ForwardStep, Step, read_step, write_json


DISTANCE_M = .060
SEARCH = tuple(range(1_911_000_000, 1_911_000_008))
VALIDATION = tuple(range(1_911_010_000, 1_911_010_024))
TEST = tuple(range(1_911_020_000, 1_911_020_036))
_runner = None
_policy_runner = None
_policy_files = (None, None)


def init_worker(checkpoint, bias):
    global _policy_runner
    if checkpoint is None:
        return
    from step_policy import PolicyStep, load_actor

    actor = load_actor(checkpoint)
    task = PolicyStep(bias, lambda obs: actor.predict(obs, deterministic=True)[0])
    if actor.observation_space.shape != task.observation_shape or actor.action_space.shape != task.action_shape:
        raise ValueError("checkpoint spaces do not match the v8i lift task")
    _policy_runner = task


def set_worker_files(checkpoint, bias):
    global _policy_files
    _policy_files = checkpoint, bias


def simulate(job):
    global _runner
    params, seed, distance, chain = job
    if _policy_files[0] is not None and _policy_runner is None:
        init_worker(*_policy_files)
    if _policy_runner is not None:
        return _policy_runner.run(params, seed, distance)[0], None
    if _runner is None:
        _runner = ForwardStep()
    right = _runner.run(params, seed, distance)
    left = None
    if chain and right["passed"]:
        live = mujoco.MjData(_runner.m)
        mujoco.mj_copyData(live, _runner.m, _runner.d)
        left = _runner.run(params, seed, distance, swing=0, initial=live)
    return right, left


def summary(rows):
    return {
        "passed": sum(row["passed"] for row in rows),
        "falls": sum(row["fell"] for row in rows),
        "count": len(rows),
        "mean_cost": float(np.mean([row["cost"] for row in rows])) if rows else None,
    }


def validate(pool, params, seeds, distance, chain=False):
    cases = pool.map(simulate, [(params, seed, distance, chain) for seed in seeds], chunksize=1)
    right = [pair[0] for pair in cases]
    left = [pair[1] for pair in cases if pair[1] is not None]
    return right, left


def search(args):
    args.out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)
    initial = selected_params(args)
    bounds = POLICY_BOUNDS if args.policy else BOUNDS
    uniforms = np.asarray(list(asdict(initial).values())[:len(bounds)])
    lower, upper = bounds.T
    span = upper - lower
    mean = np.clip((uniforms - lower) / span, 0., 1.)
    spread = np.full(mean.shape, .20)
    search_seeds = SEARCH[:args.search_cases]
    elite_count = max(2, args.population // 4)
    history = []
    shortlist = {}
    with get_context("spawn").Pool(args.workers, initializer=set_worker_files,
                                   initargs=(args.policy, args.bias_profile)) as pool:
        for round_index in range(args.rounds):
            draws = np.clip(rng.normal(mean, spread, size=(args.population, len(mean))), 0., 1.)
            draws[0] = mean
            params = [Step(*map(float, lower + row * span)) for row in draws]
            jobs = [(p, seed, args.distance, False) for p in params for seed in search_seeds]
            all_rows = [right for right, _ in pool.map(simulate, jobs, chunksize=1)]
            reports = [summary(all_rows[i:i + len(search_seeds)])
                       for i in range(0, len(all_rows), len(search_seeds))]
            rank = sorted(range(len(draws)), key=lambda i: reports[i]["mean_cost"])
            elite = draws[rank[:elite_count]]
            mean = .28 * mean + .72 * elite.mean(axis=0)
            spread = np.maximum(.038, .28 * spread + .72 * elite.std(axis=0))
            winner = rank[0]
            for i in rank[:2]:
                shortlist[params[i]] = reports[i]
            history.append({"round": round_index + 1, "best": reports[winner],
                            "grid_mean": mean.tolist(), "grid_std": spread.tolist(),
                            "parameters": asdict(params[winner])})
            metadata = {"distance_m": args.distance, "search_seeds": search_seeds, "seed": args.seed}
            if args.policy:
                metadata.update(policy=str(args.policy), bias_profile=str(args.bias_profile))
            write_json(args.out / "search.json", {**metadata, "rounds": history})
            write_json(args.out / f"round-{round_index+1:02d}.json", history[-1])
            print(f"Round {round_index+1}/{args.rounds}: {reports[winner]}", flush=True)
        if args.search_only:
            winner = min(shortlist, key=lambda p: shortlist[p]["mean_cost"])
            write_json(args.out / "best.json", {"parameters": asdict(winner), "search": shortlist[winner]})
            return
        contenders = sorted(shortlist, key=lambda p: shortlist[p]["mean_cost"])[:4]
        validation = []
        for p in contenders:
            rows, _ = validate(pool, p, VALIDATION, args.distance)
            validation.append({"parameters": asdict(p), "search": shortlist[p],
                               "validation": summary(rows), "cases": rows})
        validation.sort(key=lambda r: (-r["validation"]["passed"], r["validation"]["falls"],
                                       r["validation"]["mean_cost"]))
        write_json(args.out / "validation.json", {"candidates": validation})
        selected = Step(**validation[0]["parameters"])
        write_json(args.out / "best.json", {key: validation[0][key]
                                           for key in ("parameters", "search", "validation")})
        rows, _ = validate(pool, selected, TEST, args.distance)
        gate = gate_report(rows, args.distance)
        write_json(args.out / "g1.json", gate)
        print(f"G1: {gate['summary']} | passed={gate['passed']}", flush=True)
        if gate["passed"] and args.policy:
            write_json(args.out / "g2.json", {"skipped": "the frozen v8i actor has a right-only observation and action frame"})
        elif gate["passed"]:
            right, left = validate(pool, selected, TEST, args.distance, chain=True)
            assert right == rows, "replayed G1 states changed"
            report = {"summary": summary(left), "passed": sum(row["passed"] for row in left) >= 32
                      and not any(row["fell"] for row in left), "skipped_g1_misses": len(rows) - len(left),
                      "cases": left}
            write_json(args.out / "g2.json", report)
            print(f"G2: {report['summary']} | passed={report['passed']}", flush=True)


def gate_report(rows, distance):
    result = summary(rows)
    return {"summary": result, "distance_m": distance, "cases": rows,
            "passed": (len(rows) == len(TEST) and result["passed"] >= 32
                       and result["falls"] == 0 and abs(distance - DISTANCE_M) < 1e-9)}


def selected_params(args):
    if args.policy and args.params is None:
        from step_policy import policy_defaults

        return policy_defaults()
    return read_step(args.params)


def diagnostic(args):
    init_worker(args.policy, args.bias_profile)
    params = selected_params(args)
    cases = []
    for seed in args.seeds:
        baseline, baseline_ticks = _policy_runner.run(params, seed, args.distance, overlay=False)
        candidate, rows = _policy_runner.run(params, seed, args.distance)
        print(f"Seed {seed}: baseline seated lift {baseline['first_seated_unload_s']} s, "
              f"carry start {candidate['carry_started_s']} s, "
              f"carry travel {candidate['carry_forward_m'] * 1000:.1f} mm, "
              f"minimum carry cap {candidate['min_carry_cap_N']:.1f} N", flush=True)
        print(" tick   window       phase   cap N  gap mm  forward mm  shoe N  native cap/shoe N", flush=True)
        lo = (candidate["first_seated_unload_s"] or params.policy_carry_at_s) - .048
        hi = (candidate["carry_started_s"] or params.policy_carry_at_s) + params.carry_s + .048
        native_at_tick = {row["tick"]: row for row in baseline_ticks}
        for row in rows:
            if lo <= row["window_s"] <= hi:
                native = native_at_tick.get(row["tick"])
                native_loads = (f"{native['cap_N']:.1f}/{native['shoe_N']:.1f}" if native else "ended")
                print(f"{row['tick']:5d} {row['window_s']:8.3f} {row['phase']:>11s}"
                      f" {row['cap_N']:7.1f} {row['gap_mm']:7.2f} {row['forward_mm']:11.2f}"
                      f" {row['shoe_N']:7.1f}  {native_loads}")
        cases.append({"baseline": baseline, "baseline_ticks": baseline_ticks, "candidate": candidate, "ticks": rows})
    write_json(args.out, {"parameters": asdict(params), "cases": cases})


def render(args):
    from PIL import Image, ImageDraw, ImageFont

    if args.policy:
        init_worker(args.policy, args.bias_profile)
    runner = ForwardStep() if _policy_runner is None else _policy_runner.geometry
    params = selected_params(args)
    frames = []
    font = ImageFont.load_default(size=16)
    initial = None
    if args.side == "left":
        right = runner.run(params, args.seed, args.distance)
        if not right["passed"]:
            raise SystemExit("Mirrored replay requires a passing right-step handoff at this seed.")
        initial = mujoco.MjData(runner.m)
        mujoco.mj_copyData(initial, runner.m, runner.d)
    with mujoco.Renderer(runner.m, width=640, height=450) as renderer:
        def frame(current, tick, phase, caps, shoes, gap, forward):
            if tick % 3:
                return
            renderer.update_scene(current.d, camera="profile")
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, image.width, 49), fill="#18252b")
            draw.text((10, 4), f"{(tick+1)*current.dt:4.2f} s  {phase:<8}  Caps L/R {caps[0]:.0f}/{caps[1]:.0f} N"
                      f"  Shoes {shoes[0]:.0f}/{shoes[1]:.0f} N", font=font, fill="white")
            draw.text((10, 26), f"{args.side.title()} cap clearance {gap*1000:+.1f} mm"
                      f"   Forward {1000*forward:.1f}/{args.distance*1000:.0f} mm", font=font, fill="#9fe0a0")
            frames.append(image)

        if _policy_runner is not None:
            result, _ = _policy_runner.run(params, args.seed, args.distance, observer=frame)
        else:
            result = runner.run(params, args.seed, args.distance, swing=int(args.side == "right"),
                                initial=initial, observer=frame)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=36, loop=0)
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    fit = sub.add_parser("search")
    episode = sub.add_parser("episode")
    gif = sub.add_parser("render")
    diagnose = sub.add_parser("diagnose")
    for command in (fit, episode, gif, diagnose):
        command.add_argument("--params", type=Path)
        command.add_argument("--distance", type=float, default=DISTANCE_M, help="commanded step in metres")
        command.add_argument("--policy", type=Path, required=command is diagnose, help="frozen right-pole v8i actor")
        command.add_argument("--bias-profile", type=Path, required=command is diagnose)
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--workers", default=12, type=int)
    fit.add_argument("--rounds", default=8, type=int)
    fit.add_argument("--population", default=24, type=int)
    fit.add_argument("--search-cases", default=len(SEARCH), type=int)
    fit.add_argument("--seed", type=int, default=1103, help="CEM seed")
    fit.add_argument("--search-only", action="store_true", help="smoke the search without validation and test")
    episode.add_argument("--seeds", nargs="+", type=int, default=list(SEARCH[:3]))
    episode.add_argument("--out", type=Path, required=True)
    gif.add_argument("--seed", type=int, default=TEST[0])
    gif.add_argument("--side", choices=("right", "left"), default="right")
    gif.add_argument("--out", type=Path, required=True)
    diagnose.add_argument("--out", type=Path, required=True)
    diagnose.add_argument("--seeds", nargs="+", type=int, default=list(SEARCH[:3]))
    args = parser.parse_args()
    if not np.isfinite(args.distance) or args.distance <= 0.:
        parser.error("distance must be positive and finite")
    if bool(args.policy) != bool(args.bias_profile):
        parser.error("--policy and --bias-profile must be supplied together")
    if args.mode == "render" and args.policy and args.side != "right":
        parser.error("the frozen v8i actor is right-only")
    if args.mode == "search":
        if min(args.workers, args.rounds) < 1 or args.population < 3 or not 1 <= args.search_cases <= len(SEARCH):
            parser.error("need positive worker/round counts, at least three candidates and 1–8 search cases")
        search(args)
    elif args.mode == "episode":
        init_worker(args.policy, args.bias_profile)
        params = selected_params(args)
        rows = [simulate((params, seed, args.distance, False))[0] for seed in args.seeds]
        write_json(args.out, {"parameters": asdict(params), "summary": summary(rows), "cases": rows})
        print(summary(rows), flush=True)
    elif args.mode == "diagnose":
        diagnostic(args)
    else:
        render(args)


if __name__ == "__main__":
    main()
