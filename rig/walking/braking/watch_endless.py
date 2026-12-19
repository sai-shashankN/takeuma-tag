"""Evaluate snapshots on fixed chases and log catch rules and runner inputs."""
# Current best: among tests with falls <= 4.0% and peak lag >= 1, choose the
# lowest mean time-to-catch. Break ties by higher catch rate.
import argparse
import fcntl
import json
from pathlib import Path
import re
from statistics import mean
import subprocess
import sys
import time

from brake_nav import add_world_args

HERE = Path(__file__).resolve().parent
SHOWCASE = HERE.parent / "showcase"
DEFAULT_RUN = HERE / "runs" / "brake-endless-k12kw40"
SNAPSHOT = re.compile(r"navigator-([1-9][0-9]*)\.pt")
METRICS = (
    "episodes", "catches", "catch_rate", "falls", "fall_rate", "near_wall_falls", "open_falls",
    "timeouts", "mean_time_to_catch_s", "mean_straight_speed_cmd", "peak_lag",
    "anticipation_fraction", "turn_bins", "catch_radius", "catch_check", "runner_obs",
)


def select_best(history):
    eligible = (
        row for row in history
        if row["fall_rate"] <= 0.04 and row["peak_lag"] is not None and row["peak_lag"] >= 1
        and row["mean_time_to_catch_s"] is not None
    )
    return min(eligible, key=lambda row: (row["mean_time_to_catch_s"], -row["catch_rate"]), default=None)


def red_flags(row, best):
    flags = []
    if best is not None:
        # Round percentage-point differences to keep exact threshold ties out.
        catch_drop = round(100 * (best["catch_rate"] - row["catch_rate"]), 10)
        fall_increase = round(100 * (row["fall_rate"] - best["fall_rate"]), 10)
        if catch_drop > 4:
            flags.append(f"catch rate down {catch_drop:.2f} pp vs iter {best['iter']}")
        if fall_increase > 1.5:
            flags.append(f"fall rate up {fall_increase:.2f} pp vs iter {best['iter']}")
    if row["peak_lag"] == 0:
        flags.append("peak lag is 0")
    for key, threshold, label in (
        ("anticipation_fraction", 0.45, "anticipation"),
        ("mean_straight_speed_cmd", 1.15, "straight speed"),
        ("std_mean", 0.05, "policy std mean"),
    ):
        if row[key] is not None and row[key] < threshold:
            flags.append(f"{label} {row[key]:.4g} below {threshold:g}")
    if row["timeout_rate"] > 0.35:
        flags.append(f"timeout share {row['timeout_rate']:.2%} above 35%")
    return flags


def policy_stds(log_path):
    values = {}
    if log_path.exists():
        with log_path.open() as log:
            for line in log:
                if not line.endswith("\n"):
                    # The writer may still be completing the last line.
                    break
                row = json.loads(line)
                if row.get("std"):
                    # Training logs zero-based iteration indices and saves one-based round numbers.
                    values[row["iter"] + 1] = row["std"]
    return values


def publish_text(path, content):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(content, encoding="utf-8")
    pending.replace(path)


def write_best(out, best):
    publish_text(out / "best.json", json.dumps(best, indent=2, allow_nan=False) + "\n")


def fingerprint(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def run_script(script, *args):
    subprocess.run([sys.executable, str(HERE / script), *map(str, args)],
                   cwd=HERE, stdin=subprocess.DEVNULL, check=True)


def test_snapshot(args, out, snapshot, iteration, std):
    before = fingerprint(snapshot)
    target = out / f"it{iteration}"
    gif_count = min(3, args.episodes) if iteration % args.gif_every == 0 else 0
    runner_args = () if args.runner_obs is None else ("--runner-obs", args.runner_obs)
    run_script("brake_eval.py", "--navigator", snapshot, "--output-dir", target,
               "--device", args.device, "--seed", args.seed, "--episodes", args.episodes,
               "--checkpoint", args.checkpoint, "--runner-speed", ",".join(map(str, args.runner_speed)),
               "--catch-radius", args.catch_radius, "--catch-check", args.catch_check,
               "--record", gif_count, *runner_args)
    if fingerprint(snapshot) != before:
        raise RuntimeError("snapshot changed during evaluation")
    result = json.loads((target / "eval.json").read_text(encoding="utf-8"))
    row = dict(iter=iteration, seed=result["seed"], **{key: result[key] for key in METRICS},
               std=std, std_mean=mean(std) if std is not None else None,
               timeout_rate=result["timeouts"] / result["episodes"])
    if gif_count:
        gif_dir = SHOWCASE / f"{args.run.name}-{iteration}"
        for i in range(gif_count):
            run_script("render_chase.py", target / f"episode-{i}.npz", gif_dir / f"episode-{i}.gif")
        publish_text(gif_dir / "caption.txt", json.dumps(row, indent=2, allow_nan=False) + "\n")
    return row


def watch(args, out):
    history_path = out / "history.jsonl"
    history_text = history_path.read_text(encoding="utf-8") if history_path.exists() else ""
    history = [json.loads(line) for line in history_text.splitlines()]
    tested = {row["iter"] for row in history}
    if any(row["seed"] != args.seed or row["episodes"] != args.episodes for row in history):
        raise ValueError("existing history uses a different seed or episode count")
    best = select_best(history)
    write_best(out, best)
    while True:
        snapshots = []
        for path in args.run.glob("navigator-*.pt"):
            name = SNAPSHOT.fullmatch(path.name)
            if name:
                iteration = int(name[1])
                if iteration % args.eval_every == 0 and iteration not in tested:
                    snapshots.append((iteration, path))
        if snapshots:
            try:
                stds = policy_stds(args.run / "log.jsonl")
            except (OSError, ValueError, KeyError) as error:
                print(f"Could not read policy stds. Retrying on the next poll. {error}", flush=True)
                snapshots = []
        for iteration, path in sorted(snapshots):
            print(f"Testing iter {iteration}", flush=True)
            try:
                row = test_snapshot(args, out, path, iteration, stds.get(iteration))
            except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as error:
                print(f"Iter {iteration} failed. Retrying on the next poll. {error}", flush=True)
                continue
            flags = red_flags(row, best)
            # Replace atomically with the appended line so a killed watcher leaves valid JSONL.
            updated = history_text + json.dumps(row, allow_nan=False) + "\n"
            publish_text(history_path, updated)
            history_text = updated
            tested.add(iteration)
            history.append(row)
            best = select_best(history)
            write_best(out, best)
            print(f"Tested iter {iteration}", flush=True)
            if flags:
                print(f"FLAG iter {iteration} | " + " | ".join(flags), flush=True)
        if args.once:
            return
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--gif-every", type=int, default=1000)
    parser.add_argument("--episodes", type=int, default=1024)
    add_world_args(parser, runner_obs=None, seed=9001)
    parser.add_argument("--once", action="store_true", help="test available snapshots once and exit")
    args = parser.parse_args()
    if min(args.eval_every, args.gif_every, args.episodes) < 1:
        parser.error("intervals and episodes must be positive")
    args.run = args.run.resolve()
    if not args.run.is_dir():
        parser.error(f"run directory does not exist: {args.run}")
    out = args.run.with_name(args.run.name + "-eval")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".watch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"a watcher is already writing to {out}")
        watch(args, out)


if __name__ == "__main__":
    main()
