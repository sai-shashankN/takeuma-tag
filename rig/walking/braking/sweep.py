"""Train and evaluate a JSON list of named brake_nav configurations in order."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

from brake_nav import HERE, RUNS, run_path

WORLD_ARGS = ("checkpoint", "device", "seed", "runner-speed")
METRICS = (
    ("catch_rate", "Catch rate", ".2%"),
    ("mean_time_to_catch_s", "Mean time to catch (s)", ".3f"),
    ("fall_rate", "Fall rate", ".2%"),
    ("near_wall_falls", "Near-wall falls", "d"),
    ("open_falls", "Open falls", "d"),
    ("mean_straight_speed_cmd", "Straight speed command (m/s)", ".3f"),
    ("peak_lag", "Peak lag (cycles)", "d"),
    ("anticipation_fraction", "Anticipation fraction", ".2%"),
    ("timeouts", "Timeouts", "d"),
)


def load_configs(path, sweep_name):
    configs = json.loads(path.read_text())
    if not isinstance(configs, list) or not configs:
        raise ValueError("Sweep config must be a nonempty JSON list")
    seen = set()
    jobs = []
    for config in configs:
        if not isinstance(config, dict) or not isinstance(config.get("name"), str):
            raise ValueError("Each config needs a string name and brake_nav arguments")
        name = config["name"]
        run_path(name)
        if name in seen:
            raise ValueError(f"Duplicate config name {name!r}")
        seen.add(name)
        train_name = f"{sweep_name}--{name}"
        eval_name = f"{train_name}--eval"
        args = {}
        for key, value in config.items():
            if key == "name":
                continue
            option = key.removeprefix("--").replace("_", "-")
            if (not option or option in ("name", "help") or option in args
                    or type(value) not in (str, int, float)
                    or isinstance(value, float) and not math.isfinite(value)):
                raise ValueError(f"Invalid brake_nav argument {key!r} in config {name!r}")
            args[option] = str(value)
        jobs.append((name, train_name, eval_name, args))
    train_names = {job[1] for job in jobs}
    if any(job[2] in train_names for job in jobs):
        raise ValueError("A config name collides with another config's evaluation directory")
    return jobs


def run_script(script, options, timeout):
    command = [sys.executable, "-u", str(HERE / script),
               *(f"--{key}={value}" for key, value in options.items())]
    subprocess.run(command, check=True, stdin=subprocess.DEVNULL, timeout=timeout)


def write_summary(directory, results):
    header = ["Config", *(heading for _, heading, _ in METRICS)]
    table = [header, ["---"] * len(header)]
    for row in results:
        name = row["name"].replace("|", r"\|").replace("\n", " ")
        table.append([name, *("—" if row[key] is None else format(row[key], spec)
                              for key, _, spec in METRICS)])
    markdown = "\n".join("| " + " | ".join(cells) + " |" for cells in table) + "\n"
    for filename, contents in (("summary.json", json.dumps(results, indent=2, allow_nan=False) + "\n"),
                               ("summary.md", markdown)):
        pending = directory / f"{filename}.tmp"
        pending.write_text(contents)
        pending.replace(directory / filename)
    return markdown


def sweep(a):
    name = a.name if a.name is not None else a.config.stem
    directory = run_path(name)
    jobs = load_configs(a.config, name)
    directory.mkdir(parents=True, exist_ok=True)
    results = []
    for config_name, train_name, eval_name, train_args in jobs:
        eval_path = run_path(eval_name) / "eval.json"
        if eval_path.is_file():
            print(f"Skipping {config_name}: {eval_path.relative_to(RUNS)} exists", flush=True)
        else:
            print(f"Training {config_name}", flush=True)
            run_script("brake_nav.py", {**train_args, "name": train_name}, a.job_timeout)
            eval_args = {key: train_args[key] for key in WORLD_ARGS if key in train_args}
            nav = run_path(train_name) / "navigator.pt"
            print(f"Evaluating {config_name}", flush=True)
            run_script("brake_eval.py", {**eval_args, "name": eval_name, "navigator": nav,
                                         "episodes": a.episodes}, a.job_timeout)
        metrics = json.loads(eval_path.read_text())
        results.append(dict(name=config_name, eval=str(eval_path.relative_to(RUNS)),
                            **{key: metrics[key] for key, _, _ in METRICS}))
        markdown = write_summary(directory, results)
    print(markdown, end="", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="JSON list of objects with name and brake_nav options")
    parser.add_argument("--name", help="Sweep output name (defaults to the config filename stem)")
    parser.add_argument("--episodes", type=int, default=1024, help="Evaluation episodes per config")
    parser.add_argument("--job-timeout", type=float, help="Optional timeout in seconds for each subprocess")
    args = parser.parse_args()
    if args.episodes < 1 or (args.job_timeout is not None and
                            (not math.isfinite(args.job_timeout) or args.job_timeout <= 0.)):
        parser.error("episodes and job-timeout must be positive")
    sweep(args)
