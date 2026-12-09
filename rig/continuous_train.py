"""Run repeated Takeuma Tag training rounds and archive independently verified steps."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


RIG = Path(__file__).resolve().parent
RECOVERY = RIG / "walking" / "recovery"
PREFIX = "repeat-pair-six-verify-step-8.json"
PROFILES = (
    ("reach", "ninth-after-pair-seed-912913-g0058.json", "1.58", ".114", ".42"),
    ("settle", "ninth-short-reach-seed-913019-g0050.json", "1.94", ".075", ".38"),
    ("middle", "ninth-short-reach-seed-913019-g0050.json", "2.18", ".090", ".55"),
)
MIN_FREE_BYTES = 1024 ** 3


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for attempt in range(6):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 5:
                raise
            time.sleep(.025 * (2 ** attempt))


@contextmanager
def exclusive(path):
    with path.open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("A trainer is already running in this directory") from exc
        yield


def stage_checkpoint(folder, name):
    source = RECOVERY / name
    record = read(source)
    for dependency in (record.get("after"), record.get("feedback"), (record.get("prelude") or {}).get("controller")):
        if isinstance(dependency, str) and dependency:
            stage_checkpoint(folder, dependency)
    target = folder / name
    if target.exists():
        if target.read_bytes() != source.read_bytes():
            raise RuntimeError(f"Original checkpoint differs from its run copy: {name}")
    else:
        temporary = target.with_suffix(".tmp")
        shutil.copyfile(source, temporary)
        temporary.replace(target)


def publish(folder, state, status, **fields):
    state.update(fields, status=status, updated_utc=datetime.now(timezone.utc).isoformat())
    write(folder / "status.json", state)


def run_child(arguments, log, *, capture=False):
    return subprocess.run(
        [sys.executable, "-u", str(RIG / "sequence_lab.py"), *arguments], cwd=RIG.parent,
        stdout=subprocess.PIPE if capture else log, stderr=log, text=True, encoding="utf-8", check=True,
    ).stdout


def train(folder, args, log):
    state_path = folder / "status.json"
    if state_path.exists():
        state = read(state_path)
    else:
        stage_checkpoint(folder, PREFIX)
        for _, seed_checkpoint, *_ in PROFILES:
            stage_checkpoint(folder, seed_checkpoint)
        state = {"prefix": PREFIX, "verified_steps": 8, "round": 0, "champions": {}, "failures": 0,
                 "candidate": None, "profile": None}
    pending = state.get("candidate")
    if state.get("status") in {"training", "verifying"} and pending:
        if (folder / pending).is_file():
            state["champions"][state["profile"]] = pending
    stop_path = folder / "stop.request"
    stop_path.unlink(missing_ok=True)
    completed = 0
    while not stop_path.exists() and (args.rounds == 0 or completed < args.rounds):
        if shutil.disk_usage(folder).free < MIN_FREE_BYTES:
            publish(folder, state, "paused", reason="Less than 1 GiB of free disk space")
            return
        number = state["round"] + 1
        profile, seed_checkpoint, seconds, advance, spread = PROFILES[(number - 1) % len(PROFILES)]
        prefix = folder / state["prefix"]
        seed = 914_000 + number
        output = folder / f"step-{state['verified_steps'] + 1:03d}-round-{number:06d}-{profile}.json"
        if state["verified_steps"] > 8:
            seed_checkpoint = read(prefix)["after"]
        initial = folder / state["champions"].get(profile, seed_checkpoint)
        publish(folder, state, "training", round=number, candidate=output.name, profile=profile,
                pid=os.getpid(), reason=None)
        print(f"Round {number} ({profile}): {output.name}, starting from {initial.name}", file=log, flush=True)
        try:
            run_child(["train", "--after", str(prefix), "--initial", str(initial), "--output", str(output),
                       "--seed", str(seed), "--workers", str(args.workers), "--population", str(args.population),
                       "--generations", str(args.generations), "--archive-every", str(args.archive_every),
                       "--seconds", seconds, "--target-advance", advance, "--spread", spread,
                       "--contact", "--tip-path", "--reseat", "--support-balance", "--finish-balanced"], log)
            candidate = read(output)
            state["champions"][profile] = output.name
            if candidate["training_strict"]:
                publish(folder, state, "verifying")
                report = json.loads(run_child(["verify", "--output", str(output)], log, capture=True))
                write(output.with_name(f"{output.stem}-live.json"), report)
                if (len(report["passes_by_step"]) == state["verified_steps"] + 1
                        and report["cases"][0]["passed"]):
                    state.update(prefix=output.name, verified_steps=state["verified_steps"] + 1, champions={})
                    print(f"Verified {state['verified_steps']} nominal steps: {output.name}", file=log, flush=True)
            publish(folder, state, "between rounds", failures=0)
            completed += 1
        except subprocess.CalledProcessError as exc:
            state["failures"] += 1
            publish(folder, state, "retrying", reason=f"Training subprocess exited with code {exc.returncode}")
            if state["failures"] >= 3:
                publish(folder, state, "failed")
                return
            time.sleep(5)
    publish(folder, state, "stopped", reason="Stop requested" if stop_path.exists() else "Round limit reached")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "status", "stop"))
    parser.add_argument("--directory", type=Path, default=RIG / "walking" / "continuous-training")
    parser.add_argument("--rounds", type=int, default=0, help="zero runs until stopped")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--population", type=int, default=18)
    parser.add_argument("--generations", type=int, default=32)
    parser.add_argument("--archive-every", type=int, default=8)
    args = parser.parse_args()
    folder = args.directory.resolve()
    if args.mode == "status":
        state_path = folder / "status.json"
        print(state_path.read_text(encoding="utf-8") if state_path.exists() else "No training state yet.")
        return
    if args.mode == "stop":
        if not folder.is_dir():
            parser.exit(1, "No training directory yet.\n")
        (folder / "stop.request").touch()
        print("Stop requested. The trainer will finish its current round first.")
        return
    if args.rounds < 0 or min(args.workers, args.generations, args.archive_every) < 1 or args.population < 6:
        parser.error("Round, population, worker, generation and archive settings are out of range")
    folder.mkdir(parents=True, exist_ok=True)
    try:
        with exclusive(folder / "trainer.lock"), (folder / "training.log").open("a", encoding="utf-8") as log:
            train(folder, args, log)
    except RuntimeError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
