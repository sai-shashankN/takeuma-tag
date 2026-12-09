"""Run independent ilqr-lift-replant-02 playbacks and save the gate table."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[4]
CASES = {"nominal": (), "lateral-neg": ("--kick", "-.03"), "lateral-pos": ("--kick", ".03"),
         "fore-neg-01": ("--kick-x", "-.01"), "fore-pos-01": ("--kick-x", ".01"),
         "fore-neg-02": ("--kick-x", "-.02"), "fore-pos-02": ("--kick-x", ".02"),
         "diagonal-neg-neg": ("--kick-x", "-.02", "--kick", "-.02"),
         "diagonal-neg-pos": ("--kick-x", "-.02", "--kick", ".02"),
         "diagonal-pos-neg": ("--kick-x", ".02", "--kick", "-.02"),
         "diagonal-pos-pos": ("--kick-x", ".02", "--kick", ".02"),
         "timing-early": ("--shift", "-2"), "timing-late": ("--shift", "2")}
REVISED = {case: flags for case, flags in CASES.items() if case not in ("fore-neg-02", "fore-pos-02")}
REVISED.update({case: tuple(value.replace(".02", ".01") for value in flags)
                for case, flags in CASES.items() if case.startswith("diagonal-")})
HELD_OUT = {"held-fore-neg-005": ("--kick-x", "-.005"), "held-fore-pos-005": ("--kick-x", ".005"),
            "held-fore-neg-015": ("--kick-x", "-.015"), "held-fore-pos-015": ("--kick-x", ".015"),
            "held-fore-pos-02": ("--kick-x", ".02"), "held-diagonal-pos-neg-015": ("--kick-x", ".015", "--kick", "-.015")}
CAPTURE = {**REVISED, **HELD_OUT}


def replay(plan, folder, case, flags, fore_aft_filter=None, handoff_blend=0., play_args=()):
    report = folder / f"{case}.json"
    command = [sys.executable, "-u", str(ROOT / "rig" / "ilqr_lift.py"), "play", "--plan", str(plan),
               "--report", str(report), *flags]
    if fore_aft_filter is not None:
        command.extend(("--fore-aft-filter", str(fore_aft_filter)))
    if handoff_blend:
        command.extend(("--handoff-blend", str(handoff_blend)))
    command.extend(play_args)
    with (folder / f"{case}.log").open("x", encoding="utf-8") as log:
        status = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    if status:
        return {"case": case, "pass": False, "exit_code": status}
    return {"case": case, **json.loads(report.read_text(encoding="utf-8"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--fore-aft-filter", type=float, help="override the filter stored in the plan")
    parser.add_argument("--handoff-blend", type=float, default=0.)
    parser.add_argument("--cases", nargs="+", choices=(*CASES, *HELD_OUT))
    parser.add_argument("--case-set", choices=("original", "revised", "capture"), default="original")
    parser.add_argument("--play-args", nargs=argparse.REMAINDER, default=(), help="extra playback flags; put last")
    args = parser.parse_args()
    cases = {"original": CASES, "revised": REVISED, "capture": CAPTURE}[args.case_set]
    selected = args.cases or list(cases)
    if any(case not in cases for case in selected):
        parser.error("Selected case is outside the chosen case set")
    folder, plan = args.out.resolve(), args.plan.resolve(strict=True)
    folder.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(lambda case: replay(plan, folder, case, cases[case], args.fore_aft_filter,
                                                args.handoff_blend, args.play_args), selected))
    with (folder / "summary.json").open("x", encoding="utf-8") as report:
        json.dump(rows, report, indent=2)
    for row in rows:
        print(row["case"], "PASS" if row["pass"] else "FAIL", row.get("clear_3mm_longest_s"),
              row.get("airborne_stretches"), row.get("lean_peak_deg"), row.get("share_end_range"))
    return 0 if all(row["pass"] if row["case"] not in HELD_OUT else row.get("fell") is False
                    for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
