"""Tabulate MPC triage results and identify the first failed contact check."""

import argparse
import itertools
import json
from pathlib import Path


def classify(time, phases):
    if time >= phases.get("schedule_return", float("inf")):
        return "scheduled return"
    if time >= phases.get("mpc_centered_reference", float("inf")):
        return "MPC centred hold"
    if time >= phases.get("touchdown", float("inf")):
        return "MPC replant recovery"
    if time >= phases.get("liftoff", float("inf")):
        return "MPC flight"
    return "MPC transfer"


def diagnostic(report, trace):
    dt = .012
    start = trace["plan_start_s"]
    window = [s for s in trace["samples"] if start <= s["time_s"] < start + 300 * dt]
    spans = []
    for airborne, rows in itertools.groupby(window, lambda r: r["tip_right_N"] < 1.):
        if airborne:
            spans.append(list(rows))
    first_flight = spans[0][0]["time_s"] if spans else float("inf")
    first_replant = report["touchdown_s"] or float("inf")
    critical_end = first_replant + .15
    events = report["events"]
    possible = []
    for unloaded, rows in itertools.groupby(window, lambda s: min(s["shoe_left_N"], s["shoe_right_N"]) < 1.):
        off = list(rows)
        if not unloaded:
            continue
        if len(off) >= 2:
            first = off[0]
        else:
            first = next((s for s in off if first_flight <= s["time_s"] < critical_end), None)
        if first:
            side = "right" if first["shoe_right_N"] < first["shoe_left_N"] else "left"
            possible.append((first["time_s"], f"{side} shoe below 1 N"))
    if len(spans) > 1:
        possible.append((spans[1][0]["time_s"], "second right-tip liftoff"))
    if report["clear_3mm_longest_s"] < .05 and report["touchdown_s"] is not None:
        possible.append((first_replant, "first replant without 50 ms of clearance"))
    if not possible:
        onset = (report["seconds"], "fall" if report["fell"] else "final share or stance-drift gate")
    else:
        onset = min(possible)
    warning = None
    if "schedule_return" in events:
        threshold = next((s for s in window if s["time_s"] >= events["schedule_return"]
                          and abs(s["pitch_deg"]) > 5.), None)
        if threshold:
            warning = {"time_s": threshold["time_s"], "pitch_deg": threshold["pitch_deg"]}
    threshold = next((s for s in window if s["time_s"] >= critical_end and abs(s["pitch_deg"]) > 5.), None)
    recovery_warning = None if threshold is None else {
        "time_s": threshold["time_s"], "pitch_deg": threshold["pitch_deg"],
        "phase": classify(threshold["time_s"], events),
    }
    return {"time_s": onset[0], "phase": classify(onset[0], events), "quantity": onset[1],
            "post_return_pitch_warning": warning, "recovery_pitch_warning": recovery_warning}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    output = []
    for path in sorted(args.directory.glob("*/*.json")):
        if path.stem.endswith(("-play", "-trace")):
            continue
        trace_path = path.with_name(path.stem + "-trace.json")
        if not trace_path.exists():
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        output.append({"setting": path.parent.name, "case": path.stem, "pass": report["pass"],
                       "fell": report["fell"], "end_s": report["seconds"], "wall_s": report["wall_s"],
                       "clearance_ms": round(report["clear_3mm_longest_s"] * 1000),
                       "seated": report["seated"], "airborne_stretches": report["airborne_stretches"],
                       "left_tip_drift_mm": report["left_tip_drift_mm"],
                       "share_end_range": report["share_end_range"],
                       "events": report["events"],
                       "first_departure": None if report["pass"] else diagnostic(report, trace)})
    encoded = json.dumps(output, indent=2)
    if args.out:
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(encoded + "\n")
    else:
        print(encoded)


if __name__ == "__main__":
    main()
