"""Compare the nominal and kicked per-tick playback traces."""

import argparse
import csv
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nominal", type=Path)
    parser.add_argument("kicked", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    nominal = json.loads(args.nominal.read_text(encoding="utf-8"))
    kicked = json.loads(args.kicked.read_text(encoding="utf-8"))
    start, weight = nominal["plan_start_s"], nominal["rider_weight_N"]
    if kicked["plan_start_s"] != start:
        parser.error("Trace start times must match")
    names = ("pitch_deg", "roll_deg", "com_x_m", "tip_left_N", "tip_right_N")
    scales = (10., 10., .05, weight, weight)
    rows = []
    in_flight = False
    landed = False
    rest_z = None
    for a, b in zip(nominal["samples"], kicked["samples"]):
        time = a["time_s"]
        if time != b["time_s"]:
            parser.error("Trace ticks are not aligned")
        if time < start:
            continue
        rest_z = a["right_tip_clearance_m"] if rest_z is None else rest_z
        off = a["tip_right_N"] < 1 and a["right_tip_clearance_m"] > rest_z + .001
        landed |= in_flight and not off
        in_flight = off
        differences = [b[key] - a[key] for key in names]
        rows.append({"tick": len(rows), "sample_s": time,
                     "phase": "after touchdown" if landed else "flight" if off else "before liftoff",
                     **{f"delta_{key}": value for key, value in zip(names, differences)},
                     "norm": math.hypot(*(value / scale for value, scale in zip(differences, scales)))})
    initial = rows[0]["norm"]
    departure = next((row for row in rows[1:] if row["norm"] > 2 * initial), None)
    with args.out.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"plan_start_s": start, "scales": dict(zip(names, scales)), "initial": rows[0],
                      "departure": departure,
                      "nominal_first_flight": next((row["sample_s"] for row in rows if row["phase"] == "flight"), None)},
                     indent=2))


if __name__ == "__main__":
    main()
