"""Probe contact-aware hip rotation and inside-stilt pivots without learning."""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from env import HERE, POLICY_DT, Rig, hip_turn_offsets
from play import publish, resolve_class, training_config
from steering_probe import DURATION_S, WARMUP_S, ProbeWorld, checkpoint, probe_offset

PIVOT_TIMEOUT_S = .50


def angle_delta(after, before):
    return math.atan2(math.sin(after - before), math.cos(after - before))


class PivotWorld(ProbeWorld):
    def __init__(self, rig, q, v, direction):
        super().__init__(rig, q, v, yaw_command=direction * .1, m4b=True)
        self.inside = 0 if direction > 0 else 1
        self.outside = 1 - self.inside
        self.pivot = None

    def geometry(self):
        d, r = self.data, self.rig
        inside, outside = d.geom_xpos[r.tips, :2][[self.inside, self.outside]]
        vector = outside - inside
        heading = math.atan2(d.xmat[r.rider, 3], d.xmat[r.rider, 0])
        width = abs(vector @ np.array((-math.sin(heading), math.cos(heading))))
        return inside.copy(), heading, math.atan2(vector[1], vector[0]), float(width)

    def try_start(self):
        d, r = self.data, self.rig
        if (self.pivot is None and d.time >= WARMUP_S
                and self.loads[self.inside] >= .55 * r.weight and self.airborne[self.outside]):
            point, heading, azimuth, width = self.geometry()
            self.pivot = dict(start_s=float(d.time), anchor_xy=point.tolist(), start_heading=heading,
                              start_azimuth=azimuth, start_width_m=width, anchor_slip_m=0.,
                              held_contact=True, peak_clearance_m=0., landing_s=None, support_s=0.)

    def substep_metrics(self, t):
        super().substep_metrics(t)
        p = self.pivot
        if p is None or p["landing_s"] is not None or t > p["start_s"] + PIVOT_TIMEOUT_S:
            return
        point, heading, azimuth, width = self.geometry()
        d, r = self.data, self.rig
        p["held_contact"] &= bool(self.loads[self.inside] >= .18 * r.weight)
        p["anchor_slip_m"] = max(p["anchor_slip_m"], float(np.linalg.norm(point - p["anchor_xy"])))
        clearance = d.geom_xpos[r.tips[self.outside], 2] - r.radii[self.outside] - r.floor_z
        p["peak_clearance_m"] = max(p["peak_clearance_m"], float(clearance))
        p["body_yaw_deg"] = math.degrees(angle_delta(heading, p["start_heading"]))
        p["swing_arc_deg"] = math.degrees(angle_delta(azimuth, p["start_azimuth"]))
        p["width_change_m"] = width - p["start_width_m"]
        p["support_s"] = t - p["start_s"]
        if self.loads[self.outside] >= .12 * r.weight:
            p["landing_s"] = t


@torch.inference_mode()
def run(path, direction, length, turn, seed, pivot, record=False):
    r = Rig()
    q, v, _ = r.reset_sample(torch.Generator().manual_seed(seed), 1, "cpu", m3=True)
    w = PivotWorld(r, q[0].numpy(), v[0].numpy(), direction)
    cfg = training_config(m4b=True)
    actor_class, actor_cfg = resolve_class(cfg["actor"])
    actor = actor_class(w.obs(), cfg["obs_groups"], "actor", w.num_actions, **actor_cfg)
    actor.load_state_dict(checkpoint(path))
    actor.eval()
    frames = [w.frame()] if record else None
    while w.steps < round(DURATION_S / POLICY_DT) and not w.cause and not w.floor_end:
        t = w.steps * POLICY_DT
        action = actor(w.obs())
        delta = np.zeros(r.model.nu)
        if pivot:
            w.try_start()
            p = w.pivot
            if p and p["landing_s"] is not None and t >= p["landing_s"] + .30:
                break
            if p and p["landing_s"] is None and t > p["start_s"] + PIVOT_TIMEOUT_S + .30:
                break
            start = p is not None and p["landing_s"] is None and t < p["start_s"] + PIVOT_TIMEOUT_S
            if start:
                delta[r.hip_pitch[w.outside]] += length
        else:
            start = t >= WARMUP_S
            if start:
                delta = probe_offset(r, "length", direction * length, t)
        if start:
            load = torch.as_tensor(w.loads[None] / r.weight, dtype=torch.float32)
            delta[r.hip_yaw] += hip_turn_offsets(load, torch.tensor([direction * turn]))[0].numpy()
        w.step(action, frames, ctrl_offset=delta)
    catches = [event for event in w.landings if event["t"] >= WARMUP_S]
    yaw_step, yaw_rate = None, None
    if len(catches) >= 3:
        heading = np.unwrap([row["yaw"] for row in catches])
        yaw_step = float(math.degrees(heading[-1] - heading[0]) / (len(catches) - 1))
        yaw_rate = float((heading[-1] - heading[0]) / (catches[-1]["t"] - catches[0]["t"]))
    p = w.pivot
    if p is not None:
        p["settled_yaw_deg"] = math.degrees(angle_delta(w.geometry()[1], p["start_heading"]))
        p["turned_at_landing"] = bool(p["landing_s"] is not None and p["held_contact"]
                                      and p["anchor_slip_m"] <= .02 and p["peak_clearance_m"] >= .02
                                      and direction * p["body_yaw_deg"] >= 5.
                                      and direction * p["swing_arc_deg"] >= 5.)
        p["strict_success"] = bool(p["turned_at_landing"] and not w.cause
                                   and w.data.time - p["landing_s"] >= .29
                                   and direction * p["settled_yaw_deg"] >= 5. and p["width_change_m"] <= .02)
    widths = [row["width"] for row in catches if row["side"] == w.outside]
    return dict(direction=direction, length=length, hip_turn_rad=turn, pivot_trial=pivot, seed=seed,
                yaw_deg_per_step=yaw_step, yaw_rate_rad_s=yaw_rate, catches=len(catches),
                end_s=float(w.data.time), fall=w.cause, pivot=p,
                outside_width_m=mean(widths) if widths else None), frames


def summarize(rows):
    keys = ("direction", "length", "hip_turn_rad", "pivot_trial")
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    summary = []
    for key, group in groups.items():
        entry = dict(zip(keys, key, strict=True), seeds=len(group), falls=sum(bool(r["fall"]) for r in group))
        if entry["pivot_trial"]:
            trials = [r["pivot"] for r in group if r["pivot"]]
            entry["strict_successes"] = sum(p["strict_success"] for p in trials)
            entry["turned_at_landing"] = sum(p["turned_at_landing"] for p in trials)
            entry["continuous_anchors"] = sum(p["held_contact"] and p["anchor_slip_m"] <= .02
                                              and p["landing_s"] is not None for p in trials)
            for field in ("body_yaw_deg", "swing_arc_deg", "support_s", "width_change_m", "settled_yaw_deg"):
                values = [p[field] for p in trials if field in p]
                entry[field] = mean(values) if values else None
        else:
            for field in ("yaw_deg_per_step", "yaw_rate_rad_s", "outside_width_m"):
                values = [r[field] for r in group if r[field] is not None]
                entry[field] = mean(values) if values else None
        summary.append(entry)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/m4b-a/updates_1500.pt"))
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    out = HERE / "runs" / "m4c-capacity"
    out.mkdir(parents=True, exist_ok=True)
    path = args.checkpoint.resolve()
    report_path = out / "probe.json"
    if args.render:
        report = json.loads(report_path.read_text())
        rows = report["runs"]
        walks = [r for r in report["summary"] if not r["pivot_trial"] and not r["falls"]
                 and r["yaw_deg_per_step"] is not None]
        pivots = [r for r in rows if r["pivot"] is not None and "body_yaw_deg" in r["pivot"]]
        best_pivot = max(pivots, key=lambda r: (r["pivot"]["strict_success"],
                         r["pivot"]["held_contact"], r["direction"] * r["pivot"]["body_yaw_deg"]))
        examples = [("pivot", best_pivot)]
        for direction, name in ((-1, "right"), (1, "left")):
            best = max((r for r in walks if r["direction"] == direction),
                       key=lambda r: direction * r["yaw_deg_per_step"])
            candidates = [r for r in rows if not r["pivot_trial"] and r["direction"] == direction
                          and r["length"] == best["length"] and r["hip_turn_rad"] == best["hip_turn_rad"]
                          and r["yaw_deg_per_step"] is not None]
            row = min(candidates, key=lambda r: abs(r["yaw_deg_per_step"] - best["yaw_deg_per_step"]))
            examples.append((name, row))
        for name, row in examples:
            result, frames = run(path, row["direction"], row["length"], row["hip_turn_rad"],
                                 row["seed"], row["pivot_trial"], record=True)
            if name != "pivot":
                caption = f"Seed {row['seed']} turned {result['yaw_deg_per_step']:+.2f} degrees per step while walking."
            else:
                p = result["pivot"]
                caption = (f"Seed {row['seed']} rotated {p['body_yaw_deg']:+.1f} degrees at touchdown. "
                           f"The outside placement changed by {p['width_change_m'] * 100:+.1f} cm.")
            publish(Rig(), out, f"m4c-{name}", frames, caption, frames[1]["t"], follow=True)
        return
    walking = [(0., 0.), (.10, 0.), (.16, 0.), (.10, .18), (.10, .36), (.16, .18), (.16, .36)]
    pivots = [(0., 0.), (.12, .18), (.12, .36), (.20, .36)]
    cases = [(path, d, x, yaw, seed, pivot) for d in (-1, 1)
             for pivot, settings in ((False, walking), (True, pivots))
             for x, yaw in settings for seed in range(8)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run, *case) for case in cases]
        rows = [future.result()[0] for future in futures]
    summary = summarize(rows)
    report_path.write_text(json.dumps(dict(summary=summary, runs=rows), indent=2) + "\n")
    for row in summary:
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
