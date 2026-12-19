"""Sample the frozen walker's cycle fall hazard and fit a logistic model."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F

from brake_nav import (DEFAULT_CHECKPOINT, DEFAULT_MODEL, EPISODE_CYCLES, SPEED_RANGE, TURN_LIMIT,
                       WalkerWorld, run_path, wall_clearance)

COLUMNS = ("env_id", "v_prev_cmd", "w_prev_cmd", "v_cmd", "w_cmd", "dv", "dw",
           "v_meas", "w_meas", "tilt_rad", "v_end", "w_end", "tilt_end_rad",
           "clearance_start", "clearance_end", "fell")
FULL_FEATURES = COLUMNS[1:10] + ("v_meas_sq", "w_meas_sq", "abs_vw", "abs_dv", "abs_dw")
COMMAND_FEATURES = ("v_cmd", "w_cmd", "dv", "dw", "v_prev_cmd", "w_prev_cmd",
                    "v_cmd_sq", "abs_v_cmd_w_cmd", "w_cmd_sq", "abs_dv", "abs_dw")
START_CLEARANCE, END_CLEARANCE = (COLUMNS.index(key) for key in ("clearance_start", "clearance_end"))
RIDGE = 0.001


def sample_commands(world, previous):
    draw = world.rand(world.n)
    lo, hi = SPEED_RANGE
    jump = world.rand(world.n, 2)
    jump[:, 0] = lo + (hi - lo) * jump[:, 0]
    jump[:, 1] = TURN_LIMIT * (2. * jump[:, 1] - 1.)
    reverse = (draw >= 0.85) & (previous[:, 0] >= 0.8) & (previous[:, 1].abs() >= 0.2)
    jump[reverse, 0] = previous[reverse, 0]
    jump[reverse, 1] = -previous[reverse, 1]
    return torch.where((draw < 0.45)[:, None], previous, jump)


@torch.no_grad()
def collect(a, out):
    world = WalkerWorld(a.envs, a.device, a.checkpoint, a.seed)
    world.reset(torch.ones(a.envs, dtype=torch.bool, device=a.device), a.start_half)
    age = torch.zeros(a.envs, dtype=torch.long, device=a.device)
    env_id = torch.arange(a.envs, device=a.device)
    previous = torch.zeros(a.envs, 2, device=a.device)
    # Valid rows are a prefix up to the count recorded in hazard.json.
    trace = np.lib.format.open_memmap(out / "hazard_cycles.npy", mode="w+", dtype=np.float32,
                                      shape=(a.samples, len(COLUMNS)))
    n = batch = skipped = 0
    start = time.perf_counter()
    while n < a.samples:
        before = world.motion()
        clearance_start = wall_clearance(world.pose()[:, :2], world.arena_half)
        cmd = sample_commands(world, previous)
        cause, pose, after = world.cycle(cmd)
        fell = cause != 0
        clearance_end = wall_clearance(pose[:, :2], world.arena_half)
        rows = torch.cat([env_id[:, None], previous, cmd, cmd - previous,
                          before, after, clearance_start[:, None], clearance_end[:, None],
                          fell[:, None]], dim=1)
        eligible = age > 0
        rows = rows[eligible][:a.samples - n]
        trace[n:n + len(rows)] = rows.cpu().numpy()
        n += len(rows)
        skipped += a.envs - int(eligible.sum())
        age += 1
        done = fell | (age >= EPISODE_CYCLES)
        world.reset(done, a.start_half)
        age.masked_fill_(done, 0)
        previous = cmd.masked_fill(done[:, None], 0.)
        batch += 1
        if batch % 50 == 0 or n >= a.samples:
            print(f"batch {batch}, {n}/{a.samples} cycles in {time.perf_counter() - start:.1f}s", flush=True)
    trace.flush()
    return trace, dict(cycle_batches=batch, skipped_first_cycles=skipped,
                       arena_half=world.arena_half, model=str(a.model),
                       start_half=a.start_half if a.start_half is not None else world.arena_half - 1.1,
                       collection_s=time.perf_counter() - start)


def features(raw):
    dv, dw, v, w = raw[..., 4:8].unbind(dim=-1)
    return torch.cat([raw, torch.stack([v.square(), w.square(), (v * w).abs(),
                                       dv.abs(), dw.abs()], dim=-1)], dim=-1)


def command_features(raw):
    v_prev, w_prev, v, w, dv, dw = raw[..., :6].unbind(dim=-1)
    return torch.stack([v, w, dv, dw, v_prev, w_prev, v.square(), (v * w).abs(),
                        w.square(), dv.abs(), dw.abs()], dim=-1)


@torch.no_grad()
def fit(trace, device, clusters, bootstrap, seed, transform=features):
    data = torch.as_tensor(trace, device=device, dtype=torch.float64)  # float32 Newton stalls on 2e6 rows
    x = transform(data[:, 1:10])
    mean, sd = x.mean(dim=0), x.std(dim=0, unbiased=False).clamp_min(1e-7)
    x = F.pad((x - mean) / sd, (1, 0), value=1.)
    y = data[:, -1]
    if not 0 < y.sum().item() < len(y):
        raise ValueError("Logistic fit needs both falls and non-falls")
    ridge = x.new_full((x.shape[1],), RIDGE)
    ridge[0] = 0.
    beta = torch.zeros_like(ridge)
    beta[0] = torch.logit(y.mean())

    def curvature(beta):
        p = (x @ beta).sigmoid()
        hessian = (x.T @ (x * (p * (1. - p))[:, None])) / len(y) + torch.diag(ridge)
        return p, hessian

    def loss(beta):
        return F.binary_cross_entropy_with_logits(x @ beta, y) + 0.5 * (ridge * beta.square()).sum()

    for iteration in range(1, 31):
        p, hessian = curvature(beta)
        gradient = (x.T @ (p - y)) / len(y) + ridge * beta
        step = torch.linalg.solve(hessian, gradient)
        if step.abs().max().item() < 1e-6:
            break
        current = loss(beta)
        step_scale = 1.
        for _ in range(20):
            candidate = beta - step_scale * step
            if loss(candidate) <= current:
                beta = candidate
                break
            step_scale *= 0.5
        else:
            raise RuntimeError("Logistic line search failed")
    else:
        raise RuntimeError("Logistic fit did not converge")
    # One-step cluster bootstrap. Resample complete trajectories by simulator slot using
    # their summed scores, preserving dependence between cycles and resets in that slot.
    p, hessian = curvature(beta)
    score = x * (y - p)[:, None]
    group = x.new_zeros(clusters, x.shape[1])
    group.index_add_(0, data[:, 0].long(), score)
    group = group[torch.bincount(data[:, 0].long(), minlength=clusters) > 0]
    if len(group) < 2:
        raise ValueError("Cluster bootstrap needs at least two simulator slots")
    gen = torch.Generator(device=device).manual_seed(seed + 100)
    picks = torch.randint(len(group), (bootstrap, len(group)), generator=gen, device=device)
    score_delta = (group[picks].sum(dim=1) - group.sum(dim=0)) / len(y)
    draws = beta + torch.linalg.solve(hessian, score_delta.T).T
    return mean.float().cpu(), sd.float().cpu(), beta.float().cpu(), draws.float().cpu(), len(group), iteration


def coefficient_summary(mean, sd, beta, draws, feature_names):
    def raw_units(standardized):
        weights = standardized[..., 1:] / sd
        intercept = standardized[..., 0] - (weights * mean).sum(dim=-1)
        return torch.cat([intercept[..., None], weights], dim=-1)

    raw, raw_draws = raw_units(beta), raw_units(draws)
    probs = torch.tensor([0.025, 0.975])
    intervals = torch.quantile(raw_draws, probs, dim=0).T
    std_intervals = torch.quantile(draws, probs, dim=0).T
    names = ("intercept",) + feature_names
    return {key: dict(coefficient=raw[i].item(), interval_95=intervals[i].tolist(),
                      standardized_coefficient=beta[i].item(),
                      standardized_interval_95=std_intervals[i].tolist())
            for i, key in enumerate(names)}


def hazard_plot(path, mean, sd, beta):
    width, height = 400, 245
    v, w = torch.meshgrid(torch.linspace(*SPEED_RANGE, width),
                          torch.linspace(TURN_LIMIT, 0., height), indexing="xy")
    image = Image.new("RGB", (960, 370), "white")
    draw = ImageDraw.Draw(image)
    draw.text((24, 16), "Predicted fall probability per 0.8 s cycle (upright at cycle start)", fill="#16243b")
    panels = []
    for large_jump in (False, True):
        # Assume the walker tracks its previous command, and an upright torso at cycle start.
        old_v = (v - 0.9).clamp_min(SPEED_RANGE[0]) if large_jump else v
        old_w = (w - 0.6).clamp_min(-TURN_LIMIT) if large_jump else w
        # Average both turn directions; the fit itself retains left/right asymmetry.
        probs = []
        for sign in (-1, 1):
            raw = torch.stack([old_v, sign * old_w, v, sign * w, v - old_v, sign * (w - old_w),
                               old_v, sign * old_w, torch.zeros_like(v)], dim=-1)
            probs.append((beta[0] + ((features(raw) - mean) / sd) @ beta[1:]).sigmoid())
        panels.append((probs[0] + probs[1]) / 2)
    max_prob = max(1e-9, max(p.max().item() for p in panels))

    def color(value):
        return np.stack([248. - 191. * value, 250. - 210. * value, 255. - 128. * value], axis=-1).astype("uint8")

    for index, (title, prob) in enumerate(zip(("Held command", "Jump: up to +0.9 m/s and 0.6 rad/s"), panels)):
        left, top = 62 + 455 * index, 61
        draw.text((left, 41), title, fill="#16243b")
        image.paste(Image.fromarray(color(prob.numpy() / max_prob)), (left, top))
        for frac in (0., 0.5, 1.):
            x, y = left + round(frac * (width - 1)), top + round((1. - frac) * (height - 1))
            draw.text((x, top + height + 5), f"{SPEED_RANGE[0] + frac * (SPEED_RANGE[1] - SPEED_RANGE[0]):.2f}",
                      fill="black", anchor="mt")
            draw.text((left - 6, y), f"{frac * TURN_LIMIT:.1f}", fill="black", anchor="rm")
        draw.text((left + width // 2, 329), "Commanded speed (m/s)", fill="black", anchor="mt")
    draw.text((22, 160), "|turn|", fill="black", anchor="mt")
    draw.text((22, 175), "rad/s", fill="black", anchor="mt")
    legend = np.tile(np.linspace(0., 1., 200), (10, 1))
    image.paste(Image.fromarray(color(legend)), (275, 350))
    draw.text((270, 355), "0%", fill="black", anchor="rm")
    draw.text((482, 355), f"{100 * max_prob:.3g}% fall probability", fill="black", anchor="lm")
    image.save(path)


def event_rate(fell):
    n, falls = len(fell), int(fell.sum(dtype=np.float64))
    rate, interval = None, None
    if n:
        rate = falls / n
        z = 1.959963984540054
        scale = 1. + z * z / n
        center = (rate + z * z / (2 * n)) / scale
        width = z * math.sqrt((rate * (1. - rate) + z * z / (4 * n)) / n) / scale
        interval = [0. if falls == 0 else center - width,
                    1. if falls == n else center + width]
    return dict(cycles=n, falls=falls, fall_rate=rate, wilson_95=interval)


def binned_rates(trace, open_trace):
    v_edges = np.linspace(*SPEED_RANGE, 7, dtype=np.float32)
    w_edges = np.linspace(0., TURN_LIMIT, 4, dtype=np.float32)
    v_bins = np.searchsorted(v_edges[1:-1], open_trace[:, 3], side="right")
    w_bins = np.searchsorted(w_edges[1:-1], np.abs(open_trace[:, 4]), side="right")
    command_bins = [
        dict(v_cmd=[float(v_edges[i]), float(v_edges[i + 1])],
             abs_w_cmd=[float(w_edges[j]), float(w_edges[j + 1])],
             **event_rate(open_trace[(v_bins == i) & (w_bins == j), -1]))
        for i in range(6) for j in range(3)
    ]
    edges = (0., 1., 2., 4., 8., None)
    clearance = trace[:, START_CLEARANCE]
    wall_bins = np.searchsorted(edges[1:-1], clearance, side="right")
    wall_bins[clearance == 8.] = 3
    clearance_bins = [
        dict(clearance_start_m=[lo, hi], **event_rate(trace[wall_bins == i, -1]))
        for i, (lo, hi) in enumerate(zip(edges, edges[1:]))
    ]
    return command_bins, clearance_bins


def analyze(a, out, trace, collection):
    fit_start = time.perf_counter()
    open_trace = trace[(trace[:, START_CLEARANCE] > a.min_clearance)
                       & (trace[:, END_CLEARANCE] > a.min_clearance)]
    overall = event_rate(trace[:, -1])
    open_floor = event_rate(open_trace[:, -1])
    print(f"All sampled cycles: {overall['falls']}/{overall['cycles']} falls; "
          f"open floor: {open_floor['falls']}/{open_floor['cycles']} falls", flush=True)
    command_bins, clearance_bins = binned_rates(trace, open_trace)
    for label, bins in (("Open-floor speed × turn", command_bins), ("Start clearance", clearance_bins)):
        print(f"{label} fall/cycle counts: " +
              ", ".join(f"{row['falls']}/{row['cycles']}" for row in bins), flush=True)
    summary = dict(samples=overall["cycles"], falls=overall["falls"], fall_rate=overall["fall_rate"],
                   nonfalls=overall["cycles"] - overall["falls"], envs=a.envs, seed=a.seed,
                   open_floor=open_floor, min_clearance=a.min_clearance, trace_columns=COLUMNS,
                   bootstrap_replicates=a.bootstrap, bootstrap_method="one-step simulator-slot cluster bootstrap",
                   ridge_standardized=RIDGE, open_floor_command_bins=command_bins,
                   start_clearance_bins=clearance_bins, **collection)
    for key, transform, names in (("command_model", command_features, COMMAND_FEATURES),
                                  ("full_model", features, FULL_FEATURES)):
        mean, sd, beta, draws, clusters, iterations = fit(
            open_trace, a.device, a.envs, a.bootstrap, a.seed, transform)
        coefficients = coefficient_summary(mean, sd, beta, draws, names)
        ranking = sorted(names, key=lambda name: abs(coefficients[name]["standardized_coefficient"]),
                         reverse=True)
        summary[key] = dict(features=names, coefficients=coefficients, bootstrap_clusters=clusters,
                            newton_iterations=iterations, ranked_by_absolute_standardized_effect=ranking,
                            intervals_excluding_zero=[
                                name for name in ranking
                                if math.prod(coefficients[name]["standardized_interval_95"]) > 0.])
        print(f"{key} converged in {iterations} Newton iterations; "
              f"top standardized effects: {', '.join(ranking[:3])}", flush=True)
    summary["full_model"]["covariate_timing"] = "measured velocity and torso tilt at cycle start"
    summary["fit_s"] = time.perf_counter() - fit_start
    hazard_plot(out / "hazard.png", mean, sd, beta)
    summary["analysis_s"] = time.perf_counter() - fit_start
    summary["elapsed_s"] = collection["collection_s"] + summary["analysis_s"]
    (out / "hazard.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def run(a):
    a.model = a.model.resolve(strict=True)
    os.environ["TAKEUMA_MODEL"] = str(a.model)
    out = run_path(a.name)
    out.mkdir(parents=True, exist_ok=True)
    trace, collection = collect(a, out)
    analyze(a, out, trace, collection)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="hazard")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--model", type=Path, default=Path(os.environ.get("TAKEUMA_MODEL", DEFAULT_MODEL)))
    parser.add_argument("--start-half", type=float)
    parser.add_argument("--min-clearance", type=float, default=2.)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument("--samples", type=int, default=2_000_000)
    parser.add_argument("--bootstrap", type=int, default=400)
    args = parser.parse_args()
    if min(args.samples, args.envs, args.bootstrap) < 2:
        parser.error("samples, envs and bootstrap must be at least 2")
    if not math.isfinite(args.min_clearance) or args.min_clearance < 0.:
        parser.error("min-clearance must be finite and nonnegative")
    run(args)
