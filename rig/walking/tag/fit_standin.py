"""Measure how the real walker answers (speed, turn) commands and fit the fast stand-in used to train navigators.

Drives the frozen walker with random command sequences (each held 1-4 gait cycles) from random start headings and
records, per 0.8 s gait cycle, the commanded (v, w) and the cycle-averaged measured forward speed and turn rate.
Fits a per-cycle first-order response  m[k+1] = m[k] + a * (gain * cmd[k] + bias - m[k])  for each channel, plus
the residual noise, and writes standin.json.

python rig/walking/tag/fit_standin.py [--checkpoint PATH] [--runs 24] [--cycles 40]
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def one_run(args):
    seed, checkpoint, cycles = args
    import torch
    torch.set_num_threads(1)
    from walker import SPEED_RANGE, TURN_LIMIT, Walker, CYCLE_STEPS
    rng = np.random.default_rng(seed)
    walker = Walker(checkpoint, start_xy=(0., 0.), start_heading=rng.uniform(-np.pi, np.pi), pushes=True, seed=seed)
    rows, hold, v_cmd, w_cmd = [], 0, 0., 0.
    x0, y0, h0 = walker.pose()
    for k in range(cycles):
        if hold == 0:
            mode = rng.random()
            v_cmd = 0. if mode < .15 else (rng.uniform(-.3, -.1) if mode < .35 else rng.uniform(.15, .7))
            w_cmd = 0. if rng.random() < .35 else rng.uniform(-TURN_LIMIT, TURN_LIMIT)
            hold = int(rng.integers(1, 5))
        hold -= 1
        x, y, h = walker.pose()
        # Stay on the floor: head back toward the middle when near an edge.
        if max(abs(x), abs(y)) > 2.8:
            v_cmd, w_cmd = .3, float(np.clip(np.angle(np.exp(1j * (np.arctan2(-y, -x) - h))), -.3, .3))
        walker.command(v_cmd, w_cmd)
        ok = walker.cycle()
        x1, y1, h1 = walker.pose()
        dt = CYCLE_STEPS * .02
        v_meas = ((x1 - x) * np.cos(h) + (y1 - y) * np.sin(h)) / dt
        w_meas = float(np.angle(np.exp(1j * (h1 - h)))) / dt
        rows.append((v_cmd, w_cmd, v_meas, w_meas, float(ok)))
        if not ok:
            break
    return rows


def fit(cmd, prev, meas):
    """Least squares for meas = prev + a*(g*cmd + b - prev)  ->  meas - prev = a*g*cmd + a*b - a*prev."""
    A = np.stack([cmd, np.ones_like(cmd), -prev], axis=1)
    coef, *_ = np.linalg.lstsq(A, meas - prev, rcond=None)
    ag, ab, a = coef
    resid = meas - (prev + A @ coef)
    return dict(a=float(a), gain=float(ag / a), bias=float(ab / a), noise=float(resid.std()))


def fit_turn(cmd, prev, meas):
    """As fit, with separate gains for left (cmd > 0) and right (cmd < 0) turns."""
    A = np.stack([np.maximum(cmd, 0.), np.minimum(cmd, 0.), np.ones_like(cmd), -prev], axis=1)
    coef, *_ = np.linalg.lstsq(A, meas - prev, rcond=None)
    agl, agr, ab, a = coef
    resid = meas - (prev + A @ coef)
    return dict(a=float(a), gain=float((agl + agr) / (2 * a)), gain_left=float(agl / a), gain_right=float(agr / a),
                bias=float(ab / a), noise=float(resid.std()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--runs", type=int, default=24)
    p.add_argument("--cycles", type=int, default=40)
    p.add_argument("--out", default=str(HERE / "standin.json"))
    a = p.parse_args()
    from walker import DEFAULT_CHECKPOINT
    ckpt = a.checkpoint or str(DEFAULT_CHECKPOINT)
    with Pool(min(a.runs, 16)) as pool:
        runs = pool.map(one_run, [(s, ckpt, a.cycles) for s in range(a.runs)])
    falls = sum(1 for r in runs if r and not r[-1][4])
    data = np.array([row for r in runs for row in r])
    # Pairs within a run: previous measured value is the state.
    cmd_v, cmd_w, prev_v, prev_w, mv, mw = [], [], [], [], [], []
    for r in runs:
        r = np.array(r)
        for k in range(1, len(r)):
            if not r[k, 4]:
                continue
            cmd_v.append(r[k, 0]); cmd_w.append(r[k, 1])
            prev_v.append(r[k - 1, 2]); prev_w.append(r[k - 1, 3])
            mv.append(r[k, 2]); mw.append(r[k, 3])
    arr = [np.array(x) for x in (cmd_v, cmd_w, prev_v, prev_w, mv, mw)]
    out = dict(checkpoint=Path(ckpt).name, cycles=len(arr[0]), falls=falls, runs=a.runs,
               speed=fit(arr[0], arr[2], arr[4]), turn=fit_turn(arr[1], arr[3], arr[5]))
    # How well does each channel follow its command at steady state (held >= 2 cycles)?
    out["speed_range_seen"] = [float(data[:, 2].min()), float(data[:, 2].max())]
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
