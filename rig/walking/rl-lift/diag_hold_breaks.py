"""Why do non-fall failures stop holding early? Trace each validation episode tick by tick and report, for the
longest clear-seated run, what ended it (cap touched, shoe under/over-loaded, clearance lost, or the phase left
lift/hold), plus how fragmented the airborne time was. Diagnostic only; nothing is trained or changed."""
import argparse
import collections
import json
from pathlib import Path

import numpy as np


def longest(trace, lo, hi, gap):
    """Longest clear-seated run if the shoe band were [lo, hi] and runs of up to `gap` bad ticks were bridged."""
    best = run = bad = 0
    for active, airborne, shoe in trace:
        if active and airborne and lo <= shoe <= hi:
            run, bad = run + 1, 0
        elif run and bad < gap and active and airborne:
            bad += 1
        else:
            run = bad = 0
        best = max(best, run)
    return best


def counterfactual(rows):
    """Rescore the hold on recorded traces, keeping their observed replant outcome."""
    out = {}
    for lo, hi in ((20., 40.), (18., 42.), (15., 45.)):
        for gap in (0, 1, 2):
            out[f"band {lo:g}-{hi:g} gap {gap}"] = sum(
                r["replanted"] and longest(r["trace"], lo, hi, gap) >= r["need_ticks"]
                for r in rows)
    return out


def main():
    import torch
    from stable_baselines3 import PPO

    from lift_env import LiftEvalEnvV8
    from lift_task_v6 import CLEARANCE_GATE_M
    from lift_task_v8 import window_time
    from lift_v7_rules import INITIAL_GOAL, VALIDATION_SEEDS
    from lift_v8g import oracle_env

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--bias-profile", type=Path, required=True)
    p.add_argument("--shoe-gap-ticks", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.shoe_gap_ticks < 0:
        p.error("--shoe-gap-ticks must be nonnegative")
    torch.set_num_threads(1)
    model = PPO.load(a.policy, device="cpu")
    env = oracle_env(LiftEvalEnvV8, bias_profile=a.bias_profile, shoe_gap_ticks=a.shoe_gap_ticks)
    rows = []
    for seed in VALIDATION_SEEDS:
        env.assign_cases([seed], INITIAL_GOAL)
        obs, _ = env.reset()
        t = env.task
        trace = []
        while True:
            within_window = 0. <= window_time(t, t.k - t.peak_tick) < t.window
            counted = within_window and t.phase in ("approach", "lift", "hold")
            obs, _, done, trunc, info = env.step(model.predict(obs, deterministic=True)[0])
            trace.append((t.phase, t.caps[1], t.shoes[1], info["clearance_mm"] / 1000., t.seated_hold_ticks,
                          info["right_cap_N"] < 5. and info["clearance_mm"] / 1000. > 0., counted and not info["fell"]))
            if done or trunc:
                break
        ticks = np.array([r[4] for r in trace])
        best = int(ticks.max())
        end = int(np.argmax(ticks)) + 1  # first tick after the longest run
        reason = "episode_end"
        if end < len(trace):
            ph, cap, shoe, clr = trace[end][:4]
            reasons = [name for name, bad in (("left_lift_hold:" + ph, ph not in ("lift", "hold")),
                                              ("cap>=5N", cap >= 5.), ("shoe<20N", shoe < 20.),
                                              ("shoe>40N", shoe > 40.),
                                              ("clear<=0", clr <= 0.)) if bad]
            reason = "+".join(reasons) or "other"
        segments = np.diff(np.r_[0, (ticks > 0).astype(int), 0])
        airborne = sum(r[5] for r in trace if r[0] in ("lift", "hold"))
        rows.append({"seed": seed, "success": bool(info["target_replanted"]), "fell": bool(info["fell"]),
                     "replanted": bool(info["replanted"]), "best_ticks": best, "best_s": best * t.period, "need_ticks": t.hold_ticks,
                     "break_reason": reason, "seated_segments": int((segments == 1).sum()),
                     "airborne_ticks_in_lift": int(airborne),
                     "shoe_at_break": float(trace[end][2]) if end < len(trace) else None,
                     "cap_at_break": float(trace[end][1]) if end < len(trace) else None,
                     "trace": [[bool(r[6]), bool(r[5]), round(float(r[2]), 2)] for r in trace]})
        print(seed, rows[-1]["success"], best, reason, flush=True)
    fails = [r for r in rows if not r["success"] and not r["fell"]]
    summary = {"policy": str(a.policy), "shoe_gap_ticks": a.shoe_gap_ticks, "clearance_gate_m": CLEARANCE_GATE_M,
               "nofall_failures": len(fails),
               "break_reasons": collections.Counter(r["break_reason"] for r in fails).most_common(),
               "success_break_reasons": collections.Counter(r["break_reason"] for r in rows if r["success"]).most_common(),
               "fail_segments": collections.Counter(r["seated_segments"] for r in fails).most_common(),
               "fail_airborne_ge_need": sum(r["airborne_ticks_in_lift"] >= r["need_ticks"] for r in fails),
               "rows": rows}
    summary["counterfactual_full_successes"] = counterfactual(rows)
    a.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
