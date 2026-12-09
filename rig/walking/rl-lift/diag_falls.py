"""Replay given validation seeds with a policy and print what happens tick by tick from the lift to the fall:
phase, cap/shoe forces (both sides), lean, height drop, hand pull, and which fall condition fired."""
import argparse
from pathlib import Path

import numpy as np


def main():
    import torch
    from stable_baselines3 import PPO

    from lift_env import LiftEvalEnvV8
    from lift_v7_rules import INITIAL_GOAL
    from lift_v8g import oracle_env

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--bias-profile", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--shoe-gap-ticks", type=int, default=1)
    p.add_argument("--every", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(1)
    model = PPO.load(a.policy, device="cpu")
    env = oracle_env(LiftEvalEnvV8, bias_profile=a.bias_profile, shoe_gap_ticks=a.shoe_gap_ticks)
    for seed in a.seeds:
        env.assign_cases([seed], INITIAL_GOAL)
        obs, _ = env.reset()
        t = env.task
        rig, d = t.rig, t.d
        z0 = rig.initial[2]
        print(f"\n=== seed {seed}  hold goal {t.hold_s:.2f}s  period {t.period * 1000:.0f} ms")
        print(" tick phase     capL   capR  shoeL  shoeR  lean   dz_mm  pull_N  seat  vxy   bodycontact")
        rows = []
        while True:
            obs, _, done, trunc, info = env.step(model.predict(obs, deterministic=True)[0])
            lean = float(np.degrees(np.arccos(np.clip(d.xmat[rig.body, 8], -1., 1.))))
            loads = rig.loads()
            rows.append((t.k, t.phase, t.caps[0], t.caps[1], t.shoes[0], t.shoes[1], lean,
                         1000 * (d.qpos[2] - z0), info.get("filtered_pull_N", float("nan")),
                         t.seated_hold_ticks, float(np.linalg.norm(d.qvel[:2])), bool(loads[2])))
            if done or trunc:
                break
        start = next((i for i, r in enumerate(rows) if r[1] != "approach"), 0)
        for i, r in enumerate(rows[start:], start):
            if (i - start) % a.every == 0 or i >= len(rows) - 6:
                print(f"{r[0]:5d} {r[1]:9s}{r[2]:6.0f} {r[3]:6.0f} {r[4]:6.0f} {r[5]:6.0f} {r[6]:5.1f} {r[7]:7.1f} "
                      f"{r[8]:7.2f} {r[9]:4d} {r[10]:5.2f}  {r[11]}")
        print(f"result: fell={info['fell']} replanted={info['replanted']} target={info['target_replanted']} "
              f"hold={info['clear_seated_hold_s']:.3f}s hold_at_replant={info['hold_time_at_replant_s']}")


if __name__ == "__main__":
    main()
