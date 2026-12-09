"""Run the same v4 policy on fixed seeds across v6 pull-filter settings."""

import argparse
from pathlib import Path

from lift_task_v4 import EVAL_SEEDS
from lift_task_v6 import SEATED_HOLD_GATE_S, TAUS_MS, select_tau
from smoke import TAU_REPORT, evaluate, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=TAU_REPORT)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")

    import torch
    from stable_baselines3 import PPO
    from lift_env import LiftEnvV4, LiftEnvV6

    torch.set_num_threads(1)
    model = PPO.load(args.policy, device="cpu")
    reference = LiftEnvV4()
    reference.task.sample_above_goal = False
    width = reference.observation_space.shape[0]
    try:
        if model.observation_space.shape != (width,) or model.action_space.shape != reference.action_space.shape:
            parser.error("policy must have the v4 observation and action shapes")
        baseline = evaluate(model, reference, EVAL_SEEDS, observation_width=width)
    finally:
        reference.close()
    candidates = {}
    for tau in TAUS_MS:
        env = LiftEnvV6(pull_tau_ms=tau)
        try:
            # The observation prefix is what the zero-padded warm start sees.
            candidates[tau] = evaluate(model, env, EVAL_SEEDS, observation_width=width)
        finally:
            env.close()
        result = candidates[tau]
        print(f"{tau:2} ms: {result['replants']}/36 replants, "
              f"{result['successes']}/36 full, {result['falls']} falls", flush=True)

    selected, comparisons = select_tau(baseline["cases"], {tau: r["cases"] for tau, r in candidates.items()})
    save(args.out, {"policy": str(args.policy), "seeds": EVAL_SEEDS, "hold_gate_s": SEATED_HOLD_GATE_S,
                    "retained_fraction": .8, "selected_tau_ms": selected, "comparisons": comparisons,
                    "v4_reference": baseline, "v6_candidates": candidates})
    if selected is None:
        raise SystemExit(f"No tau retained the required v4 holds. See {args.out}")
    print(f"Selected {selected} ms. See {args.out}", flush=True)


if __name__ == "__main__":
    main()
