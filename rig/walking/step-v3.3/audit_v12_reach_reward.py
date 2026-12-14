"""Check reward-only replay parity and measure residual clipping on archived short steps."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from audit_v12_distance import numpy_actor
from forward_step import write_json
from step_v12 import StepTaskV12


def init(checkpoint, weight, authority):
    global actor, base, shaped, names
    actor = numpy_actor(checkpoint)
    options = dict(strict_step=True, reach_ticks=25, action_rate_all=.020)
    base = StepTaskV12(**options, reach_reward=weight if authority else 0.)
    shaped = StepTaskV12(**options, reach_reward=weight, carry_authority=authority)
    names = [base.m.actuator(i).name for i in range(base.m.nu)]


def replay(archived):
    seed = archived["seed"]
    options = {"distance_mm": 5, "zero_shaping": True}
    obs, _ = base.reset(np.random.default_rng(seed), options)
    new_obs, _ = shaped.reset(np.random.default_rng(seed), options)
    short = not archived["step_success"] and 0. <= archived["forward_m"] < .0025
    carry = []
    total = shaped_total = 0.
    ticks = 0
    eligible = 0
    while True:
        np.testing.assert_array_equal(obs, new_obs)
        action = actor(obs)
        obs, reward, done, trunc, info = base.step(action)
        expanded = np.zeros(shaped.policy_action_shape, dtype=action.dtype)
        expanded[:len(action)] = action
        new_obs, new_reward, new_done, new_trunc, new_info = shaped.step(expanded)
        eligible += int(new_info.get("carry_authority_active", False))
        if shaped.carry_authority:
            assert reward == new_reward
        assert (done, trunc) == (new_done, new_trunc)
        for field in ("qpos", "qvel", "ctrl", "qacc_warmstart"):
            np.testing.assert_array_equal(getattr(base.d, field), getattr(shaped.d, field))
        if short and info["step_phase"] == "carry":
            carry.append(action[:base.m.nu].copy())
        total += reward
        shaped_total += new_reward
        ticks += 1
        if done or trunc:
            for field in ("step_success", "fell", "landing_forward_m", "forward_m"):
                assert info[field] == new_info[field]
            for field in ("step_success", "fell"):
                assert info[field] == archived[field]
            components = new_info["reward_sums"]
            np.testing.assert_allclose(shaped_total, sum(components.values()), atol=1e-7, rtol=0.)
            reach_delta = sum(components[key] - info["reward_sums"].get(key, 0.)
                              for key in ("forward_reach", "forward_speed"))
            np.testing.assert_allclose(shaped_total - total, reach_delta,
                                       atol=1e-7, rtol=0.)
            actions = np.asarray(carry).reshape(-1, base.m.nu)
            return dict(seed=seed, ticks=ticks, short=short, carry_ticks=len(carry), full=info["step_success"],
                        fell=info["fell"], authority_eligible_ticks=eligible, forward_reach=components["forward_reach"],
                        forward_speed=components["forward_speed"],
                        low=dict(zip(names, np.count_nonzero(actions <= -1., axis=0).tolist())),
                        high=dict(zip(names, np.count_nonzero(actions >= 1., axis=0).tolist())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--carry-authority", type=float, default=0.,
                        help="compare with the same reward and a zero-padded authority action")
    args = parser.parse_args()
    archived = json.loads(args.archive.read_text(encoding="utf-8"))["validation"]["cases"]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                             initializer=init, initargs=(args.checkpoint, 1., args.carry_authority)) as pool:
        cases = list(pool.map(replay, archived, chunksize=2))
    carry_ticks = sum(case["carry_ticks"] for case in cases)
    saturation = {}
    for name in cases[0]["low"]:
        low = sum(case["low"][name] for case in cases)
        high = sum(case["high"][name] for case in cases)
        saturation[name] = dict(low=low, high=high, fraction=(low + high) / carry_ticks)
    summary = dict(exact_ticks=sum(case["ticks"] for case in cases), full=sum(case["full"] for case in cases),
                   falls=sum(case["fell"] for case in cases), short_cases=sum(case["short"] for case in cases),
                   authority_eligible_ticks=sum(case["authority_eligible_ticks"] for case in cases),
                   authority_eligible_cases=sum(case["authority_eligible_ticks"] > 0 for case in cases),
                   saturation_carry_ticks=carry_ticks, saturation=saturation)
    write_json(args.out, dict(checkpoint=str(args.checkpoint), archive=str(args.archive),
                              reach_reward=1., carry_authority=args.carry_authority, summary=summary, cases=cases))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
