"""Physics-only v7 checks, including the parallel result collector."""

import numpy as np

from lift_task_v6 import LiftTaskV6
from lift_v7_rules import (
    AGGRESSIVE, ASSIST_START_N, CALM, INITIAL_GOAL, TEST_SEEDS, TRAIN_SEED_MAX,
    TRAIN_SEED_MIN, VALIDATION_SEEDS, PPOStage, ValidationRules, assist_at,
    sample_train_seed, wilson_lcb,
)
from lift_v7_train import evaluate_parallel


def check_phase_machine(env):
    assert len(VALIDATION_SEEDS) == 120 and len(TEST_SEEDS) == 36
    assert not set(VALIDATION_SEEDS) & set(TEST_SEEDS)
    assert max((*VALIDATION_SEEDS, *TEST_SEEDS)) < TRAIN_SEED_MIN
    rng = np.random.default_rng(33)
    assert all(TRAIN_SEED_MIN <= sample_train_seed(rng) < TRAIN_SEED_MAX for _ in range(200))
    assert .58 < wilson_lcb(83, 120) < .61
    assert wilson_lcb(72, 120) < .60 and wilson_lcb(90, 120) >= .60
    assert wilson_lcb(0, 120) == 0.

    rules = ValidationRules()
    strong = {"wilson_lcb": wilson_lcb(90, 120), "falls": 0, "mean_pull_slew_rms_N_s": 15.}
    fall = {**strong, "falls": 1}
    assert rules.record(strong, strong, 0) == (True, False)
    rules.record(strong, strong, 100_000)
    assert rules.goal == INITIAL_GOAL
    rules.record(fall, fall, 200_000)
    assert rules.goal == INITIAL_GOAL and rules.qualifying_evals == 0
    assert rules.record(strong, strong, 300_000) == (False, True)
    rules.record(strong, strong, 400_000)
    assert rules.goal == .17
    improved = {**strong, "wilson_lcb": wilson_lcb(91, 120)}
    assert rules.record(improved, improved, 500_000) == (True, False) and rules.stale_evals == 0

    stage = PPOStage()
    assert stage.update(0, falls=0) == stage.update(99_999, clip_fraction=.25) == AGGRESSIVE
    assert stage.update(100_000, falls=1) == CALM
    assert stage.switch["reason"] == "validation_falls_increased"
    stage = PPOStage()
    assert stage.update(50_000, clip_fraction=.251) == CALM
    assert stage.update(100_000, clip_fraction=.01) == CALM
    assert PPOStage().update(250_000) == CALM

    options = {"randomize": False}
    initial, _ = env.reset(np.random.default_rng(33), options)
    reference, _ = LiftTaskV6(0).reset(np.random.default_rng(33), options)
    np.testing.assert_array_equal(initial[:len(reference)], reference)
    np.testing.assert_allclose(np.linalg.norm(initial[-4:-1]), 1., atol=1e-7)
    assert assist_at(0) == ASSIST_START_N and assist_at(250_000) == ASSIST_START_N / 2
    assert assist_at(500_000) == assist_at(1_000_000) == 0.
    baseline = env.pull_reference(1.)
    env.set_pull_assist(ASSIST_START_N)
    assert env.pull_reference(1.) == baseline  # pending until the next reset
    obs, _ = env.reset(np.random.default_rng(33), options)
    assert obs[-1] == 1. and np.isclose(env.pull_reference(1.), baseline + ASSIST_START_N)
    rewards = []
    for _ in range(env.end_tick):
        obs, reward, done, truncated, info = env.step(np.zeros(env.action_shape, dtype=np.float32))
        assert np.isfinite(obs).all() and np.isfinite(reward) and 0 <= info["filtered_pull_N"] <= 45.
        rewards.append(reward)
        if done or truncated:
            break
    assert done or truncated
    np.testing.assert_allclose(sum(rewards), sum(info["reward_sums"].values()))
    env.set_pull_assist(0.)
    check_parallel_collector()
    return {"checks": ["disjoint_seed_pools", "wilson_curriculum_and_patience", "ppo_guard_switches",
                       "v6_observation_prefix", "assist_reset_and_anneal", "batched_eval_accounting"],
            "assisted_zero_action": {"ticks": len(rewards), "fell": info["fell"],
                                     "replanted": info["replanted"], "return": sum(rewards)}}


def check_parallel_collector():
    class Pool:
        num_envs = 2

        def __init__(self):
            self.queues = [[], []]

        def env_method(self, method, seeds, goal, indices):
            assert method == "assign_cases" and goal == .15
            self.queues[indices] = list(seeds)

        def reset(self):
            self.elapsed = [0, 0]
            return np.zeros((2, 2))

        def step(self, actions):
            rewards, dones, infos = np.zeros(2), np.zeros(2, dtype=bool), [{}, {}]
            for slot, queue in enumerate(self.queues):
                if not queue:
                    continue
                self.elapsed[slot] += 1
                rewards[slot] = 1.
                seed = queue[0]
                if self.elapsed[slot] == seed:
                    queue.pop(0)
                    self.elapsed[slot] = 0
                    dones[slot] = True
                    infos[slot] = {"seed": seed, "replanted": True, "target_replanted": seed != 3,
                                   "fell": False, "mean_abs_pull_N": 5., "pull_slew_rms_N_s": 4.,
                                   "clear_seated_hold_s": .156, "terminal_observation": np.zeros(2)}
            return np.zeros((2, 2)), rewards, dones, infos

    class Model:
        def predict(self, observations, deterministic):
            assert deterministic
            return np.zeros_like(observations), None

    result = evaluate_parallel(Model(), Pool(), (1, 2, 3, 4, 5), .15)
    assert result["successes"] == 4
    assert [row["return"] for row in result["cases"]] == [1., 2., 3., 4., 5.]
    assert all("terminal_observation" not in row for row in result["cases"])
