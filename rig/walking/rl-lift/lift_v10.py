"""Fresh PPO on the nominal goal-dwell reference."""

import json
from collections import Counter
from functools import partial
from math import isfinite, log
from types import SimpleNamespace

import numpy as np

from lift_reference_v9 import resolve_goal_dwell
from lift_task_v4 import GAMMA
from lift_task_v8 import LiftTaskV8
from lift_v5_training import PPO_DEFAULTS
from lift_v7_rules import INITIAL_GOAL, TEST_SEEDS, VALIDATION_SEEDS, ValidationRules, sample_train_seed


GOALS = (.15, .17, .19, .21, .23, .25, .27, .29, .30)
REVIEW_STEPS = (5_000_000, 10_000_000)
PPO_SETTINGS = {key: value for key, value in PPO_DEFAULTS.items() if key != "final_learning_rate"}
ACTION_STD = .25


def sample_goal(rng, earned, next_probability):
    index = GOALS.index(earned)
    if index + 1 < len(GOALS) and rng.random() < next_probability:
        return GOALS[index + 1]
    return GOALS[int(rng.integers(index + 1))]


class LiftTaskV10(LiftTaskV8):
    def __init__(self, pull_tau_ms=0, hold_goal_bonus=0., bias_profile=None):
        super().__init__(pull_tau_ms=pull_tau_ms, shoe_gap_ticks=1, bias_profile=bias_profile,
                         reference_profile=resolve_goal_dwell(None, True))
        self.hold_goal_bonus = hold_goal_bonus

    def phase_rewards(self, window_t, clearance, good, fell):
        already_met = self.hold_met
        terms, replanted = super().phase_rewards(window_t, clearance, good, fell)
        if self.hold_goal_bonus:
            terms["hold_goal_bonus"] = self.hold_goal_bonus if self.hold_met and not already_met and not fell else 0.
        return terms, replanted


def make_env(*, training=False, evaluation=False, next_probability=.25, hold_goal_bonus=0.,
             rsi_pool=None, rsi_mix=0.):
    import gymnasium as gym

    from lift_env import LiftEnvV8, LiftEvalQueue

    class LiftEnvV10(LiftEnvV8):
        task_type = LiftTaskV10

    class TrainingEnv(LiftEnvV10):
        pool = None
        start_type = "full"
        first_step = False

        def set_rsi_mix(self, probability):
            self.rsi_mix = probability

        def reset(self, *, seed=None, options=None):
            gym.Env.reset(self, seed=seed)
            self.episode_seed = sample_train_seed(self.np_random)
            earned = self.task.next_hold_s
            goal = sample_goal(self.np_random, earned, next_probability)
            self.task.set_hold_goal(goal)
            self.start_type = "full"
            self.first_step = True
            try:
                if self.pool is not None and self.np_random.random() < self.rsi_mix:
                    obs, self.episode_seed, self.start_type = self.pool.sample(self.task, goal, self.np_random)
                    return obs, {"start_type": self.start_type, "snapshot_start_tick": self.task.k}
                return self.task.reset(np.random.default_rng(self.episode_seed), options)
            finally:
                self.task.set_hold_goal(earned)

        def step(self, action):
            obs, reward, done, truncated, info = super().step(action)
            if self.first_step:
                info["episode_start_type"] = self.start_type
                self.first_step = False
            if done or truncated:
                info["episode_seed"] = self.episode_seed
                info["start_type"] = self.start_type
            return obs, reward, done, truncated, info

        def close(self):
            if self.pool is not None:
                self.pool.close()
            super().close()

    class EvaluationEnv(LiftEvalQueue, LiftEnvV10):
        pass

    env_type = TrainingEnv if training else EvaluationEnv if evaluation else LiftEnvV10
    env = env_type(hold_goal_bonus=hold_goal_bonus)
    if training and rsi_pool is not None:
        from lift_v10_rsi import ReferencePool

        env.pool = ReferencePool(rsi_pool)
        env.set_rsi_mix(rsi_mix)
    return env


def save_json(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def rsi_mix_at(step, budget, initial, final):
    return initial + min(1., step / budget) * (final - initial)


def warm_start(model, checkpoint, shrink_perturb, reset_last_layers):
    import torch
    from stable_baselines3 import PPO

    # Keep loaded checkpoint metadata and construction from changing the new run's RNG streams.
    with torch.random.fork_rng(devices=[]):
        teacher = PPO.load(checkpoint, device="cpu", custom_objects={"seed": None})
    if (teacher.observation_space.shape != model.observation_space.shape
            or teacher.action_space.shape != model.action_space.shape):
        raise ValueError("warm-start checkpoint has incompatible observation or action dimensions")
    source = dict(teacher.policy.named_parameters())
    shrink, sigma = shrink_perturb or (1., 0.)
    rng = torch.Generator().manual_seed(33)
    prefixes = ("mlp_extractor.policy_net.", "mlp_extractor.value_net.")
    if not reset_last_layers:
        prefixes += ("action_net.", "value_net.")
    copied = []
    with torch.no_grad():
        for name, target in model.policy.named_parameters():
            if not name.startswith(prefixes):
                continue
            if name not in source or source[name].shape != target.shape:
                raise ValueError(f"warm-start network shape mismatch for {name}")
            target.copy_(source[name] * shrink)
            if sigma:
                target.add_(torch.randn(target.shape, generator=rng, dtype=target.dtype), alpha=sigma)
            copied.append(name)
    return copied


def check_physics(out, hold_goal_bonus):
    task = LiftTaskV10(hold_goal_bonus=hold_goal_bonus)
    rows = []
    for index, (goal, noise) in enumerate(zip((.15, .15, .23, .30, .30), (0., .25, .25, .25, 1.))):
        task.set_hold_goal(goal)
        rng = np.random.default_rng(7391 + index)
        obs, _ = task.reset(rng, {"randomize": index != 0})
        assert obs.shape == task.observation_shape and np.isfinite(obs).all()
        # The last six entries are pull force/slew, pull direction, and assist.
        np.testing.assert_allclose(obs[-8:-6], (goal / .30, 1.))
        assert task.window == 1.20
        total = 0.
        for tick in range(task.end_tick + 1):
            action = rng.uniform(-noise, noise, size=task.action_shape)
            obs, reward, done, truncated, info = task.step(action)
            assert np.isfinite(obs).all() and np.isfinite(reward)
            total += reward
            if done or truncated:
                break
        else:
            raise AssertionError("episode did not terminate within the task horizon")
        np.testing.assert_allclose(total, sum(info["reward_sums"].values()), atol=1e-8)
        rows.append({"goal_s": goal, "action_noise": noise, "ticks": tick + 1, "return": total,
                     "fell": info["fell"], "target_replanted": info["target_replanted"],
                     "reward_sums": info["reward_sums"]})
    save_json(out / "physics.json", {"reference": task.reference_profile, "episodes": rows})
    print(f"Physics check passed for {len(rows)} episodes.", flush=True)


def train(out, workers, steps, eval_every, next_probability, hold_goal_bonus, options):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    from lift_v7_train import evaluate_parallel

    rules = ValidationRules(falls_allowed=2)
    eval_steps = sorted(set(range(eval_every, steps + 1, eval_every)) |
                        {step for step in REVIEW_STEPS if step <= steps} | {steps})

    class Metrics(BaseCallback):
        def __init__(self):
            super().__init__()
            self.schedule = iter(eval_steps)
            self.next_eval = next(self.schedule, None)
            self.goal_counts = Counter()
            self.starts = Counter()
            self.start_results = {}

        def _on_rollout_start(self):
            if options.rsi_pool and options.rsi_mix != options.rsi_final_mix:
                mix = rsi_mix_at(self.num_timesteps, steps, options.rsi_mix, options.rsi_final_mix)
                training.env_method("set_rsi_mix", mix)
                self.logger.record("lift/rsi_probability", mix)

        def evaluate(self, scheduled_step):
            goal = rules.goal
            validation = evaluate_parallel(self.model, assessment, VALIDATION_SEEDS, goal, track_raw=True)
            reference = validation if goal == INITIAL_GOAL else evaluate_parallel(
                self.model, assessment, VALIDATION_SEEDS, INITIAL_GOAL)
            improved, _ = rules.record(validation, reference, self.num_timesteps)
            if rules.goal != goal:
                training.env_method("set_hold_goal", rules.goal)
            test = evaluate_parallel(self.model, assessment, TEST_SEEDS, goal)
            report = {
                "steps": self.num_timesteps, "scheduled_step": scheduled_step,
                "review_point": scheduled_step in REVIEW_STEPS, "validation": validation,
                "validation_015": reference if goal != INITIAL_GOAL else None, "test": test,
                "next_goal_s": rules.goal, "promotion_streak": rules.qualifying_evals,
                "best_fixed_goal_step": rules.best_step,
                "completed_training_episodes_by_goal": dict(sorted(self.goal_counts.items())),
                "training_starts": dict(self.starts),
                "training_by_start_type": {
                    kind: {"completed": int(n), "mean_return": total / n, "replant_rate": replant / n,
                           "full_rate": full / n, "fall_rate": fall / n, "mean_hold_s": hold / n}
                    for kind, (n, total, replant, full, fall, hold) in self.start_results.items()
                },
            }
            for key in ("clip_fraction", "approx_kl", "explained_variance", "std"):
                value = self.logger.name_to_value.get(f"train/{key}")
                report[key] = float(value) if value is not None and isfinite(value) else None
            self.goal_counts.clear()
            self.starts.clear()
            self.start_results.clear()
            label = f"{scheduled_step:07d}"
            self.model.save(out / f"ppo-{label}.zip")
            save_json(out / f"eval-{label}.json", report)
            if improved:
                self.model.save(out / "best.zip")
                save_json(out / "best-eval.json", {"steps": self.num_timesteps, **reference})
            for key in ("successes", "falls", "wilson_lcb"):
                self.logger.record(f"eval/{key}", validation[key])
            self.logger.record("eval/hold_goal_s", goal)
            print(f"{self.num_timesteps:,} steps | {goal:.2f}s validation "
                  f"{validation['successes']}/{len(VALIDATION_SEEDS)} full, {validation['falls']} falls, "
                  f"LCB {validation['wilson_lcb']:.3f} | test {test['successes']}/{len(TEST_SEEDS)} full "
                  f"| next goal {rules.goal:.2f}s", flush=True)

        def _on_step(self):
            for info, done in zip(self.locals["infos"], self.locals["dones"]):
                if "episode_start_type" in info:
                    self.starts[info["episode_start_type"]] += 1
                if done:
                    self.goal_counts[info["hold_goal_s"]] += 1
                    self.logger.record_mean("lift/target_replanted", float(info["target_replanted"]))
                    self.logger.record_mean("lift/fell", float(info["fell"]))
                    kind = info["start_type"]
                    sample = (1, info["episode"]["r"], info["replanted"], info["target_replanted"],
                              info["fell"], info["clear_seated_hold_s"])
                    self.start_results.setdefault(kind, np.zeros(len(sample)))
                    self.start_results[kind] += sample
                    for key, value in zip(("return", "replant", "full", "fall", "hold_s"), sample[1:]):
                        self.logger.record_mean(f"start/{kind}/{key}", float(value))
            if self.next_eval is not None and self.num_timesteps >= self.next_eval:
                self.evaluate(self.next_eval)
                self.next_eval = next(self.schedule, None)
            return True

    torch.set_num_threads(1)
    config = {
        "version": "v10", "seed": 33, "workers": workers, "steps": steps, "eval_every": eval_every,
        "review_steps": REVIEW_STEPS, "reference": resolve_goal_dwell(None, True), "shoe_gap_ticks": 1,
        "goals_s": GOALS, "next_goal_probability": next_probability, "hold_goal_bonus": hold_goal_bonus,
        "promotion": {"consecutive_evals": 2, "wilson_lcb": .60, "max_falls": 2},
        "validation_seeds": VALIDATION_SEEDS, "test_seeds": TEST_SEEDS,
        "initial_action_std": ACTION_STD, "gamma": GAMMA, **PPO_SETTINGS,
    }
    if options.rsi_pool:
        from lift_v10_rsi import ReferencePool

        pool = ReferencePool(options.rsi_pool)
        try:
            config.update(rsi_pool=str(options.rsi_pool), rsi_mix=options.rsi_mix,
                          rsi_final_mix=options.rsi_final_mix,
                          rsi_pool_teacher_sha256=pool.manifest["policy_sha256"],
                          rsi_pool_bias_sha256=pool.manifest["bias_sha256"],
                          rsi_pool_seeds=pool.manifest["seeds"])
        finally:
            pool.close()
    train_factory = partial(make_env, training=True, next_probability=next_probability,
                            hold_goal_bonus=hold_goal_bonus, rsi_pool=options.rsi_pool, rsi_mix=options.rsi_mix)
    eval_factory = partial(make_env, evaluation=True, hold_goal_bonus=hold_goal_bonus)
    training = VecMonitor(SubprocVecEnv([train_factory] * workers, start_method="spawn"),
                          filename=str(out / "train.monitor.csv"),
                          info_keywords=("hold_goal_s", "target_replanted", "fell", "episode_seed"))
    assessment = None
    try:
        assessment = SubprocVecEnv([eval_factory] * min(workers, len(TEST_SEEDS)), start_method="spawn")
        model = PPO("MlpPolicy", training, device="cpu", seed=33, gamma=GAMMA,
                    policy_kwargs={"log_std_init": log(ACTION_STD)},
                    tensorboard_log=str(out / "tensorboard"), verbose=1, **PPO_SETTINGS)
        if options.init_from:
            from lift_task_v8 import policy_digest

            copied = warm_start(model, options.init_from, options.shrink_perturb, options.reset_last_layers)
            config.update(init_from=str(options.init_from), init_sha256=policy_digest(options.init_from),
                          shrink_perturb=options.shrink_perturb, reset_last_layers=options.reset_last_layers,
                          copied_parameters=copied)
        save_json(out / "config.json", config)
        model.learn(total_timesteps=steps, callback=Metrics())
        model.save(out / "final.zip")
    finally:
        if assessment is not None:
            assessment.close()
        training.close()


def run(args, parser):
    probability = .25 if args.next_goal_probability is None else args.next_goal_probability
    bonus = 0. if args.hold_goal_bonus is None else args.hold_goal_bonus
    if not 0. <= probability <= 1. or not isfinite(bonus) or bonus < 0.:
        parser.error("v10 next-goal probability must be in [0, 1] and hold bonus must be finite and nonnegative")
    if args.workers < 1 or args.steps < 1 or args.eval_every < 0:
        parser.error("v10 needs positive workers and steps, and a nonnegative evaluation interval")
    if args.shoe_gap_ticks not in (None, 1) or args.curriculum_falls_allowed not in (None, 2):
        parser.error("v10 uses one shoe-gap tick and permits two validation falls for promotion")
    if any((args.bias_profile, args.reference_profile, args.v8e, args.v8g_gate, args.snapshot_pool,
            args.tau_sweep, args.abort_no_replant_at, args.require_replant, args.init_std_from_demos)) or any(
        getattr(args, key) is not None for key in (*PPO_DEFAULTS, "init_std", "critic_warmup_steps",
                                                 "bc_beta", "bc_beta_min", "bc_decay_steps")
    ) or args.pull_tau_ms not in (None, 0):
        parser.error("v10 uses its fixed PPO settings and nominal goal-dwell reference")
    if not args.rsi_pool and (args.rsi_mix is not None or args.rsi_final_mix is not None):
        parser.error("v10 RSI mix options require --rsi-pool")
    mix = (.5 if args.rsi_pool else 0.) if args.rsi_mix is None else args.rsi_mix
    final_mix = mix if args.rsi_final_mix is None else args.rsi_final_mix
    if not 0. <= final_mix <= mix <= 1.:
        parser.error("v10 RSI probabilities must be in [0, 1] with final no greater than initial")
    if (args.shrink_perturb or args.reset_last_layers) and not args.init_from:
        parser.error("v10 shrink-and-perturb and head reset require --init-from")
    if args.init_from and args.mode != "train":
        parser.error("v10 warm starts require train mode")
    if args.shrink_perturb:
        shrink, sigma = args.shrink_perturb
        if not 0. <= shrink <= 1. or not isfinite(sigma) or sigma < 0.:
            parser.error("v10 shrink-scale must be in [0, 1] and perturbation sigma finite and nonnegative")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.mode == "train":
        options = SimpleNamespace(rsi_pool=args.rsi_pool, rsi_mix=mix, rsi_final_mix=final_mix,
                                  init_from=args.init_from, shrink_perturb=args.shrink_perturb,
                                  reset_last_layers=args.reset_last_layers)
        train(args.out, args.workers, args.steps, args.eval_every or 500_000, probability, bonus, options)
    else:
        check_physics(args.out, bonus)
        if args.mode == "check":
            from stable_baselines3.common.env_checker import check_env

            env = make_env(training=True, next_probability=probability, hold_goal_bonus=bonus,
                           rsi_pool=args.rsi_pool, rsi_mix=mix)
            try:
                check_env(env)
            finally:
                env.close()
            print("check_env passed.", flush=True)
