"""Train and verify distance-conditioned v12 using v10's PPO and fixed evaluation."""

from collections import Counter, defaultdict, deque
from functools import partial
from math import log

import mujoco
import numpy as np

from lift_task_v4 import GAMMA
from lift_task_v8 import policy_digest
from lift_v10 import LiftTaskV10, PPO_SETTINGS, save_json
from lift_v7_rules import TEST_SEEDS, VALIDATION_SEEDS, sample_train_seed
from step_v12 import (CARRY_ACTUATORS, DISTANCES, NATURAL_LATERAL_BIAS_M, OBS_EXTRA, STRICT_DISTANCES,
                      StepState, StepTaskV12, sample_distance)

CARRY_INIT_STD = .05


def curriculum_distances(strict_step, rungs):
    if rungs is None:
        return STRICT_DISTANCES if strict_step else DISTANCES
    distances = tuple(rungs)
    if (not distances or not (1 if strict_step else 0) <= distances[0] <= distances[-1] <= DISTANCES[-1]
            or any(a >= b for a, b in zip(distances, distances[1:]))):
        raise ValueError("--rungs must be strictly increasing, within 1–60 mm for strict steps or 0–60 mm otherwise")
    return distances


def make_env(*, training=False, evaluation=False, rsi_mix=0., next_probability=.25,
             residual_ema=0., action_rate_all=0., torso_rate=0., strict_step=False, reach_by_touchdown=False,
             reach_ticks=None, reach_reward=0., rungs=None, carry_authority=0.):
    import gymnasium as gym
    from lift_env import LiftEnvV8, LiftEvalQueue

    distances = curriculum_distances(strict_step, rungs)

    class Environment(LiftEnvV8):
        task_type = StepTaskV12
        distance = distances[0]

        def __init__(self):
            super().__init__(residual_ema=residual_ema, action_rate_all=action_rate_all, torso_rate=torso_rate,
                             strict_step=strict_step, reach_by_touchdown=reach_by_touchdown, reach_ticks=reach_ticks,
                             reach_reward=reach_reward, carry_authority=carry_authority)
            if carry_authority:
                self.action_space = gym.spaces.Box(-1., 1., self.task.policy_action_shape, dtype=np.float32)

        def set_distance(self, distance):
            self.distance = distance

        def reset(self, *, seed=None, options=None):
            gym.Env.reset(self, seed=seed)
            return self.task.reset(self.np_random, {"distance_mm": self.distance, **(options or {})})

    class TrainEnv(Environment):
        def __init__(self):
            super().__init__()
            self.bank = defaultdict(lambda: deque(maxlen=16))
            self.state = StepState()
            self.pending = None

        def reset(self, *, seed=None, options=None):
            gym.Env.reset(self, seed=seed)
            goal = sample_distance(self.np_random, self.distance, next_probability, distances)
            seed = sample_train_seed(self.np_random)
            self.episode_rng = np.random.default_rng(seed)
            self.pending = None
            self.capture_at = .060 + .012 * int(self.episode_rng.integers(-2, 3))
            self.from_rsi = bool(self.bank[goal] and self.np_random.random() < rsi_mix)
            if self.from_rsi:
                state, expected = self.bank[goal][int(self.np_random.integers(len(self.bank[goal])))]
                obs = self.state.restore(self.task, self.episode_rng, state)
                np.testing.assert_array_equal(obs.view(np.uint8), expected.view(np.uint8))
                assert self.task.distance_mm == goal
                self.task.rewards = {}
                self.task.step_sums = {}
                self.task.inplace_sums = {}
                self.task.smoothing_sums = {}
                self.task.hold_place_credit = 0.
                # A small velocity perturbation changes cap loading without overwriting measured forces.
                self.task.d.qvel[self.task.m.jnt_dofadr[self.task.m.joint("right_pole_base").id] + 2] += (
                    self.np_random.uniform(-.004, .004))
                mujoco.mj_forward(self.task.m, self.task.d)
                self.task.caps, self.task.shoes, self.task.cop, self.task.shoe_xy = self.task.contacts()
                self.task.force_history[-1] = np.r_[self.task.caps, self.task.shoes]
                return self.task.observation(), {"rsi": True}
            return self.task.reset(self.episode_rng, {"distance_mm": goal, "zero_shaping": True, **(options or {})})

        def step(self, action):
            if (rsi_mix > 0. and not self.from_rsi and self.pending is None
                    and self.task.clock() >= self.capture_at):
                self.pending = (self.state.capture(self.task, self.episode_rng), self.task.observation())
            obs, reward, done, trunc, info = super().step(action)
            if done or trunc:
                bank_success = info["step_success"] or (
                    self.task.distance_mm == 0 and info["legacy_target_replanted"])
                if self.pending is not None and bank_success:
                    self.bank[self.task.distance_mm].append(self.pending)
                info["rsi"] = self.from_rsi
                info["rsi_bank_size"] = len(self.bank[self.task.distance_mm])
            return obs, reward, done, trunc, info

    class EvalEnv(LiftEvalQueue, Environment):
        def assign_cases(self, seeds, goal):
            super().assign_cases(seeds, .15)
            self.set_distance(goal)

        def step(self, action):
            obs, reward, done, truncated, info = super().step(action)
            if done or truncated:
                info["target_replanted"] = info["step_success"]
                info["replanted"] = info["step_replanted"]
            return obs, reward, done, truncated, info

    return TrainEnv() if training else EvalEnv() if evaluation else Environment()


def initialize(env, checkpoint, sb3, out=None):
    from step_v12_policy import V12Policy

    teacher = sb3.load(checkpoint, device="cpu", custom_objects={"seed": None})
    width = teacher.observation_space.shape[0]
    if (teacher.observation_space.shape == env.observation_space.shape
            and env.action_space.shape == teacher.action_space.shape):
        # Resume a v12 checkpoint (no Arm B widening, no parity audit).
        model = sb3.load(checkpoint, env=env, device="cpu", custom_objects={"seed": None},
                         tensorboard_log=str(out / "tensorboard") if out else None)
        return model, None
    if (teacher.observation_space.shape == env.observation_space.shape
            and env.action_space.shape == (teacher.action_space.shape[0] + len(CARRY_ACTUATORS),)):
        return initialize_carry_policy(env, teacher, sb3, out), None
    if env.observation_space.shape != (width + OBS_EXTRA,) or env.action_space.shape != teacher.action_space.shape:
        raise ValueError("v12 spaces must match the Arm B prefix and actions")
    kwargs = dict(teacher.policy_kwargs)
    kwargs["teacher_width"] = width
    settings = dict(PPO_SETTINGS)
    model = sb3(V12Policy, env, device="cpu", seed=33, gamma=GAMMA, policy_kwargs=kwargs,
                tensorboard_log=str(out / "tensorboard") if out else None, **settings)
    source = teacher.policy.state_dict()
    target = model.policy.state_dict()
    for name, value in target.items():
        if name in ("mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight"):
            value.zero_()
            value[:, :width].copy_(source[name])
        else:
            value.copy_(source[name])
    model.policy.load_state_dict(target)
    return model, teacher


def initialize_carry_policy(env, teacher, sb3, out):
    from step_v12_policy import CarryAuthorityPolicy

    legacy_actions = teacher.action_space.shape[0]
    kwargs = {**teacher.policy_kwargs, "legacy_actions": legacy_actions}
    model = sb3(CarryAuthorityPolicy, env, device="cpu", seed=33, gamma=GAMMA, policy_kwargs=kwargs,
                tensorboard_log=str(out / "tensorboard") if out else None, **PPO_SETTINGS)
    source = teacher.policy.state_dict()
    target = model.policy.state_dict()
    for name, value in source.items():
        if name == "log_std":
            target[name][:legacy_actions].copy_(value)
            target[name][legacy_actions:].fill_(log(CARRY_INIT_STD))
        else:
            key = name.replace("action_net.", "action_net.legacy.", 1) if name.startswith("action_net.") else name
            target[key].copy_(value)
    model.policy.load_state_dict(target)
    observations = np.random.default_rng(33).standard_normal((8, *env.observation_space.shape)).astype(np.float32)
    original = teacher.predict(observations, deterministic=True)[0]
    widened = model.predict(observations, deterministic=True)[0]
    np.testing.assert_array_equal(widened[:, :legacy_actions], original)
    assert not np.any(widened[:, legacy_actions:])
    return model


def parity(candidate, teacher, seeds=VALIDATION_SEEDS[:3]):
    original, current = LiftTaskV10(), StepTaskV12()
    ticks, rows = 0, []
    for seed in seeds:
        old, _ = original.reset(np.random.default_rng(seed))
        new, _ = current.reset(np.random.default_rng(seed))
        tilt_max = 0.
        swing_tilt_max = 0.
        while True:
            np.testing.assert_array_equal(old.view(np.uint8), new[:-OBS_EXTRA].view(np.uint8))
            old_action, new_action = teacher(old), candidate(new)
            np.testing.assert_array_equal(old_action.view(np.uint8), new_action.view(np.uint8))
            old, r0, d0, t0, original_info = original.step(old_action)
            new, r1, d1, t1, info = current.step(new_action)
            np.testing.assert_array_equal(original.d.qpos.view(np.uint8), current.d.qpos.view(np.uint8))
            np.testing.assert_array_equal(original.d.qvel.view(np.uint8), current.d.qvel.view(np.uint8))
            assert (r0, d0, t0) == (r1, d1, t1)
            assert original_info["reward_sums"] == info["reward_sums"]
            tilt_max = max(tilt_max, info["torso_actual_tilt_deg"])
            if current.phase in ("lift", "hold") and current.caps[1] < 5.:
                swing_tilt_max = max(swing_tilt_max, info["torso_actual_tilt_deg"])
            ticks += 1
            if d0 or t0:
                rows.append({"seed": seed, "max_tilt_deg": tilt_max, "max_unloaded_tilt_deg": swing_tilt_max,
                             "legacy_pass": info["legacy_target_replanted"], "strict_pass": info["step_success"],
                             "strict_hold_s": info["strict_inplace_hold_s"], "landing_error_m": info["step_landing_error_m"],
                             "stable_loaded_s": info["stable_loaded_s"]})
                break
    return {"exact_ticks": ticks, "cases": rows}


def train(args, policy_api):
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
    from lift_v7_train import evaluate_parallel

    distances = curriculum_distances(args.strict_step, args.rungs)
    task_options = dict(residual_ema=args.residual_ema, action_rate_all=args.action_rate_all, torso_rate=args.torso_rate,
                        strict_step=args.strict_step, reach_by_touchdown=args.reach_by_touchdown,
                        reach_ticks=args.reach_ticks, reach_reward=args.reach_reward, rungs=args.rungs,
                        carry_authority=args.carry_authority)
    worker = partial(make_env, training=True, rsi_mix=args.rsi_mix, next_probability=args.next_goal_probability,
                     **task_options)
    val_worker = partial(make_env, evaluation=True, **task_options)
    rollout = VecMonitor(SubprocVecEnv([worker] * args.workers, start_method="spawn"),
                         filename=str(args.out / "train.monitor.csv"),
                         info_keywords=("distance_mm", "step_success", "fell", "rsi"))
    validation = None
    try:
        validation = SubprocVecEnv([val_worker] * min(args.workers, 36), start_method="spawn")
        model, teacher = initialize(rollout, args.init_from, policy_api, args.out)
        if teacher is not None:
            audit = parity(lambda obs: model.predict(obs, deterministic=True)[0],
                           lambda obs: teacher.predict(obs, deterministic=True)[0])
            save_json(args.out / "parity.json", audit)
        del teacher

        class Eval(BaseCallback):
            def __init__(self):
                super().__init__()
                self.current = distances.index(args.start_distance)
                self.next_eval = min(args.eval_every, args.steps)
                self.wins = 0
                self.best = None
                self.counts = Counter()

            def _on_step(self):
                for info, done in zip(self.locals["infos"], self.locals["dones"]):
                    if args.carry_authority:
                        self.logger.record_mean("step/carry_authority_active", float(info["carry_authority_active"]))
                    if done:
                        self.counts[f"{info['distance_mm']}/{int(info['rsi'])}"] += 1
                        self.logger.record_mean("step/success", float(info["step_success"]))
                        self.logger.record_mean("step/rsi", float(info["rsi"]))
                        self.logger.record_mean("step/rsi_bank_size", info["rsi_bank_size"])
                if self.next_eval is not None and self.num_timesteps >= self.next_eval:
                    self.evaluate()
                return True

            def evaluate(self):
                distance = distances[self.current]
                report = evaluate_parallel(self.model, validation, VALIDATION_SEEDS, distance)
                test = evaluate_parallel(self.model, validation, TEST_SEEDS, distance)
                for result in (report, test):
                    result.pop("hold_goal_s")
                    result["distance_mm"] = distance
                eligible = report["wilson_lcb"] >= .60 and report["falls"] <= 2
                self.wins = self.wins + 1 if eligible else 0
                rank = (distance, report["wilson_lcb"], -report["falls"])
                if self.best is None or rank > self.best:
                    self.best = rank
                    save_checkpoint(self.model, args.out / "best.zip")
                if self.wins == 2 and self.current + 1 < len(distances):
                    self.current += 1
                    self.wins = 0
                    rollout.env_method("set_distance", distances[self.current])
                label = f"{self.next_eval:07d}"
                save_checkpoint(self.model, args.out / f"ppo-{label}.zip")
                save_json(args.out / f"eval-{label}.json", {
                    "steps": self.num_timesteps, "distance_mm": distance, "validation": report, "test": test,
                    "next_distance_mm": distances[self.current], "promotion_streak": self.wins,
                    "train_completed_by_distance_and_rsi": dict(self.counts)})
                self.counts.clear()
                print(f"{self.num_timesteps:,} steps at {distance} mm | {report['successes']}/120 full "
                      f"{report['falls']} falls LCB {report['wilson_lcb']:.3f} | "
                      f"next distance {distances[self.current]} mm", flush=True)
                self.next_eval = min(self.next_eval + args.eval_every, args.steps) if self.next_eval < args.steps else None

        rollout.env_method("set_distance", args.start_distance)
        model.learn(total_timesteps=args.steps, callback=Eval())
        save_checkpoint(model, args.out / "final.zip")
    finally:
        if validation is not None:
            validation.close()
        rollout.close()


def save_checkpoint(model, path):
    temporary = path.with_name(f".{path.stem}.tmp.zip")
    model.save(temporary)
    temporary.replace(path)


def run(args, parser):
    try:
        distances = curriculum_distances(args.strict_step, args.rungs)
    except ValueError as error:
        parser.error(str(error))
    if not np.isfinite(args.reach_reward) or args.reach_reward < 0.:
        parser.error("--reach-reward must be finite and nonnegative")
    if not np.isfinite(args.carry_authority) or args.carry_authority < 0.:
        parser.error("--carry-authority must be finite and nonnegative")
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_checker import check_env

    if not args.init_from or not args.init_from.is_file():
        parser.error("v12 needs --init-from with an Arm B or matching v12 checkpoint")
    if args.start_distance not in distances:
        parser.error(f"v12 start distance must be one of {distances} mm")
    if not 0 <= args.rsi_mix <= 1 or not 0 <= args.next_goal_probability <= 1:
        parser.error("v12 sampling probabilities must be in [0, 1]")
    if min(args.workers, args.steps) <= 0 or args.eval_every < 0:
        parser.error("v12 needs positive worker/step counts and a nonnegative interval")
    for name in ("residual_ema", "action_rate_all", "torso_rate"):
        if getattr(args, name) is None:
            setattr(args, name, 0.)
    if (not np.isfinite([args.residual_ema, args.action_rate_all, args.torso_rate]).all()
            or not 0. <= args.residual_ema <= 1. or min(args.action_rate_all, args.torso_rate) < 0.):
        parser.error("v12 EMA must be in [0, 1] and penalty weights must be finite and nonnegative")
    args.eval_every = args.eval_every or 250_000
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    save_json(args.out / "config.json", {"version": "v12", "reference": "distance-continuous-hold-bridge",
              "init_from": str(args.init_from),
              "init_sha256": policy_digest(args.init_from), "distance_grid_mm": distances,
              "start_distance": args.start_distance, "rsi_mix": args.rsi_mix,
              "next_goal_probability": args.next_goal_probability, "workers": args.workers, "steps": args.steps,
              "eval_every": args.eval_every, "validation_seeds": VALIDATION_SEEDS, "test_seeds": TEST_SEEDS,
              "ppo": PPO_SETTINGS, "residual_ema": args.residual_ema,
              "action_rate_all": args.action_rate_all, "torso_rate": args.torso_rate,
              "strict_step": args.strict_step,
              "reach_by_touchdown": args.reach_by_touchdown,
              "reach_ticks": args.reach_ticks,
              "reach_reward": args.reach_reward,
              "carry_authority": args.carry_authority,
              "carry_authority_actuators": CARRY_ACTUATORS if args.carry_authority else (),
              "carry_authority_init_std": CARRY_INIT_STD if args.carry_authority else None,
              "strict_lateral_bias_m": NATURAL_LATERAL_BIAS_M if args.strict_step else None})
    if args.mode == "train":
        train(args, PPO)
    elif args.mode == "check":
        for distance in (distances[0], distances[-1]):
            env = make_env(residual_ema=args.residual_ema, action_rate_all=args.action_rate_all, torso_rate=args.torso_rate,
                           strict_step=args.strict_step, reach_by_touchdown=args.reach_by_touchdown,
                           reach_ticks=args.reach_ticks, reach_reward=args.reach_reward, rungs=args.rungs,
                           carry_authority=args.carry_authority)
            env.set_distance(distance)
            check_env(env)
        model, teacher = initialize(env, args.init_from, PPO)
        if teacher is None:
            print(f"check_env passed at {distances[0]}/{distances[-1]} mm, loaded matching v12 checkpoint", flush=True)
        else:
            result = parity(lambda obs: model.predict(obs, deterministic=True)[0],
                            lambda obs: teacher.predict(obs, deterministic=True)[0])
            save_json(args.out / "parity.json", result)
            print(f"check_env passed at {distances[0]}/{distances[-1]} mm, {result['exact_ticks']} exact parity ticks", flush=True)
    else:
        parser.error("v12 supports check and train")
