"""Standalone critic-free GR2PO for the periodic lift environments."""

import argparse
import json
from copy import deepcopy
from math import isfinite
from functools import partial
from pathlib import Path

import numpy as np

from gr2po_advantage import blend_advantages, generalized_advantage
from lift_snapshot import LiftState, at_event


def group_advantages(rewards, alive, group_size, gamma, epsilon):
    """Return per-slot Monte Carlo returns and fixed-membership relative advantages."""
    returns = np.zeros_like(rewards, dtype=np.float64)
    future = np.zeros(rewards.shape[1])
    for t in range(len(rewards) - 1, -1, -1):
        future = np.where(alive[t], rewards[t] + gamma * future, 0.)
        returns[t] = future
    groups = returns.reshape(len(returns), -1, group_size)
    centered = groups - groups.mean(axis=2, keepdims=True)
    std = groups.std(axis=2, keepdims=True)
    advantage = centered / np.maximum(std, epsilon)
    active_groups = alive.reshape(groups.shape).any(axis=2)
    degenerate = np.count_nonzero((std[..., 0] < epsilon) & active_groups) / max(1, active_groups.sum())
    return returns, np.where(alive, advantage.reshape(returns.shape), 0.), float(degenerate)


def group_seeds(rng, workers, group_size):
    from lift_v7_rules import TRAIN_SEED_MAX, TRAIN_SEED_MIN

    seeds = TRAIN_SEED_MIN + rng.choice(TRAIN_SEED_MAX - TRAIN_SEED_MIN, workers // group_size, replace=False)
    return np.repeat(seeds, group_size).tolist()


def rollout_worker(version, bias_profile):
    import gymnasium as gym

    from lift_env import LiftEnvV7, LiftEnvV8

    class FixedEpisode(gym.Wrapper):
        def stage_reset(self, seed, goal):
            self.stage_branch(seed, goal, None, True)

        def stage_branch(self, seed, goal, event, leader):
            self.group_seed = seed
            self.env.set_hold_goal(goal)
            self.branch_event = event
            self.leader = leader

        def reset(self, *, seed=None, options=None):
            self.last, info = self.env.reset(seed=self.group_seed, options=options)
            self.complete = not self.leader
            return self.last, info

        def branch_snapshot(self):
            return LiftState().capture(self.env.task, self.env.np_random)

        def idle_branch(self):
            self.complete = True

        def restore_branch(self, snapshot):
            self.last = LiftState().restore(self.env.task, self.env.np_random, snapshot)
            self.complete = False
            self.branch_event = None
            return self.last

        def step(self, action):
            if self.complete:
                return self.last, 0., False, False, {}
            self.last, reward, terminal, timeout, info = self.env.step(action)
            fell = bool(info.get("fell", False))
            # The lift API reports its own time limit as terminated.
            if terminal and not fell and self.env.task.k >= self.env.task.end_tick:
                terminal, timeout = False, True
            ready = bool(self.branch_event and not (terminal or timeout) and at_event(self.env.task, self.branch_event))
            self.complete = terminal or timeout or ready
            # Suppress SubprocVecEnv auto-reset. Carry the end type in info.
            return self.last, reward, False, False, {
                "terminal": bool(terminal), "timeout": bool(timeout), "fell": fell, "branch_ready": ready}

    env = (LiftEnvV8(pull_tau_ms=0, bias_profile=bias_profile) if version == "v8" else LiftEnvV7(pull_tau_ms=0))
    return FixedEpisode(env)


def branch_rollout(pool, seeds, goal, horizon, group_size, event, prefix_policy):
    n = len(seeds)
    leaders = np.arange(0, n, group_size)
    for i in leaders.tolist():
        pool.env_method("stage_branch", seeds[i], goal, event, True, indices=i)
        pool.env_method("stage_branch", seeds[i], goal, None, False, indices=list(range(i + 1, i + group_size)))
    obs = pool.reset()
    pending, ready = set(leaders.tolist()), set()
    prefix_ticks = 0
    for _ in range(horizon):
        if not pending:
            break
        rows = sorted(pending)
        action = np.zeros((n, pool.action_space.shape[0]), dtype=np.float32)
        action[rows] = prefix_policy(obs[rows])
        obs, _, done, infos = pool.step(np.clip(action, pool.action_space.low, pool.action_space.high))
        if done.any():
            raise RuntimeError("unexpected auto-reset during the branch prefix")
        prefix_ticks += len(rows)
        for i in rows:
            if infos[i]["branch_ready"]:
                ready.add(i)
                pending.remove(i)
            elif infos[i]["terminal"] or infos[i]["timeout"]:
                pending.remove(i)
    live = np.zeros(n, dtype=bool)
    for i in sorted(ready):
        snapshot, = pool.env_method("branch_snapshot", indices=i)
        indices = list(range(i, i + group_size))
        obs[indices] = np.stack(pool.env_method("restore_branch", snapshot, indices=indices))
        live[indices] = True
    if pending:
        pool.env_method("idle_branch", indices=sorted(pending))
    return obs, live, {"branch_groups": len(ready), "missed_branch_groups": len(leaders) - len(ready),
                       "prefix_ticks": prefix_ticks}


def collect(pool, seeds, goal, horizon, draw, branch=None):
    """Collect one fixed batch of synchronized episodes, with no within-batch resets."""
    n = len(seeds)
    if branch is None:
        for worker, seed in enumerate(seeds):
            pool.env_method("stage_reset", seed, goal, indices=worker)
        obs = pool.reset()
        alive = np.ones(n, dtype=bool)
        branches = {"branch_groups": 0, "missed_branch_groups": 0, "prefix_ticks": 0}
    else:
        obs, alive, branches = branch_rollout(pool, seeds, goal, horizon, *branch)
    for worker, seed in enumerate(seeds[1:], 1):
        if alive[worker] and seed == seeds[worker - 1] and not np.array_equal(obs[worker], obs[worker - 1]):
            raise RuntimeError(f"group reset produced different observations for seed {seed}")
    act_size = pool.action_space.shape[0]
    observations = np.zeros((horizon, *obs.shape), dtype=obs.dtype)
    actions = np.zeros((horizon, n, act_size), dtype=np.float32)
    log_probs = np.zeros((horizon, n), dtype=np.float32)
    rewards = np.zeros((horizon, n))
    mask = np.zeros((horizon, n), dtype=bool)
    terminal_lanes = np.zeros(n, dtype=bool)
    terminals = timeouts = falls = 0
    for t in range(horizon):
        if not alive.any():
            break
        observations[t], mask[t] = obs, alive
        actions[t, alive], log_probs[t, alive] = draw(obs[alive])
        obs, reward, done, infos = pool.step(np.clip(actions[t], pool.action_space.low, pool.action_space.high))
        if done.any():
            raise RuntimeError("unexpected auto-reset inside a GR2PO rollout")
        rewards[t, alive] = reward[alive]
        for i in np.flatnonzero(alive):
            terminal, timeout = infos[i]["terminal"], infos[i]["timeout"]
            terminal_lanes[i] = terminal
            terminals += terminal
            timeouts += timeout and not terminal
            falls += infos[i]["fell"]
            alive[i] = not (terminal or timeout)
    return observations, actions, log_probs, rewards, mask, obs, terminal_lanes, {
        "terminals": terminals, "timeouts": timeouts, "falls": falls, "horizon_cutoffs": int(alive.sum()), **branches}


def draw_actions(distribution, observations):
    import torch

    with torch.no_grad():
        law = distribution(torch.as_tensor(observations, dtype=torch.float32))
        raw = law.sample()
        return raw.cpu().numpy(), law.log_prob(raw).sum(dim=-1).cpu().numpy()


def update_actor(distribution, parameters, log_std, optimizer, rng, obs, actions, old_logp,
                 relative_advantages, epochs, batch_size, clip, target_kl, anchor=None, beta=0.):
    import torch

    obs, actions, old_logp = (torch.as_tensor(a, dtype=torch.float32) for a in (obs, actions, old_logp))
    bc_mean = None
    if anchor is not None and beta:
        with torch.no_grad():
            bc_mean = anchor(obs)

    def bc_loss(mean, target):
        return beta * (mean - target).square().mean() / actions.shape[-1]

    batches = max(1, (len(obs) + batch_size - 1) // batch_size)
    for epoch in range(1, epochs + 1):
        advantages, signal_stats = relative_advantages()
        advantages = torch.as_tensor(advantages, dtype=torch.float32)
        for i in np.array_split(rng.permutation(len(obs)), batches):
            law = distribution(obs[i])
            ratio = (law.log_prob(actions[i]).sum(dim=-1) - old_logp[i]).exp()
            bounded = ratio.clamp(1. - clip, 1. + clip)
            loss = -torch.minimum(ratio * advantages[i], bounded * advantages[i]).mean()
            if bc_mean is not None:
                loss = loss + bc_loss(law.mean, bc_mean[i])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, .5, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                log_std.clamp_(np.log(.02), np.log(.20))
        with torch.no_grad():
            law = distribution(obs)
            log_ratio = law.log_prob(actions).sum(dim=-1) - old_logp
            ratio = log_ratio.exp()
            kl = float(((ratio - 1.) - log_ratio).mean())
            clip_fraction = float(((ratio - 1.).abs() > clip).float().mean())
            anchor_loss = float(bc_loss(law.mean, bc_mean)) if bc_mean is not None else 0.
        if kl > 1.5 * target_kl:
            break
    return {"clip_fraction": clip_fraction, "approx_kl": kl, "std_by_action": log_std.detach().exp().tolist(),
            "anchor_loss": anchor_loss, "anchor_beta": beta, "epochs": epoch, **signal_stats}


def live_advantages(rewards, mask, group_size, gamma, epsilon, weight, gae):
    _, advantages, degenerate = group_advantages(rewards, mask, group_size, gamma, epsilon)
    blended, report = blend_advantages(advantages[mask], gae, weight, epsilon)
    return blended, {"degenerate_fraction": degenerate, **report}


def fit_critic(critic, optimizer, rng, obs, final_obs, rewards, mask, terminals, gamma, gae_lambda, batch_size):
    import torch

    obs = torch.as_tensor(obs[mask], dtype=torch.float32)
    with torch.no_grad():
        values = np.zeros_like(rewards)
        values[mask] = critic(obs).squeeze(-1).numpy()
        last_value = critic(torch.as_tensor(final_obs, dtype=torch.float32)).squeeze(-1).numpy()
        gae = generalized_advantage(rewards, mask, values, last_value, terminals, gamma, gae_lambda)
        targets = torch.as_tensor((gae + values)[mask], dtype=torch.float32)
    batches = (len(obs) + batch_size - 1) // batch_size
    for _ in range(2):
        for rows in np.array_split(rng.permutation(len(obs)), batches):
            loss = (critic(obs[rows]).squeeze(-1) - targets[rows]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), .5, error_if_nonfinite=True)
            optimizer.step()
    with torch.no_grad():
        mse = float((critic(obs).squeeze(-1) - targets).square().mean())
    return gae[mask], mse


def make_critic(width, weight):
    if weight == 1.:
        return None, None
    import torch

    critic = torch.nn.Sequential(torch.nn.Linear(width, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))
    return critic, torch.optim.Adam(critic.parameters(), lr=3e-4)


def train(args):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.torch_layers import FlattenExtractor
    from stable_baselines3.common.vec_env import SubprocVecEnv

    from lift_bc_targets import read_bc_provenance
    from lift_env import LiftEvalEnvV7, LiftEvalEnvV8
    from lift_task_v8 import policy_digest, require_nominal_feedback
    from lift_v7_rules import INITIAL_GOAL, TEST_SEEDS, VALIDATION_SEEDS, ValidationRules
    from lift_v7_train import evaluate_parallel
    from lift_v8e_training import FallGuard
    from smoke import save

    require_nominal_feedback()
    provenance = read_bc_provenance(args.init_from, args.bias_profile) if args.version == "v8" else None
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    teacher = PPO.load(args.init_from, device="cpu")
    if (teacher.policy.squash_output or teacher.use_sde
            or not isinstance(teacher.policy.pi_features_extractor, FlattenExtractor)):
        raise ValueError("GR2PO expects a flat-observation MlpPolicy with an unsquashed diagonal Gaussian")
    teacher_obs_space, teacher_action_space = teacher.observation_space, teacher.action_space
    policy_kwargs = teacher.policy_kwargs
    actor = deepcopy(teacher.policy.mlp_extractor.policy_net)
    head = deepcopy(teacher.policy.action_net)
    del teacher
    actor.eval().requires_grad_(True)
    head.eval().requires_grad_(True)
    log_std = torch.nn.Parameter(torch.full(teacher_action_space.shape, np.log(args.init_std), dtype=torch.float32))
    parameters = [*actor.parameters(), *head.parameters(), log_std]
    optimizer = torch.optim.Adam(parameters, lr=args.learning_rate)
    frozen_actor = frozen_head = None
    if args.bc_beta:
        frozen_actor = deepcopy(actor).requires_grad_(False)
        frozen_head = deepcopy(head).requires_grad_(False)

    def distribution(obs):
        mean = head(actor(obs.flatten(start_dim=1)))
        return torch.distributions.Normal(mean, log_std.exp().expand_as(mean))

    def anchor(obs):
        return frozen_head(frozen_actor(obs.flatten(start_dim=1)))

    def prefix_policy(obs):
        with torch.no_grad():
            return distribution(torch.as_tensor(obs, dtype=torch.float32)).mean.numpy()

    factory = partial(rollout_worker, args.version, args.bias_profile)
    eval_factory = (partial(LiftEvalEnvV8, bias_profile=args.bias_profile)
                    if args.version == "v8" else LiftEvalEnvV7)
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out / "config.json", {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                                   "init_sha256": policy_digest(args.init_from), "bc_provenance": provenance,
                                   "validation_seeds": VALIDATION_SEEDS, "test_seeds": TEST_SEEDS,
                                   "step_unit": "live environment transitions"})
    pool = SubprocVecEnv([factory] * args.workers, start_method="spawn")
    assessment = None
    try:
        if teacher_obs_space != pool.observation_space or teacher_action_space != pool.action_space:
            raise ValueError("checkpoint spaces differ from the training environment")
        torch.manual_seed(args.seed)
        critic, critic_optimizer = make_critic(pool.observation_space.shape[0], args.adv_mix)
        branch = ((args.group_size, args.branch_at, prefix_policy) if args.branch_at != "reset" else None)

        def export_model(step):
            # SB3's checkpoint envelope includes an unused, freshly initialized value head.
            with torch.random.fork_rng(devices=[]):
                model = PPO("MlpPolicy", pool, device="cpu", n_steps=2, batch_size=2, policy_kwargs=policy_kwargs)
            model.policy.mlp_extractor.policy_net.load_state_dict(actor.state_dict())
            model.policy.action_net.load_state_dict(head.state_dict())
            with torch.no_grad():
                model.policy.log_std.copy_(log_std)
                width = pool.observation_space.shape[0]
                probe = torch.linspace(-1., 1., 2 * width).reshape(2, width)
                saved = model.policy.get_distribution(probe).distribution
                current = distribution(probe)
                torch.testing.assert_close(saved.mean, current.mean)
                torch.testing.assert_close(saved.stddev, current.stddev)
            model.policy.set_training_mode(False)
            model.num_timesteps = step
            if provenance is not None:
                model.v8_bc_provenance = provenance
            return model

        assessment = SubprocVecEnv([eval_factory] * args.workers, start_method="spawn")
        rules, guard = ValidationRules(), FallGuard()

        def assess(step, label):
            model = export_model(step)
            goal = rules.goal
            validation = evaluate_parallel(model, assessment, VALIDATION_SEEDS, goal)
            reference = (validation if goal == INITIAL_GOAL else
                         evaluate_parallel(model, assessment, VALIDATION_SEEDS, INITIAL_GOAL))
            improved, stale = rules.record(validation, reference, step)
            excess_falls = guard.observe(reference["falls"], step)
            test = evaluate_parallel(model, assessment, TEST_SEEDS, goal)
            reason = ("validation falls exceeded twice baseline at two consecutive evals" if excess_falls else
                      "validation LCB did not improve for three evals" if stale else None)
            if improved:
                model.save(args.out / "best.zip")
                (args.out / "best-eval.json").write_text(json.dumps({"steps": step, **reference}, indent=2),
                                                        encoding="utf-8")
            if step:
                model.save(args.out / f"gr2po-{label}.zip")
            save(args.out / f"eval-{label}.json", {"steps": step, "validation": validation,
                 "validation_015": reference if goal != INITIAL_GOAL else None, "test": test,
                 "next_goal_s": rules.goal, "best_step": rules.best_step, "stop_reason": reason})
            print(f"{step:,} steps | validation {validation['successes']}/{len(VALIDATION_SEEDS)} full, "
                  f"{validation['falls']} falls, LCB {validation['wilson_lcb']:.3f} | "
                  f"test {test['successes']}/{len(TEST_SEEDS)} full at {goal:.2f}s", flush=True)
            return reason

        assess(0, "before")
        step, update, next_eval = 0, 0, args.eval_every
        reason = None
        misses = 0
        with (args.out / "updates.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
            while step < args.steps and reason is None:
                seeds = group_seeds(rng, args.workers, args.group_size)
                obs, actions, logs, rewards, mask, last_obs, terminals, endings = collect(
                    pool, seeds, rules.goal, args.horizon, partial(draw_actions, distribution), branch)
                if not mask.any():
                    misses += 1
                    report = {"steps": step, "skipped": True, "group_seeds": seeds[::args.group_size], **endings}
                    stream.write(json.dumps(report, allow_nan=False) + "\n")
                    if misses >= 8:
                        reason = f"no group reached {args.branch_at} in eight consecutive attempts"
                    continue
                misses = 0
                gae = critic_mse = None
                if critic is not None:
                    gae, critic_mse = fit_critic(critic, critic_optimizer, rng, obs, last_obs, rewards, mask,
                                                 terminals, args.gamma, args.gae_lambda, args.batch_size)
                # Recompute on the complete fixed rollout at the start of each epoch.
                relative = partial(live_advantages, rewards, mask, args.group_size, args.gamma, args.epsilon,
                                   args.adv_mix, gae)
                beta = args.bc_beta + (args.bc_beta_min - args.bc_beta) * min(1., step / args.bc_decay_steps)
                metrics = update_actor(distribution, parameters, log_std, optimizer, rng, obs[mask], actions[mask],
                                       logs[mask], relative, args.epochs, args.batch_size,
                                       args.clip_range, args.target_kl, anchor, beta)
                step += int(mask.sum())
                update += 1
                report = {"update": update, "steps": step, "group_seeds": seeds[::args.group_size],
                          "live_transitions": int(mask.sum()), "adv_mix": args.adv_mix, "critic_mse": critic_mse,
                          "mean_episode_return": float(rewards.sum(axis=0)[mask[0]].mean()), **endings, **metrics}
                stream.write(json.dumps(report, allow_nan=False) + "\n")
                print(f"update {update} at {step:,} steps | degenerate {metrics['degenerate_fraction']:.3f}, "
                      f"clip {metrics['clip_fraction']:.3f}, KL {metrics['approx_kl']:.4f}", flush=True)
                if step >= next_eval or step >= args.steps:
                    label = f"{step:07d}"
                    reason = assess(step, label)
                    next_eval = (step // args.eval_every + 1) * args.eval_every
        export_model(step).save(args.out / "gr2po-final.zip")
        save(args.out / "result.json", {"steps": step, "updates": update, "best_step": rules.best_step,
                                       "best_validation_lcb": rules.best_lcb, "stop_reason": reason or "step budget"})
    finally:
        if assessment is not None:
            assessment.close()
        pool.close()


def check_math():
    from types import SimpleNamespace

    reward = np.array([[1., 1., 2., 2.], [9., 2., 0., 0.], [9., 4., 0., 0.]])
    active = np.array([[True, True, True, True], [False, True, False, False], [False, True, False, False]])
    returns, advantage, degenerate = group_advantages(reward, active, 2, .5, 1e-8)
    np.testing.assert_allclose(returns, [[1., 3., 2., 2.], [0., 4., 0., 0.], [0., 4., 0., 0.]])
    np.testing.assert_allclose(advantage, [[-1., 1., 0., 0.], [0., 1., 0., 0.], [0., 1., 0., 0.]])
    assert degenerate == .25
    _, advantage, degenerate = group_advantages(np.array([[1., 1.001]]), np.ones((1, 2), bool), 2, .5, .01)
    np.testing.assert_allclose(advantage, [[-.05, .05]])
    assert degenerate == 1.
    seeds = group_seeds(np.random.default_rng(7), 4, 2)
    assert seeds[0] == seeds[1] != seeds[2] == seeds[3]
    assert all(1_000_000_000 <= seed < 2_000_000_000 for seed in seeds)

    class MockPool:
        action_space = SimpleNamespace(shape=(1,), low=-1., high=1.)

        def __init__(self):
            self.assignments = []
            self.tick = 0

        def env_method(self, method, seed, goal, indices):
            self.assignments.append((method, seed, goal, indices))

        def reset(self):
            return np.zeros((2, 1), dtype=np.float32)

        def step(self, action):
            self.tick += 1
            assert action[1, 0] == 1. and action[0, 0] == (1. if self.tick == 1 else 0.)
            info = [{"terminal": True, "timeout": False, "fell": True} if self.tick == 1 else {},
                    {"terminal": False, "timeout": self.tick == 2, "fell": False}]
            return self.reset(), np.array([-3., 2.]), np.zeros(2, dtype=bool), info

    pool = MockPool()
    _, raw, logs, rewards, mask, last, terminal, info = collect(
        pool, seeds[:2], .15, 3, lambda obs: (np.full((len(obs), 1), 1.5), np.ones(len(obs))))
    assert pool.assignments == [("stage_reset", seeds[0], .15, i) for i in range(2)]
    np.testing.assert_equal(mask, [[True, True], [False, True], [False, False]])
    np.testing.assert_equal(rewards, [[-3., 2.], [0., 2.], [0., 0.]])
    assert np.all(raw[mask] == 1.5) and np.all(logs[mask] == 1.)
    assert info == {"terminals": 1, "timeouts": 1, "falls": 1, "horizon_cutoffs": 0,
                    "branch_groups": 0, "missed_branch_groups": 0, "prefix_ticks": 0}
    np.testing.assert_equal(terminal, [True, False])
    assert last.shape == (2, 1)
    gae = generalized_advantage(rewards, mask, np.zeros_like(rewards), np.array([100., 8.]), terminal, .5, 1.)
    np.testing.assert_allclose(gae, [[-3., 5.], [0., 6.], [0., 0.]])
    group_signal, critic_signal = np.array([10., 0.]), np.array([0., 100.])
    for mix, expected in [(0., [-1., 1.]), (.5, [0., 0.]), (1., [1., -1.])]:
        blended, report = blend_advantages(group_signal, critic_signal, mix, .001)
        np.testing.assert_allclose(blended, expected)
        assert np.isclose(report["advantage_correlation"], -1.)
    assert make_critic(2, 1.) == (None, None)
    print("GR2PO checks passed: grouped returns, GAE cutoff handling, blending, std floor, resets and masks")


def toy(weight):
    """Improve a scalar controller on a NumPy point mass with the real actor update."""
    import torch

    check_math()
    torch.set_num_threads(1)
    torch.manual_seed(25)
    rng = np.random.default_rng(25)
    mean = torch.nn.Parameter(torch.zeros(1))
    log_std = torch.nn.Parameter(torch.full((1,), np.log(.15), dtype=torch.float32))
    params = [mean, log_std]
    optimizer = torch.optim.Adam(params, lr=.025)
    critic, critic_optimizer = make_critic(2, weight)

    def distribution(obs):
        shape = (len(obs), 1)
        return torch.distributions.Normal(mean.expand(shape), log_std.exp().expand(shape))

    ticks, workers, goal = 8, 32, .65

    def deterministic_error():
        return (float(np.clip(mean.detach().item(), -1., 1.)) - goal) ** 2

    before = deterministic_error()
    mask = np.ones((ticks, workers), dtype=bool)
    for _ in range(32):
        position = np.zeros((workers, 1), dtype=np.float32)
        obs, act, logs, rewards = [], [], [], []
        for tick in range(ticks):
            state = np.c_[position, np.full(workers, tick / ticks, dtype=np.float32)]
            obs.append(state)
            raw, logp = draw_actions(distribution, state)
            act.append(raw)
            logs.append(logp)
            position += np.clip(raw, -1., 1.) / ticks
            rewards.append(-np.square(position[:, 0] - goal))
        rewards, observations = np.asarray(rewards), np.asarray(obs)
        gae = None
        if critic is not None:
            final_obs = np.c_[position, np.ones(workers, dtype=np.float32)]
            gae, _ = fit_critic(critic, critic_optimizer, rng, observations, final_obs, rewards, mask,
                                np.ones(workers, dtype=bool), .99, .95, 256)
        relative = partial(live_advantages, rewards, mask, workers, .99, 1e-8, weight, gae)
        metrics = update_actor(distribution, params, log_std, optimizer, rng, observations[mask], np.concatenate(act),
                               np.concatenate(logs), relative, 1, 256, .15, .025)
    after = deterministic_error()
    print(f"Toy w={weight:g} deterministic terminal squared error: {before:.4f} -> {after:.4f}")
    print(json.dumps(metrics, allow_nan=False))
    if after >= before * .4:
        raise RuntimeError("toy policy did not reduce terminal squared error by 60%")


def main():
    from lift_v8e_training import MAX_STD, MIN_STD

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("check", help="run Torch-free checks")
    toy_parser = modes.add_parser("toy", help="train on a tiny NumPy point mass with the Torch actor update")
    toy_parser.add_argument("--adv-mix", type=float, default=1.)
    run = modes.add_parser("train", help="train synchronized lift rollouts")
    run.add_argument("--version", choices=("v7", "v8"), default="v8")
    run.add_argument("--bias-profile", type=Path)
    run.add_argument("--init-from", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--workers", type=int, default=12)
    run.add_argument("--group-size", type=int, help="workers per group, defaults to all workers")
    run.add_argument("--horizon", type=int, default=320)
    run.add_argument("--branch-at", choices=("reset", "lift-onset", "mid-hold"), default="lift-onset")
    run.add_argument("--steps", type=int, default=500_000)
    run.add_argument("--eval-every", type=int, default=100_000)
    run.add_argument("--seed", type=int, default=33)
    run.add_argument("--init-std", type=float, default=.05)
    run.add_argument("--bc-beta", type=float, default=0.)
    run.add_argument("--bc-beta-min", type=float, default=0.)
    run.add_argument("--bc-decay-steps", type=int, default=300_000)
    run.add_argument("--gamma", type=float, default=.99)
    run.add_argument("--gae-lambda", type=float, default=.95)
    run.add_argument("--adv-mix", type=float, default=1.)
    run.add_argument("--epsilon", type=float, default=1e-6)
    run.add_argument("--learning-rate", type=float, default=3e-5)
    run.add_argument("--target-kl", type=float, default=.015)
    run.add_argument("--epochs", type=int, default=5)
    run.add_argument("--batch-size", type=int, default=1024)
    run.add_argument("--clip-range", type=float, default=.10)
    args = parser.parse_args()
    if args.mode == "check":
        return check_math()
    if not 0. <= args.adv_mix <= 1.:
        parser.error("--adv-mix must be between zero and one")
    if args.mode == "toy":
        return toy(args.adv_mix)
    if args.group_size is None:
        args.group_size = args.workers
    if not 2 <= args.group_size <= args.workers <= 120 or args.workers % args.group_size:
        run.error("group size must be at least two and evenly divide the worker count (max 120)")
    if (args.version == "v8") != (args.bias_profile is not None):
        run.error("v8 requires --bias-profile")
    if min(args.horizon, args.steps, args.eval_every, args.bc_decay_steps, args.epochs, args.batch_size) < 1:
        run.error("horizon, step budgets, epoch and batch counts must be positive")
    if (args.seed < 0 or not MIN_STD <= args.init_std <= MAX_STD or not 0. <= args.gamma <= 1.
            or not 0. <= args.gae_lambda <= 1.
            or not 0. < args.clip_range < 1. or not 0. <= args.bc_beta_min <= args.bc_beta
            or not all(isfinite(x) for x in (args.bc_beta, args.learning_rate, args.target_kl, args.epsilon))
            or min(args.learning_rate, args.target_kl, args.epsilon) <= 0.):
        run.error("invalid seed, std, discount, clip, anchor, learning rate, KL or epsilon")
    if args.out.exists():
        run.error("provide an unused output directory")
    train(args)


if __name__ == "__main__":
    main()
