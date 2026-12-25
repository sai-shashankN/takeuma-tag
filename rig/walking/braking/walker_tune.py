"""Fine-tune the frozen walker's starting weights on open floor and maze starts."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import signal
from time import perf_counter

import numpy as np
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_class
from tensordict import TensorDict

# brake_nav sets the navigation defaults before env and steering are imported.
from walker_bank import (COMMANDS, DEFAULT_CHECKPOINT, EXTRA_CYCLES, MODEL, PORTAL_X,
                         MazeGrid, WallTouches, restore, snapshot, wall_hits, wp)
import env as clock
from train import ROLLOUT_STEPS, training_config
from walker import CYCLE_STEPS

HERE = Path(__file__).resolve().parent
ARENA64 = HERE.parents[1] / "takeuma_v4.2-arena64.xml"
TRAIN_BANK = HERE / "runs/bank/train-a-screened.npz"
GROUPS = ("open", "plain", "event")
TARGETS = (.005, .01, .05)
ACTOR_LR = 1e-4
CRITIC_LR = 3e-4
DT = clock.POLICY_DT
OPEN_SETTINGS = dict(
    STEP_THROUGH_WEIGHT=3., TORSO_LEAN_WEIGHT=.5, STANCE_WIDTH_WEIGHT=.5,
    STRAIGHT_HOLD_WEIGHT=.5, HEADING_HOLD_WEIGHT=1., M4_STRAIGHT_FRACTION=.4,
    M3_COMMAND_MIN=.15, M3_COMMAND_SPAN=1.45 - .15, SPEED_CHANGE_S=2.5,
    HEADING_FRAME=True, RANDOM_HEADING=True, YAW_CHANGE_S=4., M3_START_X=0.,
    STOP_FRACTION=.15, BACKWARD_FRACTION=.2, BACKWARD_MIN=.1, BACKWARD_MAX=.3,
    M4C_HIP_TURN_LIMITS=(.36, .36), RHYTHM=True, SPEED_TOP_FRACTION=.3,
    WALL_END_M=2., SPEED_AUTO=False,
)
MAZE_SETTINGS = dict(OPEN_SETTINGS, YAW_CHANGE_S=0., SPEED_CHANGE_S=0., WALL_END_M=0.)


@contextmanager
def clock_settings(settings):
    """Apply ClockEnv's import-time settings for one synchronous batch operation."""
    before = {name: getattr(clock, name) for name in settings}
    vars(clock).update(settings)
    try:
        yield
    finally:
        vars(clock).update(before)


def adjusted_terms(terms, wall, yaw_weight):
    terms = terms.clone()
    terms[:, 0] = torch.where(wall, DT, terms[:, 0])  # half of 2 * DT
    terms[:, -5] = torch.where(wall, .5 * DT * (yaw_weight + .65), terms[:, -5])
    terms[:, -1] = torch.where(wall, 0., terms[:, -1])
    return terms


class SwitchSchedule:
    def __init__(self, count, device, seed):
        self.lanes = slice(-count, None)
        self.rngs = [torch.Generator().manual_seed(seed + 1000 + i) for i in range(count)]
        self.speed = torch.zeros(count, device=device)
        self.side = torch.zeros_like(self.speed)
        self.next_change = torch.zeros(count, dtype=torch.long, device=device)

    def advance(self, env, mask, *, reset=False):
        lanes = self.lanes
        rows = mask[lanes].nonzero(as_tuple=True)[0]
        if not rows.numel():
            return mask & False
        rngs = [self.rngs[i] for i in rows.tolist()]
        draws = torch.stack([torch.rand(3, generator=rng) for rng in rngs]).to(env.device)
        holds = torch.stack([torch.randint(1 if reset else 2, 5, (), generator=rng)
                             for rng in rngs]).to(env.device)
        magnitude, speed_draw, side_draw = draws.unbind(1)
        old_speed, old_turn = env.command[lanes], env.yaw_command[lanes]
        if reset:
            self.speed[rows] = .8 + .5 * speed_draw
            side = torch.where(side_draw < .5, -1., 1.)
            speed = self.speed[rows]
        else:
            straight = (side_draw < .1) & (old_turn[rows] != 0.)
            side = torch.where(straight, 0., -self.side[rows])
            speed = torch.where((speed_draw < .25) & ~straight, .6, self.speed[rows])
        turn = side * (.3 + .3 * magnitude)
        self.side[rows] = torch.where(side == 0., self.side[rows], side)
        self.next_change[rows] = env.episode_length_buf[lanes][rows] + holds * CYCLE_STEPS
        changed = torch.zeros_like(mask)
        changed[lanes][rows] = (old_speed[rows] != speed) | (old_turn[rows] != turn)
        if not reset:
            env.curriculum.finish_switch(env.episode_length_buf, env.yaw_command, changed)
        old_speed[rows], old_turn[rows] = speed, turn
        return changed

    def state_dict(self):
        return dict(speed=self.speed, side=self.side, next_change=self.next_change,
                    rngs=[rng.get_state() for rng in self.rngs])

    def load_state_dict(self, state):
        for name in ("speed", "side", "next_change"):
            getattr(self, name).copy_(state[name])
        for rng, saved in zip(self.rngs, state["rngs"], strict=True):
            rng.set_state(saved.cpu())


class SwitchCurriculum(clock.DirectionalTurnCurriculum):
    def __init__(self, count, device, lanes):
        super().__init__(count, device)
        self.lanes = lanes

    def finish(self, steps, command, done, cause):
        ordinary = done.clone()
        ordinary[self.lanes] = False
        super().finish(steps, command, ordinary, cause)

    def finish_switch(self, steps, command, ended, cause=None):
        super().finish(steps, command, ended, torch.zeros_like(steps) if cause is None else cause)


class TuneClock(clock.ClockEnv):
    """ClockEnv reward and contact extensions, including contacts within decimation."""

    def __init__(self, worlds, device, seed, *, settings, model_path, tunnel=None, fall_penalty, switches=0):
        self.settings = settings
        self.fall_penalty = fall_penalty
        self.wall_detector = None
        self.switch = None
        with clock_settings(settings):
            super().__init__(worlds, device, seed, m4c=True, step_through=True,
                             model_path=model_path, tunnel=tunnel)
            if switches:
                self.switch = SwitchSchedule(switches, self.device, seed)
                self.curriculum = SwitchCurriculum(worlds, self.device, self.switch.lanes)
            self.curriculum.set_levels([8, 8])
            self.reset(torch.ones(worlds, dtype=torch.bool, device=self.device))
        if self.wall_detector is None:
            self.wall_detector = WallTouches(self)

    def contacts(self):
        super().contacts()
        if self.wall_detector is None:
            # CUDA warms up physics before capture, so this allocation stays outside the graph.
            self.wall_detector = WallTouches(self)
        data, detector = self.data, self.wall_detector
        wp.launch(wall_hits, data.naconmax,
                  inputs=[data.nacon, data.contact.geom, data.contact.worldid,
                          data.contact.dist, detector.walls, detector.touched])

    def rewards(self, action, cause):
        terms = super().rewards(action, cause)
        wall = wp.to_torch(self.wall_detector.touched) != 0
        return adjusted_terms(terms, wall, clock.directional_yaw_weight(self.curriculum.levels))

    def get_observations(self):
        with clock_settings(self.settings):
            return super().get_observations()

    def reset(self, mask, noisy=True, sample=None):
        super().reset(mask, noisy=noisy, sample=sample)
        if self.switch is not None:
            self.switch.advance(self, mask, reset=True)
            switch_reset = torch.zeros_like(mask)
            switch_reset[self.switch.lanes] = mask[self.switch.lanes]
            self.curriculum.reset(switch_reset, self.yaw_command)
            rate = clock.rhythm_rate(torch.zeros_like(self.command), self.command)
            self.rate.copy_(torch.where(switch_reset, rate, self.rate))
            # Rebuild the same derived physics state that restore builds after a reset.
            with self.scope():
                clock.mjw.forward(self.model, self.data)

    def sample_yaw(self, mask=None):
        if self.switch is None or mask is None:
            return super().sample_yaw(mask)
        ordinary = mask.clone()
        ordinary[self.switch.lanes] = False
        yaw = super().sample_yaw(ordinary)
        yaw[self.switch.lanes] = self.yaw_command[self.switch.lanes]
        return yaw

    def step(self, actions):
        speed, turn = self.command.clone(), self.yaw_command.clone()
        with self.scope():
            self.wall_detector.touched.zero_()
        with clock_settings(self.settings):
            if self.switch is None:
                obs, reward, done, extras = super().step(actions, auto_reset=False)
            else:
                obs, reward, done, extras = self.step_switch(actions)
        fell = extras["fall_cause"] != 0
        extras.update(wall=wp.to_torch(self.wall_detector.touched) != 0,
                      speed=self.last_speed,
                      speed_error=(self.last_speed - speed).abs(),
                      turn_error=(self.last_yaw_rate - turn).abs())
        return obs, reward + self.fall_penalty * fell.float(), done, extras

    def step_switch(self, actions):
        lanes = self.switch.lanes
        age = self.since_command[lanes].clone() + 1
        sample_speed = clock.sample_speed

        def ordinary_speed(u_speed, u_mode):
            speed = sample_speed(u_speed, u_mode)
            speed[lanes] = self.command[lanes]
            return speed

        # Keep ClockEnv's full-batch draws so ordinary worlds use the same RNG stream.
        with clock_settings(dict(sample_speed=ordinary_speed)):
            obs, reward, done, extras = super().step(actions, auto_reset=False)
        self.since_command[lanes] = age
        ended = torch.zeros_like(done)
        ended[lanes] = done[lanes]
        self.curriculum.finish_switch(self.episode_length_buf, self.yaw_command, ended, extras["fall_cause"])
        due = torch.zeros_like(done)
        due[lanes] = (self.episode_length_buf[lanes] == self.switch.next_change) & ~done[lanes]
        changed = self.switch.advance(self, due)
        self.since_command.masked_fill_(changed, 0)
        self.curriculum.reset(changed, self.yaw_command)
        if changed.any():
            obs = self.get_observations()
        extras["switch_settled"] = age >= math.ceil(.4 / DT)
        return obs, reward, done, extras

    def reset_open(self, mask):
        with clock_settings(self.settings):
            self.reset(mask)


class TrainingBank:
    def __init__(self, paths, device):
        banks, self.hashes = [], []
        for path in paths:
            if any("held-out" in str(candidate).lower() for candidate in (path, path.resolve())):
                raise ValueError(f"Held-out banks are reserved for evaluation: {path}")
            with np.load(path, allow_pickle=False) as source:
                if "fall_share" not in source.files:
                    raise ValueError(f"{path} has no fall_share; screen it before training")
                banks.append({key: source[key] for key in source.files if key.startswith("state_")
                              or key in ("commands", "n_commands", "fall_share", "kind", "seed", "game_id")})
            self.hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
        if any(bank.keys() != banks[0].keys() for bank in banks):
            raise ValueError("Banks must have matching state fields")
        data = {key: np.concatenate([bank[key] for bank in banks]) for key in banks[0]}
        counts = data["n_commands"]
        if np.any((counts < 1) | (counts > COMMANDS)):
            raise ValueError("Bank command counts must be between 1 and " + str(COMMANDS))
        shares = data["fall_share"]
        if not np.all(np.isfinite(shares) & (shares >= 0) & (shares <= 1)):
            raise ValueError("Bank fall_share must contain fractions in [0, 1]")
        self.commands = torch.as_tensor(data["commands"], device=device)
        self.counts = torch.as_tensor(counts, dtype=torch.long, device=device)
        self.states = {key[6:]: torch.as_tensor(data[key], device=device)
                       for key in data if key.startswith("state_")}
        self.pools = {}
        games = np.column_stack((data["seed"], data["game_id"]))
        for kind in ("plain", "fall", "touch"):
            eligible = np.flatnonzero((data["kind"] == kind) & (shares < 1))
            if not len(eligible):
                raise ValueError(f"No eligible {kind} starts in the screened banks")
            _, game = np.unique(games[eligible], axis=0, return_inverse=True)
            sizes = np.bincount(game)
            self.pools[kind] = (eligible[np.argsort(game, kind="stable")], sizes.cumsum() - sizes, sizes)

    def draw(self, kind, count, rng):
        entries, offsets, sizes = self.pools[kind]
        games = rng.integers(len(sizes), size=count)
        return entries[offsets[games] + rng.integers(sizes[games])]


class TuneEnv(VecEnv):
    def __init__(self, num_envs, device, seed, paths, fall_penalty, switch_share=0.):
        if num_envs < 4:
            raise ValueError("At least four worlds are required to include all bank kinds")
        if not 0. <= switch_share <= .5:
            raise ValueError("--switch-share must be between 0 and .5")
        n_open = min(round(.55 * num_envs), num_envs - 3)
        n_switch = round(switch_share * n_open)
        n_maze = num_envs - n_open
        n_plain = min(round(.60 * n_maze), n_maze - 2)
        n_fall = (n_maze - n_plain) // 2
        self.bank = TrainingBank(paths, device)
        self.open = TuneClock(n_open, device, seed, settings=OPEN_SETTINGS,
                              model_path=ARENA64, fall_penalty=fall_penalty, switches=n_switch)
        self.device = self.open.device
        grid = MazeGrid(self.device)
        self.maze = TuneClock(n_maze, self.device, seed + 100, settings=MAZE_SETTINGS,
                              model_path=MODEL, tunnel=(PORTAL_X, grid.tunnel_south, grid.tunnel_north),
                              fall_penalty=fall_penalty)
        # Maze timeout is tied to the replay age, separate from the restored episode clock.
        self.maze.max_episode_length = torch.iinfo(torch.long).max
        self.num_envs, self.num_actions = num_envs, self.open.num_actions
        self.max_episode_length, self.cfg = self.open.max_episode_length, self.open.cfg
        self.splits = (n_open, n_maze)
        self.kind_slices = dict(plain=slice(0, n_plain), fall=slice(n_plain, n_plain + n_fall),
                                touch=slice(n_plain + n_fall, n_maze))
        self.group = torch.repeat_interleave(torch.arange(3, device=self.device),
                                             torch.tensor([n_open, n_plain, n_maze - n_plain], device=self.device))
        self.groups = (*GROUPS, "switch") if switch_share > 0 else GROUPS
        if n_switch:
            self.group[n_open - n_switch:n_open] = len(GROUPS)
        self.rng = np.random.default_rng(seed)
        self.entry = torch.zeros(n_maze, dtype=torch.long, device=self.device)
        self.maze_age = torch.zeros_like(self.entry)
        self.used = torch.zeros(len(self.bank.counts), dtype=torch.bool, device=self.device)
        self.reset_maze(torch.ones_like(self.entry, dtype=torch.bool))
        self.apply_commands()

    @property
    def episode_length_buf(self):
        return torch.cat((self.open.episode_length_buf, self.maze_age))

    def reset_maze(self, mask):
        if not mask.any():
            return
        mask_cpu = mask.cpu().numpy()
        selected = [self.bank.draw(kind, int(mask_cpu[part].sum()), self.rng)
                    for kind, part in self.kind_slices.items()]
        rows = torch.as_tensor(np.concatenate(selected), device=self.device)
        self.entry[mask] = rows
        self.used[rows] = True
        restore(self.maze, mask, {name: values[rows] for name, values in self.bank.states.items()})
        self.maze_age.masked_fill_(mask, 0)
        pushes = self.maze.pushes
        pushes.reset(mask)
        # PushSchedule uses the simulator episode clock, including the restored age.
        pushes.next_step.add_(self.maze.episode_length_buf * mask)
        wp.to_torch(self.maze.data.xfrc_applied)[:, self.maze.rig.rider, :2].masked_fill_(mask[:, None], 0.)

    def apply_commands(self):
        bank = self.bank
        cycle = torch.minimum(self.maze_age // CYCLE_STEPS, bank.counts[self.entry] - 1)
        speed, turn = bank.commands[self.entry, cycle].unbind(-1)
        changed = (self.maze.command != speed) | (self.maze.yaw_command != turn)
        self.maze.since_command.masked_fill_(changed, 0)
        self.maze.command.copy_(speed)
        self.maze.yaw_command.copy_(turn)

    def join(self, open_obs, maze_obs):
        return TensorDict({"policy": torch.cat((open_obs["policy"], maze_obs["policy"]))},
                          batch_size=[self.num_envs], device=self.device)

    def get_observations(self):
        return self.join(self.open.get_observations(), self.maze.get_observations())

    def step(self, actions):
        open_a, maze_a = actions.split(self.splits)
        open_obs, open_r, open_done, open_extras = self.open.step(open_a)
        maze_obs, maze_r, maze_done, maze_extras = self.maze.step(maze_a)
        self.maze_age.add_(1)
        maze_timeout = (self.maze_age >= (self.bank.counts[self.entry] + EXTRA_CYCLES) * CYCLE_STEPS) & ~maze_done
        maze_done = maze_done | maze_timeout
        extras = {key: torch.cat((open_extras[key], maze_extras[key]))
                  for key in ("fall_cause", "wall", "speed", "speed_error", "turn_error")}
        extras.update(time_outs=torch.cat((open_extras["time_outs"], maze_timeout)),
                      age=self.episode_length_buf, final_obs=self.join(open_obs, maze_obs))
        if self.open.switch is not None:
            extras["switch_settled"] = open_extras["switch_settled"]
        if open_done.any():
            self.open.reset_open(open_done)
            open_obs = self.open.get_observations()
        self.reset_maze(maze_done)
        self.apply_commands()
        return (self.join(open_obs, self.maze.get_observations()), torch.cat((open_r, maze_r)),
                torch.cat((open_done, maze_done)), extras)

    def state_dict(self):
        batches = []
        for env in (self.open, self.maze):
            pushes = env.pushes
            batches.append(dict(world=snapshot(env), generator=env.generator.get_state(),
                                yaw_rng=env.yaw_rng.get_state(), push_rng=pushes.rng.get_state(),
                                push={name: getattr(pushes, name) for name in ("next_step", "end_step", "force")},
                                attempts=env.curriculum.attempts, successes=env.curriculum.successes,
                                rate_stats=env.rate_stats, rhythm_action_stats=env.rhythm_action_stats))
        state = dict(batches=batches, entry=self.entry, maze_age=self.maze_age, used=self.used,
                     bank_rng=self.rng.bit_generator.state)
        if self.open.switch is not None:
            state["switch"] = self.open.switch.state_dict()
        return state

    def load_state_dict(self, state):
        for env, batch in zip((self.open, self.maze), state["batches"], strict=True):
            restore(env, torch.ones(env.num_envs, dtype=torch.bool, device=self.device), batch["world"])
            env.generator.set_state(batch["generator"].cpu())
            env.yaw_rng.set_state(batch["yaw_rng"].cpu())
            env.pushes.rng.set_state(batch["push_rng"].cpu())
            for name, value in batch["push"].items():
                getattr(env.pushes, name).copy_(value)
            for name in ("attempts", "successes"):
                getattr(env.curriculum, name).copy_(batch[name])
            for name in ("rate_stats", "rhythm_action_stats"):
                getattr(env, name).copy_(batch[name])
        for name in ("entry", "maze_age", "used"):
            getattr(self, name).copy_(state[name])
        self.rng.bit_generator.state = state["bank_rng"]
        if self.open.switch is not None:
            self.open.switch.load_state_dict(state["switch"])


def policy_parameters(actor, obs):
    actor.distribution.update(actor(obs))
    return actor.output_distribution_params


def fixed_std_kl(current, reference):
    """KL(new || reference) for diagonal Gaussians sharing the frozen std."""
    return .5 * ((current[0] - reference[0]) / reference[1]).square().sum(dim=-1)


class TunePPO(PPO):
    """Reuse rsl_rl rollouts, GAE, and storage with a fixed-variance PPO objective."""

    def __init__(self, env, saved, warmup, kl_targets=TARGETS):
        cfg = training_config(m4c=True)
        obs = env.get_observations()
        device = env.device
        models = []
        for role, outputs in (("actor", env.num_actions), ("critic", 1)):
            cls, options = resolve_class(cfg[role])
            model = cls(obs, cfg["obs_groups"], role, outputs, **options).to(device)
            model.load_state_dict(saved[f"{role}_state_dict"])
            models.append(model.eval())
        actor, critic = models
        actor.distribution.std_param.requires_grad_(False)
        storage = RolloutStorage("rl", env.num_envs, ROLLOUT_STEPS, obs, [env.num_actions], str(device))
        # Store group IDs alongside policy observations, outside the models' observation groups.
        storage.observations["group"] = env.group.expand(ROLLOUT_STEPS, -1).clone()
        super().__init__(actor, critic, storage, num_learning_epochs=5, num_mini_batches=4,
                         learning_rate=ACTOR_LR, schedule="adaptive", desired_kl=.005,
                         clip_param=.2, gamma=.99, lam=.95, entropy_coef=0., device=str(device))
        self.parameters = [p for model in models for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.Adam(self.parameters, lr=self.learning_rate)
        self.original = deepcopy(actor).requires_grad_(False)
        self.beta = torch.ones(len(env.groups), device=device)
        self.targets = torch.tensor((*kl_targets, kl_targets[-1]) if "switch" in env.groups else kl_targets,
                                    device=device)
        self.warmup = warmup
        self.completed = 0

    @torch.no_grad()
    def reference_kl(self, observations):
        return fixed_std_kl(policy_parameters(self.actor, observations),
                            policy_parameters(self.original, observations))

    @torch.no_grad()
    def process_env_step(self, obs, rewards, dones, extras):
        timeout = extras["time_outs"]
        if timeout.any():
            # Bootstrap from the actual final observation, before resetting the world.
            rewards = rewards.clone()
            rewards[timeout] += self.gamma * self.critic(extras["final_obs"][timeout]).squeeze(-1)
        self.transition.observations["group"] = obs["group"]
        super().process_env_step(obs, rewards, dones, {})

    def set_lr(self, lr):
        self.learning_rate = lr
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    @torch.no_grad()
    def measure_update(self, warm):
        """Measure final policy KL and critic fit over the rollout, in bounded chunks."""
        storage = self.storage
        observation = storage.observations.flatten(0, 1)
        targets = storage.returns.flatten()
        old_params = tuple(p.flatten(0, 1) for p in storage.distribution_params)
        old_log_prob = storage.actions_log_prob.flatten()
        actions = storage.actions.flatten(0, 1)
        # KL, targets, squared targets, residuals, squared residuals, sample count
        totals = torch.zeros((6, len(self.beta)), device=self.device, dtype=torch.float64)
        ppo_totals = torch.zeros(2, device=self.device, dtype=torch.float64)
        for start in range(0, len(targets), 8192):
            part = slice(start, start + 8192)
            obs = observation[part]
            params = policy_parameters(self.actor, obs)
            reference = policy_parameters(self.original, obs)
            kl = fixed_std_kl(params, reference)
            y = targets[part].double()
            error = y - self.critic(obs).flatten().double()
            values = torch.stack((kl.double(), y, y.square(), error, error.square(), torch.ones_like(y)))
            totals.index_add_(1, obs["group"], values)
            ppo_kl = fixed_std_kl(params, tuple(p[part] for p in old_params))
            ratio = (self.actor.get_output_log_prob(actions[part]) - old_log_prob[part]).exp()
            clipped = (ratio - 1).abs() > self.clip_param
            ppo_totals += torch.stack((ppo_kl.sum(dtype=torch.float64), clipped.sum()))
        n = totals[-1]
        kl, y, y2, error, error2 = totals[:-1] / n
        variance = y2 - y.square()
        explained = torch.where(variance > 0, 1. - (error2 - error.square()) / variance, torch.nan)
        if not warm:  # the actor is still the original, so a KL of 0 says nothing about the penalty
            self.beta.mul_(torch.where(kl > self.targets, 1.2,
                                       torch.where(kl < self.targets / 2, 1 / 1.2, 1.))).clamp_(.01, 50.)
        return kl.tolist(), explained.tolist(), (ppo_totals / len(targets)).tolist()

    def update(self):
        warm = self.completed < self.warmup
        if warm:
            self.set_lr(CRITIC_LR)
        elif self.completed == self.warmup:
            self.set_lr(ACTOR_LR)
        value_total = torch.zeros((), device=self.device)
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            obs = batch.observations
            values = self.critic(obs)
            clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
            value_loss = torch.maximum((values - batch.returns).square(), (clipped - batch.returns).square()).mean()
            loss = value_loss
            if not warm:
                params = policy_parameters(self.actor, obs)
                with torch.no_grad():
                    reference = policy_parameters(self.original, obs)
                    ppo_kl = float(fixed_std_kl(params, batch.old_distribution_params).mean())
                    if ppo_kl > 2 * self.desired_kl:
                        self.set_lr(max(1e-5, self.learning_rate / 1.5))
                    elif 0 < ppo_kl < self.desired_kl / 2:
                        self.set_lr(min(ACTOR_LR, self.learning_rate * 1.5))
                ratio = (self.actor.get_output_log_prob(batch.actions) - batch.old_actions_log_prob.flatten()).exp()
                advantage = batch.advantages.flatten()
                surrogate = torch.maximum(-advantage * ratio,
                                          -advantage * ratio.clamp(1 - self.clip_param, 1 + self.clip_param))
                # Weighted sample mean = sum of each group's mean times its share of the minibatch.
                anchor = fixed_std_kl(params, reference) * self.beta[obs["group"]]
                loss = loss + surrogate.mean() + anchor.mean()
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters, self.max_grad_norm)
            self.optimizer.step()
            value_total += value_loss.detach()
        kl, explained, (ppo_kl, clipped) = self.measure_update(warm)
        self.storage.clear()
        self.completed += 1
        return dict(phase="critic_warmup" if warm else "ppo", iteration=self.completed,
                    learning_rate=self.learning_rate, ppo_kl=ppo_kl, clip_fraction=clipped,
                    value_loss=float(value_total / (self.num_mini_batches * self.num_learning_epochs))), kl, explained


class Trainer:
    def __init__(self, settings, saved, *, resume=False):
        self.settings = dict(switch_share=0., **settings) if "switch_share" not in settings else settings
        torch.manual_seed(settings["seed"])
        self.env = TuneEnv(settings["envs"], settings["device"], settings["seed"],
                           [Path(path) for path in settings["bank"]], settings["fall_penalty"],
                           self.settings["switch_share"])
        self.ppo = TunePPO(self.env, saved, settings["critic_warmup"],
                           settings.get("kl_targets", TARGETS))
        self.counts = torch.zeros((len(self.env.groups), 3), device=self.env.device, dtype=torch.long)
        if resume:
            self.load(saved)

    def update(self):
        started = perf_counter()
        env, ppo = self.env, self.ppo
        # Steps, episodes, falls, early falls, wall steps, clean steps, and off-wall motion totals.
        stats = torch.zeros((9, len(env.groups)), device=env.device, dtype=torch.float64)
        switch = env.open.switch
        settled = torch.zeros(2, device=env.device, dtype=torch.float64) if switch is not None else None
        with torch.no_grad():
            obs = env.get_observations()
            for _ in range(ROLLOUT_STEPS):
                action = ppo.act(obs)
                obs, reward, done, extras = env.step(action)
                obs["group"] = env.group
                ppo.process_env_step(obs, reward, done, extras)
                wall, fell = extras["wall"], extras["fall_cause"] != 0
                clean = ~wall
                motion = (extras[key].nan_to_num(nan=0., posinf=0., neginf=0.).masked_fill(wall, 0.)
                          for key in ("speed", "speed_error", "turn_error"))
                sample = torch.stack((torch.ones_like(clean), done, fell, fell & (extras["age"] <= round(.4 / DT)),
                                      wall, clean, *motion))
                stats.index_add_(1, env.group, sample.double())
                if switch is not None:
                    lanes = switch.lanes
                    settled_clean = extras["switch_settled"] & clean[:env.splits[0]][lanes]
                    error = sample[-1, :env.splits[0]][lanes].masked_fill(~settled_clean, 0.)
                    settled += torch.stack((error.sum(dtype=torch.float64), settled_clean.sum()))
            ppo.compute_returns(obs)
        metrics, kl, explained = ppo.update()
        self.counts += stats[:3].T.long()
        groups = {}
        for i, (name, group) in enumerate(zip(env.groups, stats.T.tolist(), strict=True)):
            steps, episodes, falls, early, walls, clean, speed, speed_error, turn_error = group
            groups[name] = dict(episodes=int(episodes), falls=int(falls),
                                falls_per_second=falls / (steps * DT) if steps else None,
                                early_fall_share=early / episodes if episodes else None,
                                mean_speed=speed / clean if clean else None,
                                speed_mae=speed_error / clean if clean else None,
                                turn_rate_mae=turn_error / clean if clean else None,
                                wall_step_share=walls / steps if steps else None,
                                value_explained_variance=explained[i] if math.isfinite(explained[i]) else None,
                                kl_to_original=kl[i] if steps else None, beta=float(ppo.beta[i]))
        if "switch" in groups:
            error, count = settled.tolist() if settled is not None else (0., 0.)
            groups["switch"]["settled_turn_rate_mae"] = error / count if count else None
        return dict(metrics, groups=groups, distinct_bank_entries=int(env.used.sum()),
                    seconds=perf_counter() - started)

    def save(self, out):
        ppo, env = self.ppo, self.env
        path = out / f"updates_{ppo.completed}.pt"
        temp = path.with_name(f".{path.name}.tmp")
        state = dict(ppo.save(), iter=ppo.completed - 1,
                     infos=dict(completed_updates=ppo.completed, yaw_curriculum_levels=[8, 8]),
                     tune=dict(settings=self.settings, bank_hashes=env.bank.hashes, counts=self.counts,
                               original=ppo.original.state_dict(), beta=ppo.beta, learning_rate=ppo.learning_rate,
                               env=env.state_dict(), torch_rng=torch.get_rng_state(),
                               cuda_rng=torch.cuda.get_rng_state(env.device) if env.device.type == "cuda" else None))
        with temp.open("wb") as file:
            torch.save(state, file)
            file.flush()
            os.fsync(file.fileno())
        temp.replace(path)
        fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        return path

    def load(self, saved):
        state = saved["tune"]
        if state["bank_hashes"] != self.env.bank.hashes:
            raise ValueError("The screened training banks changed since this run was saved")
        ppo = self.ppo
        ppo.original.load_state_dict(state["original"])
        ppo.optimizer.load_state_dict(saved["optimizer_state_dict"])
        ppo.set_lr(state["learning_rate"])
        ppo.completed = saved["infos"]["completed_updates"]
        ppo.beta.copy_(state["beta"])
        self.counts.copy_(state["counts"])
        self.env.load_state_dict(state["env"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"].cpu(), self.env.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--init", type=Path, help="original walker checkpoint")
    source.add_argument("--resume", type=Path, help="continue a walker_tune checkpoint in its run directory")
    parser.add_argument("--bank", type=Path, nargs="+", help="screened training banks")
    parser.add_argument("--envs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--name")
    parser.add_argument("--iters", type=int, help="number of additional updates")
    parser.add_argument("--critic-warmup", type=int)
    parser.add_argument("--fall-penalty", type=float)
    parser.add_argument("--switch-share", type=float, help="share of open worlds with held side switches (default 0)")
    parser.add_argument("--kl-targets", type=float, nargs=3, metavar=("OPEN", "PLAIN", "EVENT"),
                        help="allowed drift from the original walker per group")
    args = parser.parse_args()
    if args.iters is not None and args.iters < 1:
        parser.error("--iters must be positive")
    if version("rsl-rl-lib") != "6.1.0":
        raise RuntimeError("This trainer targets rsl-rl-lib 6.1.0")
    torch.set_num_threads(1)
    saved = torch.load(args.resume or args.init or DEFAULT_CHECKPOINT, weights_only=True, map_location="cpu")
    settings = dict(bank=[str(TRAIN_BANK)], envs=4096, device="cuda:0", seed=0, critic_warmup=40,
                    fall_penalty=-5., kl_targets=list(TARGETS), switch_share=0.)
    if args.resume:
        if "tune" not in saved:
            parser.error("--resume needs a walker_tune checkpoint; use --init for the original walker")
        settings = dict(kl_targets=list(TARGETS), switch_share=0.)
        settings.update(saved["tune"]["settings"])
    overrides = dict(bank=[str(path.resolve()) for path in args.bank] if args.bank else None,
                     envs=args.envs, device=args.device, seed=args.seed,
                     critic_warmup=args.critic_warmup, fall_penalty=args.fall_penalty,
                     kl_targets=args.kl_targets, switch_share=args.switch_share)
    for key, value in overrides.items():
        if value is not None:
            if args.resume and value != settings[key]:
                parser.error(f"--resume requires the saved --{key.replace('_', '-')} setting ({settings[key]})")
            settings[key] = value
    if not all(math.isfinite(x) and x > 0 for x in settings["kl_targets"]):
        parser.error("--kl-targets must be positive")
    if not 0. <= settings["switch_share"] <= .5:
        parser.error("--switch-share must be between 0 and .5")
    if settings["envs"] < 4 or settings["critic_warmup"] < 0 or not math.isfinite(settings["fall_penalty"]):
        parser.error("--envs must be at least 4, --critic-warmup nonnegative and --fall-penalty finite")
    name = args.name or (args.resume.resolve().parent.name if args.resume else "walker-tune")
    if Path(name).name != name or name in ("", ".", ".."):
        parser.error("--name must be one directory name")
    out = HERE / "runs" / name
    log_path = out / "log.jsonl"
    if args.resume:
        if args.resume.resolve().parent != out.resolve():
            parser.error("--resume checkpoint must be inside runs/<name>")
        completed = saved["infos"]["completed_updates"]
        if any(int(path.stem.removeprefix("updates_")) > completed for path in out.glob("updates_*.pt")):
            parser.error("--resume requires the latest checkpoint in the run")
        if log_path.exists():
            rows = log_path.read_text().splitlines()
            if rows and json.loads(rows[-1])["iteration"] > completed:
                parser.error("log.jsonl has updates newer than this checkpoint")
    elif out.exists():
        parser.error(f"Run directory already exists: {out}. Use --resume to continue.")
    stop = None

    def request_stop(signum, _frame):
        nonlocal stop
        stop = stop or signal.Signals(signum)

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    trainer = Trainer(settings, saved, resume=bool(args.resume))
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
    path = args.resume
    target = trainer.ppo.completed + args.iters if args.iters is not None else math.inf
    while stop is None and trainer.ppo.completed < target:
        row = trainer.update()
        line = json.dumps(row, allow_nan=False)
        with log_path.open("a") as file:
            file.write(line + "\n")
        print(line, flush=True)
        if trainer.ppo.completed % 100 == 0:
            path = trainer.save(out)
    if path is None or path.name != f"updates_{trainer.ppo.completed}.pt":
        path = trainer.save(out)
    print(f"Saved {path} after {trainer.ppo.completed} updates", flush=True)
    if stop is not None:
        raise SystemExit(128 + int(stop))


if __name__ == "__main__":
    main()
