"""Train a PPO correction after the second stilt begins its return to ground."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
import time

import mujoco
import numpy as np

from benchmark_balance import get_policy
from gait_feedback import FeedbackChain, SAGITTAL_ROWS, SHAPE, SIGNALS, fixtures, load_feedback
from ppo_balance import LOG_2PI, actor_layers, gae, mean_action, optimize, pack
from recovery import write_checkpoint
from walk_curriculum import FEATURE_COUNT, NAMES, ScenarioCache, adapt, load_tuning
from walk_handoff import capture_point


FORMAT = "takeuma-swing-ppo-v1"
ACTIONS = SHAPE[0]
OBSERVATIONS = 2 * SIGNALS + 9 + ACTIONS
CONTROLLER = None


class SwingSimulator:
    def __init__(self, baseline, first, tuning, launch):
        factory = partial(FeedbackChain, matrix=launch, actor=self.supplied_action)
        self.cache = ScenarioCache(baseline, first, tuning, factory)
        self.launch = launch

    def supplied_action(self, _):
        return self.command

    def reset(self, fixture):
        self.chain = self.cache.reset_at_launch(fixture.trial)
        if self.chain is None:
            return None
        from walk_curriculum import landing_features

        chain = self.chain
        chain.push = fixture.push
        chain.begin_feedback()
        self.base = chain.data.ctrl.copy()
        settings = adapt(self.cache.targets, self.launch, landing_features(chain))
        self.tempo, self.roll, self.swing = settings[:3]
        self.settle = settings[3:]
        self.command = np.zeros(ACTIONS)
        self.alone = self.longest = self.drift = self.lift = self.mounted = 0.0
        self.fell = False
        self.tips_loaded = False
        self.horizon_ticks = round(2.25 / chain.dt)
        self.contact_interval = round(.01 / chain.dt)
        self.integrate(round(1.0 / chain.dt))
        return None if self.fell else chain.observation()

    def integrate(self, steps):
        chain = self.chain
        dt, d = chain.dt, chain.data
        for _ in range(steps):
            t = chain.feedback_tick * dt
            chain.controls(self.base, t * self.tempo, self.roll, self.swing, self.settle)
            mujoco.mj_step(chain.model, d)
            positions = d.geom_xpos[chain.robot.tip_ids] - chain.tip_start
            self.drift = max(self.drift, float(np.linalg.norm(positions[1, :2])))
            self.lift = max(self.lift, float(positions[0, 2]))
            if chain.feedback_tick % self.contact_interval:
                continue
            tips, pegs, ground = chain.robot.probe.contacts()
            self.fell = bool(ground or d.xpos[chain.robot.rider, 2] < .50
                             or d.xmat[chain.robot.rider, 8] < .65)
            if self.fell:
                break
            dt_contacts = self.contact_interval * dt
            on_right = tips["right"] > 30 and pegs["right"] > 10 and tips["left"] < 1
            self.alone = self.alone + dt_contacts if on_right else 0.
            self.longest = max(self.longest, self.alone)
            self.tips_loaded = all(tips[side] > 10 and pegs[side] > 10 for side in ("left", "right"))
            self.mounted = self.mounted + dt_contacts if self.tips_loaded else 0.

    def step(self, action):
        chain = self.chain
        before = chain.feedback_tick
        previous = self.command
        self.command = action
        self.integrate(min(chain.sample_ticks, self.horizon_ticks - before))
        elapsed = (chain.feedback_tick - before) * chain.dt
        duration = chain.feedback_tick * chain.dt
        result = self.metrics()
        error, velocity = capture_point(chain)
        reward = elapsed * (
            1.35 + .85 * self.tips_loaded * (duration >= 1.55) + .5 * chain.data.xmat[chain.robot.rider, 8]
            - min(1.4, 27 * self.drift) - .90 * np.linalg.norm(error) - .12 * np.mean(np.square(action - previous))
        )
        end = self.fell or chain.feedback_tick >= self.horizon_ticks
        if self.fell:
            reward -= .8
        elif end:
            reward += 2.5 * result["strict"] + 1.8 * result["ready"] + .8 * min(.50, self.mounted)
            reward -= min(1.30, 4.0 * np.linalg.norm(error)) + .80 * max(0, -velocity[0])
        return chain.observation(), float(reward), end, result

    def metrics(self):
        c = self.chain
        advancing = float(c.data.geom_xpos[c.robot.tip_ids[0], 0] - c.tip_start[0, 0])
        strict = (not self.fell and c.feedback_tick >= self.horizon_ticks
                  and self.drift <= .020 and self.lift >= .015 and advancing >= .10
                  and self.longest >= .10 and self.mounted >= .25)
        error, velocity = capture_point(c)
        distance = float(np.linalg.norm(error))
        ready = strict and distance <= .045 and -.065 <= velocity[0] <= .21
        return {"strict": bool(strict), "ready": bool(ready), "fell": self.fell,
                "duration_s": round(c.feedback_tick * c.dt, 3), "capture_distance_m": round(distance, 4),
                "advance_m": round(advancing, 4), "drift_m": round(self.drift, 4),
                "final_mounted_s": round(self.mounted, 3)}


def worker_init(baseline, first, tuning, launch):
    global CONTROLLER
    CONTROLLER = SwingSimulator(baseline, first, tuning, launch)


def episode(job):
    fixture, actor, teacher, std, seed = job
    env = CONTROLLER
    observation = env.reset(fixture)
    if observation is None:
        return None
    rng = np.random.default_rng(seed)
    records = ([], [], [], [])
    while True:
        mean = mean_action(actor, teacher, observation)
        noise = rng.standard_normal(ACTIONS, dtype=np.float32)
        raw = mean + std * noise
        following, reward, end, metrics = env.step(np.tanh(raw))
        for target, value in zip(records, (observation, raw, np.sum(-.5 * (noise ** 2 + LOG_2PI)
                                                                    - np.log(std)), reward)):
            target.append(value)
        observation = following
        if end:
            return tuple(np.asarray(item, dtype=np.float32) for item in records) + (observation, True, metrics)


def teacher_matrix(weights):
    matrix = np.zeros((ACTIONS, OBSERVATIONS), dtype=np.float32)
    matrix[:SAGITTAL_ROWS, :SIGNALS] = weights[:SAGITTAL_ROWS]
    matrix[SAGITTAL_ROWS:, SIGNALS:2 * SIGNALS] = weights[SAGITTAL_ROWS:]
    return matrix


def selection(env, cases, actor, teacher):
    strict = ready = 0
    returns = []
    for case in cases:
        obs = env.reset(case)
        value = 0.
        if obs is not None:
            end = False
            while not end:
                obs, reward, end, row = env.step(np.tanh(mean_action(actor, teacher, obs)))
                value += reward
            strict += row["strict"]
            ready += row["ready"]
        returns.append(value)
    return strict, ready, .72 * float(np.mean(returns)) + .28 * min(returns)


def train(args, tuning, launch, teacher):
    import torch
    from torch import nn

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    actor = nn.Sequential(nn.Linear(OBSERVATIONS, 48), nn.Tanh(), nn.Linear(48, 48), nn.Tanh(), nn.Linear(48, ACTIONS))
    critic = nn.Sequential(nn.Linear(OBSERVATIONS, 48), nn.Tanh(), nn.Linear(48, 48), nn.Tanh(), nn.Linear(48, 1))
    with torch.no_grad():
        actor[-1].weight.zero_()
        actor[-1].bias.zero_()
    log_std = nn.Parameter(torch.full((ACTIONS,), np.log(args.noise), dtype=torch.float32))
    optimizer = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()) + [log_std], lr=args.lr)
    teacher_tensor = torch.from_numpy(teacher)
    env = SwingSimulator(args.baseline, args.first, tuning, launch)
    validation = tuple(fixtures(args.seed + 851_387, 16, args.strength, args.grip, args.shove))
    dataset = tuple(fixtures(args.seed + 363_157, 36, args.strength, args.grip, args.shove))
    rng = np.random.default_rng(args.seed + 761)
    best = selection(env, validation, actor_layers(actor), teacher)
    samples = 0
    checkpoint = args.output.with_suffix(".latest.pt")
    begin = 1
    if args.resume:
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if state["seed"] != args.seed or not np.array_equal(state["teacher"].numpy(), teacher):
            raise ValueError("Resume needs the original seed and teacher")
        actor.load_state_dict(state["actor"])
        critic.load_state_dict(state["critic"])
        optimizer.load_state_dict(state["optimizer"])
        with torch.no_grad():
            log_std.copy_(state["log_std"])
        torch.random.set_rng_state(state["torch_rng"])
        rng.bit_generator.state = json.loads(state["numpy_rng"])
        begin, samples, best = state["update"] + 1, state["samples"], tuple(state["selection"])
    now = time.perf_counter()

    def save(update):
        write_checkpoint(args.output, {
            "format": FORMAT, "method": "PPO", "seed": args.seed, "update": update,
            "samples": samples, "selection": list(best), "selection_total": len(validation),
            "actor": pack(actor_layers(actor)), "teacher": teacher.tolist(), "launch": launch.tolist(),
            "first": args.first.name, "tuning": args.tuning.name,
        })

    if not args.resume:
        save(0)
    print(f"PPO swing initial {best[0]} placed, {best[1]} ready out of {len(validation)}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=worker_init,
                             initargs=(args.baseline, args.first, tuning, launch)) as pool:
        for update in range(begin, args.updates + 1):
            weights, spread = actor_layers(actor), log_std.exp().detach().numpy().copy()
            trials = [dataset[0] if i % 6 == 0 else dataset[rng.integers(1, len(dataset))]
                      for i in range(args.episodes)]
            jobs = ((trial, weights, teacher, spread, args.seed + update * 1601 + i)
                    for i, trial in enumerate(trials))
            rollouts = [row for row in pool.map(episode, jobs) if row is not None]
            batch = gae(rollouts, critic, torch)
            samples += len(batch[0])
            optimize(batch, actor, critic, log_std, teacher_tensor, optimizer, torch)
            if update == begin or update % 10 == 0 or update == args.updates:
                current = selection(env, validation, actor_layers(actor), teacher)
                if current > best:
                    best = current
                    save(update)
                print(f"PPO swing {update}/{args.updates} | {samples:,} decisions | "
                      f"{best[0]} placed {best[1]} ready | {time.perf_counter() - now:.1f} s", flush=True)
            if update % 20 == 0 or update == args.updates:
                temp = checkpoint.with_suffix(".tmp")
                torch.save({
                    "actor": actor.state_dict(), "critic": critic.state_dict(), "optimizer": optimizer.state_dict(),
                    "log_std": log_std.detach(), "selection": best, "update": update, "samples": samples,
                    "seed": args.seed, "teacher": teacher_tensor, "torch_rng": torch.random.get_rng_state(),
                    "numpy_rng": json.dumps(rng.bit_generator.state),
                }, temp)
                temp.replace(checkpoint)


def unpack(path):
    row = json.loads(Path(path).read_text(encoding="utf-8"))
    actor = [(np.array(layer["weight"], np.float32), np.array(layer["bias"], np.float32))
             for layer in row["actor"]]
    teacher = np.array(row["teacher"], np.float32)
    launch = np.array(row["launch"], dtype=float)
    if (row.get("format") != FORMAT or teacher.shape != (ACTIONS, OBSERVATIONS)
            or launch.shape != (len(NAMES), FEATURE_COUNT)):
        raise ValueError("Invalid second-swing PPO checkpoint")
    return row, actor, teacher, launch


def verify(args, tuning):
    _, actor, teacher, launch = unpack(args.output)
    controller = get_policy(args.first)
    rows = []
    for case in fixtures(args.seed, args.count, args.strength, args.grip, args.shove):
        prior = FeedbackChain(args.baseline, controller, case.trial, np.zeros_like(launch), push=case.push)
        learned = FeedbackChain(args.baseline, controller, case.trial, launch, push=case.push,
                                actor=lambda obs: np.tanh(mean_action(actor, teacher, obs)))
        rows.append({"start": case.trial.case.__dict__, "push": case.push,
                     "previous": prior.verify(tuning), "ppo": learned.verify(tuning)})
    return {"seed": args.seed, "cases": rows, "total": len(rows),
            "summary": {name: sum(row[name]["passed"] for row in rows) for name in ("previous", "ppo")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "verify"))
    rig = Path(__file__).resolve().parent
    parser.add_argument("--first", type=Path, default=rig / "plant-profile.json")
    parser.add_argument("--baseline", type=Path, default=rig / "step-policy.json")
    parser.add_argument("--tuning", type=Path, default=rig / "chained-tune.json")
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--output", type=Path, default=rig / "ppo-swing-experiment.json")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--updates", type=int, default=220)
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--strength", type=float, default=.022)
    parser.add_argument("--grip", type=float, default=.085)
    parser.add_argument("--shove", type=float, default=4)
    parser.add_argument("--noise", type=float, default=.060)
    parser.add_argument("--lr", type=float, default=.0002)
    args = parser.parse_args()
    if args.seed is None:
        args.seed = 885_271 if args.mode == "train" else 641_932
    if (not all(np.isfinite(v) for v in (args.strength, args.grip, args.shove, args.noise, args.lr))
            or min(args.count, args.workers, args.updates) < 1 or args.episodes < 2 or args.lr <= 0
            or not .02 <= args.noise <= .49 or not 0 <= args.grip < 1 or min(args.strength, args.shove) < 0):
        parser.error("invalid policy or simulator settings")
    tuning = load_tuning(args.tuning)
    if args.mode == "train":
        weights, launch = np.zeros(SHAPE), np.zeros((len(NAMES), FEATURE_COUNT))
        if args.teacher:
            _, weights, launch = load_feedback(args.teacher)
        train(args, tuning, launch, teacher_matrix(weights))
    else:
        print(json.dumps(verify(args, tuning), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
