"""PPO residual training on the v4 lift with a stage curriculum.

python train_v4.py --out ppo-v4a --steps 6000000 [--stage 0] [--init path.zip] [--workers 12]
Pause/stop: create stop.request in the output folder.
"""
import argparse
import json
import math
from functools import partial
from pathlib import Path

import numpy as np
import torch

from v4_env import V4LiftEnv

HERE = Path(__file__).resolve().parent
EVAL_SEEDS = tuple(range(9000, 9036))
PPO = dict(learning_rate=1e-4, n_steps=1024, batch_size=1024, n_epochs=5, clip_range=.10, target_kl=.015,
           ent_coef=5e-4, max_grad_norm=.5, gamma=.99)
ACTION_STD = .25
PROMOTE = (.80, 1)          # success rate, max falls; needed on two consecutive evals


def make_env(stage, evaluation=False):
    return V4LiftEnv(stage=stage, evaluation=evaluation)


def wilson_lcb(k, n, z=1.96):
    if n == 0:
        return 0.
    p = k / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def evaluate(model, stage):
    env = make_env(stage, evaluation=True)
    wins = falls = 0
    band, yaw = [], []
    for seed in EVAL_SEEDS:
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, te, tr, info = env.step(action)
            done = te or tr
        wins += bool(info["success"])
        falls += bool(info["fell"])
        band.append(info["in_band_s"])
        yaw.append(info["max_yaw_deg"])
    n = len(EVAL_SEEDS)
    return dict(stage=stage, successes=wins, n=n, falls=falls, lcb=wilson_lcb(wins, n),
                in_band_s=float(np.mean(band)), max_yaw_deg=float(np.mean(yaw)))


def main():
    from stable_baselines3 import PPO as Algo
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=6_000_000)
    ap.add_argument("--stage", type=int, default=0)
    ap.add_argument("--max-stage", type=int, default=2)
    ap.add_argument("--init")
    ap.add_argument("--lr", type=float)
    ap.add_argument("--land-w0", type=float, default=.08)
    ap.add_argument("--land-w1", type=float, default=.08)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--eval-every", type=int, default=250_000)
    ap.add_argument("--std", type=float, default=ACTION_STD)
    a = ap.parse_args()
    out = HERE / a.out
    out.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    envs = VecMonitor(SubprocVecEnv([partial(make_env, a.stage)] * a.workers, start_method="spawn"),
                      filename=str(out / "train.monitor.csv"), info_keywords=("success", "fell", "stage"))
    if a.init:
        model = Algo.load(a.init, env=envs, device="cpu",
                          custom_objects={"learning_rate": a.lr} if a.lr else None)
    else:
        model = Algo("MlpPolicy", envs, device="cpu", verbose=0, seed=1,
                     policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=math.log(a.std)),
                     **{**PPO, **({"learning_rate": a.lr} if a.lr else {})})
        with torch.no_grad():                     # zero-init action head: residual starts at exactly zero
            model.policy.action_net.weight.zero_()
            model.policy.action_net.bias.zero_()

    class Cb(BaseCallback):
        def __init__(self):
            super().__init__()
            self.stage, self.wins, self.next_eval, self.best = a.stage, 0, a.eval_every, None
            self.start_steps = 0

        def _on_step(self):
            if (out / "stop.request").exists():
                return False
            if self.num_timesteps >= self.next_eval:
                done_frac = min(1., (self.num_timesteps - self.start_steps) / 2_000_000)
                self.training_env.env_method("set_land_w", a.land_w0 + (a.land_w1 - a.land_w0) * done_frac)
                self.next_eval += a.eval_every
                rep = evaluate(self.model, self.stage)
                ok = rep["successes"] / rep["n"] >= PROMOTE[0] and rep["falls"] <= PROMOTE[1]
                self.wins = self.wins + 1 if ok else 0
                rank = (self.stage, rep["lcb"], -rep["falls"])
                label = f"{self.num_timesteps:08d}"
                self.model.save(out / f"ppo-{label}.zip")
                if self.best is None or rank > self.best:
                    self.best = rank
                    self.model.save(out / "best.zip")
                promoted = ""
                if self.wins == 2 and self.stage < a.max_stage:
                    self.stage += 1
                    self.wins = 0
                    self.training_env.env_method("set_stage", self.stage)
                    promoted = f" -> stage {self.stage}"
                (out / f"eval-{label}.json").write_text(json.dumps(dict(steps=self.num_timesteps, **rep)), "utf-8")
                print(f"{self.num_timesteps:,} steps stage {rep['stage']} | {rep['successes']}/{rep['n']} "
                      f"{rep['falls']} falls LCB {rep['lcb']:.3f} band {rep['in_band_s']:.2f}s "
                      f"yaw {rep['max_yaw_deg']:.1f}deg{promoted}", flush=True)
            return True

    try:
        print(f"start stage {a.stage} | zero-residual baseline: {json.dumps(evaluate(model, a.stage))}", flush=True)
        model.learn(total_timesteps=a.steps, callback=Cb())
        model.save(out / "final.zip")
    finally:
        envs.close()


if __name__ == "__main__":
    main()
