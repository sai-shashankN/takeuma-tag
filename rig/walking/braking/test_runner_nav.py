"""CPU checks of the runner game's shared observations and step ordering."""
import math
import unittest
from unittest.mock import patch

import torch
import warp as wp

from brake_nav import DEFAULT_CHECKPOINT, RealNav, mjw
from runner_nav import (CAUGHT, CHASER_FELL, EPISODE_CYCLES, ESCAPED, ONGOING, RUNNER_FELL,
                        RunnerGame, first_event, place)


def fixed_pose(world, x, y, heading):
    mask = torch.ones(1, dtype=torch.bool)
    place(world, mask, torch.tensor([[x, y]]))
    env, rig = world.env, world.env.rig
    with env.scope():
        base = rig.model.joint("rider_base").qposadr[0]
        q = wp.to_torch(env.data.qpos)
        q[:, base + 3:base + 7] = torch.tensor([math.cos(heading / 2), 0., 0., math.sin(heading / 2)])
        mjw.kinematics(env.model, env.data)
        mjw.forward(env.model, env.data)


class RunnerChecks(unittest.TestCase):
    def test_observation_matches_legacy_for_placed_pair(self):
        game = RunnerGame(1, "cpu", DEFAULT_CHECKPOINT, 23, chasers=None)
        legacy = RealNav(1, "cpu", DEFAULT_CHECKPOINT, seed=23, runner_obs="history")
        fixed_pose(game.chaser, 12.2, -9., 0.74)
        fixed_pose(game.runner, 10.1, -6.8, -1.03)
        fixed_pose(legacy, 12.2, -9., 0.74)
        game.ch.meas[:] = torch.tensor([[0.37, -0.19]])
        game.ch.unit[:] = torch.tensor([[0.24, -0.72]])
        game.ch.own[:] = torch.arange(12).reshape(1, 3, 4) / 20.
        game.rh.velocity[:] = torch.tensor([[[0.4, -0.2], [0.21, 0.7], [-0.25, 0.1]]])
        game.rh.turn[:] = -0.85
        chaser, runner = game.chaser.pose(), game.runner.pose()
        legacy.goal.copy_(runner[:, :2])
        legacy.goal_vel.copy_(game.rh.velocity[:, 0])
        legacy.runner_vel_history.copy_(game.rh.velocity[:, 1:])
        legacy.runner_turn.copy_(game.rh.turn)
        legacy.meas.copy_(game.ch.meas)
        legacy.last_unit.copy_(game.ch.unit)
        legacy.history.copy_(game.ch.own)
        actual, expected = game.chaser_obs(chaser, runner), legacy.obs()
        self.assertEqual(actual.shape, (1, 32))
        error = (actual - expected).abs().max().item()
        print(f"Placed chaser observation max absolute difference: {error:.9g}")
        self.assertLess(error, 1e-6)

    def test_terminal_order(self):
        # Columns are independent games. In the first, catch and runner fall
        # coincide at tick 2. In the second, a runner fall beats a later catch.
        distance = torch.tensor([[0.8, 0.8, 0.8, 0.8, 0.8, 0.8],
                                 [0.6, 0.6, 0.4, 0.6, 0.6, 0.6],
                                 [0.4, 0.4, 0.3, 0.4, 0.6, 0.5],
                                 [0.3, 0.3, 0.2, 0.3, 0.6, 0.6]])
        runner_cause = torch.zeros_like(distance)
        chaser_cause = torch.zeros_like(distance)
        runner_cause[2, 0] = runner_cause[1, 1] = runner_cause[2, 2] = runner_cause[1, 4] = 1
        chaser_cause[1, 3] = chaser_cause[1, 4] = 2
        outcome, step = first_event(distance, runner_cause, chaser_cause)
        self.assertEqual(outcome.tolist(), [CAUGHT, RUNNER_FELL, CAUGHT, CHASER_FELL, RUNNER_FELL, ONGOING])
        self.assertEqual(step.tolist(), [2, 1, 1, 1, 1, 3])

    def test_terminal_rewards_use_the_winning_step(self):
        game = RunnerGame(1, "cpu", DEFAULT_CHECKPOINT, 31, chasers=None)
        fixed_pose(game.chaser, 0., 0., 0.)
        fixed_pose(game.runner, 2., 0., 0.)
        poses = [walker.pose() for walker in game.worlds]
        motion = [walker.motion() for walker in game.worlds]
        chaser = torch.zeros(401, 1, 5)
        runner = torch.zeros_like(chaser)
        runner[..., 0] = 2.
        # The runner falls at tick 100 with v=0.5, w=-0.25, then crosses within 0.5 m.
        runner[100, 0] = torch.tensor([1.5, 0., 0.5, -0.25, 1.])
        runner[101:, 0, 0] = 0.4
        with patch.object(game, "advance", return_value=(poses, motion, (chaser, runner))):
            reward, done, info = game.step(torch.zeros(1, 2))
        self.assertTrue(done.item())
        self.assertEqual(info["outcome"].item(), RUNNER_FELL)
        self.assertAlmostEqual(info["duration_s"].item(), 0.2, places=6)
        self.assertAlmostEqual(info["parts"][0, 5].item(), -28., places=6)
        self.assertAlmostEqual(reward.item(), -28., places=6)
        game.t.fill_(EPISODE_CYCLES - 1)
        runner.zero_()
        runner[..., 0] = 2.
        with patch.object(game, "advance", return_value=(poses, motion, (chaser, runner))):
            reward, done, info = game.step(torch.zeros(1, 2))
        self.assertTrue(done.item())
        self.assertEqual(info["outcome"].item(), ESCAPED)
        self.assertAlmostEqual(info["time_s"].item(), 30.4, places=5)
        self.assertAlmostEqual(reward.item(), 15.1, places=5)


if __name__ == "__main__":
    unittest.main()
