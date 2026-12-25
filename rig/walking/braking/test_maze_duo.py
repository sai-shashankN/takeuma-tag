"""CPU tests for the collector and dodger policy."""
from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from brake_nav import RUNS
from maze_chase import CHASER, CHASER_DIM, PARTS, RUNNER, RUNNER_DIM, TIMEOUT, load_policy
from maze_chase_train import Matchups, Pool, optimizer, update
from maze_dodge import DodgeBand, DuoRunner, load_runner, path_distance, widen_dodger, with_mode
from maze_dodge_train import RunnerTraining, main

CHASERS = RUNS / "maze-chase1"
COLLECTOR = CHASERS / "runner-001025.pt"
INIT = RUNS / "maze-dodge2" / "runner-000150.pt"


class TestGame:
    """Fixed observations and short games for checking rollout and CLI wiring."""
    worlds = ()  # no physics here, so no shoves to switch

    __test__ = False

    def __init__(self, n, device="cpu", checkpoint=None, seed=0, k=10, **kwargs):
        self.n, self.device, self.k = n, torch.device(device), k
        self.t = torch.zeros(n, dtype=torch.long)
        self.started_close = self.t.bool()
        self.live = torch.ones((n, k), dtype=torch.bool)
        self.positions = torch.zeros((2, n, 3))
        self.positions[CHASER, :, 0] = torch.arange(1, n + 1)
        centres = np.column_stack((np.arange(n + 1), np.zeros(n + 1)))
        bfs = torch.full((n + 1, n + 1), 31.)
        self.chaser_grid = SimpleNamespace(bfs=bfs, centres=centres, distance=bfs.numpy(),
                                           edges=[[] for _ in centres],
                                           rider_cells=lambda xy: (None, xy[:, 0].long(), None))
        self.riders = [SimpleNamespace(history=torch.zeros(n, 1, 2),
                                       world=SimpleNamespace(pose=lambda side=side: self.positions[side],
                                                             fall_causes=[]))
                       for side in (RUNNER, CHASER)]
        self.runner = self.riders[RUNNER]
        self.runner_obs = torch.randn((n, RUNNER_DIM), generator=torch.Generator().manual_seed(seed))
        self.chaser_obs = torch.zeros(n, CHASER_DIM)
        self.distances = bfs[1:, 0]
        self.distances[1::2] = 16.
        self.ends = torch.arange(1, n + 1)
        self.commands = []

    def obs(self, *, runner_only=False):
        return self.runner_obs if runner_only else (self.runner_obs, self.chaser_obs)

    def guide(self, **kwargs):
        return torch.zeros((self.n, 2))

    def reset(self, done):
        self.t[done] = 0

    def step(self, commands, **kwargs):
        self.commands.append(tuple(command.clone() for command in commands))
        self.t += 1
        done = self.t >= self.ends
        parts = torch.zeros((2, self.n, len(PARTS)))
        parts[RUNNER, :, 0] = torch.arange(1, self.n + 1)
        zeros = torch.zeros((2, self.n), dtype=torch.long)
        measured = torch.zeros((2, self.n, 2))
        measured[RUNNER, :, 0] = .5
        return parts.sum(-1), done, dict(parts=parts, duration=torch.ones(self.n),
                                         outcome=done.long() * TIMEOUT, collected=self.t % 2,
                                         wrap_counts=zeros, scrape=zeros.bool(), causes=zeros, measured=measured)


class DuoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def assert_same(self, a, b):
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def training(self):
        game = TestGame(4)
        chaser = load_policy(CHASERS / "chaser-001025.pt", CHASER, "cpu")
        pool = Pool(chaser, ("guide",), permanent_share=0.)
        opponents = Matchups(game, (None, pool), np.random.default_rng(0), seat=CHASER)
        opponents.reset(np.arange(game.n))
        duo = DuoRunner(load_policy(COLLECTOR, RUNNER, "cpu").actor,
                        widen_dodger(load_policy(INIT, RUNNER, "cpu")))
        return RunnerTraining(game, duo.dodger, None, None, opponents, 20., duo=duo), pool.current.policy

    def test_band(self):
        game, band = TestGame(2), DodgeBand()
        for distance, expected in ((25, False), (20, True), (27, True), (29, False), (25, False)):
            game.distances[:] = torch.tensor([distance, 20.])
            self.assertEqual(band.advance(game).tolist(), [expected, True])
        game.distances[:] = 25
        self.assertEqual(band.advance(game, reset=torch.tensor([False, True])).tolist(), [False, False])
        self.assertFalse(band.switched.any())
        game.distances[:] = 20
        self.assertEqual(band.advance(game, reset=torch.tensor([True, False])).tolist(), [True, True])
        self.assertEqual(band.switched.tolist(), [False, True])

    def test_widened_checkpoint(self):
        original = load_policy(INIT, RUNNER, "cpu")
        wider = widen_dodger(deepcopy(original))
        obs = torch.randn(8, RUNNER_DIM)
        for mode in (False, True):
            features = with_mode(obs, torch.full((len(obs),), mode))
            self.assert_same(wider.actor(features), original.actor(obs))
            self.assert_same(wider.critic(features), original.critic(obs))
        self.assert_same(wider.log_std, original.log_std)

    def test_step_actions_and_successors(self):
        training, _ = self.training()
        game = training.game
        game.ends[:] = torch.tensor([3, 1, 3, 3])
        step = game.step

        def change_distance(commands):
            result = step(commands)
            game.distances[:] = torch.tensor([20., 25., 21., 29.])
            return result

        game.step = change_distance
        mode = torch.tensor([False, True, False, True])
        obs = with_mode(game.runner_obs, mode)
        torch.manual_seed(19)
        dist = training.net.dist(obs)
        expected = training.duo.collector(game.runner_obs)
        expected[mode] = torch.distributions.Normal(dist.mean[mode], dist.stddev[mode]).sample()
        torch.manual_seed(19)
        with patch("maze_dodge.path_distance", wraps=path_distance) as calls:
            first, = training.collect(1, imitation=False)
            second, = training.collect(1, imitation=False)
        self.assertEqual(calls.call_count, 3)  # Two decisions and one pending successor.
        self.assert_same(game.commands[0][RUNNER], expected)
        self.assert_same(first[7], mode)
        self.assertEqual(second[7].tolist(), [True, False, False, False])
        self.assert_same(first[4], second[3])
        self.assertEqual(training.modes.row()["switches_per_minute"], 30.)

    def test_ppo_masks_far_decisions_and_freezes_both_policies(self):
        training, chaser = self.training()
        net, collector = training.net, training.duo.collector
        actor_before, collector_before, chaser_before = map(deepcopy, (net.actor, collector, chaser))
        other = deepcopy(net)
        opts = optimizer(net), optimizer(other)
        for _ in range(2):
            rows = training.collect(2, imitation=False)
            altered = [(obs, raw + (~eligible[:, None]) * 30, *rest, eligible, labels)
                       for obs, raw, *rest, eligible, labels in rows]
            torch.manual_seed(123)
            self.assertEqual(update(net, opts[0], rows, train_actor=True)["actor_samples"], 4)
            torch.manual_seed(123)
            update(other, opts[1], altered, train_actor=True)
            self.assert_same(net.state_dict(), other.state_dict())
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(net.actor.parameters(), actor_before.parameters())))
        self.assert_same(collector.state_dict(), collector_before.state_dict())
        self.assert_same(chaser.state_dict(), chaser_before.state_dict())
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in collector.parameters()))

    def test_no_dodge_decisions(self):
        training, _ = self.training()
        training.game.distances.fill_(31.)
        net = training.net
        before = deepcopy(net.state_dict())
        result = update(net, optimizer(net), training.collect(2, imitation=False), train_actor=True)
        self.assertEqual(result["actor_samples"], 0)
        self.assertFalse(result["actor_updated"])
        self.assertTrue(result["critic_updated"])
        self.assert_same(net.actor.state_dict(), {k[6:]: v for k, v in before.items() if k.startswith("actor.")})
        self.assert_same(net.log_std, before["log_std"])
        self.assertTrue(any(not torch.equal(p, before[f"critic.{k}"]) for k, p in net.critic.named_parameters()))

    def test_init_from_duo_checkpoint(self):
        with tempfile.TemporaryDirectory(dir=RUNS, prefix="wall-smoke-test-") as folder:
            out = Path(folder)
            source = out / "duo-init.pt"
            checkpoint = load_runner(RUNS / "maze-duo1" / "runner-000100.pt", "cpu")
            checkpoint.on, checkpoint.off = 17., 25.
            checkpoint.save(source, 10, 100)
            args = ["maze_dodge_train.py", "--name", out.name, "--init", str(source), "--device", "cpu",
                    "--envs", "4", "--iters", "0", "--phase-a-rounds", "0", "--initial-std", ".4",
                    "--imitation-rounds", "1", "2", "--imitation-weights", "0", "0"]
            path = out / "runner-phase-a.pt"
            with patch("maze_dodge_train.MazeChase", TestGame):
                with patch.object(sys, "argv", args), self.assertRaisesRegex(SystemExit, "requires --collector"):
                    main()
                with (patch.object(sys, "argv", [*args, "--collector", str(INIT)]),
                      self.assertRaisesRegex(SystemExit, "--collector weights differ")):
                    main()
                self.assertFalse(path.exists())
                with patch.object(sys, "argv", [*args, "--collector", str(COLLECTOR)]):
                    main()
            initialized = load_runner(path, "cpu")
            self.assertEqual((initialized.on, initialized.off), (checkpoint.on, checkpoint.off))
            self.assert_same(initialized.dodger.actor.state_dict(), checkpoint.dodger.actor.state_dict())
            self.assert_same(initialized.dodger.log_std, torch.full((2,), math.log(.4)))
            obs = TestGame(4, seed=19).runner_obs
            with torch.no_grad():
                for mode in (torch.zeros(4, dtype=torch.bool), torch.ones(4, dtype=torch.bool)):
                    features = with_mode(obs, mode)
                    self.assert_same(initialized(obs, mode), checkpoint(obs, mode))
                    self.assert_same(initialized.dodger.critic(features), checkpoint.dodger.critic(features))

    def test_cli_save_resume_and_evaluate(self):
        with tempfile.TemporaryDirectory(dir=RUNS, prefix="duo-smoke-test-") as folder:
            out = Path(folder)

            def run(script, *args, ok=True):
                cli = "import runpy, sys, maze_chase; from test_maze_duo import TestGame\n"
                cli += "maze_chase.MazeChase = TestGame; sys.argv.pop(0); runpy.run_path(sys.argv[0], run_name='__main__')"
                proc = subprocess.run([sys.executable, "-c", cli, script, "--device", "cpu",
                                       "--name", out.name, *args], cwd=Path(__file__).parent,
                                      capture_output=True, text=True, timeout=20)
                self.assertEqual(proc.returncode == 0, ok, proc.stdout + proc.stderr)
                return proc

            train = "maze_dodge_train.py"
            options = ("--envs", "4", "--cycles", "2", "--critic-warmup", "0",
                       "--phase-a-rounds", "0", "--imitation-rounds", "1", "2", "--imitation-weights", "0", "0")
            error = run(train, "--collector", str(COLLECTOR), ok=False)
            self.assertIn("--phase-a-rounds 0 and zero --imitation-weights", error.stderr)
            run(train, *options, "--collector", str(COLLECTOR), "--init", str(INIT), "--iters", "25")
            self.assertEqual(sorted(p.name for p in out.glob("runner-0*.pt")), ["runner-000025.pt"])
            run(train, *options, "--snapshot-interval", "1", "--resume", "--iters", "26")
            rows = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
            self.assertEqual([r["phase_round"] for r in rows], list(range(1, 27)))
            self.assertTrue(all(r["modes"]["dodge_share"] == .5 for r in rows))
            path = out / "runner-000026.pt"
            duo = load_runner(path, "cpu")
            self.assert_same(duo.collector.state_dict(), load_policy(COLLECTOR, RUNNER, "cpu").actor.state_dict())
            with self.assertRaisesRegex(ValueError, "not a compatible runner checkpoint"):
                load_policy(path, RUNNER, "cpu")
            run("maze_chase_eval.py", "--episodes", "4", "--runner", str(path))
            result = json.loads((out / "eval.json").read_text())
            self.assertEqual(result["games_ended"], 4)
            self.assertEqual(result["modes"], dict(dodge_share=.6, switches_per_minute=0.,
                                                   collector=dict(points_per_minute=45., mean_speed=.5),
                                                   dodger=dict(points_per_minute=30., mean_speed=.5)))
            self.assertEqual([row["runner_return"] for row in result["games"]], [1., 4., 9., 16.])
            self.assertAlmostEqual(result["runner_return_se"], np.std([1, 4, 9, 16], ddof=1) / 2)


if __name__ == "__main__":
    unittest.main()
