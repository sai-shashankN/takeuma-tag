"""CPU tests of chaser rollouts against frozen runners."""
from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from brake_nav import RUNS
from maze_catch_train import ChaserTraining, main as catch_main, train
from maze_chase import CHASER, RUNNER, load_policy, make_net, save_policy
from maze_chase_train import Matchups, Pool, optimizer, update
from maze_dodge import DuoRunner, path_distance, widen_dodger, with_mode
from maze_dodge_train import main as dodge_main
from test_maze_duo import TestGame


class CatchGame(TestGame):
    def step(self, commands):
        rewards, done, info = super().step(commands)
        info["parts"][CHASER, :, 0] = -rewards[RUNNER]
        return info["parts"].sum(-1), done, info


def duo_runner():
    return DuoRunner(make_net(RUNNER).actor, widen_dodger(make_net(RUNNER)))


class CatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(17)
        self.game = CatchGame(4)
        self.net = make_net(CHASER)
        self.pool = Pool(duo_runner(), (), newest_share=1., permanent_share=0.)
        self.pool.add(make_net(RUNNER))
        self.matchups = Matchups(self.game, (self.pool, None), np.random.default_rng(0), seat=RUNNER,
                                 sampled_share=0.)
        self.matchups.reset(np.arange(self.game.n))

    def assert_same(self, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_band_advances_once_and_resets_only_restarted_games_across_rounds(self):
        training = ChaserTraining(self.game, self.net, self.matchups)
        self.game.ends[:] = torch.tensor([3, 1, 3, 3])
        self.game.distances.fill_(19.)
        step = self.game.step

        def move(commands):
            result = step(commands)
            self.game.distances.fill_(25.)
            return result

        self.game.step = move
        with patch("maze_dodge.path_distance", wraps=path_distance) as distances:
            training.collect(1)
            self.assertEqual(training.band.mode.tolist(), [True] * 4)
            self.assertEqual(distances.call_count, 1)
            training.collect(2)
            self.assertEqual(training.band.mode.tolist(), [True, False, True, True])
            self.assertEqual(distances.call_count, 3)

    def test_plain_and_two_part_opponents_steer_their_own_games(self):
        self.matchups.pick[1::2] = [self.pool.snapshots[0]] * 2
        self.game.distances[:] = torch.tensor([19., 19., 29., 29.])
        training = ChaserTraining(self.game, self.net, self.matchups)
        row, = training.collect(1)
        self.assert_same(row[6], -torch.arange(1, 5, dtype=torch.float32))
        commands = self.game.commands[0][RUNNER]
        self.assertTrue(commands.isfinite().all())
        with torch.no_grad():
            self.assert_same(commands[::2], self.pool.current.policy(
                self.game.runner_obs[::2], training.band.mode[::2]))
            self.assert_same(commands[1::2], self.pool.snapshots[0].policy.actor(self.game.runner_obs[1::2]))

    @torch.no_grad()
    def test_two_part_samples_only_when_sampled_and_in_dodge_mode(self):
        self.matchups.sampled[:] = [True, True, False, False]
        mode = torch.tensor([True, False, True, False])
        policy, obs = self.pool.current.policy, self.game.runner_obs
        expected = policy(obs, mode)
        torch.manual_seed(33)
        sample = policy.dodger.dist(with_mode(obs[:1], mode[:1])).sample()
        self.assertFalse(torch.equal(sample, expected[:1]))
        expected[:1] = sample
        torch.manual_seed(33)
        commands = torch.full_like(expected, torch.nan)
        self.matchups.actions(RUNNER, obs, commands, runner_mode=mode)
        self.assert_same(commands, expected)

    def test_critic_warmup_then_ppo_updates_only_the_chaser(self):
        self.matchups.pick[1::2] = [self.pool.snapshots[0]] * 2
        training = ChaserTraining(self.game, self.net, self.matchups)
        duo = self.pool.current.policy
        frozen = (duo.collector, duo.dodger, self.pool.snapshots[0].policy)
        before = [deepcopy(model.state_dict()) for model in frozen]
        actor = deepcopy(self.net.actor.state_dict())
        critic = deepcopy(self.net.critic.state_dict())
        log_std = self.net.log_std.detach().clone()
        opt = optimizer(self.net)

        warmup = update(self.net, opt, training.collect(2), train_actor=False)
        self.assertEqual(warmup["actor_samples"], 0)
        self.assertFalse(warmup["actor_updated"])
        self.assertTrue(warmup["critic_updated"])
        self.assert_same(actor, self.net.actor.state_dict())
        self.assert_same(log_std, self.net.log_std)
        self.assertTrue(any(not torch.equal(value, self.net.critic.state_dict()[key])
                            for key, value in critic.items()))

        ppo = update(self.net, opt, training.collect(2), train_actor=True)
        self.assertEqual(ppo["actor_samples"], 8)
        self.assertTrue(ppo["actor_updated"])
        self.assertTrue(any(not torch.equal(value, self.net.actor.state_dict()[key])
                            for key, value in actor.items()))
        for model, weights in zip(frozen, before):
            self.assert_same(model.state_dict(), weights)
            self.assertTrue(all(not p.requires_grad and p.grad is None for p in model.parameters()))

    def test_mismatched_distances_exit(self):
        other = duo_runner()
        other.off = 27.
        self.pool.add(other)
        with self.assertRaisesRegex(SystemExit, r"must share on/off distances.*27\.0.*28\.0"):
            ChaserTraining(self.game, self.net, self.matchups)

    def test_reward_options_in_both_clis(self):
        for module, main, required in (("maze_catch_train", catch_main, ["--runner", "duo.pt"]),
                                       ("maze_dodge_train", dodge_main, [])):
            with self.subTest(trainer=module), patch(f"{module}.train") as run:
                command = [module, *required]
                settings = ("runner_time_cost", "chaser_time_cost", "chaser_timeout")
                for options, expected in (([], (.03, 0., .5)),
                                          (["--runner-time-cost=.08", "--chaser-time-cost=.03", "--chaser-timeout=-.5"],
                                           (.08, .03, -.5))):
                    with patch("sys.argv", command + options):
                        main()
                    args, = run.call_args.args
                    self.assertEqual(tuple(getattr(args, setting) for setting in settings), expected)
                self.assertEqual(run.call_count, 2)
                run.reset_mock()
                for setting in settings:
                    flag = "--" + setting.replace("_", "-")
                    values = ("nan", "inf", "-inf") if setting == "chaser_timeout" else ("nan", "inf", "-inf", "-.1")
                    for value in values:
                        with (self.subTest(flag=flag, value=value), redirect_stderr(StringIO()) as err,
                              patch("sys.argv", [*command, f"{flag}={value}"]), self.assertRaises(SystemExit) as exit):
                            main()
                        self.assertEqual(exit.exception.code, 2)
                        self.assertIn(f"{flag} must be finite", err.getvalue())
                run.assert_not_called()

    def test_resume_from_start_then_latest_snapshot(self):
        with tempfile.TemporaryDirectory(dir=RUNS, prefix="catch-test-") as folder:
            folder = Path(folder)
            out = folder / "run"
            initial = folder / "chaser-init.pt"
            save_policy(self.net, CHASER, initial, 10, 1025)
            args = SimpleNamespace(name=out.name, resume=False, init=initial, seed=0, device="cpu",
                                   initial_std=.2, envs=4, checkpoint=None, points=10, close_starts=.5,
                                   pushes="off", sampled_share=0., iters=1, floor_until=100,
                                   floor_end=200, floor_std=.15, final_floor=-2., cycles=2,
                                   critic_warmup=1, reward_scale=1., runner=Path("duo.pt"), snapshot_interval=2,
                                   runner_time_cost=.08, chaser_time_cost=.03, chaser_timeout=-.5)
            names = {self.pool.current: "duo.pt", self.pool.snapshots[0]: "plain.pt"}
            with (patch("maze_catch_train.run_path", return_value=out),
                  patch("maze_catch_train.MazeChase", side_effect=CatchGame) as game,
                  patch("maze_catch_train.runner_pool", return_value=(self.pool, names))):
                train(args)
                start = load_policy(out / "chaser-start.pt", CHASER, "cpu")
                self.assert_same(start.actor.state_dict(), self.net.actor.state_dict())
                self.assert_same(start.critic.state_dict(), self.net.critic.state_dict())
                self.assertEqual(list(out.glob("chaser-0*.pt")), [])
                args.resume, args.iters = True, 2
                args.init = folder / "missing.pt"
                train(args)
                args.iters = args.snapshot_interval = 3
                train(args)
            rows = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
            self.assertEqual([row["round"] for row in rows], [1, 2, 3])
            self.assertEqual(game.call_count, 3)
            settings = dict(runner_time_cost=.08, chaser_time_cost=.03, chaser_timeout=-.5)
            for call, row in zip(game.call_args_list, rows):
                self.assertEqual(call.kwargs, dict(close_starts=.5, **settings))
                self.assertEqual({key: row[key] for key in settings}, settings)
            self.assertEqual([row["updates"]["chaser"]["actor_samples"] for row in rows], [0, 8, 8])
            self.assertTrue(all(row["updates"]["runner"] is None for row in rows))
            self.assertEqual(set(rows[-1]["pool_win_rates"]), set(names.values()))
            self.assertEqual(sorted(p.name for p in out.glob("*.pt")),
                             ["chaser-000002.pt", "chaser-000003.pt", "chaser-start.pt"])
            self.assertEqual(list(out.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
