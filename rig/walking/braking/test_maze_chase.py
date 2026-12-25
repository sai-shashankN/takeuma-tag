"""CPU tests for two-walker maze training and its game rules."""
from collections import deque
from itertools import combinations
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import maze_chase
import numpy as np
import torch

from brake_nav import DEFAULT_CHECKPOINT, RUNS
from maze_chase import (CAUGHT, CHASER, CHASER_DIM, CHASER_FELL, CHASER_MODEL, COMPLETED, MAZE, MODEL,
                        ONGOING, PARTS, RUNNER, RUNNER_DIM, RUNNER_FELL, TIMEOUT, ChaserGrid, GameStats, MazeChase,
                        first_event, make_net, newest_stage1, rider_delta, reward_parts, widen_runner)
from maze_grid import MazeGrid
from maze_nav import OBS_DIM, load_nav
from maze_chase_train import DaggerLabels, Matchups, Opponent, Pool, pfsp_weights, rollout, terminal_advantages


class BuildTest(unittest.TestCase):
    def test_door_model(self):
        default = MODEL.read_bytes()
        meta = (MAZE / "maze.json").read_bytes()
        RUNS.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=RUNS) as scratch:
            model = Path(scratch) / "variant.xml"
            subprocess.run([sys.executable, str(MAZE / "build_maze.py"), "--chaser", "--out", str(model)],
                           check=True, capture_output=True)
            expected, n = re.subn(rb'(<geom name="maze_door_[^\n]+)contype="1" conaffinity="14"',
                                  rb'\g<1>contype="0" conaffinity="0"', default)
            self.assertEqual(n, 2)
            self.assertEqual(model.read_bytes(), expected)
            self.assertEqual(CHASER_MODEL.read_bytes(), expected)
        self.assertEqual(MODEL.read_bytes(), default)
        self.assertEqual((MAZE / "maze.json").read_bytes(), meta)


class GameRulesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = MazeGrid()
        cls.chaser = ChaserGrid(cls.grid)

    def test_graph_routes_through_the_door(self):
        runner, chaser = self.grid, self.chaser
        corridor, door, box = (11, 13), (12, 13), (13, 13)
        self.assertIn(corridor, runner.node)
        self.assertNotIn(door, runner.node)
        self.assertNotIn(box, runner.node)
        a, b, c = (chaser.node[cell] for cell in (corridor, door, box))
        self.assertIn((b, 3), chaser.edges[a])
        self.assertIn((c, 3), chaser.edges[b])
        self.assertEqual(chaser.distance[a, c], 4.)
        for origin in range(len(chaser.cells)):
            distances = np.full(len(chaser.cells), np.inf)
            directions = np.full(len(chaser.cells), 4)
            distances[origin] = 0
            queue = deque([origin])
            while queue:
                index = queue.popleft()
                for dest, direction in chaser.edges[index]:
                    if np.isinf(distances[dest]):
                        distances[dest] = distances[index] + chaser.cell
                        directions[dest] = direction if index == origin else directions[index]
                        queue.append(dest)
            np.testing.assert_array_equal(chaser.distance[origin], distances)
            np.testing.assert_array_equal(chaser.first[origin], directions)

    def test_tunnel_vector(self):
        source = torch.tensor([[-26.875, 2.], [-26.875, 4.], [-26.875, 2.]])
        target = torch.tensor([[26.875, 2.], [26.875, 4.], [26.875, 4.]])
        torch.testing.assert_close(rider_delta(self.grid, source, target),
                                   torch.tensor([[-.25, 0.], [53.75, 0.], [53.75, 2.]]))

    def test_trace_order_including_the_seam(self):
        runner = torch.zeros((4, 7, 5))
        chaser = torch.zeros_like(runner)
        chaser[..., 0] = 2.
        chaser[2:, 0, 0] = .5
        runner[1:, 1, :2] = torch.tensor([-26.875, 2.])
        chaser[1:, 1, :2] = torch.tensor([26.875, 2.])
        runner[1:, 2, :2] = torch.tensor([-26.875, 4.])
        chaser[1:, 2, :2] = torch.tensor([26.875, 4.])
        runner[1, 3, 4] = 1
        chaser[2:, 3, 0] = .25
        chaser[1, 4, 4] = 2
        chaser[2:, 5, 0] = .1
        runner[1, 6, :2] = float("nan")
        completion = torch.tensor([2, 4, 4, 4, 2, 1, 4])
        outcomes, ticks = first_event(self.grid, runner, chaser, completion)
        self.assertEqual(outcomes.tolist(), [CAUGHT, CAUGHT, ONGOING, RUNNER_FELL, CHASER_FELL, COMPLETED, RUNNER_FELL])
        self.assertEqual(ticks.tolist(), [2, 1, 3, 1, 1, 1, 1])

    def test_all_event_ties(self):
        order = (CAUGHT, RUNNER_FELL, CHASER_FELL, COMPLETED)
        pairs = list(combinations(order, 2))
        runner = torch.zeros((3, len(pairs), 5))
        chaser = runner.clone()
        chaser[..., 0] = 2.
        completion = torch.full((len(pairs),), len(runner))
        for i, pair in enumerate(pairs):
            if CAUGHT in pair:
                chaser[1, i, 0] = .4
            if RUNNER_FELL in pair:
                runner[1, i, 4] = 1
            if CHASER_FELL in pair:
                chaser[1, i, 4] = 1
            if COMPLETED in pair:
                completion[i] = 1
        outcomes, ticks = first_event(self.grid, runner, chaser, completion)
        self.assertEqual(outcomes.tolist(), [pair[0] for pair in pairs])
        self.assertEqual(ticks.tolist(), [1] * len(pairs))

    def test_payoffs(self):
        points = torch.tensor([0, 1, 0, 0, 0])
        left = torch.tensor([1, 0, 4, 3, 1])
        outcomes = torch.tensor([CAUGHT, COMPLETED, RUNNER_FELL, CHASER_FELL, TIMEOUT])
        before = torch.full((2, 5), -5.)
        after = torch.full((2, 5), -4.)
        flags = torch.zeros((2, 5), dtype=torch.bool)
        flags[CHASER, 4] = True
        motion = torch.tensor([1., -.5]).expand(2, 5, 2)
        parts = reward_parts(points, left, outcomes, before, after, flags, flags, motion, 10)
        self.assertEqual(parts.shape, (2, 5, len(PARTS)))
        core = parts[:, :, 4:-1].sum(-1)
        torch.testing.assert_close(core, torch.tensor([[-25., 5., -25., 8., -12.5],
                                                      [25., -5., 25., -8., 12.5]]))
        # F = 20 + 12 + 20 = 52, so each fall safety charge is 13.
        torch.testing.assert_close(parts.sum(-1), torch.tensor([
            [-24.9994, 5.97, -37.9994, 8.0006, -12.4994],
            [25.0306, -5.9694, 25.0306, -20.9694, 12.3]]))
        self.assertEqual(parts[CHASER, 4, PARTS.index("shaping")].item(), 0.)
        self.assertLess(9 + parts[RUNNER, 0].sum().item(), 0.)

    def test_timeout_is_terminal_in_gae(self):
        rewards = torch.tensor([[-12.5], [99.]])
        values = torch.tensor([[2.], [3.]])
        successor = torch.tensor([[80.], [100.]])
        dones = torch.ones_like(values, dtype=torch.bool)
        torch.testing.assert_close(terminal_advantages(rewards, values, successor, dones),
                                   torch.tensor([[-14.5], [96.]]))


class PolicyTest(unittest.TestCase):
    def test_runner_widening_exact(self):
        stage1 = load_nav(newest_stage1(), "cpu")
        runner = widen_runner(stage1)
        obs = torch.randn(257, RUNNER_DIM)
        with torch.no_grad():
            torch.testing.assert_close(runner.actor(obs), stage1.actor(obs[:, :OBS_DIM].contiguous()), rtol=0, atol=0)
            torch.testing.assert_close(runner.critic(obs), stage1.critic(obs[:, :OBS_DIM].contiguous()), rtol=0, atol=0)
            torch.testing.assert_close(runner.log_std, stage1.log_std, rtol=0, atol=0)

    def test_pfsp_history_and_weights(self):
        np.testing.assert_allclose(pfsp_weights([0., .5, 1.]), [1.05, .30, .05])
        opponent = Opponent("guide")
        self.assertEqual(opponent.win_rate, .5)
        opponent.results.extend([1] * 50 + [0] * 150 + [1] * 50)
        self.assertEqual(len(opponent.results), 200)
        self.assertEqual(opponent.win_rate, .25)
        pool = Pool(make_net(CHASER), ("guide",))
        pool.snapshots.extend(Opponent(i) for i in range(35))
        self.assertEqual(pool.metrics()["size"], 34)
        self.assertEqual(pool.snapshots[0].policy, 3)
        picks = pool.sample(np.random.default_rng(5), 10_000)
        current = sum(p is pool.current for p in picks)
        permanent = sum(p is pool.permanent[0] for p in picks)
        self.assertTrue(3300 < current < 3700)
        self.assertTrue(1300 < permanent < 1700)


class TrainingContinuityTest(unittest.TestCase):
    def test_dagger_filters_falls_across_round_boundaries(self):
        buffer = DaggerLabels()
        rows = torch.arange(24).reshape(12, 2, 1)
        scrapes = torch.zeros((12, 2), dtype=torch.bool)
        scrapes[4, 1] = True
        falls = torch.zeros_like(scrapes)
        falls[7] = True
        steps = torch.arange(12)[:, None].repeat(1, 2)
        steps[6:8, 1] = torch.arange(2)
        steps[8:] = torch.arange(4)[:, None]
        kept, dropped = buffer.add(rows[:6], scrapes[:6], falls[:6], steps[:6])
        self.assertEqual(kept.flatten().tolist(), [0, 1])
        self.assertEqual((dropped, buffer.pending_rows), (0, 10))
        kept, dropped = buffer.add(rows[6:], scrapes[6:], falls[6:], steps[6:], final_steps=torch.tensor([4, 4]))
        self.assertEqual(kept.flatten().tolist(), [2, 3, 5, 7, 11])
        self.assertEqual((dropped, buffer.pending_rows), (17, 0))

    def test_refresh_and_rollout_preserve_live_games_and_fixed_seats(self):
        game = SimpleNamespace(n=4, k=3, device="cpu", t=torch.tensor([5, 6, 7, 8]),
                               live=torch.ones((4, 3), dtype=torch.bool))
        nets = (make_net(RUNNER), make_net(CHASER))
        pools = (Pool(nets[RUNNER], ("scripted",)), Pool(nets[CHASER], ("guide",)))
        rng = Mock(wraps=np.random.default_rng(42))
        rng.random.side_effect = lambda size: np.zeros(size)
        matchups = Matchups(game, pools, rng)
        matchups.reset(np.arange(game.n))
        matchups.sampled.fill(False)
        state = (game.t.clone(), game.live.clone())
        current = pools[RUNNER].current
        frozen = current.policy
        frozen_bias = frozen.actor[-1].bias.detach().clone()
        current.results.append(1)
        with torch.no_grad():
            for net in nets:
                net.actor[-1].bias.add_(1)

        game.obs = lambda: (torch.zeros((4, RUNNER_DIM)), torch.zeros((4, CHASER_DIM)))
        terminal = torch.tensor([False, False, False, False])

        def step(actions):
            game.t += 1
            collected = torch.tensor([int(game.live[0, 0]), 0, 0, 0])
            game.live[0, 0] = False
            outcome = torch.where(terminal, TIMEOUT, ONGOING)
            info = dict(outcome=outcome, collected=collected, duration=torch.full((4,), .8),
                        wrap_counts=torch.zeros(2, 4), parts=torch.zeros(2, 4, len(PARTS)),
                        measured=torch.zeros(2, 4, 2), scrape=torch.zeros(2, 4, dtype=torch.bool))
            return torch.zeros((2, 4)), terminal.clone(), info

        def reset(mask):
            game.t[mask] = 0
            game.live[mask] = True

        game.step, game.reset = step, Mock(side_effect=reset)
        stats = GameStats(game)
        torch.testing.assert_close(frozen.actor[-1].bias, frozen_bias)
        first = rollout(game, nets, stats, 1, matchups)
        torch.testing.assert_close(game.t, state[0] + 1)
        self.assertEqual(game.live.sum(-1).tolist(), [2, 3, 3, 3])
        game.reset.assert_not_called()
        state = (game.t.clone(), game.live.clone())
        picks, modes = matchups.pick.copy(), matchups.sampled.copy()
        pools[RUNNER].refresh(nets[RUNNER])
        self.assertIs(current.policy, frozen)
        torch.testing.assert_close(current.policy.actor[-1].bias, frozen_bias + 1)
        self.assertFalse(any(p.requires_grad for p in frozen.parameters()))
        self.assertEqual((current.version, list(current.results)), (1, []))
        torch.testing.assert_close(game.t, state[0])
        torch.testing.assert_close(game.live, state[1])
        self.assertEqual(matchups.pick, picks)
        np.testing.assert_array_equal(matchups.sampled, modes)

        terminal[0] = terminal[2] = True
        stats.clear_round()
        second = rollout(game, nets, stats, 1, matchups)
        row = stats.row()
        self.assertEqual(row["outcome_counts"]["timeout"], 2)
        self.assertEqual(row["points_collected"], 1)
        self.assertAlmostEqual(row["time_s"], 3.2, places=6)
        torch.testing.assert_close(game.t, torch.tensor([0, 8, 0, 10]))
        self.assertTrue(game.live.all())
        torch.testing.assert_close(game.reset.call_args.args[0], terminal)
        for side, expected in ((RUNNER, [False, False, True, True]), (CHASER, [True, True, False, False])):
            self.assertEqual(first[side][0][-2].tolist(), expected)
            self.assertEqual(second[side][0][-2].tolist(), expected)
        torch.testing.assert_close(second[RUNNER][0][1][:2], first[RUNNER][0][1][:2] + 1.)
        self.assertEqual(list(current.results), [])
        self.assertEqual(list(pools[CHASER].current.results), [0])
        self.assertEqual(matchups.versions.tolist(), [1, 0, 0, 0])
        matchups.finish(np.array([0]), [CAUGHT])
        self.assertEqual(list(current.results), [1])


class WalkerTest(unittest.TestCase):
    def test_starts_observations_and_intercept(self):
        game = MazeChase(4, "cpu", DEFAULT_CHECKPOINT, 41, 10)
        g, cg = game.grid, game.chaser_grid
        runner_obs, chaser_obs = game.obs()
        self.assertEqual(runner_obs.shape, (4, RUNNER_DIM))
        self.assertEqual(chaser_obs.shape, (4, CHASER_DIM))
        self.assertTrue(runner_obs.isfinite().all() and chaser_obs.isfinite().all())
        rn, cn, *_ = game.targets(game.runner.world.pose()[:, :2], game.chaser.world.pose()[:, :2])
        self.assertTrue(np.isin(cn.cpu(), cg.box).all())
        self.assertTrue((cg.distance[rn.cpu()][:, cg.door].min(1) >= 30.).all())
        self.assertTrue((game.live.sum(-1) == 10).all())
        self.assertFalse((g.point_by_node[rn, None] == game.live.nonzero()[:, 1].reshape(4, 10)).any())

        # A straight run east along row 5 toward a live point eight cells away.
        cell, point = g.node[5, 2], g.node[5, 10]
        goal = np.flatnonzero(g.point_nodes == point)[0]
        game.live.fill_(False)
        game.live[:, goal] = True
        xy = g.centres_t[cell].expand(4, -1)
        opponents = cg.centres_t[cg.tensor([cg.box[0], cg.node[5, 5], cg.node[5, 6], cg.box[-1]], torch.long)]
        runner, chaser, target, *_ = game.targets(xy, opponents)
        self.assertEqual(target.tolist(), [g.node[5, 6], cell, g.node[5, 6], g.node[5, 6]])
        self.assertEqual(cg.bfs[chaser[1], runner[1]].item(), 6.)

    def test_resume_continues_from_newest_pair(self):
        with tempfile.TemporaryDirectory(dir=RUNS, prefix="chase-test-") as folder:
            out = Path(folder)
            nets = [maze_chase.make_net(side) for side in range(2)]
            for side, name in enumerate(maze_chase.SIDES):
                for suffix in ("phase-b", "000025", "000050"):
                    maze_chase.save_policy(nets[side], side, out / f"{name}-{suffix}.pt", 10, 0)
            maze_chase.save_policy(nets[0], 0, out / "runner-000075.pt", 10, 0)  # No chaser to go with it.
            old = [dict(phase=phase, phase_round=n) for phase, n in (("A", 1), ("B", 99), ("C", 50), ("C", 51))]
            (out / "log.jsonl").write_text("\n".join(map(json.dumps, old)) + '\n{"phase": "C", "pha')
            cmd = [sys.executable, str(Path(__file__).with_name("maze_chase_train.py")), "--device", "cpu", "--envs",
                   "4", "--cycles", "1", "--iters", "52", "--resume", "--name", out.name]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            rows = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
            self.assertEqual([(r["phase"], r["phase_round"]) for r in rows],
                             [("A", 1), ("B", 99), ("C", 50), ("C", 51), ("C", 52)])
            self.assertEqual([r["round"] for r in rows[3:]], [4, 5])
            self.assertEqual(rows[-1]["pfsp"]["runner"]["snapshots"], 2)
            self.assertTrue((out / "log-before-resume-50.jsonl").exists())

    def test_two_round_cpu_smoke(self):
        with tempfile.TemporaryDirectory(dir=RUNS, prefix="chase-test-") as out:
            cmd = [sys.executable, str(Path(__file__).with_name("maze_chase_train.py")), "--device", "cpu",
                   "--envs", "4", "--cycles", "1", "--dagger-cycles", "4", "--phase-a-rounds", "2",
                   "--phase-b-rounds", "1", "--critic-warmup", "0", "--iters", "3", "--refresh", "2", "--name", Path(out).name]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            rows = [json.loads(line) for line in (Path(out) / "log.jsonl").read_text().splitlines()]
            self.assertEqual([row["phase"] for row in rows], list("AABCCC"))
            self.assertEqual([row["block_side"] for row in rows], ["chaser"] * 3 + ["both"] * 3)
            self.assertEqual([row["max_episode_cycles"] for row in rows], [4, 8, 9, 1, 2, 3])
            self.assertEqual([row["rows_pending"] for row in rows[:2]], [16, 0])
            self.assertFalse(rows[2]["updates"]["runner"]["actor_updated"])
            self.assertTrue(rows[2]["updates"]["runner"]["critic_updated"])
            for side in ("runner", "chaser"):
                self.assertEqual([row["pfsp"][side]["current_version"] for row in rows[3:]], [0, 0, 1])
                for row in rows[3:]:
                    self.assertTrue(row["updates"][side]["actor_updated"])
                    self.assertEqual(row["updates"][side]["actor_samples"], 2)
            fields = {"phase", "block_side", "K", "games_ended", "outcome_shares", "points_per_game",
                      "points_before_catch", "mean_catch_time", "mean_speed", "scrape_share", "teleports_per_game",
                      "return_parts", "updates", "pfsp"}
            for row in rows:
                self.assertLessEqual(fields, row.keys())
                self.assertEqual(row["K"], 10)
                self.assertEqual(set(row["outcome_shares"]), {"caught", "completed", "runner_fell", "chaser_fell",
                                                               "timeout"})
                self.assertEqual(set(row["return_parts"]["runner"]), {*PARTS, "total"})
            print("Smoke timings (s):", [round(row["seconds"], 3) for row in rows], flush=True)


if __name__ == "__main__":
    unittest.main()
