"""CPU tests for the runner dodge stage and evaluator measurements."""
from copy import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from brake_nav import CYCLE_S, DEFAULT_CHECKPOINT, RUNS, TURN_LIMIT, command_from
from maze_chase import (CAUGHT, CHASER, CHASER_FELL, COMPLETED, ONGOING, PARTS, RUNNER, RUNNER_FELL,
                        TIMEOUT, MazeChase, load_policy, reward_parts)
from maze_chase_train import Matchups, freeze, optimizer, update
from maze_dodge import Dodger, dodge_metrics, threat
from maze_dodge_train import RunnerTraining, chaser_pool, runner_labels, schedules
from maze_grid import TUNNEL_ROW

PREVIOUS = RUNS / "maze-chase1"
INITIAL = PREVIOUS / "runner-001025.pt"


class DodgeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.game = MazeChase(8, "cpu", DEFAULT_CHECKPOINT, 73, 10, close_starts=.5)

    def test_reference_measurements(self):
        grid = self.game.chaser_grid
        with np.load(RUNS / "maze-chase1-1000--catches" / "games1000.npz") as data:
            values = dodge_metrics(*(data[key] for key in ("pose", "measured", "cmd", "active")),
                                   centres=grid.centres, distance=grid.distance, edges=grid.edges)
        self.assertEqual((values["front_encounters"], values["turned"]), (438, 36))
        self.assertEqual(values["turned_share"], 36 / 438)
        self.assertEqual(round(values["runner_straight_speed"], 2), .85)
        self.assertEqual(round(values["chaser_straight_speed"], 2), 1.15)
        print(values, flush=True)

    def test_dodger_and_threat_labels(self):
        g, cg = self.game.grid, self.game.chaser_grid
        runner = g.centres_t[g.node[5, 7]].tolist()
        near = cg.centres_t[cg.node[5, 13]].tolist()
        far = cg.centres_t[cg.box[0]].tolist()
        self.assertEqual(cg.distance[cg.node[5, 13], g.node[5, 7]], 12.)
        self.assertEqual(g.edges[g.node[5, 7]], [(g.node[5, 8], 0), (g.node[5, 6], 2)])
        live = torch.zeros((2, g.point_count), dtype=torch.bool)
        live[:, g.point_by_node[g.node[5, 10]]] = True
        live[:, g.point_by_node[g.node[5, 2]]] = True
        riders = [SimpleNamespace(world=SimpleNamespace(pose=Mock(return_value=torch.tensor(poses))))
                  for poses in (([*runner, 0.], [*runner, 0.]), ([*near, 0.], [*far, 0.]))]
        game = SimpleNamespace(grid=g, chaser_grid=cg, live=live, riders=riders)
        dodger = Dodger(game)
        raw = dodger(game)
        cmd, _ = command_from(raw, torch.zeros_like(raw), 0.)
        self.assertAlmostEqual(abs(cmd[0, 1].item()), .999 * TURN_LIMIT, places=6)
        torch.testing.assert_close(cmd[1], torch.tensor([1., 0.]), atol=1e-6, rtol=0)
        nearby = threat(game)
        self.assertEqual(nearby.tolist(), [True, False])
        frozen = SimpleNamespace(actor=Mock(return_value=torch.tensor([[9., 9.], [.25, -4.]])))
        labels = runner_labels(game, None, frozen, dodger, nearby)
        torch.testing.assert_close(labels[0], raw[0].clamp(-2.5, 2.5), atol=0, rtol=0)
        torch.testing.assert_close(labels[1], torch.tensor([.25, -2.5]), atol=0, rtol=0)

    def reset_fixture(self, n, seed, close_share):
        game = copy(self.game)
        game.n, game.rng, game.close_starts = n, np.random.default_rng(seed), close_share
        game.t = torch.ones(n, dtype=torch.long)
        game.limit = torch.zeros_like(game.t)
        game.started_close = torch.zeros(n, dtype=torch.bool)
        game.live = torch.zeros((n, game.grid.point_count), dtype=torch.bool)
        game.runner, game.chaser = SimpleNamespace(reset=Mock()), SimpleNamespace(reset=Mock())
        return game

    def test_close_starts(self):
        game = self.reset_fixture(1024, 45, .5)
        mask = torch.ones(game.n, dtype=torch.bool)
        game.reset(mask)
        g, cg = game.grid, game.chaser_grid
        runner, chaser = (r.reset.call_args.args[1].numpy() for r in (game.runner, game.chaser))
        rn, cn = (np.array([grid.node[tuple(cell)] for cell in grid.rc(starts[:, :2])])
                  for grid, starts in ((g, runner), (cg, chaser)))
        close = game.started_close.numpy()
        self.assertTrue(np.isin(rn, game.allowed).all())
        point = g.point_by_node[rn].numpy()
        self.assertFalse(game.live[np.arange(game.n), np.minimum(point, g.point_count - 1)][
            point < g.point_count].any())
        self.assertTrue(np.isin(cn[~close], cg.box).all())
        self.assertTrue((cn[close] < len(g.cells)).all())
        self.assertTrue((np.array(g.cells)[cn[close], 0] != TUNNEL_ROW).all())
        path = cg.distance[cn[close], rn[close]]
        self.assertTrue(((path >= 10.) & (path <= 18.)).all())
        np.testing.assert_allclose(chaser[close, 2], cg.first[cn[close], rn[close]] * np.pi / 2)
        yaw = runner[close, 2]
        self.assertTrue(np.isclose(yaw[:, None], g.headings[rn[close]]).any(1).all())
        facing = np.isclose(yaw, g.first[rn[close], cn[close]] * np.pi / 2)
        self.assertAlmostEqual(close.mean(), .5, delta=.06)
        self.assertAlmostEqual(facing.mean(), .5, delta=.06)
        print(f"Close starts: {close.sum()}/{game.n}, facing: {facing.sum()}/{len(facing)}, "
              f"path distance: {path.min():g}–{path.max():g} m", flush=True)

    def test_default_reset_matches_previous_draws(self):
        seed = 44
        game = self.reset_fixture(8, seed, 0.)
        g, cg = game.grid, game.chaser_grid
        rng = np.random.default_rng(seed)
        for mask in (torch.ones_like(game.t, dtype=torch.bool), game.t.new_tensor([1, 0] * 4).bool()):
            count = int(mask.sum())
            xy, yaw, live, limit = g.episodes(rng, count, game.k, CYCLE_S)
            for i, points in enumerate(live):
                remaining = np.flatnonzero(points)
                allowed = game.allowed[~np.isin(game.allowed, g.point_nodes[remaining])]
                here = rng.choice(allowed)
                xy[i], yaw[i] = g.centres[here], g.headings[here, rng.integers(g.degree[here])]
                length = 0.
                while len(remaining):
                    nearest = g.point_distance[here, remaining].argmin()
                    length += g.point_distance[here, remaining[nearest]]
                    here = g.point_nodes[remaining[nearest]]
                    remaining = np.delete(remaining, nearest)
                limit[i] = np.ceil(1.5 * float(length) / (.6 * CYCLE_S)) + 10
            box = rng.choice(cg.box, size=count)
            heading = cg.headings[box, rng.integers(cg.degree[box])]
            game.reset(mask)
            for rider, starts in ((game.runner, np.column_stack((xy, yaw))),
                                  (game.chaser, np.column_stack((cg.centres[box], heading)))):
                actual = rider.reset.call_args.args[1]
                torch.testing.assert_close(actual, g.tensor(starts), atol=0, rtol=0)
            np.testing.assert_array_equal(game.live[mask].numpy(), live)
            np.testing.assert_array_equal(game.limit[mask].numpy(), limit)
            self.assertEqual(game.rng.bit_generator.state, rng.bit_generator.state)
            self.assertFalse(game.started_close.any())

    def test_runner_fall_extra(self):
        terms = (torch.tensor([1, 0]), torch.tensor([9, 10]), torch.tensor([RUNNER_FELL, CHASER_FELL]),
                 torch.tensor([[-10., -20.], [-20., -10.]]), torch.tensor([[-9., -18.], [-18., -9.]]),
                 torch.zeros((2, 2), dtype=torch.bool), torch.ones((2, 2), dtype=torch.bool),
                 torch.ones((2, 2, 2)), 10)
        normal = reward_parts(*terms)
        adjusted = reward_parts(*terms, runner_fall_extra=0.)
        torch.testing.assert_close(adjusted[CHASER], normal[CHASER], atol=0, rtol=0)
        torch.testing.assert_close(adjusted[RUNNER, :, :-1], normal[RUNNER, :, :-1], atol=0, rtol=0)
        self.assertEqual(normal[RUNNER, 0, -1].item(), -18.)
        self.assertEqual(adjusted[RUNNER, 0, -1].item(), 0.)
        self.assertEqual(adjusted[RUNNER, 0, PARTS.index("runner_fell")].item(), -25.)
        self.assertEqual(adjusted[RUNNER, 0].sum().item(), (adjusted[RUNNER, 0, :4].sum() - 25.).item())

    def test_runner_wall_cost(self):
        scrapes = torch.tensor([[True, False, True], [False, True, True]])
        terms = (torch.tensor([1, 0, 0]), torch.tensor([9, 10, 10]),
                 torch.tensor([RUNNER_FELL, CHASER_FELL, 0]),
                 torch.full((2, 3), -10.), torch.full((2, 3), -9.),
                 torch.zeros_like(scrapes), scrapes, torch.ones((2, 3, 2)), 10)
        normal = reward_parts(*terms)
        wall = PARTS.index("scrape")
        self.assertTrue(torch.equal(normal[..., wall].contiguous().view(torch.int32),
                                    (-.2 * scrapes).view(torch.int32)))
        self.assertTrue(torch.equal(normal.view(torch.int32),
                                    reward_parts(*terms, runner_wall_cost=.2).view(torch.int32)))

        adjusted = reward_parts(*terms, runner_wall_cost=1.5)
        delta = torch.zeros_like(normal)
        delta[RUNNER, :, wall] = -1.3 * scrapes[RUNNER]
        torch.testing.assert_close(adjusted - normal, delta, atol=0, rtol=0)

    def test_time_costs_and_chaser_timeout(self):
        outcome = torch.tensor([ONGOING, CAUGHT, COMPLETED, RUNNER_FELL, CHASER_FELL, TIMEOUT])
        collected = torch.tensor([0, 0, 1, 0, 0, 0])
        remaining = torch.tensor([10, 10, 0, 10, 9, 10])
        phi = torch.zeros((2, len(outcome)))
        scrapes = torch.tensor([[True, False, True, False, True, False],
                                [False, True, False, True, False, True]])
        terms = (collected, remaining, outcome, phi, phi, torch.zeros_like(scrapes),
                 scrapes, torch.ones((2, len(outcome), 2)), 10)
        points = collected.float()
        legacy_core = torch.stack((-25. * (outcome == CAUGHT), 5. * (outcome == COMPLETED),
                                   -25. * (outcome == RUNNER_FELL), 14. * (outcome == CHASER_FELL),
                                   -12.5 * (outcome == TIMEOUT)), -1)
        legacy_time = torch.stack((torch.full_like(points, -.03), torch.zeros_like(points)))
        legacy_individual = torch.stack((torch.stack((points, -points)), phi, legacy_time, -.2 * scrapes), -1)
        safety = -18. * torch.stack((outcome == RUNNER_FELL, outcome == CHASER_FELL))
        expected = torch.cat((legacy_individual, torch.stack((legacy_core, -legacy_core)), safety[..., None]), -1)
        default = reward_parts(*terms)
        explicit = reward_parts(*terms, runner_time_cost=.03, chaser_time_cost=0., chaser_timeout=.5)
        for actual in (default, explicit):
            self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))
            self.assertTrue(torch.equal(actual.sum(-1).view(torch.int32), expected.sum(-1).view(torch.int32)))

        adjusted = reward_parts(*terms, runner_time_cost=.08, chaser_time_cost=.03, chaser_timeout=-.5)
        time, timeout = PARTS.index("time"), PARTS.index("timeout")
        expected[RUNNER, :, time] = -.08
        expected[CHASER, :, time] = -.03
        expected[CHASER, outcome == TIMEOUT, timeout] = -12.5
        self.assertTrue(torch.equal(adjusted.view(torch.int32), expected.view(torch.int32)))

    def test_schedules(self):
        rounds = (1, 15, 30, 55, 75, 200, 300, 400)
        weights, floors = zip(*(schedules(i) for i in rounds))
        np.testing.assert_allclose(weights, (1., 1., .7, .2, 0., 0., 0., 0.))
        np.testing.assert_allclose(floors, [math.log(.2)] * 6 + [(math.log(.2) - 2.) / 2, -2.])

    def test_two_updates_leave_opponents_frozen(self):
        game = self.game
        game.reset(torch.ones_like(game.t, dtype=torch.bool))
        pool = chaser_pool(SimpleNamespace(chasers=PREVIOUS, device="cpu", history_interval=100,
                                           newest_share=.35, permanent_share=.15))
        policies = [opponent.policy for opponent in (pool.current, *pool.snapshots)]
        states = [{key: value.clone() for key, value in net.state_dict().items()} for net in policies]
        matchups = Matchups(game, (None, pool), np.random.default_rng(3), seat=CHASER)
        matchups.reset(np.arange(game.n))
        self.assertTrue((matchups.seat == CHASER).all())
        matchups.pick[:] = [*pool.permanent, *[pool.snapshots[0]] * 3, *[pool.current] * (game.n - 5)]
        matchups.sampled[:] = False
        chaser_obs = game.obs()[CHASER]
        raw = torch.full((game.n, 2), torch.nan)
        self.assertFalse(matchups.actions(CHASER, chaser_obs, raw).any())
        expected = torch.cat((game.guide()[:1], game.guide(pursuit=True)[1:2],
                              pool.snapshots[0].policy.actor(chaser_obs[2:5]), pool.current.policy.actor(chaser_obs[5:])))
        torch.testing.assert_close(raw, expected)
        net = load_policy(INITIAL, RUNNER, "cpu")
        initial = freeze(net)
        opt = optimizer(net)
        training = RunnerTraining(game, net, initial, Dodger(game), matchups, 20.)
        for train_actor in (False, True):
            rows = training.collect(1)
            result = update(net, opt, rows, train_actor=train_actor, beta=1., log_std_floor=math.log(.2))
            self.assertEqual(result["actor_samples"], 8 if train_actor else 0)
        self.assertTrue(any(not torch.equal(p, q) for p, q in zip(net.actor.parameters(), initial.actor.parameters())))
        for policy, state in zip(policies, states):
            self.assertTrue(all(not p.requires_grad and p.grad is None for p in policy.parameters()))
            for key, current in policy.state_dict().items():
                torch.testing.assert_close(current, state[key], atol=0, rtol=0)
        print(f"Frozen opponent policies checked after two updates: {len(policies)}", flush=True)

    def test_cli_smoke_and_resume(self):
        with tempfile.TemporaryDirectory(dir=RUNS, prefix="dodge-smoke-test-") as folder:
            out = Path(folder)
            cmd = [sys.executable, str(Path(__file__).with_name("maze_dodge_train.py")), "--device", "cpu", "--envs", "4",
                   "--cycles", "1", "--phase-a-rounds", "1", "--dagger-cycles", "1", "--snapshot-interval", "1",
                   "--critic-warmup", "1", "--name", out.name, "--runner-time-cost", ".08",
                   "--chaser-time-cost", ".03", "--chaser-timeout", "-.5"]

            def run(*args):
                proc = subprocess.run([*cmd, *args], capture_output=True, text=True, timeout=45)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                return [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]

            rows = run("--iters", "2")
            self.assertEqual([(r["phase"], r["phase_round"]) for r in rows], [("A", 1), ("B", 1), ("B", 2)])
            self.assertEqual([r["runner_wall_cost"] for r in rows], [.2, .2, .2])
            phase_a = load_policy(out / "runner-phase-a.pt", RUNNER, "cpu")
            init = load_policy(INITIAL, RUNNER, "cpu")
            for learned, original in zip(phase_a.critic.parameters(), init.critic.parameters()):
                torch.testing.assert_close(learned, original, atol=0, rtol=0)
            torch.testing.assert_close(phase_a.log_std, torch.full((2,), math.log(.3)))
            self.assertFalse(rows[1]["updates"]["runner"]["actor_updated"])
            self.assertTrue(rows[2]["updates"]["runner"]["actor_updated"])
            self.assertTrue(all(row["updates"]["chaser"] is None for row in rows))
            self.assertTrue(all(0. <= row["threat_share"] <= 1. for row in rows))
            resumed = run("--resume", "--iters", "3")
            self.assertEqual(resumed[:3], rows)
            self.assertEqual(resumed[-1]["phase_round"], 3)
            for row in resumed:
                self.assertEqual((row["runner_time_cost"], row["chaser_time_cost"], row["chaser_timeout"]),
                                 (.08, .03, -.5))
                self.assertAlmostEqual(row["reward_parts_per_cycle"]["runner"]["time"], -.08)
                self.assertAlmostEqual(row["reward_parts_per_cycle"]["chaser"]["time"], -.03)
            self.assertTrue((out / "log-before-resume-2.jsonl").exists())
            self.assertTrue((out / "runner-000003.pt").exists())
            print(f"CLI rows before resume: {len(rows)}, after resume: {len(resumed)}", flush=True)


if __name__ == "__main__":
    unittest.main()
