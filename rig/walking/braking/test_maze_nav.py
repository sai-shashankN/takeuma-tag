"""CPU checks for the maze graph, rewards, and frozen-walker tunnel."""
import math
import unittest

import numpy as np
import torch

from brake_nav import DEFAULT_CHECKPOINT, advantages, wp
from maze_grid import MazeGrid
from maze_nav import GAMMA, OBS_DIM, MazeGame, bc_weight, bootstrap, keep_dagger_labels, reward_parts


class GridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = MazeGrid()

    def test_bfs(self):
        g = self.grid
        west, east = (g.node[14, c] for c in (0, 27))
        self.assertIn((east, 2), g.edges[west])
        self.assertIn((west, 0), g.edges[east])
        np.testing.assert_array_equal(g.distance, g.distance.T)
        np.testing.assert_array_equal(g.distance.diagonal(), 0.)
        # Col 2 -> 1 -> 0 -> 27 -> 26 -> 25 is five edges at two metres.
        a, b = g.node[14, 2], g.node[14, 25]
        self.assertEqual(g.distance[a, b], 10.)
        self.assertEqual(g.first[a, b], 2)
        self.assertEqual(g.point_count, 244)
        self.assertNotIn((12, 13), g.node)
        self.assertNotIn((10, 0), g.node)
        self.assertEqual(g.rays(torch.tensor([[-26.9, 2.]]), torch.tensor([math.pi]))[0, 0], 1.)
        print(f"Graph: {len(g.cells)} cells, {g.point_count} points, hand-checked tunnel route 10 m")

    def test_episode_limits(self):
        g = self.grid
        xy, yaw, live, limits = g.episodes(np.random.default_rng(23), 64, 10, .8)
        _, _, _, old_limits = g.episodes(np.random.default_rng(23), 64, 10, .8, limit_speed=1.)
        for rc, heading, mask, limit, old_limit in zip(g.rc(xy), yaw, live, limits, old_limits, strict=True):
            here = g.node[tuple(rc)]
            self.assertEqual(int(mask.sum()), 10)
            self.assertFalse(here in g.point_nodes[mask])
            self.assertTrue(np.isclose(heading, g.headings[here]).any())
            targets = list(g.point_nodes[mask])
            length = 0.
            while targets:
                closest = min(targets, key=lambda target: g.distance[here, target])
                length += g.distance[here, closest]
                here = closest
                targets.remove(closest)
            self.assertEqual(limit, math.ceil(1.5 * length / (.6 * .8)) + 10)
            self.assertEqual(old_limit, math.ceil(1.5 * length / .8) + 10)


class ImitationTests(unittest.TestCase):
    def test_label_filtering(self):
        falls = torch.zeros((12, 2), dtype=torch.bool)
        scrapes = torch.zeros_like(falls)
        steps = torch.arange(12)[:, None].expand_as(falls).clone()
        falls[8, 0] = True
        steps[9:, 0] = torch.arange(3)
        falls[10, 0] = True
        steps[11, 0] = 0
        # Column 1 completed or truncated at step 7 before falling in its next game.
        steps[8:11, 1] = torch.arange(3)
        falls[10, 1] = True
        steps[11, 1] = 0
        scrapes[1, 0] = True
        keep = keep_dagger_labels(scrapes, falls, steps)
        self.assertEqual((~keep[:, 0]).nonzero().flatten().tolist(), [1, 3, 4, 5, 6, 7, 8, 9, 10])
        self.assertEqual((~keep[:, 1]).nonzero().flatten().tolist(), [8, 9, 10])

    def test_bc_schedule(self):
        for iteration, expected in ((1, 1.), (25, .7), (75, .2), (115, 0.), (200, 0.),
                                    (13, .85), (50, .45), (95, .1)):
            self.assertAlmostEqual(bc_weight(iteration), expected)


class RewardTests(unittest.TestCase):
    def test_reward_parts(self):
        parts = reward_parts(torch.tensor([1, 0, 0, 0]), torch.full((4,), -5.), torch.full((4,), -4.),
                             torch.tensor([False, True, False, False]),
                             torch.tensor([False, False, True, False]),
                             torch.tensor([True, False, False, False]), torch.tensor([0, 0, 0, 3]),
                             torch.tensor([[0., 0.], [0., 0.], [0., 0.], [1., -.5]]), 10)
        self.assertEqual(parts[0, 4].item(), 5.)
        self.assertEqual(parts[3, 5].item(), -52.)
        torch.testing.assert_close(parts[:, 1], torch.tensor([0., 0., .0306, .0306]))
        torch.testing.assert_close(parts[:, 2], torch.full((4,), -.03))
        torch.testing.assert_close(parts[:, 3], torch.tensor([0., 0., -.2, 0.]))
        print("Reward: collection/teleport shaping 0/0, ordinary shaping 0.0306, completion +5, fall -52")

    def test_truncation_bootstraps_without_leaking_next_episode(self):
        class Net:
            critic = torch.nn.Identity()

        next_value = bootstrap(Net(), torch.tensor([[2.], [2.], [2.]]),
                               torch.tensor([False, True, False]), torch.tensor([0, 0, 3]))
        torch.testing.assert_close(next_value, torch.tensor([2., 0., 0.]))
        rews = torch.tensor([[1., 1., 1.], [100., 100., 100.]])
        value = torch.zeros_like(rews)
        adv = advantages(rews, value, torch.stack([next_value, torch.zeros_like(next_value)]),
                         torch.ones_like(rews, dtype=torch.bool), GAMMA)
        torch.testing.assert_close(adv[0], torch.tensor([2.99, 1., 1.]))
        print(f"GAE: truncation {adv[0, 0]:.2f}, completion {adv[0, 1]:.2f}, fall {adv[0, 2]:.2f}")


class WalkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.game = MazeGame(8, "cpu", DEFAULT_CHECKPOINT, 41, 10)

    def test_finite_observations(self):
        game = self.game
        g = game.grid
        rng = np.random.default_rng(615)
        placements = rng.choice(len(g.cells), size=64)
        placements[:2] = [g.node[14, 0], g.node[14, 27]]
        limits = [1., -1.]
        for start in range(0, 64, game.n):
            selection = placements[start:start + game.n]
            xy = g.centres[selection]
            heading = g.headings[selection, (rng.random(game.n) * g.degree[selection]).astype(int)]
            game.place(torch.ones(game.n, dtype=torch.bool), torch.tensor(np.column_stack((xy, heading))))
            torch.testing.assert_close(game.world.pose()[:, :2], torch.tensor(xy))
            obs = game.obs()
            self.assertEqual(obs.shape, (game.n, OBS_DIM))
            self.assertTrue(obs.isfinite().all())
            limits[0] = min(limits[0], obs.min().item())
            limits[1] = max(limits[1], obs.max().item())
        self.assertEqual(limits, [-1., 1.])
        print(f"Observations: 64 x {OBS_DIM}, range {limits}, both tunnel endpoints included")

    def test_collection_uses_substeps_and_stops_at_a_fall(self):
        game = self.game
        saved = game.live.clone()
        try:
            game.live.fill_(False)
            game.live[:, 0] = True
            trace = torch.zeros(game.steps + 1, game.n, 5)
            trace[4, :, :2] = game.grid.point_xy_t[0]
            fall = torch.full((game.n,), game.steps + 1)
            fall[1] = 4
            hits = game.collections(trace, fall)
            self.assertEqual(int(hits[0, 0]), 4)
            self.assertEqual(int(hits[1, 0]), game.steps + 1)
            self.assertEqual(int((hits <= game.steps).sum()), game.n - 1)
        finally:
            game.live.copy_(saved)

    def test_westbound_rider_wraps_without_falling(self):
        game = self.game
        mask = torch.ones(game.n, dtype=torch.bool)
        # Companion follows the same corridor further from the seam to compare velocities.
        pose = torch.tensor([[-25.9, 2., math.pi]] + [[-20.9, 2., math.pi]] * (game.n - 1))
        game.place(mask, pose, noisy=False)
        cmd = torch.tensor([[1.0, 0.]] * game.n)
        game.wraps.zero_()
        qvel = wp.to_torch(game.world.env.data.qvel)
        previous = game.world.pose()[0, 0].item()
        for i in range(8):
            cause, pos, _ = game.world.cycle(cmd)
            self.assertEqual(cause[0].item(), 0)
            if game.wraps[0, 1].item():
                self.assertEqual(game.wraps[0, 0].item(), 54.)
                self.assertGreater(pos[0, 0].item(), 25.)
                self.assertLess(qvel[0, 0].item(), -.1)
                self.assertLess(abs(qvel[0, 0].item() - qvel[1, 0].item()), .15)
                _, next_pos, _ = game.world.cycle(cmd)
                self.assertLess(next_pos[0, 0].item(), pos[0, 0].item())
                self.assertEqual(int(wp.to_torch(game.world.env.cause)[0]), 0)
                print(f"Tunnel: cycle {i + 1}, x {previous:.6f} -> {pos[0, 0]:.6f} -> {next_pos[0, 0]:.6f} m, "
                      f"vx {qvel[0, 0]:.6f} m/s after the follow-up cycle, no fall")
                return
            previous = pos[0, 0].item()
        self.fail("the westbound walker did not reach the east portal")


if __name__ == "__main__":
    unittest.main()
