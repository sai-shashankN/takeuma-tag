"""CPU checks for maze starts and paired walker evaluation."""
from argparse import Namespace
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from brake_nav import DEFAULT_CHECKPOINT, wp
from walker_bank import (CycleSnapshot, Entry, RiderStarts, maze_world, near_cells, pack, replay, restore, snapshot)
from walker_compare import compare_open, open_inputs, paired_counts


def make_worlds():
    torch.set_num_threads(1)
    solo = maze_world(DEFAULT_CHECKPOINT, "cpu", 24)
    batch = maze_world(DEFAULT_CHECKPOINT, "cpu", 24, worlds=3)
    for world in (solo, batch):
        world.env.pushes = None
        world.reset(torch.ones(world.n, dtype=torch.bool), start_half=.1)
        with world.env.scope():
            world.env.contacts()
    return solo, batch


def row(state, index=0):
    return {name: values[index].numpy().copy() for name, values in state.items()}


def read_world(env):
    return [wp.to_torch(env.data.qpos).clone(), wp.to_torch(env.data.qvel).clone(),
            env.get_observations()["policy"].clone()]


class WalkerBankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.worlds = make_worlds()

    def test_exact_replay_and_mask(self):
        _, world = self.worlds
        env = world.env
        command = torch.tensor([[.62, .2], [.5, -.15], [.4, 0.]])
        world.cycle(command)
        previous = snapshot(env)
        world.cycle(command)
        expected = read_world(env)
        other = snapshot(env)
        restore(env, [True, False, False], {name: values[:1] for name, values in previous.items()})
        for name, values in snapshot(env).items():
            torch.testing.assert_close(values[1:], other[name][1:], atol=0, rtol=0, msg=name)
        for actual, target in zip(read_world(env), expected):
            torch.testing.assert_close(actual[1:], target[1:], atol=0, rtol=0)
        world.cycle(command)
        errors = [float((actual[0] - target[0]).abs().max())
                  for actual, target in zip(read_world(env), expected)]
        print("exact replay max abs (qpos, qvel, observations):", errors)
        assert errors == [0., 0., 0.]


    def test_start_kinds_leads_and_exclusion(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        tmp_path = Path(scratch.name)
        saved, dropped = [], Counter()
        runner = RiderStarts(2, 9, "runner", saved, dropped)
        chaser = RiderStarts(2, 9, "chaser", saved, dropped)
        xy = torch.tensor([[0., 0.], [3.5, 0.], [3.51, 0.]])
        assert near_cells(xy, torch.tensor([[0., 0.]]), 1.).tolist() == [True, True, False]
        for cycle in range(7):
            state = {"qpos": np.array([cycle])}
            command = np.array([cycle / 10, -cycle / 20])
            for rider in (runner, chaser):
                rider.add(cycle, state, command, plain=cycle == 1 and rider is runner, touch=cycle == 5,
                          fell=cycle == 6, ended=cycle == 6, pushed=True, excluded=rider is chaser)
        bank = pack(saved, {"qpos": torch.tensor([[0]])})
        path = tmp_path / "bank.npz"
        np.savez_compressed(path, **bank)
        with np.load(path, allow_pickle=False) as bank:
            assert bank["lead"].tolist() == [0, 2, 3, 4]
            assert bank["kind"].tolist() == ["plain", "fall", "fall", "fall"]
            assert bank["n_commands"].tolist() == [6, 3, 4, 5]
            assert bank["side"].tolist() == ["runner"] * 4
            assert bank["game_id"].tolist() == [2] * 4
            assert bank["seed"].tolist() == [9] * 4
            assert bank["fell"].all() and bank["pushed_before_fall"].all()
            for start, count, commands, state in zip(bank["cycle"], bank["n_commands"],
                                                      bank["commands"], bank["state_qpos"]):
                assert start == state[0]
                np.testing.assert_allclose(commands[:count, 0], np.arange(start, 7) / 10)
        assert dropped["dropped_chaser_fall"] == 3

        saved = []
        runner = RiderStarts(2, 9, "runner", saved, {})
        for cycle in range(7):
            runner.add(cycle, {"qpos": np.array([cycle])}, np.array([0., 0.]), plain=False,
                       touch=cycle == 5, fell=False, ended=cycle == 6, excluded=False)
        assert [(entry.kind, entry.lead, len(entry.commands)) for entry, *_ in saved] == [
            ("touch", 1, 3), ("touch", 2, 4)]


    def test_batched_replay_and_padding(self):
        solo, batch = self.worlds
        state = snapshot(solo.env)
        entries = [(Entry(row(state), 0, "plain", 0, [(.5, 0.)] * 1), "runner", 0, 5),
                   (Entry(row(state), 0, "plain", 0, [(.45, .1), (.4, .1), (.35, 0.)]), "chaser", 1, 5)]
        bank = pack(entries, state)
        packed = CycleSnapshot(solo.env)
        copied = Entry({}, 0, "plain", 0)
        packed.selected.append((0, copied))
        packed.copy_selected()
        for name, value in copied.state.items():
            np.testing.assert_array_equal(value, state[name][0].numpy())
        with torch.no_grad():
            obs = solo.env.get_observations()
            expanded = obs.expand(3).contiguous()
            initial_delta = float((solo.actor(obs)[0] - batch.actor(expanded)[0]).abs().max())
        print("initial actor output max abs difference (one vs three rows):", initial_delta)
        together = replay(batch, bank, [0, 1], False, None)
        separate = [replay(solo, bank, [i], False, None) for i in range(2)]
        errors = {name: float(np.nanmax(np.abs(together[name] -
                                               np.concatenate([r[name] for r in separate]))))
                  for name in ("speed_mae", "turn_rate_mae")}
        print("batch vs single max abs:", errors, "counted steps:", together["steps"].tolist())
        for name, values in together.items():
            expected = np.concatenate([result[name] for result in separate])
            assert values.shape == (2,)
            if name.endswith("_mae"):
                # Batched GEMM rounds the actor output differently. Small action
                # changes accumulate over multiple gait cycles.
                np.testing.assert_allclose(values, expected, rtol=0, atol=1e-2)
            else:
                np.testing.assert_array_equal(values, expected)
        assert together["steps"][0] < together["steps"][1]


    def test_paired_bootstrap_uses_games(self):
        class EnumerateTwoGames:
            def integers(self, high, size):
                assert (high, size) == (2, (4, 2))
                return np.array([[0, 0], [0, 1], [1, 0], [1, 1]])

        paired = paired_counts([0, 0, 1], [1, 1, 0], [(1, 0), (1, 0), (1, 1)],
                               EnumerateTwoGames(), draws=4)
        se = np.std([1, 1 / 3, 1 / 3, -1], ddof=1)
        assert paired["only_reference_fell"] == 1
        assert paired["only_other_fell"] == 2
        assert paired["both_fell"] == 0
        assert paired["games"] == 2
        self.assertAlmostEqual(paired["rate_difference"], 1 / 3)
        np.testing.assert_allclose(paired["range_2se"], [1 / 3 - 2 * se, 1 / 3 + 2 * se])


    def test_open_shares_commands_and_pushes(self):
        import walker_compare

        captured = []

        def measure(world, inputs):
            captured.append(inputs)
            return {}

        with patch.object(walker_compare, "WalkerWorld"), patch.object(walker_compare, "measure_open", measure):
            compare_open(Namespace(worlds=2, seconds=4.2, seed=6, device="cpu", pushes="on",
                                   walker=["reference.pt", "other.pt"]))
        first, second = captured
        assert first is second
        disabled = open_inputs(2, 210, 6, "cpu", pushes=False)
        torch.testing.assert_close(first.commands, disabled.commands, rtol=0, atol=0)
        assert first.forces.any() and not disabled.forces.any()
