"""CPU checks for mixed walker fine-tuning and continuation."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from walker_tune import (CYCLE_STEPS, DEFAULT_CHECKPOINT, DT, EXTRA_CYCLES, HERE, TRAIN_BANK, SwitchSchedule,
                         Trainer, TrainingBank, TuneEnv, adjusted_terms, clock, wp)
from walker_bank import maze_world


def forced_physics(env, *, fall=False, wall=False):
    def physics():
        wp.to_torch(env.cause).fill_(1 if fall else 0)
        wp.to_torch(env.wall_detector.touched).fill_(int(wall))
    env.physics = physics


class WalkerTuneTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.directory = TemporaryDirectory(dir=HERE)
        cls.addClassCleanup(cls.directory.cleanup)
        cls.out = Path(cls.directory.name)
        cls.bank = cls.out / "screened.npz"
        with np.load(TRAIN_BANK, allow_pickle=False) as source:
            indices = np.concatenate([np.flatnonzero((source["kind"] == kind) & (source["fall_share"] < 1))[:2]
                                      for kind in ("plain", "fall", "touch")])
            data = {key: source[key][indices] for key in source.files if key.startswith("state_")
                    or key in ("commands", "n_commands", "kind", "seed", "game_id")}
        data["commands"][:, :2] = [[.45, .14], [.6, -.1]]
        data["n_commands"][:] = 2
        data["fall_share"] = np.array([0., 1.] * 3)
        np.savez_compressed(cls.bank, **data)
        np.savez_compressed(cls.out / "unscreened.npz", **{k: v for k, v in data.items() if k != "fall_share"})
        cls.saved = torch.load(DEFAULT_CHECKPOINT, weights_only=True, map_location="cpu")

    def environment(self, switch_share=0.):
        return TuneEnv(8, "cpu", 31, [self.bank], -5., switch_share)

    def test_switch_schedule_draws(self):
        count = 8
        schedule = SwitchSchedule(count, "cpu", 31)
        mask = torch.ones(count, dtype=torch.bool)
        world = SimpleNamespace(device="cpu", command=torch.zeros(count), yaw_command=torch.zeros(count),
                                episode_length_buf=torch.zeros(count, dtype=torch.long),
                                curriculum=SimpleNamespace(finish_switch=lambda *args: None))
        schedule.advance(world, mask, reset=True)
        holds = schedule.next_change // CYCLE_STEPS
        self.assertTrue(((1 <= holds) & (holds <= 4)).all())
        base_speed = world.command.clone()
        self.assertTrue(((.8 <= base_speed) & (base_speed <= 1.3)).all())
        last_side = world.yaw_command.sign()
        self.assertTrue(((.3 <= world.yaw_command.abs()) & (world.yaw_command.abs() <= .6)).all())
        previous_straight = torch.zeros_like(mask)
        straight_count = eligible_count = slow_count = 0
        for _ in range(1000):
            world.episode_length_buf.copy_(schedule.next_change)
            self.assertTrue(schedule.advance(world, mask).all())
            holds = (schedule.next_change - world.episode_length_buf) // CYCLE_STEPS
            self.assertTrue(((2 <= holds) & (holds <= 4)).all())
            straight = world.yaw_command == 0.
            turning = ~straight
            self.assertFalse((straight & previous_straight).any())
            self.assertTrue((world.yaw_command[turning].sign() == -last_side[turning]).all())
            magnitude = world.yaw_command[turning].abs()
            self.assertTrue(((.3 <= magnitude) & (magnitude <= .6)).all())
            slow = world.command == .6
            self.assertTrue((slow | (world.command == base_speed)).all())
            self.assertFalse((slow & straight).any())
            eligible_count += int((~previous_straight).sum())
            straight_count += int(straight.sum())
            slow_count += int(slow.sum())
            last_side[turning] = world.yaw_command[turning].sign()
            previous_straight = straight
        self.assertAlmostEqual(straight_count / eligible_count, .1, delta=.015)
        self.assertAlmostEqual(slow_count / (8000 - straight_count), .25, delta=.02)
        print(f"switch draws: straight {straight_count}/{eligible_count}, slowed {slow_count}/{8000 - straight_count}")

    def test_switch_commands_observations_and_ordinary_draws(self):
        with torch.random.fork_rng(devices=[]):
            rng = torch.get_rng_state()
            env = self.environment(.25)
            torch.set_rng_state(rng)
            control = self.environment().open
            self.check_switch_commands(env, control)

    def check_switch_commands(self, env, control):
        batch = env.open
        self.assertEqual(env.group.tolist(), [0, 0, 0, 3, 1, 1, 2, 2])
        for world in (batch, control):
            forced_physics(world)
            world.settings = dict(world.settings, SPEED_CHANGE_S=DT, YAW_CHANGE_S=DT)
        actions = torch.zeros(batch.num_envs, batch.num_actions)
        speed, turn = batch.command[-1].item(), batch.yaw_command[-1].item()
        boundary = int(batch.switch.next_change[0])
        for step in range(1, boundary + 1):
            heading = batch.target_heading[-1].clone()
            old_turn = batch.yaw_command[-1].clone()
            rng = torch.get_rng_state()
            obs, _, done, extras = batch.step(actions)
            torch.set_rng_state(rng)
            control.step(actions)
            self.assertFalse(done.any())
            self.assertEqual(bool(extras["switch_settled"][0]), step >= round(.4 / DT))
            torch.testing.assert_close(batch.target_heading[-1], heading + old_turn * DT, rtol=0, atol=0)
            for left, right in ((batch.command, control.command), (batch.yaw_command, control.yaw_command),
                                (batch.since_command, control.since_command)):
                torch.testing.assert_close(left[:-1], right[:-1], rtol=0, atol=0)
            if step < boundary:
                self.assertEqual((batch.command[-1].item(), batch.yaw_command[-1].item()), (speed, turn))
                self.assertEqual(int(batch.since_command[-1]), step)
                self.assertEqual(int(batch.curriculum.seg_steps[-1]), step)
        self.assertEqual(boundary % CYCLE_STEPS, 0)
        self.assertNotEqual(batch.yaw_command[-1].item(), turn)
        self.assertEqual(int(batch.since_command[-1]), 0)
        self.assertEqual(int(batch.curriculum.seg_steps[-1]), 0)
        # Policy observation ends in speed, rhythm rate, yaw rate, and two heading features.
        torch.testing.assert_close(obs["policy"][-1, [-5, -3]],
                                   torch.stack((batch.command[-1], batch.yaw_command[-1])), rtol=0, atol=0)
        torch.testing.assert_close(obs, batch.get_observations(), rtol=0, atol=0)
        self.assertEqual(batch.curriculum.levels, [8, 8])
        mask = torch.tensor([False, True, False, True])
        rng = torch.get_rng_state()
        batch.reset_open(mask)
        torch.set_rng_state(rng)
        control.reset_open(mask)
        for left, right in ((batch.command, control.command), (batch.yaw_command, control.yaw_command)):
            torch.testing.assert_close(left[:-1], right[:-1], rtol=0, atol=0)
        self.assertEqual(int(batch.episode_length_buf[-1]), 0)
        self.assertEqual(int(batch.since_command[-1]), 0)
        self.assertTrue(1 <= int(batch.switch.next_change[0]) // CYCLE_STEPS <= 4)

    def test_screening_and_game_sampling(self):
        with self.assertRaisesRegex(ValueError, "no fall_share"):
            TrainingBank([self.out / "unscreened.npz"], "cpu")
        bank = TrainingBank([self.bank], "cpu")
        rng = np.random.default_rng(77)
        for kind, expected in (("plain", 0), ("fall", 2), ("touch", 4)):
            np.testing.assert_array_equal(bank.draw(kind, 500, rng), np.full(500, expected))
        # One game has one row and the other has three. Both games get half the draws.
        bank.pools["plain"] = (np.arange(4), np.array([0, 1]), np.array([1, 3]))
        draws = bank.draw("plain", 12000, rng)
        self.assertAlmostEqual((draws == 0).mean(), .5, delta=.02)
        for row in (1, 2, 3):
            self.assertAlmostEqual((draws == row).mean(), 1 / 6, delta=.02)

    def test_command_changes_replay_and_timeout(self):
        env = self.environment()
        self.assertIsNotNone(env.open.pushes)
        self.assertIsNotNone(env.maze.pushes)
        original_globals = clock.SPEED_CHANGE_S, clock.YAW_CHANGE_S
        forced_physics(env.open)
        forced_physics(env.maze)
        actions = torch.zeros(env.num_envs, env.num_actions)
        speed, turn = env.open.command.clone(), env.open.yaw_command.clone()
        changed_speed = changed_turn = False
        for step in range(5 * CYCLE_STEPS):
            expected = (.45, .14) if step < CYCLE_STEPS else (.6, -.1)
            torch.testing.assert_close(env.maze.command, torch.full_like(env.maze.command, expected[0]))
            torch.testing.assert_close(env.maze.yaw_command, torch.full_like(env.maze.yaw_command, expected[1]))
            _, _, done, extras = env.step(actions)
            changed_speed |= not torch.equal(speed, env.open.command)
            changed_turn |= not torch.equal(turn, env.open.yaw_command)
            speed, turn = env.open.command.clone(), env.open.yaw_command.clone()
            finished = step == 5 * CYCLE_STEPS - 1
            self.assertTrue((done[env.splits[0]:] == finished).all())
            self.assertTrue((extras["time_outs"][env.splits[0]:] == finished).all())
            self.assertFalse(extras["fall_cause"].any())
        self.assertTrue(changed_speed)
        self.assertTrue(changed_turn)
        self.assertEqual(original_globals, (clock.SPEED_CHANGE_S, clock.YAW_CHANGE_S))
        self.assertTrue((env.maze_age == 0).all())
        self.assertTrue((env.maze.pushes.next_step - env.maze.episode_length_buf >= 100).all())

    def test_wall_reward_and_fall_penalty(self):
        terms = torch.arange(30, dtype=torch.float32).reshape(2, 15)
        expected = terms.clone()
        expected[0, [0, 10, 14]] = torch.tensor([DT, .5 * DT * (3.5 + .65), 0.])
        torch.testing.assert_close(adjusted_terms(terms, torch.tensor([True, False]), 3.5), expected)
        env = self.environment()
        actions = torch.zeros(env.num_envs, env.num_actions)
        for batch in (env.open, env.maze):
            forced_physics(batch, fall=True, wall=True)
            _, reward, done, extras = batch.step(actions[:batch.num_envs])
            self.assertTrue(done.all())
            self.assertFalse(extras["time_outs"].any())
            self.assertTrue(extras["wall"].all())
            expected_wall_terms = torch.tensor([DT, .5 * DT * (2. + .65), 0.]).expand(batch.num_envs, -1)
            torch.testing.assert_close(extras["reward_terms"][:, [0, 10, 14]], expected_wall_terms)
            torch.testing.assert_close(reward - extras["reward_terms"].sum(1), torch.full_like(reward, -5.))
            forced_physics(batch)
            _, reward, done, extras = batch.step(actions[:batch.num_envs])
            self.assertFalse(done.any())
            torch.testing.assert_close(reward, extras["reward_terms"].sum(1))

    def test_training_checkpoint_and_exact_cpu_resume(self):
        settings = dict(bank=[str(TRAIN_BANK)], envs=8, device="cpu", seed=0, critic_warmup=1, fall_penalty=-5.)
        continuous = Trainer(settings, self.saved)
        ppo = continuous.ppo
        self.assertTrue(torch.equal(ppo.reference_kl(continuous.env.get_observations()), torch.zeros(8)))
        self.assertFalse(any(p is ppo.actor.distribution.std_param for group in ppo.optimizer.param_groups
                             for p in group["params"]))
        first = continuous.update()
        self.assertEqual(first["phase"], "critic_warmup")
        self.assertEqual([g["beta"] for g in first["groups"].values()], [1., 1., 1.])
        self.assertEqual(first["learning_rate"], .0003)
        self.assertEqual(first["ppo_kl"], 0.)
        for key, value in ppo.actor.state_dict().items():
            self.assertTrue(torch.equal(value, self.saved["actor_state_dict"][key]), key)
        self.assertFalse(torch.equal(ppo.critic.mlp[0].weight, self.saved["critic_state_dict"]["mlp.0.weight"]))
        second = continuous.update()
        self.assertEqual(second["phase"], "ppo")
        self.assertLessEqual(second["learning_rate"], .0001)
        self.assertFalse(torch.equal(ppo.actor.mlp.gait[0].weight,
                                     self.saved["actor_state_dict"]["mlp.gait.0.weight"]))
        for role in ("actor", "critic"):
            for name, value in getattr(ppo, role).state_dict().items():
                if name.startswith("obs_normalizer.") or name == "distribution.std_param":
                    self.assertTrue(torch.equal(value, self.saved[f"{role}_state_dict"][name]), name)
        env = continuous.env
        # Exercise a bank redraw and timeout bootstrap on the first resumed rollout.
        env.maze_age[0] = (env.bank.counts[env.entry[0]] + EXTRA_CYCLES) * CYCLE_STEPS - 1
        env.apply_commands()
        path = continuous.save(self.out)
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        self.assertEqual(checkpoint["tune"]["settings"].pop("switch_share"), 0.)
        self.assertNotIn("switch", checkpoint["tune"]["env"])
        expected_obs = continuous.env.get_observations()
        expected = continuous.update()
        self.assertGreaterEqual(expected["groups"]["plain"]["episodes"], 1)
        resumed = Trainer(settings, checkpoint, resume=True)
        torch.testing.assert_close(resumed.env.get_observations(), expected_obs, rtol=0, atol=0)
        actual = resumed.update()
        self.assertEqual({k: v for k, v in expected.items() if k != "seconds"},
                         {k: v for k, v in actual.items() if k != "seconds"})
        for role in ("actor", "critic"):
            for key, value in getattr(continuous.ppo, role).state_dict().items():
                torch.testing.assert_close(getattr(resumed.ppo, role).state_dict()[key], value, rtol=0, atol=0)
        torch.testing.assert_close(resumed.counts, continuous.counts, rtol=0, atol=0)
        torch.testing.assert_close(resumed.env.entry, continuous.env.entry, rtol=0, atol=0)
        torch.testing.assert_close(resumed.env.get_observations(), continuous.env.get_observations(), rtol=0, atol=0)
        world = maze_world(path, "cpu", seed=5)
        with torch.no_grad():
            obs = world.env.get_observations()
            ppo.actor.load_state_dict(checkpoint["actor_state_dict"])
            torch.testing.assert_close(world.actor(obs), ppo.actor(obs), rtol=0, atol=0)

    def test_zero_switch_share_matches_default(self):
        settings = dict(bank=[str(self.bank)], envs=8, device="cpu", seed=31, critic_warmup=0, fall_penalty=-5.)
        default = Trainer(settings, self.saved)
        expected = default.update()
        explicit = Trainer(dict(settings, switch_share=0.), self.saved)
        actual = explicit.update()
        self.assertEqual(tuple(actual["groups"]), ("open", "plain", "event"))
        self.assertEqual({k: v for k, v in expected.items() if k != "seconds"},
                         {k: v for k, v in actual.items() if k != "seconds"})
        self.assertTrue(torch.equal(default.env.group, explicit.env.group))
        for name in ("command", "yaw_command"):
            self.assertTrue(torch.equal(getattr(default.env.open, name), getattr(explicit.env.open, name)))
        for role in ("actor", "critic"):
            for name, value in getattr(default.ppo, role).state_dict().items():
                self.assertTrue(torch.equal(getattr(explicit.ppo, role).state_dict()[name], value))

    def test_switch_checkpoint_resumes_before_boundary(self):
        settings = dict(bank=[str(self.bank)], envs=8, device="cpu", seed=31, critic_warmup=0,
                        fall_penalty=-5., switch_share=.5)
        continuous = Trainer(settings, self.saved)
        batch = continuous.env.open
        self.assertEqual(continuous.ppo.targets.tolist()[2], continuous.ppo.targets.tolist()[3])
        initial = torch.load(continuous.save(self.out), weights_only=True, map_location="cpu")
        expected = continuous.update()
        resumed = Trainer(settings, initial, resume=True)
        actual = resumed.update()
        self.assertEqual({k: v for k, v in expected.items() if k != "seconds"},
                         {k: v for k, v in actual.items() if k != "seconds"})
        batch.switch.next_change.fill_(CYCLE_STEPS)
        self.assertTrue((batch.episode_length_buf[-2:] > 0).all())
        self.assertTrue((batch.episode_length_buf[-2:] < CYCLE_STEPS).all())
        path = continuous.save(self.out)
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        before = continuous.env.get_observations()
        expected = continuous.update()
        self.assertEqual(tuple(expected["groups"]), ("open", "plain", "event", "switch"))
        self.assertIsNotNone(expected["groups"]["switch"]["settled_turn_rate_mae"])
        resumed = Trainer(settings, checkpoint, resume=True)
        torch.testing.assert_close(resumed.env.get_observations(), before, rtol=0, atol=0)
        actual = resumed.update()
        self.assertEqual({k: v for k, v in expected.items() if k != "seconds"},
                         {k: v for k, v in actual.items() if k != "seconds"})
        for role in ("actor", "critic"):
            for name, value in getattr(continuous.ppo, role).state_dict().items():
                self.assertTrue(torch.equal(getattr(resumed.ppo, role).state_dict()[name], value))
        for expected_rng, actual_rng in zip(batch.switch.rngs, resumed.env.open.switch.rngs, strict=True):
            self.assertTrue(torch.equal(expected_rng.get_state(), actual_rng.get_state()))
        torch.testing.assert_close(continuous.env.get_observations(), resumed.env.get_observations(), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
