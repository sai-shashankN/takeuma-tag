"""Replay a measured motor trajectory with feedback from the current support foot."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from balance_lab import Trial
from contact_swing import CONTACT_CENTER, ContactSwing
from probe import smoothstep
from recovery import Start, write_checkpoint


CENTER = np.array([1., .29, .17, .10, .13, .12, .36, .22])
SPAN = np.array([.28, .26, .16, .09, .12, .11, .32, .19])
SAMPLE_SECONDS = .02


class ReferenceSwing(ContactSwing):
    def __init__(self, chain, tuning, swing, reference, parameters):
        contact = CONTACT_CENTER.copy()
        contact[0] = parameters[6]
        contact[3] = parameters[7]
        contact[11:] = [0., .42, 0.]
        super().__init__(chain, tuning, swing, contact)
        self.samples = np.asarray(reference["samples"], dtype=float)
        self.parameters = np.asarray(parameters, dtype=float)
        self.action = np.zeros(self.model.nu)

    def targets(self, base, elapsed, values):
        del values
        speed, fade, joint, pitch_rate, roll_rate, arm_rate, _, _ = self.parameters
        position = min(len(self.samples) - 1.0, elapsed * speed / SAMPLE_SECONDS)
        index = int(position)
        first, second = self.samples[index], self.samples[min(len(self.samples) - 1, index + 1)]
        sample = first + (position - index) * (second - first)
        nu = self.model.nu
        reference, joints, com, velocity = sample[:nu], sample[nu:2 * nu], sample[-4:-2], sample[-2:]
        if round(elapsed / self.dt) % max(1, round(SAMPLE_SECONDS / self.dt)) == 0:
            data, robot = self.data, self.robot
            mujoco.mj_subtreeVel(self.model, data)
            desired = self.anchor[:2] + com
            actual = data.subtree_com[robot.rider, :2]
            speed_error = velocity - data.subtree_linvel[robot.rider, :2]
            pitch, roll = np.tanh((desired - actual + .23 * speed_error) / [.10, .09])
            ids = robot.ids
            self.action[:] = joint * (joints - data.qpos[self.qindex])
            self.action[ids["hip_pitch"]] += pitch_rate * pitch
            self.action[ids["ankle_pitch"]] -= pitch_rate * pitch
            self.action[ids["hip_roll"]] -= roll_rate * roll
            self.action[ids["ankle_roll"]] += roll_rate * roll
            self.action[ids["shoulder_pitch"]] += arm_rate * pitch
            self.action[ids["wrist_pitch"]] -= arm_rate * pitch
        blend = smoothstep(elapsed / fade)
        target = base + blend * (reference - base + np.clip(self.action, -.34, .34))
        np.clip(target, self.robot.low, self.robot.high, out=self.data.ctrl)

    def landing_control(self, elapsed, values):
        self.project_targets(elapsed, values[0])


def collect(args):
    from sequence_lab import lineage, play
    from walk_curriculum import load_tuning

    route = lineage(args.checkpoint)
    samples, marks, anchors = {}, {}, {}
    trial = Trial(Start("nominal"))

    def observe(number, chain):
        support = chain.robot.tip_ids[1 - number % 2]
        data = chain.data
        if number not in marks:
            marks[number] = float(data.time)
            anchors[number] = data.geom_xpos[support, :2].copy()
            samples[number] = []
        due = marks[number] + len(samples[number]) * SAMPLE_SECONDS
        if data.time + 1.e-8 < due:
            return
        mujoco.mj_subtreeVel(chain.model, data)
        joint = chain.model.jnt_qposadr[chain.model.actuator_trnid[:, 0]]
        origin = anchors[number]
        rider = chain.robot.rider
        samples[number].append(np.r_[data.ctrl, data.qpos[joint], data.subtree_com[rider, :2] - origin,
                                     data.subtree_linvel[rider, :2]].round(7).tolist())

    row, _ = play(args, load_tuning(args.tuning), route, trial, observe)
    if not row["passed"]:
        raise ValueError("Reference recording requires a verified nominal trajectory")
    result = {str(number): {"seconds": route[number - 3][1]["horizon_s"] if number > 2 else 2.25,
                            "samples": values}
              for number, values in samples.items() if number != 1}
    write_checkpoint(args.output, {"format": "takeuma-reference-swing-v1", "steps": result})


def main():
    from sequence_lab import options

    parser = argparse.ArgumentParser(description=__doc__)
    options(parser)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    collect(parser.parse_args())


if __name__ == "__main__":
    main()
