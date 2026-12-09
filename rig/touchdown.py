"""Find a genuine loaded landing while forecasting a swing on scratch data."""

import numpy as np

from walk_handoff import capture_point


class Touchdown:
    def __init__(self, motion, target_seconds):
        self.motion = motion
        self.tip_ids = [motion.robot.tip_ids[motion.support], motion.robot.tip_ids[motion.swing]]
        self.origin = motion.data.geom_xpos[self.tip_ids].copy()
        self.support = "left" if motion.support == 0 else "right"
        self.swing = "right" if motion.swing == 1 else "left"
        self.interval = round(.01 / motion.dt)
        self.tick = 0
        self.earliest = max(1.35, target_seconds - .76)
        self.mounted = self.single = self.longest = self.lift = self.drift = 0.
        self.best = None

    def observe(self, chain, phase):
        del phase
        self.tick += 1
        support, swing = chain.data.geom_xpos[self.tip_ids]
        dx, dy = support[:2] - self.origin[0, :2]
        self.drift = max(self.drift, dx * dx + dy * dy)
        self.lift = max(self.lift, swing[2] - self.origin[1, 2])
        if self.tick % self.interval:
            return
        tips, pegs, ground = chain.robot.probe.contacts()
        dt = self.interval * self.motion.dt
        alone = tips[self.support] > 30 and pegs[self.support] > 10 and tips[self.swing] < 1
        loaded = min(tips.values()) > 10 and min(pegs.values()) > 10
        self.single = self.single + dt if alone else 0.
        self.mounted = self.mounted + dt if loaded else 0.
        self.longest = max(self.longest, self.single)
        elapsed = self.tick * self.motion.dt
        if (ground or elapsed < self.earliest or self.drift > .020**2 or self.lift < .015
                or self.longest < .100 or self.mounted < .250 or swing[0] - self.origin[1, 0] < .10):
            return
        robot, data = chain.robot, chain.data
        if data.xpos[robot.rider, 2] < .50 or data.xmat[robot.rider, 8] < .65:
            return
        offset, velocity = capture_point(chain)
        gap = np.linalg.norm(offset)
        value = 20 * gap + 5 * abs(velocity[0] - .02) + 4 * abs(velocity[1])
        if self.best is None or value < self.best[0]:
            self.best = value, round(elapsed, 3)
