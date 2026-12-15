"""The frozen learned walker as a commandable robot: set (speed, turn rate), step one gait cycle at a time.

The walker holds a running heading target (start heading + integral of the commanded turn rate), so turn commands
can change at any time.
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
os.environ.setdefault("HEADING_FRAME", "1")   # tip offsets along the rider heading (walker fine-tuned this way)
os.environ.setdefault("HIP_TURN_RIGHT", ".36")  # m4n-fast walker: equal hip turn range both sides
sys.path[:0] = [str(HERE.parent / "rl-clock"), str(HERE.parents[1]), str(HERE.parent / "v4")]

import env as clock_env  # noqa: E402
import play  # noqa: E402
from rsl_rl.utils import resolve_class  # noqa: E402

CYCLE_STEPS = round(clock_env.PERIOD_S / clock_env.POLICY_DT)   # 40 policy steps = one 0.8 s gait cycle
SPEED_RANGE = (-.3, .7)
TURN_LIMIT = float(os.environ.get("TURN_LIMIT", ".6"))  # must match the walker checkpoint
DEFAULT_CHECKPOINT = HERE.parent / "showcase" / "012-m4n-fast-1500" / "updates_1500.pt"


class Walker:
    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, start_xy=(0., 0.), start_heading=0., pushes=False, seed=0):
        self.rig = play.Rig()
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        info = saved.get("infos") or {}
        levels = info.get("yaw_curriculum_levels", [info.get("yaw_curriculum_level", 0)] * 2)
        yaw_weight = clock_env.directional_yaw_weight(levels)
        rng = torch.Generator().manual_seed(seed)
        q, v, _ = self.rig.reset_sample(rng, 1, torch.device("cpu"), noisy=True, m3=True)
        q = q[0].numpy().copy()
        q[0], q[1] = start_xy
        if start_heading:
            c, s = np.cos(start_heading / 2), np.sin(start_heading / 2)
            w0, x0, y0, z0 = q[3:7]
            q[3:7] = (c * w0 - s * z0, c * x0 - s * y0, c * y0 + s * x0, c * z0 + s * w0)  # yaw about world z
        self.world = play.CpuWorld(self.rig, q, v[0].numpy(), 0., m3=True, yaw_command=0.,
                                   push_seed=seed + 1000 if pushes else None, m4b=True, m4c=True,
                                   yaw_weight=yaw_weight)
        cfg = play.training_config(hips=self.rig.hip_pitch, m4b=True, m4c=True)
        actor_class, actor_cfg = resolve_class(cfg["actor"])
        self.actor = actor_class(self.world.obs(), cfg["obs_groups"], "actor", self.world.num_actions, **actor_cfg)
        play.load_steering_weights(self.actor, saved["actor_state_dict"])
        self.actor.eval()
        self.frames = []

    def command(self, speed, turn):
        self.world.command[0] = float(np.clip(speed, *SPEED_RANGE))
        self.world.yaw_command[0] = float(np.clip(turn, -TURN_LIMIT, TURN_LIMIT))

    def cycle(self, record=False):
        """Run one gait cycle with the current command. Returns False once the walker has fallen."""
        w = self.world
        for _ in range(CYCLE_STEPS):
            if w.cause:
                return False
            with torch.no_grad():
                action = self.actor(w.obs())
            w.step(action, self.frames if record else None)
        return not w.cause

    def pose(self):
        """(x, y, heading) of the rider."""
        d, r = self.world.data, self.rig
        fwd = d.xmat[r.rider].reshape(3, 3)[:2, 0]
        return float(d.qpos[0]), float(d.qpos[1]), float(np.arctan2(fwd[1], fwd[0]))

    @property
    def fallen(self):
        return bool(self.world.cause)
