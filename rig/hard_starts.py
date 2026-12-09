"""24 harder unseen standing starts (seed 7122026, 5-30 mm/s, random direction), 10 s, for any LQR controller.

The original harder-set script was a scratch file; this regenerates a set from the same seed and speed range.
It is not guaranteed to be the identical 24 starts, so compare controllers on this file's set side by side.

    python rig/hard_starts.py rig/walking/standing-lqr/lqr-controller.json rig/walking/standing-lqr-grip/lqr-controller.json
"""
import sys
from pathlib import Path

import numpy as np

from continuous_train import read
from standing_lqr import LqrStanding
from standing_reset import validate

rng = np.random.default_rng(7122026)
speed = rng.uniform(.005, .03, 24)
angle = rng.uniform(0., 2 * np.pi, 24)
CASES = tuple((float(s * np.cos(a)), float(s * np.sin(a))) for s, a in zip(speed, angle))

for path in sys.argv[1:]:
    arena = LqrStanding(read(Path(path)))
    result = validate(None, 10., arena, CASES)
    tilts = [row.get("torso_rms_deg") for row in result["cases"] if row.get("torso_rms_deg") is not None]
    print(f"{path}: {result['passed']}/{result['total']} passed, mean torso rms {np.mean(tilts):.2f} deg", flush=True)
