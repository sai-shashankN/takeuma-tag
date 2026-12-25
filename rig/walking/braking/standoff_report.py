"""How much of timed-out games is a standoff: minutes where the runner stays in a small area while both keep moving.

standoff_report.py NAME [NAME ...]     (needs tracks.npz from maze_fall_probe.py run)
"""
import json
import sys

import numpy as np

W = 75   # decisions in a minute


def reversals(x):
    """Changes of travel direction of at least 3 m along one axis."""
    ref, way, count = x[0], 0, 0
    for v in x:
        if way >= 0 and v > ref:
            ref, way = v, 1
        elif way <= 0 and v < ref:
            ref, way = v, -1
        elif abs(v - ref) > 3:
            ref, way, count = v, -way, count + 1
    return count


for name in sys.argv[1:]:
    games = json.load(open(f"runs/{name}/eval.json"))["games"]
    d = np.load(f"runs/{name}/tracks.npz")
    pose, active = d["pose"], d["active"]
    minutes, small = 0, []
    for g in [i for i, game in enumerate(games) if game["outcome"] == "timeout"]:
        length = active[:, g].sum()
        for s in range(0, length - 2 * W, W):
            minutes += 1
            p = pose[s:s + W, :, g, :2]
            if np.linalg.norm(np.ptp(p[:, 0], axis=0)) > 25:
                continue
            gap = np.linalg.norm(p[:, 0] - p[:, 1], axis=1)
            small.append([reversals(q[:, np.argmax(np.ptp(q, axis=0))]) for q in (p[:, 0], p[:, 1])] + [gap.min(), np.median(gap)])
    a = np.array(small).reshape(-1, 4)
    print(f"{name}: {minutes} minutes in timed-out games, {len(a)} in a small area ({100 * len(a) / max(minutes, 1):.0f}%), "
          f"{60 * len(a) / max(d['active'].sum() * .8, 1) * 100:.0f}% of all play")
    if len(a):
        print("   reversals per minute runner %.1f chaser %.1f, closest %.1f m, usual gap %.1f m" % (*a[:, :2].mean(0), *np.median(a[:, 2:], axis=0)))
