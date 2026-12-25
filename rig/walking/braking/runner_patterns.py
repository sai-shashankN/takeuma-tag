"""What a runner does differently around the chaser, from saved test games.

runner_patterns.py NAME [NAME ...]     (needs tracks.npz from maze_fall_probe.py run; compare only games against the same chaser)
Distances are along the corridors, tunnel included. A chase starts when the chaser gets within 12 m and ends beyond 18 m.
"""
import json
import sys

import numpy as np
import torch

from maze_grid import MazeGrid, TUNNEL_ROW

grid = MazeGrid()
dist = np.where(np.isfinite(grid.distance), grid.distance, 99.)
junction = np.where(grid.degree >= 3)[0]
to_junction = dist[:, junction].min(1)
START, END, STEP = 12, 18, .8


def nodes(xy):
    return grid.rider_cells(torch.as_tensor(xy.reshape(-1, 2)))[1].numpy().reshape(xy.shape[:-1])


def table(name):
    games = json.load(open(f"runs/{name}/eval.json"))["games"]
    d = np.load(f"runs/{name}/tracks.npz")
    pose, active, speed, cmd = d["pose"], d["active"], d["measured"][..., 0], d["commanded"][:, 0]
    r, c = nodes(pose[:, 0, :, :2]), nodes(pose[:, 1, :, :2])
    gap = dist[r, c]
    minutes = active.sum() * STEP / 60
    row = {"minutes": minutes}
    for low, high in ((0, 6), (6, 12), (12, 20), (20, 99.5)):
        m = active & (gap >= low) & (gap < high)
        row[f"time with chaser {low}-{high:.0f} m %"] = 100 * m.sum() / active.sum()
        row[f"  runner speed {low}-{high:.0f} m"] = speed[:, 0][m].mean()
        row[f"  chaser speed {low}-{high:.0f} m"] = speed[:, 1][m].mean()
        row[f"  hard turn command {low}-{high:.0f} m %"] = 100 * (np.abs(cmd[..., 1])[m] > .4).mean()
    chases = caught = toward = away = turned = tunnel = fell = chaser_fell = 0
    length, reacted, ends, junctions, last_gap = [], [], {"in front": 0, "behind": 0, "side/still": 0}, [], []
    for g, game in enumerate(games):
        n = int(active[:, g].sum())
        x, rg, cg, gg = pose[:n, 0, g, 0], r[:n, g], c[:n, g], gap[:n, g]
        tunnel += (np.abs(np.diff(x)) > 30).sum()
        i = 0
        while i < n:
            if gg[i] >= START:
                i += 1
                continue
            j = i
            while j < n and gg[j] <= END:
                j += 1
            chases += 1
            length.append((j - i) * STEP)
            junctions.append(to_junction[rg[i]])
            end = j >= n
            caught += end and game["outcome"] == "caught"
            fell += end and game["outcome"] == "runner_fell"
            chaser_fell += end and game["outcome"] == "chaser_fell"
            if i >= 3:                                             # was the runner walking at the chaser when the chase began?
                before = dist[rg[i - 3], cg[i]] - dist[rg[i], cg[i]]
                if before >= 2:
                    toward += 1
                    later = rg[i:min(i + 6, n)]
                    moved = dist[later, cg[i]] - gg[i]              # distance to where the chaser was, after up to 4 s
                    turned += moved.max() >= 2
                else:
                    away += 1
            i = j + 1
        if game["outcome"] == "caught" and n > 8:                  # last 5 s before the catch
            own = dist[rg[n - 7], cg[n - 7]] - dist[rg[n - 1], cg[n - 7]]
            ends["in front" if own >= 2 else "behind" if own <= -2 else "side/still"] += 1
    row |= {"chases per minute": chases / minutes, "chase ends: caught %": 100 * caught / chases,
            "  runner fell %": 100 * fell / chases, "  chaser fell %": 100 * chaser_fell / chases,
            "chase length s (mean)": np.mean(length), "chase starts with runner walking at chaser %": 100 * toward / max(toward + away, 1),
            "  turned back within 4 s %": 100 * turned / max(toward, 1), "chase starts, m to a junction": np.mean(junctions),
            "tunnel trips per 10 min": 10 * tunnel / minutes, "catches per minute": sum(g["outcome"] == "caught" for g in games) / minutes}
    total = max(sum(ends.values()), 1)
    row |= {f"catch from {k}, per 100 min": 100 * v / minutes for k, v in ends.items()}
    row |= {f"catch from {k}, share %": 100 * v / total for k, v in ends.items()}
    return row


rows = [table(n) for n in sys.argv[1:]]
print(" " * 46 + "".join(f"{n[-22:]:>24s}" for n in sys.argv[1:]))
for key in rows[0]:
    print(f"{key:46s}" + "".join(f"{x[key]:24.2f}" for x in rows))
