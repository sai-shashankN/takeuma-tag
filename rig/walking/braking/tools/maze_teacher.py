"""Scripted corridor follower for the maze: aim at the centre of the next cell on the BFS path to the nearest live
point, turn toward it, slow down when the heading error is large. Used to check the walker can drive the maze, and
as a teacher for behaviour cloning."""
import math
import sys
import torch
from brake_nav import DEFAULT_CHECKPOINT, SPEED_RANGE, TURN_LIMIT, wrap


def teacher_raw(game, v_fast=0.9, v_slow=0.25, gain=1.5):
    g = game.grid
    pose = game.world.pose()
    xy, yaw = pose[:, :2], pose[:, 2]
    _, nodes, _ = g.rider_cells(xy)
    dist = game.point_distances(nodes)
    target = dist.argmin(-1)
    step = g.first_t[nodes, target]                       # 0-3 direction, 4 = already in the point's cell
    here = g.centres_t[nodes]
    vec = g.vectors[step.clamp_max(3)]
    aim = torch.where((step == 4)[:, None], g.point_xy_t[target], here + vec * g.cell)
    d = aim - xy
    d[:, 0] = torch.where(d[:, 0] > g.half_x, d[:, 0] - 2 * g.half_x, d[:, 0])   # tunnel
    d[:, 0] = torch.where(d[:, 0] < -g.half_x, d[:, 0] + 2 * g.half_x, d[:, 0])
    err = wrap(torch.atan2(d[:, 1], d[:, 0]) - yaw)
    w = (gain * err).clamp(-TURN_LIMIT, TURN_LIMIT)
    # smooth: full speed when aligned, linearly down to 0 at 1.2 rad error
    v = v_fast * (1 - err.abs() / 1.2).clamp(0., 1.) ** 1.5
    lo, hi = SPEED_RANGE
    u0 = (2 * (v - lo) / (hi - lo) - 1).clamp(-0.999, 0.999)
    u1 = (w / TURN_LIMIT).clamp(-0.999, 0.999)
    return torch.stack((u0.atanh(), u1.atanh()), -1)


if __name__ == "__main__":
    from maze_nav import MazeGame
    dev, n, k, fast = sys.argv[1], 256, int(sys.argv[2]), float(sys.argv[3])
    gain = float(sys.argv[4]) if len(sys.argv) > 4 else 1.5
    game = MazeGame(n, dev, DEFAULT_CHECKPOINT, 0, k)
    stats = dict(games=0, complete=0, fell=0, trunc=0, points=0)
    causes = {}
    cycles = 0
    for t in range(150):
        cycles += n
        _, done, info = game.step(teacher_raw(game, v_fast=fast, gain=gain))
        stats["points"] += int((info["collected_at"] <= game.steps).sum())
        for key, m in (("complete", info["complete"]), ("fell", info["cause"] != 0), ("trunc", info["truncated"])):
            stats[key] += int(m.sum())
        for c in info["cause"][info["cause"] != 0].tolist():
            causes[c] = causes.get(c, 0) + 1
        stats["games"] += int(done.sum())
        if done.any():
            game.reset(done)
    print(f"K={k} v_fast={fast} gain={gain}: falls per 10 min of walking %.2f, points per min %.2f |" % (
        stats["fell"] / (cycles * 0.8 / 600), stats["points"] / (cycles * 0.8 / 60)), stats, "fall causes", causes, "points/game %.2f" % (stats["points"] / max(stats["games"], 1)), flush=True)
