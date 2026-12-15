"""Test a navigator on the real walker physics: fixed start/goal pairs, success, time to goal, falls, paths.

python rig/walking/tag/nav_eval.py runs/NAME/navigator.pt [--checkpoint WALKER.pt] [--cases 16]
Writes runs/NAME/eval.json, runs/NAME/paths.png and runs/NAME/case-K.qpos.npz (replayable / GIF-able).
"""
import argparse
import json
import math
from multiprocessing import Pool
from pathlib import Path

import os

import numpy as np

HERE = Path(__file__).resolve().parent
# The tag arena: the same rider in a 32 x 32 m floor closed by walls.
os.environ.setdefault("TAKEUMA_MODEL", str(HERE.parents[1] / "takeuma_v4.2-arena.xml"))
from nav_train import SAFE_HALF  # noqa: E402


def cases(n, seed=123, far=3.5):
    """Starts anywhere in the arena (walls included in the picture), goals 1 m to `far` away."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        start = rng.uniform(-(SAFE_HALF - .5), SAFE_HALF - .5, 2)
        head = rng.uniform(-math.pi, math.pi)
        r, ang = rng.uniform(1., far), rng.uniform(-math.pi, math.pi)
        goal = start + r * np.array([math.cos(ang), math.sin(ang)])
        if np.all(np.abs(goal) <= SAFE_HALF):
            out.append((start.tolist(), head, goal.tolist()))
    return out


def runner_setup(n, seed=321):
    """Stage 2 runner per case: mode cycles still/straight/wander/flee, speed 0.1-0.4 m/s, random direction."""
    rng = np.random.default_rng(seed)
    return [(k % 4, 0. if k % 4 == 0 else float(rng.uniform(.1, .4)), float(rng.uniform(-math.pi, math.pi)))
            for k in range(n)]


def run_case(args):
    k, (start, head, goal), nav_path, walker_ckpt, runner, sd = args
    import torch
    torch.set_num_threads(1)
    from nav_train import ActorCritic, CYCLE_S, EPISODE_CYCLES, GOAL_RADIUS, obs_from, scale_action, limit_turn_change
    from walker import Walker
    saved = torch.load(nav_path, map_location="cpu", weights_only=True)
    net = ActorCritic()
    net.actor.load_state_dict(saved["actor"])
    walker = Walker(walker_ckpt, start_xy=start, start_heading=head, pushes=True, seed=k + sd) if walker_ckpt \
        else Walker(start_xy=start, start_heading=head, pushes=True, seed=k + sd)
    from nav_train import move_runner
    goal_t = torch.tensor([goal], dtype=torch.float32)
    mode, rspd, rang = runner if runner else (0, 0., 0.)
    mode_t = torch.tensor([mode])
    vel_t = torch.tensor([[rspd * math.cos(rang), rspd * math.sin(rang)]], dtype=torch.float32)
    rg = torch.Generator().manual_seed(1000 + k + sd)
    runner_path = [tuple(goal)]
    last = torch.zeros(1, 2)
    path, v_meas, w_meas = [walker.pose()], 0., 0.
    cmds = []
    result = "timeout"
    for c in range(EPISODE_CYCLES):
        x, y, h = path[-1]
        goal = goal_t[0].tolist()
        if math.dist((x, y), goal) < GOAL_RADIUS:
            result = "reached"
            break
        state = torch.tensor([[x, y, h, v_meas, w_meas]], dtype=torch.float32)
        with torch.no_grad():
            cmd, unit = scale_action(net.actor(obs_from(state, goal_t, vel_t, last)))
        last = unit
        cmd = limit_turn_change(cmd, torch.tensor([cmds[-1] if cmds else (0., 0.)]))
        walker.command(float(cmd[0, 0]), float(cmd[0, 1]))
        cmds.append((round(float(cmd[0, 0]), 2), round(float(cmd[0, 1]), 2)))
        ok = walker.cycle(record=True)
        x1, y1, h1 = walker.pose()
        v_meas = ((x1 - x) * math.cos(h) + (y1 - y) * math.sin(h)) / CYCLE_S
        w_meas = math.atan2(math.sin(h1 - h), math.cos(h1 - h)) / CYCLE_S
        path.append((x1, y1, h1))
        if runner:
            goal_t, vel_t = move_runner(goal_t, vel_t, mode_t, torch.tensor([[x1, y1]], dtype=torch.float32),
                                        lambda n: torch.rand(n, generator=rg), lambda n: torch.randn(n, generator=rg))
            runner_path.append(tuple(goal_t[0].tolist()))
        if not ok:
            result = "fell"
            break
        if walker.world.floor_end:
            result = "floor_edge"
            break
    else:
        x, y, _ = path[-1]
        goal = goal_t[0].tolist()
        if math.dist((x, y), goal) < GOAL_RADIUS:
            result = "reached"
    t = (len(path) - 1) * CYCLE_S
    q = np.array([f["q"] for f in walker.frames]) if walker.frames else np.zeros((0,))
    straight = math.dist(start, goal)
    length = sum(math.dist(path[i][:2], path[i + 1][:2]) for i in range(len(path) - 1))
    return dict(case=k, start=start, start_heading=head, goal=goal, result=result, time_s=t,
                straight_line_m=straight, path_m=length,
                final_dist_m=math.dist(path[-1][:2], goal), path=path, commands=cmds, runner_path=runner_path,
                runner_mode=["still", "straight", "wander", "flee"][mode], runner_speed=rspd,
                fall_cause=int(getattr(walker.world, 'cause', 0))), q


def plot(rows, out):
    from PIL import Image, ImageDraw
    from nav_train import ARENA_HALF
    S, pad = 640, 20
    scale = (S - 2 * pad) / (2 * ARENA_HALF)

    def px(x, y):
        return pad + (x + ARENA_HALF) * scale, S - (pad + (y + ARENA_HALF) * scale)
    img = Image.new("RGB", (S, S), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([px(-ARENA_HALF, ARENA_HALF), px(ARENA_HALF, -ARENA_HALF)], outline="#a76", width=3)
    colors = {"reached": "#2a7", "fell": "#d33", "timeout": "#e90", "floor_edge": "#a5c"}
    for r in rows:
        pts = [px(p[0], p[1]) for p in r["path"]]
        col = colors.get(r["result"], "#333")
        if len(pts) > 1:
            d.line(pts, fill=col, width=3)
        sx, sy = pts[0]
        h = r["start_heading"]
        d.ellipse([sx - 4, sy - 4, sx + 4, sy + 4], fill="#333")
        d.line([sx, sy, sx + 14 * math.cos(h), sy - 14 * math.sin(h)], fill="#333", width=2)
        rp = [px(p[0], p[1]) for p in r.get("runner_path", [])]
        if len(rp) > 1:
            d.line(rp, fill="#88a", width=1)
        gx, gy = px(*r["goal"])
        rad = .3 * scale
        d.ellipse([gx - rad, gy - rad, gx + rad, gy + rad], outline=col, width=2)
        d.text((gx + rad + 2, gy - 6), str(r["case"]), fill="#333")
    d.text((pad, 2), "start dot + heading tick, goal circle (0.3 m); green reached, red fell, orange timeout",
           fill="#333")
    img.save(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("navigator")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--cases", type=int, default=16)
    p.add_argument("--moving", action="store_true", help="stage 2: the goal is a scripted runner")
    p.add_argument("--seed", type=int, default=0, help="offset for all case seeds (0 = the standard test)")
    p.add_argument("--out", default=None, help="folder for results (default: next to the navigator)")
    a = p.parse_args()
    nav = Path(a.navigator).resolve()
    out = Path(a.out).resolve() if a.out else nav.parent
    out.mkdir(parents=True, exist_ok=True)
    with Pool(min(a.cases, 30)) as pool:
        res = pool.map(run_case, [(k, c, str(nav), a.checkpoint, rn, a.seed) for (k, c), rn in
                                       zip(enumerate(cases(a.cases, seed=123 + a.seed, far=5. if a.moving else 3.5)), runner_setup(a.cases, seed=321 + a.seed) if a.moving
                                           else [None] * a.cases)])
    rows = [r for r, _ in res]
    for r, q in res:
        if len(q):
            np.savez_compressed(out / f"case-{r['case']}.qpos.npz", qpos=q,
                                t=np.arange(len(q)) * .002 * 10)
    plot(rows, out / "paths.png")
    summary = dict(reached=sum(r["result"] == "reached" for r in rows), cases=len(rows),
                   fell=sum(r["result"] == "fell" for r in rows),
                   timeout=sum(r["result"] == "timeout" for r in rows),
                   floor_edge=sum(r["result"] == "floor_edge" for r in rows),
                   mean_time_reached_s=float(np.mean([r["time_s"] for r in rows if r["result"] == "reached"] or [0])),
                   mean_path_over_straight=float(np.mean([r["path_m"] / r["straight_line_m"] for r in rows
                                                          if r["result"] == "reached"] or [0])))
    (out / "eval.json").write_text(json.dumps(dict(summary=summary, cases=[{k: v for k, v in r.items()
                                                                               if k not in ("path", "runner_path")} for r in rows]),
                                                     indent=1))
    print(json.dumps(summary, indent=1))
    for r in rows:
        print(f"case {r['case']:2d} {r['result']:10s} t {r['time_s']:5.1f}s  straight {r['straight_line_m']:.1f} m "
              f"path {r['path_m']:.1f} m  final {r['final_dist_m']:.2f} m")


if __name__ == "__main__":
    main()
