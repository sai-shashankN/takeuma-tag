"""Open floor, no walls or chaser: does the walker fall when it switches turning side at speed?

Usage: python side_switch_probe.py [WALKER.pt] (default: the current maze walker). The turn column is the mean turn rate
reached in the third decision by riders still up, in the ordered direction, so a walker that just stops turning shows."""
import math
import sys
import torch
from brake_nav import WalkerWorld
from types import SimpleNamespace
from walker_bank import set_game_pushes

# lead turn, then three decisions (v, w); w is mirrored at random
CASES = {"1.0 straight": (0., ((1., 0.),) * 3), "1.0 keep turning 0.4": (.4, ((1., .4),) * 3),
         "1.0 switch +0.4 to -0.4": (.4, ((1., -.4),) * 3), "1.0 switch via 0": (.4, ((1., 0.), (1., -.4), (1., -.4))),
         "slow to 0.6 while switching": (.4, ((.6, -.4),) * 3), "1.0 zigzag every decision": (.4, ((1., -.4), (1., .4), (1., -.4)))}
N, ROUNDS, LEAD = 4096, 6, 6
world = WalkerWorld(N, "cuda:0", sys.argv[1] if len(sys.argv) > 1 else "walkers/maze-walker-1.pt", 77)
set_game_pushes(SimpleNamespace(worlds=[world]), False)   # games are played without shoves
group = torch.arange(N, device=world.dev) % len(CASES)
plans = world.motion().new_tensor([c[1] for c in CASES.values()])              # case, decision, (v, w)
lead = world.motion().new_tensor([c[0] for c in CASES.values()])
falls = torch.zeros(len(CASES)); tried = torch.zeros(len(CASES)); turn = torch.zeros(len(CASES)); speed = torch.zeros(len(CASES)); up = torch.zeros(len(CASES))
for _ in range(ROUNDS):
    world.reset(torch.ones(N, dtype=torch.bool, device=world.dev))
    side = torch.where(torch.rand(N, device=world.dev) < .5, 1., -1.)
    alive = torch.ones(N, dtype=torch.bool, device=world.dev)
    for i in range(LEAD):                                            # reach speed first
        command = torch.zeros(N, 2, device=world.dev); command[:, 0] = min(1., .4 + .15 * i)
        if i >= LEAD - 2: command[:, 1] = lead[group] * side
        cause, _, motion = world.cycle(command); alive &= cause == 0
    alive &= (motion[:, 0] > .6) & (world.pose()[:, :2].abs().amax(-1) < world.arena_half - 5.)   # no wall within reach
    fell = torch.zeros_like(alive)
    for i in range(3):
        command = plans[group, i].clone(); command[:, 1] *= side
        cause, _, motion = world.cycle(command); fell |= alive & (cause != 0)
    sign = torch.sign(plans[group, 2, 1] * side)
    for g in range(len(CASES)):
        ok = alive & ~fell & (group == g)
        turn[g] += (motion[ok, 1] * sign[ok]).sum().cpu(); speed[g] += motion[ok, 0].sum().cpu(); up[g] += ok.sum().cpu()
        falls[g] += (fell & (group == g)).sum().cpu(); tried[g] += (alive & (group == g)).sum().cpu()
for name, k, n, w, v in zip(CASES, falls.tolist(), tried.tolist(), (turn / up).tolist(), (speed / up).tolist()):
    p = k / max(n, 1); s = 1.96 * math.sqrt(p * (1 - p) / max(n, 1))
    print(f"{name:26s} {int(k):4d} falls in {int(n):5d} tries = {100 * p:5.2f}% (+-{100 * s:.2f})  turn {w:.2f}  speed {v:.2f}")
