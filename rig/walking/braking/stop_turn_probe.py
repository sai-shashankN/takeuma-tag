"""Open floor, no walls or chaser: does the walker fall when told to stop dead while turning hard?"""
import math
import sys
import torch
from brake_nav import WalkerWorld
from types import SimpleNamespace
from walker_bank import set_game_pushes

CASES = {"keep 1.0, straight": ((1., 0.),) * 3, "keep 1.0, full turn": ((1., .6),) * 3,
         "stop dead, straight": ((.1, 0.),) * 3, "stop dead, full turn": ((.1, .6),) * 3,
         "stop in steps, full turn": ((.7, .6), (.4, .6), (.1, .6))}
N, ROUNDS, LEAD = 4096, 5, 6
world = WalkerWorld(N, "cuda:0", sys.argv[1] if len(sys.argv) > 1 else "walkers/maze-walker-1.pt", 77)
set_game_pushes(SimpleNamespace(worlds=[world]), False)   # games are played without shoves
group = torch.arange(N, device=world.dev) % len(CASES)
plans = world.motion().new_tensor(list(CASES.values()))              # case, decision, (v, w)
falls = torch.zeros(len(CASES)); tried = torch.zeros(len(CASES))
for _ in range(ROUNDS):
    world.reset(torch.ones(N, dtype=torch.bool, device=world.dev))
    side = torch.where(torch.rand(N, device=world.dev) < .5, 1., -1.)
    alive = torch.ones(N, dtype=torch.bool, device=world.dev)
    for i in range(LEAD):                                            # reach speed first
        command = torch.zeros(N, 2, device=world.dev); command[:, 0] = min(1., .4 + .15 * i)
        cause, _, motion = world.cycle(command); alive &= cause == 0
    alive &= (motion[:, 0] > .6) & (world.pose()[:, :2].abs().amax(-1) < world.arena_half - 5.)   # no wall within reach
    fell = torch.zeros_like(alive)
    for i in range(3):
        command = plans[group, i].clone(); command[:, 1] *= side
        cause, _, _ = world.cycle(command); fell |= alive & (cause != 0)
    for g in range(len(CASES)):
        falls[g] += (fell & (group == g)).sum().cpu(); tried[g] += (alive & (group == g)).sum().cpu()
for name, k, n in zip(CASES, falls.tolist(), tried.tolist()):
    p = k / max(n, 1); s = 1.96 * math.sqrt(p * (1 - p) / max(n, 1))
    print(f"{name:26s} {int(k):4d} falls in {int(n):5d} tries = {100 * p:5.2f}% (+-{100 * s:.2f})")
