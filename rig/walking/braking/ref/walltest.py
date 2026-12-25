# Do falls near walls come from touching the wall? Real walls with touch logging, or ghost walls.
import sys, numpy as np, torch
sys.path.insert(0, '.')
import brake_nav, env as clock_env, mujoco
ghost, rf, cf, out = sys.argv[1] == '1', sys.argv[2], sys.argv[3], sys.argv[4]
old = clock_env.Rig.__init__
def init(self, *a, **k):
    old(self, *a, **k)
    m = self.model
    ids = [i for i in range(m.ngeom) if 'wall' in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or '')]
    self.wall_ids = ids
    if ghost: m.geom_contype[ids] = 0; m.geom_conaffinity[ids] = 0
clock_env.Rig.__init__ = init
from maze_chase import *
from maze_dodge import DodgeBand, load_runner
from brake_nav import DEFAULT_CHECKPOINT
n, seed = 256, 9800
class Touch:
    def __init__(self, e):
        self.e, m = e, e.rig.model
        self.wall = torch.zeros(m.ngeom, dtype=torch.bool, device='cuda'); self.wall[e.rig.wall_ids] = True
        poles = set(int(p) for p in e.rig.poles)
        self.pole = torch.tensor([int(b) in poles for b in m.geom_bodyid], device='cuda')
        self.step, e.step = e.step, self.wrapped
        self.clear()
    def clear(self):
        self.flag = torch.zeros((2, n), dtype=torch.bool, device='cuda'); self.live = torch.ones(n, dtype=torch.bool, device='cuda')
    def wrapped(self, *a, **k):
        r = self.step(*a, **k); d = self.e.data
        self.live &= r[3]['fall_cause'] == 0
        c = int(wp.to_torch(d.nacon)[0]); g = wp.to_torch(d.contact.geom)[:c].long(); w = wp.to_torch(d.contact.worldid)[:c].long()
        dist = wp.to_torch(d.contact.dist)[:c]
        hit = self.wall[g].any(1) & (dist < 0) & self.live[w]
        pole = self.pole[g].any(1)
        self.flag[0, w[hit & pole]] = True; self.flag[1, w[hit & ~pole]] = True
        return r
torch.manual_seed(seed)
with torch.no_grad():
    R = load_runner(rf, 'cuda'); C = load_policy(cf, CHASER, 'cuda').eval()
    g = MazeChase(n, 'cuda', DEFAULT_CHECKPOINT, seed, 10); band = DodgeBand(R.on, R.off)
    print('walls', len(g.worlds[0].env.rig.wall_ids), 'ghost', ghost, flush=True)
    T = [Touch(w.env) for w in g.worlds]
    active = torch.ones(n, dtype=torch.bool, device='cuda'); outcome = torch.zeros(n, dtype=torch.long, device='cuda')
    A, SC, CA, TO, CM, PO = [], [], [], [], [], []
    while active.any():
        A.append(active.cpu().numpy()); PO.append(torch.stack([w.pose() for w in g.worlds]).cpu().numpy())
        for t in T: t.clear()
        obs = g.obs(); mode = band.advance(g); raw = (R(obs[RUNNER], mode), C.actor(obs[CHASER]))
        CM.append(torch.stack([command_from(a, r.history[:, 0], 0.)[0] for a, r in zip(raw, g.riders)]).cpu().numpy())
        rew, done, info = g.step(raw)
        SC.append(info['scrape'].cpu().numpy()); CA.append(info['causes'].cpu().numpy()); TO.append(torch.stack([t.flag for t in T]).cpu().numpy())
        fin = done & active; outcome[fin] = info['outcome'][fin]; active &= ~done
        if active.any(): g.reset(~active)
np.savez_compressed(out, active=np.array(A), scrape=np.array(SC), causes=np.array(CA), touch=np.array(TO), cmd=np.array(CM), pose=np.array(PO), outcome=outcome.cpu().numpy())
c = torch.bincount(outcome, minlength=6).float() / n * 100
print('ghost', ghost, dict(zip(OUTCOMES[1:], [round(x, 1) for x in c[1:].tolist()])), flush=True)
