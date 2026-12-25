"""Were riders at a wall when they fell? Usage: fall_walls.py NAME [NAME ...] (runs with tracks.npz)"""
import json, sys
import mujoco, numpy as np
from brake_nav import run_path
from maze_chase import MODEL
m = mujoco.MjModel.from_xml_path(str(MODEL)); d = mujoco.MjData(m); mujoco.mj_kinematics(m, d)
W = [i for i in range(m.ngeom) if "wall" in m.geom(i).name and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX]
C, H, R = d.geom_xpos[W][:, :2], m.geom_size[W][:, :2], d.geom_xmat[W].reshape(-1, 3, 3)[:, :2, :2]
def clearance(xy):   # metres from the rider's middle to the nearest wall face
    out = np.empty(len(xy))
    for a in range(0, len(xy), 20000):
        q = np.abs(np.einsum("nwi,wij->nwj", xy[a:a+20000, None] - C[None], R)) - H[None]
        out[a:a+20000] = np.linalg.norm(np.maximum(q, 0), axis=-1).min(1)
    return out
print(len(W), "walls"); B = (0, .3, .5, .7, 1., 1.5, 9)
for n in sys.argv[1:]:
    G = json.loads((run_path(n) / "eval.json").read_text())["games"]; t = np.load(run_path(n) / "tracks.npz"); act = t["active"]; last = act.sum(0) - 1; M = act.sum() * .8 / 60
    for s, who in enumerate(("runner", "chaser")):
        f = np.flatnonzero([g["outcome"] == who + "_fell" for g in G])
        # place where the last decision started: one row earlier; the last row can already be the fall itself
        at, before = clearance(t["pose"][last[f], s, f, :2]), clearance(t["pose"][np.maximum(last[f] - 1, 0), s, f, :2])
        pick = np.random.default_rng(0).choice(act.sum(), min(60000, act.sum()), replace=False); allc = clearance(t["pose"][:, s, :, :2][act][pick])
        print(f"{n} {who}: {len(f)} falls ({len(f)/M:.4f}/min)")
        for lo, hi in zip(B, B[1:]):
            share = ((allc >= lo) & (allc < hi)).mean(); k = ((at >= lo) & (at < hi)).sum(); k0 = ((before >= lo) & (before < hi)).sum()
            print(f"   {lo:>3} to {hi:<3} m from a wall: time {100*share:5.1f}%  at the fall {100*k/len(f):5.1f}%  one decision before {100*k0/len(f):5.1f}%")
