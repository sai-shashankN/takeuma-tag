"""Can v4 sway sideways with both caps planted and both shoes seated? Kinematic nullspace check at the mount."""
import numpy as np, mujoco
import v4_rig
rig, q, u, _ = v4_rig.mounted()
m, d = rig.m, rig.d
shoe_b = [m.geom_bodyid[g] for g in rig.shoes]; peg_b = [m.geom_bodyid[g] for g in rig.pads]

def feats(pose):
    d.qpos[:] = pose; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
    out = [rig.cap_points().ravel()]
    for s, p in zip(shoe_b, peg_b):
        R = d.xmat[p].reshape(3, 3)
        out.append(R.T @ (d.xpos[s] - d.xpos[p]))
        rel = R.T @ d.xmat[s].reshape(3, 3)
        out.append([rel[1, 2], rel[0, 2], rel[0, 1]])
    return np.concatenate(out), d.subtree_com[0].copy()

def jac():
    base, _ = feats(q); J = np.zeros((len(base), m.nv)); C = np.zeros((3, m.nv))
    for i in range(m.nv):
        a, b = q.copy(), q.copy(); st = np.zeros(m.nv); st[i] = 1e-6
        mujoco.mj_integratePos(m, a, st, 1.); mujoco.mj_integratePos(m, b, -st, 1.)
        fa, ca = feats(a); fb, cb = feats(b); J[:, i] = (fa - fb) / 2e-6; C[:, i] = (ca - cb) / 2e-6
    return J, C
J, C = jac()
U, S, Vt = np.linalg.svd(J); rank = int((S > 1e-6 * S[0]).sum()); N = Vt[rank:].T
print("constraints", J.shape[0], "rank", rank, "nullspace dim", N.shape[1])
g = C[1] @ N
print("CoM-y gain of nullspace (m per unit):", np.round(np.abs(g).max(), 4))
v = N @ g / np.linalg.norm(g) ** 2 * .01   # motion giving +10 mm CoM y
dof_names = []
for j in range(m.njnt):
    n = m.joint(j).name; k = {0: 6, 1: 3, 2: 1, 3: 1}[m.jnt_type[j]]
    dof_names += [f"{n}[{i}]" for i in range(k)] if k > 1 else [n]
order = np.argsort(-np.abs(v))[:10]
print("per 10 mm CoM-y, largest joint moves:")
for i in order:
    print(f"  {dof_names[i]:28s} {v[i]*1000:8.2f} mrad|mm")
