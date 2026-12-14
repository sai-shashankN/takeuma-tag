"""Where does the walker lose (or gain) speed? Rimless-wheel check on the multi-step walker.

Rigid stilts behave like spokes of a rimless wheel: at each touchdown the body's angular velocity about the new tip
drops to omega+ = omega- * cos(dtheta), dtheta = angle between the two stilts at touchdown (McGeer 1990). This logs,
for every touchdown (catch), from substep data (2 ms):
  - step length, dtheta (sagittal angle between the stilts), predicted retained ratio cos(dtheta);
  - measured omega about the new tip 4 ms before and 20 ms after touchdown, and their ratio;
  - forward CoM speed at touchdown-, touchdown+20 ms (impact part), and at the next touchdown (stance part);
  - planted-stilt lean at touchdown, CoM height at touchdown and its rise over the next 300 ms.
Usage: python touchdown_loss.py best.json [best2.json ...] [--seeds 8] [--horizon 10]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def one(args):
    path, seed, horizon = args
    os.environ["MS_HORIZON"] = str(horizon)
    import step_frozen_plant as fp
    import step_multistep as ms
    import step_search_multistep as S
    ref, frozen = fp.load_inputs()
    params = json.loads(Path(path).read_text())["params"]
    x = np.array([params.get(n, ms.P.get(n, (S.SPACE[n][0] + S.SPACE[n][1]) / 2)) for n in S.NAMES])
    p = S.to_params(x)
    p["horizon_s"] = horizon
    rows = []

    class Logged(ms.MultiStep):
        def observe_substep(self, data, dt):
            com = data.subtree_com[1].copy()
            v = data.cvel[1][3:].copy() if False else None
            tips = [data.geom_xpos[ref.tip[s]].copy() for s in range(2)]
            axes = [data.xmat[ref.pole[s]].reshape(3, 3)[:, 2].copy() for s in range(2)]
            rows.append((float(data.time), com, tips, axes))
            parent = getattr(super(), "observe_substep", None)
            if parent is not None:
                parent(data, dt)

    r, trace = ms.run(ref, frozen, seed, p, record=True, controller=Logged)
    t = np.array([a for a, *_ in rows])
    com = np.array([c for _, c, _, _ in rows])
    tips = np.array([tp for _, _, tp, _ in rows])            # (n, 2, 3)
    axes = np.array([ax for *_, ax in rows])
    dt = np.gradient(t)
    vcom = np.gradient(com, axis=0) / np.maximum(dt, 1e-6)[:, None]
    grounded = tips[:, :, 2] < .03
    events = []
    for s in range(2):
        down = np.flatnonzero(grounded[1:, s] & ~grounded[:-1, s]) + 1
        events += [(int(k), s) for k in down if t[k] > .3]
    events.sort()
    out = []

    def omega(k, s):
        rel = com[k] - tips[k, s]
        return float((rel[2] * vcom[k, 0] - rel[0] * vcom[k, 2]) / (rel[0] ** 2 + rel[2] ** 2))

    pitch = lambda ax: float(np.degrees(np.arctan2(ax[0], ax[2])))     # + = top ahead of tip (leaning forward)
    for i, (k, s) in enumerate(events):
        o = 1 - s
        kb = max(k - 2, 0)
        ka = min(k + 10, len(t) - 1)
        kn = events[i + 1][0] if i + 1 < len(events) else None
        dth = abs(pitch(axes[k, s]) - pitch(axes[k, o]))
        k3 = min(k + 150, len(t) - 1)
        out.append(dict(t=round(float(t[k]), 3), side=s, step_m=round(float(tips[k, s, 0] - tips[k, o, 0]), 3),
                        dtheta_deg=round(dth, 1), predicted_ratio=round(float(np.cos(np.radians(dth))), 3),
                        omega_before=round(omega(kb, s), 3), omega_after=round(omega(ka, s), 3),
                        vx_before=round(float(vcom[kb, 0]), 3), vx_after=round(float(vcom[ka, 0]), 3),
                        vx_next=round(float(vcom[max(kn - 2, 0), 0]), 3) if kn else None,
                        lean_td_deg=round(-pitch(axes[k, s]), 1),
                        com_z_td=round(float(com[k, 2]), 3), com_rise_300ms=round(float(com[k3:k + 151, 2].max() - com[k, 2]), 3)
                        if k3 > k else None))
    return dict(params=str(path), seed=seed, catches=r.get("n_steps", len(getattr(r, "steps", []))) if isinstance(r, dict) else None,
                fell=r.get("fell") if isinstance(r, dict) else None, end_s=r.get("end_s") if isinstance(r, dict) else None,
                touchdowns=out)


def summary(runs):
    td = [e for r in runs for e in r["touchdowns"] if e["omega_before"] > .05]
    ratio = np.array([e["omega_after"] / e["omega_before"] for e in td])
    pred = np.array([e["predicted_ratio"] for e in td])
    imp = np.array([e["vx_after"] - e["vx_before"] for e in td])
    st = np.array([e["vx_next"] - e["vx_after"] for e in td if e["vx_next"] is not None])
    return dict(touchdowns=len(td), mean_catches=float(np.mean([r["catches"] or 0 for r in runs])),
                measured_ratio_median=float(np.median(ratio)) if len(td) else None,
                predicted_ratio_median=float(np.median(pred)) if len(td) else None,
                dvx_at_touchdown_mean=float(imp.mean()) if len(td) else None,
                dvx_over_stance_mean=float(st.mean()) if len(st) else None,
                frac_steps_braking_in_stance=float((st < 0).mean()) if len(st) else None,
                dtheta_median_deg=float(np.median([e["dtheta_deg"] for e in td])) if td else None,
                step_median_m=float(np.median([e["step_m"] for e in td])) if td else None,
                lean_td_median_deg=float(np.median([e["lean_td_deg"] for e in td])) if td else None,
                com_rise_median_m=float(np.median([e["com_rise_300ms"] for e in td if e["com_rise_300ms"] is not None])) if td else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("params", nargs="+")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--horizon", type=float, default=10.)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(HERE / "touchdown-loss.json"))
    a = ap.parse_args()
    from multiprocessing import get_context
    jobs = [(p, s, a.horizon) for p in a.params for s in range(a.seeds)]
    with get_context("spawn").Pool(a.workers) as pool:
        runs = pool.map(one, jobs)
    res = {}
    for p in a.params:
        rr = [r for r in runs if r["params"] == p]
        res[p] = dict(summary=summary(rr), runs=rr)
        print(p, json.dumps(res[p]["summary"], indent=None))
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
