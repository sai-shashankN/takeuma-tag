"""Zero-shot a lift policy with the periodic LQR scaled by alpha inside the lift window (LIFT_LQR_ALPHA).
python sweep_lqr_alpha.py policy.zip out.json  -> runs alphas x seed chunks in parallel processes."""
import json, os, sys, subprocess
from pathlib import Path

ALPHAS = [float(x) for x in os.environ.get("SWEEP_ALPHAS", "1,0.5,0.25").split(",")]
CHUNKS = 4

def worker(policy, alpha, chunk, out):
    import numpy as np
    from stable_baselines3 import PPO
    from lift_env import LiftEnvV7
    from lift_v7_rules import VALIDATION_SEEDS
    model = PPO.load(policy, device="cpu"); env = LiftEnvV7(); width = model.observation_space.shape[0]
    rows = []
    for seed in VALIDATION_SEEDS[chunk::CHUNKS]:
        obs, _ = env.reset(seed=seed)
        while True:
            a, _ = model.predict(obs[:width], deterministic=True)
            obs, r, done, trunc, info = env.step(a)
            if done or trunc:
                rows.append({"seed": seed, "replanted": bool(info["replanted"]), "success": bool(info["is_success"]),
                             "fell": bool(info["fell"]), "hold_s": env.task.best_hold_ticks * env.task.period})
                break
    Path(out).write_text(json.dumps(rows))

if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        worker(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]); sys.exit()
    policy, out = sys.argv[1], Path(sys.argv[2]); tmp = out.with_suffix(".parts"); tmp.mkdir(exist_ok=True)
    procs = []
    for alpha in ALPHAS:
        for c in range(CHUNKS):
            env = dict(os.environ, LIFT_LQR_ALPHA=str(alpha))
            procs.append(subprocess.Popen([sys.executable, __file__, "--worker", policy, str(alpha), str(c),
                                           str(tmp / f"a{alpha}-c{c}.json")], env=env))
    for p in procs: p.wait()
    summary = {}
    for alpha in ALPHAS:
        rows = sum((json.loads((tmp / f"a{alpha}-c{c}.json").read_text()) for c in range(CHUNKS)), [])
        holds = sorted(r["hold_s"] for r in rows)
        summary[str(alpha)] = {"n": len(rows), "replants": sum(r["replanted"] for r in rows),
                               "full": sum(r["success"] for r in rows), "falls": sum(r["fell"] for r in rows),
                               "hold_median_s": holds[len(holds) // 2], "hold_max_s": holds[-1], "rows": rows}
        print(alpha, {k: v for k, v in summary[str(alpha)].items() if k != "rows"})
    out.write_text(json.dumps(summary, indent=1))
