"""Compare a fine-tuned walker with the original: old open floor, and held-out maze moments (8 tries each, with the
same noise and shoves). Usage: tune_report.py RUN-SNAPSHOT"""
import json, sys
import numpy as np
n = sys.argv[1]
print(n)
a, b = json.load(open(f"runs/{n}-open/result.json"))["walkers"]
for part in ("all", "fast", "turning"):
    print("  open %-8s" % part, " | ".join("%s falls %d speed err %.4f turn err %.4f" % (
        who, *(w["all_steps"][part][k] for k in ("falls", "speed_mae", "turn_rate_mae"))) for who, w in (("old", a), ("new", b))))
x, y = np.load("runs/bank/held-out-screened.npz"), np.load(f"runs/bank/{n}-held.npz")
rng = np.random.default_rng(0)
for k in ("plain", "touch", "fall"):
    m = x["kind"] == k
    f, g, game = x["fall_share"][m], y["fall_share"][m], x["game_id"][m]
    _, i = np.unique(game, return_inverse=True); c = np.bincount(i); D = np.bincount(i, g - f)
    pick = rng.integers(len(c), size=(4000, len(c)))
    lo, hi = np.percentile(D[pick].sum(1) / c[pick].sum(1), (2.5, 97.5))
    print("  maze %-6s old %.1f%% new %.1f%% change %+.1f (95%% %+.1f to %+.1f)" % (k, 100*f.mean(), 100*g.mean(), 100*(g-f).mean(), 100*lo, 100*hi))
