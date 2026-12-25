"""Falls on held-out maze starts, new walker against the current one (8 tries each, same noise).
Usage: held_report.py OLD.npz NEW.npz (both written by walker_compare.py screen on the same starts)"""
import sys
import numpy as np
x, y = np.load(sys.argv[1]), np.load(sys.argv[2])
assert np.array_equal(x["game_id"], y["game_id"]) and np.array_equal(x["kind"], y["kind"]), "different starts"
rng = np.random.default_rng(0)
for k in ("plain", "touch", "fall"):
    m = x["kind"] == k
    f, g = x["fall_share"][m], y["fall_share"][m]
    _, i = np.unique(x["game_id"][m], return_inverse=True); c = np.bincount(i); D = np.bincount(i, g - f)
    pick = rng.integers(len(c), size=(4000, len(c)))
    lo, hi = np.percentile(D[pick].sum(1) / c[pick].sum(1), (2.5, 97.5))
    print("  %-6s now %.1f%% new %.1f%% change %+.1f (95%% %+.1f to %+.1f)" % (k, 100*f.mean(), 100*g.mean(), 100*(g-f).mean(), 100*lo, 100*hi))
