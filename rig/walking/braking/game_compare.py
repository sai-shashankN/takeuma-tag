"""Compare outcomes of two sets of games, per minute played. Usage: game_compare.py BEFORE AFTER [AFTER ...]"""
import json, math, sys
from collections import Counter
def games(n): return json.load(open(f"runs/{n}/eval.json"))["games"]
A = games(sys.argv[1]); ma = sum(x["time_s"] for x in A) / 60; ca = Counter(x["outcome"] for x in A)
for n in sys.argv[2:]:
    B = games(n); mb = sum(x["time_s"] for x in B) / 60; cb = Counter(x["outcome"] for x in B)
    print(f"{sys.argv[1]} -> {n}: {len(A)} and {len(B)} games, {ma:.0f} and {mb:.0f} min")
    for k in ("caught", "completed", "runner_fell", "chaser_fell", "timeout"):
        a, b = ca[k], cb[k]; r = (b / mb) / (max(a, 1) / ma); e = math.exp(1.96 * math.sqrt(1 / max(a, 1) + 1 / max(b, 1)))
        print(f"  {k:12s} {100*a/len(A):5.1f} -> {100*b/len(B):5.1f}%   per minute x{r:.2f} ({r/e:.2f}-{r*e:.2f})")
