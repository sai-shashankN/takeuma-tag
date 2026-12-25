#!/usr/bin/env bash
# Fresh-seed check of a retrained runner against its starting version: the usual chaser, one outside its practice pool, and the guide.
# Usage: runner-check.sh NAME LABEL WALKER
source "$(dirname "$(realpath "$0")")/../gpu-env.sh"
P=../../../.venv/bin/python
N=${1:?run}; L=${2:?label}; W=${3:?walker}
declare -A R=([start]=runs/$N/runner-phase-a.pt [$L]=runs/$N/runner-$(printf %06d $L).pt)
ev() { [ -f runs/$1/eval.json ] || $P -u maze_chase_eval.py --points 10 --walker $W --pushes off --name "$@" || echo "FAILED $1"; }
for c in 1025 550; do
  for r in start $L; do ev $N-$r--fresh-c$c --runner ${R[$r]} --chaser runs/maze-chase1/chaser-$(printf %06d $c).pt --episodes 512 --seed 9003 & done
  wait
done
ev $N-$L--vs-guide --runner ${R[$L]} --chaser guide --episodes 256 --seed 9001
echo CHECK-DONE
