#!/usr/bin/env bash
# Full maze games without random shoves, seed 9002. Usage: walker-games-off.sh NAME=CHECKPOINT ...
source "$(dirname "$(realpath "$0")")/../gpu-env.sh"
P=../../../.venv/bin/python
for j in "$@"; do n=${j%%=*}; w=${j#*=}
  [ -f runs/$n--games-off/eval.json ] || $P -u maze_chase_eval.py --points 10 --seed 9002 --episodes 512 --pushes off --walker $w \
    --runner runs/maze-duo1/runner-000100.pt --chaser runs/maze-chase1/chaser-001025.pt --name $n--games-off || echo "FAILED $n"
done
echo ALL-DONE
