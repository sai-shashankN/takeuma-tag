#!/usr/bin/env bash
# Full maze games for walkers, same navigators, points and seed each time. Usage: walker-games.sh NAME=CHECKPOINT ...
source "$(dirname "$(realpath "$0")")/../gpu-env.sh"
P=../../../.venv/bin/python
for j in "$@"; do n=${j%%=*}; w=${j#*=}
  [ -f runs/$n--games/eval.json ] || $P -u maze_chase_eval.py --points 10 --seed 9001 --pushes on --episodes 512 --record 2 --walker $w \
    --runner runs/maze-duo1/runner-000100.pt --chaser runs/maze-chase1/chaser-001025.pt --name $n--games || echo "FAILED $n"
done
echo ALL-DONE
