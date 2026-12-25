#!/usr/bin/env bash
# After the games in progress: same full maze games on an unused seed, original against the candidate(s).
# Usage: walker-games-fresh.sh NAME=CHECKPOINT ...
source "$(dirname "$(realpath "$0")")/../gpu-env.sh"
P=../../../.venv/bin/python
while systemctl --user is-active -q takeuma-games2; do sleep 20; done
for j in "$@"; do n=${j%%=*}; w=${j#*=}
  [ -f runs/$n--games-9002/eval.json ] || $P -u maze_chase_eval.py --points 10 --seed 9002 --pushes on --episodes 512 --walker $w \
    --runner runs/maze-duo1/runner-000100.pt --chaser runs/maze-chase1/chaser-001025.pt --name $n--games-9002 || echo "FAILED $n"
done
echo ALL-DONE
