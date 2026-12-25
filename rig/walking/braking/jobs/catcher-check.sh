#!/usr/bin/env bash
# A retrained chaser on new game starts: catcher-check.sh NAME LABEL RUNNER WALKER
source "$(dirname "$(realpath "$0")")/../gpu-env.sh"
N=${1:?}; L=${2:?}; R=${3:?}; W=${4:?}
[ -f runs/$N-$L--fresh/eval.json ] || ../../../.venv/bin/python -u maze_chase_eval.py --points 10 --walker $W --name $N-$L--fresh \
  --runner $R --chaser runs/$N/chaser-$(printf %06d $L).pt --episodes 512 --seed 9003 --pushes off
echo CHECK-DONE
