#!/usr/bin/env bash
# Retrain the chaser against frozen runners; every 100 rounds 1,728 test games with tracks and GIFs, plus an older runner.
# Usage: chaser-round.sh NAME START_CHASER NEW_RUNNER OLD_RUNNER WALKER [extra trainer options]
source "$(dirname "$(realpath "$0")")/../gpu-env.sh"
P=../../../.venv/bin/python
N=${1:?}; INIT=${2:?}; NEW=${3:?}; OLD=${4:?}; W=${5:?}; shift 5
RESUME=; [ -f runs/$N/chaser-start.pt ] && RESUME=--resume
$P -u maze_catch_train.py $RESUME --init $INIT --runner $NEW --extra-runners $OLD --name $N --checkpoint $W \
  --pushes off --reward-scale .1 --iters 1000000 --seed 1 "$@" &
T=$!
trap 'kill $T 2>/dev/null; wait' TERM INT
ev() { [ -f runs/$1/eval.json ] || $P -u maze_fall_probe.py run --points 10 --walker $W --pushes off --name "$@" || echo "FAILED $1"; }
it=100
while kill -0 $T 2>/dev/null; do
  f=runs/$N/chaser-$(printf %06d $it).pt
  if [ ! -f $f ]; then sleep 30; continue; fi
  ev $N-$it--pair --runner $NEW --chaser $f --episodes 1728 --seed 9005 --record 2
  mkdir -p ../showcase/$N-$it; e=0
  for g in runs/$N-$it--pair/episode-*.npz; do [ -f ../showcase/$N-$it/game-$e.gif ] || $P render_maze_chase.py $g ../showcase/$N-$it/game-$e.gif; e=$((e+1)); done
  ev $N-$it--old --runner $OLD --chaser $f --episodes 512 --seed 9004
  it=$((it+100))
done
