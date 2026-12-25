#!/usr/bin/env bash
# Retrain the chaser against frozen runners, no shoves; tests every 100 rounds, with GIFs.
# Usage: catch-chain.sh NAME CHASER_CHECKPOINT NEWEST_RUNNER OLD_RUNNER WALKER [extra trainer options]
source "$(dirname "$(realpath "$0")")/../gpu-env.sh"
P=../../../.venv/bin/python
N=${1:?run name}; INIT=${2:?chaser}; R=${3:?newest runner}; O=${4:?older runner}; W=${5:?walker}; shift 5
RESUME=; [ -f runs/$N/chaser-start.pt ] && RESUME=--resume
$P -u maze_catch_train.py $RESUME --init $INIT --runner $R --extra-runners $O --name $N --checkpoint $W \
  --pushes off --reward-scale .1 --iters 1000000 --seed 1 "$@" &
T=$!
trap 'kill $T 2>/dev/null; wait' TERM INT
ev() { [ -f runs/$1/eval.json ] || $P -u maze_chase_eval.py --points 10 --walker $W --pushes off --episodes 512 --seed 9002 --name "$@" || echo "FAILED $1"; }
it=100
while kill -0 $T 2>/dev/null; do
  f=runs/$N/chaser-$(printf %06d $it).pt
  if [ ! -f $f ]; then sleep 30; continue; fi
  ev $N-$it--pair --runner $R --chaser $f --record 2 & a=$!
  ev $N-$it--old --runner $O --chaser $f & b=$!
  wait $a $b
  mkdir -p ../showcase/$N-$it; e=0
  for g in runs/$N-$it--pair/episode-*.npz; do [ -f ../showcase/$N-$it/game-$e.gif ] || $P render_maze_chase.py $g ../showcase/$N-$it/game-$e.gif; e=$((e+1)); done
  it=$((it+100))
done
