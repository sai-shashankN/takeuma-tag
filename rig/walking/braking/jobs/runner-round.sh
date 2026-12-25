#!/usr/bin/env bash
# Retrain the runner's dodger against a frozen chaser pool; every 100 rounds 1,728 test games with tracks and GIFs.
# Usage: runner-round.sh NAME START_RUNNER CHASER_FOLDER NEW_CHASER OLD_CHASER WALKER [extra trainer options]
source "$(dirname "$(realpath "$0")")/../gpu-env.sh"
P=../../../.venv/bin/python
N=${1:?}; INIT=${2:?}; POOL=${3:?}; NEW=${4:?}; OLD=${5:?}; W=${6:?}; shift 6
RESUME=; [ -f runs/$N/runner-phase-a.pt ] && RESUME=--resume
$P -u maze_dodge_train.py $RESUME --collector runs/maze-chase1/runner-001025.pt --init $INIT --chasers $POOL --name $N \
  --checkpoint $W --pushes off --phase-a-rounds 0 --imitation-rounds 1 2 --imitation-weights 0 0 --runner-fall-extra 1 \
  --newest-share .5 --iters 1000000 --seed 1 "$@" &
T=$!
trap 'kill $T 2>/dev/null; wait' TERM INT
ev() { [ -f runs/$1/eval.json ] || $P -u maze_fall_probe.py run --points 10 --walker $W --pushes off --name "$@" || echo "FAILED $1"; }
tests() {  # label, runner file
  ev $N-$1--pair --runner $2 --chaser $NEW --episodes 1728 --seed 9005 --record 2
  mkdir -p ../showcase/$N-$1; e=0
  for f in runs/$N-$1--pair/episode-*.npz; do [ -f ../showcase/$N-$1/game-$e.gif ] || $P render_maze_chase.py $f ../showcase/$N-$1/game-$e.gif; e=$((e+1)); done
  ev $N-$1--old --runner $2 --chaser $OLD --episodes 512 --seed 9004
}
tests start $INIT
it=100
while kill -0 $T 2>/dev/null; do
  f=runs/$N/runner-$(printf %06d $it).pt
  if [ ! -f $f ]; then sleep 30; continue; fi
  tests $it $f; it=$((it+100))
done
