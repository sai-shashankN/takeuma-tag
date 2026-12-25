#!/usr/bin/env bash
# Retrain the dodging half of the runner on a frozen walker, no shoves; tests every 100 rounds, with GIFs.
# Usage: runner-chain.sh NAME DODGER_CHECKPOINT WALKER [extra trainer options]
source "$(dirname "$(realpath "$0")")/../gpu-env.sh"
P=../../../.venv/bin/python
N=${1:?run name}; INIT=${2:?dodger checkpoint}; W=${3:?walker}; shift 3
FROM=runs/maze-chase1; C=$FROM/chaser-001025.pt
RESUME=; [ -f runs/$N/runner-phase-a.pt ] && RESUME=--resume
$P -u maze_dodge_train.py $RESUME --collector $FROM/runner-001025.pt --init $INIT --chasers $FROM --name $N \
  --checkpoint $W --pushes off --phase-a-rounds 0 --imitation-rounds 1 2 --imitation-weights 0 0 --runner-fall-extra 1 \
  --iters 1000000 --seed 1 "$@" &
T=$!
trap 'kill $T 2>/dev/null; wait' TERM INT
ev() { [ -f runs/$1/eval.json ] || $P -u maze_chase_eval.py --points 10 --walker $W --name "$@" || echo "FAILED $1"; }
tests() {  # label, runner file
  ev $N-$1--pair --runner $2 --chaser $C --episodes 512 --seed 9002 --pushes off --record 2 & a=$!
  ev $N-$1--shoves --runner $2 --chaser $C --episodes 256 --seed 9001 --pushes on & b=$!
  wait $a $b
  mkdir -p ../showcase/$N-$1; e=0
  for f in runs/$N-$1--pair/episode-*.npz; do [ -f ../showcase/$N-$1/game-$e.gif ] || $P render_maze_chase.py $f ../showcase/$N-$1/game-$e.gif; e=$((e+1)); done
  ev $N-$1--vs-guide --runner $2 --chaser guide --episodes 256 --seed 9001 --pushes off
}
until [ -f runs/$N/runner-phase-a.pt ]; do kill -0 $T 2>/dev/null || exit 1; sleep 10; done; sleep 5
tests start runs/$N/runner-phase-a.pt
it=100
while kill -0 $T 2>/dev/null; do
  f=runs/$N/runner-$(printf %06d $it).pt
  if [ ! -f $f ]; then sleep 30; continue; fi
  tests $it $f; it=$((it+100))
done
