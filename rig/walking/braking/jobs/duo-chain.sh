# Train only the dodging half of the two-part maze runner; test at the start and every 100 rounds, with GIFs.
source "$(dirname "$(realpath "$0")")/../gpu-env.sh"
P=../../../.venv/bin/python
# Usage: duo-chain.sh NAME DODGER_CHECKPOINT [extra trainer options]
N=${1:?run name}; INIT=${2:?dodger checkpoint}; shift 2
FROM=runs/maze-chase1; C=$FROM/chaser-001025.pt
RESUME=; [ -f runs/$N/runner-phase-a.pt ] && RESUME=--resume
$P -u maze_dodge_train.py $RESUME --collector $FROM/runner-001025.pt --init $INIT --chasers $FROM --name $N \
  --phase-a-rounds 0 --imitation-rounds 1 2 --imitation-weights 0 0 --runner-fall-extra 1 --iters 1000000 --seed 1 "$@" &
T=$!
ev() { [ -f runs/$1/eval.json ] || $P -u maze_chase_eval.py --points 10 --seed 9001 --name "$@"; }
tests() {  # label, runner file
  ev $N-$1--pair --runner $2 --chaser $C --episodes 512 --record 2
  mkdir -p ../showcase/$N-$1; e=0
  for f in runs/$N-$1--pair/episode-*.npz; do [ -f ../showcase/$N-$1/game-$e.gif ] || $P render_maze_chase.py $f ../showcase/$N-$1/game-$e.gif; e=$((e+1)); done
  ev $N-$1--vs-guide --runner $2 --chaser guide --episodes 256
}
until [ -f runs/$N/runner-phase-a.pt ]; do kill -0 $T 2>/dev/null || exit 1; sleep 10; done; sleep 5
tests start runs/$N/runner-phase-a.pt
it=100
while kill -0 $T 2>/dev/null; do
  f=runs/$N/runner-$(printf %06d $it).pt
  if [ ! -f $f ]; then sleep 30; continue; fi
  tests $it $f; it=$((it+100))
done
