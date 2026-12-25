# Train the runner to dodge against frozen chasers; test after imitation and every 100 rounds, with GIFs.
source "$(dirname "$(realpath "$0")")/../gpu-env.sh"
P=../../../.venv/bin/python
# Usage: dodge-chain.sh NAME [runner checkpoint] [extra trainer options]
N=${1:?run name}; FROM=runs/maze-chase1; R=001025; INIT=${2:-$FROM/runner-$R.pt}; shift; shift || true
RESUME=; [ -f runs/$N/runner-phase-a.pt ] && RESUME=--resume
$P -u maze_dodge_train.py $RESUME --init $INIT --chasers $FROM --name $N --iters 1000000 --seed 1 "$@" &
T=$!
ev() { [ -f runs/$1/eval.json ] || $P -u maze_chase_eval.py --points 10 --episodes 256 --seed 9001 --name "$@"; }
ev $N-start--pair --runner $INIT --chaser $FROM/chaser-$R.pt
tests() {  # label, runner file
  ev $N-$1--pair --runner $2 --chaser $FROM/chaser-$R.pt --record 2
  ev $N-$1--vs-guide --runner $2 --chaser guide
  mkdir -p ../showcase/$N-$1; e=0
  for f in runs/$N-$1--pair/episode-*.npz; do [ -f ../showcase/$N-$1/game-$e.gif ] || $P render_maze_chase.py $f ../showcase/$N-$1/game-$e.gif; e=$((e+1)); done
}
until [ -f runs/$N/runner-phase-a.pt ]; do kill -0 $T 2>/dev/null || exit 1; sleep 20; done; sleep 5
cmp -s $INIT runs/$N/runner-phase-a.pt || [[ " $* " == *" --phase-a-rounds 0 "* ]] || tests copy runs/$N/runner-phase-a.pt
it=100
while kill -0 $T 2>/dev/null; do
  f=runs/$N/runner-$(printf %06d $it).pt
  if [ ! -f $f ]; then sleep 30; continue; fi
  tests $it $f; it=$((it+100))
done
