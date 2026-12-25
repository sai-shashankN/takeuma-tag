# Train chaser and runner together; every 100 self-play rounds test both against fixed opponents, GIF of the pair.
source "$(dirname "$(realpath "$0")")/../gpu-env.sh"
P=../../../.venv/bin/python
N=${1:?run name}; INIT=${2:?stage-1 runner checkpoint}
# Started again after a stop, it picks up from the newest snapshot and the tests that are still missing.
LAST=$(ls runs/$N/chaser-0*.pt 2>/dev/null | sort | tail -1 | grep -oE "[0-9]{6}" | tail -1)
$P -u maze_chase_train.py ${LAST:+--resume} --runner-init $INIT --name $N --iters 1000000 --envs 1024 --points 10 --seed 1 &
T=$!
ev() { $P -u maze_chase_eval.py --points 10 --episodes 256 --seed 9001 --runner-init $INIT "$@"; }
until [ -f runs/$N/chaser-phase-b.pt ]; do kill -0 $T 2>/dev/null || exit 1; sleep 30; done; sleep 10
[ -f runs/$N-b--chaser-vs-stage1/eval.json ] || ev --runner stage1 --chaser runs/$N/chaser-phase-b.pt --name $N-b--chaser-vs-stage1
it=100; while [ -d ../showcase/$N-$it ] && [ -f runs/$N-$it--pair/eval.json ]; do it=$((it+100)); done
while kill -0 $T 2>/dev/null; do
  s=$(printf %06d $it)
  if [ ! -f runs/$N/chaser-$s.pt ]; then sleep 30; continue; fi
  sleep 10
  ev --runner stage1 --chaser runs/$N/chaser-$s.pt --name $N-$it--chaser-vs-stage1
  ev --runner runs/$N/runner-$s.pt --chaser guide --name $N-$it--runner-vs-guide
  ev --runner runs/$N/runner-$s.pt --chaser runs/$N/chaser-$s.pt --record 2 --name $N-$it--pair
  mkdir -p ../showcase/$N-$it; e=0
  for f in runs/$N-$it--pair/episode-*.npz; do $P render_maze_chase.py $f ../showcase/$N-$it/game-$e.gif; e=$((e+1)); done
  it=$((it+100))
done
