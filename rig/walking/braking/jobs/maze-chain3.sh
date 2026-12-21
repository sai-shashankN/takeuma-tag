source /home/boop/Specializations/RAS/TakeumaTag/rig/walking/braking/gpu-env.sh
P=/home/boop/Specializations/RAS/TakeumaTag/.venv/bin/python
[ -f runs/maze-teacher-baseline/eval.json ] || $P -u maze_eval.py --teacher 0.8,1.0 --name maze-teacher-baseline --episodes 512 --seed 9001 --points 10 &
$P -u maze_nav.py --init runs/maze-bc2/maze-1125.pt --critic-warmup 0 --resume-iter 1125 --start-k 20 --promote-falls 0.12 --name maze-bc3 --iters 1000000 --envs 2048 --points auto --seed 1 &
it=250
while true; do
  until [ -f runs/maze-bc3/maze-$it.pt ]; do sleep 60; done; sleep 20
  K=$(tail -1 runs/maze-bc3/log.jsonl | python3 -c "import json,sys; print(json.loads(sys.stdin.read())['K'])")
  R=$( [ $((it % 500)) -eq 0 ] && echo "--record 2" )
  $P -u maze_eval.py --nav runs/maze-bc3/maze-$it.pt --name maze-bc3-$it--k10 --episodes 512 --seed 9001 --points 10 $R
  [ "$K" != 10 ] && $P -u maze_eval.py --nav runs/maze-bc3/maze-$it.pt --name maze-bc3-$it--k$K --episodes 512 --seed 9001 --points $K
  if [ -n "$R" ]; then mkdir -p ../showcase/maze-bc3-$it; for e in 0 1; do f=$(ls runs/maze-bc3-$it--k10/*$e.npz 2>/dev/null | head -1); [ -n "$f" ] && $P render_maze.py $f ../showcase/maze-bc3-$it/game-$e.gif; done; fi
  it=$((it+250))
done
