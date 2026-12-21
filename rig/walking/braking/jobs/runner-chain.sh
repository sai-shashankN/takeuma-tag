source /home/boop/Specializations/RAS/TakeumaTag/rig/walking/braking/gpu-env.sh
P=/home/boop/Specializations/RAS/TakeumaTag/.venv/bin/python
for s in 1 2 3; do
  [ -f runs/runner-pilot-s$s/runner.pt ] || $P -u runner_nav.py --init none --name runner-pilot-s$s --iters 200 --envs 2048 --cycles 8 --seed $s
  for c in final heldout pure-pursuit; do
    [ -f runs/runner-pilot-s$s--$c/eval.json ] || $P -u runner_eval.py --runner runs/runner-pilot-s$s/runner.pt --name runner-pilot-s$s--$c --episodes 1024 --seed 9001 --chaser $c --chaser-noise mean
  done
done
echo PILOTS-DONE
# endless run (same recipe), tested every 500 rounds
$P -u runner_nav.py --init none --name runner-endless --iters 1000000 --envs 2048 --cycles 8 --seed 4 &
it=500
while true; do
  until [ -f runs/runner-endless/runner-$it.pt ]; do sleep 60; done; sleep 20
  for c in final heldout pure-pursuit; do
    $P -u runner_eval.py --runner runs/runner-endless/runner-$it.pt --name runner-endless-$it--$c --episodes 1024 --seed 9001 --chaser $c --chaser-noise mean $( [ $((it % 1000)) -eq 0 ] && [ $c = final ] && echo --record 3 )
  done
  it=$((it+500))
done
