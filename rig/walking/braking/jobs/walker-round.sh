#!/usr/bin/env bash
# Continue the walker's training with side-switch practice and the new recordings, until stopped, and test it.
# Every 500 updates: the two open-floor move tests and both held-out maze sets. Every 1,000: 1,728 full games with
# the frozen riders. Usage: walker-round.sh NAME START_WALKER
source "$(dirname "$(realpath "$0")")/../gpu-env.sh"
P=../../../.venv/bin/python; B=runs/bank; N=${1:?}; W0=${2:?}; O=runs/$N-tests
mkdir -p $O
last=$(ls runs/$N/updates_*.pt 2>/dev/null | sort -V | tail -1)
if [ -n "$last" ]; then $P -u walker_tune.py --resume $last & else
$P -u walker_tune.py --init $W0 --name $N --seed 1 --kl-targets 1 4 8 --switch-share .2 \
  --bank $B/train-{a,b,c}-screened.npz $B/new-train-{a,b,c}-screened.npz & fi
T=$!
trap 'kill $T 2>/dev/null; wait' TERM INT
moves() { [ -s $O/$1-moves.txt ] || { { $P -u side_switch_probe.py $2; $P -u stop_turn_probe.py $2; } 2>&1 | grep "falls in" > $O/$1-moves.txt; }; }
held() { [ -s $O/$1-$3.npz ] || $P -u walker_compare.py screen --walker $2 --bank $B/$3.npz --tries 8 --worlds 1024 --seed 41 --name $N-$1-$3 --out $O/$1-$3.npz > $O/$1-$3.log 2>&1; }
moves start $W0; held start $W0 held-out
u=500
while kill -0 $T 2>/dev/null; do
  w=runs/$N/updates_$u.pt
  if [ ! -s $w ]; then sleep 30; continue; fi
  sleep 3; moves $u $w; held $u $w held-out; held $u $w new-held-out
  { echo "update $u"; cat $O/$u-moves.txt; echo " old held-out"; $P held_report.py $O/start-held-out.npz $O/$u-held-out.npz
    echo " new held-out"; $P held_report.py $B/new-held-out-screened.npz $O/$u-new-held-out.npz; } | tee $O/$u-report.txt
  if [ $((u % 1000)) = 0 ]; then
    [ -f runs/$N-$u--games/eval.json ] || $P -u maze_fall_probe.py run --points 10 --walker $w --pushes off --name $N-$u--games \
      --runner runs/maze-runner3/runner-000100.pt --chaser opponents/maze-chaser-2.pt --episodes 1728 --seed 9005 --record 2 || echo "FAILED games $u"
    echo "GAMES-DONE $u"
  fi
  u=$((u+500))
done
