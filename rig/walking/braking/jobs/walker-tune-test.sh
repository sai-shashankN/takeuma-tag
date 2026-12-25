#!/usr/bin/env bash
# For each run and snapshot: old open floor, then 8 noisy tries per held-out maze moment, both against the original.
# Usage: walker-tune-test.sh RUN:SNAPSHOT ...
source "$(dirname "$(realpath "$0")")/../gpu-env.sh"
P=../../../.venv/bin/python; W0=../rl-clock/runs/m5e-arena64/updates_11911.pt
for j in "$@"; do r=${j%:*}; n=${j#*:}
  until [ -s runs/$r/updates_$n.pt ]; do sleep 20; done; sleep 3
  $P -u walker_compare.py open --walker $W0 runs/$r/updates_$n.pt --worlds 2048 --seed 72 --name $r-$n-open > runs/bank/$r-$n-open.log 2>&1
  $P -u walker_compare.py screen --walker runs/$r/updates_$n.pt --bank runs/bank/held-out.npz --tries 8 --worlds 1024 --seed 41 --name $r-$n-screen --out runs/bank/$r-$n-held.npz > runs/bank/$r-$n-held.log 2>&1
  $P tune_report.py $r-$n | tee runs/bank/$r-$n-report.txt
done
echo ALL-DONE
