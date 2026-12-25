#!/usr/bin/env bash
# Second set of maze starts for the walker: today's runner and chaser, who switch sides at speed much more often.
# Records two at a time, then screens each with the current walker (8 noisy tries per start).
source "$(dirname "$(realpath "$0")")/../gpu-env.sh"
P=../../../.venv/bin/python; W=walkers/maze-walker-1.pt; C=opponents/maze-chaser-2.pt; R=runs/maze-runner3/runner-000
rec() { [ -s runs/bank/$2.npz ] || $P -u walker_bank.py record --runner ${R}$3.pt --chaser $C --walker $W --games 1024 --seed $1 --pushes off --out runs/bank/$2.npz > runs/bank/$2.log 2>&1; }
scr() { [ -s runs/bank/$1-screened.npz ] || $P -u walker_compare.py screen --walker $W --bank runs/bank/$1.npz --tries 8 --worlds 1024 --seed 41 --name screen-$1 --out runs/bank/$1-screened.npz > runs/bank/screen-$1.log 2>&1; }
rec 40001 new-train-a 100 & rec 50001 new-held-out 100 & wait
rec 40002 new-train-b 100 & rec 40003 new-train-c 200 & wait
scr new-held-out & scr new-train-a & wait
scr new-train-b & scr new-train-c & wait
echo ALL-DONE
