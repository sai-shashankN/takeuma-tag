#!/usr/bin/env bash
# Record maze starts for the walker fine-tune: three sets for practice, one held out for testing. Two at a time.
source "$(dirname "$(realpath "$0")")/../gpu-env.sh"
P=../../../.venv/bin/python; R=runs/maze-duo1/runner-000100.pt; C=runs/maze-chase1/chaser-001025.pt
rec() { $P -u walker_bank.py record --runner $R --chaser $C --games 1024 --seed $1 --pushes off --out runs/bank/$2.npz > runs/bank/$2.log 2>&1; }
rec 20001 train-a & rec 30001 held-out & wait
rec 20002 train-b & rec 20003 train-c & wait
