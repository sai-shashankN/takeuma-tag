#!/usr/bin/env bash
# Fine-tune a copy of the walker until stopped. Usage: walker-tune.sh NAME OPEN PLAIN EVENT (allowed drift per group)
source "$(dirname "$(realpath "$0")")/../gpu-env.sh"
B=runs/bank
exec ../../../.venv/bin/python -u walker_tune.py --name $1 --seed 1 --kl-targets $2 $3 $4 --bank $B/train-a-screened.npz $B/train-b-screened.npz $B/train-c-screened.npz
