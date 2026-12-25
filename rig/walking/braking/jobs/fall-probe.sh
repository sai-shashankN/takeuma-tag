#!/usr/bin/env bash
# Play one pairing and keep the tracks: fall-probe.sh NAME RUNNER CHASER WALKER SEED GAMES
source "$(dirname "$(realpath "$0")")/../gpu-env.sh"
../../../.venv/bin/python -u maze_fall_probe.py run --points 10 --name $1 --runner $2 --chaser $3 --walker $4 --seed $5 --episodes $6 --pushes off
echo PROBE-DONE
