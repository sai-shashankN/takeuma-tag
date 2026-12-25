#!/usr/bin/env bash
# The usual 1,728 games (runner round 100, chaser 2, seed 9005), but with the walker's joint targets smoothed (maze_fall_probe.py --walker-smooth).
source "$(dirname "$(realpath "$0")")/../gpu-env.sh"
exec ../../../.venv/bin/python -u maze_fall_probe.py run --walker-smooth --points 10 --walker walkers/maze-walker-1.pt --pushes off \
  --name smooth-games --runner runs/maze-runner3/runner-000100.pt --chaser opponents/maze-chaser-2.pt --episodes 1728 --seed 9005 --record 2
