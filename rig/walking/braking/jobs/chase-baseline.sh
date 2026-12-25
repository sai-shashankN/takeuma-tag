source "$(dirname "$(realpath "$0")")/../gpu-env.sh"
P=../../../.venv/bin/python
exec $P -u maze_chase_eval.py --runner stage1 --chaser guide --points 10 --episodes 256 --seed 9001 --record 1 --name chase-guide-baseline
