source /home/boop/Specializations/RAS/TakeumaTag/rig/walking/braking/gpu-env.sh
export PYTHONPATH=$PYTHONPATH:/home/boop/Specializations/RAS/TakeumaTag/rig/walking/braking
for a in "0.6 0.7" "0.7 0.7" "0.7 1.0" "0.8 0.7" "0.8 1.0" "0.9 0.7"; do /home/boop/Specializations/RAS/TakeumaTag/.venv/bin/python -u tools/maze_teacher.py cuda:0 10 $a; done
