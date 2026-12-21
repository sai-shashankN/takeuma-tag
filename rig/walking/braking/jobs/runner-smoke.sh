source /home/boop/Specializations/RAS/TakeumaTag/rig/walking/braking/gpu-env.sh
exec /home/boop/Specializations/RAS/TakeumaTag/.venv/bin/python -u runner_nav.py --init none --name gpu-smoke-runner --iters 4 --envs 2048 --cycles 8 --seed 0
