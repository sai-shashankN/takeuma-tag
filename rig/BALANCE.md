# Planted-step balance

The follow-up keeps the original MuJoCo rig and training checkpoint as the reference. It searches for a more recoverable landing and trains joint target corrections on top. All forward motion, support and slip come from the simulated contacts. In the shove tests, the only external force is the specified test disturbance.

## Run the benchmark

From the project directory, using the Python environment in the [rig README](README.md):

```sh
python rig/benchmark_balance.py rig/plant-policy.json --suite holdout --seconds 8.5
python rig/mirror_check.py rig/plant-policy.json --variations 15 --seconds 8.5
python rig/benchmark_balance.py rig/plant-policy.json --suite surface --seconds 8.5
python rig/benchmark_balance.py rig/plant-policy.json --suite stress --seconds 8.5
```

The holdout contains 42 paired cases with small and larger velocity changes, variations in grip and motor authority, short shoves, and 1 ms and 4 ms physics timesteps. Motor decisions remain at 50 Hz when the physics timestep changes. The selection suite uses different seeds. For the two alternate timesteps, each policy is reset from the start and integrated on the new timestep.

A strict pass requires all of the following:

- The rider stays upright to the end.
- The right tip lifts at least 15 mm and finishes at least 100 mm ahead.
- The left stilt carries the rider alone for at least 0.10 seconds during the approach.
- The left tip stays within 20 mm of its starting position at the sampled physics steps, including the approach.
- Both tips and both pegs carry load for the final 0.25 seconds.

The relaxed version allows 120 mm of support drift. Contact loads and absolute motor work in the report are samples from the simulation.

The mirrored test runs independent physics for a left and a right step. It reflects the body state and maps roll directions and joint targets to the other side. The surface suite repeats identical starts and shoves on dry ground and during brief drops to 65% or 40% of normal grip. Neither comparison supplies future disturbances to the controller.

The stress suite uses 64 starts with a wider velocity range, wider grip variation, and some timed shoves. Use the same horizon when comparing its scores.

The frozen [planted policy](plant-policy.json) passed **34 of 42** independent 8.5-second cases. The earlier checkpoint passed zero. It also passed **31 of 64** wider stress cases, **16 of 16** mirrored checks in each direction, and **7 of 8** checks at each of the three grip settings. [Holdout data](plant-holdout.json) · [Stress data](plant-stress.json) · [Mirror data](plant-mirrored.json) · [Grip data](plant-grip.json)

At 12 seconds, 13 of 16 nearby cases met the relaxed criterion and one met the strict criterion. The nominal 30-second diagnostic fell at 18.72 seconds. Slower drift is the remaining problem in longer holds. [Extended check](plant-extended.json)

## Train and render

This example keeps a tuned landing while training its recovery for a longer hold. Use a fresh output path for a new experiment.

```sh
python rig/landing_search.py --initial rig/plant-profile.json --fit residual \
  --seconds 8.5 --strength .048 --friction .10 --shove 8 \
  --output rig/hold-experiment.json
```

Use `--fit profile` to search the scripted shift and swing with a fixed recovery controller. Use `--fit tail --tail-after 3.5` to leave the first 3.5 seconds of motor targets intact while learning the subsequent hold correction.

PPO is optional. The inference and benchmark scripts for exported checkpoints use NumPy. For CPU training, install PyTorch and run:

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
python rig/ppo_balance.py train --prefix rig/plant-profile.json \
  --updates 240 --seconds 5 --output rig/plant-ppo-experiment.json
```

The JSON holds the best selection policy. The matching `.latest.pt` holds the current optimizer, models and random state. Repeat the same training command with a larger update limit and `--resume` to continue it. [PPO paper](https://arxiv.org/abs/1707.06347) · [PyTorch installation](https://pytorch.org/get-started/locally/)

The saved alternative PPO run finished 300 updates. To continue its optimizer state, use the matching teacher, seed, and setup:

```sh
python rig/ppo_balance.py train --prefix rig/ppo-teacher-profile.json \
  --output rig/plant-ppo-policy.json --workers 5 --updates 400 --episodes 24 \
  --ramp-updates 105 --seconds 8.5 --strength .060 --friction .12 --shove 8 \
  --drift-cost 1.45 --noise .032 --lr .00015 --seed 184442 --resume
```

To regenerate the comparison animation, install Pillow and run:

```sh
python -m pip install Pillow
python rig/balance_replay.py rig/plant-policy.json plant-replay.gif --seconds 8.5
```

The green floor circle marks the support tip's starting point and the 20 mm limit. The yellow dot shows the whole rider's center of mass.

## Chain two steps

The chained-step probe uses the original five-second profile for the first step. It launches the mirrored swing from that landing and leaves the physical state continuous. A separate search tunes the second swing and the targets it holds at landing.

```sh
python rig/chained_probe.py rig/plant-profile.json --verify rig/chained-tune.json \
  --variations 7 --seed 607199
python rig/chained_replay.py rig/plant-profile.json rig/chained-tune.json chained-replay.gif
```

The continuous check passed **4 of 8** cases, including the nominal start. The first motion uses a trained controller. The second uses a searched set of joint targets and finishing offsets. Both motions run without a state reset between them. The nominal second tip advanced 182 mm with 13.5 mm of support drift. [Continuous replay](chained-steps.gif) · [Verification](chained-verification.json)

## Alternative PPO evaluation

The alternative passed 36 of 42 of the same holdout cases with 17.1 mm median support drift and 29 of 64 wider stress cases. The CEM policy was frozen on the selection suite before the holdout was evaluated and remains the main replay. [PPO holdout data](plant-ppo-holdout.json) · [PPO stress data](plant-ppo-stress.json)
