# Takeuma Tag 3D rig

This is the first mounted-rider experiment. The rig uses a free-floating torso, 20 force-limited joint position motors, two poles fixed to the hands, and feet that load the pegs through contact. The flat test floor uses uniform friction. The left and right stilt positions are measured independently.

## Run on the next laptop

From the Takeuma Tag project directory on Linux, with Python 3.13:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r rig/requirements.txt
python rig/probe.py --scenario stance
python rig/probe.py --scenario step
python rig/probe.py --scenario step --view
```

The first two commands that run the probe print JSON with floor and peg contact loads, center of mass, tip clearance and displacement, and time on one stilt. The viewer repeats the first two seconds. The yellow sphere shows the center of mass, and MuJoCo draws contact points and forces.

On Windows, use `py -3.13 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` for the environment setup. Both probes run on CPU. Transfer the project folder and recreate the environment on the new laptop.

## First results

Measured on Windows with Python 3.13 and MuJoCo 3.17.0, at a 2 ms physics step:

| Probe | Result |
| --- | --- |
| Stance, 2 s | Both tips and both pegs carried load for 1.986 s. The rider stayed upright for the full interval. |
| Scripted step, 2 s | The left stilt carried load for 0.466 s while the right stilt was unloaded. The right tip rose 23 mm and ended 150 mm farther forward. The left tip drifted at most 3.3 mm. Both tips and pegs carried load for the final 0.420 s. |
| Scripted step, 3 s | The rider fell after landing. The current joint targets do not recover balance after the placement. |

The floating base has no actuator. These probes use joint targets from a single mounted start. The next physical check is sustained balance after the right tip lands, followed by a repeat with a small pose variation or shove. PPO training comes after that.

## Validation checks

Run `python rig/validate.py` from the project directory. Add `--json` for per-case metrics or `--require-ready` to make any failed check return a nonzero exit code. A nominal baseline failure always returns a nonzero exit code.

The Windows reference run passed **18 of 24** cases. Both nominal checks and all four timestep checks passed. Both extended runs fell. Short stance passed every starting tilt and shove. The step passed one of four starting tilts and three of four shoves. The four failed short step cases stayed upright but did not maintain both tip and peg loads for the final quarter second.

The [saved results](validation-results.json) include the exact contact durations, tip motion, and status of each test. The next control milestone is sustained balance in both extended runs, then recovery with perturbations.

## First trained balance policies

The CPU trainer uses the cross-entropy method to learn joint target corrections at 50 Hz. The rider starts with the scripted joint targets, then the learned controller takes over at the time stored in the checkpoint. The two checkpoints use the same MuJoCo model and bounded joint motors as the original probes.

| Policy | Scripted | Learned |
| --- | ---: | ---: |
| [Mounted stance, 12 s](stance-results.json) | 0/16 | 14/16 |
| [Post-step balance, 5 s](step-results.json) | 0/16 | 1/16 |

These are paired evaluation trials with one nominal case and 15 fresh cases varying starting velocity, takeover time, and motor strength. A pass requires finishing upright and loading both tips and both pegs for the final quarter second. For stance, each tip also must stay within 60 mm of its starting position at the end. For the step, the right tip must finish at least 100 mm forward. The nominal step held for five seconds, with a 151 mm right-tip advance and 106 mm of left-tip drift at the end. That drift exceeds the earlier 20 mm plant criterion. Robust placement remains open.

Watch the [stance replay](stance-comparison.gif) and [step replay](step-comparison.gif). Both compare the same nominal start side by side and show the center of mass. The replays were rendered on Windows with MuJoCo 3.17.0.

From the project directory:

```sh
python rig/recovery.py evaluate --checkpoint rig/stance-policy.json --seconds 12 --test-seed 625873
python rig/recovery.py evaluate --checkpoint rig/step-policy.json --seconds 5 --test-seed 625873
python rig/recovery.py train --scenario stance --seconds 6 --checkpoint rig/stance-experiment.json
```

To render a new GIF, install Pillow and run:

```sh
python -m pip install Pillow
python rig/replay.py rig/stance-policy.json stance-replay.gif --seconds 8
```

## Planted-step follow-up

The [balance guide](BALANCE.md) links the frozen controller, independent benchmarks, and optional PPO resume files. The [training log](TRAINING_PROGRESS.md) records the experiments and decisions. Watch the [planted-step comparison](planted-comparison.gif) or the [continuous right-to-left steps](chained-steps.gif).

## Walking follow-up

The [walking guide](WALKING.md) documents the three-step replay, paired tests, and commands for rerunning them. The [walking progress log](WALK_PROGRESS.md) records training and follow-up diagnostics.
