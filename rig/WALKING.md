# Takeuma Tag walking experiments

The mounted MuJoCo rider completed four alternating stilt steps in one continuous simulation. The [four-step replay](walking/four-continuous-steps.gif) shows the nominal run. The [three-step replay](walking/three-continuous-steps.gif) shows the controller used for the third-swing shove tests. The [two-step replay](walking/two-step-recovery.gif) shows the controller selected for second-step placement under varied starts. The [progress log](WALK_PROGRESS.md) records how the controllers were trained.

## Two-step results

| Paired suite | Previous controller | Selected second-step controller |
| --- | ---: | ---: |
| [Screen](walking/walk-screen.json) | 9/24 | 18/24 |
| [Independent](walking/walk-holdout.json) | 12/36 | 28/36 |
| [Wider disturbances](walking/walk-wide.json) | 18/40 | 26/40 |

Every comparison runs from the beginning on the same starts. Each suite varies start velocity, motor strength, and grip. About half of the cases add a brief shove during step two. The strict gate requires the stilt to land at least 100 mm farther forward, the planted tip to move at most 20 mm, and both tips and pegs to carry load for the last 0.25 s. A failed first landing counts against the full sequence. The selected controller's median second-step advance on the independent suite was 190 mm, with 14.2 mm median support drift among passes.

The benchmark also reports second-landing readiness using an approximate capture point and forward velocity. The placement winner met that readiness gate in 1 of 36 independent cases. The third-step replay uses a separately tuned, more compact lead-in.

## Three-step results

In the nominal sequence the final stilt advanced 203 mm, lifted 35 mm, and spent 0.47 s clear of the ground while the other stilt supported the rider. The planted tip moved at most 8.7 mm, and both tips and both pegs carried load for the last 0.73 s. The third step begins at 5.45 s and its verification window ends at 7.70 s.

| Continuous sequence test | Strict passes |
| --- | ---: |
| [Independent shoves during step three, up to 3 N for 80 ms](walking/third-pulse-holdout.json) | 36/36 |
| [Independent shoves during step three, up to 6 N for 80 ms](walking/third-pulse-wide.json) | 33/36 |
| [Varying starts for all three steps](walking/third-start-holdout.json) | 1/36 |

Both shove suites include one unshoved trial and use the same lead-in every time. The full-sequence suite varies start velocity, motor strength, and grip. In that suite 17 runs made it through step two and just the nominal run passed step three. The learned feedback can recover the nominal third-step landing from a modest shove. The transition into step three remains sensitive to how the previous landing ends.

## Fourth-step extension

A separate third-step tune explicitly targeted low landing momentum. In the four-step sequence its capture-point estimate finished 1.3 mm from the support line, with horizontal center-of-mass speed below 0.01 m/s. Adding independent hip, knee, and elbow adjustments gave the next swing sufficient clearance. The fourth tip advanced 289 mm and the support tip drifted 14.4 mm. Both tips and pegs carried load for the last 0.47 s, up to the 9.95 s endpoint.

The four-step controller passed 19 of 24 runs in a [fourth-swing shove test](walking/fourth-pulse-holdout.json). That test uses the same unperturbed three-step lead-in and includes one unshoved case. With [variations from the start](walking/fourth-start-holdout.json), only the nominal trial passed all four steps. The fourth landing carried 0.48 m/s forward center-of-mass velocity at the end. Continuing into a fifth step and making the full sequence repeatable from changed starts remain open.

## Rerun or transfer

Transfer the whole `TakeumaTag` folder so the model, original controller, new scripts, and checkpoints stay together. The reference tests used Python 3.13, MuJoCo 3.17.0, and NumPy 2.5.5 on Windows. The code uses ordinary paths and CPU simulation. Linux execution has yet to be verified. Run the commands below from the project root after installing `rig/requirements.txt` into your Python environment. Pillow is needed for GIF rendering and PyTorch is needed for PPO training.

```sh
python rig/walk_benchmark.py rig/walking/screen-bridge-second.json --suite holdout
python rig/third_step.py verify --output rig/walking/third-compact-nominal.json
python rig/third_step.py verify --output rig/walking/third-compact-nominal.json --variations 35 --strength .012 --grip .045 --seed 820483
python rig/third_step.py verify --output rig/walking/third-compact-nominal.json --pulse-only --shove 3 --variations 35 --seed 820473
python rig/walk_replay.py three-steps.gif --third rig/walking/third-compact-nominal.json
python rig/third_step.py verify --output rig/walking/fourth-nominal.json
python rig/walk_replay.py four-steps.gif --fourth rig/walking/fourth-nominal.json
```

The third-step checkpoint resolves its second-step checkpoint by filename in the same directory. Both use the original first-step model and tuned handoff in `rig/`. The GIF is generated from fresh verification. Training can cache a physical state for search, and verification always reruns the full trajectory from the beginning.

The [screen results](walking/walk-screen.json) record the frozen controller variants. The fixed and adaptive swing search is in `walk_curriculum.py`, late second-swing feedback in `gait_feedback.py`, the second-landing search in `walk_handoff.py`, and the PPO experiment in `ppo_swing.py`. The third step applies measured shoe-to-peg alignment and balance corrections through the existing joint motors.

The [final PPO checkpoint](walking/ppo-second.json) passed 25 of 36 on the same [independent fixtures](walking/ppo-final-holdout.json). Its 285 training updates collected 408,008 controller decisions. To continue that run, keep its `.latest.pt` file and the `ppo-teacher.json` checkpoint alongside it. Resuming through update 286 was tested on a copy.

The [walking recovery follow-up](WALK_RECOVERY.md) covers the longer sequence and recovery from variable starts.
