# Takeuma Tag walking recovery

The [seven-step replay](walking/recovery/seven-steps.gif) extends the balanced six-step run to **15.66 s**. The seventh stilt advanced 126 mm with 16.9 mm of support-tip drift, 69 mm of lift, and 0.56 s with both tips and pegs loaded. The rider finished the verification window at 0.016 m/s horizontal center-of-mass speed.

## Seventh-step checks

| Test | Strict seven-step passes |
| --- | ---: |
| [Varied starts](walking/recovery/seventh-23-0-verified.json) | 1/24 |
| [Fixed six-step lead-in, seventh-swing shoves up to 3 N](walking/recovery/seventh-23-3-verified.json) | 24/24 |

Both sets include the nominal run. The shove lasts 80 ms. The seventh-step controller uses a learned tip trajectory and early support-side joint corrections. The first six steps are the previously verified balanced sequence.

The seventh swing uses a 1.54 s window and ends after the stable contact period begins. In the [extended-window check](walking/recovery/seventh-extended.json), the same motor controls still passed at 1.65 s. The rider lost the required double contact by 1.85 s and fell in the 2.75 s test. The [continuous walking follow-up](WALK_CONTINUOUS.md) covers the standing hold and eighth step. The [milestone archive](WALK_MILESTONES.md) keeps the replays and checkpoint stages together.

The [six-step replay](walking/recovery/six-balanced-steps.gif) runs the original first step and five alternating swings in one MuJoCo simulation. It ends at 14.12 s. The [five-step replay](walking/recovery/five-continuous-steps.gif) shows the same lead-in up to 11.72 s.

## Sixth-step landing

The sixth stilt advanced 147 mm with 18.5 mm of support-tip drift. Both tips and both pegs carried load for the final 0.48 s. The landing finished with a 3.4 mm estimated capture-point gap and 0.039 m/s horizontal center-of-mass speed. This checkpoint passed verification from the initial mounted state. The fifth stilt advanced 143 mm with 19.5 mm of support-tip drift and 0.34 s of final loaded contact.

The balanced six-step controller passed 6 of 24 [final-swing shove trials](walking/recovery/sixth-balanced-holdout-3.json) with a fixed lead-in and forces up to 3 N for 80 ms. It passed 1 of 24 [varied-start trials](walking/recovery/sixth-balanced-holdout-0.json). Both include the nominal run. The planner benchmark below measures a separate four-step controller.

Training the sixth swing with shoves produced a [separate checkpoint](walking/recovery/sixth-shove-trained.json). It passed [16 of 24](walking/recovery/sixth-shove-trained-previous.json) on the original shove fixtures, up from six. On a fresh paired suite it passed [12 of 24](walking/recovery/sixth-shove-paired-trained.json), up from [8 of 24](walking/recovery/sixth-shove-paired-balanced.json). Both suites keep the first five steps fixed and include a nominal case. The shove-trained tune finished its nominal sixth landing with 0.44 m/s of horizontal center-of-mass speed. The replay uses the balanced tune, which finished at 0.039 m/s.

## Five-step checks

| Test | Strict five-step passes |
| --- | ---: |
| [Varied starts](walking/recovery/fifth-holdout-0.json) | 1/24 |
| [Fixed lead-in, final-swing shoves up to 3 N](walking/recovery/fifth-holdout-3.json) | 19/24 |
| [Fixed lead-in, final-swing shoves up to 6 N](walking/recovery/fifth-holdout-6.json) | 12/24 |

Each shove lasts 80 ms. Both shove suites include one nominal run. The varied-start suite changes initial velocity, timing, motor strength, and grip. Its strict pass was the nominal run. The fifth-step checkpoint was frozen before these checks. Its coupled contact correction aligns shoe and peg targets through the existing simulated joint motors. Its later arm and hip targets provide independent forward reach.

## Recovery from varied starts

The planner forecasts candidate swings using a copy of the measured first landing. It uses the live MuJoCo model's grip and force limits. Candidates include learned motor settings and measured trajectories from earlier successful runs. The selected motor controls are executed on the original state. The planner can also shorten a forecast swing when it finds a loaded landing that meets the placement gate.

| Independent 30-case suite | Second step | Third step | Fourth step |
| --- | ---: | ---: | ---: |
| [Previous four-step sequence](walking/recovery/fourth-frozen-independent.json) | 18 | 1 | 1 |
| [Landing planner](walking/recovery/tracking-independent.json) | 22 | 13 | 3 |

All 30 runs reached the first landing. The planner achieved two of its four-step passes from perturbed starts. None of its fourth landings met the stricter low-momentum handoff gate. The planner is an offline CPU experiment. Its median planning time was approximately 97 seconds per trial in the parallel benchmark. The [perturbed four-step replay](walking/recovery/independent-four-steps.gif) shows one of the two perturbed passes.

A rerun using the packaged planner matched every case's pass or fail status and the forecast counts. A separate [model-mismatch screen](walking/recovery/tracking-mismatch.json) used nominal grip and force limits in the forecast while the live simulator used varied values. With replanning enabled it passed four third steps and one fourth step in 12 cases. The fourth-step pass was the nominal case.

## Run or transfer

Copy the whole `TakeumaTag` folder. From the project root, install the Python packages in `rig/requirements.txt`. Install Pillow to render the GIF. The reference run used Windows and MuJoCo 3.17.0. Linux verification is pending.

```sh
python rig/sequence_lab.py verify --output rig/walking/recovery/fifth-prefix.json
python rig/sequence_lab.py verify --output rig/walking/recovery/fifth-prefix.json --variations 23 --shove 3 --seed 879107
python rig/sequence_replay.py rig/walking/recovery/fifth-prefix.json five-steps.gif
python rig/sequence_lab.py verify --output rig/walking/recovery/sixth-balanced.json
python rig/sequence_replay.py rig/walking/recovery/sixth-balanced.json six-steps.gif
python rig/sequence_lab.py verify --output rig/walking/recovery/seventh-verified.json --variations 23 --shove 3 --seed 892103
python rig/sequence_replay.py rig/walking/recovery/seventh-verified.json seven-steps.gif
python rig/sequence_replay.py rig/walking/recovery/tracking-independent.json recovered-four-steps.gif --case 8 --planner-library rig/walking/recovery/landing-tracking-library.json
python rig/landing_planner.py verify rig/walking/recovery/landing-tracking-library.json --variations 29 --seed 880031 --draws 25 --refine 7 --rounds 3 --beam 4 --workers 6 --contact-search --flexible-end
```

Keep the chained checkpoints together in `rig/walking/recovery/`. The programs resolve each preceding checkpoint by filename. Training can use a saved physical state for search. The verifier and renderer always replay the selected sequence from the initial mounted state.

See the [walking progress log](WALK_PROGRESS.md) for experiments and the [walking guide](WALKING.md) for the earlier baseline.
