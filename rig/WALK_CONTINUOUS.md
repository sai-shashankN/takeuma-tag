# Takeuma Tag continuous walking experiments

The [eight-step replay](walking/recovery/eight-continuous-steps.gif) runs to **17.39 s**. The eighth tip advanced 140 mm with 19.5 mm of support-tip drift, and both tips and pegs were loaded for the final 0.61 s. This run uses a tuned seventh landing with a narrower stance. The original seven-step checkpoint is preserved in the [milestone archive](WALK_MILESTONES.md).

| Eight-step test | Strict passes |
| --- | ---: |
| [Varied starts](walking/recovery/eighth-continuous-holdout-0.json) | 1/24 |
| [Fixed seven-step lead-in, final-swing shoves up to 3 N for 80 ms](walking/recovery/eighth-continuous-holdout-3.json) | 23/24 |

The nominal case is included in both suites. The varied-start result remains the main limitation on the full sequence.

A separately [shove-trained eighth swing](walking/recovery/eighth-shove-trained.json) passed [24 of 24](walking/recovery/eighth-trained-paired.json) on the same final-swing test. Its nominal support tip drift was 14.8 mm. The main animation keeps the earlier direct checkpoint so the training sequence and replay stay matched.

## Standing and re-seating the shoe

The [side-by-side comparison](walking/recovery/standing-feedback-comparison.gif) starts both riders at the original seventh landing. Frozen motor targets fell after 1.26 s. Standing feedback held for the complete 3 s with 16.9 mm of maximum tip drift. Both tips and pegs were loaded for the final 2.08 s. Tuning the hold with shoves improved the same [24-case test](walking/recovery/hold-robust-holdout.json) from [5 to 11 passes](walking/recovery/hold-seven-holdout.json).

The [alternate eighth-step checkpoint](walking/recovery/eighth-reseat-prefix.json) keeps the original seven-step lead-in, applies a 2.20 s standing hold, and uses a re-seating correction after the moving tip reaches the floor. Its [replay excerpt](walking/recovery/eighth-reseat-detail.gif) and [live report](walking/recovery/eighth-reseat-prefix-live.json) show the hold and swing. The main eight-step animation uses the direct transition without that pause.

## A controller that chooses the next swing

The [rolling planner run](walking/recovery/rolling-five-lookahead.json) uses the same search procedure at each landing. It verifies a simulated candidate on scratch state, then executes the selected action on the live rider. From the five-step lead-in it completed two more swings. Its next search stopped when the budget ran out. Both [selected step six](walking/recovery/rolling-five-lookahead-step-6.json) and [selected step seven](walking/recovery/rolling-five-lookahead-step-7.json) can be replayed. The [earlier-library test](walking/recovery/rolling-without-six-seven.json) excluded the known sixth- and seventh-step controllers. It found [a new sixth swing](walking/recovery/rolling-without-six-seven-step-6.json) and stopped at the next handoff. This is offline CPU planning.

From the original seventh landing, the [direct planner](walking/recovery/rolling-eight-no-hold.json) found no valid eighth swing in 54 forecasts. With the same seed and library, the [recovery planner](walking/recovery/rolling-eight-rescue.json) selected a 2.20 s standing hold and then completed an eighth step. It rechecked the standing and swing gates against the live state. The [selected recovery checkpoint](walking/recovery/rolling-eight-rescue-step-8.json) replays all eight steps independently.

## Reusing the same left and right actions

The [fixed pair](walking/recovery/repeat-pair-six.json) was trained from the balanced sixth landing, with one right and one left swing reused on later cycles. It completed [two of six requested extra steps](walking/recovery/repeat-pair-six-verify.json). Its first pair passed and its next repetition failed. That result identifies a separate problem from getting an individual eighth swing to pass.

Allowing timing and reach to respond to the current landing still yielded [two of six extra steps](walking/recovery/repeat-adaptive-six-verify.json) from the sixth landing and [one of four](walking/recovery/repeat-adaptive-seven-verify.json) from the seventh. The [sixth-landing controller](walking/recovery/repeat-adaptive-six.json) and [seventh-landing controller](walking/recovery/repeat-adaptive-seven.json) each have generation snapshots alongside them.

The [ninth-swing test](walking/recovery/ninth-attempt-live.json) from the fixed pair's alternate eighth landing replayed eight accepted steps. The ninth tip advanced 114 mm with 14.8 mm of support drift. It had no final loaded contact on both pegs and ended moving forward at 0.75 m/s. The [swing excerpt](walking/recovery/ninth-attempt-detail.gif) shows this failed handoff.

## Rerun from the project root

```sh
python rig/sequence_lab.py verify --output rig/walking/recovery/eighth-continuous.json
python rig/sequence_replay.py rig/walking/recovery/eighth-continuous.json eight-steps.gif
python rig/handoff_replay.py rig/walking/recovery/seventh-verified.json rig/walking/recovery/hold-seven.json standing-comparison.gif
python rig/rolling_gait.py --start rig/walking/recovery/fifth-prefix.json --library rig/walking/recovery/seventh-verified.json rig/walking/recovery/seventh-early-165.json rig/walking/recovery/sixth-heading-prefix.json --output rolling-report.json --steps 7 --rounds 8 --population 24 --seed 902901 --adaptive-end --lookahead 14 --minimum-rounds 2
python rig/repeat_gait.py verify --start rig/walking/recovery/sixth-balanced.json --initial rig/walking/recovery/repeat-pair-six.json --output cycle-check.json --steps 6
```

Training accepts `--archive-every 20` to keep intermediate generations beside the experiment output. Keep the checkpoint directory together when moving the project. The [checkpoint index and visual materials](WALK_MILESTONES.md) link to selected training generations.
