# Takeuma Tag milestone archive

Use the [stage contact sheet](walking/milestones/stage-contact-sheet.png) as an overview. Each row below links to an original looping replay, a full-resolution still for slides, and the saved controller and evidence. The stills come from the final frame of each replay.

| Milestone | Replay and still | Saved controller | Evidence |
| --- | --- | --- | --- |
| Mounted balance | [Replay](stance-comparison.gif) · [Still](walking/milestones/01-mounted-balance.png) | [Stance controller](stance-policy.json) | [14 of 16 paired trials](stance-results.json) |
| One planted step | [Replay](planted-comparison.gif) · [Still](walking/milestones/02-planted-step.png) | [Planted-step controller](plant-policy.json) | [34 of 42 independent trials](plant-holdout.json) |
| First continuous pair | [Replay](chained-steps.gif) · [Still](walking/milestones/03-first-two-steps.png) | [First landing](plant-profile.json) · [Second swing](chained-tune.json) | [4 of 8 sequence trials](chained-verification.json) |
| Improved two-step placement | [Replay](walking/two-step-recovery.gif) · [Still](walking/milestones/04-two-step-recovery.png) | [Second landing controller](walking/screen-bridge-second.json) | [28 of 36 paired trials, up from 12](walking/walk-holdout.json) |
| Three alternating steps | [Replay](walking/three-continuous-steps.gif) · [Still](walking/milestones/05-three-steps.png) | [Three-step checkpoint](walking/third-compact-nominal.json) | [36 of 36 with a fixed two-step lead-in and third-swing shoves](walking/third-pulse-holdout.json) |
| Four alternating steps | [Replay](walking/four-continuous-steps.gif) · [Still](walking/milestones/06-four-steps.png) | [Four-step checkpoint](walking/fourth-nominal.json) | [19 of 24 with a fixed three-step lead-in and fourth-swing shoves](walking/fourth-pulse-holdout.json) |
| Five alternating steps | [Replay](walking/recovery/five-continuous-steps.gif) · [Still](walking/milestones/07-five-steps.png) | [Five-step checkpoint](walking/recovery/fifth-prefix.json) | [11.72 s continuous verification](walking/recovery/fifth-live.json) |
| Six alternating steps | [Replay](walking/recovery/six-balanced-steps.gif) · [Still](walking/milestones/08-six-steps.png) | [Balanced six-step checkpoint](walking/recovery/sixth-balanced.json) | [14.12 s continuous verification](walking/recovery/sixth-balanced-live.json) |
| Seven alternating steps | [Replay](walking/recovery/seven-steps.gif) · [Still](walking/milestones/09-seven-steps.png) | [Seven-step checkpoint](walking/recovery/seventh-verified.json) | [15.66 s continuous verification](walking/recovery/seventh-0-0-verified.json) · [24 of 24 with a fixed six-step lead-in and seventh-swing shoves](walking/recovery/seventh-23-3-verified.json) |
| Eight alternating steps | [Replay](walking/recovery/eight-continuous-steps.gif) · [Still](walking/milestones/10-eight-steps.png) | [Eight-step checkpoint](walking/recovery/eighth-continuous.json) | [17.39 s continuous verification](walking/recovery/eighth-continuous-live.json) · [23 of 24 with a fixed seven-step lead-in and eighth-swing shoves](walking/recovery/eighth-continuous-holdout-3.json) |

## Inside the eighth-step training run

The [training contact sheet](walking/milestones/eighth-training-contact-sheet.png) compares three archived generations from the same search. The video excerpts simulate from the beginning and render only the eighth swing.

| Archived at | Excerpt | Checkpoint | Final loaded contact |
| --- | --- | --- | --- |
| Generation 1 | [Missed landing](walking/recovery/eighth-training-g0001.gif) | [Checkpoint](walking/recovery/eighth-cycle-direct-seed-904617-g0001.json) | 0.00 s |
| Generation 20 | [Early strict pass](walking/recovery/eighth-training-g0020.gif) | [Checkpoint](walking/recovery/eighth-cycle-direct-seed-904617-g0020.json) | 0.42 s |
| Generation 96 | [Final strict pass](walking/recovery/eighth-training-g0096.gif) | [Checkpoint](walking/recovery/eighth-cycle-direct-seed-904617-g0096.json) | 0.61 s |

Generations [40](walking/recovery/eighth-cycle-direct-seed-904617-g0040.json), [60](walking/recovery/eighth-cycle-direct-seed-904617-g0060.json), and [80](walking/recovery/eighth-cycle-direct-seed-904617-g0080.json) are also saved. Each file records the best controller known when the snapshot was taken. The [standing feedback comparison](walking/recovery/standing-feedback-comparison.gif) shows the same seventh landing with frozen targets and with the trained hold. See [continuous walking experiments](WALK_CONTINUOUS.md) for the standing and rolling controllers.

The [ninth-step attempt](walking/recovery/ninth-attempt-detail.gif) starts from [a different eighth landing](walking/recovery/repeat-pair-six-verify-step-8.json). The tip advances 114 mm, but the rider ends the swing without sustained load on both pegs. The [generation 58 checkpoint](walking/recovery/ninth-after-pair-seed-912913-g0058.json) and [live report](walking/recovery/ninth-attempt-live.json) preserve the attempt for comparison.

A [shorter reach from the same landing](walking/recovery/ninth-short-reach-detail.gif) kept both pegs loaded for the final 0.69 s but advanced only 37 mm. Its [checkpoint](walking/recovery/ninth-short-reach-seed-913019-g0050.json) and [live report](walking/recovery/ninth-short-reach-live.json) show the other side of the tradeoff between reach and landing stability.

## Explain the changes

- **Balance and placement.** The first tests establish mounted stability and measure the supporting stilt's movement while the other stilt swings.
- **Alternation.** The two- through four-step clips show how a landing's momentum and shoe-to-peg contact affect the next swing.
- **Contact feedback.** The five- through seven-step clips show how the controller coordinates arm and leg targets, clears the peg, and chooses when to hand off to the next motion.
- **Recovery.** The [perturbed four-step replay](walking/recovery/independent-four-steps.gif) shows one non-nominal pass from the planning benchmark. Use [the paired result](walking/recovery/tracking-independent.json) alongside it. The isolated shove tests keep earlier steps fixed. The varied-start tests score the whole run.

Several milestones use different lead-ins. The [recovery guide](WALK_RECOVERY.md) names the checkpoints and conditions for each comparison. The [original balance guide](BALANCE.md), [walking guide](WALKING.md), and [progress log](WALK_PROGRESS.md) include rerun commands and training notes.

The [first nine-stage manifest](walking/milestones/manifest.json) and [eighth-step manifest](walking/milestones/continuation-manifest.json) record source replays, still frame indices, and checksums. When moving to another computer, copy the whole TakeumaTag directory so the checkpoints retain their dependencies.

## Balance rig: LQR standing, weight transfer and pole lift (December 2026)

This is a separate track from the walking milestones above. It uses `takeuma_standing.xml`, the 66 kg rider with position actuators, and a full-state LQR. What happened and why is in [JOURNAL.md](JOURNAL.md); the plan is in [plan.md](../plan.md). Every promoted run has a `manifest.json` ([manifest.py](manifest.py)) with its exact command, versions, grip settings and file hashes. A row counts as passed only if a fresh replay passes its gate. Optimizer progress alone does not count.

| Checkpoint id | Stage | Status | Replay | Controller / data | Evidence | Replay command |
| --- | --- | --- | --- | --- | --- | --- |
| standing-lqr-v3 | Standing (point-grip rig) | **Passed**: held-out 5/5 at 3/6/10 s, harder starts 24/24 | [stand-recovery-v3.gif](walking/standing-lqr/) | [lqr-controller.json](walking/standing-lqr/lqr-controller.json) | [verify](walking/standing-lqr/lqr-controller-verify.json) | `python rig/standing_lqr.py verify` |
| standing-lqr-grip3 | Standing on the twist+tilt grip rig | **Passed**: held-out 5/5, stress 5/6 6/6 6/6, hard starts 24/24 (1.65°) | n/a | [lqr-controller.json](walking/standing-lqr-grip3/lqr-controller.json) | [verify](walking/standing-lqr-grip3/lqr-controller-verify.json) · [manifest](walking/standing-lqr-grip3/manifest.json) | `python rig/standing_lqr.py verify --controller rig/walking/standing-lqr-grip3/lqr-controller.json` |
| weight-transfer-70pct | 70% on the left stilt, out and back | **Passed** (on the mean: 70.6%) | [weight-transfer-70pct.gif](walking/weight-transfer/weight-transfer-70pct.gif) | [schedule-left-sway1e6-fine.json](walking/weight-transfer/schedule-left-sway1e6-fine.json); grip3 knots: [schedule-left-grip3-fine.json](walking/weight-transfer/schedule-left-grip3-fine.json) | JOURNAL "Checkpoint: weight transfer to 70%" | `python rig/weight_transfer.py run --schedule <knots> --amount 0.125` |
| lift-replant-tiltgrip-01 | Right pole lift and replant | **Partial**: clean replant and return to 50/50, but the tip is clear only 24 ms at 3.4 mm (gate: ≥3 mm for ≥50 ms) | [replant-tiltgrip.gif](walking/pole-lift/replant-tiltgrip.gif) | standing-lqr-grip3 + grip3 knots | [report](walking/pole-lift/replant-tiltgrip.json) · [manifest](walking/pole-lift/replant-tiltgrip.manifest.json) | see manifest |
| ilqr-lift-replant-01 | iLQR transfer, lift and replant | **Passed the lift gate**: nominal, ±0.03 m/s lateral kicks, ±2-tick timing (108 ms at ≥3 mm, one liftoff, seated). **Fails fore-aft kicks ≥0.01 m/s** | [ilqr-lift-replant-01.gif](walking/pole-lift/ilqr-lift-replant-01.gif) | [ilqr-lift-replant-01.pkl](walking/pole-lift/ilqr-lift-replant-01.pkl) + standing-lqr-grip3 | [report](walking/pole-lift/ilqr-lift-replant-01.json) · [tests](walking/pole-lift/ilqr-lift-replant-01-tests/) · [manifest](walking/pole-lift/ilqr-lift-replant-01.manifest.json) · [optimizer log](walking/pole-lift/ilqr-optimize-run2.log) | `python rig/ilqr_lift.py play --plan rig/walking/pole-lift/ilqr-lift-replant-01.pkl` |
| ilqr-run1-iter16 (regression) | iLQR with a weak clearance term | Survives, but **never lifts** | [ilqr-iter16.gif](walking/pole-lift/ilqr-iter16.gif) | [ilqr-plan-iter16.pkl](walking/pole-lift/ilqr-plan-iter16.pkl) | [log](walking/pole-lift/ilqr-optimize-run1.log) | same, `--plan` that file |

**Failed approaches kept for comparison** (one representative each; details in JOURNAL.md):

| Approach | Failure |
| --- | --- |
| Static / re-linearized landing gains | yaw rocking after touchdown, second liftoffs of 0.4–1.0 s |
| Reverse weight transfer on the twist-only grip | right shoe unseats in the descent, pole lands tilted |
| Descent press / shoe-hold pause | pole pendulums about the palm, tilt 21–68° |
| Right-leg unload | shoe keeps ≥98 N, all falls |
| Right-to-left sway | none meets the transfer window, only push 0.03 survives |
| Single-support gains | rider leans 20–38°, shoe unseats |
| Static one-stilt stance ([one-stilt.json](walking/pole-lift/one-stilt.json)) | exists, but ±0.03 m/s kicks fall |
