# Takeuma Tag project journal

A running log of what was tried, what changed, what went wrong and why. Newest entries at the bottom. Each entry names the files and checkpoints involved so a result can be reproduced or explained later. Earlier history lives in [WALK_PROGRESS.md](WALK_PROGRESS.md), [WALK_APPROACH.md](WALK_APPROACH.md) and [STANDING_RESET.md](STANDING_RESET.md).

## 7 December 2026 · Project status

By 7 December I had built the original walking rig (eight verified steps, ninth never passed), the rebuilt 66 kg rider with 1.8 m poles in [takeuma_standing.xml](takeuma_standing.xml), and the standing-only curriculum in [standing_reset.py](standing_reset.py).

**Environment.** Scripts run with `C:\Python313\python.exe` plus a package folder on `PYTHONPATH` (MuJoCo 3.17.0, NumPy 2.5.5). That folder lived in `AppData\Local\Temp`, where Windows cleanup could delete it. It was copied to `TakeumaTag\.runtime`, and new runs use that copy. The dashboard is `python -u rig/training_dashboard.py` on http://127.0.0.1:45867/.

## 7 December 2026 · Standing trainer stuck at the 3 s stage

**Observation.** The CEM standing trainer reached generation 861 without passing its 3 s stage. Every generation logged "3.000/3 s", but the five-case held-out check (nominal, ±0.016 m/s fore-aft and ±0.014 m/s lateral initial velocity) never got past 3/5. The two fore-aft starts always fell.

**First hypothesis: training and testing used different cases.** Training scored nominal plus two small diagonal starts (±0.009, ±0.007 m/s). It never practised pure fore-aft starts. The trainer was stopped at generation 861 (`walking/standing-reset/standing-g000856.json` is the nearest snapshot) and changed:

- Training now scores nominal plus ±0.02 m/s fore-aft and ±0.017 m/s lateral starts, about 25% stronger than the held-out cases (`TRAIN_PUSHES`, `SCORING = 2` in `standing_reset.py`).
- Saved ranks were reset on resume because ranks from the two case sets are not comparable.
- I now run the held-out check on every new incumbent that holds the nominal start. Its result is logged as `Held-out check: n/5`.

**What went wrong.** After about 110 more generations every held-out check was still 3/5. Torso tilt improved from 2.9° to 1.3° RMS, but fore-aft starts still fell. The training cases were not the main problem.

## 7 December 2026 · Diagnosis: the nominal pass was a timing artefact

Tracing the incumbent controller showed:

| Start | Result | Centre of mass ahead of tip line |
| --- | --- | --- |
| Nominal | "Passed" at 3.0 s | 5 mm at 2.2 s, 17 mm at 2.6 s, 51 mm at 3.0 s, growing about 3× every 0.37 s |
| +0.008 m/s fore-aft | Fell at 2.5 s | Same exponential divergence, earlier |
| +0.016 m/s fore-aft | Fell at 2.2 s | Same |
| −0.016 m/s fore-aft | Fell at 2.2 s | Mirror image, backwards |

The rider was already falling forward in the nominal case and only "passed" because the window ended at 3.0 s. The 6 s stage would have failed regardless. Peak motor force stayed near 35 N of the 190 N available, and no joint was near its limit, so the controller was not even trying hard.

**Why.** The two stilt tips sit side by side. Fore-aft, the rider and poles form an upright pendulum balanced on a line, with no base of support. The linearized model has one clearly unstable mode, with a time constant of about 0.38 s. Holding still needs active feedback from body motion, as for an acrobot. The CEM controller has 32 numbers: an offset plus gains on a capture-point estimate, torso lean and lateral offset, all squashed through tanh. It apparently cannot express that feedback.

## 7 December 2026 · Is standing still physically possible? LQR test

To separate "the body can't do it" from "the controller can't express it", MuJoCo's finite-difference linearization (`mjd_transitionFD`) and a discrete LQR controller were tried. The controller acts on the full state and outputs the same 16 joint position targets every 12 ms (the trainer's 6-step hold).

**What went wrong first.** Linearizing at the "settled" mount (pose targets held for 0.3 s) gave controllers that saturated every motor at 190 N and fell within about 1 s. The cause was that this state was not an equilibrium: the body was still sagging. The linear model was 34–46% wrong even without control. Penalizing the rider's x, y and heading also prevented the Riccati iteration from converging, because no standing controller can affect them.

**What worked.** Linearizing instead at the moment the CEM incumbent's centre of mass crosses the tip line slowest (t = 1.86 s, 2.2 mm off, nearly still) gave, with control weight R = 30 and tilt weight 400:

| Start | 10 s result |
| --- | --- |
| Nominal | Held. 1 mm tip drift, centre of mass 3 mm from tip line, zero velocity at the end, peak motor force 20 N |
| −0.016 m/s fore-aft | Held, peak force reached 190 N |
| +0.014 m/s lateral | Held |
| +0.016 m/s fore-aft | Fell at 0.31 s |
| ±0.04 m/s fore-aft | Fell |

**Conclusion.** The rebuilt rider can stand still indefinitely using only its joint motors. The CEM controller's 32-number structure was the bottleneck, not the body.

## 7 December 2026 · From a working LQR test to a standing controller

The test became [standing_lqr.py](standing_lqr.py). It is judged by the trainer's own `validate()` and pass rules (survive, both tips and pegs loaded, tip drift ≤ 55 mm, RMS torso tilt ≤ 9°, foot load 80–115% of body weight). Every run starts from the standard mount pose. The equilibrium comes from the frozen CEM snapshot `standing-reset/standing-g001160.json`.

Several problems surfaced along the way. Each fix is now a design option recorded in the controller JSON.

| Problem seen | Cause | Fix |
| --- | --- | --- |
| A forward start fell in 0.31 s, faster than with no control. | The push sets only the rider's velocity, not the poles'. Large LQR velocity gains answered with a 0.55 rad knee step at t = 0.002 s, and the feet left the pegs. | Corrections capped at 0.3 rad from the setpoint (`--limit`). |
| Every case held 10 s but failed on tilt: the rider settled at an 11° forward lean with a constant 0.21 rad correction. | Plain LQR leaves a steady offset. Starting from the mount, the rider settles 29 mm behind the linearization point with the torso pitched forward to keep its CoM over the tips. Measuring the reference relative to the tips changed nothing, so the tips had not moved. | Integral action on rider roll and pitch (`--integral`). With weight 50, held-out 6 s and 10 s became 5/5. |
| The 3 s stage still failed on tilt, and 3 of 16 fresh random starts fell (all diagonal-forward). | From the mount pose the setpoint jumps to the equilibrium, so corrections hit the cap from the first step and the rider bounced off the pegs. | The setpoint blends from mount to equilibrium over 1 s with a smoothstep (`--ramp`). Fresh starts went to 16/16. |
| With the ramp, ±0.016 m/s fore-aft starts now bounced off the pegs (20° lean at 0.19 s). | Gains on pole velocity (up to about 50) reacted to the rider-versus-pole velocity mismatch that the push creates. | Pole velocities are not fed back (`--ignore-pole-velocity`). This is a hand edit of the LQR gain, not part of the optimal design. |

**Selection.** Eight weight settings were scored on held-out starts at 3, 6 and 10 s, six stress starts of about 0.03 m/s, and 16 fresh random starts (seed 20261207, 5–20 mm/s in any direction). Five settings tied at 32–33 of 37. Settings that were less damped (effort 50) or more tilt-heavy (tilt 3000) fell almost everywhere. The held-out set was used to pick weights, so it is now a validation set. The fresh set is the only truly unseen test.

**Promoted controller.** `walking/standing-lqr/lqr-controller.json`: effort 100, tilt 1500, integral 100, ramp 1 s, limit 0.3 rad, pole velocity ignored. Verification report: `lqr-controller-verify.json`.

| Test | 3 s | 6 s | 10 s |
| --- | --- | --- | --- |
| Held-out (5 starts) | 4/5 | 4/5 | 4/5 |
| Stress (6 starts) | 3/6 | 4/6 | 5/6 |
| Fresh random (16 starts) | – | – | 16/16, mean RMS tilt 4.4°, worst tip drift 12 mm |

The stress pass count rises with duration because the RMS tilt limit averages over the window: a run that leans early and then settles passes the longer window.

**What still fails.** The −0.016 m/s backward held-out start bounces off the pegs and falls at 2.47 s. The −0.02, −0.02 m/s stress start falls at 1.43 s. A stronger −0.03 m/s backward start holds for 10 s. The failure is not monotonic in push strength, which points to a contact event (feet unloading off the pegs) rather than a motor-strength limit. Formally the 3/6/10 s gates are **not** met, because they require 5/5.

An alternative without the ramp and with pole velocity fed back (`sweep/e100-t1500-i100.json`) passes 5/5 held-out at every duration but only 13/16 fresh starts. Both score 33. The ramped controller was promoted because it generalizes to unseen starts and holds a calmer posture.

**Replays** in `walking/standing-lqr/`: [no push, 10 s](walking/standing-lqr/lqr-nominal-10s.gif), [+0.016 m/s forward, 10 s](walking/standing-lqr/lqr-forward-push-10s.gif), [the failing −0.016 m/s backward start](walking/standing-lqr/lqr-backward-push-fails.gif), and [CEM generation 1160 run for 10 s](walking/standing-lqr/cem-g1160-nominal-10s.gif), which falls forward before 4 s. The [contact sheet](walking/standing-lqr/comparison-sheet.png) shows LQR at 0, 5 and 10 s beside CEM at 3.96 s.

**CEM run status.** Stopped at generation 1246 with `stop.request`. After the new training cases it logged 29 held-out checks between generations 862 and 1246, all 3/5. Its state is saved and resumable, but the diagnosis says the 32-number controller cannot represent fore-aft balance, so it is paused, not abandoned silently.

## 7 December 2026 · Fixing the backward bounce: standing gates passed

I chose to fix the backward bounce before weight transfer, reasoning that a flinch now could snowball once the rider starts lifting poles.

**What the bounce was.** A frame-by-frame trace of the −0.016 m/s backward start under the previous controller (now in `walking/standing-lqr/v1-unfiltered/`):

| Time | What happened |
| --- | --- |
| 0 s | Position error is zero, but the hip correction jumps straight to the 0.3 rad cap, driven entirely by velocity feedback. |
| 0.12 s | Torso pitched 15° back. Shoes still on the footrests. |
| 0.24–0.48 s | Footrest force falls from about 340 N per foot to zero. The shoes rise about 4 cm off the pegs and the rider hangs from its hands. |
| 0.6–1.0 s | The shoes land lightly (about 50 N each) and the rider stays leaned back about 16°, with every correction at its cap. |
| 1.0–2.47 s | With no correction left, the CoM drifts behind the tips (−12, −47, −155 mm) and the rider falls backwards. |

**What did not fix it.**

- *Slew-rate limit on corrections* (`--slew`, kept as an option, default off). Rates of 0.5, 1, 2, 3 and 5 rad/s were tried. Slower limits made everything worse (total score 21 at 0.5 rad/s against 33 without), and none saved the backward start. The reaction was not simply too fast overall.
- *Pushing the poles along with the rider.* The suspicion was that the protocol's rider-only push looks like the rider sliding against its own hands. Giving the poles the same initial velocity changed nothing (fell at 2.46 s, same lean). The push protocol is not the cause, so the benchmark was left unchanged.

**What fixed it.** A first-order low-pass filter on the velocities fed back to the controller (`--velocity-filter`, time constant in seconds). Holding corrections off for the first 0.1 s also saved the run, but only as a diagnostic: it showed the damage happened in the first few control periods, from reacting to instantaneous velocity spikes. A filter is also realistic, since a physical robot's velocity estimates are always smoothed.

| Filter | Held-out 3/6/10 s | Stress | Fresh (16) | Harder fresh (24, up to 0.03 m/s) | Mean tilt |
| --- | --- | --- | --- | --- | --- |
| None (v1) | 4/4/4 | 5/6 | 16/16 | 22/24 | 6.0° |
| 15 ms | 4/4/4 | 4/6 | 16/16 | – | 4.5° |
| 30 ms | **5/5/5** | 5/6 | 16/16 | 23/24 | 5.0° |
| **45 ms** | **5/5/5** | 5/6 | 16/16 | **24/24** | 4.7° |
| 60 ms | **5/5/5** | 5/6 | 16/16 | 24/24 | 4.8° |
| 100 ms | **5/5/5** | 5/6 | 16/16 | 24/24 | 4.9° |

The harder set (seed 7122026, 24 starts at 5–30 mm/s) was added after the 16-start fresh set had been used for selection, to keep one unseen test. The 45 ms filter is promoted: it is in the middle of the working range and has the lowest tilt on the hardest set. The gain matrix is unchanged; the filter only changes what the controller sees.

**Promoted controller (v2).** `walking/standing-lqr/lqr-controller.json` (report: `lqr-controller-verify.json`). The previous controller, its report and its replays are kept in `walking/standing-lqr/v1-unfiltered/`.

```sh
python rig/standing_lqr.py design --source rig/walking/standing-reset/standing-g001160.json --tilt 1500 --integral 100 --ignore-pole-velocity --velocity-filter 0.045
python rig/standing_lqr.py verify
```

| Stage | Held-out | Stress |
| --- | --- | --- |
| 3 s | **5/5** | 5/6 |
| 6 s | **5/5** | 5/6 |
| 10 s | **5/5** | 5/6 |

**This is the first controller on the rebuilt rider to pass all three standing gates (3, 6 and 10 s).**

**Backward limit.** At −0.016 m/s the shoes now stay on the footrests (minimum 56 N, against 0 before). At −0.025 m/s the run passes. At −0.03 m/s the rider stays up for 10 s but averages 9.2° tilt against the 9° limit, the only remaining stress failure. At −0.035 m/s it falls with corrections at the cap for the whole run. That is a real strength limit at about twice the test push.

**Polish items, not blockers.**

- With no push, the rider leans up to about 10° around 0.8 s while the setpoint ramps from the mount pose to the equilibrium. It eases to 4° by 3 s.
- A backward push still produces a sharp 19° lurch at 0.19 s before the rider recovers. The shoes stay on the footrests but their load dips to 56 N.

Both would look bad in a replay and could unload a foot at the wrong moment during stepping.

**Replays.** [Backward push before and after](walking/standing-lqr/backward-push-before-after.png): top left is the old controller at 0.39 s with the shoes off the pegs; top right is the new one at 0.39 s, 112% loaded; bottom left is the old one tipping back at 2.29 s; bottom right is the new one upright at 9.88 s. Full clips: [no push](walking/standing-lqr/lqr-nominal-10s.gif), [forward push](walking/standing-lqr/lqr-forward-push-10s.gif), [backward push](walking/standing-lqr/lqr-backward-push-10s.gif), and [the old bounce](walking/standing-lqr/v1-unfiltered/lqr-backward-push-bounce.gif).

## 7 December 2026 · Polish: settling lean and backward lurch

I wanted to polish the controller first, then start weight transfer.

**Diagnosis so far.**

- *Ramp length is not the cause of the 10° settling lean.* Ramps of 0.5, 1, 2 and 3 s peaked at 10.0°, 10.1°, 11.8° and 13.4°.
- *A lower correction cap trades one problem for another.* At 0.2 rad (instead of 0.3) the backward lurch fell from 19.3° to 13.9° and the shoes stayed loaded (271 N minimum), but with no push the rider sat at a 19° lean. The cap was too low to hold the equilibrium. Rejected.
- *Both effects come from the controller's own corrections, not from physics.* With corrections switched off for the first 0.3 s, peak lean in that window stayed at or below 0.4° under no push, +0.016 and −0.016 m/s. The CEM controller also stayed within 1.4°. With LQR corrections on, the torso pitched to 5.3° (no push), 10.7° (forward) and 19.3° (backward). LQR balances by pitching the torso at the hips.

**Two fixes written, not yet measured.**

1. *Lead-in path* (`--lead-in`). The straight-line ramp blends joint targets and body pose independently, so the path it asks for is not one the body can follow. The design now records the CEM controller's own path from the mount to the equilibrium, one sample per 12 ms. The LQR setpoint follows that path, then holds the equilibrium. The CEM controller cannot hold balance, but it gets there with about 1.4° of lean.
2. *Cheaper arm effort* (`--arm-effort`). A takeuma rider balances largely with the hands on the pole tops. A lower effort weight on shoulder and elbow motors should make LQR prefer arm corrections over pitching the torso.

**Results.** Each variant was scored on peak lean with no push, the backward-push lurch, the lowest shoe load, held-out starts at 3/6/10 s, stress starts, and the harder unseen set (24 starts, 10 s).

| Variant | No push: peak lean | Backward push: peak lean | Backward: lowest shoe load | Held-out 3/6/10 s | Stress | Harder (24) |
| --- | --- | --- | --- | --- | --- | --- |
| v2 (straight-line ramp) | 10.1° | 19.3° | 56 N | 5/5/5 | 5/6 | 24/24 |
| **Lead-in** | **7.4°** | **7.5°** | **314 N** | 5/5/5 | **6/6** | 24/24 |
| Lead-in, arm effort 30 | 7.3° | 7.2° | 277 N | 1/4/4 | 4/6 | 14/24 |
| Lead-in, arm effort 10 | 7.2° | 7.1° | 196 N | 0/4/4 | 2/6 | 15/24 |
| Lead-in, arm effort 3 | 7.2° | 7.2° | 150 N | 0/5/4 | 3/6 | 7/24 |
| Ramp, arm effort 30 | 9.2° | 16.8° | 149 N | 4/5/5 | 6/6 | 23/24 |
| Ramp, arm effort 10 | 8.8° | 11.6° | 112 N | 1/5/5 | 5/6 | 22/24 |

**What worked.** The lead-in path. Following the CEM controller's own route from the mount into balance cut the backward lurch from 19.3° to 7.5° and kept the shoes firmly loaded (314 N minimum instead of 56 N). It also passed every stress start at 10 s for the first time. The straight-line ramp had asked the body to move along a path it could not follow, and the controller's attempts to force it produced the torso swings.

**What did not work.** Cheaper arm effort. Every arm-effort variant lost held-out or stress passes, and the cheaper the arms, the worse the result. The intuition that a takeuma rider balances "with the hands" did not carry over to this controller. Making arm motion cheap probably lets LQR rely on arm motions that disturb the grasp and the footrest contact. The option stays in the code (`--arm-effort`) but is not used.

**One regression.** With no push, the lean after settling is a little higher with the lead-in: 6.1° around 3.5 s against 3.7°. Mean tilt over 10 s on the harder set is the same (4.8° against 4.7°).

**Promoted controller (v3).** `walking/standing-lqr/lqr-controller.json`, v2 plus `--lead-in` (149 recorded samples, 1.78 s). v2 and its replays moved to `walking/standing-lqr/v2-velocity-filter/`.

```sh
python rig/standing_lqr.py design --source rig/walking/standing-reset/standing-g001160.json --tilt 1500 --integral 100 --ignore-pole-velocity --velocity-filter 0.045 --lead-in
```

| Stage | Held-out | Stress |
| --- | --- | --- |
| 3 s | 5/5 | 5/6 (−0.03 backward: 10.6° RMS) |
| 6 s | 5/5 | 5/6 (−0.03 backward: 9.1° RMS) |
| 10 s | 5/5 | **6/6** |

New replays: [no push](walking/standing-lqr/lqr-nominal-10s.gif), [forward push](walking/standing-lqr/lqr-forward-push-10s.gif), [backward push](walking/standing-lqr/lqr-backward-push-10s.gif).

The LQR gain calculation was also moved into a shared `gain_at()` function so other scripts can re-linearize at new balance points. The refactored design command reproduces the v3 gain bit for bit.

## 7 December 2026 · Weight transfer experiment (set-up)

[weight_transfer.py](weight_transfer.py) shifts the rider's weight onto one stilt and back while standing in place. This is the move before lifting a pole.

- **Mechanism.** A parallelogram leg shift: both hip rolls by θ and both ankle rolls by −θ, so the pelvis slides sideways while the shoes stay flat. The pelvis position is corrected so the shoes stay put. A few inverse-kinematics iterations on the arm joints keep the palms on the grips.
- **Control.** The standing LQR controller tracks this moving setpoint and keeps balance. Joint targets move with the joints, and gravity-torque offsets are kept.
- **Profile.** Settle 3 s, shift over 2 s, hold 2 s, shift back over 2 s, hold 2 s.
- **Measured.** The share of tip load on the left pole during the hold (minimum and mean) and at the end, the lowest load on the unweighted (right) shoe, the lateral CoM offset, peak lean, and falls. A sweep over shift angles of 0.05–0.35 rad finds how far the weight can move. A GIF option draws a left/right load bar under a three-quarter front view.
- **Success criteria.** The goal for "ready to lift a pole" is at least 80% of the load on one tip for the 2 s hold, no fall, both shoes still on their footrests, and a return to about 50/50.

## 7 December 2026 · Weight transfer: what happened, in order

All runs settle 5 s, then shift. "Share" means the left tip's share of the total tip load (50% is even). Files are in [walking/weight-transfer/](walking/weight-transfer/).

**1. One standing LQR controller, no changes: about 59% maximum.** Tracking the shift with the v3 standing gain worked up to about 59% on the left tip. Past that, the off-centre stance needs different torques and the roll dynamics change, so the rider fell.

**2. Gain scheduling.** `ScheduledShift` stores knots: settled closed-loop states at growing shifts, each re-linearized with the same LQR weights. Between knots it blends poses (`mj_differentiatePos`/`mj_integratePos`) and gains linearly. Beyond the last knot it extrapolates the pose kinematically.
- *Bug found:* knot 0 was first taken at the design equilibrium, but the controller actually settles elsewhere (knees differ by about 0.24 rad). Knot 0 is now the settled state after 5 s, and the integral resets when the schedule takes over.
- *Missing term:* nothing penalized the rider's lateral position, so off-centre stances drifted sideways. A Q penalty on rider-vs-pole-tops lateral offset (`--lateral`) fixed the drift: settled share 73% at 0.075 rad.

**3. The 73% wall.** Beyond 0.075 rad, everything fell.
- At 0.0875 rad the load reached 89% for about half a second, then the unloaded right shoe drifted 67 mm across its footrest (half-width 53 mm) and the rider fell.
- First guess: the shoe slides on its footrest. I added an LQR penalty on each shoe's sideways offset across its footrest (`--foot-hold`). Every such schedule fell 0.31 s into the shift. That turned out to be a bug (point 5), not the idea.
- **Footrest review.** I kept the deliberate footrest geometry and MuJoCo default contact values. The control changes to test were a slower ramp, tracking shoe load and friction, backing off on slip, and checking knee headroom. A lip on the footrest would be a separate design variant.
- *Measured (trace at 0.0875 and 0.079):* the shoe was **not** slipping. Friction use peaked at T/N 0.62 against μ = 1.25. The real failure: with the shift angle held constant, the load **kept moving** onto the left (72% → 87%) while the loaded knee sagged by 0.18 rad. That is a runaway, not a slide. The shoe drift came after, as a consequence. No actuator was saturated (peak torque 33 N·m).
- *Tried and rejected:* an outer loop on measured share (`ShareTracking`) that adjusts the shift angle to hold a target share. The share lags the angle by about 0.4 s, the integral wound up, and it overshot past the tipping point. Every target fell, even 70%. The code stays for the record.
- *Also seen:* re-linearized knots at large shifts were **worse** than the near-centre gains. With the 0.075 knot in the schedule, even 0.075 rad no longer settled. Truncated to knots ≤ 0.05 with kinematic extrapolation, it reached 83% at 0.09 rad. Out and back, though, the share crept up during the hold, the return overshot to 89% on the *right*, and the lean peaked near 30°.

**4. Cause: an unpenalized sway mode.** The LQR penalized rider roll and rider-vs-pole-tops offset, but not the mode where **both poles tilt sideways together** and carry the rider with them. That moves the centre of mass over the tips, which directly changes the load split, yet it cost almost nothing. New Q term (`--sway`, `com_sway` in `gain_at`): the lateral offset of the rider's centre of mass from the tip midpoint, built from `mj_jacSubtreeCom` and the tip Jacobians.

**5. Bug: ctrl zeroed in knots with foot-hold and sway.** Both new penalty blocks called `mj_resetData(rig.data)` to evaluate Jacobians, which zeroed `data.ctrl`. The schedule builder then read `d.ctrl` as the knot's motor commands, so every such knot told all motors "zero" and the rider collapsed the moment the schedule took over. That explains the 5.31 s falls with foot-hold. Fixed: the penalties use a scratch `MjData`, and knots copy qpos/ctrl before linearizing. Linearization itself is deterministic: the same gain fresh or after a run, dA = dB = 0. An earlier "max gain 19 vs 110" puzzle was this zeroed ctrl.

**6. After the fix, one gain set (knot 0 only, lateral 1e6):**

| Shift (rad) | lateral only | + sway 1e6 | + foot-hold 1e5 |
|---|---|---|---|
| 0.075 | ok, 69%, end 43% | ok, 61%, end 50% | ok, 60%, end 49% |
| 0.09 | fell | ok, 64% | ok, 62% |
| 0.12 | fell | ok, 69%, lean 7.4° | ok, 67% |
| 0.15 | — | fell | fell |

With the sway term every shift up to 0.12 rad completes and returns to exactly 50%. Peak lean drops from about 30° to 7.4°, the share holds steady (min ≈ mean), and the unloaded shoe stays within 3–9 mm of centre. Sway 1e5, 1e6 and 1e7 give nearly the same result. The foot-hold term now works too: the shoe offset stays at 2.5 mm.

**7. Gain schedule with the sway term.** Knots every 0.025 rad (lateral 1e6, sway 1e6): 53.7%, 57.5%, …, 66.0% at 0.100, 70.3% at 0.125. At 0.150 the knot did not settle. Finer 0.0125 rad knots reached 72.6% at 0.1375. Adding foot-hold 1e5 to the schedule stopped earlier (fell at 0.1375). At 0.15 rad the share holds about 75% for 3 s while both knees slowly flex (−0.06 → −0.31 and −0.14 → −0.42) until the rider sinks and falls, with no actuator saturated. A higher LQR height weight (10 → 1e3, 1e4, 1e5) changed nothing.

**8. Review: is a static 80% needed?**
1. No. The 80%-for-2 s gate was a benchmark, not a requirement for walking. Real takeuma stepping is dynamic: from a stable ~70% shift, lift the unloaded pole with arm and leg together while the rest of the load swings over. Gate liftoff on low right-tip load, the shoe staying on its board, and the centre of mass (position *and* velocity) being recoverable over the left tip for the planned time in the air.
2. A static 80% would need the CoM offset commanded directly (about 100 mm left of the tip midpoint), with a solver finding a feasible pose, not more parallelogram.
3. The knee creep is most likely the extrapolated reference beyond the last knot carrying old torque offsets. Log knee reference/command/torque, and check drift over the whole end of the hold before accepting a knot.

### Checkpoint: weight transfer to 70%, out and back

**Change of approach:** I chose option 1 and dropped the static 80% target in favour of the dynamic lift from the stable 70% shift. The 80% row stays in the record as not reached statically.

Schedule [schedule-left-sway1e6-fine.json](walking/weight-transfer/schedule-left-sway1e6-fine.json) (lateral 1e6, sway 1e6, knots to 0.1375 rad). Out-and-back trials (settle 5 s, ramp 2 s, hold 2 s, return, 2 s tail), [sweep-sway1e6-fine.json](walking/weight-transfer/sweep-sway1e6-fine.json):

| Shift | Result | Left tip share in hold (min / mean) | End | Right shoe offset max | Peak lean |
|---|---|---|---|---|---|
| 0.100 rad | ok | 65.1% / 66.0% | 50.0% | 6.9 mm | 7.4° |
| **0.125 rad** | **ok** | **69.2% / 70.6%** | **49.9%** | **19.5 mm** | **7.4°** |
| 0.1375 rad | fell | — | — | — | — |

The 0.1375 knot is marginal: it settled once during the build (ramp 1.5 s, hold 3 s) but falls on the standard profile. Replay: [weight-transfer-70pct.gif](walking/weight-transfer/weight-transfer-70pct.gif) (still frame: [weight-transfer-70pct-hold.png](walking/weight-transfer/weight-transfer-70pct-hold.png)). The rider moves 70% of the tip load onto the left pole (474 N vs 198 N), holds it at 7.4° lean with both shoes seated, and comes back to an even split.

**Code changes in this round:** `gain_at` gained `com_sway` and `height` weights. The penalty blocks use a scratch `MjData` (bug fix). `weight_transfer.py` gained `--sway`, `--height`, `--extend`, `--limit`, the `ShareTracking` experiment (`--share`, rejected) and the right-shoe offset in trial summaries. A local name clash in `trial()` (`share`) was also fixed.

## 7 December 2026 · Right pole lift and replant (milestone A)



**Decision 1: lift dynamically from the 70% shift (option A), not a static 80% first.** Plan: raise the right grip with the arm while the leg follows the footrest. Start with 10 mm clearance, 150 ms rise, 60 ms in the air and 200 ms descent. Keep the scheduled double-support gain with the integrator frozen. Gate on low right-tip load. Pass means ≥10 mm for ≥50 ms, left tip drift ≤10 mm, no shoe loss, and 45–55% share for 2 s. When a run fails, find the first failing phase.

New file [pole_lift.py](pole_lift.py) (`PoleLift(ScheduledShift)`), outputs in [walking/pole-lift/](walking/pole-lift/). In order:

1. **A 10 mm planned lift never left the ground.** The right tip load only fell from 196 to 106 N. Position-controlled tracking lags, so the plan needs about 20–40 mm extra (`--extra`). Clearance is now measured from the resting tip height (the soft contact sinks about 3 mm).
2. **With enough lift the pole rises (up to 71 mm), but the rider topples right.** At 70% the centre of mass sits about 94 mm right of the left tip. Added a brief **over-shift push** (`--push`, extra shift angle over 0.3 s) and a **load gate**: lift when the right tip carries less than 15%. Push 0.05 rad threw the CoM 84 mm past the left tip; 0.02–0.03 rad is the usable range.
3. **The right shoe left its footrest.** On a planned foot path the shoe rose 117 mm above the peg and swung 140 mm fore-aft while the pole rose only 15 mm. Now the **leg follows the actual footrest**: the shoe target is the peg's current position relative to the pelvis, at the seat recorded at liftoff, pressed down 2 mm. Flight with ≥10 mm then lasted up to 0.19 s.
4. **The fall moved to after touchdown.** The right tip unloaded again on its own, the torso pitched (2° → 12.6° in 0.1 s), both shoes slid forward on their pegs and the left knee folded.
5. **Decision 2: fix the touchdown handoff first.** Implemented as a phase machine `wait → lift → landing → settled → done`. The first right-tip contact after confirmed flight cancels the descent. The grip blends to the measured pole height over 0.1 s. After 50 ms of continuous right-tip load, all references blend back to stance over 0.3 s. The integrator stays frozen and the leg keeps following the footrest until done. Metrics now cover the whole recovery and count any second liftoff.

**Checkpoint: first full lift and replant without a fall** (push 0.02 rad, planned 30 mm, `python rig/pole_lift.py run --clearance 0.01 --push 0.02 --extra 0.02`; [first-replant.json](walking/pole-lift/first-replant.json), replay [first-replant.gif](walking/pole-lift/first-replant.gif), slow motion ×5 around the lift):

| Phase | Time | Measure |
|---|---|---|
| liftoff command (gate) | 8.39 s | right tip <15% |
| flight | 8.46 s | 72 ms with right tip at 0 N, 3.8 mm clearance |
| first contact | 8.60 s | descent cancelled |
| settled | 8.71 s | 50 ms continuous load |
| done | 9.01 s | back on stance references |
| whole run | 14 s | no fall, peak lean 8.9°, left tip drift 4.3 mm, end share 46.6–51.7% |

I allowed 4 mm of real flight for this first replant test.

**Still failing:**
- A 0.12 s second liftoff of the right tip at 8.86–9.04 s, while the push eases out.
- Clearance is 3.8 mm, short of the 10 mm target.
- The result is **fragile**. Push 0.015, 0.025 and 0.03 rad, and planned heights of 40–60 mm, all fall after the replant (second liftoff, then pitch).

**Tried and rejected:** easing the push out from first contact instead of from settled. Every setting fell.

The end-of-run share range is now measured on a 0.1 s moving average; raw single-tick contact spikes read as low as 37%.

### After the first replant: the recovery problem

**Decision 3: fix the release first (option b).** Hold everything for 250 ms after settling, then ease out over 0.9 s, pausing whenever the right tip carries less than 20 N.
- *Result:* the right tip unloaded **during the constant hold** (344 → 54 N) while the centre of mass stood still. So the release is not the trigger. Release times of 0.3, 0.7, 0.9 and 1.2 s all fell.
- *Palm following the actual grip after touchdown* (2 mm press) made it worse: positive feedback, with second liftoffs of 0.7–1.0 s. Rejected; kept as `--no-grip-follow`, which is off in all later runs.
- *Lower base shift with a bigger push* (0.1 or 0.1125 rad plus 0.025–0.04 rad, so the total stays inside the static limit): all 8 combinations fell.

**The first replant was luck.** After refactoring the release into a progress variable I reproduced the surviving run exactly: the same event times to the millisecond (flight 8.460, contact 8.604, settled 8.712, done 9.012 s). Yet it falls, with the second liftoff growing from 0.12 s to 0.47 s. The only remaining difference is floating-point arithmetic, so the motion after the replant is chaotic. The "first full lift and replant" checkpoint above therefore does **not** count as a working controller. It shows the lift, flight and touchdown phases work, and that recovery does not.

**Decision 4: make the replant load-bearing (option c).** First probe which way the right-tip load responds to right-leg extension, with the palm latched in world coordinates at contact. Then close a loop that drives the tip to 15–20% of the load before releasing. A time-varying LQR (written: [tvlqr_lift.py](tvlqr_lift.py), not yet used) was deferred until there is a trajectory worth tracking.
- *Probe result:* right-leg extension bias of ±0.04 and ±0.08 rad barely changes the right-tip load. What shows up instead is a **rocking oscillation** between the tips after touchdown, period about 0.4 s and growing (per 0.1 s: 337 → 195 → 76 → 135 → 326 → 53 N). The second liftoff is the trough of that rocking.
- *Pole-velocity feedback:* the standing controller zeroes the pole-velocity gains (chosen for pushed starts). Recomputing the schedule's gains with them fed back ([schedule-left-sway1e6-fine-polevel.json](walking/weight-transfer/schedule-left-sway1e6-fine-polevel.json)) leaves the shift unchanged (70.6%, back to 50%) but does not save any lift (push 0.015–0.03 all fall).

**Status:** the lift itself works. The gate fires, the pole really leaves the ground (up to 14 mm), the leg rides the footrest, and touchdown is detected. What fails is **recovering after touchdown**: an undamped rocking between the tips that no tested scripted reference or gain change has damped.

### Pole twist: root cause of the post-touchdown rocking

**Decision 5: diagnose the rocking mode first** (before iLQR or PPO). Find the mode by finite-differencing the 12 ms closed-loop tick at recorded post-touchdown states, then target only that mode.

**Finding:** the dominant unstable closed-loop modes are built on `right_pole_base.rz`, **the right pole twisting about its own long axis** (|λ| up to 1.42 per tick), together with the knees, right elbow and rider yaw. Measured twist of the right pole: −5.3° at the liftoff command, **+14.3° within 60 ms in the air**, +13° at touchdown, then swinging +35°, −30°, +59° while loaded. The left pole stays within ±8°. That twist swings the footrest under the foot, which explains the shoes sliding along the pegs and the tip-load rocking.

**Why:** the grasp is a point `connect` (palm ↔ grip). It transmits no torque about the pole axis, and there is no wrist. The LQR gives pole positions zero weight and ignores pole velocities. While the tip is on the floor, tip friction holds the twist. Once the pole is in the air, nothing does.

**Decision 6: model change, a compliant twist-only grip** (option A). A hand wrapped around a bamboo pole resists twisting, and a soft weld would also stiffen pitch and roll, which is not wanted. New [grip.py](grip.py) adds a torsional spring-damper (k = 20 N·m/rad, c = 1 N·m·s/rad, capped at 8 N·m) between each hand and pole:
- It acts about the pole's current shaft axis, on the hand-relative twist since mount, so there is no preload.
- It runs in MuJoCo's passive-force callback, so every substep and every finite-difference linearization sees it.
- It is switched on per controller: the design JSON carries `"twist_grip"`, and `standing_lqr.py design --twist-grip K C CAP` creates one.
- *Isolation test:* zero preload at mount; a 0.2 rad twist gives −4.0 N·m about the shaft and 0 on pitch and roll; a 3 rad/s spin settles at 0.1–0.2° in both directions (about 3° without the grip).
- *Bug found and fixed:* with a Python passive callback installed, compiling a *new* model fails ("engine error: Python exception raised"). `grip.load_model()` compiles with the callback switched off; `Standing` uses it.

**Standing rebuilt on the grip rig** (same v3 recipe plus `--twist-grip 20 1 8`), at [walking/standing-lqr-grip/](walking/standing-lqr-grip/). Results match v3 exactly:
- held-out 5/5 at 3, 6 and 10 s; stress 5/6, 5/6, 6/6;
- harder starts **24/24 for both v3 and the grip version, mean tilt 4.61°** on a set regenerated by [hard_starts.py](hard_starts.py). The original harder-set script was scratch, so this regenerated set is compared side by side.

**Weight transfer rebuilt on the grip rig** ([schedule-left-grip-fine.json](walking/weight-transfer/schedule-left-grip-fine.json)). Knots: 53.6%, 57.5%, 61.6%, 66.0%, 70.8% at 0.125 rad, 72.9% at 0.1375; 0.150 fell, as on the old rig. Out and back at 0.125 rad: **70.6% mean on the left tip (min 68.2%), back to 50.0%, peak lean 7.4°, right shoe within 17.7 mm**. That passes the gate of ≥69% over the hold, measured on the mean; the minimum is 0.8 points under.

**Lift on the grip rig** (same timings; two release recipes; push 0.015–0.03 rad): **all fall**.
- Small pushes (0.015–0.02): the footrest heading now stays within the 10° gate (7.8–9.4°), but the tip barely clears (2–2.6 mm), and a second liftoff still happens.
- Larger pushes (0.025–0.03): the twist is back (30–76°, likely at the 8 N·m grip cap), and the pole is flung up to 257 mm.
- *Mode analysis on the grip rig:* the dominant unstable mode is now the **whole rig yawing**: both poles' twist together with rider yaw and the right shoulder roll. It oscillates at 0.19–0.20 rad per tick (**period 0.38–0.40 s**, matching the ±0.19 prediction), with |λ| 1.11–1.23. With one tip barely loaded, little resists yaw, and the LQR (built in double support) gives rider yaw zero weight.

**Next (Decision 5, step 3):** a landing-only gain, re-linearized at a post-touchdown state, with a penalty on that yaw mode's rate (rider yaw and pole twist rates), blended in once both tips are loaded. Gate: the next two rocking peaks shrink during a 1 s fixed-shift hold, no second liftoff, and the full lift gate on the nominal plus two nearby cases.

**New options in [pole_lift.py](pole_lift.py):** `--release`, `--hold-after`, `--pause-load`, `--palm-latch`, `--leg-bias`, `--load-target/--load-gain/--load-ramp` (written, not yet tested), `--no-grip-follow`, `--decay-from`.

### Landing gains: why they did not work (Decision 5, step 3)

All of these ran on the twist-grip rig.
- **Static landing gain** ([landing_gain.py](landing_gain.py)). The gain is re-linearized at the recorded `settled` state, with a yaw-rate penalty (rider yaw and both pole twists, weights 0 to 10,000) and pole velocities fed back. Closed-loop eigenvalues were checked at contact +0.05, 0.15, 0.30 and 0.45 s. No single gain stabilizes the later states: max |λ| 1.14–1.45.
- **Controllability check.** A gain designed *at* each check state does stabilize that state (|λ| = 1.0000), so the yaw mode can be controlled locally.
- **Online re-linearization** (`--relin-every N`): every 1–3 ticks the 12 ms dynamics are finite-differenced at the current state and the Riccati solve is warm-started. All four runs fell, with second liftoffs of 0.42–1.02 s and footrest heading 12–17°.
- **Easing the push out from contact** (`--decay-from contact --push-fall 0.2/0.4`), with and without re-linearization: second liftoffs of 0.12–0.83 s, all fall.

### Decision 7: the replant as a reverse weight transfer (option B)

a gain that stabilizes each state still chases a reference the rider may not be able to follow. So make the landing a load-bearing move along the verified schedule. `--reverse` does this:
- From first contact, hold the shift, then blend it over 0.4 s to the verified 0.125 rad knot. This removes the push.
- Keep the palm latched in world coordinates.
- Wait until the right tip has carried ≥25% of the tip load for 150 ms, with the right shoe seated (>100 N) and the pole twist rate below 0.5 rad/s. Only then run the schedule back to 50/50 over 2 s.

`--approach-h/--approach-rate` slow only the last few millimetres of the descent.

*Result:* 6 variants, all fall; the gate never fires. A per-tick trace showed the failure was not the gain at all:
1. **The right shoe unseats during the descent.** Its load goes 148 N (8.47 s) → 103 N → 0 N (8.57 s) while the tip is still in the air, and it stays at 0 N to the fall.
2. **The whole rig yaws about the left tip:** 5° while airborne, 13° just after contact, then still turning as it falls.
3. **The pole lands tilted.** The grip-height reading is −24 mm, which works out to roughly 10° of tilt.

Torsional tip friction (`condim 4`) did not help (tested without re-linearizing the gains).

### Decision 8: keep the shoe seated during the descent

Press the shoe 2, 6 or 12 mm into the board along its normal, and optionally pause the planned descent while the shoe carries less than 50 N (`--descent-press`, `--shoe-hold`). **In all six runs the shoe stayed at 0 N, and pressing harder made it much worse.** Pole tilt at contact rose from 12° to 21–68°, and the pole tip swung up to 1.17 m. The pole was pendulating.

**Root cause: the grasp.** The palm is a point `connect`, plus a grip that resists only twist. In the air the pole hangs from one point. Its pitch and roll are held only by the footrest, a contact that can push but not pull. Pressing the foot down just rotates the pole about the palm, so the shoe can never stay loaded.

### Decision 9: a grip that also resists tilt (model change)

A wrist resists bending the pole away from the forearm, so [grip.py](grip.py) now has an optional bounded tilt spring-damper:
- **Settings:** `tilt_stiffness` 60 N·m/rad, `tilt_damping` 4 N·m·s/rad and `tilt_cap` 15 N·m. The cap bounds the norm of the tilt torque.
- **How it works:** it acts on the pole's swing relative to the hand since mount, perpendicular to the shaft, as equal and opposite torques. Twist keeps its own 20 / 1 / 8 setting.
- **Flag:** `standing_lqr.py design ... --twist-grip 20 1 8 --tilt-grip 60 4 15`.
- **Isolation test:** preload at mount 0.0. A 0.1 rad tilt gives −6.0 N·m and a 0.5 rad tilt is capped at 15.0 N·m. Twist is unchanged (0.1 rad gives −2.0 N·m), and a 3 rad/s swing is damped at −12 N·m.

**Standing on the tilt-grip rig** ([walking/standing-lqr-grip3/](walking/standing-lqr-grip3/), same v3 recipe):
- held-out 5/5 at 3, 6 and 10 s; stress 5/6, 6/6, 6/6 (the previous grip rig had 5/6, 5/6, 6/6);
- **harder starts 24/24, mean torso tilt 1.65°** (4.61° before).

**Weight-transfer knots rebuilt** ([schedule-left-grip3-fine.json](walking/weight-transfer/schedule-left-grip3-fine.json)): 53.9, 58.2, 61.9, 66.2, **70.4% at 0.125 rad**, 72.4% at 0.1375 rad; 0.150 did not settle. Out and back at 0.125 rad: 70.6% mean hold, completes.

**Lift on the tilt-grip rig** (`--reverse`, 2 mm press, push 0.02/0.025/0.03):
- **The shoe now stays seated:** 90–177 N after contact. Pole tilt at contact is about 5°, the gate fires, and the schedule returns to 50/50.
- **But the rider fell 0.3–0.6 s after the return finished.** The trace showed the tips rocking as soon as the palm release completed, while the leg was still following the peg. For the whole 2 s return, the right leg had no stiffness of its own against the pole.
- **Fix: `--leg-blend`.** In the release, the leg target blends from peg-following back to the stance reference, together with the palm, over 0.9 s.
- Running the integrator during the return (`--thaw`) made no difference.

### Checkpoint: first clean lift and replant (not yet the full gate)

```
python rig/pole_lift.py run --controller rig/walking/standing-lqr-grip3/lqr-controller.json --schedule rig/walking/weight-transfer/schedule-left-grip3-fine.json --clearance 0.01 --push 0.02 --extra 0.02 --release 0.9 --no-grip-follow --palm-latch --reverse --leg-blend
```

The run is saved as [replant-tiltgrip.gif](walking/pole-lift/replant-tiltgrip.gif) and [replant-tiltgrip.json](walking/pole-lift/replant-tiltgrip.json). It is deterministic: re-running reproduces the same events.
- The rider stands, shifts 70% onto the left stilt and lifts the right pole off the ground. The pole goes back down, the shoe stays on the footrest, and the rider returns to 50/50 and stands until 14 s.
- **No second liftoff.** Footrest heading stays within 3.5° and left-tip drift is 1.7 mm. The final 2 s share is 48.6–51.8%. Peak lean is 14.6°.
- **What it misses:** the gate is ≥3 mm of clearance for ≥50 ms. Here the tip is clear for **24 ms, peaking at 3.4 mm**. Longer air time (0.12 or 0.2 s) or more commanded lift (35 mm) does not raise it; with longer air the rider falls.
- **Pushes 0.025 and 0.03 still fall.** A nearby-push variant does not pass yet.

**Why the clearance is stuck.** During the lift the right shoe still carries 250–290 N and the right tip 130–226 N. The centre of mass is still 82–128 mm right of the left tip, so the arm is lifting the pole against the rider's own weight on the footrest. The tip only leaves the ground at the peak of the push. The rig also yaws about 10° during the push; about half of that comes from the shift itself, since a control run without the lift yaws 5–10° and survives.

**Decision 10 (next):** unload the right leg just before lifting. Flex the right knee and hip, rate-limited and with the ankle compensating, so the shoe load drops into 20–50 N while the sole stays seated. Trigger the arm only when the right tip is below 10% of the tip load for 2 ticks and the rider is still moving toward the left tip. Gate: ≥3 mm for ≥50 ms, the shoe stays seated, no second liftoff, ≤10 mm drift, 45–55% at the end. If the flexion unseats the shoe before the gate fires, work on the centre-of-mass transfer instead.

**Result (`--unload-rate 0.3–1.5`, cap 0.15 rad, `--lift-share 0.10`):** the flexion never unloads the shoe. Even at the 0.15 rad cap the right shoe keeps 98–132 N; the pelvis just drops. The gate fires at right-tip share 0.05–0.09. The best run held 48 ms at ≥3 mm, peaking at 5.6 mm, but **every variant falls** (second liftoffs of 0.06–0.86 s). With push 0.015 the gate never fires. So the limit is the centre-of-mass transfer.

### Decision 11: a deliberate right-to-left sway

From the 0.125 rad shift, ease back toward the right (`--sway-back`, over `--sway-back-s`), then swing left over `--push-rise` and brake near the left tip. Test the transfer alone first (no lift): the centre of mass within 25 mm of the left tip, lateral speed < 0.08 m/s, right tip < 10% and both shoes > 30 N, for ≥100 ms (`transfer_window_s`).

*Result:* push 0.03–0.06 × sway-back 0/0.02/0.04 (12 runs). Only push 0.03 without the sway-back survives (closest approach 73 mm, final 45.5–53.1%); none passes the window.

*The useful trace* (push 0.04, no lift):
- The right tip leaves the floor **by itself for 0.5 s** (8.28–8.79 s) while the right shoe stays seated (120–240 N).
- The rider's lean grows from 4° to 21° during that window, and the rider falls when the tip slams back.

**So the limit is not the transfer: the double-support LQR cannot balance on one stilt.**

### Decision 12: a single-support gain

[single_support.py](single_support.py) records that no-lift run. It confirms the contact set at every check tick (left tip touching, right tip 4–39 mm up), then designs gains at 8.35, 8.40 and 8.45 s. Each design uses the standing weights, a yaw-rate penalty of 100, and a sway term (0, 10⁴ or 10⁶) on the *whole-rig* centre of mass over the left tip. `--ss-gain` switches the gain in after 2 ticks with the right tip < 5 N above its rest height, and out after 2 ticks > 30 N. The integrator is frozen while it is active.
- Eigenvalues: open loop 1.033–1.038. Each gain gives 1.000 at its own state but 1.01–1.17 at neighbouring single-support states.
- In replay **all fall**. Lean grows to 20–38°, and **the right shoe now unseats (0 N)**; without the gain it kept 50 N. Nearby pushes (0.035, 0.045) behave the same.
- *Reading:* the gain regulates toward the schedule's reference, extrapolated past the last knot, which is not an equilibrium on one stilt. This is the same failure as the landing gains.

### Decision 13: is there a real one-stilt stance?

[one_stilt.py](one_stilt.py) solves for one. It runs damped Gauss–Newton over all 34 pose directions plus the 16 motor commands. The residual is the forward-dynamics imbalance at zero velocity: MuJoCo's own contact, grip and friction model, so static friction counts. Penalties keep the right tip ≥5 mm up, both shoes ≥30 N, no right-tip load, and commands in range.
- With the residual in accelerations it stalled on the pole twists: a twist has almost no inertia, so negligible torques dominated. **With the residual in generalized force it converged:**
  - max imbalance 2.0 N;
  - whole-rig centre of mass 1.0 / 2.5 mm from the left tip;
  - right tip 5.0 mm up;
  - shoes 496 / 92 N, left tip 672 N;
  - lean 6.8°; one command about 0.01 past its range.
- **A static one-stilt stance exists.**
- **Hold test** (`one_stilt.py hold`): an LQR at that stance has closed loop 1.0000, but its gains are 590–640 versus about 110 for standing.
  - Nominal 1 s: lean 6.8° → 6.3°, but one shoe reads 0 N at some tick.
  - **Lateral kicks of ±0.03 m/s fall** (lean 27–61°).
- With a point tip there is no ground torque for side-to-side balance on one stilt. Only internal momentum is left, so the stance exists but cannot be held against tiny pushes. That matches real takeuma, where a rider never stands on one stilt.

**Decision (set in advance):** if the one-stilt stance cannot be held, move the transfer, lift and replant to **iLQR**: a short dynamic step can work where a static one-stilt hold cannot.

### Decision 14: iLQR spec for transfer, lift and replant

1. **Horizon and seed.** Start from the settled 0.125 rad shift, just before the push, and optimize 3.6 s (300 ticks of 12 ms). End at the centred standing pose with low velocity and both tips loaded. Seed with the command trace of the clean push-0.02 replant, padded with standing commands, and stretch its airborne interval toward 60 ms step by step.
2. **Controls.** Optimize the 16 position-actuator targets directly, with no LQR inner loop, within the command and slew limits. Penalize command changes, with the previous target carried in the state. Play back the feedforward plus the iLQR feedback gains, then hand back to standing v3.
3. **Cost.** Each term is `dt × weight × (normalized error)²`; one-sided terms only count when a limit is crossed.

   | Term | Weight | Scale |
   |---|---|---|
   | Right-tip clearance below 3 mm, in the 60 ms flight window | 20 | 3 mm |
   | Shoe–peg separation | 20 | 5 mm |
   | Left-tip drift | 10 | 10 mm |
   | Torso tilt | 5 | 10° |
   | Pole heading | 5 | 10° |
   | Downward touchdown speed (near contact only) | 5 | 0.05 m/s |
   | Command deviation from the seed | 0.5 | 0.1 rad |
   | Command slew | 1 | the existing limit |

   A terminal cost covers the centred pose, velocity and load split.
4. **Contacts.** Seed the liftoff and touchdown windows from the saved run, but let MuJoCo decide the actual contact times. Do not trust a derivative whose perturbation crosses a contact switch. Accept a step only after a full nonlinear rollout, and re-linearize on the accepted trace. Budget: 30 accepted iterations or 10 consecutive rejected ones.
5. **Pass.** ≥3 mm for ≥50 ms, one replant with no second liftoff, both shoes seated, ≤10 mm left-tip drift, and 45–55% for 2 s after the handback to v3. Then repeat with two small opposing lateral pushes before raising the clearance.

**Implementation:** [ilqr_lift.py](ilqr_lift.py).
- **Seed.** A `Recorder` re-runs the clean replant checkpoint and stores 300 ticks from 8.004 s. The optimizer's own rollout reproduces that recording **exactly** (qpos gap 0.0), so the seed is a faithful starting point.
- **Optimizer.** Residual Jacobians come from finite differences on kinematics. Dynamics come from `tick_dynamics`. The augmented state carries the previous command. Gauss–Newton backward pass with a Levenberg term; line search α ∈ {1 … 0.02} on full rollouts.
- **Playback** (`ilqr_lift.py play`): the schedule until 8.004 s, then `u_k + K_k·dx` (correction capped at 0.3), then the schedule's centred knot with the integrator and velocity filter restarted. `--kick` adds a lateral push at the plan start; `--gif` renders it.
- About 36 s per iteration.

**Run 1** (original weights; [log](walking/pole-lift/ilqr-optimize-run1.log)): cost 919 → 13.6 in 16 accepted iterations, then mostly rejections; stopped at the plateau. Plan snapshot: [ilqr-plan-iter16.pkl](walking/pole-lift/ilqr-plan-iter16.pkl).
- **Playback:** survives the nominal run and ±0.03 m/s lateral kicks. Lean peak 7.4° (the scripted replant reached 14.6°), left-tip drift 2.8 mm, final share 43–56%.
- **But it never lifts.** Airborne 0 s, max rise 2.6 mm with the tip still loaded. Replay: [ilqr-iter16.gif](walking/pole-lift/ilqr-iter16.gif). Reports: `ilqr-iter16-play-kick*.json`.
- **Why:** the clearance term was too weak to matter. Five ticks × dt × 20 × (deficit/3 mm)² is at most about 1.2 of the 13.6 total, so the optimizer bought balance by giving up the lift. The target was also wrong: "3 mm above the loaded resting height" is only just touching, because the soft contact sinks about 3 mm.

**Run 2** (my change, logged here): clearance target 6 mm above the loaded rest and clearance weight 2000. A missing lift now costs about 480, so it cannot be traded away. Same seed and other weights. Log: [ilqr-optimize-run2.log](walking/pole-lift/ilqr-optimize-run2.log). Cost went 1065 → 414 → 237 → 74 → 51 → 50.9 (iteration 5) → 49.7 → 26.6 → 19.6 → 19.1. Plan snapshots were saved at iterations 3, 5 and 6.
- **Iteration 3** (playback): ≥3 mm for 96 ms, one airborne stretch, survives. It fails only on the final share (44%). −0.03 m/s passes; +0.03 m/s falls.
- **Iteration 5** (playback): nominal ≥3 mm for **108 ms**, peak 5.6 mm, one airborne stretch, drift 2.7 mm, lean 8.2°, final share 48.8–52.5%. **Both ±0.03 m/s lateral kicks pass every criterion.** The nominal run showed one 12 ms tick with the right shoe at 0 N (11.366 s, about 2.8 s after touchdown).
- **Iteration 6** is a regression (nominal final share 40.9%), saved as [ilqr-plan-run2-iter6.pkl](walking/pole-lift/ilqr-plan-run2-iter6.pkl).

**Is the shoe unseated at 11.366 s? (2 ms replay.)** No. Across that interval the shoe and peg overlap by 4.0–4.6 mm throughout. The shoe–peg contact count switches between 1 and 2 points, and in the single 2 ms step at 11.366 s the normal force reads 0 while the overlap is 4.60 mm. The next step reads 89.6 N. This is a contact-point regeneration sample, not the foot lifting.

**Revised "seated" rule.** No shoe below 1 N for ≥2 consecutive ticks anywhere, and no dropout at all from the first liftoff to 150 ms after touchdown. It is in `ilqr_lift.py play` as `seated`, `shoe_dropout_longest_ticks` and `shoe_dropout_critical`.

### Checkpoint: `ilqr-lift-replant-01`, first lift and replant to pass the gate

Plan [ilqr-lift-replant-01.pkl](walking/pole-lift/ilqr-lift-replant-01.pkl) (run 2, accepted iteration 5). Replay [ilqr-lift-replant-01.gif](walking/pole-lift/ilqr-lift-replant-01.gif), report [ilqr-lift-replant-01.json](walking/pole-lift/ilqr-lift-replant-01.json), manifest [ilqr-lift-replant-01.manifest.json](walking/pole-lift/ilqr-lift-replant-01.manifest.json), test logs in [ilqr-lift-replant-01-tests/](walking/pole-lift/ilqr-lift-replant-01-tests/).

```
python rig/ilqr_lift.py play --plan rig/walking/pole-lift/ilqr-lift-replant-01.pkl [--kick V] [--kick-x V] [--shift N]
```

| Test | Result |
|---|---|
| nominal | **pass**: 108 ms ≥3 mm, one liftoff, seated, drift 2.7 mm, lean 8.2°, final 48.8–52.5% |
| lateral kick ±0.03 m/s | **pass / pass** (final 45.8–52.1% / 47.3–51.9%) |
| plan timing ±1, ±2 ticks (12–24 ms) | **pass ×4** |
| fore-aft kick +0.005 m/s | pass |
| fore-aft kick −0.005 m/s | survives, final share 43.4% (fails the share range) |
| fore-aft kick ±0.01, ±0.02 m/s | **falls** |
| diagonal kicks (±0.02, ±0.02) m/s | **fall ×4** |

**What changed to get here:** the trajectory optimizer replaced every scripted phase. It plans the push, lift, flight, touchdown and return together, and its time-varying feedback holds the plan against sideways pushes and timing errors.

**What it does not do yet:** resist front/back pushes. The margin is under 0.01 m/s. The iLQR cost has only a weak tilt term (weight 5) and no fore-aft-specific terms, so its feedback gains barely act on pitch. The standing LQR, which handles fore-aft pushes well, is off during the 3.6 s window.

**Next (robustness before raising the clearance to 10 mm):** make the plan's feedback hold fore-aft pushes. Candidates: a stronger pitch/fore-aft term in the iLQR cost, or optimizing over several perturbed starts at once.

### Attempt 02: cost reweighting for fore-aft pushes

- **Changes I made to `ilqr_lift.py`:**
  - `--init` warm start from a saved plan;
  - pitch, fore-aft centre-of-mass and recovery cost terms (`--pitch-weight`, `--fore-aft-weight`, `--feedback-mu`);
  - `--robust-kick-x`, which scores updates against both kick directions;
  - a handback blend.
- **Runs:** six optimizer variants (`ilqr-plan-02*.pkl`, `ilqr-optimize-02*.log`), 18 accepted updates in total.
- **Result:** the best plan (`ilqr-plan-02-feedback.pkl`, gate re-run in `ilqr-lift-replant-02-tests/feedback-recheck/`) passes the same 5 of 13 cases as `-01`: nominal, ±0.03 lateral, ±2-tick timing. **Every fore-aft and diagonal kick still falls**, with 3–9 airborne stretches and lean around 38°. Nothing was promoted, and `-01` is unchanged (hashes checked).
- **My read:** reweighting the cost did not move fore-aft robustness at all. The standing LQR alone tolerates much larger fore-aft pushes, so the suspect is the iLQR's own time-varying gains, used for the whole 3.6 s including long double-support stretches.

**Attempt 03:** first find the tick and phase where a −0.01 m/s fore-aft kick departs from the plan. Then *splice gains*: track the same plan, but use the schedule's LQR gains whenever both tips carry load, and the iLQR gains only around the flight.

## Next steps (proposed)

1. ~~Fix the backward bounce.~~ Done (velocity filter, above). The 10° settling lean and the backward lurch remain as polish.
2. **Use LQR as the baseline the plan asks for.** The plan's next controller is PPO with full body state. LQR gives PPO a fixed comparison and a possible starting point: PPO can learn a residual on top of LQR, or imitate it first.
3. ~~Move on to weight transfer.~~ Done to 70% out and back (checkpoint above).
5. **Next milestone: a single dynamic lift and replant of the right pole**, starting from the 70% shift. Ramp the right tip load to zero while arm and leg lift together, gate liftoff on a recoverable CoM over the left tip, replant, and return to 50/50. Open items: the knee creep past the last knot, and logging knee torques before accepting knots.
4. **Dashboard.** It still shows only the CEM run. It needs an LQR panel or a link to these replays.

### Attempt 03: gain splicing

**Diagnosis (the useful part).** The −0.01 m/s fore-aft kick departs from the nominal run (more than 2× its initial normalized deviation) at **tick 5, 8.066 s**. That is in double support, **240 ms before liftoff**, and mostly pitch (2.35°). Per-tick data: [deviations.csv](walking/pole-lift/ilqr-lift-replant-03-tests/diagnosis/deviations.csv).

**Splicing.** New `play` options: `--trace`, `--splice`, `--splice-blend`, `--splice-gains`. The splice tracks the same plan but blends in the schedule's feedback (its own filtered velocity and tip-relative reference) whenever both tips carry more than 30 N. Best variant: **5/13, the same as `-01`**. The 48 ms blend and the re-linearized-gain variant each passed 4/13. Every fore-aft and diagonal kick still falls. Nothing was promoted. Reports: [ilqr-lift-replant-03-tests/](walking/pole-lift/ilqr-lift-replant-03-tests/).

**My read:** the run departs while both tips are loaded, and even the schedule's own gains do not hold it. So the fore-aft weakness is likely in the 70%-shifted stance itself, not in the iLQR plan. The schedule knots were built with lateral and sway weights of 10⁶ and nothing on fore-aft, and they were never tested with fore-aft pushes.

**Attempt 04:** control experiments first. Apply the same fore-aft kicks to:
- the shift hold alone;
- the scripted replant;
- centred standing.

If the shift hold is the fragile one, rebuild the knots with a fore-aft LQR term (`gain_at(..., fore_aft=W)`, not yet wired into `build_schedule`), then re-seed and re-optimize the iLQR on the new knots.

### Attempt 04: where does the fore-aft weakness live?

Control experiment, each kick applied at 8.004 s ([probe.py and reports](walking/pole-lift/fore-aft-04/)):

| Fore-aft kick (m/s) | Centred standing | Shifted hold and return (no lift) | Scripted replant |
|---:|---|---|---|
| 0 | survives (2.2°) | survives (5.5°) | survives (14.6°) |
| −0.01 / +0.01 | survives / survives | survives / survives | **falls / falls** |
| −0.02 / +0.02 | survives / survives | survives / **falls** | falls / falls |
| −0.03 / +0.03 | **falls / falls** | falls / falls | falls / falls |

- **The lift is what loses the margin.** The shifted hold alone survives ±0.01 m/s; both the scripted and the iLQR lifts fall at that size.
- **The base controller's fore-aft margin is small.** Centred standing falls at ±0.03 m/s applied at 8 s, although `verify`'s stress starts pass ±0.03 when applied at mount.
- **Fore-aft knot weights** (new `weight_transfer.py schedule --fore-aft W`):
  - 1e4: the 0.125 rad knot did not settle.
  - 1e6: 70.6% mean hold, returns to 49.9%, but still falls at +0.02 and regresses at −0.02.

  Neither fixes it. The conditional iLQR re-seed was correctly skipped; nothing was promoted.

**Decision: revised lift gate.** The old fore-aft cases (±0.02, and diagonals of magnitude 0.028) exceed what the base controller survives with no lift at all. The fore-aft cases are now **±0.01 fore-aft and (±0.01, ±0.01) diagonals**. Nominal, ±0.03 lateral and ±2-tick timing are unchanged, so the gate has 11 cases. `ilqr-lift-replant-01` passes 5 of these 11.

**Attempt 05:**
- **A.** Robust iLQR over an ensemble of starts (nominal and fore-aft ±0.01), plus one cheap try at re-timing the plan from the measured pitch rate.
- **B.** Find out why centred standing loses fore-aft margin by 8 s.

### Review of the fore-aft fragility

I ranked the main concerns while attempt 05 was running:

1. **Physics.** Two side-by-side point tips give a support polygon with almost no depth fore-aft, and a point tip cannot take a moment. So fore-aft balance comes from the **pole angle and force, driven through the arms** (shoulder and elbow, moved symmetrically). The hips and ankles only manage CoM and load. Our LQR does not feed back pole velocities and weights pole pitch only weakly, so it may be blind to its main fore-aft lever.
2. **The 8 s vs mount gap** means the state or the controller memory differs, not that time matters. Look at actuator headroom against the 0.3 cap, the integrator and filter states, and the shoe-peg shear and slip.
3. **Fixes, ranked:**
   - (a) Put pole pitch, pole pitch rate and hand-pole tilt into the LQR state and feed pole velocities back.
   - (b) Audit saturation against the 0.3 cap.
   - (c) Shorten the 45 ms velocity filter (about 4 ticks of lag) or model it.
   - (d) Test a small flat or rolling-friction tip to see how much the point-tip model costs.
   - (e) Fix the base controller before spending more on iLQR robustness. The scripted lift fails the same way, so the stance is the bottleneck.

**Early cross-check.** My Part B probe already shows the knees, and then the elbows, hitting the 0.3 correction cap in the first 12-48 ms of a ±0.03 kick at 8 s. That supports point 3(b).

### Attempt 05: ensemble iLQR 7/11; the base controller's lag and saturation explained ([outputs](walking/pole-lift/ilqr-05/))

- **A. Ensemble iLQR** (one shared command tape, optimized over nominal and ±0.01 m/s fore-aft starts):
  - Best is `ilqr-05/ensemble-iter4.pkl` at **7 of 11** revised cases, up from 5. I spot-checked the [summary](walking/pole-lift/ilqr-05/ensemble-iter4-repeat/summary.json).
  - Passes: nominal, lateral −0.03, fore-aft −0.01, diagonals −/− and −/+, timing ±2.
  - Fails: fore-aft +0.01 and diagonals +/−, +/+ fall. Lateral +0.03 now misses the load-share band (40–55%) without falling.
  - Every case gets a single clean airborne stretch, and the failures happen during recovery.
  - Re-timing by measured pitch rate: 5/11. Nothing promoted.
- **B. Why centred standing at 8 s falls at ±0.03 m/s, though it passes at mount:**
  - At mount, the 45 ms velocity filter starts holding the full kick velocity. At 8 s, it sees only 0.006 of 0.03 m/s on the first tick.
  - The knee corrections then hit the 0.3 cap within 12 ms, and the rider pitches about 22° within 300 ms.
  - Cap 0.45 rescues the late −0.03 case but not +0.03 or ±0.05, and still passes verify.
  - A fore-aft weight of 1e4 rescues nothing and regresses verify.
- **Reading:** the fragility is below the lift, in the standing controller's velocity filter lag and its saturation. That matches the filter and saturation hypotheses in 3(b) and 3(c).

**Decision:** I took attempt 06 back to the base controller:
- a filter-aware LQR design or a shorter filter;
- pole angle and angular-velocity feedback;
- cap 0.45.

Bench: late ±0.03 and ±0.05 kicks plus verify. If a v4 is promoted, the schedule and the ensemble lift are rebuilt on it.

### Attempt 06: tuning the standing controller does not help ([outputs](walking/pole-lift/standing-06/))

Late kicks applied to centred standing (the table gives the time of the fall, kick at 8 s):

| Controller | −0.03 | +0.03 | −0.05 | +0.05 | Stress at 3/6/10 s |
|---|---:|---:|---:|---:|---|
| grip3 baseline | 11.99 | 10.77 | 9.78 | 9.75 | 5/6 · 6/6 · 6/6 |
| 20 ms filter | 12.11 | 10.90 | 9.79 | 9.75 | 5/6 · 6/6 · 6/6 |
| pole pitch-rate feedback | 11.55 | 10.93 | 9.79 | 9.75 | 5/6 · 6/6 · 6/6 |

- **Why the 45 ms filter exists.** Raw velocity spikes after a backward kick at mount lifted both shoes off the pegs. A 20 ms filter catches the kick sooner, but the knees then saturate at once and chatter rises 29%.
- **Pole feedback.** Pole pitch angle already reaches the shoulders and elbows. Adding pitch rate contributed at most 0.015 rad.
- **Saturation stays.** The knees still cap at 12 ms. I stopped after two variants and promoted nothing.

### Change of approach: the replant becomes a capture step

**Why.** Two point tips always give a support **line**. Fore-aft, the rider plus stilts is an inverted pendulum about that line, with ω ≈ √(g/h) ≈ 2.75 rad/s. A 0.03 m/s kick moves the capture point by about 11 mm. The hands are on the same stilts, so the arms only add internal momentum, not an external moment. Standing still on fixed tips therefore has a small fore-aft margin by physics, and real takeuma riders keep stepping. Further tuning of the standing LQR is dropped.

**The new plan.** The lift already frees a pole, so it should land where the capture point says. A staggered landing also gives a fore-aft support interval in double support. This is the road to walking as well.

**Attempt 07:**
- Capture-point swing placement on one plan: the landing offset is Δξ, mapped to right-side actuator offsets through a pseudo-inverse of the tip sensitivity.
- Gated on the 11 cases plus held-out kicks (±0.005, ±0.015, +0.02 and a diagonal), so a pass is not overfitting.

A kick after the replant cannot be fixed by the replant alone. A second step may be needed later.

### Attempt 07: capture-step replant, no gain ([outputs](walking/pole-lift/capture-07/))

**What was tried:**
- Capture-point swing placement on `-01`: whole-rig capture-point error, mapped to six right-side actuators through a damped finite-difference inverse.
- Settings: gain 1 with a 20 mm cap during flight; the same started six ticks early; gain 2 with a 30 mm cap from the push.
- A re-optimization of the plan with the placement law active.

**Results:**
- Best setting: 5 of 11, the same as `-01` without placement. Two of the six held-out cases stayed upright.
- The other settings: 4, 3 and 2 of 11.
- In the +0.01 case the tip did land 7 mm further forward, so the swing can reach the offset.

**Fresh traces exposed a more important cause.** Forward-kick runs do not fall during the lift. They survive the whole 300-tick plan and fall about 1 s **after the hand-back** at 11.604 s:
- fore-pos-01 falls at 12.78 s. In its trace the left tip unloads to 0 N at 11.70 s and the rider pitches to −26°.
- Even the nominal hand-back is violent: the right tip goes 123 → 699 N within 100 ms, and pitch swings −3.2° → +3.1°.
- The plan ends at about a 58/42 load share, not at the scheduled equilibrium.

Backward-kick runs are a separate mode. Both shoes unseat (0 N) at 9.5–10.7 s, inside the plan's own recovery.

**Lesson.** Several fore-aft results from 02–07 were judged on runs that died at the hand-back. A failure has to be traced to the moment it starts before a fix is chosen; "falls during recovery" was too vague.

**Attempt 08:**
- A bumpless hand-back: a command blend, a continuous integrator and filter, or a held terminal TVLQR.
- A trace diagnosis of the backward unseating.
- The 07 capture step is re-tested on top of the hand-back fix.

### Attempt 08: a bumpless hand-back does not help ([outputs](walking/pole-lift/handback-08/))

| Hand-back | Revised gate, capture off / on | Held-out cases upright |
|---|---:|---:|
| Abrupt (as before) | 5/11 / 5/11 | 2/6 |
| Frozen command blended out over 0.45 s | 2/11 / 1/11 | 2/6 |
| Filter, integrator and posture carried over (0.6 s) | 0/11 / 1/11 | 2/6 |
| Last TVLQR gain with a moving reference (1 s) | 0/11 / 0/11 | 0/6 |

- **The blend removes the jump but not the fall.** The frozen-command blend cuts the nominal right-tip spike from 713 to 338 N, yet the +0.01 case still falls.
- **The plan ends away from the stance it hands to.** At 11.604 s it is at 63.4% left share and +0.58° pitch, against 50% and +1.17° for the stance (knot 0).
- **Backward unseating starts inside the plan's own recovery:**
  - both shoes are at 0 N from 10.19 s (plan tick 182);
  - the left knee straightens toward its stop, and both elbows sit at their 2.55 rad command limit;
  - a 0.12 rad knee cap during recovery shortens the dropout, but the runs still fall.

**Decision: change of architecture.** Attempts 02–08 all reused one 3.6 s iLQR tape played back with time-varying gains. A ±0.01 m/s start error drifts the state away from that tape over seconds, beyond where its gains are valid. Each patch on top of it failed. I ran two replacements in parallel for attempt 09:
1. **Receding-horizon iLQR (MPC)** from the measured state, with a 40–60-tick horizon, a re-solve every 48 ms and a DARE terminal cost.
2. **A short tape:** use the plan only until touchdown plus 0.1–0.3 s, then hand to the proven weight-transfer schedule at the matching knot and run its return ramp.

### Attempt 09 stopped; model v3: no more clipping (change of approach)

I saw in the GIFs that the stilts pass straight through the feet and legs. I stopped attempt 09 (MPC / short tape) mid-run because everything on the old model was obsolete. Its partial table was all failures, even nominal. Its partial scripts are `rig/arch09_*.py`.

**What was wrong.**
- The pole shafts had `contype=0 conaffinity=0`, so they collided with nothing.
- In the settled stance the shaft axis ran **through the middle of the forefoot**: the shoe spanned −47..+53 mm across the shaft.
- In replays the shafts also cut 26 mm into the thighs and 18 mm into the shins.
- Many earlier "postures" were therefore physically impossible.

**Model v3 changes** (`takeuma_standing.xml`; the old model is kept as `takeuma_standing_v2_noclip.xml`; all checkpoints so far are v2):
- **Shafts collide.** They use contype 32 and conaffinity 12, so they hit leg and torso capsules and the shoes, but not the floor. Each pole excludes its own gripping hand and forearm, which overlap by design at the point grasp.
- **Pegs moved inboard.** They now sit 85 mm inboard of the shaft (pos y ∓.085), so the shaft runs **outside** the foot with about 19 mm clearance at the shoe edge.
- **New mount pose.** In `standing_reset.POSE` the legs are straight under the hips (hip and ankle roll 0, was ±.056), and the shoulders roll out .3 rad. The palms, and so the poles, sit at ±0.212 m instead of ±0.174.

**First check:**
- The old CEM standing policy (g001160) falls at 2.4 s on v3.
- An LQR designed from it holds the nominal start for 10 s, but with about 9° rms lean and 56 mm drift. Verify gives held-out 1/5 and stress 0/6, a fail. Its equilibrium is borrowed from a CEM run that is itself falling.
- The [GIF](walking/noclip-v3/v3-standing-first-try.gif) confirms the poles stand beside the feet with no pass-through.

**Next:** rebuild the stack on v3 from the bottom, in order:
1. a true static equilibrium;
2. standing LQR;
3. weight-transfer schedule;
4. the lift.

### Model v3 corrected: real takeuma footrest blocks

I corrected the stilt geometry. A real takeuma footrest is a **rectangular block that the pole passes through**. It extends back toward the rider rather than inward or outward, and the foot stands on that rear part. I also wanted real grip between the sole and block. I stopped the first v3 run after writing `noclip-v3/solve_equilibrium.py` and a `--equilibrium` option in `standing_lqr.py` for the earlier lateral-peg geometry. Both can be reused.

**v3 as now built:**
- **Footrest block.** A 300 × 110 × 40 mm box per pole. The shaft runs through it 30 mm behind its front end, so the rest extends 270 mm back toward the rider. In the pole frame it sits at `pos="-.1188 0 -1.1861"`, `euler="0 -.1414 0"`, which keeps it level at the mount tilt.
- **Grip.** Sole and block use friction 1.6 (was 1.25), plus torsional 0.05 and rolling 0.003 resistance (`condim="6"`), so the foot can neither slide nor spin on the block. The shaft in front of the toes is also a physical toe stop.
- **Shaft collisions** with legs, shoes and torso are kept from the first v3 attempt, with each pole's own hand and forearm excluded.
- **Mount** (solved by [solve_mount_pose.py](walking/noclip-v3/solve_mount_pose.py)):
  - The v2 arm pose is kept.
  - Hip pitch and ankle pitch were solved so the shoes are level and the whole-rider CoM is over the tips.
  - The pole line passes through the palm and 30 mm ahead of the toe. That gives a pole tilt of 8.1° with the top forward (`MOUNT_TILT = .1414`, v2 was .132).
  - `POSE = [.056, -.0633, -.19, .2533, -.056, 0, .05, 2.15]`, and the poles are back in line with the feet (±0.174 m).
- **Check.**
  - During the mount nothing touches the shafts.
  - The old CEM policy, which was never tuned for this pose, tips backward at 2.2 s.
  - A quick LQR built from it leans 17° by 0.8 s, and then the thighs press the shafts. That is now a real collision, not clipping ([still](walking/noclip-v3/footblock/footblock-geometry.png)).

**Next:** rebuild standing on this geometry from a true static equilibrium, then rebuild the weight-transfer schedule.

### Process change: I approve the model first

My rule is to approve the model before any simulation. I stopped v3-02 immediately after launch, before it reported results. After any model change I check still renders first, since those need no simulation, then approve the model before rebuilding controllers or running simulations.

**Model views for approval:**
- [show_model.py](walking/noclip-v3/footblock/show_model.py) opens an interactive viewer with the mount pose frozen, or writes stills with `--stills`.
- Current stills: [all views](walking/noclip-v3/footblock/model-views.png) and [rubber caps](walking/noclip-v3/footblock/model-rubber-caps.png).

### Model v3: dense non-slip rubber caps on the pole bottoms

I wanted tips like modern takeuma: thick, dense, non-slip rubber caps. Their main job is **grip**, not springiness. Plain bamboo slides on smooth floors, and too soft a cap wobbles or rolls under load. A little compression lets the cap flatten into a larger patch when the pole is planted at an angle.

**Change:** the 24 mm hard sphere tip (friction 1.12, no twist or roll resistance) was replaced in `takeuma_standing.xml`:

| | Was | Now |
|---|---|---|
| Visible cap | none | black rubber sleeve, 52 mm wide, 40 mm tall (visual only, no contact) |
| Contact shape | 24 mm sphere | flattened ellipsoid, 26 × 26 × 12 mm (`left_tip`/`right_tip` names kept) |
| Sliding friction | 1.12 | 1.5 |
| Twist resistance | none (condim 3) | 0.03 (condim 6) |
| Roll resistance | none | 0.010 m; stands in for the flattened contact patch |
| Contact stiffness | default, soft (solref 0.02); the old tip sank about 3 mm | dense: solref .005 1, solimp .95 .99 .002, target about 1 mm compression |

The cap's bottom sits exactly on the floor in the mount pose.

**Not yet measured:** the actual compression, rolling and skid behaviour under load. The first test after approval is one loaded pole on its cap, upright and tilted 8°.

**Limitation:** MuJoCo has no deformable rubber. The stiff contact plus twist and roll resistance is a standard approximation of a dense rubber cap.

### Model v3 review

I reviewed the model without edits or runs and held approval. Findings:

1. **The feet are not standing on the blocks.** The mount leaves a 4 mm sole gap. The approval and equilibrium pose should have the sole seated with real load.
2. **The blocks only collide with shoes.** Legs, the floor and the other pole can pass through them. Use block conaffinity 12 or 13, and let the caps hit the rider. Shaft vs shaft is off. Upper arms are not excluded, but were not checked.
3. **The cap's contact values get blended.** MuJoCo mixes the cap's solref .005 with the floor's .02, giving about 12.5 ms instead of 5 ms. Fix: explicit cap-floor `<pair>`s.
4. **Rolling resistance 0.010 m is far too high.** It would feel glued and chatter. Real dense rubber is about 0.0002–0.001 m. Fix: rolling ≤ 0.002 and torsional about 0.01–0.02, or replace the single ellipsoid with a flat cylinder or a ring of 3–5 small spheres. Also use solref .006–.008 for margin.
5. **Shoe-block grip is overdone.** 1.6 friction plus condim 6 rolling on box-box contacts causes jitter. Fix: about 1.0–1.2, torsional .02–.03, condim 4. The shaft-shoe toe-stop should not inherit the sole's 1.6 grip; give it an explicit pair with bamboo friction.
6. **The 300 mm block is a full footboard, not a takeuma footrest.** A real one is about 120–180 mm, with the pole 50–60 mm behind the front end and the ball or arch of the foot on it. The toe-to-shaft surface gap of about 10 mm is too tight; give 20–30 mm. **I held this decision open.**
7. **The mount and downstream code still assume a sphere tip.** The ellipsoid starts 0.31 mm into the floor at the mount tilt. `capture_placement.py` and `ilqr_lift.py` read `geom_size[tip, 0]` as the vertical radius, which is now the 26 mm horizontal semi-axis. Fix: compute the mount height and support point from the real cap geometry, and use signed cap-floor clearance in the downstream code.
8. **LQR caution.** The contact set must be stable around the equilibrium: seated feet, no near-touching shaft contacts, and a simple tip contact. Check that the linearization does not change when the perturbation is halved.

I held off on changes until I could approve the fixes.

### Model v3.1: review fixes applied (I approved all, then "lets work with it")

The review fixes are in `takeuma_standing.xml` and `standing_reset.py`.

1. **Footrests: real size.** Each block is 180 × 110 × 40 mm (was 300 mm long). The shaft runs 50 mm behind the front end. The toes sit 25 mm clear of the shaft surface (was about 10 mm). The front 88 mm of the sole, the toes and ball, stands on the block, and the heel overhangs.
2. **Feet seated.** The block top is 0.3 mm above the sole in the mount pose, so both shoes start in contact, at −0.27 mm, 4 contact points each.
3. **Collision sets** (bitmask contype/conaffinity):

   | Part | Bits | Collides with |
   |---|---|---|
   | floor | 1/14 | |
   | rider | 4/1 | |
   | shoe | 8/1 | floor and shafts |
   | block | 16/117 | floor, rider, shafts, caps, the other block |
   | shaft | 32/44 | rider, shoes, the other shaft |
   | cap | 64/44 | rider, shoes, shafts; not the floor by bitmask |

4. **Explicit contact pairs.** Each one sets the contact on its own, with no averaging.
   - Cap-floor: condim 6, friction 1.5 / twist .03 / roll .0015 m, solref .015 1, solreffriction .004 1, solimp .8 .9 .003.
   - Shoe-block: condim 4, friction 1.1 / twist .025 (all four shoe-block combinations).
   - Ordinary contacts: shoe friction .6 and bamboo shaft .5, so the toe stop is plain bamboo.
5. **Cap tuned on a one-pole test** ([cap_test.py](walking/noclip-v3/footblock/cap_test.py)): 33.6 kg on one cap, upright and at the 8.4° mount tilt.
   - The cap compresses **0.53 mm**. The first try compressed 0.03 mm (rigid), and I flagged roll .010 as about ten times too sticky.
   - A **150 / 300 N** sideways push at the top moves the cap **0.15 / 0.30 mm**, so it grips.
   - A **3 N m twist** creeps **3.9°** over 0.7 s (it was 6.5° without solreffriction).
   - Twist above about 10 N m (.03 × 330 N) spins the cap, as it should.
   - MuJoCo has no deformable rubber; this is the approximation.
6. **Mount uses the real cap shape.** `standing_reset.cap_support()` / `cap_depth()` replace the old sphere formula, and the cap's lowest point sits exactly on the floor. The [solver](walking/noclip-v3/solve_mount_pose.py) uses the true cap support point and the whole-system CoM, including both poles.
   - Result: `POSE = [.056, -.0896, -.19, .2796, -.056, 0, .05, 2.15]`, `MOUNT_TILT = .1468` (8.4°). The CoM and the cap support point are both at x = −1.8 mm.
7. **Static check.** In the mount pose the only contacts are the seated shoe-block contacts. No shaft, block or cap touches the rider. [Stills](walking/noclip-v3/footblock/model-v3.1-views.png).

**Still open (lift stage):** `capture_placement.py:56` and `ilqr_lift.py:481` treat `geom_size[tip,0]` as a sphere radius. They need signed cap-floor clearance before any lift work on v3.1.

**Next:** rebuild standing on v3.1.

### Footrest redesign v3.2 candidate (weight over the arch/ball, awaiting approval)

I wanted the best modern DIY footrest I could make, with weight centred over the arch and ball. My technique is to **keep pressing down into the footrests and pull the poles up with the hands when stepping**, without lifting the feet with the legs. I stopped the v3-03 standing rebuild before it used geometry I was about to replace.

| | Options checked | Chosen |
|---|---|---|
| Block | 230 × 110 × 40 mm; 280 × 120 × 35 mm + 4 mm rubber tread | **250 × 110 × 40 mm, rubber-treaded** |
| Pole from the block front | 50 mm; 60 mm | **55 mm** |
| Toe to pole surface | 20 mm (pole = backup toe stop); 15 mm | **20 mm** |
| On the block | ball and arch; heel overhangs 80 mm; ball, arch and ankle; heel overhangs 35 mm | **ball and arch: 158 mm of sole; heel overhangs about 60 mm** |
| Angle | level; 2–3° toe-down (level acceptable) | **level** (simplest; can add toe-down later) |
| Lip or strap | none; the technique doesn't need one; 10 mm heel lip, no strap | **none for now** |
| Sole grip | 1.1 / torsion .025 (condim 4); 1.3–1.4 / torsion .06 (condim 6) | **1.3 / torsion .05 (condim 4)** |
| Footrest height | 150–350 mm for practice, 500 mm for skilled use, 350–400 mm for beginners and 450–550 mm for intermediate practice | **I kept 0.50 m for this candidate** |

**Applied as candidate v3.2.** The approved v3.1 is kept in `takeuma_standing_v3.1.xml` and `walking/noclip-v3/standing_reset_v3.1.py.bak`.
- The pose was re-solved: `POSE = [.056, -.0827, -.19, .2727, -.056, 0, .05, 2.15]`, `MOUNT_TILT = .1463` (8.4°).
- The CoM is over the cap support points. The feet are seated (−0.34 mm), and no shaft or block touches the rider.
- [Stills](walking/noclip-v3/footblock/model-v3.2-candidate.png).

**Implications for later work:**
- **Standing:** in the equilibrium solve, each foot's centre of pressure on the block should sit between the ball and the arch, about 120–140 mm behind the pole axis. It is checked separately from the CoM-over-caps condition; the hands' pull on the poles allows both.
- **Lift:**
  - The swing shoe keeps pressing about 20–40 N into its footrest while the hands pull the pole up, and the swing cap unloads below about 5 N at liftoff.
  - Cap load and shoe load are tracked separately.
  - The hands lower the pole slowly enough that the shoe stays seated through the replant.
  - This matches the earlier "shoes seated" gate.

### Footrest height: 0.35 m

I chose 350 mm after checking the practical ranges and how height affects recovery.
- I considered ranges of 300–400 mm and 350–400 mm. One Japanese maker's adult model is 400 mm.
- The lower setting puts the CoM about 0.15 m lower. The fore-aft mode is about 6% faster, but capture-point offsets are about 6% smaller. A fall carries about 97 J less energy, and the pole below the block is shorter and lighter to swing. I would keep 0.50 m for a later showcase, after walking is robust.

**Applied (v3.2 final, approved):**
- The poles are shortened by 130 mm below the block: shaft to local z −1.457, mass .93 kg; cap at −1.486.
- **Measured block top: 0.352 m above the floor** (was about 0.48 m).
- The pose was re-solved: `POSE = [.056, -.1049, -.19, .2949, -.056, 0, .05, 2.15]`, `MOUNT_TILT = .1619` (9.3°, close to the 9–10° I considered). The block pose is `pos -.0691 0 -1.1738`, `euler 0 -.1619 0`.
- The rider base is at 1.203 m and the system CoM at 1.218 m.
- The CoM is over the cap support points, the feet are seated (−0.27 mm), and nothing else touches.
- [Stills](walking/noclip-v3/footblock/model-v3.2-35cm.png). The 0.50 m version is kept in `walking/noclip-v3/footblock/takeuma_standing_v3.2_50cm.xml`.

**Next:** rebuild standing on v3.2.

### v3-04 result: v3.2 stands, but is not promoted (2026-12-07)

- **Equilibrium (true static):**
  - caps 337.5 N each, shoes 255.5 N each;
  - each shoe's centre of pressure 130 mm behind the shaft (inside the 120-140 mm ball/arch target);
  - CoM over the cap midpoint to within 0.001 mm;
  - residual force 2e-5;
  - linearization stable to a halved finite-difference step.
- **Shaft clearances at rest:** shin 115 mm, thigh 94 mm, shoe 38 mm.
- **Best controller:** grip3 LQR with gradual load continuation. It passed 4/5 held-out and 3/6 stress cases at 3, 6 and 10 s, below the promotion gate, so weight transfer was not started.
- **Failures** are all the mount lead-in with a backward kick:
  - −0.03 m/s: thigh hits the shaft at 0.15 s and the rider falls at 2.3 s;
  - −0.016 m/s: upright, but only 73% of weight on the shoes (gate 80%);
  - +0.03 m/s: 79.9% on the shoes.
- **Late kicks at 8 s:** all 4 survive (19° back, 22° forward). The backward kick brings the thighs into the shafts.
- **Model hashes** are unchanged. [GIF](walking/noclip-v3/standing-v3.2/standing-v3.2-preview.gif)

### Next step after v3-04: one bounded round (option A)

**Options considered:**
- **A:** one bounded round on backward recovery at the mount;
- **B:** accept the controller and move to weight transfer;
- **C:** revisit the 80% gate;
- **D:** model change.

**I chose A.** Reasons:
- The −0.016 case is a persistent wrong state (69-73% foot load forever), not a slow transient.
- Weight transfer will create the same backward shifts, so moving on now is premature.
- C is not justified until the low-load state is shown to be fine.
- D is not needed: the late backward kick survives the same thigh contact.

I ordered the changes this way:
1. Raise the nominal foot load to 88-90% (only 3.6% margin now).
2. Add a slow integrator on shoe load.
3. Only then add shaping for backward lean.

I kept the integrator active during thigh-shaft contact, since that is the failure window.

**Limits:** at most 3 variants, stop at the first pass, no model change, no lowering the gate.

### v3-05 result: `standing-lqr-v3.2` PROMOTED (5/5 held-out, 5/6 stress at 3/6/10 s)

| Variant | 3 s | 6 s | 10 s |
|---|---:|---:|---:|
| 1. Static shoe load raised to 88.5% (CoP 122 mm behind the shaft, residual < 1e-4) | 5/5 · 4/6 | 5/5 · 5/6 | 5/5 · 5/6 |
| 2. + slow shoe-load integrator | 5/5 · 4/6 | 5/5 · 5/6 | 5/5 · 5/6 |
| 3. + 180 ms setpoint fade-in at the mount | **5/5 · 5/6** | **5/5 · 5/6** | **5/5 · 5/6** |

- **The margin fix did most of the work**, as expected: the −0.016 hang-back case now ends at 90.5% shoe load with the CoM over the caps.
- **The fade-in** cut the backward diagonal's lean from 10.7° RMS to 5.7°. It is a general ramp on every start, not one triggered by the test, and is the same gate as earlier promotions (grip3 was 5/5 · 5/6).
- **Remaining failure:** the −0.03 m/s backward mount kick still falls at 2.56 s. It hangs back on the hands (423 N) with the CoM 65 mm behind the caps.
- **Thigh-shaft contact** occurs during backward pushes (up to 8.8 mm of soft-contact overlap), with the shaft acting as a leg rest.
- **Late ±0.03 kicks at 8 s** all survive (17.5° back, 23.2° forward).
- **Model hashes** are unchanged.

[Controller and manifest](walking/noclip-v3/standing-v3.2/round2/standing-lqr-v3.2/) · [GIF](walking/noclip-v3/standing-v3.2/round2/standing-lqr-v3.2/standing-10s.gif)

**Next (not started):** weight transfer on v3.2, then a lift using the press-down / pull-up technique. Fix the sphere-tip assumptions in `capture_placement.py` / `ilqr_lift.py` first.

### I started weight transfer on v3.2

**Approach change from the old (clipping) model:**
- The knots are true static equilibria per load share. The old parallelogram sweep is only a reference.
- Cap and shoe loads are tracked separately, matching the seated-foot technique (feet pressed into the footrests, hands pull the pole up). The target before a lift is the swing cap near zero, the swing shoe still loaded, and the stance CoP between ball and arch.

**Steps:**
1. Equilibrium knots.
2. A gain-scheduled out-and-back, left and right.
3. A small code fix: the signed cap-floor clearance for ellipsoid caps in `capture_placement.py` / `ilqr_lift.py`.

**Limits:** at most 3 variants per step, no model change, no lift yet. Baseline: the old model held 70% on one stilt.

### v3-06 result: 55% weight transfer promoted, but quasi-static stalls there (2026-12-07)

**Knots (true statics, residual < 1e-4):**

| Left share | Caps L/R (N) | Shoes L/R (N) | Hands L/R (N) |
|---|---|---|---|
| 50% | 337.5/337.5 | 286.5/286.5 | 37/37 |
| 55% | 371.2/303.7 | 321.0/252.2 | 36.5/37.8 |

- At 55% the stance shoe CoP is 119 mm behind the shaft, the thigh clearance is 115 mm, and there are no extra contacts.
- **60% failed:** the shoe-block box contact switches corners and the best residual is 1.3 N. A sole-seating penalty also failed.

**Transfer:** the scheduled out-and-back to 55% passed left and right (10/10 including held-out kicks during the hold). The holds averaged 54.9%, and the rider returned to 50.0%. [Schedule, GIF, manifest](walking/noclip-v3/weight-transfer-v3.2/transfer-left-right-55/)

**Tip fix done:** `capture_placement.py` / `ilqr_lift.py` now use the signed cap-floor clearance (≈0 at the mount).

**But** the swing cap still carries 304 N and the swing shoe 257 N, nowhere near a lift state.

**Proposed change of approach:**
- **Why stop the static approach:** a fully unloaded cap means balancing the whole system on one point contact. That has no static stability and is conditioned on the contact set. The old 70% was probably helped by the clipping.
- **What real takeuma does:** lifts the pole briefly at the peak of a lateral sway.

**Plan:**
1. A **sway-only march-prep** milestone: a TV-LQR tracking a 0.5-0.8 Hz lateral sway of ±60-100 mm CoM, with both caps loaded above 50 N, held for 60 s.
2. **Alternating 1-2 cm cap lifts** at the sway peak: hands pull, feet stay pressed. Pass:
   - 10/10 lifts;
   - swing cap < 20 N for 0.3-0.5 s;
   - swing shoe 20-40 N;
   - touchdown within 5 mm.

The static 55% knot can seed it. I kept attempts to push static transfer past 55% as diagnostics and held off on the dynamic run until I approved it.

**I approved the sway-then-lift approach.** The v3-07 milestones are:
1. Lateral sway for 60 s.
2. 10/10 alternating 1-2 cm hand-pulled cap lifts at the sway peak, with the feet staying pressed (swing shoe 20-40 N).

No forward walking yet.

**I paused v3-07** at about 23:00 IST on 2026-12-07.
- **Done before the stop:** I wrote `walking/noclip-v3/sway-v3.2/sway.py` (a periodic sway with periodic LQR gains).
- **First seed attempt:** 0.5 Hz, drive 3.6, seeded from the knot. The seed roll-out fell at 9.37 s, so there are no gains or verification yet.
- **Nothing promoted.** The model is untouched.

### v3-07 continued: sway diagnosis and a model decision

I picked up the run. New files in `walking/noclip-v3/sway-v3.2/`:
- `seed_run.py`: long runs and scoring;
- `contact_residual` / `constrain`;
- `sway_direction.py`: exact contact-preserving sway poses via nonlinear IK.

Four findings:

**1. The 55% weight transfer (v3-06) slides the feet.**
- In the 55% static knot, both shoes sit about 20 mm sideways (and 2° yawed) on their blocks compared with the 50% knot. The v3-06 gate never checked foot slip, so part of that "weight shift" came from moving the feet.
- The sway seed scales that knot by 2-3.6×, which *commands* 40-75 mm of foot sliding. That is why it fell.
- **The 55% promotion should be treated as invalid** until it is redone with the shoes fixed on the blocks.

**2. With every contact held exactly, the chain can sway ±45 mm of CoM.**
- This means shoes fixed on the blocks, palms on the grips (the site connects) and caps fixed.
- The motion is a hip-roll/ankle-roll parallelogram with the pelvis moving about 1.45× the CoM shift. The arms follow with shoulder roll, and the poles tilt under 1°.
- Past about 50 mm the knees hit their straight limit.
- Dynamic amplification (CoP = y·(1 + hω²/g), about 2.2× at 0.5 Hz and about 4× at 0.8 Hz) should still allow a full cap unload around 0.7-0.8 Hz.
- (An early version of this solver read the grip connects as body ids instead of site ids and looked as if the chain were locked. Fixed.)

**3. The real blocker is that the poles spin about their own axis under the eccentric foot load.**
- During sway the footrest (pad) yaws up to ±8° while the shoe stays within ±2°. The footrest turns under the foot, and the shoe creeps 30-60 mm.
- The physics: the foot loads the block 120 mm behind the pole axis, so any sideways foot force is a twisting torque on the pole.
- The only twist resistance is the grip twist spring (20 N·m/rad, capped at 8 N·m) plus cap torsion.

**4. Evidence for (3), from exact-contact sway with the standing gains, 60 s at 0.5 Hz:**

| Grip twist | Command | Result |
|---|---|---|
| 20/1/8 (current) | 10 mm | Survives; shoe drift 30 mm |
| 20/1/8 | 20 mm | **Falls at 10.9 s** |
| 400/8/60 (test only) | 20 mm | **Survives 60 s**; 36 mm sway, peak cap share 82%, cap min 118 N; but shoe drift still 35 mm and cap drift 13 mm (gate: 5 mm) |

The actual sway overshoots the command by about 1.8×, so tracking is underdamped.

**Milestone 1 is not passed, and nothing is promoted.** The fix touches the grip/model (how firmly the hand resists pole twist, and/or the foot braced against the pole, as in traditional takeuma where the pole is held between the big toe and second toe). I need to approve any model change first.

### Model v3.3: toe braced against the pole (I chose a firmer grip and foot brace), awaiting approval of stills

**Before the change:** in the v3.2 standing pose the shoe was pitched 0.9° nose-up on its block. About 90% of its load sat on the two rear corners (150 + 123 N) and the front corners carried 4-29 N. The foot pivoted on one edge, so the footrest could twist under it. This is a standing-pose problem; the re-solve should seat the sole flat.

**Changes** (backups: `walking/noclip-v3/footblock/takeuma_standing_v3.2_final.xml`, `standing_reset_v3.2_final.py.bak`, `solve_mount_pose_v3.2.py.bak`):
- **Toe brace:** `TOE_GAP` .040 → .0198, so the toe rests on the shaft surface with a 0.2 mm press. The mount was re-solved:
  - `POSE` hip -.1049 → -.0765, ankle .2949 → .2665; `MOUNT_TILT` .1619 → .1595;
  - block `pos -.0691 0 -1.1774`, `euler 0 -.1595 0`;
  - the foot now covers 178 mm of the block; the ball is about 20 mm closer to the pole than before.
- **Shafts** are named (`left_shaft`, `right_shaft`). The shoes leave the shaft bitmask (conaffinity 44 → 36) for explicit pairs:
  - own shoe–shaft: condim 4, friction 1.0 / torsion .02 (rubber shoe on bamboo);
  - cross pairs: condim 3, .6.
- **Static check at the mount:**
  - contacts are the caps, 4 shoe-block points each at -0.29 mm (flat seat), and toe–shaft at -0.52 mm;
  - block tops are 0.348 m above the floor;
  - shaft clearances: thigh 68 mm, shin 87 mm. The only overlaps are the excluded gripping hand and forearm, as before.
- **Firmer grip (controller design, applied at the rebuild):** twist about 200 N·m/rad, damping 4, cap 25 N·m. That is a realistic adult hand on a 40 mm pole; the current setting is 20/1/8.
- [Stills](walking/noclip-v3/footblock/model-v3.3-toe-brace.png)

**Note:** the toe brace mainly stops the foot creeping forward or back. Twist resistance comes mostly from the firmer grip plus a flat sole seat (4 loaded corners). A toe contact at the pole's 20 mm radius gives little torque by itself.

**I approved v3.3 after two review rounds.** Round 1 did not pass. Round 2 passed.

**Round 1 must-fixes and what was done:**
- **Spin mechanism:** I measured it on v3.2 during sway. The foot's lateral force (±16-20 N), acting about 0.18 m from the pole axis, gives up to ±3 N·m of axial torque; the cap gives ≤ 1 N·m. With the 20 N·m/rad grip that predicts 8.6°, and the measured twist was ±8°.
- **Toe overlap:** the toe is now 0.2 mm clear at the mount (`TOE_GAP` .0204), so there is no preloaded toe contact at t=0. `POSE` hip -.0774, ankle .2674. Block pos `-.0691 0 -1.1773`, euler `0 -.1595 0`.
- **Toe brace made soft and incidental:** condim 3, μ .6, solref .02, solimp .6 .9 .004.
- **Grip twist** for the rebuild: 200 N·m/rad, damping 4, **cap 15 N·m** (25 N·m was judged too strong).

**Checks for the rebuild:**
- log max grip torque and pad yaw under perturbed sway (no cap saturation, yaw < 2-3°);
- check the grip spring's damping and stability;
- report the 4-corner seat load split.

### v3.3 standing rebuild and sway re-test (2026-12-08)

**Equilibrium** ([solver](walking/noclip-v3/standing-v3.3/solve_v33.py), [result](walking/noclip-v3/standing-v3.3/equilibrium-v33.json)):
- symmetric; 88.5% of rider weight on the shoes (286.5 N each), caps 337.5 N each, CoM over the caps;
- **sole seated flat** (0.000° roll and pitch relative to the block, all 4 corners loaded);
- **toe at the brace** (0.2 mm from the shaft);
- shoe CoP **109.6 mm** behind the shaft, which is between ball (~86 mm) and arch (~140 mm) now that the foot is 20 mm further forward. The band was moved from 120-140 to 95-125 mm: with the old band the solver slid the foot 21 mm back off the brace;
- thigh 78 mm and shin 96 mm from the shafts;
- grip 200/4/15 (tilt 60/4/15);
- force residual 8e-4 N. That is physically negligible but above the 1e-4 paper gate: it plateaus with the flat-seat and brace constraints.

**Standing LQR** (grip3 recipe, `--twist-grip 200 4 15`, plus round2's shoe-load integrator and 0.18 s fade-in):

| Variant | 3 s | 6 s | 10 s |
|---|---|---|---|
| A (no extras) | 4/5 · 3/6 | 4/5 · 3/6 | 5/5 · 4/6 |
| **B (with extras)** | **5/5** · 3/6 | **5/5** · 3/6 | **5/5** · 4/6 |
| c: tilt 3000 | 5/5 · 2/6 | 5/5 · 2/6 | 5/5 · 2/6 |
| d: velocity filter 30 ms | 5/5 · 3/6 | 5/5 · 4/6 | 5/5 · 5/6 |
| e: integral 200, effort 60 | 5/5 · 4/6 | 5/5 · 4/6 | 5/5 · 3/6 |

- Failures are the −0.03 backward mount kick (falls at 2.2 s), (−0.02,−0.02), and +0.03 at 3 s (upright, 93% on the feet).
- **Not promoted** (gate 5/6 stress at all durations).

**Sway on v3.3** (exact-contact poses, standing gains, 0.5 Hz, controller B):
- Command 15 mm gives ±24 mm actual (overshoot), survives 60 s, peak cap share 73%, caps ≥ 175 N.
- **Shoe yaw on the block is now ≤ 1°** (was ±6-8°): the twist fix works.
- **Fore-aft creep stops at +5-6 mm**, at the toe brace.
- **Remaining lateral creep is 9-13 mm outward**, which settles by about 15 s (no ratchet). Cap drift is 11 mm.
- Command 25 mm diverges and falls at 10 s (actual sway grows to 300 mm). The standing LQR chasing a moving setpoint is the limit: a proper periodic/TV-LQR along a dynamically consistent sway orbit is needed for larger sway.

**Milestone 1 (60 s sway) is still not passed**: the drift gate is 5 mm, and the larger amplitudes fall.

### Sway milestone 1 on v3.3: periodic LQR (2026-12-08)

**Method** ([periodic_sway.py](walking/noclip-v3/sway-v3.2/periodic_sway.py), [grow_sway.py](walking/noclip-v3/sway-v3.2/grow_sway.py)):
- Record one settled cycle of the exact-contact pose sway; this is a dynamically consistent orbit.
- Run periodic Riccati along it, adding a cost on each shoe's x, y and yaw on its block (weight 2e5) and on the cap floor points (3e4).
- Heavier shoe weights (≥ 1e6) destabilise it.

**Results:**

| Sway | 60 s nominal | Peak cap share | Net shoe creep | Cap drift | Held-out kicks |
|---|---|---|---|---|---|
| 0.5 Hz, ±24 mm, periodic LQR (no foot cost) | holds | 74% | 2.3 → 6.4 mm (ratchet) | 4.0 mm | — |
| **0.5 Hz, ±24 mm, foot cost 2e5** | **holds** | 72% | **2.3 → 2.7 mm** (no ratchet; ±2.5 mm elastic wobble) | 3.9 mm | **3/4** (the −0.016 backward kick falls at 10 s) |
| 0.5 Hz, ±26 mm (continuation ×1.08) | holds | 76% (84% transient) | 0.2 mm | 3.6 mm | — |
| 0.5 Hz, ±28 mm | falls at 36 s | | | | |
| 0.8 Hz, ±13.5 mm | holds | 76% | | 4.9 mm | — |
| 0.8 Hz, drive 28-36 | the seed falls | | | | |

**Finding: sway alone tops out at about 75-80% cap share, at either frequency.** As the swing cap unloads, the swing *shoe* unloads too (down to about 68 N), and past that the shoe-block contact chatters and the rider falls.

This is the physics behind that riding technique:
- For the swing cap to reach zero while the swing shoe still presses 20-40 N, the **hand must pull the pole up** with at least the shoe press plus the pole weight.
- So the last 20-25% of unloading has to come from the hand pull (milestone 2), not from a bigger sway.
- The original ±60-100 mm sway target was mis-specified (and is kinematically limited to about ±45 mm anyway).

**Milestone 1 status, by the letter: not passed.**
- Met: 60 s, caps > 50 N, no net creep, cap drift < 5 mm.
- Not met: the −0.016 backward kick mid-sway falls (3/4 kicks), and the amplitude is below the original target.

Backward fore-aft remains the weak direction, the same one that fails the standing stress cases.

### Hand-pull lift, first attempts

I chose to try the lift first and reviewed the result after step 1 failed.

**Step 1, a scripted pull with the sway LQR unaware** ([lift_test.py](walking/noclip-v3/sway-v3.2/lift_test.py)):
- The pull went up on the pole at the palm, with the reaction on the torso at the shoulder. (The first version reacted on the hand, and the rigid palm–grip connect cancelled it exactly.)
- At 25, 50, 100 and 150 N, **all fell** within 1-2 s. The swing cap never dropped below about 150 N, and the swing shoe chattered between 0 and 570 N.
- My diagnosis was that the arm reaction caused a disturbance the gains had never seen.

**Version A, a pull-aware periodic orbit** ([pull_orbit.py](walking/noclip-v3/sway-v3.2/pull_orbit.py)):
- The pull is delivered through the swing arm's actuators as feedforward (arm torque = palm Jacobianᵀ·F) at each sway peak, with a 0.3 s release.
- The orbit is re-recorded with the pull, and the periodic gains are recomputed on it.
- **F = 10 and 25 N survive 60 s**, which supports that diagnosis. F = 50 N falls.
- **But the swing cap does not unload: about 205-212 N with or without the pull.** The swing shoe load rises by the same amount instead (176 → 194 N).

**Finding: the pull is an internal force loop.** The hand pushes the pole up, the reaction pushes the torso down, the swing leg presses the footrest down by the same amount, and the cap sees no change.

The cap only unloads when the rider's *weight* is carried by the other stilt. At the sway peak the swing side still carries about 28% (190-230 N on the cap, 145-175 N on the shoe), so the **near-single-support weight shift (≥ 95% on the stance stilt) is the real requirement**. The hand pull then only lets the swing foot keep pressing 20-40 N while its pole leaves the floor.

This corrects the earlier "75-80% ceiling = swing shoe unloading" note: at the peak the swing shoe still carries about 145 N, so the ceiling is the sway controller's stability, not shoe unloading.

**Next (step B):**
- Parameterise the pull together with a lateral CoM/hand weight shift: 6-8 scalars (pull F, phase, ramp, release, plus lateral offset amplitude and phase lead).
- Search them with CMA-ES over about 500 short rollouts.
- Then a TV-LQR about the best rollout, then iLQR.

### Step B: CMA-ES over weight shift + hand pull (2026-12-08)

[lift_search.py](walking/noclip-v3/sway-v3.2/lift_search.py), outputs in `walking/noclip-v3/lift-v3.3/`.
- **Setup:** one lift from the footed ±26 mm sway orbit, right side swinging.
- **8 parameters:** an extra sideways CoM shift (via the exact-contact pose table) with its timing and duration; the hand-pull force, timing, hold and release (arm feedforward); and a fore-aft lean.
- **Controller:** the orbit's periodic gains stabilise throughout.
- **Rollout:** 4.3 s, then a check that both caps are back on the floor.
- **Search:** about 420 rollouts per run, 14 in parallel.

**Run 1** (light penalty on the swing shoe):
- best: shift 25 mm (centre 0.2 s after the peak, 1.2 s long), pull 40 N for 0.18 s;
- survives, and returns to both stilts;
- swing cap averages 27 N in the window, below 5 N for 25% of it (one candidate lifted 5.5 mm);
- **but the swing shoe hits 0 N at moments**, so the foot leaves the footrest. That breaks the seated-foot technique. [GIF](walking/noclip-v3/lift-v3.3/lift-cma1-best.gif)

**Run 2** (swing shoe below 20 N penalised 10× more, started from run 1's best):
- best: shift 23 mm, pull 41 N for 0.11 s;
- swing shoe stays 10-47 N (mean 29 N, as intended);
- **but the swing cap no longer unloads:** min 13 N, mean 31 N.

**Reading:**
- The weight shift works: the swing cap drops from about 190-230 N to about 30 N, so about 95% of the load is on the stance stilt.
- The remaining about 30 N is the swing shoe press plus the pole's own weight (about 11 N), which the hand pull should cancel. With a 41 N feedforward pull it doesn't fully, because the periodic LQR's feedback, unaware of the pull's intended motion, pushes back.
- That is exactly what step C addresses: a TV-LQR about the best rollout, so the feedback holds the lift trajectory instead of the sway orbit, then iLQR.

No lift promoted yet.

## 2026-12-08 — Step C (part 1): planned pole lift in the reference
- `lift_search.py`: new `lift_direction()` — weighted least-norm IK direction (per metre) that raises the right cap
  straight up while the right shoe rides its block, palms stay on grips, left cap/shoe fixed. Check: 5 mm → 0.17 mm
  contact error, 15 mm → 1.5 mm. Mostly knees (R −, L +), ankles/hips pitch, a little pelvis drop.
- Ninth CMA parameter `lift_mm` (0–25); q_ref/v_ref/u_ref get `lift_direction·h(t)` on the pull profile, so the
  periodic LQR no longer fights the lift.
- Single test (cma-2 best + 10 mm): cap <5 N for 56% of window, 1.75 mm clearance, shoe mean 33 N — but falls after.
- Running `cma 30 14 0.1 3 lift-v3.3/cma-3.json` (start cma-2 best + 6 mm).
- **cma-3 result** (30 it × 14): best found at iteration 0 and never improved. shift 24.2 mm, pull 38.6 N,
  lift 7.4 mm, hold 0.10 s (at its lower bound), fore-aft 2.7 mm. Survives, back on both caps (106/301 N).
  In the hold window: cap <5 N 67%, clearance 2.6 mm, shoe mean 25 N but min 0 N.
- **Not a pass.** The cost scores *fractions* of the window, so CMA shrank the window to its 0.1 s minimum:
  the real unloaded time is ~0.07 s against the 0.3 s target, and the foot still leaves the footrest for a moment.
  Fix needed: score a fixed 0.3 s window (or reward time unloaded), then TV-LQR about the best rollout.
  GIF: `lift-v3.3/lift-cma3-best.gif`.

## 2026-12-08 — Decision: I will use RL for walking
- Walking will be an RL policy. The current model-based work (exact-contact poses, periodic/TV-LQR, the weight-shift +
  hand-pull lift) becomes references / warm starts / reward shaping for it, not the final walking controller.
- Future scope: walking that adapts to different ground — sand, mud, etc. (terrain / contact randomisation:
  friction, softness/solref, sinkage, damping), so the policy must handle changing ground.
- Lift scoring change: `LIFT_WIN=0.3` scores a fixed 0.3 s window (cma-3 rescored: unloaded 0.072 s, cost 99.5);
  `cma-4` running from cma-3 best, sigma 0.15.
- **cma-4 result** (fixed 0.3 s window, 30 it × 14, sigma .15): cost 91 → 41 but the lift got *worse*: unloaded only
  0.04 s, clearance 1.2 mm, cap mean 35 N, shoe mean 41 N (min 0). Pull 52 N, hold 0.26 s, lift 8.5 mm. Survives,
  lands on both caps (255/387 N). CMA lowered the mean forces instead of producing a sustained lift.
  Conclusion: a 9-parameter search on top of a sway-tuned periodic LQR has plateaued; the feedback still fights
  any sustained unloading. Next is a controller change (TV-LQR/iLQR about a lift trajectory), not more tuning.
- **My decision (01:30 IST): option 2 — start RL now.** First RL task: one right-pole lift + replant on
  firm ground, v3.3 model. Episodes start from the stable sway orbit; LQR keeps approach and recovery; during the
  lift the policy gets authority over hand pull and stance balance so the sway controller can't undo unloading.
  Reward: *consecutive* ticks with cap unloaded for ≥0.3 s while swing shoe stays 20–40 N, then a stable replant.
  I dropped TV-LQR/iLQR for this lift.

## 2026-12-08 — RL tooling installed (I approved)
- Into `.runtime` via `pip --target`: torch 2.14.1+cu126 (pytorch.org cu126 index), gymnasium 1.4.0,
  stable-baselines3 2.9.2, tensorboard; numpy kept at 2.5.5, mujoco 3.17.0 untouched. Log: `rig/walking/rl-install.log`.
- Verified: all import together, CUDA available on the RTX 4060 Laptop GPU (8 GB), GPU matmul OK.
- Next: build the RL environment for one right-pole lift and replant.

## 2026-12-08 — RL right-pole lift environment

Built [the Gymnasium environment and PPO runner](walking/rl-lift/) on approved v3.3, with randomized sway resets, CMA-3 shift and recovery, bounded 16-motor residuals and policy-controlled hand pull/lift height, and reward for consecutive ticks below 5 N cap load with 20–40 N on the swing shoe. The first Gym import returned an empty namespace. Direct reads confirmed access denied for Gymnasium, SB3, PyTorch and TensorBoard in this session, so I separated the physics task and ran it with the readable MuJoCo/NumPy runtime. The [zero-action replay](walking/rl-lift/validation-physics/env-check.json) matched CMA-3 to numerical precision on cap and shoe loads and 72 ms cap unloading. It achieved 48 ms simultaneously unloaded and seated, 1.91 mm signed clearance, and no fall, but missed the stable-replant bonus. Interleaved seeded replay matched exactly and eight randomized-action episodes completed 1,922 control ticks without nonfinite observations or rewards. Official `check_env` and the [12-worker, 200k PPO launch](walking/rl-lift/smoke-launch.log) stopped at SB3 imports before training, so there are no PPO steps/s, reward trend, or TensorBoard events yet. Model and mount hashes are unchanged. Once runtime access is restored, run the 200k smoke first, then budget about 1 million steps on firm ground if held-out return and consecutive unloading improve, with evaluation every 100k.

## 2026-12-08 — Review of the RL environment design
I reviewed step C, the fixed-window results, the installed tooling, and the first environment design.
- Key advice: separate approach/hold/replant reward terms; lift height out of the action; watch hand-pull reliance;
  richer obs (absolute state, contact flags, force history); gate LQR during lift; policy acts into recovery;
  build terrain/ReferenceProvider/effort/asymmetric-critic hooks now; walking later as a full policy.
- I rejected interpreting "unload" as the shoe leaving the footrest. The shoe stays
  pressed (20–40 N) and only the cap leaves the floor.

## 2026-12-08 — RL pipeline verified
- `smoke.py check` → `check_env` PASS; zero action reproduces CMA-3 (72 ms unloaded, 1.9 mm clearance, no replant).
  Output: `rl-lift/validation-gym-2/`.
- `smoke.py train` 200k steps, 12 workers: **1,870 steps/s** (201k in 108 s), 889 episodes. Training return
  −57.6 → −50.0 (first vs last 50 eps); paired deterministic eval −38.6 → −21.0. 0/8 successes, 2 replants (expected
  at 200k). TensorBoard logging worked. At this rate, 10 M steps take about 1.5 h.
- Importing torch, gymnasium and SB3 from `.runtime` returned PermissionError in the physics-only environment. I ran training in the full runtime.
- Next: apply the environment review findings.

## 2026-12-08 — RL lift v2, review

`rl-lift/smoke.py --version v2` selects the 17-action environment. The default remains v1, whose entire 260-tick zero-action trace matched the archived trace exactly. V2 samples a 0–10 mm scripted lift height once per randomized reset, retains the cap <5 N and shoe 20–40 N hold criterion, widens leg residuals to ±0.25 rad with periodic LQR active, and allows corrections for the first 0.5 s after the lift window. It adds absolute state, phase progress, contact flags and eight force samples, plus a reference provider, floor-contact and terrain reward presets, squared torque cost and critic context for later terrain work. Orbit amplitude and frequency randomization are deferred until matched orbit/gain sets are available. The v3.3 model and mount hashes match their prior values. Physics validation in `rl-lift/validation-review1-v2/` matched CMA-3 with 72 ms unloaded, 48 ms unloaded and seated, 1.91 mm signed clearance, no fall and no stable replant. All 1,726 ticks across eight random-action episodes were finite, with seven falls and zero successes. Each episode’s reward terms sum to its return. Zero-action return was −29.55, with stance CoP (−19.25) and slip (−10.96) the largest costs and 9.33 N mean absolute pull over the active window and early recovery. The trainer records episode reward sums and mean pull in TensorBoard and uses initial PPO log std −0.5. No v2 Gym check or training was run here. Next run: `smoke.py check --version v2 --out rig/walking/rl-lift/validation-gym-v2`, then `smoke.py train --version v2 --workers 12 --steps 5000000 --out rig/walking/rl-lift/ppo-v2-5m`. Five million steps is about 44 min at 1.9k steps/s. Use held-out consecutive hold and replant results to decide whether to extend to 10M.

## 2026-12-08 — RL lift v2 → 5 M PPO run
- `lift_task_v2.py` (v1 kept default/reproducible). Lift height sampled per episode, leg residuals ±0.25 rad,
  policy acts through first 0.5 s of recovery, phase reward terms (approach / hold_proximity / hold_tick / hold_300ms /
  replant) logged per component, pull cost over 45 N, effort term, force history (8 ticks) + absolute state +
  contact flags in obs, `ReferenceProvider` and `TerrainPreset` (HARD_GROUND) hooks, PPO log_std_init −0.5.
  Not done: sway amplitude/period randomisation (only orbit-0 exists); explicit LQR gating (widened residual instead).
- v2 `check_env` PASS (`validation-gym-v2/`). Zero-action reward: stance CoP −19 and slip −11 dominate.
- Launched `smoke.py train --version v2 --workers 12 --steps 5000000 --out rl-lift/ppo-v2-5m` (~45 min).
- **PPO v2 5 M result** (44 min, 1,883 steps/s, 20,066 episodes): train return −71.8 → −18.4; deterministic eval
  (12 seeds) −44.7 → −8.5. **Falls 3/12 → 0/12.** Longest cap-unloaded-with-shoe-seated run 0.02 s → **0.06–0.22 s**
  (scripted best 0.07 s; target 0.3 s). Clearance 1.4–8.6 mm. Stance CoP now ~100 mm (in band; cost −17 → −2).
  **Still failing:** 0/12 successes, **0/12 replants** — at episode end the right cap is still in the air (0 N) with
  the shoe at ~95 N, i.e. it learned to keep the pole up, not to put it down; shoe load is above the 20–40 N band;
  slip (~−18) is now the largest cost; hand pull barely used (1–2 N mean), so it lifts with the legs, not the hand.
  GIF: `rl-lift/ppo-v2-5m/lift-rl-703.gif` (`render_policy.py`).
- My v2 review: (a) explicit lift → hold → place phases; cap-up reward capped
  at 0.3 s then slightly negative; reward placing (cap force rising), terminal +10–20 on replant, −5–10 if cap still
  up at timeout; curriculum the hold gate 0.10→0.30 s; extend the policy window to ~0.8–1.0 s. (b) shoe ~95 N means
  the shoe is carrying the lifted pole; hinge above ~50–60 N and make the hand pull useful (no cost ≤45 N, small
  reward when pull reduces shoe load), or phase-condition the band. (c) slip: penalise tangential slip velocity and
  friction-cone margin, not just accumulated slip. (d) 0.5 M smoke first; then 5 M, abort if 0 replants at 2 M.
- Plan for v3: phase machine + replant terminal, 0.8–1.0 s window, shoe hinge >50–60 N + useful pull, slip-onset terms, hold-gate curriculum.

## 2026-12-08 — RL lift v3, explicit placement

`smoke.py --version v3` adds a 0.96 s policy window followed by 1.5 s LQR recovery. Two clear, unloaded cap ticks establish liftoff. Placement starts when the current hold target is met or at 0.60 s, so a short lift can still earn a replant. Cap-up rewards are capped at 25 airborne ticks. Placement rewards rising cap load and falling clearance. A replant earns +15 at episode end after nine consecutive placement ticks with right cap >10 N and right shoe 20–40 N, followed by both caps >10 N for the last nine ticks. A right cap at or below 10 N at timeout costs −8. The hold curriculum starts at 0.10 s and advances to 0.15, 0.22 and 0.30 s at 0.5M, 1.5M and 3M steps on worker reset. The lift shoe-load hinge starts at 55 N. Pull up to 45 N has no direct cost, unloading the seated swing shoe under pull has a small bonus, and the pull cost ends at placement. Slip shaping uses tangential velocity at loaded shoe–pad contacts and the excess above 80% of the effective tangential friction limit. Physics reports and PPO logs include phase reached, replant counts and reward component sums.

Physics validation in `rl-lift/validation-phase-v3/` matched the CMA-3 zero-action early trajectory (72 ms cap unloaded, 48 ms with the shoe seated, 1.91 mm signed clearance). Both caps were loaded at the end and the strict placement gate was missed. All 1,789 ticks in eight random episodes were finite, with eight reaching place, seven falls and zero replants. Reward sums reconciled. Synthetic contact checks verified a capped cap-up reward, a terminal +15 after 108 ms of placement even when the hold goal was missed, a −8 cap-up timeout and no replant credit without liftoff. No PPO or Gymnasium check ran here. Both legacy 260-tick traces matched their previous versions exactly, and model and mount hashes matched. Next run in the full training runtime: `check --version v3`, then `train --version v3 --workers 12 --steps 500000 --require-replant` (requires at least 1/12 deterministic replants). If that passes, run `train --version v3 --workers 12 --steps 5000000 --eval-every 500000 --abort-no-replant-at 2000000`. The 2M evaluation stops the run if all 12 held-out cases miss the replant gate.

## 2026-12-08 — Lift v3 → smoke gate failed, 5 M run started anyway
- v3: 0.96 s lift–hold–place window, hold curriculum 0.10→0.30 s, replant terminal reward (pays even if hold goal
  missed), cap-up timeout penalty, slip-velocity + friction-margin shaping, phase obs (215 dims vs v2's 207).
  physics validation passed, v1/v2 traces unchanged, model/mount hashes unchanged.
- v3 `check_env` PASS. 0.5 M smoke (296 s, 1,693 steps/s): eval return −41.7 → −38.5, **0/12 replants →
  gate failed**; falls 5/12 → 8/12 (exploration noise, std 0.58); no cap lifts yet.
- Judgement: the gate was too early — a replant needs a lift first, and v2 only learned to lift reliably within
  5 M. Running `train --version v3 --steps 5000000 --eval-every 500000 --abort-no-replant-at 2000000`
  (the 2 M abort still guards it). Fallback if it aborts: warm-start v3 from the v2 5 M policy (pad the 8 new obs inputs).
- **v3 from scratch aborted at 2 M** (1,615 steps/s): eval return −41.7 → −23.7, falls 0/12, but **0 lifts,
  0 replants, pull <1 N** — it settled on "stay safe, never lift" (cap-up timeout + slip terms make lifting a loss
  until it can also replant). Checkpoints every 0.5 M in `ppo-v3-5m/`.
- Fallback started: `smoke.py` gains `--init-from` (`warm_start()`: copies a trained policy; the 8 new v3 inputs at
  the end of the obs start with zero weights). Backup `smoke.py.pre-warmstart.bak`. Running v3 warm-started from
  the v2 5 M policy: 3 M steps, eval every 0.5 M, abort if 0 replants at 1.5 M → `ppo-v3-warm-3m/`.
- **Warm-started v3 (from v2 5 M), 1.5 M steps, aborted on 0 replants** — but the abort was a reward bug, not the
  policy: eval return −23.1 → −17.3, falls 5/12 → 1/12, lifts up to 0.156 s and sets the cap back down.
- **Bug:** v3 counted a replant only if the swing shoe stayed 20–40 N for 100 ms with the cap back
  down. Once the pole carries weight again the shoe takes its normal stance load (~300 N), so replant was
  unreachable. Fixed in `lift_task_v3.py`: replant = cap > 10 N with shoe still seated (≥ 20 N, no upper bound),
  and the place-phase shoe > 40 N penalty is off. `LIFT_REPLANT_STRICT=1` restores the old rule; backup
  `lift_task_v3.py.strict-replant.bak`. Re-scored 1.5 M checkpoint: **5/12 replants, 1/12 falls** under the fixed rule.
- Continuing from `ppo-v3-warm-3m/ppo-1500000.zip`: 3 M steps, eval every 0.5 M → `ppo-v3-fixed-3m/`.
- **v3 fixed-rule run, 3 M steps from the warm 1.5 M checkpoint** (`ppo-v3-fixed-3m/`). Evals (12 seeds):
  0 M 5 replants/1 fall · 0.5 M 3/0 · 1 M 6/0 · 1.5 M 4/0 · **2 M 9 replants, 1 fall** · 2.5 M 3/1 · 3 M 3/0.
  Longest seated unload 0.05–0.17 s (plateau ~0.17 s; target 0.3 s). Successes 0 (replant AND hold ≥ curriculum goal
  never in the same episode). When the hold curriculum stepped 0.15 → 0.22 s (2 M), replants dropped 9 → 3 and the
  hand pull rose to ~5 N mean — the policy starts using the pull but loses the replant.
- **Best checkpoint: `ppo-2000000.zip` — first reliable lift + replant: 9/12 lift-and-set-down, 1/12 falls.**
  GIF: `ppo-v3-fixed-3m/lift-replant-2m.gif` (`render_policy.py`, `LIFT_VERSION=v3`).
- My v3 review: (1) pay the replant bonus only when hold ≥ target − 0.02 s
  (or scale by hold/target), small early-place penalty; (2) add target hold + time remaining to obs and start the
  cap-up timeout only after target + 0.1 s, window maybe ~1.2 s; (3) "replant-ready" potential shaping during hold;
  (4) curriculum steps of 0.02 s gated on target-qualified replants ≥ 80% over 30–50 fixed eval seeds; reset some
  episodes mid-hold; (5) 0.5 M diagnostic runs (A/B/C) before another long run.
  **Rejected:** capping the hand pull at ~2.5–3 N — the seated-foot technique *is* pulling the pole up by hand, so rising
  pull (1 → 5 N) is wanted; keep the pull free up to 45 N and only make the pull reward saturate.
- Plan for v4: target-conditioned replant, target/time-left obs, later timeout, replant-ready shaping, gated 0.02 s curriculum on 36 seeds, saturating pull reward (no low pull cap), warm start from v3 2 M.

## 2026-12-08 — RL lift v4, target-qualified replant

`smoke.py --version v4` gives the policy a 1.20 s window plus LQR recovery. The task logs the longest consecutive clear, unloaded and seated hold at replant. A trial that replants with right cap >10 N and shoe ≥20 N for 108 ms, and ends grounded, earns +15 if the hold is within 20 ms of its target. Earlier replants earn 15 × hold/target and a small shortfall penalty. Cap-up penalties wait until the hold target plus 100 ms from liftoff. The observation keeps the 215 v3 fields, including the current target, and appends hold and policy time remaining. Discounted replant-readiness shaping uses shoe-load margin, slip, cap alignment/clearance and pull. Hand pull has no direct cost up to 45 N, and the unload bonus saturates at a 20 N shoe-load drop per tick. The 36 fixed evaluation seeds use the current 0.15 s starting target with overshoot disabled. A target-qualified rate ≥80% and zero falls raises the target by 0.02 s. Rates from 60% to 80% hold it, and two evaluations below 60% back it off by 0.02 s. Training samples a target up to 0.02 s above nominal in about 20% of episodes. Mid-hold resets were deferred for the first diagnostic.

Physics-only results in `rl-lift/validation-target-v4/`: CMA-3 zero action matched at 72 ms unloaded, 48 ms unloaded and seated, 1.91 mm clearance, and no fall. It replanted early at the 0.15 s target, earning +4.80 and a −1.36 early-place cost. Eight random episodes produced 1,852 finite ticks, seven falls, and zero replants. Reward sums reconciled and the discounted readiness sum was zero to numerical precision. Synthetic checks passed for target tolerance, partial reward, timeout grace, the 108 ms seat gate at normal stance load and the 36-seed curriculum rules. V1, v2 and strict v3 matched the archived traces exactly, fixed v3 still replanted, and the model and mount hashes matched. The intended v3 archive passed its ZIP integrity check and declares 215 observations and 17 actions. V4's 217 observations append two inputs, so the existing warm-start path pads two zero columns. The Gym check and policy load/training are pending in the full training runtime. Next diagnostic: `smoke.py train --version v4 --workers 12 --steps 500000 --eval-every 250000 --init-from rig/walking/rl-lift/ppo-v3-fixed-3m/ppo-2000000.zip --out rig/walking/rl-lift/ppo-v4-diagnostic-500k`.

## 2026-12-08 — Lift v4 — 0.5 M diagnostic, 36 fixed eval seeds
- v4: target-conditioned replant (+15 full within 20 ms of target, scaled below, early-place penalty), target and
  time-left in obs, cap-up timeout after target + 0.1 s, 1.2 s window, gated 0.02 s curriculum on 36 seeds
  (start 0.15 s), pull free to 45 N with saturating unload reward. Mid-hold resets deferred.
- v4 `check_env` PASS. Diagnostic 0.5 M warm-started from v3 `ppo-2000000.zip`
  (`ppo-v4-diagnostic-500k/`), 36 seeds — replants / full successes (hold ≥ 0.15 s then replant) / falls:
  start 20 / 5 / 10 · 250 k 21 / **13** / 4 · 500 k **27** / 5 / **1**. Eval return −11.5 → −3.7. Pull ~1 N.
- Note: on 36 seeds the v3 2 M policy is 20/36 replants with 10 falls — the earlier "9/12" was optimistic (small sample).
- Hold "max 0.156 s" is by design: v4 moves to the place phase as soon as the target (0.15 s) is met. The curriculum
  hasn't advanced because full successes are below the 80% gate.
- Next: 3 M continuation from `ppo-v4-diagnostic-500k/ppo-0500000.zip`, eval every 0.5 M → `ppo-v4-3m/`.
- **v4 3 M continuation** (`ppo-v4-3m/`, from diagnostic 500 k), 36 seeds — replants / full successes / falls / mean pull:
  start 27/5/1/1 N · **0.5 M 32/25/0/2 N (best: 69% full success, 0 falls)** · 1 M 20/13/1/33 N · 1.5 M 30/8/0/10 N ·
  2 M 24/16/3/23 N · 2.5 M 10/5/7/30 N · 3 M 23/9/0/20 N. Curriculum never reached the 80% gate and rolled back
  0.15 → 0.11 s.
- Reading: after 0.5 M the policy discovered the hand pull (1 → 20–33 N) and training became unstable — performance
  swung and degraded. Best checkpoint **`ppo-v4-3m/ppo-0500000.zip`**; GIF `ppo-v4-3m/lift-v4-best.gif` (seed 703).
- Likely fixes: lower PPO learning rate / target_kl, keep-best-checkpoint by eval, pull-rate limit or smoothing,
  freeze the curriculum while the policy is changing strategy.
- My v4 review: (1) PPO far too small/aggressive for contact-rich replant — lr 1e-4
  → 1e-5 linear, target_kl 0.015, n_steps 1024–2048/env, batch 1024–2048, clip 0.1, ent 5e-4–1e-3, max_grad_norm
  0.5, fresh optimizer from the 0.5 M weights; (2) low-pass the hand-pull force (τ 0.05–0.1 s), filtered F and ΔF in
  obs, small jerk penalty, keep 45 N max; (3) pull reward only for useful pull (upward pole progress), not raw force;
  (4) freeze curriculum, gate on falls = 0 and full ≥ 24/36 over 2–3 evals; (5) select checkpoints by full success /
  falls / pull stability, roll back on degradation; confirm on 36 fixed + 36 held-out seeds.
  **Filtered:** freeze the goal at 0.15 s (the best checkpoint was trained there), not 0.11 s; **rejected** "penalise
  force during the hold" — in the seated-foot technique the hand pull is what holds the pole up during the hold.
- Plan for v5: calmer PPO (lr 1e-4→1e-5, target_kl .015, 12k/update, clip .1), low-passed pull + jerk penalty, useful-pull reward, goal frozen at 0.15 s, best-checkpoint keeping, 36 held-out seeds.

## 2026-12-08 — RL lift v5, pull smoothing and conservative PPO

`smoke.py --version v5` defaults to a linear PPO learning rate of 1e-4 to 1e-5, target KL 0.015, 1,024 rollout ticks per worker and 1,024 per minibatch, five epochs, clip 0.1, entropy coefficient 5e-4 and max gradient norm 0.5. Each is overridable on the train CLI. Warm start copies policy weights into a fresh optimizer. The hand-pull output is limited to 45 N. Filtering the whole command at 70 ms caused the zero-action rollout to fall by delaying the scripted pulse, so the final controller preserves the scripted feedforward and filters the policy’s Newton adjustment at 70 ms. It appends the applied force and tick-to-tick force change to the observation. The pull cost is quadratic in force change, with no direct cost on steady force. The useful-pull bonus requires upward cap progress or a clear, unloaded cap with a seated swing shoe. The hold goal is fixed at 0.15 s until two consecutive primary evaluations each achieve at least 24/36 full successes and zero falls, then advances by 0.02 s. Best selection and rollback compare the fixed 0.15 s task on the primary seeds, even after the training target advances. `best.zip` ranks by full successes, fewer falls, then lower RMS pull slew. Two consecutive relative full-success drops greater than 20% flag a rollback to that checkpoint in `rollback.jsonl`; training is not automatically rewound. Seeds 1701–1736 are evaluated for reporting only.

Physics-only validation in `rl-lift/validation-pull-v5-final/` reproduced CMA-3 with 72 ms cap unloading, 48 ms seated unloading, 1.91 mm clearance, and a stable early replant. Eight random-action episodes produced 1,915 finite ticks, eight falls and zero replants. Reward sums reconciled and synthetic checks passed for the force filter, quadratic slew cost, useful-pull contact gates, curriculum, checkpoint rollback and learning-rate schedule. V1–v4 traces matched their archived results exactly. The approved model and mount hashes matched. The v4 checkpoint archive passed its integrity and dimension checks (217 observations, 17 actions). V5 appends two inputs for zero-padded warm start. Gym check and PPO still need to run in the full training runtime. Next diagnostic: `smoke.py train --version v5 --workers 12 --steps 2000000 --eval-every 250000 --init-from rig/walking/rl-lift/ppo-v4-3m/ppo-0500000.zip --out rig/walking/rl-lift/ppo-v5-2m`.
- **Reward code review.** I checked `lift_task_v3`, `lift_task_v4` and `lift_task_v5`.
  I confirmed 5 reward loopholes (hold_proximity paid
  without lifting; early replant net-positive at ratio > 0.12 — explains replants ≫ full successes in v4; hold budget
  burned by bad ticks; useful_pull bounce farm; replant_ready favours grazing), several rejected.

## 2026-12-08 — Lift v5 result: regression (best stays v4 ppo-0500000)
- `check_env` PASS. 2 M PPO warm-started from v4 best, calmer PPO (lr 1e-4→1e-5, target_kl .015, 12k/update,
  clip .1), 36 seeds every 250 k (`ppo-v5-2m/`): replants 25–33, **full successes 0 at every eval**, falls 0,
  pull ~3 N. Training was stable (no swings) but didn't improve.
- Why: v5's pull filter changed the dynamics under the v4 policy — its seated hold dropped from 0.156 s (v4 env) to
  0.072 s before any v5 training; the calm PPO then stayed at ≤ 0.084 s. And the early-place loophole (confirmed in
  the code review: net +17·ratio − 2) still pays a ~0.08 s blip-and-land, so there's no pressure to hold longer.
- Next (v6): fix the 5 confirmed loopholes, revisit the pull filter
  (faster τ or let the policy command the scripted part too), keep the calmer PPO but a bit less timid (lr 3e-4→3e-5).
- My v5 review: keep the filter but faster (τ ≈ 20–25 ms) chosen by a zero-shot
  sweep of the v4 best policy over τ ∈ {0,10,20,30,50} ms; warm-start v6 from v4 best, not v5; event-gated rewards;
  PPO lr 3e-4 with target_kl .015, watch clip fraction. Rejected: "shoe unloaded/contact lost" as a hold condition
  (shoe stays seated in this technique) and "terminate on lift".

## 2026-12-08 — RL lift v6, seated hold rewards and zero-shot tau selection

`--version v6` pays and spends hold reward only when the cap is below 5 N and more than 2 mm clear with the swing shoe at 20–40 N. Full replant credit requires the actual hold target. Partial replant improves gradually after half of the goal, and an earlier replant earns zero replant bonus and gives back net positive discounted hold/placement credit plus an early-place penalty. Useful pull is a discounted clearance potential that requires a seated shoe and resets on placement, so bouncing has zero net discounted pull reward. Readiness uses horizontal alignment once clear and seated, with no incentive to graze the floor. Pull slew is charged during lift/hold only. The scripted pulse retains its timing and the filter acts on the policy adjustment. The sweep runs the original v4 checkpoint in the v4 reference and at 0/10/20/30/50 ms in v6, using the same 36 seeds and the v4 observation prefix. It selects the smallest tau that preserves at least 144 ms of continuous seated clearance on 80% of the same qualifying v4 seeds without adding falls. V6 training defaults to that report and stops before starting if it contains no eligible tau. PPO has a 3e-4 to 3e-5 linear learning rate, target KL 0.015 and the remaining v5 settings. Evaluation JSON records the last completed update’s approximate KL and clip fraction.

Physics-only validation in `rl-lift/validation-v6-final-tau0/` and `rl-lift/validation-v6-final-tau50/` reproduced the CMA-3 zero-action replant (72 ms unloaded, 48 ms unloaded and seated, 1.91 mm clearance, no fall). It earned zero replant credit and a −1.02 early-place penalty. Eight randomized episodes per tau produced 1,896 and 1,923 finite ticks, with one and zero raw replants and no target-qualified replants. Reward sums reconciled and synthetic checks covered all five reward loopholes, release slew and tau selection. V1–v5 zero-action traces matched their archives exactly and model/mount hashes matched. The v4 checkpoint archive passed its integrity and shape checks. The Gym check, measured tau and 2M PPO run are pending in the full training runtime. The warm-start source is `ppo-v4-3m/ppo-0500000.zip`, with evaluation every 250k.

## 2026-12-08 — Lift v6 (loopholes closed, no pull filter) — first curriculum advance
- v6: the 5 confirmed loopholes closed (synthetic checks), early replant ≤ 0 below half the goal, full +15
  only at goal, bounce-neutral useful pull, no grazing preference; PPO lr 3e-4→3e-5, target_kl .015.
- τ sweep (v4 best, zero-shot, seeds whose hold ≥ 0.144 s retained of 26): τ 0 → 25, 10 → 23, 20 → 15 (+1 fall),
  30 → 8, 50 → 1. **Selected τ = 0 (no filter)** — the 70 ms filter is what broke v5.
- 2 M PPO from v4 best (`ppo-v6-2m/`), fixed 36 seeds (replants / full / falls) | held-out 36:
  start 34/25/0 · 250k 30/19/1 | 34/16/0 · 500k 32/24/0 | 30/17/0 · 750k 31/26/0 | 36/22/0 ·
  **1 M: goal advanced 0.15 → 0.17 s**, 36/27/0 | 34/21/1 · 1.25 M 32/22/1 | 32/18/0 · 1.5 M 33/22/0 | 34/18/0 ·
  1.75 M 35/26/0 | 32/15/0 · 2 M 33/20/0 | 35/17/0. Max seated hold 0.18 s. KL ok, clip fraction 0.3–0.38 early → 0.07.
- Reading: first time the hold goal advanced; landings near-perfect (30–36/36) with ~0 falls. Honest number is the
  held-out set: ~45–60% full success at 0.17 s — the fixed set is optimistic because it also gates the curriculum.
  Hand pull drifting down (3.7 → 1.3 N) — the policy is holding mostly with the legs.
  GIF: `ppo-v6-2m/lift-v6-1m.gif`.
- My v6 review: (a) three disjoint seed pools — train / validation (gates the
  curriculum, ≥ 100 seeds, Wilson lower bound, 0 falls) / test (untouched); (b) make the pull an affordance:
  pull force/direction in obs, assist curriculum (generous scripted pull early, annealed), no "pull harder" bonus;
  (c) continue from the **1 M** checkpoint (held-out drops 21 → 15 afterwards), 0.5–1 M steps, lr 1e-4,
  target_kl 0.025–0.03, ent ~0.005 for ~0.25 M, revert if clip fraction > 0.25 or falls rise; τ = 0.
  Filter: keep "zero-pull episodes" out — they'd teach the policy not to rely on the hand pull, which is the technique.
- Plan for v7: train/validation/test seed pools with Wilson-LCB gating, pull as affordance with annealed assist (no zero-pull episodes), two-stage PPO, eval every 100k with early stop, warm start from v6 1 M.

## 2026-12-08 — RL lift v7, validation split and annealed pull assist

`--version v7` uses randomized training seeds in [1B, 2B), 120 fixed validation seeds (2701–2820), and the existing 36 test seeds (1701–1736) for reporting only. The evaluation pool batches policy inference and runs physics in separate parallel workers, with no effects on training trajectories. The 0.15 s starting hold goal advances by 0.02 s after two consecutive current-target validation evaluations with zero falls and a 95% Wilson lower bound ≥0.60, which requires at least 83/120 full successes. Checkpoint selection and the three-evaluation patience rule use the same fixed 0.15 s validation task so a difficulty increase cannot move the comparison. Training adds up to 4 N to the scripted hand-pull pulse and anneals that increment linearly to zero over the first 500k steps, applying changes at episode reset. Evaluation always uses nominal assist. Force magnitude and slew retain their v6 indices, and the new features give pull direction in rider coordinates and the current assist. The model, mount, reward and 0 ms filter setting are preserved. PPO starts at LR 1e-4, KL target 0.025 and entropy 0.005, then switches permanently to 3e-5 / 0.015 / 0.0005 at 250k, on latest clip fraction >0.25, or on rising falls at the fixed validation goal. Evaluation logs KL, clip fraction and the switch reason.

Physics validation in `rl-lift/validation-gate-v7/` matched CMA-3 at nominal assist (72 ms unloaded, 48 ms unloaded and seated, 1.91 mm clearance, early replant). The +4 N scripted rollout also replanted without a fall. Eight random episodes at nominal assist produced 1,896 finite ticks, seven falls and one early replant. Eight random training-pool episodes at +4 N produced 1,645 finite ticks, eight falls and zero replants. Reward sums reconciled. Synthetic checks covered the seed pools, Wilson gate, patience, PPO switch, v6 observation prefix, assist resets and parallel collector accounting. V1–v6 zero-action traces and model/mount hashes matched. The v6 1M archive passed integrity and shape checks (219 observations, 17 actions). V7 has 223 observations and appends the four inputs for zero-padded warm start. Gym, real subprocess evaluation and PPO are pending in the full training runtime. Next run: warm-start `ppo-v6-2m/ppo-1000000.zip` for up to 1M steps, evaluate every 100k, and retain `best.zip`.

## 2026-12-08 — Lift v7: early-stopped at 300 k, no improvement — plateau
- v7: 120 validation seeds (gate + best selection, Wilson LCB), 36 test seeds (report only), +4 N pull
  assist annealed over 500 k, two-stage PPO with guard. `check_env` PASS.
- Run from v6 1 M (`ppo-v7-1m/`), goal 0.15 s, validation 120 (replants / full / falls, LCB) | test 36:
  start 107/66/2, 0.461 | 34/21/1 · 100k 105/63/2, 0.436 | 33/18/0 · 200k 110/64/1, 0.444 | 33/18/0 ·
  300k 104/58/2, 0.396 | 36/21/0 → early stop (LCB no better for 3 evals). Pull ~2 N throughout; max hold 0.156 s.
- **Honest standing: ~55% full success (66/120) at a 0.15 s hold, ~90% landings, ~2% falls.** v4 → v7 have
  plateaued here; reward/curriculum tweaks now give little. Structural suspects not yet tried: the periodic LQR still
  runs at full strength during the lift (I considered gating it and widened the residuals instead), the residual limits, and the fixed lift timing relative to the sway peak.

## 2026-12-08 — Structural review and diagnostics
- I started with the hypothesis that full-strength periodic LQR was fighting the hold and tested it zero-shot.
- I added a diagnostic switch to `lift_task.py` (default unchanged; backup `.pre-lqr-alpha.bak`):
  `LIFT_LQR_ALPHA` scales the LQR feedback, `LIFT_LQR_SCOPE=window|hold`. Script `sweep_lqr_alpha.py`.
  Zero-shot v6 1 M on the 120 validation seeds (replants / full / falls):
  α 1.0 → 107/66/2 (reproduces v7 baseline exactly) · whole window α .5 → 1/0/118, α .25 → 0/0/120 ·
  hold only (3-tick ramp) α .75 → 31/0/83, α .5 → 1/0/119, α .25 → 0/0/120.
  **Suspect 1 not confirmed:** the LQR is load-bearing during the hold — weakening it even 25% breaks the hold
  sooner (median 0.156 → 0.06 s) and causes falls. (Zero-shot only; a policy retrained to take over balance could differ.)
- **Residual saturation (30 validation seeds, lift + hold ticks):** policy residuals are at |a| > 0.95 on **87–89%**
  of ticks, in successes and failures alike (left hip roll, left knee, elbows, shoulder roll, right hip roll ≈ 100%).
  The policy is effectively bang-bang at its limits — **residual authority (suspect 2) is the binding constraint**,
  and/or the unbounded Gaussian mean is being clipped (no fine control).
- Suggested v8: larger residual authority on the saturated joints (hip roll, knees, shoulder roll, elbows) and a
  bounded action distribution (tanh-squashed / state-dependent limits), keep full LQR; then retrain from v6 1 M.
- Saturation review: saturation may be a symptom; run zero-shot
  counterfactuals; best structural fix if the policy wants a different pose: add its mean residual (phase-conditioned)
  to u_ref and retrain around zero; tanh-squash only after that.
- I added `LIFT_RES_SCALE` / `LIFT_RES_ZERO_HOLD` diagnostics to `lift_task.py` (default off). Zero-shot v6 1 M,
  120 validation seeds (replants / full / falls): residual ×2 → 0/0/120 · ×0.5 → 52/0/18 (no lifts; hold median 0) ·
  zero residual in hold → 14/0/103. The policy's exact saturated residual is essential: half can't lift, double falls.
- **Root cause found — a constant offset, not bang-bang:** over lift + hold ticks (20 seeds) the residual sits at a
  fixed sign with ~0 sign flips: left elbow −1.00 (std 0.00), right hip roll +0.99, left hip roll +0.99, left shoulder
  roll +0.99, left hip pitch −0.92, right ankle pitch +0.92, left knee +0.92, … The scripted lift reference pose is
  wrong for the lift: the policy spends almost its whole authority holding a different posture, leaving no room for
  balance corrections. **v8 fix:** fold the policy's phase-conditioned mean residual into the reference
  (u_ref and, via IK, q_ref) so the residual re-centres near zero, keep limits, keep full LQR, retrain from v6 1 M
  with the policy output shifted to compensate (so behaviour is unchanged at the start).
- Plan for v8: measure the policy's phase-dependent mean residual, fold it into u_ref and q_ref, re-centre the policy's output bias, zero-shot compare, keep v7 gating/LQR.

## 2026-12-08 — Lift v8, measured lift reference and recentered policy

`measure_lift_bias.py` collects the v6 1M policy's pre-envelope residual in actuator radians at every lift-window tick on 160 training-pool seeds, averaging only full successes at the 0.15 s goal. It saves the raw and five-tick smoothed means, the hold-only mean, and the source checkpoint hash. V8 applies the original window envelope once and adds the same joint-angle offset to the actuator reference and its corresponding MuJoCo joint position, with finite-difference velocity compensation. Full-strength LQR, tau 0, and the residual limits are retained. The warm start subtracts the hold-only mean in normalized action units from the motor output bias and leaves the pull output alone. This is approximate because the profile changes with time, the source policy clips its actions and the LQR now tracks the altered posture. `compare_lift_v8.py` evaluates the actual v6 checkpoint and the recentered v8 policy on the same 120 validation seeds before PPO. It reports paired hold times, full successes, falls, replants and residual saturation. V8 reuses v7's validation/test pools, Wilson and early-stop rules and PPO settings. Training uses nominal pull assist to isolate the reference move.

Physics-only validation showed an exact v7 trace with no v8 bias. An arbitrary nonzero synthetic profile exercised both reference offsets, the ramp and velocity, and reward accounting. Its zero-action rider fell after 185 ticks. Eight randomized episodes under that profile produced 1,688 finite ticks, one replant and no target-qualified replants. That profile is a software fixture and has no bearing on the measured teacher performance. V1–v7 traces and the approved model/mount hashes matched, and the v6 checkpoint archive passed integrity and shape checks. The measured profile, Gym check, 120-seed paired zero-shot report and 1M PPO run are pending in the full training runtime.

## 2026-12-08 — v8 zero-shot: 0/120, all fall — re-centring too small (raw policy means far past ±1)
- `measure_lift_bias.py` (160 eps) → `lift-bias-v8.json`; v8 `check_env` PASS.
- `compare_lift_v8.py` (120 validation seeds): v6 107/66/2 (residual |a| 0.94, saturated 88%) → **v8 0/0/120**
  (residual |a| still 0.87, saturated 73%, pull 8.8 N).
- Cause: the v6 policy's *pre-clip* Gaussian means during lift + hold are far beyond ±1 — left shoulder roll
  +4.5 (range 1.5–6.6), left knee +3.9, left hip roll +3.7, left elbow −3.6, right shoulder roll −3.5, right ankle
  pitch +3.5 … (log_std ≈ −0.64). Subtracting ~1 from the output bias leaves them still clipped at the limit, so the
  rider got the folded bias plus the full old residual — about double the offset. This also explains the long plateau:
  with means deep in the clipped region, PPO's exploration on those joints has almost no effect on the env.
- My fix: re-centre by the measured *raw* mean (per joint, phase-dependent where possible), verify zero-shot
  ≈ v6, and keep raw means inside ±1 during training (tanh-squashed actions or a penalty on |μ| > 1).

## 2026-12-08 - v8 fix-up, raw Gaussian recentering

The schema-2 bias measurement keeps the two quantities separate. The reference table still averages the clipped teacher residual in radians, before the window envelope. The measurement also records the unclipped Gaussian motor means by tick and by lift/hold phase from full-success training episodes. The warm start subtracts the pooled raw lift-plus-hold mean from the final motor bias and leaves the pull head unchanged. V8 rejects schema-1 files. V8 PPO adds a training-only mean-bound penalty, 0.005 times the average squared excess of |mu| above 1, with unchanged Gaussian action mapping, log probability and exploration at initialization. The 120-seed comparison reports raw means, applied saturation, paired holds and full successes. Its target is at least the v6 count minus three full successes and at most three falls. PPO validation also records out-of-range raw motor means.

Physics-only checks in `rl-lift/validation-v8-raw-nominal/` and `rl-lift/validation-v8-raw-biased/` reproduced the respective prior trajectories with the same reference profiles. Eight random episodes per profile produced 1,896 and 1,688 finite ticks with reconciled rewards. Synthetic raw means of +4.5 and -3.6 went to zero after subtracting the raw offsets. A finite-difference check matched the penalty gradient and a mock paired collector confirmed raw means are retained while applied actions are clipped. Model/mount hashes matched. Real raw-mean measurement, the paired 120-seed score, and PPO with the training hook are pending in the full training runtime. Use `lift-bias-v8-raw.json`, `zero-shot-v8-raw-vs-v6.json`, and `ppo-v8-raw-1m/` to retain the failed first v8 artifacts.
- **v8b (re-centre by the raw mean) zero-shot: still 0/0/120** (residual |a| 0.89, pull 20.7 N).
  Checked: observations are relative to the orbit, not the biased reference — not the cause. Cause: one pooled shift
  per joint can't reproduce a phase-varying, partly saturated output — e.g. left knee raw ranges −3.6..+5.5 (mean
  +3.9); shifting by 3.9 sends low-raw ticks to the opposite limit. A constant network shift can't give an exact warm
  start through the clip.
- Next: **behaviour cloning** — roll out v6, record obs and the v6 *applied* residual; target for v8 =
  (applied_v6(t) − bias(t)) / limit (inside ±1 by construction); fit the v8 policy mean by supervised regression
  (keep v6 trunk as init); verify zero-shot ≈ v6; then PPO with the |μ| > 1 penalty.

## 2026-12-08 - v8 fix-up 2, behavior cloning

`bc_v8.py` collects the v6 1M teacher's observations and clipped residual in actuator radians from the v7 environment with nominal hand assist. The default is 96 deterministic and 48 noisy episodes on unique training-pool seeds. Noisy states retain the deterministic teacher label and record the action and motor residual actually applied. BC subtracts the v8 per-tick reference bias in the same pre-envelope units, divides by the residual limit, and copies the teacher pull command. The exact residual can exceed the action bounds when the teacher and reference bias have opposite signs. The dataset retains the unbounded target, while the fit projects it into [-1, 1] and the report counts those projections. Twelve epochs of weighted MSE fit the v6-initialized actor. The value network and log standard deviation stay fixed, and one or two DAgger rounds can optionally label student states visited in the v8 environment. No pooled action-head subtraction is applied. The saved BC checkpoint records its teacher and bias hashes.

`compare_lift_v8.py --bc-policy` evaluates the v6 teacher and the actual BC checkpoint on the paired 120 validation seeds. It reports full successes, falls, applied motor saturation, and mean absolute raw Gaussian motor output. The target remains at least 63 full successes and at most three falls. V8 PPO now requires a matching BC checkpoint, copies its weights into a fresh optimizer, and retains the existing raw-mean bound penalty. Physics-only checks covered feasible target reconstruction, infeasible target projection, provenance, and 666 recorded ticks under stub policies across deterministic, noisy, and DAgger collection. Both eight-seed random runs with nominal and measured bias were finite (1,896 and 1,477 ticks) and reward sums reconciled. The measured-bias zero-action rider fell, while the no-bias trace matched the prior trace. Model/mount hashes matched. The actual BC fit, paired validation score and PPO run are pending in the full training runtime.
- **v8c BC (`bc_v8.py`, 144 eps, 12 epochs, no DAgger) zero-shot: 0/0/120** — residual saturation fixed
  (88% → 28%, |a| 0.94 → 0.60) but all fall.
- **I found an error:** v8 also shifted the LQR reference posture q_ref by the bias. Servo-target
  offsets ≠ achieved joint offsets under load, so the LQR error changed by ~the bias and its feedback (up to the ±0.3
  clip) pushed the rider over. Added `LIFT_V8_UREF_ONLY=1` (bias on servo targets only; backup
  `lift_task_v8.py.qref-shift.bak`). With it, exact imitation reproduces v6 by construction (0.8% labels clipped).
  Same BC policy: **0/28/74** (full/replants/falls) — better, but BC is under-fitted (MSE still falling at epoch 12;
  residual |a| only 0.18).
- Rerunning BC: 160 deterministic + 96 noisy eps, 2 DAgger rounds × 64 eps, 60 epochs, with LIFT_V8_UREF_ONLY=1
  → `bc-v8-dagger.zip`, compare → `zero-shot-v8-bc-dagger.json`.
- BC rerun (256 eps, 2 DAgger rounds, 60 epochs; MSE 0.015 → 0.004) zero-shot: **0/0/119** — better fit, worse result,
  so the problem isn't BC quality.
- **Oracle test (12 validation seeds, LIFT_V8_UREF_ONLY=1):** A) v8 env without bias, plain v6 actions →
  11/7/0 (≈ v6). B) v8 with bias, v6 action minus rows/limit per tick (should cancel exactly; 6.7% clipped) → 0/0/12.
  C) plus sign → 0/0/12. **The bias on u_ref and the policy residual don't reach the motors the same way** (scale,
  envelope, tick alignment or an action filter differ), so "fold the offset into the reference" isn't
  equivalence-preserving in the current code. I used this exact oracle to find the mismatch.

## 2026-12-08 - v8 oracle bug hunt, bounded residual coordinates

Literal B failed because the action clip runs after subtracting the bias, and because v6's orbit-relative observation also includes the previous motor command. The old path fed the teacher the recentered command in that slice. With the measured profile and a synthetic command chosen to avoid clipping, the first active tick matched servo controls within 1e-12 rad while the observation differed by 0.056. On 14,397 archived teacher ticks, 0.82% of old motor labels exceeded the action box and the biggest resulting motor command error was 0.25 rad. The envelope, tick alignment and pull path matched.

V8 now applies the bias solely in servo command coordinates by decoding a bounded residual with asymmetric room around the bias. If b is bias/limit, a policy command r decodes to b + (1-b)r on the positive side and b + (1+b)r on the negative side. The combined command goes through the original envelope and residual limits once. LQR position and velocity references are unchanged, and the observation's previous-action slice contains the decoded command. The reward continues to charge the recentered policy residual. BC uses the inverse of the decoder and new BC checkpoint metadata prevents using old linear-coordinate checkpoints. The archive's decoded targets recover the original residuals to 2.5e-16 rad. Full LQR, tau zero, original model/mount and the PPO mean-bound penalty remain in use.

`oracle_v8.py` runs A, literal legacy B, and corrected bounded B on the same fixed seeds. It saves the first observation, actor, control and state discrepancies. A physics-only test with the measured bias and a history-dependent stub teacher matched A bit-for-bit for corrected B across six seeds. Literal B first diverged at a clipped action in those traces. The v7 regression trace matched and the physics-only biased v8 zero action replanted without falling. Actual v6 checkpoint oracle, BC, paired validation and PPO are pending in the external runtime. Use fresh output names to retain the prior BC artifacts.
- **I found the v8 mismatch:** (1) the policy observes its previous action, so feeding the re-centred action
  into the action history changed what the v6 actor saw; (2) clipping after subtracting the bias cut corrections.
  Fix: residual scaled per side by the room around the bias, decoded motor command goes into the action history,
  bias on servo targets only (LQR q/v references unchanged; now the default). BC uses the inverse mapping.
- **Oracle with the real v6 checkpoint (12 seeds): reference 11/7/0, corrected 11/7/0, control trace matches: True.**
  The offset fold is now equivalence-preserving. Running BC → 120-seed compare (gate ≥ 63 full, ≤ 3 falls) → 1 M PPO
  (`ppo-v8-bounded-1m/`) if it passes.
- BC with the corrected mapping (default settings) → 120-seed compare **0 full / 22 replants / 79 falls** — gate missed.
  My pipeline chained on the compare script's exit code, which is 0 even on a miss, so the 1 M PPO started anyway;
  I stopped it at 100 k (21/0/76). No stray processes left. Since the oracle is now exact, the remaining gap is
  imitation quality (compounding errors). Next: BC with more data + 2 DAgger rounds + 60 epochs, gate parsed from JSON.
- Industry/literature scan saved: `rl-lift/industry-notes.md` (PD offsets around a default pose, pose reward, RSI + early termination, MJX parallel sim, hybrid controller+RL precedent, no stilt-RL prior work).
- **BC with corrected mapping + 2 DAgger rounds (256 eps, 60 epochs) → 120 validation: 32 full / 102 replants /
  7 falls** (v6: 66/107/2), residual saturation **11%** (v6 88%), mean |raw| 0.23. Gate (≥ 63 full, ≤ 3 falls)
  missed, but landings are back near v6 with headroom restored. I decided to start the 1 M PPO from it —
  PPO now has room to work; early stop on validation LCB still guards it. → `ppo-v8-dagger-1m/`.

## 2026-12-08 — Plan: move to Linux laptop + consider MJX (GPU) rebuild
- I am moving the project tonight to: Ryzen 9 9955X, RTX 5070 8 GB, 64 GB RAM, 2 TB SSD, Linux. Open to
  rebuilding RL training on MJX (thousands of parallel GPU envs). Current Windows/CPU work continues until then.
- I checked MJX feasibility for the v3.3 model and the lift environment without editing either.

## 2026-12-08 — v8 PPO from BC+DAgger: collapsed; MJX audit back
- `ppo-v8-dagger-1m/` (120 validation full/falls | test full): start 32/7 | 13 · 100k **36/12** | 8 · 200k 0/51 · 300k 0/57 · 400k 0/65 → early-stopped (LCB no improvement ×3). best.zip = 100k. Train success_rate 0 throughout (v6/v7: 0.14).
- Diagnosis: policy std stayed 0.67 (same as v6/v7). In v6 the raw means sat at ±3–6, so clipping erased that noise on most joints — the saturation hid the exploration noise. In v8 the means are ~0.23, so the full 0.67 noise reaches the servos (BC/DAgger only tolerated 0.10) → every training rollout fails, the fresh critic learns from failures, the actor drifts off the BC policy.
- Proposed v8e: warm start with log_std set to ~ln(0.15), critic warm-up with the actor frozen (~50–100k steps), optional BC/KL anchor to bc-v8-dagger2 decaying over training.
- MJX audit: MJX-JAX can't load the rig unchanged (no ellipsoid–box collider: caps vs shoes/pads, rider vs pads). Use **native MuJoCo Warp** first (supports condim 6/4/3, elliptic cones, pairs, CONNECT). Port `grip.py` as a Warp passive callback; replace `mj_contactForce` with on-device pair reductions. Order on Linux: CPU baseline → CPU/Warp physics parity replay → 256–1024 worlds (rough 5k–30k ctrl steps/s) → port v8 task + PPO (Brax via MJX-Warp or RSL-RL). Go/no-go: no NaNs/overflows, contact timing within 1 tick, hold-load error ≤5 N, ≤5 fewer full / ≤2 more falls on 120 paired seeds, ≥3× new-laptop CPU throughput, ≤7 GB VRAM.
- I kept the noise diagnosis and also noted clip/log-prob mismatch. I chose std 0.07–0.10 over 0.15, a frozen-actor critic warm-up of 50–100k, a mean-only BC anchor β≈5 decaying over 200–400k, and ent_coef 0. I deferred the tanh-squashed head because it breaks warm start.
- I required four v8e checks: assert the std override, anchor on pre-clip means, use a β floor of 0.5 rather than 0, and stop for falls only after two evaluations against the step-0 baseline. GR2PO (critic-free, arXiv 2609.19850) is a candidate for the ~1000-env Warp phase, rather than 12 CPU envs. It needs synced resets, a fixed horizon and non-degenerate groups. For domain randomization, wait until validation full success is stable at ≳0.6–0.7. Start with friction ±10–15% and stilt mass ±5%, and add pushes later.
- I recorded the v8e implementation in `rig/walking/rl-lift/JOURNAL.md`.
- v8e gym check passed; started 1 M run → `ppo-v8e-1m/`.

## 2026-12-08 — v8e 1 M result: stable, but stuck at ~30%
- `ppo-v8e-1m/` validation full/falls | test full: 0 32/7 | 13 · 100k (critic warm-up) 32/7 | 13 · 200k 36/3 | 15 · **300k 37/2 | 12 (best)** · 400k 26/1 · 500k 24/2 · 600k 31/1 → early-stopped (LCB no gain ×3).
- The collapse is fixed (falls 7 → 1–2, std held at 0.10, explained variance 0.74), but full success did not climb toward v6 (66/120).
- Training rollouts (stochastic, std 0.10) still: success_rate 0, per-episode fall reward ≈ −9.7, early_place ≈ −2.3. PPO still sees almost no successful episodes, so it learns to avoid falling (falls down) but not to finish the hold.
- At 0.10 noise the BC policy scores 0 even during frozen-actor warm-up, so it has no recovery behaviour. PPO learns to avoid falling without finishing the hold. I chose a zero-shot σ sweep, then noise-injected (DART-style) DAgger to close the 32 → 66 gap and widen tolerance. RSI comes third. The actions are clipped.
- I built v8f (notes in rl-lift/JOURNAL.md); running σ-sweep then noisy DAgger.
- I kept PPO as the main line and reserved GR2PO for a later comparison. First I ran the toy self-test. Real runs wait until the CPU is free.
- I queued blended critic and group advantage via `--adv-mix` and mid-episode snapshot branching at lift onset, also usable for mid-hold starts. GR2PO and hybrid comparisons run on the Linux laptop later.
- I built `gr2po.py` and ran the Torch-free checks. The blended advantage and branching work was queued next.

## 2026-12-08 — σ-sweep (120 validation, full/falls at σ = 0 / 0.01 / 0.02 / 0.05 / 0.10, pre-clip noise)
- bc-v8-dagger2: 32/7 · 34/6 · 20/8 · 1/38 · 0/77
- v8e best:     37/2 · 37/3 · 35/9 · 2/35 · 0/76
- v6 teacher:   66/2 · 65/2 · 64/3 · 53/3 · 44/6  ← robust (its saturated actions clip the noise away on most joints)
- The students' tolerance is between 0.02 and 0.05; v6 has much more.
- Robust DAgger, rounds 1–3 (deterministic | σ 0.05): 25/8 | 2/59 · 42/1 | 3/43 · 28/3 | 3/39. Deterministic is noisy round to round; noise tolerance not improving yet. Refit is 4 BC epochs per round (MSE ≈ 0.0097).
- GR2PO toy self-test passed (terminal error 0.42 → 0.0006).
- Robust DAgger finished: round 4 33/4 | 7/25 · round 5 stopped (no gain ×2). Best = round 2 (42/1 det, 3/43 at σ 0.05). Gap to v6 (66) not closed; noise tolerance barely moved.
- the BC fit plateaus at weighted MSE ≈ 0.0097 (RMS ≈ 0.1 per action) from epoch 1 and barely moves — that error is larger than the students' own noise tolerance (0.02–0.05). The student is underfitting the teacher: default SB3 [64,64] net, lr 1e-3, 4 epochs per round. Imitation accuracy, not data, looks like the bottleneck. PPO polish not started.
- I chose to start PPO from the exact shifted-v6 weights and pull back the pre-clip means. Zero-shot performance must match v6 at σ 0 and 0.05 before PPO. SB3’s head is linear, and a hard clamp has no gradient.
- gr2po-2 built (--adv-mix, snapshot branching at lift onset/mid-hold, restore bit-exact over 180 ticks). Windows toy checks run; real comparison on Linux.
- I built v8g; running diagnostic → gate → (gated) 500k PPO.
- v8g gate crashed in its self-test (CappedMean/PrefixLinear always expected a bias; probe layer has none). I fixed: bias=layer.bias is not None (backup lift_v8g_policy.py.bias-fix.bak). Re-running gate → PPO.
- v8g diagnostic (151,833 ticks, round-2 DAgger data): the BC error is NOT on the saturated joints — joints ≥99% saturated carry only 3.5% of it. The biggest errors are on the joints that actually move: left ankle pitch (71% saturated, 10.7%), right knee (29%, 10.7%), right elbow (61%, 9.3%), right ankle pitch (36%, 8.9%), hand pull 6.5%. The error did not concentrate on saturated joints; the student underfits the dynamic, balance-carrying joints.
- Only 2 actuators qualify for the ±1.2 cap (left shoulder roll 99.6%, left hip roll 99.2%). So v8g ≈ v6 itself: most joints stay saturated (89–98%), meaning PPO's exploration on them stays as dead as in v6. Expect v8g to start at v6's level but not necessarily to climb.

## 2026-12-08 — v8g: gate passed, PPO holds v6 level but doesn't climb
- Gate (120 validation, full/falls): σ 0 v6 66/2 = v8g 66/2; σ 0.05 v6 53/3 = v8g 53/3. Raw means still 87% saturated. PASS.
- PPO 500k (`ppo-v8g-500k/`), validation full/falls | test full: 0 66/2 | 21 · 100k (critic warm-up) 66/2 | 21 · 200k 65/2 | 22 · 300k 62/2 | 22 → early-stopped (no LCB gain ×3 since step 0).
- First healthy training signal of the v8 line: rollout success_rate 0.48 (v8e: 0), fall term −0.15, explained variance 0.43, std 0.05. But updates are KL-capped (early stop on max KL 0.06 inside updates) and 87% of the means are still saturated, so PPO barely moves the policy. Net: stable, no gain over v6 (still the best, 66/120).
- I ranked the reasons PPO was not beating v6: clipped-Gaussian mismatch on near-saturated joints; noisy critic for sparse multi-phase success; over-conservative updates + impatient early stop; resets miss lift/hold failure states; reward saturates at the 0.15 s goal. Primary: snapshot starts; backup: cap joints ≥90% saturated.
- **My decision: run snapshot-start PPO after the Linux move, on CPU MuJoCo.** 50% full starts / 25% lift-onset / 25% mid-hold snapshots (training seeds only; log how often each event is reached). Hold goal 0.15 s, std 0.05, v8g KL/clip/anchor, reuse v8g's warmed critic, 200k actor steps, eval every 50k on the same 120 full-start validation seeds, no early stop unless falls > 4/120 twice. Stop at 200k if nothing beats 66/120 with ≤ 2 falls; a winner must keep 53/3 at σ 0.05.
- I moved the snapshot-start run ahead of the Linux move. The checks cover a frozen-v8g pool, disjoint seeds, exact restore and bootstrapping. I also prepared the Linux setup script and checklist.
- Work paused at the start of v8h before any files changed.

## 2026-12-08 — v8h: snapshot-start PPO from v8g
- `lift_v8h.py`: frozen-v8g snapshot pool (240 training-range seeds from 1,999,000,000, disjoint from validation/test; half the prefixes with σ 0.05 noise for diversity; tagged with policy/bias SHA-256 and mujoco version) and a mixed-start env (50% full / 25% lift-onset / 25% mid-hold; a snapshot is used only if its hold goal equals the current curriculum goal; restored obs asserted equal to the saved obs). Training: `smoke.py --snapshot-pool --snapshot-mix --no-lcb-stop` (only the fall guard stops), per-start-type fell/success/replant logged. Backups: `lift_v7_train.py.pre-v8h.bak`, `smoke.py.pre-v8h.bak`.
- Pool: lift onset reached 240/240, mid-hold 208/240. Restore check: 448 snapshots obs-exact, 6 replays bit-exact. Pool file 320 MB (pickled MjData, machine/version-specific — rebuild on Linux).
- Run `ppo-v8h-250k/`: from v8g-exact.zip, std 0.05, 50k critic warm-up on the mixed starts, anchor 5 → 0.5 over 150k, 250k total (200k actor), eval every 50k on 120 full-start validation seeds. Win = beats 66/120 with ≤ 2 falls and keeps ~53/3 at σ 0.05.
- I wrote `rl-lift/linux-setup.sh` (venv, pinned versions, cu128 torch for the 5070, env file) and `linux-setup.md` (copy list, install, governor/workers, parity check, rebuild snapshot pool).
- **v8h result** (`ppo-v8h-250k/`), validation full/falls | test full: 0 66/2 | 21 · 50k (warm-up) 66/2 | 21 · 100k 67/1 | 19 · **150k 69/2 | 21 (best)** · 200k 67/1 | 20 · 250k 61/1 | 22.
- Training success by start type (at 50k): full 46% (3% falls), lift-onset 57% (0%), mid-hold 64% (0%) — about a third of mid-hold starts still fail without falling (replant / end of hold).
- Noise gate (`eval_v8h_noise.py`, paired noise): best (150k) 69/2 at σ 0 and **54/3 at σ 0.05** (v6 66/2, 53/3) → passes my win rule. 200k: 67/1, 53/4.
- Verdict: first checkpoint above v6, but by +3 successes on 120 seeds (Wilson LCB 0.486 vs 0.461) — within noise, and test is flat (21/36). Gains peak at 150k and fade by 250k. New best = `ppo-v8h-250k/best.zip`, marginally. Snapshot starts help a little; they don't break the ~55% ceiling.
- I decided to wait until the Linux move before taking the next step.
- Prepared the project as a git repo (main): .gitignore (runtime, *.pkl, BC datasets, tensorboard, locks, .bak, GIFs > 5 MB), .gitattributes (LF), top-level README.md; secret scan clean. Initial commit made locally; not pushed.

## 2026-12-09 — Why v8h's non-fall failures miss the hold (diagnostic only; nothing trained or changed)

Script: `rig/walking/rl-lift/diag_hold_breaks.py` (traces each of the 120 validation episodes of `ppo-v8h-250k/best.zip` tick by tick; its hold reconstruction matches the task's own counter on 120/120 seeds). Output: `rl-lift/diag-hold-breaks-v8h.json`.

- 50 of the 51 non-success episodes don't fall. In 49 of them the cap is clear of the floor for at least 13 ticks (the 0.15 s goal), usually 19–22. The rider lifts long enough.
- The hold counter resets because the swing-shoe force leaves the 20–40 N band for a moment: 23 drop slightly low (15.5–19.6 N), 13 go slightly high (40.0–44.0 N), 9 jump to 166–189 N, and 5 end when the phase moves to place. The clear time is split into 2–6 pieces (most often 4). Best runs reach 4–13 ticks.
- What-if counts of full successes (out of 120) on the same recorded episodes. These assume the policy behaves the same; it wasn't trained under these rules.

| Shoe band | No gap allowed | 1-tick gaps allowed | 2-tick gaps allowed |
|---|---|---|---|
| 20–40 N (current) | 68 (69 real) | 97 | 102 |
| 18–42 N | 82 | 103 | 109 |
| 15–45 N | 101 | 107 | 109 |

- Takeaway: the bottleneck is keeping the swing-shoe force steady, not holding the pole up or balancing. Changing the band or allowing gaps would change the task spec, which I would have to approve. Without a spec change, the options are: (a) a reward term that keeps shoe force near 30 N during the hold, not just inside the band; (b) checking whether the swing-shoe force and the current run length are clearly in the observation (`hold_left` jumps back up when a run resets); (c) finding out what causes the 166–189 N spikes.

## 2026-12-09 — Spec change: 1-tick shoe-force dips allowed during the hold (my decision)

I chose "Allow 1-tick dips". Rule: while the cap is clear of the floor, the swing-shoe force may leave the 20–40 N band for 1 tick without resetting the hold count. That dip tick adds no hold time. The cap must stay up, there must be no fall, and the tick must be inside the lift window.

Implementation: `rig/walking/rl-lift/lift_task_v4.py`, switch `LIFT_SHOE_GAP_TICKS` (env var). The default 0 reproduces every earlier version and result exactly. Backup: `lift_task_v4.py.pre-shoegap.bak`. This is a stopgap: on Linux, I should make it a proper versioned flag that is recorded in the run config.

Re-scored with the rule on (`LIFT_SHOE_GAP_TICKS=1`). No retraining; the same checkpoints as before. 120 validation seeds, full successes / replants / falls, paired noise:

| Policy | σ 0 | σ 0.05 |
|---|---|---|
| v6 (`v8g-exact.zip`) | 96 / 108 / 2 | 90 / 102 / 2 |
| v8h best (`ppo-v8h-250k/best.zip`) | 91 / 103 / 2 | 93 / 105 / 3 |

Under the strict rule these were 66/2 and 53/3 for v6, and 69/2 and 54/3 for v8h. Output: `rl-lift/eval-shoegap1.json`.

- Full success rises by about 25–37 points for both policies, and noise barely hurts it any more (v6 drops only 96 → 90 at σ 0.05, versus 66 → 53 before).
- v8h's small edge over v6 doesn't survive the new rule: 91 vs 96 deterministic, 93 vs 90 with noise. That's a tie within noise.
- These counts are below the replay what-if (97) because the hold counter feeds the observation (`hold_left`) and the timing of the move to place, so the policy acts slightly differently. Now about 12 of the 120 don't replant at all. Training under the new rule should close part of this gap.
- Next on Linux: make the flag proper, retrain from v6/v8h with the rule on, and look at the no-replant cases and the 166–189 N shoe spikes.

## 2026-12-09 — v8i: PPO from v6 with the 1-tick shoe-dip rule (300k)

I built `--shoe-gap-ticks` (default 0; bit-exact with the old code over 2,498 ticks for v4–v8; see rl-lift/JOURNAL.md). I ran it (`rl-lift/v8i-pipeline.log`):
- Gap-0 reproduction of v6: 66/2 and 53/3 at σ 0.05. Exact.
- Gap-1 gate: v6 95/2 vs v8g copy 96/2; σ 0.05: 90/2 vs 90/2. PASS.
- 300k PPO (`ppo-v8i-300k/`), validation full/falls and test:

| Steps | Validation | Test |
|---|---|---|
| 0 | 96/2 | 33/36 |
| 100k (critic warm-up, actor frozen) | 96/2 | 33/36 |
| 200k | 93/3 | 33/36 |
| 300k | 96/3 | 33/36 |

  Clip fraction 0.37 from 122,880 steps on, so the switch to the calm settings triggered.
- No gain: PPO fine-tuning doesn't improve on v6 under the new rule either. v6 itself is now 80% on validation and 92% on test.
- **Blocker found:** the hold-goal curriculum only advances when the validation LCB is at least 0.60 and there are **zero falls**. The LCB is 0.72, but the same seeds fall in every policy: 2717 and 2785 in v6, v8h, and all v8i evals. Both falls happen during place or recovery, after the hold. So the goal never moves from 0.15 s toward 0.30 s.
- Options I considered: (a) diagnose why seeds 2717 and 2785 fall during place/recovery; (b) let the curriculum advance with up to 2 falls in 120. That loosens a rule, so I would need to approve it; (c) train directly at a 0.17 s goal from v6.

## 2026-12-09 — Two persistent falls diagnosed and the v8j direction chosen

Diagnosis (`rl-lift/diag_falls.py`; frozen v6 = `v8i-exact.zip`, shoe gap 1):
- In seeds 2717 and 2785 the right (swing) shoe loses its load at hold onset (44 → 32 → 0 N, briefly 60, then 0) and never reseats.
- The lean then grows from 2° to 11° through the hold. After the cap goes down, the stance shoe also unloads: both shoes read 0 N, the body drops 260 mm, and the fall fires.
- A near-twin seed (2766: same timing jitter, similar lift height) keeps the right shoe at 18–38 N with about 3.5° lean, and succeeds.
- Timing jitter and lift height don't separate fallers from successes, so it's a tipping point at hold onset caused by tiny start-up noise.
- The hand pull is identical across seeds (1.6, 8.1, 7.0, 1.3, then 0 N).

I drew these conclusions from the review:
- I paused PPO to test a deterministic seat supervisor around the frozen v6 policy. It triggers when right-shoe force stays below a threshold for at least 2 ticks, aborts the hold and replants early. I also considered an optional load bias.
- Curriculum gate: zero falls in 120 is too strict at a ~2% base rate (P ≈ 9%). I decided to allow up to 2 falls alongside LCB ≥ 0.60 as a method change; the success and fall definitions stay unchanged.
- I dropped scaling down the hand pull on trigger because the pull is already 0 N during the hold.

I planned the supervisor (default off), a stage 1 sweep over hard seeds, neighbours and perturbed replicas, and a stage 2 sweep over all 120 validation seeds at σ 0 and 0.05. I also added a fall-allowance option for the curriculum gate.

## 2026-12-09 — v8j abort reflex fails; real cause is the stilt being launched sideways off the peg

- Stage-1 screen (`rl-lift/v8j-screen.json`, `v8j-screen.log`) on 46 hard cases (2717, 2785, 20 neighbouring seeds, 24 perturbed replicas): the baseline (frozen v6) scores 26/30/13 full/replants/falls. Every abort config (5/8/10/12 N × 2/3 ticks) gives 26/30–31/12–13. **The abort reflex doesn't help.** Stage 2 was skipped.
- Geometry probe, read correctly: the right peg is a box 250 × 110 × 40 mm, and the shoe sits about −56 mm along its length (normal). In the fallers the shoe's sideways offset goes 19 → 22 → 37 → 57 → 67 mm from tick 88, which puts it past the 55 mm half-width and off the side of the peg. In 2766 it stays at 19 mm.
- Sequence: the hand pull spikes to about 8 N at ticks 82–86, the same in every seed. At ticks 88–90 the right shoe and the right cap both read 0 N while the pull falls from 1.3 to 0 N. The stilt is briefly in free flight, comes back down offset sideways, and never reseats. An abort comes too late.
- Scaling the hand pull down when the shoe unloads targets exactly this moment. I had dropped that option too early.
- I planned a pull governor (cut or scale the pull below F_gov, with optional peak and slew limits and optional sideways seat keeping), plus a sweep with F_gov 20/30/40 N × scale 0/0.5.

## 2026-12-09 — Pull governor fails too; plan: A (advance the hold goal) now, B (failure-focused PPO) next

- Governor screen (`rl-lift/v8j2-screen.log`): 10 configs (cut or halve the pull at 20/30/40 N, an optional 100 mm/s separation trigger, an optional 4 N onset pull cap) give 19–26 full and 12–17 falls, against a baseline of 26/30/13. **No help, often worse.** Both supervisors are shelved; their code stays in, off by default.
- The 2717/2785 neighbourhood falls about 50% of the time under tiny noise, so it's a sensitive region of the start-up conditions, not two isolated seeds.
- I chose to run A first: advance from v6 to a 0.17 s hold with the falls ≤ 2 gate. It uses existing code and tests the target directly. I prepared B in parallel: failure-focused PPO from pre-onset snapshots, with A’s imports left alone.
- Run A (`ppo-v8k-a`, log `v8k-a.log`): PPO from v6, gap 1, `--curriculum-falls-allowed 2`, `--no-lcb-stop`, 400k steps, evaluated every 50k. v6 already qualifies at 0.15 s (LCB 0.72, 2 falls), so the curriculum should promote to 0.17 s after two evaluations. My pass rule: two consecutive 0.17 s evaluations with LCB ≥ 0.60 and ≤ 2 falls, while keeping at least 93/120 and ≤ 2 falls at 0.15 s.

## 2026-12-09 — Run A result: hold goal reaches 0.17 s, but it was the gate, not the training

Run A (`ppo-v8k-a`, 400k): promoted to 0.17 s at 100k. Results, full/falls on 120 validation seeds:

| Steps | At 0.17 s | At 0.15 s | Test at 0.17 s |
|---|---|---|---|
| 150k | 89/2 | | 28/36 |
| 200k | 89/3 | | 29/36 |
| 250k | 84/3 | 93/3 | 29/36 |
| 300k | 87/2 | 99/2 | 28/36 |
| 350k | 88/3 | **100/2** (best at 0.15 s) | 28/36 |
| 400k | 87/3 | 96/3 | 30/36 |

It never qualified for 0.19 s: falls alternate between 2 and 3.

Control, untrained v6 (`v8i-exact`, gap 1), full/falls and LCB:

| Hold goal | v6 | A at 350k |
|---|---|---|
| 0.17 s | **91/2**, LCB 0.674 | 88/3 |
| 0.19 s | 77/2, LCB 0.553 | 81/2, LCB 0.587 |

So v6 already handles 0.17 s. The fall allowance is what moved the curriculum; PPO fine-tuning changes things only at noise level, as in v8h and v8i.

Run B started (`ppo-v8k-b`, log `v8k-b.log`). It mixes 30% hard-region pre-hold starts (pool `v8kb-hard-pool.zip`, 413 snapshots, checked bit-exact) and is scored on 48 held-out replicas plus the standard 120.

## 2026-12-09 — Run B fails; PPO fine-tuning from v6 is exhausted; v9 direction

- Run B (`ppo-v8k-b`) stopped at 100k under its own rule. Validation went from 96/2 to 93/3; the 48 held-out hard replicas went from 12 full / 23 falls to 10/22. No real change.
- Every PPO fine-tune from v6 (v8h, v8i, A, B) moves results only within noise.
- I considered two leading options: CEM over the scripted lift reference with v6 frozen, or a zero-initialised delta head on top of frozen v6 (L = 3, starts identical to v6). I ranked an algorithm swap last.
- I chose CEM first, because it's evaluation only, cheap, and aimed straight at longer holds. Authority expansion second.
- I built both options, off by default. The CEM pass rule is LCB ≥ 0.60 with ≤ 2 falls at a 0.23 s hold, while keeping ≥ 94/120 at 0.15 s.

## 2026-12-09 — v9 CEM: a zero-fall reference found, and a built-in hold ceiling around 0.22 s

`v9-cem.log` and `v9-cem-validation.json`. The search ran 4 rounds × 16 candidates on 24 training-range seeds with v6 frozen. On that panel, the best was 0 falls and a mean clean hold of 0.167 s, against v6's 1 fall and 0.162 s. Finalists on 120 validation seeds, full/falls:

| Hold goal | v6 | Candidate 1 | Candidate 2 |
|---|---|---|---|
| 0.15 s | 96/2 | 73/8 | **88/0** |
| 0.17 s | 91/2 | 61/6 | **82/0** |
| 0.19 s | 77/2 | 38/6 | 50/1 |
| 0.23 s | 0/2 | 0/3 | 0/0 |
| 0.30 s | 0/1 | 0/7 | 0/0 |
| Held-out hard replicas at 0.15 s | 12 full / 23 falls | 27/5 | **39/3** (of 48) |

- **Candidate 2** (shift 24.7 mm, shift lead 0.147 s, lift height × 0.47, pull hold 0.121 s, release 0.174 s) has **zero falls at every goal** and largely fixes the hard region, at the cost of 0.15 s full dropping from 96 to 88. No winner file was written, because it misses the 0.23 s gate.
- **Ceiling:** every candidate, v6 included, scores 0 at 0.23 s and above. The maximum clean hold is 0.228 s. The phase trace at a 0.30 s goal shows hold onset at window_t 0.079 and the cap landing at 0.32–0.33 s (the "lifted and down" branch), well before the 0.84 s place deadline. The scripted reference lowers the pole about 0.25 s after onset whatever the goal, and the frozen policy follows it, so no hold above about 0.22 s is reachable as built. This is a structural reason the 0.30 s target was never in reach.
- Next: add goal-conditioned reference dwell with onset unchanged and seed a new CEM search at candidate 2. Score all goals together to protect the 0.15 s result and randomise dwell. I started an authority-head run in parallel (`v9-authority.log`: L = 3, goal 0.19 s, original reference, 100k).

## 2026-12-09 — The 0.25 s ceiling is in v6's learned residual, not only the script

- v9b: a goal-conditioned reference dwell keeps the scripted lift up to about 0.43 s, with onset unchanged; 312 ticks are bit-exact before the nominal release.
- Exact SB3 probe (`v9b-probe.json`): with the frozen v6, the cap still lands about 0.25 s after onset (clear 0.252–0.264 s, seated 0.168–0.216 s) for the nominal profile, finalist 2 and the dwell profile alike. v6's saturated, time-locked residual lowers the pole itself. The v9b CEM search is skipped, since it's pointless with a frozen actor.
- Next: the policy has to learn the longer hold. I planned to add goal-dwell and a hold-goal curriculum (0.19 → 0.30 s, ≤ 2 falls) to the authority-head trainer. The current authority run (original reference, 0.19 s, 100k) continues as the plain does-authority-help test.

## 2026-12-09 — Authority-head test (L = 3, original reference, 0.19 s): collapses

`v9-authority.log`. Validation full/falls at 0.15 / 0.19 / 0.23 s, plus the 48 held-out hard replicas:

| Steps | 0.15 s | 0.19 s | 0.23 s | Hard replicas |
|---|---|---|---|---|
| 0 | 96/2 | 77/2 | 0/2 | 12 full / 23 falls |
| 50k | 95/3 | 70/2 | 1/2 | 15/16 |
| 100k | 77/4 | 30/5 | 0/5 | 11/18 |
| 110k | 50/19 | 6/16 | 0/18 | 0/17 |

Likely cause: the exploration std is applied in u-space before the ×L scaling. log_std −2 gives 0.135 in u, which is about 0.4 in env-action units, and the σ-sweep showed v6 collapses between σ 0.05 and 0.10. The std should be σ_env / L (about 0.017–0.03, so log_std ≈ −4), or the noise should be applied after scaling. The 50k point hints that the extra authority helps the hard region (falls 23 → 16).

## 2026-12-09 — v9c launched: authority head on the goal-dwell reference with a curriculum

- I built v9c: `--goal-dwell`, reference profiles and a hold-goal curriculum in `v9_authority.py`, plus dwell-aware hard pools.
- I added `--init-log-std` to `v9_authority.py` (default −2 keeps earlier runs as they were; backup `.pre-logstd.bak`).
- Run: finalist-2 profile (`v9c-finalist-2.json`) with goal dwell, L = 3, init log-std −4.1 (0.05 in env units), curriculum 0.19 → 0.30 s allowing ≤ 2 falls, 300k steps, evaluated every 50k. Log `v9c-finalist-2.log`, output `ppo-v9c-finalist-2-300k`.

## 2026-12-09 — v9c fails; consensus to train a fresh policy (v10)

- v9c (`v9c-finalist-2.log`): authority head on finalist 2 with goal dwell, log-std −4.1, 300k steps. At 0.19 s it stayed at 33–53/120, falls rose to 5–11 late, and the curriculum never promoted; 0.23 s stayed at 0. The step-0 baseline was 0.15 s 94/0, hard replicas 40 full / 1 fall.
- `eval_v9_baseline.py`, frozen v6 on finalist 2 with dwell:

| Set and goal | σ 0 | σ 0.05 |
|---|---|---|
| Validation, 0.15 s | 94/0 | 86/1 |
| Validation, 0.17 s | 83/0 | 74/6 |
| Test, 0.15 s | 24/36, 1 fall | 24/36, 1 fall |
| Test, 0.17 s | 20/36 | 19/36 |

  v6 alone scores 33/36 on test, so finalist 2 overfits the 24-seed CEM panel.
- Anything anchored to v6 appears capped near 0.2 s. A fresh policy has to learn the hold length. I checked the suspected time-lock mask and found the residual envelope spans the whole 1.2 s window (`lift_task.py:144`). The time-lock is in the learned policy.
- My plan for tonight: v7 from scratch with the nominal reference, gap 1, falls ≤ 2, no LCB stop, 10M steps (about 700 steps/s on 12 workers), evaluated every 500k (`ppo-v10-scratch`, `v10-scratch.log`). The question it answers: can a fresh actor learn 0.15 s and move on to 0.17 s?
- I planned from-scratch training on the goal-dwell reference with goal sampling for the next Linux run.

## 2026-12-09 — v10 built (fresh PPO on the goal-dwell reference); check passes

- I built `smoke.py --version v10`: fresh PPO on the nominal goal-dwell reference, with v7's reward and residual limits and the 1-tick shoe rule. 25% of training resets use the next hold goal. Promotion needs two evaluations with LCB ≥ 0.60 and ≤ 2 falls, capped at 0.30 s. v10 matches v7 bit-for-bit for 321 ticks through the nominal release. Notes: `rl-lift/JOURNAL.md`.
- I ran `smoke.py check --version v10`: physics check passes (5 episodes) and `check_env` passes.
- Linux commands for tomorrow: a 2-worker 50k smoke run, then `train --version v10 --workers 28 --steps 20000000 --eval-every 500000 --out rig/walking/rl-lift/ppo-v10-dwell-20m`.
- The overnight v7 scratch run (`ppo-v10-scratch`) is at 0/120 full with falls going 42 → 31 at 500k. That's normal this early.

## 2026-12-09 — v7 scratch run stopped; v10b (RSI, shrink-and-perturb) started on CPU

- `ppo-v10-scratch` was stopped at about 7M (main PID only; its workers exited with it). Validation stayed at 0/120 full throughout, and falls rose to 78–96 from 6M. A fresh policy without help doesn't find the lift.
- I built v10b (`lift_v10_rsi.py`, plus `smoke.py` flags `--rsi-pool/--rsi-mix/--rsi-final-mix` and `--shrink-perturb`). I built the pool `rsi-v10b.zip`: 16 v6 rollouts per goal from 0.15 to 0.30 s, approach/lift/hold all reached, 2,671 observations checked plus 648 bit-exact continuation ticks. The 2-worker smoke run is clean.
- Both arms now run on CPU, 6 workers each, 5M steps, evaluated every 500k, RSI annealed from 50% to 20% of starts:
  - A: scratch + RSI (`ppo-v10b-scratch-rsi-cpu`, `v10b-A.log`);
  - B: v6 shrink-and-perturb (0.6, 0.01) + RSI (`ppo-v10b-shrink-rsi-cpu`, `v10b-B.log`).

## 2026-12-09 — v10b arms result (CPU, 6 workers each, 5M)
- Arm A (scratch + RSI 0.5->0.2): 0/120 at 0.15 s every eval; falls 14 -> 0. Learned to stand safely, never lifts. Dead end at this budget.
- Arm B (v6 shrink-perturb 0.6/0.01 + RSI): 0 until 1.5M, then 4 -> 31 -> 47 -> 53 -> 69 -> 49 -> 90/120 (2 falls, LCB 0.666) at 5M; test 21/36. Plasticity restored and still climbing; not yet promoted (needs two qualifying evals). Below v6 (96/2) so far.
- Decision: continue B from final.zip, 12 workers, 6M, RSI 0.2 fixed -> ppo-v10c-B-cont (v10c-B-cont.log). Watching for promotion past 0.19 s, the old v6 ceiling (~0.23 s).

## 2026-12-09 — Direction discussion: forward step instead of 0.30 s in-place hold (pending my approval)
My technique is to lift with the hand while the foot drives the pole forward through the footrest. Lift height and step length are coupled because the pole needs most room passing vertical. I considered a posture reward and a hybrid with the old 8-step walker. The old walker was CEM per-step search (sequence_lab.py, population 18) on the v2 clipping model, not neural RL; late steps drifted because each step was tuned only to survive its own check.
I settled on the following approach:
1. Drop the 0.30 s in-place hold; the primitive becomes lift → carry forward with the shoe seated → replant ahead. Keep the short in-place lift as a regression check. Our CEM's lift x0.47 was the right answer to a degenerate (zero-step) objective.
2. Clearance: tip drop near vertical ≈ s²/(8L) for step s; build lift height and hand/foot sync into the scripted reference from one planned pole pose (3–5 mm floor margin by forward kinematics with the real cap), and score/terminate on actual scuffs. Not a shaped reward.
3. Posture: no continuous posture penalty (causes freezing). Score a "ready" state at landing: CoM/capture point vs next support, torso band (forward lean allowed), pelvis height, deadbands; ~1/4 of the landing bonus. This is the fix for the drunk drift.
4. Architecture: CEM search of one parameterised step on v3.3 (reuse contact_swing.py tip path + sequence_lab.py scoring) → residual PPO with RSI from those steps, rewarded for steady inter-step state → high-level step chooser later.
5. First gate: 60 mm right step, ≥32/36 perturbed starts land within ±15 mm, ≥3 mm clearance during carry, ≤1-tick shoe dip, stance-tip drift ≤10 mm, 0 falls, 150 ms stable loaded contact; then the mirrored left step from that handoff. I also considered a longer milestone: 0.15 m step, then 4-step chains 8/10 with capture point in region after each plant.
I left the spec decision open and kept Arm B running (ppo-v10c-B-cont).

## 2026-12-09 — Arm B continuation (ppo-v10c-B-cont, 12 workers, 6M)
0.15 s validation by 0.5M: 72, 67, 58, 55, 63, 66, 80, 70, 55, 91, 82, 92 /120; last three with 0 falls (test 24, 32, 29 /36). LCB 0.674, 0.596, 0.683: missed two-in-a-row promotion by 0.004, so never tested past 0.15 s. Now matches v6 with fewer falls (v6 96/2). Continued 4M more -> ppo-v10d-B-cont2 (v10d-B-cont2.log) to see whether it promotes past 0.19 s, while the forward-step switch awaits my decision.

## 2026-12-09 — I chose a forward step to replace the 0.30 s in-place hold
I approved a parameterised forward step on v3.3 with the existing model, using the v6 lift reference and LQR, one planned pole pose for hand pull and foot carry, lift height based on step length with 3-5 mm FK clearance, landing-readiness scoring, and CEM. G1 is a 60 mm right step on 32/36 test starts, followed by mirrored G2. Arm B PPO keeps running until the search is ready.

## 2026-12-09 — v11 seated forward-step prototype

`walking/step-v3.3/forward_step.py` uses the v3.3 orbit and periodic LQR from the lift task. The approach keeps the scripted support shift. During the step, one pole-pose track defines the cap path, shoe pose on the block and palm target. The cap is positioned using the actual ellipsoid support point, with 4 mm as the minimum reference margin and an added stride-dependent arc allowance. The upward palm feedforward rises and falls with that track. Landing holds the planned forward cap location and shifts the lateral reference toward the planted pole. The score tracks touchdown and final placement, substep scuffs and clearance, shoe force and consecutive dips, stance-cap drift and final loaded contact. Capture point, torso lean and pelvis height affect only the final readiness score.

`step_lab.py` runs parallel CEM on eight fixed perturbed starts, selects among the four best search candidates on 24 separate validation starts, and reports G1 on another 36. G1 uses the agreed 60 mm command, 15 mm radial landing tolerance, 3 mm carry clearance, one consecutive shoe dip, 10 mm stance drift, zero falls and at least 150 ms stable loaded contact. On promotion, G2 uses the mirrored trajectory from each live passing right-step state, with MuJoCo state copied at the handoff.

Smoke results: the default reference had zero passes and zero falls over three starts. Planned carry clearance was 12.3 mm, while actual minimum was −3.5 to −4.9 mm, with 62–94 scuff substeps and 14–18 consecutive shoe-load dips. The one-round, four-candidate CEM smoke ran on two workers. Its winner scored 64.86 mean cost across two search starts, with zero passes and zero falls. The labeled GIF rendered. See `walking/step-v3.3/smoke-episodes-b3b8352b.json`, `smoke-cem-b3b8352b/best.json` and `smoke-preview.gif`. Model and mount hashes matched. The full search and both formal gates are pending.

## 2026-12-09 — v11b frozen v8i lift followed by forward carry

The completed v11 CEM reached 0/36 passes and zero falls. Its 0.180 s measured carry reflects the selected 0.185073 s duration sampled at 12 ms, so CEM was already changing the duration. v11b adds a separate searchable earliest carry time relative to the original lift clock, widens duration to 0.060–0.360 s, and widens tilt-scale, onset and descent ranges for the new branch.

`step_policy.py` runs the real v8i task and oracle mapping with gap 1. The frozen actor continues to receive the original observations and controls the lift and hand pull. When the right cap is below 5 N, physically clear by at least 3 mm, and the shoe carries at least 20 N, the forward overlay can start. It retargets the cap, shoe and palm together and blends toward placing the cap at the 60 mm target. The three-seed diagnostic reports the native lift and the overlaid step side by side. Policy-backed search is opt-in and right-only. G2 would require a verified observation/action mirror for the actor.

NumPy inference from the archived v8i checkpoint reproduced the native lift observations byte-for-byte through each carry-entry observation (96–106 preceding control ticks). All three starts reached unloaded, seated liftoff at 0.163–0.175 s on the lift clock. The first carry tick had 0 N cap load, 3.7–4.9 mm clearance and 23–25 N shoe load. The next tick had zero shoe load in all three. Net carry travel was −3.3, −2.6 and +1.5 mm across the cases, followed by a fall in each. This clears the unloaded-lift check but fails the forward-carry check. The selected v11 script, rerun on the same seeds, ended at 20.8–21.6° world torso tilt while the reference was 0.67°, so the ready target was measuring real tilt. The v11b physics report is `walking/step-v3.3/v11b-smoke-numpy.json`. No long search was started. Exact SB3 diagnostic replay is pending. Model and mount hashes matched.

## 2026-12-09 — v12 distance-conditioned residual PPO

`smoke.py --version v12` starts from the Arm B checkpoint and keeps the lift motor and hand-pull action layout and limits. It appends distance, carry timing and phase to the v10 observation. The actor and critic copy the original prefix weights, with zero columns for the new inputs and a fresh optimizer. The positive-distance task combines the nominal goal-dwell lift with the v11b carry and replant reference. The curriculum uses 0/5/10/20/30/45/60 mm and samples the next distance on 25% of training resets. Two consecutive 120-seed validation passes with Wilson LCB ≥0.60 and at most two falls advance the distance. The 36 held-out seeds are report-only. Gates use physical cap clearance and contact, a one-tick shoe-load bridge, landing error and 150 ms continuous stable contact after touchdown. The 0 mm rung retains Arm B’s legacy success criterion as one condition alongside the new check and requires at least 100 ms of strict seated clearance.

The positive-distance reward shapes unloading, clearance, seating, placement and a quiet landing. It applies small action-rate and sustained-lean penalties and uses 6° world tilt as the landing readiness deadband. At 0 mm, compatibility replay and evaluation keep the original reward. Training adds small landing and lean terms so PPO gets feedback on the new gate. Workers build per-distance RSI banks only from full starts that succeed, using Arm B-compatible successes to seed 0 mm. Snapshots are captured at nearby pre-carry ticks and restored with an exact observation check before a small pole-velocity perturbation.

Selected `ppo-v10d-B-cont2/best.zip`, recorded at 2M steps with 100/120 legacy full and one fall. No final checkpoint was available at selection. NumPy inference from the checkpoint matched observations, actions, pose, velocity, rewards and termination for 2,460 0 mm ticks on eight validation seeds. Six passed the legacy criterion and zero passed the stricter v12 gate. First-replant error was 14.3–18.3 mm and strict clearance lasted 96–144 ms. The archived v6 in-place lift used 3.5–4.2° torso tilt while unloaded on these seeds and peaked at 18.4–28.5° later in the episodes. The 5 and 60 mm warm-start physics rollouts were finite but fell. The RSI restore, goal sampler, evaluation wrapper and reward-accounting checks passed using real MuJoCo and a Gym stub. See `walking/step-v3.3/v12-smoke-numpy.json`. Model and mount hashes matched. The physics-only runtime could not import SB3 PPO. The full `check_env` and two-worker 50k smoke were still pending.

## 2026-12-09 — v11 forward step built, search started; arm B beats v6
- I built step-v3.3/forward_step.py + step_lab.py (search / G1 / G2 / render). Model hashes unchanged. Default reference smoke: 0/3 pass, 0 falls (planned 12.3 mm clearance, but the cap scuffed and the shoe unseated). Full CEM started on Windows, 6 workers, 8 rounds x 24, 60 mm -> step-v3.3/cem-v11 (cem-v11.log).
- Arm B second continuation (ppo-v10d-B-cont2): 60, 88, 82, 100/120 at 0.15 s (falls 0,1,4,1; test 24,31,28,31/36). 100/120 is the best ever (v6 96/2). Left running beside the search to see if it promotes past 0.19 s.

## 2026-12-09 — v11 search: G1 0/36 (0 falls) and the v11b plan
Medians over 36 G1 cases: tip forward 6 mm of 60; swing cap still 52 N during carry, min clearance -4.3 mm, 58 scuff substeps; shoe 45 N with 11-tick dips; carry fixed at 0.18 s; torso error 24 deg; no stable loaded landing. The bare scripted lift + LQR never unloads the cap (in the lift task the v6 residual does that). For v11b I planned to use frozen v6 for the unload and lift, then add the forward carry. I would search carry timing, fix the ready target and record each tick before running a long search.

## 2026-12-09 — v11b: frozen v6 unloads the cap but cannot carry; I switched to RL forward steps
v11b smoke (3 cases): cap 0 N, 4-5 mm clearance, shoe 23-25 N on the first carry tick, then the shoe unseats and all fall; tip travel -3..+1.5 mm; torso lean ~21 deg (real). The frozen in-place policy is out of distribution once carry starts. I chose to learn the carry with a near-upright ready torso, a multi-criteria gate and dense load-transfer reward. V12 uses residual PPO from arm B, distance in the observation, a 0 → 60 mm curriculum and RSI per distance.
Arm B cont2 at 2.5M: 87/120, 3 falls (one over the 2-fall gate, so no promotion despite LCB 0.639).

## 2026-12-09 — Arm B final; v12 forward-step RL launched
- Arm B cont2 final evals: 3.0M 93/3, 3.5M 90/1, 4.0M **103/120, 0 falls** (test 29/36), promoted to 0.17 s as the run ended. Best in-place lift ever (v6 96/2). best.zip = 4.0M.
- v12: forward-step residual PPO, distance curriculum 0 -> 60 mm, init from arm B; check_env passed at 0/60 mm, 919 exact parity ticks. Strict v12 gate at 0 mm in the 50k smoke: 24/120, 22/120 (1 fall).
- Full run: 12 workers, 5M, eval every 250k, RSI 0.25, init ppo-v10d-B-cont2/best.zip -> step-v3.3/ppo-v12-5m (v12-5m.log).

## 2026-12-09 — GitHub updated
Pushed 0fedb0b to sai-shashankN/takeuma-tag main: 268 files, no secrets found in the staged diff, largest file 8.1 MB. Excluded: live v12 run dir, intermediate checkpoints, trainer logs, monitor CSVs, 3 snapshot archives > 20 MB (see .gitignore).

## 2026-12-09 — v12 5M result: 0 mm strict gate 77/120, 0 falls, rising
Last evals 57, 73, 77 /120 (LCB 0.553; gate 0.60), 0 falls. Of the 43 failures, all 43 fail target_replanted (landing criterion); only 6 fail the legacy lift itself. Continued 5M from final.zip -> step-v3.3/ppo-v12b-cont (v12b-cont.log). If it stalls under ~85, inspect the target_replanted criterion at 0 mm.

## 2026-12-09 — v12 resume fix
First continuation crashed at start: train_v12.initialize only accepted the Arm B (narrower) observation space. Added a resume path: a checkpoint whose spaces already match v12 is loaded directly, parity audit skipped (backup train_v12.py.pre-resume.bak). 4k-step smoke passed; continuation relaunched (12 workers, 5M -> ppo-v12b-cont).

## 2026-12-09 — v12: 0 mm passed, 5 mm collapses
Continuation: 0 mm evals 74, 64, 81, 63, 54, 53, 84, 64, 67, **98 (1 fall), 87 (2 falls)** -> promoted to 5 mm at 2.75M. At 5 mm: 0/120 with 88-107 falls at all 9 evals, no learning. Suspect a discontinuous carry reference for d > 0 (same symptom as v11b). I planned to check continuity as d → 0, compare per-tick 0 and 5 mm traces from the 2.75M checkpoint, fix the ramp and add finer rungs.

## 2026-12-09 — v12b continuous distance reference

The 2.75M checkpoint confirmed the discontinuity. At 0.1, 1 and 5 mm the old overlay could add the same 21.45 mm translation as well as a full-scale carry-phase and time-remaining input. The 5 mm traces for seeds 2701–2703 all hit 0 N swing-shoe load within two to three ticks after carry entry. Seed 2702 fell during transfer at 1.159 s on the lift clock. The native scripted pull and lift clock did not change, but the large state and observation changes also changed the policy’s applied pull by up to 45 N.

v12 now ramps the extra vertical lift, stance anchoring, support transfer, phase observations and reward blend with smoothstep over 0–20 mm. The commanded forward displacement still enters at its requested scale. Below 12 mm the gate uses the native seated lift and replant phase with the commanded landing target, the same strict 100 ms clearance and 150 ms loaded-contact checks as at zero. The full carry gate starts at 12 mm. The new grid is 0/1/2/3/5/8/12/20/30/45/60 mm. Three replay seeds matched the old 0 mm traces exactly for 919 ticks.

Maximum overlay deltas over three replay seeds are below. Applied pull is compared with the corresponding closed-loop 0 mm replay.

| Command | Old/new translation | Old/new servo target | Old/new angular velocity target | Old/new applied pull delta |
|---|---:|---:|---:|---:|
| 0.1 mm | 21.45 / 0.100 mm | 0.1342 / 0.0004 rad | 3.757 / 0.006 rad/s | 38.67 / 0.76 N |
| 1 mm | 21.45 / 1.010 mm | 0.1361 / 0.0040 rad | 3.790 / 0.058 rad/s | 42.97 / 4.34 N |
| 5 mm | 21.45 / 5.198 mm | 0.1444 / 0.0319 rad | 3.940 / 0.722 rad/s | 45.00 / 34.47 N |

Paired NumPy checkpoint inference on all 120 validation seeds gave **87 full / 2 falls** at 0 mm (LCB 0.639, matching the archived SB3 result), **0 full / 103 falls** on the old 5 mm branch, and **89 full / 1 fall** at the new 1 mm rung (LCB 0.657). Per-tick cap and shoe loads, tip position, torso tilt, phases and reference changes are in [the audit](walking/step-v3.3/v12b-distance-audit-numpy.json). The first nonzero rung is ready for a resumed training run. SB3 inference is pending in the full training runtime and no PPO run was started here. Model and mount hashes matched.

## 2026-12-09 — v12c motor smoothing audit

`--residual-ema` applies the new-sample weight α to the 16 clipped normalized motor commands. The first command initializes the filter. The hand-pull channel remains on its existing timing and control path. The existing action-history observation already carries the applied, enveloped residual, so the checkpoint input shape and LQR reference are unchanged. `--action-rate-all` substitutes an all-phase penalty on change in the raw clipped action, including the hand channel, for the old phase-gated action-rate term. `--torso-rate` optionally penalizes squared angular speed capped at 16 rad²/s². All three options default to zero, and training and evaluation use the same configured task. New periodic, best and final checkpoints are written to a temporary file and replaced atomically. Snapshot restores preserve the filter and action history.

At the first audit, the live run was at 2 mm and `best.zip` matched `ppo-0750000.zip` byte-for-byte. Across 120 validation seeds, EMA off gave 9 full successes and 6 falls. α=0.5 gave 0 full and 23 falls, and α=0.3 gave 0 full and 78 falls. Mean per-episode torso RMS was 0.70/0.80/0.98 rad/s and leg RMS was 0.76/0.85/0.91 rad/s in the same order. The applied motor-command change fell from 0.0301 to 0.0229 at α=0.5, while the rider itself moved faster. [750k audit](walking/step-v3.3/v12c-jitter-audit-numpy.json)

CPU checks passed for first-command initialization, motor-only filtering, the approach action-rate term, optional torso clamp, and exact snapshot continuation. Reward sums matched at 0, 2 and 20 mm. Atomic replacement was verified with a fixture. The model and mount hashes matched. The live training PID was 76244, and it continued throughout the audit. No PPO run was launched here.

The 1M checkpoint and the best checkpoint again matched byte-for-byte at the 2 mm rung. On all 120 validation starts the unfiltered policy gave 14 full successes and 6 falls. α=0.5 gave 0 full and 24 falls, and α=0.3 gave 0 full and 67 falls. Mean torso RMS was 0.72/0.83/1.01 rad/s, torso peak was 5.38/5.34/8.05 rad/s, and mean leg RMS was 0.78/0.86/0.92 rad/s. Mean raw action-change RMS was 0.147/0.143/0.147, applied motor-change RMS was 0.0299/0.0229/0.0238, and mean tilt was 6.3/11.2/11.9°. These NumPy replays matched the archived unfiltered SB3 counts at both checkpoints. Resume with the all-phase action-rate penalty at 0.020 and leave EMA and torso penalty off. [1M audit](walking/step-v3.3/v12c-jitter-audit-latest-numpy.json)

## 2026-12-09 — 5 mm cause found and fixed; v12c launched
Cause: a 0.1 mm command added a 21.45 mm reference correction and switched the phase input on at full strength (discontinuous). Fixed: 0.1 mm now adds 0.100 mm, the phase input blends smoothly, 0 mm unchanged (919 ticks exact). 2.75M checkpoint replay: 0 mm 87/2, old 5 mm 0/103, new 1 mm 89/1 (LCB 0.657). Finer rungs from 1 mm. Launched v12c: from ppo-v12b-cont/ppo-2750000.zip, start 1 mm, 12 workers, 5M, eval 250k -> step-v3.3/ppo-v12c-1mm.

## 2026-12-09 — My choice: stabilise torso and legs (jitter)
measure_jitter.py on v12c best at 1 mm (seeds 2701-2703): torso angular speed RMS 0.52-1.25 rad/s (max 5.8), leg joint speed RMS 0.6-0.95 rad/s, action change RMS 0.12-0.19/tick, tilt mean 4-6 deg, max 11-23. Existing terms: tilt penalty > 8 deg, action_rate -0.010 only in carry/transfer. I planned flags for EMA 0.5 on the residual and action-rate -0.020 in all phases, with a torso-rate penalty only if needed. I replayed the checkpoint with EMA on and off before resuming. v12c kept training meanwhile (1 mm: 86/1, 91/0 → promoted to 2 mm at 500k).

## 2026-12-09 — EMA rejected; second distance discontinuity (1 -> 2 mm)
My v12c audit at the 1M checkpoint: EMA off 14/6, EMA 0.5 0/24, EMA 0.3 0/67 (smoother commands, more wobble and falls) -> EMA rejected; action-rate penalty in all phases (0.020) kept as an option. v12c at 2 mm: 9/6, 14/6. Same 500k checkpoint (eval_v12.py): 1 mm 91/0, 2 mm 9/11 -> another discontinuity between 1 and 2 mm (failures mostly in the lift/hold itself). Stopped v12c (PID 76244 only). I planned a before-and-after table across 0-5 mm to check the fix.

## 2026-12-09 — v12d seated-hold bridge for early distance rungs

The 500k checkpoint audit compared 0, 0.5, 1, 1.5, 2 and 3 mm tick by tick. The native gate, 0.15 s hold goal, 0.155 s earliest carry time, action window and carry-timing observation use the same settings at 1 and 2 mm. The three detailed cases triggered carry at 0.163 s at both distances. The raw distance observation changes from 0.0167 to 0.0333, and the carry phase and remaining-time features change smoothly with their blend from 0.00725 to 0.028. Pre-carry motor actions differed by at most 0.00071. After carry began, the added servo offset grew from 0.0040 to 0.0082 rad and its angular velocity offset grew from 0.057 to 0.162 rad/s. At 0.187 and 0.199 s the cap remained at 0 N, but the 2 mm shoe fell to 16.9–19.9 N for two consecutive ticks on all three cases. The one-tick bridge ran out and the native hold reset. The active lift/place phase, rewards and fall outcomes then diverged.

Freezing only the observation extras at their 1 mm values left the 2 mm result at 3/24. Freezing only the mechanical reference gave 21/24 and restored the native hold on all 24. At 3 mm the same mechanical ablation gave 20/24. v12d therefore keeps the 1 mm lift reference and support corrections for these early rungs. The remaining commanded forward reach blends in after the native hold latches. The policy still sees the true commanded distance and the gate scores the original target. The support bridge fades between 5 and 12 mm and leaves the existing full carry at 12 mm and above. The 0 and 1 mm replay traces matched exactly.

A first bridge that also increased the support corrections on release recovered 119/120 holds at 3 mm but reached only 55 full successes. Holding the support corrections through landing reached 69/120. On 24 training-range starts the 0.30 s reach ramp achieved 18/24 at 3 mm, versus 3/24 at 0.12 s, 12/24 at 0.18 s and 16/24 at 0.45 s. The 0.30 s ramp was selected before the final validation replay. [Pre-fix trace and validation](walking/step-v3.3/v12d-before/) · [Ablation](walking/step-v3.3/v12d-ablation/validation.json) · [Ramp audit](walking/step-v3.3/v12d-ramp-check/validation.json)

Final paired results for `ppo-v12c-1mm/ppo-0500000.zip` on 120 validation seeds, using NumPy inference from the archived actor weights:

| Requested distance | Before full / falls | After full / falls | After Wilson LCB |
|---|---:|---:|---:|
| 0 mm | 48 / 0 | 48 / 0 | 0.317 |
| 1 mm | 92 / 0 | 92 / 0 | 0.683 |
| 2 mm | 9 / 11 | 94 / 0 | 0.701 |
| 3 mm | 0 / 33 | 91 / 0 | 0.674 |
| 5 mm | 0 / 76 | 54 / 1 | 0.364 |

At 5 mm the fix recovered 119 native holds, but landing/replant errors still block the rung. The largest validated starting rung is 3 mm. All 1,838 checked ticks at 0 and 1 mm matched the pre-fix replay exactly. The detailed 2 and 3 mm traces held the mechanical target at 1 mm through the native hold and reached the full commanded reference on each start. The NumPy pre-fix run counted one more 1 mm success than the SB3 replay. The action-rate option is available for resume and EMA stays off. No PPO run was started. Model and mount hashes matched. [Final validation and per-tick differences](walking/step-v3.3/v12d-final/)

## 2026-12-09 — 1 -> 2 mm cliff fixed; v12d launched
Cause: the larger mechanical reference at 2 mm pushed the swing shoe below 20 N for two consecutive ticks during the hold, resetting it (the 1-tick bridge ran out). Fix: keep the 1 mm lift/support reference through the hold, then add the remaining reach over 0.30 s; true distance still observed and scored. 500k checkpoint replays before -> after: 2 mm 9/11 -> 94/0, 3 mm 0/33 -> 91/0, 5 mm 0/76 -> 54/1 (landing errors). Launched v12d: from ppo-v12c-1mm/ppo-0500000.zip, start 3 mm, action-rate-all 0.020, EMA off, 12 workers, 5M, eval 250k -> step-v3.3/ppo-v12d-3mm.

## 2026-12-09 v12d result; loose-tolerance finding; v12e running and strict-step plans
- v12d (from v12c 500k, start 3 mm, action-rate-all 0.02): 3 mm passed (93, 94/120, 0 falls). 5 mm noisy 7-68/120, ~0 falls; best 4.5M 68/120.
- Jitter (measure_jitter, seeds 2701/2706/2734): torso |w| RMS v12c@1mm 1.25/0.65/1.00 -> v12d-4.5M@1mm 0.54/0.57/0.57 (max 5.8 -> 1.3 rad/s), tilt max 30 -> 10.5 deg. @5mm 0.56/0.55/0.98. No torso-rate needed yet.
- Finding: tol = max(15 mm, 0.5d) Euclidean below 30 mm, so in-place replants pass. 5 mm successes moved forward median 1.8 mm (lateral ~6.7 mm). Failures: 0 falls, 11/52 overshoot > 90 mm.
- I chose a decoupled metric (dx in [max(2,0.5d), d+max(5,0.25d)], |dy - bias| <= 10 mm), overshoot penalty, fresh continuation from 4.5M.
- v12e (old metric, 5 mm, from 4.5M) is running in the meantime (v12e-5mm.log); it will be replaced by v12f-strict once 12e lands.
- GIF v12d-5mm-step.gif (seed 2706): an old-metric "success" with 1.6 mm forward, so effectively in place.

## 2026-12-09 — v12e strict forward-step scoring

`--strict-step` separates forward progress from lateral placement. The forward band is `[max(2 mm, 0.5 d), d + max(5 mm, 0.25 d)]`. The signed lateral bias is +6.636 mm, the measured median terminal offset of the 68 loose-gate 5 mm successes from the 4.5M checkpoint. That same bias applies to touchdown and final positions, with ±10 mm lateral tolerance below 20 mm and ±8 mm from 20 mm onward. The bias falls linearly from its full value at 20 mm to zero at 60 mm. The old carry, loaded-contact and fall conditions still apply. Strict training and evaluation use the same gate, and strict curriculum sampling starts at 5 mm. The legacy gate remains the default.

Placement reward now uses the sum of forward and lateral violations of those bands in strict mode. The dense carry placement term is a small potential difference. The terminal overshoot term uses the larger forward displacement of touchdown and episode end. A 50 mm excess costs 75% of the nominal landing bonuses after their existing distance blend. The all-phase action-rate term remains available and EMA stays off for the continuation.

The 5 mm NumPy replay matched all 120 archived SB3 pass/fail classifications, including 68 loose successes and zero falls. It showed 14 terminal displacements above 90 mm, versus 15 in the archived case data. In all 14 replays, touchdown was −1.9 to +1.3 mm and the forward reference peaked at 6.05 mm across the group. Crossing 90 mm happened at 2.17–2.46 s on the lift clock, after the motor-residual envelope had ended. At that point the cap carried 0 N and 12–15 LQR joint corrections were clipping. Most also had a completely unloaded shoe. The large movement is a loss of contact during recovery. The reference trace shows no large commanded stride or missing distance scale. [Loose replay](walking/step-v3.3/v12e-loose-audit.json) · [Overshoot traces](walking/step-v3.3/v12e-loose-audit-tail.json.gz)

Re-scoring the 4.5M checkpoint on 120 validation seeds per distance gave **4 full / 0 falls at 5 mm** and **0 full / 42 falls at 8 mm**. The loose 8 mm result was also 0 / 42. At 5 mm, the four strict successes had a median terminal forward displacement of 4.01 mm. Their accepted forward bands were 2.5–10 mm at 5 mm and 4–13 mm at 8 mm. Bounds, annealed bias, overshoot calibration, reward sums, and matching trainer/evaluator settings passed CPU checks. The flag changed scoring only across 612 exact paired physics ticks. Model and mount hashes matched. No PPO run was launched. [Strict evaluation](walking/step-v3.3/v12e-strict-audit.json)
- I added strict scoring (`--strict-step`). Re-scoring the 4.5M checkpoint:
  - 5 mm: 68 successes / 0 falls under the old rule, 4 / 0 under the strict rule.
  - 8 mm: 0 successes / 42 falls under both.
- The >90 mm tail is loss of contact in recovery after an in-place replant, not a scaling bug.
- Stopped v12e (PID 59140; at 500k it was 61/120 under the old rule).
- Launched v12f-strict from v12d 4.5M at 5 mm (v12f-strict.log).
