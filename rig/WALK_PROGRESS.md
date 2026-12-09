# Takeuma Tag walking follow-up

## 6 December 2026

### 20:57 IST · Starting point

The prior session delivered a planted step in either direction and a continuous right-to-left sequence that passed 4 of 8 checks. This session tests whether the second swing can respond to the preceding landing, then attempts a third step on the same simulated state.

### 21:01 IST · Why the second step fails

I ran the previous sequence on two exploratory sets of 20 starts. It passed 7 of 20 with small initial velocity changes and 8 of 20 with a wider range. Among the 38 cases that launched step two, every left tip advanced at least 100 mm and every right support tip stayed within 20 mm. The common failure was losing stable contact between the shoes, pegs, and floor after the swing. Two wider starts did not meet the first-landing gate.

Two cross-entropy searches are running from identical motor settings and training starts. One fits a shared second-step tune. The other makes small changes to the swing based on the measured first landing. Their zero-correction controller reproduces the earlier continuous simulation, and the training snapshots agree with the continuous verification on the initial checks.

### 21:15 IST · A shorter second step gives the third step a chance

On a separate set of 26 screening cases, the fixed tune and the state-adaptive launch each passed 10 cases. The previous chain passed seven. Inactive feedback reproduced the old continuous trajectory exactly, and a three-update PPO smoke run completed.

The direct third-step attempt from the old two-step finish failed all 32 grid configurations. Its best run fell 0.47 seconds after the third launch. The old nominal second landing ended with a backward center-of-mass velocity of 0.42 m/s and a 295 mm gap between the projected capture point and the line between the tips.

A shorter second swing still advanced the tip 116 mm while reducing that gap to 49 mm and reducing backward speed to 0.093 m/s. This is close to the new handoff screen of 45 mm and 0.065 m/s backward speed. Two joint-control searches now target the handoff itself, with one allowed to retune swing reach and tempo.

### 21:28 IST · Paired two-step results

The 24-case screen picked the broad handoff tune for strict second-step placement. It passed 18 of 24 cases, compared with 9 for the previous chain. On an independent 36-case suite it passed 28 cases, compared with 12. On the wider 40-case suite it passed 26 cases, compared with 18. The wide suite included three runs that did not meet the first landing gate. Those runs count in both denominators. The fixed retune led the 24-case screen for handoff readiness with 5 of 24, compared with 2 for the previous chain. It scored 2 of 36 on the independent suite, compared with 3 for the previous chain. A second-step placement in these tests takes at least 100 mm of forward travel, at most 20 mm of support-tip drift, and at least 0.25 s of both tip and peg loads at the end.

The nominal broad handoff reduced the capture-point gap to 0.6 mm and ended at 0.011 m/s forward with a 195 mm second-step advance. The same checkpoint still rarely reaches the handoff target across perturbed starts. The paired results report readiness and placement as separate metrics.

The first third-step searches moved the next stilt forward but lost shoe-to-peg contact after touchdown. The new feedback reads the actual peg position and uses the shoe's MuJoCo Jacobian to compute bounded leg joint target corrections. It also uses the center of mass to damp pitch and roll on landing. Two nominal-only searches found passes with this addition. Live-state verification and perturbed tests are running.

### 21:41 IST · Three steps on one live state

The compact handoff and shoe-tracking controller produced a continuous right–left–right sequence. The last tip advanced 203 mm and lifted 35 mm. The supporting tip moved at most 8.7 mm. Both tips and pegs carried load for the final 0.73 s. The replay follows this exact run through 7.70 seconds.

I froze that checkpoint after the screening round. In a fresh suite that repeats the same two-step lead-in, it passed all 35 third-swing shoves of up to 3 N for 80 ms and the unshoved run. It passed 32 of 35 shoves of up to 6 N plus the unshoved run, using a separate seed. End-to-end robustness is still the bottleneck. With varying initial velocity, motor strength, and floor grip, 17 of 36 starts completed step two and one completed step three. That one was the nominal start.

Two follow-up searches tune the second-to-third transition jointly. Another diagnostic tries a mirrored fourth swing from each of the nominal three-step landings. These are separate from the frozen benchmark and replay.

### 21:53 IST · Four continuous steps and transfer check

The compact three-step checkpoint finished upright but was already drifting backward. I added a training objective for low landing momentum, which produced a separate third-step controller with a 1.3 mm capture-point gap and horizontal center-of-mass speed below 0.01 m/s. The fourth swing needed additional independent hip, knee, and elbow motion to clear the peg and land. The verified nominal fourth step advanced 289 mm with 14.4 mm of support drift, 0.78 s on one loaded stilt, and both pegs and tips loaded for the last 0.47 s. The full run lasted 9.95 s. Forward speed was 0.48 m/s at the fourth landing endpoint. The current replay ends there.

The new four-step controller passed 19 of 24 tests with one nominal case and 23 fourth-swing shoves, each up to 3 N for 80 ms. Only the nominal case passed in the 24-test suite with variation from the start. Of those starts, 14 reached the second landing gate and one reached the fourth swing.

The late second-swing PPO run completed 285 updates and 408,008 controller decisions. Its final exported actor passed 25 of 36 on the independent paired benchmark. I resumed its training state on a copy through update 286. The original scripted validation reproduced its previous 18 of 24 passes. The installed placement and third-swing tests reproduced their recorded results.

### 21:55 IST · Final installed verification

The two joint second-to-third searches each finished with one strict training pass out of seven starts. Neither replaced the frozen controller. The two fourth-step searches with independent swing controls both found a passing nominal sequence. The published one uses the full 2.25 s third-step window and is the exact checkpoint used in the replay.

The installed four-step controller reproduced every row in the saved 24-case shove report. Two additional seeds gave 18 of 24 passes at up to 3 N and 12 of 24 at up to 6 N. Both suites keep the first three steps fixed and include one unshoved case. I verified the saved policy hashes, the walking guide links, and the 250-frame replay.

The installed controller also reproduced the complete 24-case varied-start report byte for byte. A fresh render matched the frame count, timing, and final frame. Eight intermediate frames had small pixel differences. The verification command in the walking guide passed when run from the project root.

### 22:38 IST · Starting the next hour

This pass targets the change from a nominal four-step demo to recovery from varied starts. The previous checkpoint stayed the comparison for the full-sequence tests. I also started a separate fifth-step search by training the fourth landing to end with low momentum.

### 22:46 IST · The third-swing contact bottleneck

On a 12-start exploratory screen, the previous sequence passed the second step four times. A planner that tries candidate controls on a copy of the actual first landing passed the second step nine times. It still finished all four steps only in the nominal case. Several of the improved second landings had capture-point estimates within 13 mm of the support line. The next swing still lost the shoe-to-peg connection. That made matching the pose and maintaining contact a more useful training target than reducing momentum alone.

### 22:57 IST · Fifth step in training and a new contact controller

I added a coupled arm and leg correction based on the MuJoCo Jacobians of the shoe and peg, with optional feedback to keep the support tip near its anchor. This only changes motor targets. The 12-start screen with this controller passed 11 second steps and three third steps. A separate 24-start development set passed 18 second steps and five third steps. Both sets still had one four-step pass. The planner also now tries ending a step when the physical landing gate is met, and a measured trajectory provides another starting point for control search.

The fifth-step search initially stopped short at 71 mm. Giving the swing separate late forward-reach targets for the arm and hip yielded a 143 mm advance and 0.34 s of loaded contact in training. I froze that checkpoint to verify the full five-step chain from the initial mounted state.

### 23:11 IST · Five steps verified

The continuous five-step replay passed through 11.72 s. The fifth support tip drifted 19.5 mm, below the 20 mm strict limit. The frozen controller passed 19 of 24 tests with an 80 ms shove of up to 3 N during the final swing and 12 of 24 at up to 6 N. In the separate varied-start suite, nine runs finished the second step and one finished all five.

Measured joint and motor trajectories improved the 12-start planning screen to five third-step passes and two fourth-step passes. One four-step pass came from a perturbed start. I replayed that exact plan live. It passed the placement gate but carried substantial momentum at the final landing. The independent benchmark runs separately from that screen.

### 23:17 IST · Independent recovery benchmark

The previous sequence passed steps two, three, and four in 18, 1, and 1 of 30 starts. The selected planner passed those steps in 22, 13, and 3 of the same 30 starts. Two non-nominal starts completed step four. The planner ran 11,962 swing forecasts using the simulated grip and motor limits. None of its fourth placements passed the separate low-momentum gate. The nominal five-step sequence and the planner are separate checkpoints and solve different tests.

I also tried selecting controllers by similarity to recorded successful landing poses. That variant tied the trajectory planner on third steps in the small screen but lost the extra perturbed fourth-step pass there. It did not replace the selected planner.

### 23:31 IST · Six steps with a settled last landing

The sixth swing initially put the stilt on the floor while the moving shoe was behind and below its peg. I added pre-touchdown clearance, a correction limit, and a reach brake to keep the shoe and peg aligned. A shorter swing search found a relaxed pass, then a local search passed the strict 20 mm support-drift gate. That first six-step pass still carried considerable forward momentum.

A second tune with another 150 ms to settle finished the sixth step with 147 mm of forward travel, 18.5 mm of support drift, and 0.48 s of both tips and pegs loaded. The verified run ended at 14.12 s. Its estimated capture point ended 3.4 mm from the support line at 0.039 m/s horizontal center-of-mass speed.

The 24-case tests of this frozen six-step controller passed six final-swing shove cases and one varied-start case. Each set includes the nominal run. The 30-case planner rerun reproduced all per-case pass outcomes and all forecast counts. A 12-case screen with deliberately mismatched grip and force in the forecast produced four third-step passes and one fourth-step pass, which was nominal.

### 23:35 IST · Installed checks

The installed six-step program reproduced the 24-case shove report byte for byte. All recovery-guide links resolved and the 355-frame GIF decoded through its final frame. The original validation script again passed 18 of 24 cases. A seventh-step search from the balanced-six landing did not pass the placement gate.

### 23:36 IST · Final paired shove check

I trained the sixth swing on four small shoves and one nominal case. It passed all five training fixtures. On the original 24-case shove suite the new tune passed 16 cases, compared with six for the balanced tune. In a fresh 24-case paired suite it passed 12, compared with eight. The shove-trained tune finished its nominal landing at 0.44 m/s horizontal center-of-mass speed. I saved it separately and kept the low-momentum checkpoint in the replay.

The installed shove-trained controller reproduced its fresh paired test report byte for byte. The final project guide links resolve to the saved controller, test reports, and replays.

## 7 December 2026

### Seventh swing and handoff timing

The saved sixth landing left the tips 621 mm apart laterally and the torso pointed about 52° away from the original forward direction. The prior seventh swing lost its loaded support before completing the transfer. A heading-constrained sixth tune narrowed the stance to 465 mm and passed the nominal six-step test. It passed three of 24 cases in the same isolated shove suite, compared with six for the balanced tune. The successful seventh sequence keeps the original six-step lead-in.

I added an optional swing-tip path to the existing shoe-to-peg projection and trained early support-side hip, ankle, shoulder, and wrist adjustments. A long-window candidate found double contact after the swing but fell later. Two shorter-window searches found strict passes. The published checkpoint uses the 1.54 s window and advances the seventh tip 126 mm with 16.9 mm of support drift. Both tips and pegs were loaded for the last 0.56 s, and the final horizontal center-of-mass speed was 0.016 m/s.

The fresh replay ran continuously through 15.66 s. The checkpoint passed all 24 trials with the same six-step lead-in and seventh-swing shoves up to 3 N for 80 ms, including the nominal run. Only the nominal trial passed all seven steps in the 24-case varied-start suite. In a separate check, the same seventh-step controls passed at 1.65 s. The double contact was lost by 1.85 s and the rider fell when the window was extended to 2.75 s. The unchanged six-step controller reproduced its prior shove report byte for byte.

### Continuous handoffs and milestone archive

Simply freezing the seventh landing's motor targets allowed forward speed to grow until the rider fell. A feedback hold trained from that landing stayed upright for 3 s, with 16.9 mm of maximum tip drift and both tips and pegs loaded continuously for the final 2.08 s. Its first shove check passed five of 24 cases. A controller that could hold the separate 1.65 s seventh landing could not hold both seventh variants with one tune in that development set.

The first rolling planner used one library and the same search procedure at successive measured landings. From the five-step checkpoint it verified steps six and seven on the live trajectory, then exhausted its eighth-step search budget. It uses scratch physics forecasts and leaves the live state continuous. The eighth swing could reach 146 mm after a trained standing pause, but the moving shoe lost the peg at touchdown.

The milestone archive now links the original replays, controller checkpoints, and benchmark evidence from mounted balance through seven steps. It also contains nine full-resolution stills, a contact sheet, and a SHA-256 manifest verified against the installed files. The current trainers can save generation snapshots beside the active experiment checkpoint without overwriting earlier snapshots.

### Eight-step replay and checkpoint series

Two eighth-step experiments passed the strict placement gate. The direct variant uses the narrower seventh-cycle landing. It finishes at 17.39 s, advances the eighth tip 140 mm, and carries load on both tips and pegs for the final 0.61 s with 19.5 mm of support-tip drift. It passed 23 of 24 final-swing shove cases with a fixed lead-in. Only the nominal case passed all eight steps in the varied-start suite.

The second variant keeps the original seven steps, applies standing feedback for 2.20 s, then uses an added motion correction if the moving shoe misses its peg at touchdown. It preserves a distinct checkpoint lineage so the paused handoff and the direct transition can be compared later. The standalone hold improved from five to 11 passes on the paired 24-case shove suite after training on shoves.

The direct eighth-step search has preserved checkpoints from generations 1, 20, 40, 60, 80, and 96. The final swing advanced 139 mm in generation 1, but never achieved the required final loaded contact. Generation 20 passed with 0.42 s loaded. The final snapshot passed with 0.61 s loaded. Replay excerpts show the same starting prefix and just the tested eighth swing.

### Reusing actions and recovering from a stalled search

The rolling planner replayed its selected sixth and seventh swings on the live rider. In a matched pair of tests from the original seventh landing, the direct planner stopped without an eighth swing after 54 forecasts. Enabling a standing recovery pause let it complete the eighth swing. It selected a 2.20 s pause and then advanced the next tip 206 mm with 17.8 mm of support drift. The saved sequence reproduced that result independently.

The fixed left-right pair passed its first two additional steps on a live run from step six. Its third additional step failed, so this is one repeatable controller invocation and a first complete pair, with another full cycle still open. A separate eighth-swing controller trained on small shoves passed all 24 of the prior fixed-lead-in tests, compared with 23 for the unmodified eighth-swing checkpoint.

The installed repeat-pair and recovery-pause checks reproduced their saved reports byte for byte. Adapting timing and reach to the landing yielded two of six extra steps from step six and one of four from step seven. Searching for a ninth swing from the fixed pair's eighth landing produced 114 mm of travel with 14.8 mm of support drift, but no final loaded contact on both pegs. The generation snapshots, verification reports, and failed ninth-swing excerpt are available alongside the earlier milestones.

Searching for a shorter ninth swing from the same alternate eighth landing yielded 0.69 s of final loaded contact on both pegs with only 37 mm of advance. It still missed the walking gate. The milestone archive links a replay and checkpoint for both attempts.

### December 7, 2026 · Joint eighth- and ninth-step training

The unattended fixed-landing search stopped after 317 rounds and 1,585 archived generation snapshots. Its reach candidate advanced 117 mm with 0.10 s of final loaded contact. Its settling candidate advanced 75 mm with 0.79 s loaded. Neither passed the ninth-step gate.

The next experiment starts at the preceding seventh landing so both the eighth swing and the ninth swing can change. It evaluates the ninth swing from the actual eighth landing and verifies any accepted pair by replaying from the beginning. The new trainer runs in the background and saves paired checkpoints and optimizer state. The [joint-training notes](WALK_JOINT.md) document the change in direction, link the baseline clip, and explain how to compare later generations.

### December 7, 2026 · Distinct landings and visible balance

The joint search improved the ninth tip's advance to 79.6 mm and kept both pegs loaded for 0.90 s, while its preferred eighth landing barely changed. The next run retains multiple physically distinct eighth landings and trains the ninth swing from each. A per-step motion audit also found peak torso tilt of 25.1° in the fourth swing of the original replay. The [approach decisions](WALK_APPROACH.md) document the plateau, the balance criteria, the rejected pilot, and the first verified comparisons.
