# Walking experiment decisions

## Preserve several eighth landings

**December 7, 2026.** The fixed-landing search stopped after 317 rounds. Joint training then let both swings change, but by generation 707 its best eighth controller had shifted by less than 0.00002 in its parameters. The ninth swing advanced 79.6 mm with 0.90 s of final loaded contact. Its travel was still 20.4 mm short of the 100 mm gate. The last visible improvement was around generation 640. The run subsequently stopped after generation 707 when Windows denied an atomic state-file replacement. The writer now retries short file-sharing conflicts and still publishes checkpoints atomically.

The next search keeps a bank of demonstrably different eighth landings. A landing must pass the existing eighth-step gate. The bank then compares the measured fore-aft and lateral separation between the stilt tips and the rider's horizontal velocity. With those differences scaled by 30 mm, 25 mm, 0.09 m/s, and 0.07 m/s respectively, a new landing must be at least one unit away from every retained landing. Each retained landing gets its own turn training step nine, even if its first attempts score below the overall leader.

1. Keep the seventh-step lead-in and preserve the prior best eighth landing as a control.
2. Generate other eighth landings by testing earlier controllers and changing swing feedback, motion, and timing. Measure each landing in simulation before adding it.
3. Alternate among retained landings. Reset each trial to the real state of its eighth landing so the ninth swing starts with the correct contacts and momentum.
4. Archive the eighth checkpoint and measured state for each branch, plus paired snapshots of the best ninth attempts. Independently replay any passing ninth step from the beginning.

[Joint-run rationale and baseline](WALK_JOINT.md) · [Previous joint-training log](walking/joint-training/training.log) · [Live dashboard](http://127.0.0.1:45867/)

## Measure upright balance in the replay

The eight-step animation also shows visible body motion that the placement gate can pass. The new run samples torso tilt from vertical about every 25 ms. It records peak and root-mean-square tilt for both swings. Among distinct eighth landings it favors more upright candidates, and ninth-swing scoring rewards lower torso tilt across both swings. The original walking gate still applies. The earlier seven swings are held fixed in this experiment.

The audit of the original replay found 25.1° peak torso tilt on step four and 20.6° on step eight. See the [per-step balance audit](walking/recovery/eight-step-balance-audit.json). The first landing-bank pilot filled its new branches with eighth landings that met the placement gate but were moving too fast to be useful. Their exit speeds ranged from about 0.44 to 1.06 m/s. Those checkpoints remain in [the pilot run](walking/landing-bank/).

The revised bank caps new landings at 0.25 m/s horizontal speed, a 100 mm capture-point gap from the support line, and at most one degree more RMS torso tilt than the control. The distinctness test and separate training turns remain. [Live balanced bank](walking/landing-bank-balanced/).

## First balanced-bank results

The running bank retained six eighth landings and tested step nine from every one. All six passed the placement, separation, and terminal balance checks. A fresh replay reproduced the archived ninth-swing metrics. In an early branch both the takeoff setup and reach changed enough for the ninth tip to advance 122 mm, but both pegs failed to stay loaded at the end. The control branch kept 0.90 s of final loaded contact with 80 mm of advance.

Compare the [control eighth swing](walking/landing-bank-balanced/landing-bank-step-8-01.gif) with the [sixth retained landing](walking/landing-bank-balanced/landing-bank-step-8-06.gif) from the same seventh landing. RMS torso tilt fell from 17.36° to 16.31°. Peak tilt remained 20.56° in both clips. This is a small change on the eighth swing, and the larger lean on step four remains visible in the original run.

From the project root, `python rig/landing_bank.py` starts or resumes the balance-gated run. To stop after the current generation, create `rig/walking/landing-bank-balanced/stop.request`. The [dashboard](http://127.0.0.1:45867/) reports the latest generation, retained landings, and torso tilt for the leading pair.

## Restart with a standing-only curriculum

I compared the walking replay with reference photos and decided to rebuild the rider and restart training. The walking bank was paused, and the replacement model now learns stationary balance from zero. The [standing reset notes](STANDING_RESET.md) document the mass, pole and footrest geometry, grip posture, and first contact-load tests.
