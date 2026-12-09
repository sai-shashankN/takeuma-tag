# Training steps eight and nine together

## Why the experiment changed

The fixed-landing trainer kept the first eight steps the same and searched only for the ninth swing. By round 314 it had saved more than 1,560 snapshots without passing step nine. A longer swing reached 117 mm but held both pegs loaded for just 0.10 s. A shorter swing held both pegs for 0.79 s but advanced only 75 mm. The walking gate requires at least 100 mm of advance and 0.25 s of final loaded contact, along with lift, single support, and a stable supporting stilt. Readiness for the following swing is recorded separately.

## What changed

1. Start one swing earlier, at the verified seventh landing from the fixed-landing run's lead-in. Seed both swings from that run so there is a measured baseline before changing the landing.
2. Change both swing controllers. Step nine starts from the actual end state of the candidate eighth swing, with the rider's momentum and contacts preserved. Proposals can adjust either swing individually or both together.
3. Keep step eight inside the original walking gate. Rank step-nine candidates by their pass status and how close they get to the travel, contact, and balance requirements. Widen the search periodically to explore other eighth landings.
4. Save paired early, intermediate, and best checkpoints. If both swings pass, replay the full sequence independently before recording a new verified milestone.

The original run and its checkpoints remain in [continuous-training](walking/continuous-training/). The new [joint-training folder](walking/joint-training/) contains `training.log`, `state.json`, and the paired checkpoints. A matching `-step-8.json` and `-step-9.json` share a generation label. The ninth checkpoint records which eighth checkpoint leads into it.

## First run on December 7, 2026

The fixed-landing trainer stopped after round 317 with 1,585 snapshots. The joint search uses its fixed eighth swing and the settling candidate from round 311 as seeds. The first joint checkpoint reproduces that baseline. Step eight advances 138 mm. Step nine advances 75 mm and finishes with 0.79 s of load on both pegs, below the walk gate's distance threshold. A fresh replay passed the first eight steps and reached the ninth attempt. The [baseline clip](walking/joint-training/joint-baseline.gif) shows the two swings in sequence. The [generation 1 pair](walking/joint-training/joint-g000001-step-9.json) and [generation 8 pair](walking/joint-training/joint-g000008-step-9.json) are saved. Both carried the same best controller at those checkpoints. Follow subsequent changes in the [joint training log](walking/joint-training/training.log).

## Replay the experiment

From the project root, with the MuJoCo Python environment active, use a saved ninth-step checkpoint and render from step eight. This includes the setup swing and makes it possible to compare two generations directly.

```sh
python rig/sequence_replay.py rig/walking/joint-training/CHECKPOINT-step-9.json joint-pair.gif --from-step 8 --show-attempt
```

Run `python rig/joint_gait.py` to start or resume the joint search. To stop after the active generation, create an empty file named `stop.request` in `rig/walking/joint-training/`. The next launch clears the stop request. The search ends after recording a verified nominal nine-step sequence.

## Live progress dashboard

Run `python rig/training_dashboard.py` from the project root and open <http://127.0.0.1:45867/>. It reads the trainer's saved state and log every five seconds. Python's standard library is sufficient, so the dashboard can run in a separate terminal from MuJoCo. It includes the verified-step count, ninth-swing measurements, and downloads for each archived pair.
