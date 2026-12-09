# Standing reset and rebuilt rider

**December 7, 2026.** Walking training stopped at generation 1273 of the landing-bank run. Its eight verified steps and all checkpoint files remain in the walking archive. This model starts a new training run from zero controller corrections. The only starting pose is a hand-set mounted stance. The first task is to stay upright and still on two stilts.

## Design changes from the reference photos

- The human model weighs 66 kg before adding the poles. Mass is assigned across the torso, head, arms, and legs. The old rig was approximately 36 kg before poles.
- Each pole is approximately 1.8 m long. The footrests are about 47 cm above the floor in the starting pose and extend backward from the poles under the feet.
- The grip starts about 23 cm in front of the pelvis, with bent elbows. The poles are independent rigid bodies with compliant point grasps. The shoes press against the boards through contact. There is no joint attaching a shoe to a board and no actuator applying force directly to the torso or poles.

## First tests

The untrained pose showed about 95% of body weight through the two footrests at 0.25 s and fell at 2.32 s. In the [generation 64 replay](walking/standing-reset/standing-reset-replay.gif), the nominal case lasted three seconds, with 2.6° RMS torso tilt and 7.4 mm of tip drift. In the [generation 160 five-case check](walking/standing-reset/standing-reset-first-check.json), the nominal and two lateral starts passed. Both fore-aft starts fell. The latest controller therefore still needs to earn the three-second milestone across all five cases before advancing to six and ten seconds.

Footrest force is the summed world-vertical shoe contact force divided by the rider's body weight. It can temporarily exceed 100% because the hands also exert force on the poles and the rider can accelerate vertically. The force display measures contact load and does not assume a fixed foot-versus-hand split.

## Training cases changed at generation 861

Through generation 861 the trainer scored only the nominal start plus two small diagonal starts (±0.009, ±0.007 m/s). The five-case held-out check uses larger pure fore-aft (±0.016 m/s) and lateral (±0.014 m/s) starts. Since about generation 160 it passed nominal and lateral but fell on both fore-aft starts. The run stayed on the 3 s stage with no further held-out gain.

From generation 862 the trainer scores nominal plus four axis-aligned starts about 25% stronger than the held-out ones: ±0.02 m/s fore-aft and ±0.017 m/s lateral. The saved rank was reset on resume (`scoring: 2` in `state.json`) because ranks from the two case sets are not comparable. The held-out check now runs on every new incumbent that holds the nominal start, and its result is logged as `Held-out check: n/5`. The first check after resuming gave 3/5.

## Status after the LQR test (7 December, later)

The CEM run is paused at generation 1246. Its nominal "pass" turned out to be a slow forward fall that the 3 s window cut off. A full-state LQR controller ([standing_lqr.py](standing_lqr.py)) passes all three standing gates (5/5 held-out at 3, 6 and 10 s) and 24/24 harder unseen starts, after a velocity filter fixed a backward-push bounce. The [project journal](JOURNAL.md) has the diagnosis, every failed attempt, the selection, and the replays.

```sh
python rig/standing_lqr.py design --source rig/walking/standing-reset/standing-g001160.json --tilt 1500 --integral 100 --ignore-pole-velocity --velocity-filter 0.045
python rig/standing_lqr.py verify
python rig/standing_reset_replay.py out.gif --lqr rig/walking/standing-lqr/lqr-controller.json --seconds 10 --push 0.016 0
```

## Run and inspect

Use the project's MuJoCo Python environment from the Takeuma Tag root. On this laptop that is `C:\Python313\python.exe` with `PYTHONPATH=C:\Users\LENOVO\AppData\Local\Temp\takeumatag-runtime` (MuJoCo 3.17.0, NumPy 2.5.5). The packages live in a Temp folder, which Windows cleanup can delete.

```sh
python rig/standing_reset.py probe --seconds 3
python rig/standing_reset.py train
python rig/standing_reset.py verify --checkpoint rig/walking/standing-reset/standing-g000160.json
python rig/standing_reset_replay.py standing.gif --checkpoint rig/walking/standing-reset/standing-g000160.json
```

Training saves optimizer state and separate controller snapshots in `rig/walking/standing-reset/`. To pause after the current generation, create `stop.request` in that folder. Rerunning the trainer resumes this model's saved state. The [dashboard](http://127.0.0.1:45867/) now tracks standing duration, foot load, and torso tilt. The [walking experiment decisions](WALK_APPROACH.md) document the archived run.
