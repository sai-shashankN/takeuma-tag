# Unattended walking training

The supervisor starts with the verified eight-step lead-in and rotates between three search settings for the next swing. Each setting starts from its last saved candidate. A candidate that passes training advances the lead-in only after a fresh full replay passes the nominal walking gates. The verification report describes the nominal run.

The run folder, `rig/walking/continuous-training`, holds `status.json`, `training.log`, the lead-in, each round's best controller, and generation snapshots. A snapshot records the best controller known at that generation. Completed rounds are kept, and restarting the supervisor uses the recorded progress. If interrupted mid-round, the trainer seeds the next time that setting runs from the last saved controller. The supervisor pauses when there is less than 1 GiB free.

## Start, check, and stop

From the project root, use the Python environment that runs `sequence_lab.py` with NumPy and MuJoCo installed. `run` continues until stopped by default.

```sh
python rig/continuous_train.py run
python rig/continuous_train.py status
python rig/continuous_train.py stop
```

`stop` lets the current round finish. Running `run` again in the same directory resumes training. For a bounded test, use `run --rounds 1`. To see the latest generation on Linux, run `tail -f rig/walking/continuous-training/training.log`. On Windows PowerShell, run `Get-Content rig/walking/continuous-training/training.log -Tail 20 -Wait`.

For a detached Linux run from the project root, use `nohup` with the Python from your MuJoCo environment.

```sh
nohup python -u rig/continuous_train.py run > takeumatag-supervisor.log 2>&1 < /dev/null &
```

Training requires the machine to stay awake. After a reboot, start the supervisor again. Copy the whole TakeumaTag directory to preserve the run and the replay dependencies.

## Make a clip from a checkpoint

Use the `prefix` value in `status.json` for the newest verified controller. To compare earlier search stages, choose two `-gNNNN.json` files from the same round. Replace `CHECKPOINT.json` and the step number as needed. `--show-attempt` labels failed training swings with their measured outcome.

```sh
python rig/sequence_replay.py rig/walking/continuous-training/CHECKPOINT.json swing.gif --from-step 9 --show-attempt
```

The [milestone archive](WALK_MILESTONES.md) has the earlier visual comparisons.
