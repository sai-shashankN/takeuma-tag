# Linux move — Takeuma Tag RL pipeline

## 1. Copy
Copy the whole project folder (`TakeumaTag/`) **except**:
- `.runtime/` (Windows wheels — rebuilt by `linux-setup.sh`)
- `rig/walking/rl-lift/snapshot-pool-v8h.pkl` (320 MB pickled MjData, machine/version specific — rebuild)
- `__pycache__/`, `*.bak` optional

Must arrive intact (spot-check these):
- Model: `rig/takeuma_standing.xml` (+ other `rig/*.xml`, meshes/assets they reference), mount/controller code in `rig/`
- Orbit/gains: `rig/walking/noclip-v3/sway-v3.3/` (orbit-0.npz, pose-table.npz, gain-footed-*.npy, f08-*/p15/pull-* npz+json)
- Lift: `rig/walking/rl-lift/*.py`, `lift-bias-v8-raw.json`, `v8g-gate.json`, `v8g-diagnostic.json`
- Checkpoints: `ppo-v6-2m/ppo-1000000.zip` (teacher, best 66/120), `v8g-exact.zip`, `ppo-v8g-500k/`, `ppo-v8h-250k/`,
  `bc-v8-dagger2.zip`, `dagger-v8f/`, `ppo-v8e-1m/best.zip`
- Records: `rig/JOURNAL.md`, `rig/walking/rl-lift/JOURNAL.md`

## 2. Install
```bash
bash rig/walking/rl-lift/linux-setup.sh
source .venv/bin/activate && source .venv/takeuma-env.sh
```

## 3. Machine settings for long runs
- Plugged in; performance governor: `sudo cpupower frequency-set -g performance` (or `powerprofilesctl set performance`)
- Watch temperatures (`sensors`, `nvidia-smi`); laptops throttle under hours of full load.
- Workers: start at 28 of 32 threads (`--workers $LIFT_WORKERS`). The scripts use `start_method="spawn"`, which works on
  Linux; `fork` would start faster but is optional.

## 4. Reproduce the CPU baseline first (parity check)
```bash
lift=rig/walking/rl-lift
python $lift/smoke.py check --version v8 --pull-tau-ms 0 --bias-profile $lift/lift-bias-v8-raw.json --out $lift/linux-check
python $lift/v8g.py gate --teacher $lift/ppo-v6-2m/ppo-1000000.zip --bias-profile $lift/lift-bias-v8-raw.json \
  --diagnostic $lift/v8g-diagnostic.json --checkpoint $lift/v8g-exact-linux.zip --workers $LIFT_WORKERS --out $lift/v8g-gate-linux.json
```
Expect v6 = 66/2 at σ 0 and 53/3 at σ 0.05 (Windows numbers). Small differences across OS/CPU are possible
(floating-point); large ones mean something didn't copy.

## 5. Rebuild the snapshot pool, then continue
```bash
python $lift/lift_v8h.py pool --policy $lift/v8g-exact.zip --bias-profile $lift/lift-bias-v8-raw.json --out $lift/snapshot-pool-v8h.pkl
python $lift/lift_v8h.py check --pool $lift/snapshot-pool-v8h.pkl --bias-profile $lift/lift-bias-v8-raw.json
```
Then measure throughput (steps/s in the training log) at 12 vs 28 workers before the big comparisons
(PPO vs GR2PO vs `--adv-mix` blend), and only after that start the MuJoCo Warp port.

## GPU port: outside review adopted 2026-12-09
- Backend: MuJoCo Warp (mujoco-warp, matching the MuJoCo version), not MJX-JAX. That keeps PyTorch and avoids copying data between JAX and Torch every step. MJX-JAX only makes sense if the whole PPO loop moves to JAX (Brax/PureJaxRL).
- Gate before any warm start: replay recorded actions open-loop for 100+ ticks, C MuJoCo vs Warp, on fixed seeds. Compare pole-tip slip, shoe/cap forces and torso pitch. If they diverge, distill or retrain; do not chase phantom RL regressions.
- Contacts: whitelist explicit <pair>s (tips-floor, shoe-peg/pole, needed self-contacts) and use primitive geoms only. Shoe-on-peg is our most sensitive contact (the 20-40 N band and the 1-tick dip rule), so test it first at dt = 12 ms ticks.
- Solver: NEWTON with low iterations/ls_iterations; size nconmax/njmax with mjwarp-testspeed.
- Logic: the phase machine, rewards, resets, curriculum distance per env and periodic LQR must become batched array ops (masks, not Python ifs). This is the bulk of the work and requires rewriting that logic.
- Priority: this is a speed upgrade, not a fix. First take the 16-core CPU run (~28 workers) and only port if the wall-clock time is the blocker.

## Model/solver changes for the GPU move (agreed 2026-12-09, apply on Linux; each still shown before building)
- Solver iterations: currently up to 60 per physics step; GPU setups use 4-10. Probably the biggest single gain.
- Timestep: six 2 ms physics steps per 12 ms control tick. Try 4 ms, but test the touchy foot-on-peg contact first.
- Collision shapes: replace the 5 ellipsoids with capsules or spheres (GPU collision handles ellipsoids poorly).
- Grip: rebuild the grip.py passive callback (twist/tilt springs) as joints or tendons.
