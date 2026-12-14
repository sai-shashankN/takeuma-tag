# Takeuma Tag

A MuJoCo rider on two hand-held Japanese takeuma (bamboo stilts), learning to stand, lift a pole, step, walk, steer,
and eventually play tag. The stilts have point tips and no ankle, so every step is a controlled fall onto a pole.

<p align="center"><img src="docs/media/00-current.gif" width="420" alt="Current learned gait"></p>

<p align="center"><b>Current walker:</b> learned on the GPU, walks upright, steers on command, shrugs off shoves.</p>

| Current walker | |
|---|---|
| Falls in 8 runs of 20 s, with random shoves | **0** |
| Turn command → actual turn (rad/s) | +0.30 → +0.30, −0.30 → −0.26, ±0.22 → +0.25 / −0.20 |
| Torso lean | +1° (slightly forward) |
| Stance width (stilt tips, sideways) | 30 cm |
| Gait | alternating steps on a clock, both stilts passing each other |

## From the first model to now

### Phase 1: standing still on two point-tipped poles

<table><tr>
<td><img src="docs/media/01-standing.gif" width="360"><br><sub>A searched (CEM) standing controller: the rider holds itself up on two 26 mm tips.</sub></td>
<td><img src="docs/media/02-push-recovery.gif" width="360"><br><sub>An LQR balance controller catching a backward push.</sub></td>
</tr></table>

### Phase 2: lifting one pole while balancing on the other

<table><tr>
<td><img src="docs/media/03-pole-lift.gif" width="360"><br><sub>RL (PPO, lift v6): lift one pole, hold, and replant it without falling.</sub></td>
</tr></table>

### Phase 3: the first steps

<table><tr>
<td><img src="docs/media/04-first-step.gif" width="360"><br><sub>RL forward step (v12): carry the lifted pole forward and replant it.</sub></td>
<td><img src="docs/media/05-three-steps.gif" width="360"><br><sub>Three continuous scripted steps on the first stilt model.</sub></td>
</tr></table>

### Phase 4: a new stilt model and a hand-built walker

<table><tr>
<td><img src="docs/media/06-new-stilt-model.gif" width="300"><br><sub>Stilt model v4: real footrest blocks, feet fixed to them, standing check passed.</sub></td>
<td><img src="docs/media/07-scripted-multistep.gif" width="300"><br><sub>First multi-step scripted walker: capture-point stepping.</sub></td>
<td><img src="docs/media/08-scripted-best.gif" width="300"><br><sub>Best scripted walker after GPU search over its settings.</sub></td>
</tr></table>

The scripted walker topped out at **5–7 steps**. Even with hindsight search per step, the swing stilt landed short and
the body ran away over it. The hand-built swing itself was the ceiling.

### Phase 5: a learned gait

<table><tr>
<td><img src="docs/media/09-first-learned-walk.gif" width="400"><br><sub>Clock-based PPO, trained from scratch with 4,096 riders simulated in parallel on the GPU (MuJoCo Warp).</sub></td>
<td>

| | Scripted walker | First learned walker |
|---|---|---|
| Steps before falling | 5–7 | **25+** (never falls in 10 s) |
| Upright for the whole run | never | **8 / 8** |

A clock gives each stilt a swing window and a stance window; rewards pay for keeping the stilt off the floor in
swing, not sliding in stance, tracking speed, and staying upright.

</td></tr></table>

### Phase 6: steering

<table><tr>
<td><img src="docs/media/steering-tracks.png" width="460"><br><sub>Top-down paths for 8 turn commands: left commands curve up, right commands curve down, straight goes straight.</sub></td>
<td>

Turning comes from **step length** (the outside stilt steps longer) plus **the shoulders and hips turning into the
turn**. The arms never twist the poles.

| Steering variant | Follows the turn command? |
|---|---|
| Step length only | no (the turn barely changes) |
| Step length, stronger reward | 15–20 % of the command |
| **+ shoulders and hips** | **within about 15 %**, both directions |

</td></tr></table>

### Phase 7: what went wrong, and the fix

Training against random shoves quietly taught a beginner's defensive posture: leaning back to brake, a splayed
stance, and a step-to gait where one stilt does the work and the other only catches up. The walker kept steering and
never fell, so only measuring the *look* caught it.

<table><tr>
<td><img src="docs/media/10-posture-side.gif" width="440"><br><sub>Side: shove-trained variant leans back 22°; the retrained one is upright.</sub></td>
<td><img src="docs/media/11-posture-front.gif" width="440"><br><sub>Front: a 71 cm splayed stance vs 30 cm.</sub></td>
</tr></table>

The first learned walker turned out to survive the same shoves untouched. So I went back to it and added steering with
three posture rules on from the start: don't lean back, keep the tips within 40 cm sideways, and make both stilts pass
each other.

| | Shove-trained variant | Retrained from the first walker |
|---|---|---|
| Torso lean | −22° | **+1°** |
| Stance width | 71 cm | **30 cm** |
| Step lead, left / right | 4 / 10 cm | **10 / 7 cm** |
| Falls (8 × 20 s, shoves) | 0 | **0** |
| Steering | yes | **yes** |

## Next

1. Hold a straight line without drifting, and vary step length with speed (short and long steps).
2. Stop, start, step backward and pivot.
3. A tag player on top that sends speed and turn commands to the walker, then fine-tune the walker on what tag demands.
4. Terrain: slopes, sand, mud.

## Where things are

- **Learned gait (current):** [`rig/walking/rl-clock/`](rig/walking/rl-clock/): GPU environment, PPO trainer, replay.
  Saved milestones with checkpoints, replays and scores: [`rig/walking/showcase/`](rig/walking/showcase/).
- **Model:** [`rig/takeuma_v4.2.xml`](rig/takeuma_v4.2.xml); earlier phases and models in [`rig/`](rig/).
- **README GIFs** are rendered from saved replays with [`rig/tools/render_gif.py`](rig/tools/render_gif.py) and
  [`rig/tools/shrink_gif.py`](rig/tools/shrink_gif.py).
- **Playable 2D prototype:** [`index.html`](index.html) (open in a browser), with its trainer [`train.mjs`](train.mjs).

## Setup

Python 3.13, MuJoCo 3.17.0, PyTorch, Gymnasium 1.4, Stable-Baselines3 2.9. On Linux:

```sh
bash rig/walking/rl-lift/linux-setup.sh
source .venv/bin/activate && source .venv/takeuma-env.sh
```

The learned gait additionally needs MuJoCo Warp 3.17, NVIDIA Warp and `rsl-rl-lib` 6.1.0 on a CUDA GPU.

## Not in the repository

Python runtimes, local snapshot pools, behaviour-cloning datasets, training logs, intermediate checkpoints,
large replays, and my working notes and log are kept locally or regenerated. [Ignore rules](.gitignore)
