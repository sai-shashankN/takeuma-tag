# Takeuma Tag

An original game and a testbed for watching agents learn movement: a MuJoCo rider on two hand-held Japanese
takeuma (bamboo stilts), learning to balance, lift a pole, and eventually walk and play tag.

- **Playable 2D prototype:** [`index.html`](index.html) (open in a browser) with its headless CEM trainer
  [`train.mjs`](train.mjs) and saved results [`training-results.json`](training-results.json).
- **3D rig (MuJoCo 3.17):** [`rig/`](rig/) — model, balance controllers, walking experiments. Start with
  [`rig/README.md`](rig/README.md).
- **Progress log:** [`rig/JOURNAL.md`](rig/JOURNAL.md) is the dated record of every change, result and decision.
- **Original direction:** [`plan.md`](plan.md).

## Current status

On 2026-12-09, the project switched to a forward step: lift one pole, carry it forward with the shoe seated, and replant it.
Arm B reached 103/120 in-place lift successes with zero falls. v12 is training from that checkpoint on a 0–60 mm
step-distance curriculum. [Forward-step code](rig/walking/step-v3.3/) · [Arm B evaluation](rig/walking/rl-lift/ppo-v10d-B-cont2/best-eval.json)

## Setup

Python 3.13, MuJoCo 3.17.0, PyTorch, Gymnasium 1.4, Stable-Baselines3 2.9. On Linux:

```sh
bash rig/walking/rl-lift/linux-setup.sh
source .venv/bin/activate && source .venv/takeuma-env.sh
```

Details, including what is not in the repository and how to regenerate it, are in
[`rig/walking/rl-lift/linux-setup.md`](rig/walking/rl-lift/linux-setup.md).

## Not in the repository

Python runtimes, local snapshot pools, behaviour-cloning datasets, training logs, intermediate checkpoints and
large replays are kept locally or regenerated. [Ignore rules](.gitignore)
