# Takeuma Tag project handoff

> **Current status lives in [rig/JOURNAL.md](rig/JOURNAL.md)**, the dated log of progress, changes, checkpoints and failures since 7 December 2026. This plan is the original direction. The rig has since been rebuilt with a 66 kg rider and 1.8 m poles, and standing balance comes before the PPO walking baseline.

## Project direction

Takeuma Tag is an original game and a way to watch agents learn movement. The next version is a **3D MuJoCo simulation of a rider on two hand-held Japanese takeuma stilts**. The rider learns how to use joint motors, balance, and interact with the ground. Once we have one walker, we reuse its skills for both chaser and runner. The interesting question is what each role discovers under different goals and changed conditions.

I come from game development and like seeing the behavior evolve on screen. I want to keep replays and visual comparisons alongside the metrics, and keep the first 3D experiment small enough to explain why a policy succeeded or failed. I took inspiration from videos that visualize learning progress. The takeuma mechanics, benchmark, and game are original.

## Existing playable prototype

| File | Location |
| --- | --- |
| Browser game, physics, and embedded policies | [index.html](<C:/Users/LENOVO/Specializations/RAS/TakeumaTag/index.html>) |
| Headless trainer | [train.mjs](<C:/Users/LENOVO/Specializations/RAS/TakeumaTag/train.mjs>) |
| Saved checkpoints and evaluation | [training-results.json](<C:/Users/LENOVO/Specializations/RAS/TakeumaTag/training-results.json>) |

- The prototype is top-down with simplified movement and balance. Its controls include acceleration, braking, turning, and leaning. Higher speed makes stopping and turning harder. The learned policy drives those controls from simulator state. The 3D walker will output leg and arm motor commands and move through physical contact.
- The three arenas increase in difficulty from **Courtyard** to **Maze** to **Obstacles**. The Obstacles map already has low-grip areas and a moving gate. The 3D mud and sand ideas are new.
- The default game has **one chaser and three runners**. The player controls teal. The two bot teammates use copies of the saved solo runner policy. Chasers target the nearest untagged runner. If two runners touch, both fall, stop, and stay down for **two seconds**. The chaser must tag all three in **30 seconds**. The runners win if at least one is left. Tagged players can spectate. A one-runner mode and checkpoint playback remain available. The default chaser is scripted and a learned chaser is selectable.
- The existing trainer uses **cross-entropy method (CEM)** policy search with 70 weights per policy, 23 engineered inputs, and 15 decisions per simulated second. It ran **38,480 candidate practice episodes** headlessly. A timed rerun reproduced its saved results in **24.2 seconds**. That timing describes the small top-down simulator.
- The training order was **chaser against stationary runner → chaser against scripted moving runner → runner against the frozen learned chaser**. On the saved holdouts, stationary tags improved from **1/80 to 80/80**. The pursuit chaser tagged **80/80** scripted moving targets at **2.43 simulated seconds** on average. The learned solo runner survived **74/80** Courtyard rounds, **23/40** Maze rounds, and **14/40** Obstacles rounds. The latter two use the Courtyard weights. These results describe solo matchups. The three-runner update implemented gameplay and reused those weights.

## 3D body and physics

**Start with one rider, two short poles, and a flat floor.** Reuse a simple articulated humanoid body with controllable shoulders, elbows, hips, and knees. The hips need lateral motion to place a stilt sideways. A lightweight humanoid is a reasonable starting point. MuJoCo Playground's Unitree G1 is a reference if its geometry and controls suit the poles. Start with primitive colliders for the limbs, poles, peg footrests, and ground.

- **Hands hold poles. Feet rest on pegs.** Start with a fixed hand-to-pole grip using a MuJoCo weld or equivalent rigid attachment relative to the hand. Arm joints still move. A point-connect constraint would let the pole pivot about the grip and would model a different grip. Let feet lift off and return to the pegs through contact and friction. The feet can load the pegs while each hand controls its pole. Toe grip and torso bracing can be modeled later if useful.
- **Use plausible mass properties and forces.** Set sensible masses for the torso, limbs, and poles. Use simple physical geoms to infer body mass, center of mass, and inertia as a starting point. Inspect the whole rider-and-poles center of mass and floor contact points. Set joint ranges, damping, and motor force limits. The torso is free to move and fall. The policy acts through joints, with bounded joint targets or torques. Motive force comes from contact with the world.
- **Validate the model before running long training.** View gravity, settling, and a small shove. Check that each pole lifts with its hand and each foot can leave and find the peg. Try a deliberate weight transfer and step using the same joint controls the policy will have. Watch for foot or pole penetration, unexplained sliding or launching, and numerical instability. A CoM and contact overlay will help diagnose them. During a dynamic step, the CoM need not stay directly between the two tips.
- For the **first physical milestone**, one stilt supports the rider while the opposite hand lifts and moves its pole and that foot follows. The rider then establishes support on the other side. This is a feasible-motion check before asking RL to discover the movement.

## Walking, falling, and mounting

1. **Begin already mounted.** Spawn on the short poles with both feet on their pegs and both tips touching the floor. Use a plausible stance and small variation in the initial pose. A little initial forward momentum is a training aid we can try. Also practice starting from rest so the final walker can set off under its own power.
2. **Train a shared locomotion policy with PPO first.** Give it body and joint state, such as torso orientation or angular velocity, joint positions and velocities, and contact information. Command desired forward and lateral velocity and turning rate or heading. Reward it for tracking the command while staying upright. A zero-speed command gives it a reason to learn to brake. The curriculum can go from balancing and a few forward steps to starting, stopping, turning, sideways movement, and backing up. To elicit a real sidestep, ask it to move sideways while keeping its heading. The policy chooses the gait. Start with the movement objective and fall penalty, and add extra reward terms only if observed behavior warrants them. A constant forward-lean target could interfere with braking and reversing. Arm-leg synchronization can emerge from lifting and stepping with the actual pole and peg.
3. **End early on falls during walking practice.** Give a fall penalty when a clear fall occurs, such as torso contact with the floor or a sustained low or tipped pose. Reset promptly to an upright attempt. About **10 simulated seconds per walking episode** is a starting point. Save replays of near-falls to see whether the walker catches itself with a step, a shift of weight, or braking. Keep the movement reward meaningful so standing still cannot solve a nonzero command.
4. **Treat remounting as a separate learned skill.** For the game, start with the existing two-second downtime and an upright reset. A physically plausible recovery may involve dismounting and getting the feet back onto the pegs. First check that the body can do it with motor and contact limits. Train starting with one foot on a peg and one on the ground, then both feet on the ground and hands holding the poles. Reward the transition to stable stance or a first controlled step. Ground recovery from side or back and releasing or regrasping the poles are additional experiments. A variable hand grip or grip height can wait until there is a working fixed-grip baseline. Vary peg or grip height gradually if the design needs it.

An **episode** is one attempt from reset to the end condition. An **epoch** is a pass over a batch of training data. Treat an arbitrary walking rollout cutoff as a truncation. Treat a fall as a terminal outcome in walking practice. In tag, expiry is an actual game outcome. Include time remaining in the tag policy observations if training it to reason about the deadline.

## Tag curriculum and rules

- Once the walker follows movement commands, reuse it for both roles. Start with a shared, frozen low-level walker and train a chaser or runner to choose movement commands. That makes the first comparison about tactics using the same body and gait. Later, fine-tune copies separately to see whether the chaser develops faster closing and the runner develops sharper cuts, braking, or recovery steps.
- Train **one chaser vs. a stationary runner** first in the empty Courtyard, then a moving scripted runner. Freeze that learned chaser for initial runner training. A moving target and a stationary target let us see which parts of pursuit have been learned. Add self-play only after we have opponents suitable for repeatable evaluation.
- Keep **30 seconds** as the first game benchmark. Measure time to tag and how often runners survive across varied starting distances. Change the limit if actual matches are too short to show tactics or spend too long without meaningful pursuit. Keep the movement practice cutoff separate.
- Progress maps from **open Courtyard**, to **Maze**, to **Obstacles** with posts and, later, moving objects. Let the initial pair learn locally before adding more agents.
- Restore the **three-runner rules** once one-on-one play works. Teammate contact topples both runners and starts the established two-second downtime. Continuous overlap should not restart the timer. The chaser wins by tagging all three before expiry. Any remaining runner gives their team the win. Give runner policies teammate-relative observations when training them to avoid contact. Test hand, pole, and body contacts before deciding which should count as a gameplay tag or a teammate bump.

## Terrain patches

| Surface | Proposed feel and mechanism | What to measure |
| --- | --- | --- |
| Normal floor | Nominal grip and rolling or sliding behavior for the stilt tips. | Command tracking, stopping distance, falls. |
| Slippery | Lower tip-floor friction. The tips should slip during abrupt loading, braking, or turns. | Slip distance or time, braking distance, falls, time to regain control. |
| Sand | Draws speed out of movement. Start with increased effective resistance while a loaded tip is on it. Treat sinkage or deformable sand as a future option. | Entry and exit speed, effort, time to cross. |
| Mud | Both slow and slippery. Combine increased effective movement resistance with reduced grip, and tune each separately. | Speed loss, slippage, approximate recovery time, falls. |

Keep patches visible to players. For the first physics model, let terrain effects act through grounded stilt contacts. Tune grip and resistance independently so the test can distinguish moving slowly from sliding. Begin by crossing one patch on a flat course at a matched entry speed. Introduce unseen placements, surface transitions, and combinations in evaluation. Later vary slope, stilt mass or inertia, and footrest height in separate experiments. Decide explicitly whether the policy can see the surface or must infer it from motion. The surprise-slip experiment needs the latter.

## Experiments after the baseline

| Method | Specific question for Takeuma Tag |
| --- | --- |
| **PPO (Proximal Policy Optimization)** | Baseline for continuous walking and role-specific policies. Collect fresh rollouts in parallel, then update on that batch. |
| **Domain randomization** | Does varying grip and braking response during training improve transfer to unseen surfaces or dynamics? Compare nominal-only and randomized training with the same simulator-step budget. A later comparison can add gradually increasing variation. |
| **GRPO-style / GR2PO** | Does group-relative fine-tuning improve recovery or dodging? Clone the same starting walker near a patch, try several stochastic rollouts under the same conditions, and use their relative returns as a learning signal. Start from the same working checkpoint as the PPO comparison. An example group of eight was discussed. Equal-scoring rollouts have little relative signal, so use a task where successful and failed attempts can be distinguished. GR2PO is a recent continuous-control preprint, separate from the original language-model GRPO algorithm. |
| **RMA (Rapid Motor Adaptation)** | Can the runner detect an unexpected loss of grip from recent observations and change its gait during the same match? Compare a policy that sees only current state with one that uses a history or an adaptation module. The model can react during play while keeping its trained weights fixed. |
| **MAPPO (Multi-Agent PPO)** | Can three cooperating runners spread out or take complementary routes and avoid mutual falls? Compare with three independent copies of the solo policy against the same frozen chaser. |
| **PbRL (Preference-Based Reinforcement Learning)** | Show two replays and label which dodge or gait looks more controlled. A preference signal adds a way to judge style and balance. Matsubara's DAPPER work is directly relevant as a research reference. |

Run one comparison at a time. Use the same starts, terrain test cases, opponent checkpoints, and simulator-step budgets where applicable. Track a few seeds and report variability. Keep validation cases for checkpoint selection and a separate held-out set for final comparisons. For walking, log command tracking, distance, falls, slips, and recovery. For tag, report escape or tag rate, time to tag, falls, and teammate collisions. Pair numbers with side-by-side replays to show **what** changed and where the policy still fails. These tests measure transfer across simulated conditions.

## Checkpoints and watching progress

- Save resumable checkpoints during training, including policy and optimizer state plus normalization, step count, curriculum state, and random seeds as appropriate. Keep candidate and active checkpoint files versioned. A short, repeatable validation run can promote a candidate that improves the main metric without unacceptable regressions in falls, stopping, or sideways movement. Keep the previous active version for rollback.
- Load a promoted model **between rounds**. Pin the model version for a match or replay so we can reproduce it. This is separate from adapting mid-round using recent observations.
- Start with ordinary batched PPO and headless evaluation. A permanently running asynchronous actor-learner and rolling replay buffer are possible later if measured throughput warrants the added complexity. Old behavior-policy data fit off-policy methods such as SAC more naturally. If changing the body, observations, or controls, validate which checkpoint weights can transfer before resuming.

## Hardware and rough timing

On the accessible Windows laptop, the GPU reported by its driver was **GeForce RTX 4060 Laptop GPU, 8 GB VRAM**. The CPU reported **Intel Core i7-13620H**. Use standard MuJoCo to inspect and debug the body on Windows first. Benchmark the actual model headlessly before choosing CPU vectorization, MJX, or MuJoCo Warp. Current JAX documentation lists NVIDIA GPU support on native Linux and experimental support on WSL2. Dual boot is optional for the later training setup. Start measuring at a small batch size and scale using observed environment steps per second and memory. There is no measured 3D Takeuma throughput or convergence result yet.

Earlier planning estimates were **1–3 days** for rig and physical-step checks, **3–7 days** from start for first learned steps, **1–2 weeks** for reasonably repeatable movement, and **2–3 weeks total** for a basic 3D tag demo. Treat autonomous remounting as an additional **1–3 weeks of exploratory work**. These are rough elapsed project estimates. For compute scale only, 20 million environment steps take about 11 hours at 500 steps per second or 2.8 hours at 2,000 steps per second. Neither rate nor the step budget is a measured convergence result for this model.

**Start the next session by building** a single mounted rider with short hand-held poles and a flat floor in this project folder. Open it in a viewer, show CoM and floor contacts, and verify one clean weight transfer and step. Then establish the first PPO walking baseline and record untrained, early, and learned replays. The existing browser game remains a playable reference.

## References

- [MuJoCo modeling and mass properties](https://mujoco.readthedocs.io/en/stable/modeling.html)
- [MuJoCo hand-to-pole constraint options](https://mujoco.readthedocs.io/en/stable/XMLreference.html#equality)
- [Takeuma teaching guide on low footrests and coordinated hand-foot movement](https://www.sports.pref.yamanashi.jp/taikyo/wp-content/uploads/sites/2/2019/02/0c61e9584d6ff8d648f5ae8a25b96645.pdf#page=1)
- [MuJoCo Playground technical report and humanoid baselines](https://playground.mujoco.org/assets/playground_technical_report.pdf#page=6)
- [Gymnasium on termination and truncation](https://gymnasium.farama.org/main/tutorials/handling_time_limits/)
- [PPO](https://arxiv.org/abs/1707.06347) · [Original GRPO](https://arxiv.org/abs/2402.03300) · [GR2PO continuous-control preprint](https://arxiv.org/abs/2609.19850)
- [Domains as Objectives](https://journals.sagepub.com/doi/10.1177/02783649251358844) · [RMA](https://www.roboticsproceedings.org/rss17/p011.html) · [MAPPO](https://proceedings.neurips.cc/paper_files/paper/2022/hash/9c1535a02f0ce079433344e14d910597-Abstract.html) · [DAPPER](https://arxiv.org/abs/2505.06357)
- [JAX platform support](https://docs.jax.dev/en/latest/installation.html#supported-platforms)
