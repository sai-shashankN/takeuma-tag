# Takeuma Tag balance training

## 6 December 2026

### 11:31 IST · Starting point

The existing stance checkpoint passed 14 of 16 paired 12-second trials. The existing step checkpoint passed the nominal five-second trial, but its left stilt slid 106 mm by the end. The goal for this session is to keep the support stilt within 20 mm of its original position while completing the same right-stilt placement.

A stricter five-second pass requires an upright rider, at least 100 mm of right-tip advance, no more than 20 mm of left-tip motion at any measured control tick, and load on both pole tips and both pegs for the final 0.25 seconds. A separate 120 mm drift check distinguishes staying up with a slide from a planted step. The original model, browser demo, and saved checkpoints provide the comparison baseline.

### 11:35 IST · Contact trace and first training runs

The nominal trace shows where the existing policy compensates. At 1.5 s the left tip was still at its starting position. By 1.8 s it had shifted backward about 103 mm while the right stilt was still unloading. Most of the excess drift happened during that brief transfer. Later, small velocity changes at handoff caused the rider to fall even after both tips were bearing load.

Started two CPU cross-entropy runs over bounded joint corrections. Both use the existing checkpoint as a starting controller. The runs vary their penalty for support drift and the range of initial velocity disturbances. The refinement keeps the model’s physical contacts and actuator limits. Separate trials will measure robustness to small initial velocity changes and altered friction.

### 11:45 IST · Separating recovery from a planted step

On a 42-case selection suite, the previous checkpoint passed 6 cases at the 120 mm drift limit. One residual policy raised that to 31 cases and reduced median maximum drift from 112 to 99 mm. It passed zero cases at the original 20 mm limit. The more strongly anchored search instead reduced median drift to 20 mm but fell in every case. These two results expose a tradeoff between limiting the early slide and saving the rider from the fall.

I reproduced the original checkpoint exactly with corrections set to zero. A check of PPO’s return calculation also confirmed that a fall ends the return while an episode cutoff can bootstrap the remaining value. The first direct PPO run collected 615,705 decisions. Its selected checkpoint passed 5 of 42 cases at 120 mm and zero at 20 mm, so the first cross-entropy refinement remained ahead.

Two further runs are testing a lower inherited correction gain and a PPO policy initialized from the low-drift cross-entropy teacher. I also started testing the handoff itself. Changing how the scripted step approaches the landing may reduce the correction the rider needs after touchdown.

### 11:55 IST · First planted landing

The profile search reproduced the original scripted motion and motor targets before changing any parameters. One early profile passed 27 of 42 selection cases at the 20 mm limit, compared with zero for the previous checkpoint. In the nominal case, the right tip lifted 35.5 mm, the left stilt supported the rider alone for 0.40 seconds, and the right tip finished 116 mm forward. The support tip moved 16.4 mm.

The stronger result came from adjusting the shift and swing before handoff. In the nominal trace, the horizontal distance between the projected capture point and the line between the tips fell to 4 mm at handoff. A PPO run initialized from a later profile reached 9 of 10 strict passes on its own selection trials. Those counts guide training and will be checked against an independent test suite.

The benchmark now checks peak support drift at every physics step, including the approach to the landing. It also records the applied shove impulse, peg loads, and a sampled estimate of absolute motor work. A direct check verified zero external forces in nominal trials and a 0.8 N·s impulse in the corresponding shove trial.

### 12:02 IST · Left-step transfer and a longer hold

Two candidates reached 31 of 42 strict passes in the five-second selection suite. The earlier checkpoint passed zero. The median distance from the projected capture point to the support line fell from 35.5 to 4.6 mm on the best landing profile. The prior controller's median peak peg load was 1,251 N in this suite. The best early profile was about 734 N. These are sampled values from the simulated rig.

The same selection cases exposed a longer-term failure. All three leading candidates fell by eight seconds. Their median times to fall were 6.37 to 6.46 seconds, up from 3.98 seconds for the earlier checkpoint. I started two longer-horizon runs. One adjusts the whole recovery and the other keeps the first 3.5 seconds intact while learning a later balance correction.

A separate mirrored test ran two independent MuJoCo rollouts from each of eight starts. Reflecting the state and joint commands transferred the right-step policy to the left side, with 8 of 8 passes in each direction over five seconds in these small-perturbation cases. The check tests each step from a mounted stance.

A PPO resume check also reproduced the uninterrupted checkpoint byte for byte after two updates. The PPO run started from a tuned landing completed 2,276,840 decisions. I retained its best selection checkpoint for comparison against the longer-horizon runs.

### 12:10 IST · An 8.5-second planted hold

The mid-run 8.5-second sweep reached 34 of 42 strict passes. The earlier controller passed zero. The whole-recovery refinement reached 15.5 mm median peak support drift and reached the full horizon in the median trial. A controller that starts changing targets only at 3.5 seconds passed 6 of 42 at this intermediate checkpoint, though it kept the earlier motion intact.

I exercised the same eight starts and 1.0 N·s shoves on dry ground and with 0.6 seconds at reduced grip. The frozen five-second snapshot passed 5 of 8 at each grip level, including at 40% of normal friction. This is a matched surprise-grip check on the flat floor.

I also tried chaining a left swing directly from the right landing. The first 81 parameter combinations produced zero complete second steps. The best trial advanced the second tip about 150 mm with 15 mm of support drift, but both feet stayed loaded for only 0.05 seconds at the end. A small follow-up search is tuning the second landing from that continuous physical state.

### 12:17 IST · Two steps in one simulation

The nominal chained motion passed. The right step advanced 107 mm. Without a state reset, the next left step advanced 182 mm while the right support tip moved 12.8 mm. Both tips and pegs carried load for the final 0.61 seconds of that check. The continuous replay passed 2 of 6 cases, including the nominal one. I started a multi-start search to improve that result.

The 8.5-second selection sweep passed every small-change, timed-shove, and alternate-timestep case. All eight failures were in the larger start and grip group. The largest longitudinal velocity changes were especially difficult. A separate search is widening that training range while keeping the 20 mm support criterion. The original comparison and the new holdout are kept separate.

### 12:25 IST · Frozen checkpoint and independent results

I froze the best checkpoint by strict pass count on the selection suite, then tested it on a separate set of 42 cases. It passed **34 of 42** at 8.5 seconds. The earlier controller passed zero. Median maximum support drift was **15.2 mm** with the refined controller, down from **119.4 mm**. At five to nine seconds, the dominant remaining failures came from larger initial velocity changes rather than the smaller post-landing shoves.

The frozen controller passed **31 of 64** wider stress cases and **16 of 16** mirrored checks in each direction. In the matched grip test, it passed **7 of 8** on dry ground and at both 65% and 40% of normal grip. The unexpected grip reduction lasted 0.6 seconds in those cases.

The multi-start two-step tune passed **4 of 8** continuous-motion tests. The first chain tune passed **2 of 8** on those same cases. The recorded nominal replay advances the right tip 107 mm, then the left tip 182 mm. The support tip moved 13.5 mm on the second step and both tips and pegs stayed loaded for the final 0.51 seconds.

The full-horizon PPO run finished 300 updates and 2,272,494 motor decisions. The exported CEM checkpoint led the final selection comparison. The PPO policy and optimizer state are saved as an alternative for continued training.

The optional 12-second check found 13 of 16 passes at the relaxed drift limit and one at the strict limit. The nominal 30-second diagnostic fell at 18.72 seconds. The selected checkpoint remains the 8.5-second policy. Every held-out trace was finite and the reported pass counts matched the objective gates.

### 12:30 IST · Handoff verification

The installed project re-ran all 42 independent planted-step cases and all eight continuous-step cases exactly. Both GIFs opened and their ending frames were inspected. The saved PPO optimizer state contains all 300 updates, and the other training runs completed.

The alternative PPO policy passed 36 of 42 of the same holdout cases with 17.1 mm median support drift. The CEM policy was frozen by the prior selection suite and remains the main replay. Both controllers are included.

On the wider stress suite, the PPO alternative passed 29 of 64 cases and the selected CEM policy passed 31 of 64. The two raw PPO reports are included alongside its checkpoint.
