# Takeuma Tag

A MuJoCo rider on two hand-held Japanese takeuma (bamboo stilts), learning to stand, lift a pole, step, walk, steer,
and eventually play tag. The stilts have point tips and no ankle, so every step is a controlled fall onto a pole.

Started June 2026; this repository was published in December 2026.

<table><tr>
<td><img src="docs/media/13-chase.gif" width="400" alt="Chasing a fleeing target"></td>
<td><img src="docs/media/14-chase-topdown.gif" width="400" alt="The same chase from above"></td>
</tr></table>

<p align="center"><b>Where it is now:</b> a learned walker that a second network steers, chasing a target that runs away.
Above: the rider (green) catches a fleeing runner (red, 0.33 m/s).</p>

| Current walker | |
|---|---|
| Falls in 10 runs of 20 s, with random shoves | **0** |
| Moves | forward up to 1.45 m/s (its own limit), stop, step backward, pivot on the spot, turn while walking |
| Turn command → actual turn (rad/s) | pivot ±0.6 → +0.51 / −0.55, walking ±0.5 → +0.54 / −0.57 |
| Torso lean | about upright (−1°) |
| Stance width (stilt tips, sideways) | 30 cm |
| Gait | alternating steps at a rate it picks itself (0.52 s per cycle at top speed), both stilts passing each other |

| Chasing (full physics, with shoves, 32 × 32 m walled arena) | |
|---|---|
| Walk to a fixed goal anywhere, even behind | **63 / 64** reached |
| Catch a moving target (still, straight, wandering or fleeing) | **222 / 240** caught, 3 falls |

## From the first model to now

### Phase 1: standing still on two point-tipped poles

<table><tr>
<td><img src="docs/media/01-standing.gif" width="360"><br><sub>A searched (CEM) standing controller: the rider holds itself up on two 26 mm tips.</sub></td>
<td><img src="docs/media/02-push-recovery.gif" width="360"><br><sub>An LQR balance controller catching a backward push.</sub></td>
</tr></table>

**Setbacks.** The first standing search sat at its 3 s stage for hundreds of generations, and its one "pass" turned
out to be a timing artefact: the rider was already falling forward and the clock ran out first. With both tips side by
side there is no base of support front to back, so standing is balancing an upright pendulum on a line. An LQR test
first had to prove that standing still was possible at all, before a controller could be built around it.

### Phase 2: lifting one pole while balancing on the other

<table><tr>
<td><img src="docs/media/03-pole-lift.gif" width="360"><br><sub>RL (PPO, lift v6): lift one pole, hold, and replant it without falling.</sub></td>
</tr></table>

**Setbacks.** Lift v6 was the peak of a long line. v5 regressed, v7 plateaued, v8 fell in all 120 tests at first,
behaviour cloning collapsed under PPO, and the best it reached after that stalled at about 30 %. Holding the lifted
pole still hit a ceiling of about a quarter of a second, whatever the training. That's when I dropped the in-place hold
and went for a forward step instead: real riders never hold a pole in the air anyway.

### Phase 3: the first steps

<table><tr>
<td><img src="docs/media/04-first-step.gif" width="360"><br><sub>RL forward step (v12): carry the lifted pole forward and replant it.</sub></td>
<td><img src="docs/media/05-three-steps.gif" width="360"><br><sub>Three continuous scripted steps on the first stilt model.</sub></td>
</tr></table>

**Setbacks.** The step learned to replant the pole where it lifted it (0 mm forward), then fell in every test at
5 mm, then fell off a second cliff between 1 and 2 mm. Both cliffs were jumps in the reference motion it was
following, not limits of the rider. And a first search over forward steps got 0 of 36.

### Phase 4: a new stilt model and a hand-built walker

<table><tr>
<td><img src="docs/media/06-new-stilt-model.gif" width="300"><br><sub>Stilt model v4: real footrest blocks, feet fixed to them, standing check passed.</sub></td>
<td><img src="docs/media/07-scripted-multistep.gif" width="300"><br><sub>First multi-step scripted walker: capture-point stepping.</sub></td>
<td><img src="docs/media/08-scripted-best.gif" width="300"><br><sub>Best scripted walker after GPU search over its settings.</sub></td>
</tr></table>

**Watching real riders.** I don't ride takeuma; I studied videos of riders from several angles and turned what I
saw into rules for the rider. Two of those, drawn over the model (red is what a real rider does, yellow/green what
the model did):

<table><tr>
<td><img src="docs/figures/end-of-step-pose.png" width="300"><br><sub>End of a step: lean the whole body forward first, so gravity carries it over the new pole, then step. Stepping before the lean moves you forward tips you backward.</sub></td>
<td><img src="docs/figures/trailing-pole-arc.png" width="300"><br><sub>The second step starts from behind the body, not from standing: the trailing pole needs a higher, longer arc to come through.</sub></td>
</tr></table>

Others from the same videos: the hand on the pole is the pivot and the foot drives the swing, riders steer by step
length rather than twisting the poles, and the feet never leave the footrests, so the model's feet are fixed to them
(like a cyclist's feet on the pedals).

**Setbacks.** The feet slid off the footrests under load, which real feet don't do, so the feet are now fixed to the
footrests. The scripted swing then went through about thirty rounds of fixes: the second pole hitting the floor
early, landing short, catching before the drop, rolling too far forward. Most rounds gained nothing, and a GPU search
over its settings mostly found longer and longer third steps that nothing could recover from.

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

**Setbacks.** The first steering version simply ignored the turn command. Making the step-length reward stronger only
got 15–20 % of the command. The real block was the gait itself: one stilt led and the other only caught up to it, so
there was no step length left to change on one side.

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

### Phase 8: moving freely

The walker learned the rest of what a tag player needs: hold a straight line, stop, step backward, pivot on the spot,
and turn at any heading, not only the one it started with.

| | Phase 7 walker | Now |
|---|---|---|
| Holding a straight line | drifted off | within 5° in most runs |
| Stop / step backward / pivot | no | **yes** (backward is a short shuffle) |
| Fastest turn, left / right (rad/s) | 0.30 / 0.26 | **0.54 / 0.57** |
| Turning after a pivot | swung back to its start heading | **holds any heading** |

Two hidden bugs held turning back: its turn practice never got harder because it was graded wrongly once commands
changed mid-run, and the right hip had half the turning range of the left, a leftover from an old fix.

### Phase 9: going places (tag, stages 1 and 2)

A second, small network now drives the walker: once per gait cycle it reads where the goal is and sends a speed and a
turn. It trains on a fast stand-in fitted to how the real walker responds, then gets tested on the full physics.

<table><tr>
<td><img src="docs/media/12-turn-around.gif" width="340"><br><sub>Goal behind the rider: it now pivots and goes, instead of looping round.</sub></td>
<td><img src="docs/media/goal-paths.png" width="340"><br><sub>16 trips to goals in every direction (circles); every one reached.</sub></td>
</tr></table>

| Walk to a goal | First navigator | Now |
|---|---|---|
| Reached (16 trips) | 16 / 16 | **16 / 16** |
| Average time | 8.0 s | **5.8 s** |
| Path vs straight line | +25 % | **+10 %** |
| Goal behind the rider | 13.6 s | **5.6 s** |

Falls came from the commands, not the walker: braking hard from full speed, or flipping the turn left-right. Riders
don't do that either, so the navigator now slows down before sharp turns and can't brake or reverse a turn all at once.

Then the goal started moving: a runner that stands still, walks straight, wanders, or flees (always slower than the
rider, and turning no faster than a stilt rider can).

| Target | Caught (64 chases) |
|---|---|
| Still | 15 / 16 |
| Walking straight | 15 / 16 |
| Wandering | 14 / 16 |
| Fleeing | 12 / 16 |
| **Total** | **56 / 64** |

What's left: 4 falls, and fleers that hug the walls of a small 8 × 8 m floor. A walker variant trained on fast-changing commands did not reduce them, so the fix belongs in the
chase itself.

### Phase 10: a walled arena, learning from real falls, and a runner

<p align="center"><img src="docs/media/15-walled-arena.png" width="480" alt="The 32 x 32 m walled arena"><br>
<sub>The arena: 32 × 32 m with solid walls. Riders bump into them instead of falling off an edge, and being near a wall costs nothing.</sub></p>

**Why the chaser still fell.** Every fall came from one of two command patterns: near top speed with a turn, or
launching from standing (or backing up) to full speed in one cycle. The root cause was the stand-in: it never falls, so a
navigator trained on it only ever learns that faster is better.

**Two fixes.** First, firm limits between the navigator and the walker: no faster than the walker was tested at
(0.6 m/s), speed changes of at most 0.2 m/s per cycle, and less turning the faster it goes. Second, the chaser was
fine-tuned on the real walker: 4,096 riders at once on the GPU, where a fall ends the game with a penalty. Its training fall
rate went from 5.2 % to 1.8 % without it slowing down.

| 240 chases, full physics, new arena | Caught | Falls | Timed out | Catch time | Path vs straight line |
|---|---|---|---|---|---|
| Stand-in chaser + limits | 219 | 3 | 18 | 9.8 s | +27 % |
| **Fine-tuned on real falls** | **222** | 3 | **15** | **9.2 s** | **+16 %** |

The limits did most of the work on falls (about 1 in 80 for both); learning from real falls made the chase cleaner and
quicker. Still, straight and wandering targets are caught 178 times out of 180; fleers are the weak spot.

**A runner.** Before two riders play each other, the runner needs some skill too, or the chaser just learns to beat a
beginner. So a runner learns to escape a scripted chaser held to a rider's own rules (top speed 0.2–0.6 m/s, it must slow
down for sharp turns). The chaser can be as fast as the runner, so escaping means dodging, not outrunning.

The first runner learned on the stand-in to sprint flat out the whole game. On the real walker it fell in about half its
games, because the walker can't hold top speed for 30 s. A small cost for holding speed above 0.45 m/s fixed the habit:

| Runner | Time above 0.5 m/s | Real walker: escaped / fell / caught |
|---|---|---|
| Sprinter | 93 % | 47 % / 47 % / 7 % |
| Cruise at 0.45, sprint to dodge | 26 % | 57 % / 32 % / 12 % |
| **... and walking into a wall counts as a fall** | | **78 % / 4 % / 18 %** |

The cruiser still fell in a third of its games, and replaying them showed why: 160 of 164 falls happened within half a
metre of a wall. On the stand-in a wall just stops the rider, so hugging walls looked like a free escape; on the real
walker, walking into one knocks the rider over. Once the stand-in counted that as a fall too, the runner learned to
really dodge.

**PPO vs GR2PO.** Everything here trains with PPO, which uses a second small network (a critic) to judge each action.
GR2PO, a recent critic-free method for robot control, instead compares each game's actual result with all the other
games played at the same time. Same training budget, same runner task, on the stand-in:

| | Escaped vs a chaser at 0.2 / 0.3 / 0.4 / 0.5 m/s | Time above 0.5 m/s |
|---|---|---|
| PPO | 93 / 80 / 58 / 26 % | **26 %** |
| GR2PO | 92 / 80 / 59 / 30 % | 47 % |

A tie on escaping, and GR2PO trains about twice as fast, but it sprints almost twice as much, which is exactly what
makes the real walker fall. It also needs whole games per training round, which on the full physics is about 5× more per
round. Its own paper has it slightly behind PPO on all three robots it tested. PPO stays.

### Phase 11: two riders, and a runner that unlearned

<p align="center"><img src="docs/media/16-two-riders.gif" width="400" alt="Two riders: chaser and runner"><br>
<sub>Two learned riders on the full physics: the chaser (blue / green) catches the runner (red / yellow).</sub></p>

Now both sides are riders. Each navigator steers its own real walker and sees where the other rider really is; both
learn at the same time, and part of the games are played against older versions of the other side so neither forgets
how to beat a style it already beat. A first round on the stand-in didn't carry over (the new chaser fell more and won
less on the real walkers), so the game moved to the full physics: 2 × 2,048 riders at once.

| Same 256 games each | Chaser wins | Runner wins |
|---|---|---|
| Starting chaser vs starting runner | 99 | 157 |
| Trained chaser vs starting runner | 115 | 141 |

The chaser got better, and mostly more efficient: it walks slower but closes the gap twice as fast per metre walked
(0.18 → 0.37 m), takes a much more direct path, and when it doesn't head straight at the runner it angles toward where
the runner is going more often than before.

**Setback: the runner unlearned.** At first it improved (170 wins against the starting chaser), then it got steadily
worse: slower, turning a third more, and losing speed with every turn in an open arena.

| Runner vs the *starting* chaser | Wins out of 256 |
|---|---|
| Starting runner | 157 |
| After a little self-play | **170** |
| After a lot more | 123 |

It wasn't trading an old strategy for a better one: against the trained chaser, the starting runner (which never saw
it) wins 141 games and the trained runner only 98. The chaser gets feedback on every step it closes in, while the runner
mostly learns from "escaped or not" at the end, so the chaser pulls ahead and the runner drifts. The run was stopped
early; the best runner and the trained chaser are kept.

### Phase 12: its own rhythm, and its own top speed

<p align="center"><img src="docs/media/17-top-speed.gif" width="340" alt="The walker at its top speed"></p>

The walker used to step on a fixed clock, so the only way to go faster was longer steps, and long steps tip the rider
back. Real riders mostly step faster. So the walker now sets its own stepping rate, and nobody sets its top speed.
The fastest command only goes up while, at that speed, it still tracks the command, doesn't fall more, and still
turns; and while stopping, walking backward and turning in general don't get worse. If falls or error double, it
drops back. It trained in a 64 × 64 m walled arena so fast runs had room.

| Top speed it allowed itself | rounds of training |
|---|---|
| 0.7 → 0.8 m/s | first stretch, small floor |
| 0.8 → 1.1 m/s | 32 × 32 m arena |
| 1.1 → 1.45 m/s | 64 × 64 m arena, no ceiling |
| stays at **1.45 m/s** | for the last ~6,400 rounds: it can't track faster commands closely enough |

| At the end | |
|---|---|
| Command 1.45 m/s, straight / turning | 1.37 / 1.39 m/s, no falls |
| Command 0.4 m/s, straight / turning | 0.43 / 0.43 m/s |
| Stop, step backward, pivot both ways | clean, no falls |
| Step cycle | 0.52 s at top speed, about 0.6 s at walking pace (was a fixed 0.8 s) |
| Falls in training | about 3 % of runs (wider speed range than before) |

**Setback:** for a while the top speed wouldn't move at all. The check compared tracking at top speed with a fixed
number the walker never met even at ordinary speeds, and the "turning at top speed" test only counted turns gentler
than any the walker actually made, so it had no samples. Both now compare the walker with itself. Then the small floor
ended most fast runs early, so training moved to the walled arenas, where a run ends 2 m before a wall.

This is where the prototype ends: a walker with its own step rhythm and a top speed it found itself.

### Phase 13: braking points

<p align="center"><img src="docs/media/18-braking-chase.gif" width="340" alt="The braking chaser catching a runner"></p>

The chaser used to be held back by hand-set limits: a top speed, a cap on speeding up, and less turning at speed. They
kept it upright but made it drive the same way into every corner. The limits now fade out early in training, and a
fall costs more the faster and sharper it was turning, so the chaser has to learn for itself when to slow down. Before
choosing the fall cost, I measured the walker's own fall risk on open floor: going fast in a straight line is nearly
free, turning hard at 0.9 to 1.15 m/s is about four times riskier than slow walking, and right turns are riskier than
left ones.

| Chaser | Caught | Falls | Wall crashes | Straight speed |
|---|---|---|---|---|
| Old hand limits | 64 % | 8.0 % | 77 | 1.31 m/s |
| Limits removed, started from the old chaser (8 variants) | 70 to 72 % | 3.5 to 5.5 % | 9 to 18 | 1.44 m/s |
| Limits removed, trained from scratch (6 runs) | 70 to 75 % | 2.6 to 4.1 % | 4 to 9 | 1.28 to 1.36 m/s |

Only the chasers trained from scratch learned braking points: they slow down one decision *before* a sharp turn and
ease off step by step as turns get sharper (about 1.15 m/s almost straight down to 0.74 m/s in the sharpest turns).
The ones started from the old chaser kept its habit of running nearly flat out until the turn and braking during it.
Every from-scratch run did this, so it isn't a lucky seed.

**Setback:** about one chase in four still ended with no catch. Nearly all of those were the chaser getting within a
metre of a fleeing runner and then circling it: both turned at the same top rate, so the faster chaser always ran the
wider circle. On top of that, a catch only counted at 0.3 m and only at the end of each 0.8 s decision, so the chaser
could run straight through the catch zone without it counting. A catch now counts at 0.5 m at any moment, which cuts
those timeouts from 22 % to 10 % with the same chaser:

| Catch rule (same chaser, same 1,024 test chases) | Caught | Timeouts | Time to catch |
|---|---|---|---|
| 0.3 m, checked every 0.8 s (old) | 74.9 % | 225 | 8.6 s |
| 0.3 m, checked continuously | 81.4 % | 169 | 8.5 s |
| 0.5 m, checked every 0.8 s | 86.5 % | 123 | 8.2 s |
| 0.5 m, checked continuously (new) | 89.2 % | 102 | 8.0 s |

The chaser can now also see how the runner has been turning, so it can learn to cut inside instead of circling.

**Longer training.** Same 1,024 test chases, 0.5 m rule:

| Round | Caught | Falls | Timeouts | Time to catch | Brakes before sharp turns | Straight speed |
|---|---|---|---|---|---|---|
| start | 89.2 % | 0.9 % | 102 | 8.0 s | 54 % | 1.29 m/s |
| 1,000 | 92.4 % | 0.4 % | 74 | 8.1 s | 66 % | 1.40 m/s |
| 2,000 | 93.3 % | 0.3 % | 66 | 8.0 s | 73 % | 1.39 m/s |

It now runs nearly flat out on straights and brakes earlier into turns: the racing line.

**Setback:** the gain did not come from seeing the runner turn. With those inputs switched off at test time the
chaser scores almost the same (91.5 % vs 93.3 %), and under a strict 0.3 m rule it only improves from 81 % to about
85 %. The circling is still there: when both turn as hard as they can at full speed, the chaser runs about 0.42 m
outside the runner, which the 0.5 m rule sometimes counts as a catch.

<p align="center"><img src="docs/media/19-circling.gif" width="260" alt="The chaser circling a fleeing runner"></p>

So I trained it with a 0.4 m catch, which circling can never reach, to push it to slow down and cut inside. Over
1,161 rounds nothing moved (0.4 m: 89.1 % to 88.8 % caught; 0.3 m: 85.2 % to 85.4 %). The circling is geometry: a
fleeing runner turns as sharply at 1.2 m/s as the chaser can at any speed, so the faster chaser can't get inside. I
kept the 0.5 m chaser and left the runner as it is. It already has the harder job, watching the chaser and the
surroundings at once, and I didn't want to weaken it to make the chaser look better.

### Phase 14: the runner finds the hole

<p align="center"><img src="docs/media/20-runner-circling.gif" width="300" alt="The runner circling the chaser"></p>

Now the runner trains against the braking chaser, on the full physics. To keep it from beating one fixed opponent by a
trick, it plays a pool of three chaser snapshots that pick slightly random moves, and it's tested on a snapshot it
never trained against and on a plain scripted chaser that always heads straight for it. A fall always costs more than
being caught, so falling on purpose never pays.

| Runner (1,024 test chases each) | Escaped | Caught | Runner fell |
|---|---|---|---|
| Against the braking chaser | **99 %** | 0.5 % | 0.1 % |
| Against a chaser it never trained with | 99 % | – | – |
| Against a scripted straight-at-you chaser | 87 % | 4.7 % | (that chaser fell 7.8 %) |

All three first training seeds got to 90 % or better within 200 rounds. **How:** it circles. 85 % of the time it's
turning as hard as it can at about 1.3 m/s, well away from the walls, exactly the hole the chaser couldn't close. It's
a real weakness in the chaser, not a scoring bug, and there's nothing more for the runner to learn in an empty box. So
the next playground has walls in the middle.

### Phase 15: the maze, inspired by Pac-Man

<table><tr>
<td><img src="docs/media/21-maze-top.png" width="400" alt="The maze from above"></td>
<td><img src="docs/media/22-maze-rider.png" width="400" alt="The maze at rider height"></td>
</tr></table>

This part is inspired by Pac-Man: the maze, the points, the chaser's box and the side tunnel all come from there, with
two riders on stilts instead of Pac-Man and a ghost. I laid the maze out after the arcade one: 28 × 31 cells of 2 m (56 × 62 m), 1 m walls,
244 points on the paths, a box in the middle for the chaser with a door only the chaser can use, and the side tunnel wraps around to the other
side. The riders' heads are at 1.9 m, so they can see each other over the walls but can't step over them. The game:
the runner wins by collecting every point, the chaser wins by catching it first.

The plan is staged: first the runner learns the maze alone with a few points, then the chaser joins, then the number
of points grows to the full 244. Later, once both are at their best, the side that improves less gets more riders, and
they learn to play as a team.

**Rules and settings of the two-rider game** (the runner's solo training uses the same maze and time limit, with its own
scoring):

| Setting | Value |
|---|---|
| Points in play | 10 of the 244 for now, picked fresh each game: scattered (60 % of games) or in one cluster (40 %) |
| Starts | chaser somewhere in its box; runner at least 30 m of corridor away from the box door |
| Collecting a point | the runner's body passes within 0.7 m of it |
| Catch | the two riders within 0.5 m of each other, checked at every physics step |
| Time limit | set per game: 1.5 × the time a 0.6 m/s walk takes to visit every point, always going to the nearest one next, plus 8 s |
| Out of time | the game ends and counts against both riders |
| Decisions | each rider picks a speed (−0.3 to 1.45 m/s) and a turn rate (up to ±0.6 rad/s) every 0.8 s |
| Random shoves | none (the walker practises with them, the games don't use them) |
| Practice | 1,024 games at once on one GPU |

| What happens | Runner | Chaser |
|---|---|---|
| Runner collects a point | +1 | −1 |
| All points collected | +5 | −5 |
| Runner caught | −25 | +25 |
| Runner falls | −25, and 5 or more extra for its own fall | +25 |
| Chaser falls | +5, and +1 for each point left | the same amount lost, and 5 or more extra for its own fall |
| Out of time | −12.5 | −12.5 (was +12.5, see phase 19) |
| Every decision (0.8 s) | −0.08 (was −0.03) | −0.03 (was 0) |
| Ending a decision within 0.35 m of a wall | −0.2 | −0.2 |

The extra cost of a fall grows with speed and turning. Both also get a small nudge for getting closer to their goal: the
nearest point for the runner, the runner for the chaser. The big numbers are for 10 points and grow with the number of
points in play.

**Setback: learning from nothing doesn't work in corridors.** In 2 m corridors, random steering hits a wall within
about 8 s. After 36 rounds from scratch the runner took 0.03 points per game and had learned the only safe thing it
could find: stand still.

**The fix: a guide first.** A simple scripted guide follows the shortest path to the nearest point and slows down
smoothly as the turn ahead gets sharper (I picked its speed and steering from a sweep of settings). On 10 points
it finishes 93.9 % of games and falls in 6.1 %. The runner first copies the guide, including from spots the runner
itself steered into, then practises on its own while the guide's pull fades out to nothing.

**Setback:** the runner's value estimate learned nothing for 37 rounds, because it was learning at the same slow rate
as the steering. It got its own, faster rate.

Test games, no exploration noise, 512 each:

| Runner | Points | Finished | Fell | Points per minute | Speed |
|---|---|---|---|---|---|
| Scripted guide | 10 | 93.9 % | 6.1 % | 2.50 | 0.61 m/s |
| Round 250 | 10 | 0 % | 5.3 % | 0.78 | 0.23 m/s |
| Round 500 | 10 | 11.9 % | 4.1 % | 1.33 | 0.33 m/s |
| Round 750 | 10 | 96.9 % | 3.1 % | 1.79 | 0.42 m/s |
| Round 1,000 | 10 | **97.5 %** | **2.5 %** | 1.88 | 0.44 m/s |
| Round 1,625 (restarted at 20, now on 40) | 10 | 97.7 % | 2.3 % | 2.18 | 0.52 m/s |
| Round 1,625 | 40 | 94.5 % | 5.5 % | 4.19 | 0.51 m/s |

<p align="center"><img src="docs/media/23-maze-runner.gif" width="380" alt="The runner collecting points in the maze"><br>
<sub>A 10-point test game, sped up 4×: the runner (dot at the bottom) walks the corridors to each point.</sub></p>

By round 1,000 it finished more games and fell less than the guide it learned from, but more slowly. It then sat on 10
points for hundreds of rounds, because the rule for moving up looked at practice games, where exploration noise keeps
falls near 10 %. With that rule loosened, I restarted it at 20 points, and it moved up to 40 within 60 rounds.

### Phase 16: the chaser joins

The chaser first copied a scripted guide that aims ahead of the runner instead of tailing it, like the arcade ghost that
ambushes. Then both learned at once, taking turns every 10 rounds, against each other and a pool of older versions.

| Test (256 games, 10 points) | Caught | All points |
|---|---|---|
| Scripted chaser against the solo runner | 67.6 % | 26.2 % |
| Chaser round 400 against the solo runner | 76.2 % | 11.3 % |
| Runner round 400 against the scripted chaser | 54.7 % | 36.7 % |
| Round 400 against round 400 | 69.9 % | 17.6 % |

Both got better against fixed opponents, but the chaser pulled ahead: by round 1,000 it caught the runner in 76.6 % of
games. In about half of those catches the runner simply walked into a chaser standing in front of it.

### Phase 17: a runner in two parts

One network had to learn two jobs, collecting and dodging, and learning one kept spoiling the other. So I split it: the
collector is frozen and drives while the chaser is far, and a separate dodger takes over when the chaser comes within
20 m of corridor, until it is more than 28 m away. Only the dodger trains.

**Setback:** the dodger got caught less (60.2 → 51.0 %) but fell more, so it didn't score better. Slowing down in turns, a
recovery move after a stumble and a higher cost for being near walls didn't fix that either. I dropped all three. The
problem was in the walker.

### Phase 18: a walker that doesn't trip in the maze

About half or more of the falls came from touching walls, and the walker had never had a wall near it in training. I continued
its training on moments recorded from real chases, mixed with its old open-floor practice so it kept its old skills.

**Found on the way:** the random shoves from walker training were still on in the maze games. They are off there now.

**Found on the way, the big one:** the walker's joint commands are so large that each joint is pushed fully one way or the
other and flips abruptly. In training, random noise softens that. In the games there is no noise, so a hard switch from
one turning side to the other toppled it about 6 % of the time. Sending each joint the average of what the noisy version
would do brought that to 0 falls in 6,144 tries, with no extra training.

| Maze games, no shoves | Runner fell | Chaser fell |
|---|---|---|
| Walker before the maze practice (512 games) | 8.4 % | 21.5 % |
| After the maze practice (512 games) | 3.7 % | 12.7 % |
| Better-dodging runner, better chaser (1,728 games) | 13.0 % | 13.0 % |
| Same two riders, smoothed joints (1,728 games) | **3.4 %** | **4.7 %** |

### Phase 19: running out the clock

Trained again on the smoother walker, the runner was caught in 22.5 % of games instead of 53.8 %. But 37.0 % of games now
ran out of time, twice as many as before: the two riders stood off around a block, about 10 m apart, each turning back
about twice a minute.

The scoring explained part of it. A timeout paid the chaser, and waiting cost the runner almost nothing. Now waiting costs
both of them, and a timeout costs both.

**Setback:** training only the runner on the new scoring didn't fix it. Timeouts stayed at 36.9 %. They only dropped once
the chaser got its turn too.

### Phase 20: taking turns

Each side now trains alone against a frozen opponent, until it finds an answer. Then it is frozen and the other side gets
its turn. Half the games are against the newest opponent and the rest against older ones, so nobody forgets. The pass
marks are written down before each turn. There are no limits on speed or moves.

<table><tr>
<td><img src="docs/media/24-maze-caught.gif" width="380" alt="The earlier runner gets caught"></td>
<td><img src="docs/media/25-maze-escape.gif" width="380" alt="The newer runner collects every point"></td>
</tr></table>
<sub>Same start, same chaser (red), sped up about 12×. Left: the runner before its last turn, caught with 4 points left. Right: after it, all
10 points.</sub>

1,728 test games per row:

| After | Caught | All points | Runner fell | Chaser fell | Out of time |
|---|---|---|---|---|---|
| Start of these turns | 53.8 % | 19.6 % | 3.4 % | 4.7 % | 18.5 % |
| Runner's turn | 22.5 % | 24.2 % | 8.3 % | 8.0 % | 37.0 % |
| Runner again, new scoring | 19.6 % | 29.5 % | 8.1 % | 5.9 % | 36.9 % |
| Chaser's turn | 41.4 % | 25.8 % | 7.5 % | 5.8 % | 19.6 % |
| Runner's turn | **26.1 %** | **34.8 %** | 8.7 % | 8.4 % | 22.0 % |
| Chaser's turn, halfway | 34.7 % | 30.4 % | 9.3 % | 10.2 % | 15.4 % |

**How the runner got better.** I compared the saved positions from the first runner of these turns and the newest one, both
against the same older chaser (1,728 and 512 games):

| | Before | After |
|---|---|---|
| Caught from behind, per 100 minutes of play | 14.2 | **0.9** |
| Walked into the chaser, per 100 minutes | 0.9 | 1.1 |
| Its speed with the chaser 12–20 m away | 0.79 m/s | **0.91 m/s** |
| The chaser's speed at that distance | 0.88 m/s | 0.89 m/s |
| Time spent with the chaser within 6 m | 10.6 % | **2.4 %** |
| Hard turns at 6–12 m (command above 0.4 rad/s) | 20 % | 36 % |

- **It speeds up earlier.** It used to walk slower than the chaser until the chaser was close, and got reeled in. Now it
  matches the chaser's speed from much further away.
- **It turns harder while being chased, at the same speed.** That is probably also part of why it falls more.
- **What it hasn't learned:** walking into a chaser in front of it is as common as before. Against the older chaser it now happens
  about as often as being caught from behind.

The chaser's answer so far is speed: in its current turn it is faster at close range, and catches from behind are back up.


## Next

1. Finish the chaser's current turn, and keep taking turns while each side still finds an answer.
2. When a full turn stops changing the results: super orbs, a few special points that let the runner chase the chaser for
   a short while. Then more riders on the weaker side and team play.
3. Grow from 10 points to the full 244. Alone in the maze, the runner already finishes 89.6 % of 160-point games.
4. Later, terrain (slopes, sand, mud).

## Where things are

- **Learned gait (current):** [`rig/walking/rl-clock/`](rig/walking/rl-clock/): GPU environment, PPO trainer, replay.
- **Tag (navigator and chase):** [`rig/walking/tag/`](rig/walking/tag/): stand-in fit, chaser and runner trainers
  (stand-in and full-physics GPU), two-rider self-play and matches, the GR2PO comparison, full-physics tests. Arenas:
  [`rig/takeuma_v4.2-arena.xml`](rig/takeuma_v4.2-arena.xml) (one rider),
  [`rig/takeuma_v4.2-arena2.xml`](rig/takeuma_v4.2-arena2.xml) (two riders),
  [`rig/takeuma_v4.2-arena64.xml`](rig/takeuma_v4.2-arena64.xml) (64 × 64 m, walker top-speed training).
  Saved milestones with checkpoints, replays and scores: [`rig/walking/showcase/`](rig/walking/showcase/).
- **Braking chaser:** [`rig/walking/braking/`](rig/walking/braking/): chaser trainer without hand limits, fall-risk
  measurement, tests (braking, falls by cause, catch rules), setup comparisons, a snapshot watcher and a chase GIF
  renderer.
- **Runner and maze:** [`rig/walking/braking/`](rig/walking/braking/): runner trainer and tests against the braking
  chaser; the maze game (paths, points, what the runner sees), its trainer with the guide and fading imitation, tests
  and a GIF renderer. The maze itself: [`rig/maze/`](rig/maze/) (my layout and the script that builds
  [`rig/takeuma_v4.2-maze.xml`](rig/takeuma_v4.2-maze.xml)).
- **Two riders in the maze:** [`rig/walking/braking/`](rig/walking/braking/): the game and its scoring (`maze_chase.py`),
  trainers for both at once (`maze_chase_train.py`), the runner's dodger (`maze_dodge_train.py`) and the chaser
  (`maze_catch_train.py`), the walker's maze practice (`walker_bank.py`, `walker_tune.py`), test games and the measurements
  behind the tables (`runner_patterns.py`, `standoff_report.py`, `fall_walls.py`). Frozen riders:
  [`opponents/`](rig/walking/braking/opponents/), the maze walker: [`walkers/`](rig/walking/braking/walkers/).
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
