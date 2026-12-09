"""Physics-only regression checks for v4 reward and curriculum gates."""

import numpy as np

from lift_task_v4 import EVAL_SEEDS, HoldCurriculum, START_HOLD_S


def check_phase_machine(env):
    def reset():
        env.reset(np.random.default_rng(33), {"randomize": False})

    def sample(t, cap, shoe=30., clearance=0., terminal=False):
        env.caps[:] = 300., cap
        env.shoes[1] = shoe
        env.k = env.end_tick if terminal else 1
        return env.phase_rewards(t, clearance, good=cap < 5. and 20. <= shoe <= 40., fell=False)

    def place(hold_ticks):
        reset()
        for i in range(hold_ticks):
            sample(.12 + i * env.period, 0., clearance=.004)
        touchdown = .12 + hold_ticks * env.period
        for i in range(env.place_ticks - 1):
            terms, _ = sample(touchdown + i * env.period, 25., shoe=300.)
            assert not env.place_qualified and terms["replant"] == 0.
        sample(touchdown + env.place_ticks * env.period, 25., shoe=300.)
        assert env.place_qualified and np.isclose(env.hold_at_replant, hold_ticks * env.period)
        terms, replanted = sample(env.window + env.recovery, 30., shoe=300., terminal=True)
        assert replanted
        return terms

    terms = place(11)  # 132 ms is inside the 20 ms tolerance for a 150 ms goal.
    assert env.target_replanted and terms["replant"] == 15. and terms["early_place"] == 0.
    terms = place(5)
    assert not env.target_replanted and np.isclose(terms["replant"], 6.) and terms["early_place"] < 0.
    reset()
    for i in range(env.place_ticks + 1):
        sample(.84 + i * env.period, 25., shoe=300.)
    terms, replanted = sample(env.window + env.recovery, 30., shoe=300., terminal=True)
    assert not replanted and not env.place_qualified

    reset()
    sample(.12, 0., clearance=.004)
    sample(.12 + env.period, 0., clearance=.004)
    deadline = .12 + START_HOLD_S + env.timeout_grace
    terms, _ = sample(deadline - .001, 0., clearance=.004, terminal=True)
    assert terms["cap_up_timeout"] == 0. and terms["air_overrun"] == 0.
    terms, replanted = sample(deadline, 0., clearance=.004, terminal=True)
    assert not replanted and terms["cap_up_timeout"] == -8. and terms["air_overrun"] < 0.

    curriculum = HoldCurriculum()
    assert len(set(EVAL_SEEDS)) == 36
    assert curriculum.update(29, 1) == .15
    assert curriculum.update(29, 0) == .17
    assert curriculum.update(21, 0) == .17
    assert curriculum.update(22, 0) == .17
    assert curriculum.update(21, 0) == .17
    assert curriculum.update(21, 0) == .15
    targets = []
    for seed in range(60):
        env.reset(np.random.default_rng(seed))
        assert env.next_hold_s == START_HOLD_S
        targets.append(env.hold_s)
    assert set(targets) == {.15, .17} and .10 < targets.count(.17) / len(targets) < .35
    env.sample_above_goal = False
    env.reset(np.random.default_rng(3))
    assert env.hold_s == START_HOLD_S
    env.sample_above_goal = True
    return ["target_tolerance", "scaled_early_replant", "108ms_placement_at_stance_load",
            "no_lift_no_replant", "target_relative_timeout", "36_seed_curriculum_thresholds",
            "curriculum_overshoot_vs_fixed_eval"]
