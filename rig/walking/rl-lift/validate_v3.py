"""Small deterministic checks of v3 task gates using synthetic contact readings."""

import numpy as np

from lift_task_v3 import curriculum_hold


def check_phase_machine(env):
    def sample(t, cap, shoe, clearance, terminal=False):
        env.caps[:] = 300., cap
        env.shoes[1] = shoe
        env.k = env.end_tick if terminal else 1
        return env.phase_rewards(t, clearance, good=False, fell=False)

    def reset():
        env.reset(np.random.default_rng(33), {"randomize": False})

    reset()
    assert [curriculum_hold(k) for k in (0, 500_000, 1_500_000, 3_000_000)] == [.10, .15, .22, .30]
    env.set_hold_goal(.30)
    assert env.hold_s == .10
    reset()
    assert env.hold_ticks == 25
    sample(0., 0., 30., .003)
    sample(.012, 0., 30., .003)
    assert env.phase == "hold" and env.lifted and not env.hold_met
    for i in range(2, 25):
        terms, _ = sample(i * env.period, 0., 30., .003)
        assert terms["hold_proximity"] > 0.
    terms, _ = sample(.30, 0., 30., .003)
    assert terms["hold_proximity"] == 0. and terms["air_overrun"] < 0.
    sample(.60, 0., 30., .003)
    assert env.phase == "place" and not env.hold_met
    for i in range(env.place_ticks - 1):
        terms, _ = sample(.62 + i * env.period, 20., 30., 0.)
        assert not env.place_qualified
    sample(.74, 20., 30., 0.)
    assert env.place_qualified
    terms, replanted = sample(env.window + env.recovery, 20., 95., 0., terminal=True)
    assert replanted and terms["replant"] == 15. and not env.hold_met
    terms, replanted = sample(env.window + env.recovery, 0., 30., .003, terminal=True)
    assert not replanted and terms["cap_up_timeout"] == -8.

    reset()
    for i in range(env.place_ticks + 1):
        sample(.60 + i * env.period, 20., 30., 0.)
    terms, replanted = sample(env.window + env.recovery, 20., 30., 0., terminal=True)
    assert not replanted and terms["replant"] == 0.
    env.set_hold_goal(.10)
    return ["curriculum_applies_on_reset", "cap_up_reward_capped", "place_without_hold_goal",
            "108ms_placement", "terminal_grounded_gate", "cap_up_timeout", "no_lift_no_replant"]
