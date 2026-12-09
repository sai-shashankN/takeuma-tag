"""Regression checks for the five confirmed v6 reward loopholes."""

import numpy as np

from lift_task_v4 import GAMMA
from lift_task_v6 import select_tau


def check_phase_machine(env):
    def reset():
        env.reset(np.random.default_rng(33), {"randomize": False})

    def sample(t, cap, shoe=30., height=0., terminal=False):
        env.caps[:] = 300., cap
        env.shoes[1] = shoe
        env.k = env.end_tick if terminal else 1
        good = cap < 5. and 20. <= shoe <= 40.
        return env.phase_rewards(t, height, good, fell=False)

    reset()
    for shoe, height in ((30., 0.), (30., .0019), (0., .005), (19.9, .005), (40.1, .005)):
        terms, _ = sample(.12, 0., shoe=shoe, height=height)
        assert terms["hold_proximity"] == terms["hold_tick"] == env.air_reward_ticks == 0
    terms, _ = sample(.132, 0., height=.003)
    assert terms["hold_proximity"] > 0 and terms["hold_tick"] > 0 and env.air_reward_ticks == 1
    assert env.air_reward(True, True, True, .003, True) is False
    env.air_reward_ticks = env.need
    assert env.air_reward(True, True, True, .003, False) is False
    assert env.air_reward_ticks == env.need

    def replant(hold_ticks):
        reset()
        steps = []
        for i in range(hold_ticks):
            terms, _ = sample(.12 + i * env.period, 0., height=.004)
            steps.append(terms)
        for i in range(env.place_ticks):
            terms, _ = sample(.32 + i * env.period, 30., shoe=300.)
            steps.append(terms)
        terms, replanted = sample(env.window + env.recovery, 30., shoe=300., terminal=True)
        assert replanted
        return terms, [*steps, terms]

    terms, steps = replant(6)
    keys = ("hold_proximity", "hold_tick", "place_progress", "early_place", "replant")
    assert not env.target_replanted and terms["replant"] == 0.
    assert sum(GAMMA ** i * sum(step[k] for k in keys) for i, step in enumerate(steps)) < 0.
    terms, _ = replant(12)
    assert not env.target_replanted and 0. < terms["replant"] < 3.
    terms, _ = replant(13)
    assert env.target_replanted and terms["replant"] == 15. and terms["early_place"] == 0.

    reset()
    env.phase = "hold"
    env.k = 1
    env.caps[1] = 0.
    env.shoes[1] = 30.
    assert env.ready_alignment(.010, .0019) == 0.
    assert env.ready_alignment(.010, .003) == env.ready_alignment(.010, .009) > 0.
    sequence = []
    for height in [0., .004, .009, .004, .009, .004, 0.]:
        terms = {}
        env.pull_rewards(terms, 30., height, [0., 0.], False)
        sequence.append(terms["useful_pull"])
    assert max(sequence) > 0. and min(sequence) < 0.
    assert sum(sequence) <= 0. and abs(sum(GAMMA ** i * r for i, r in enumerate(sequence))) < 1e-12
    for shoe in (0., 45.):
        env.shoes[1] = shoe
        env.pull_rewards(terms, 30., .008, [0., 0.], False)
        assert terms["useful_pull"] == env.ready_alignment(.010, .008) == 0.
    env.phase = "place"
    env.pull_delta = 10.
    env.pull_rewards(terms, 30., .008, [0., 0.], False)
    assert terms["pull_slew"] == 0.

    env.pull_offset = 0.
    assert env.filter_command(25., 25.) == 25.
    expected = 25. + env.period / (env.period + env.pull_tau_ms / 1000.) * 20.
    assert np.isclose(env.filter_command(90., 25.), expected)
    make_cases = lambda n, fell=False: [
        {"seed": i, "fell": fell and i == 0, "clear_seated_hold_s": .156 if i < n else .13}
        for i in range(36)
    ]
    chosen, _ = select_tau(make_cases(25), {0: make_cases(19), 10: make_cases(20), 20: make_cases(25)})
    assert chosen == 10
    assert select_tau(make_cases(25), {0: make_cases(25, fell=True)})[0] is None
    return ["no_grounded_or_unseated_hold_reward", "budget_spent_only_on_paid_ticks",
            "nonpositive_discounted_blip_replant", "full_reward_only_at_target",
            "no_bounce_profit", "readiness_no_grazing", "release_slew_free",
            "bounded_tau_and_fastest_paired_selection"]
