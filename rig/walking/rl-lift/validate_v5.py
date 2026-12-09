"""Physics-only checks of v5 pull control and evaluation decisions."""

import numpy as np

from lift_task_v4 import EVAL_SEEDS
from lift_task_v5 import PULL_MAX_N, PULL_TAU_S, filter_pull, pull_slew_cost, useful_pull
from lift_v5_training import BestLiftCheckpoint, LiftV5Curriculum, REPORT_SEEDS, linear_lr


def check_phase_machine(env):
    dt = env.period
    first = filter_pull(0., 100., dt)
    assert np.isclose(first, PULL_MAX_N * dt / (PULL_TAU_S + dt))
    force = first
    for _ in range(100):
        next_force = filter_pull(force, 100., dt)
        assert force <= next_force <= PULL_MAX_N
        force = next_force
    assert np.isclose(force, PULL_MAX_N) and 0. < filter_pull(force, -100., dt) < force
    assert filter_pull(0., 28., dt, reference=28.) == 28.
    assert 28. < filter_pull(0., 45., dt, reference=28.) < 45.
    assert pull_slew_cost(0.) == 0.
    assert np.isclose(pull_slew_cost(4.), 4. * pull_slew_cost(-2.))

    def useful(force=20., cap=0., shoe=30., height=.004, speed=.05, phase="hold"):
        return useful_pull(force, cap, shoe, height, speed, 0., phase)

    assert useful() > useful(speed=0.) > 0.
    assert useful() == useful(force=45.)
    assert useful(force=0.) == useful(cap=30.) == useful(shoe=0.) == useful(phase="place") == 0.
    assert useful(speed=-.05) == useful(height=-.001) == useful(speed=0., phase="lift") == 0.
    assert useful(speed=0., shoe=95.) == 0.

    goal = LiftV5Curriculum()
    assert goal.target == .15
    assert goal.update(24, 0) == .15
    assert goal.update(23, 0) == .15  # interrupts the two-eval streak
    assert goal.update(24, 0) == goal.update(24, 1) == goal.update(24, 0) == .15
    assert goal.update(24, 0) == .17
    assert goal.update(0, 2) == .17
    assert len(EVAL_SEEDS) == len(REPORT_SEEDS) == 36 and not set(EVAL_SEEDS) & set(REPORT_SEEDS)

    selection = BestLiftCheckpoint()

    def record(successes, falls, slew, step):
        return selection.record(dict(successes=successes, falls=falls, mean_pull_slew_rms_N_s=slew), step)

    assert record(24, 1, 50., 0) == (True, False)
    assert record(24, 0, 80., 1) == (True, False)
    assert record(24, 0, 70., 2) == (True, False)
    assert record(25, 1, 90., 3) == (True, False)
    assert record(20, 0, 30., 4) == (False, False)  # exactly 20% is not a drop
    assert record(19, 0, 20., 5) == (False, False)
    assert record(19, 0, 10., 6) == (False, True)
    assert record(19, 0, 10., 7) == (False, False) and selection.best_step == 3
    lr = linear_lr(1e-4, 1e-5)
    np.testing.assert_allclose([lr(1.), lr(.5), lr(0.), lr(-.01)], [1e-4, 5.5e-5, 1e-5, 1e-5])
    return ["bounded_pull_filter", "quadratic_slew_and_no_steady_cost", "useful_pull_contact_gates",
            "two_eval_curriculum_gate", "disjoint_report_seeds", "best_rank_and_rollback", "linear_lr"]
