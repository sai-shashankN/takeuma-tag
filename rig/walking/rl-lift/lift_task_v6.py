"""Lift v6 rewards only clear, seated pole support and durable placement."""

import numpy as np

from lift_task_v4 import GAMMA
from lift_task_v5 import LiftTaskV5, PULL_MAX_N, pull_slew_cost


TAUS_MS = (0, 10, 20, 30, 50)
DEFAULT_TAU_MS = TAUS_MS[0]
CLEARANCE_GATE_M = .002
SEATED_HOLD_GATE_S = .144


def select_tau(reference_cases, candidates):
    """Retain near-target holds on at least 80% of the same v4 seeds."""
    reference = {case["seed"] for case in reference_cases
                 if not case["fell"] and case["clear_seated_hold_s"] >= SEATED_HOLD_GATE_S - 1e-9}
    falls = sum(case["fell"] for case in reference_cases)
    comparisons = []
    for tau, cases in sorted(candidates.items()):
        retained = sum(case["seed"] in reference and not case["fell"]
                       and case["clear_seated_hold_s"] >= SEATED_HOLD_GATE_S - 1e-9 for case in cases)
        candidate_falls = sum(case["fell"] for case in cases)
        eligible = bool(reference and 5 * retained >= 4 * len(reference) and candidate_falls <= falls)
        comparisons.append({"tau_ms": tau, "reference_seeds": len(reference), "retained_seeds": retained,
                            "falls": candidate_falls, "eligible": eligible})
    return next((row["tau_ms"] for row in comparisons if row["eligible"]), None), comparisons


class LiftTaskV6(LiftTaskV5):
    hold_tolerance = 0.

    def __init__(self, pull_tau_ms=DEFAULT_TAU_MS, shoe_gap_ticks=0):
        super().__init__(shoe_gap_ticks=shoe_gap_ticks)
        if pull_tau_ms not in TAUS_MS:
            raise ValueError(f"pull tau must be one of {TAUS_MS}")
        self.pull_tau_ms = pull_tau_ms

    def reset(self, rng, options=None):
        self.useful_potential = 0.
        self.hold_place_credit = 0.
        return super().reset(rng, options)

    def filter_command(self, command, reference):
        desired = np.clip(command, 0., PULL_MAX_N) - reference
        alpha = self.period / (self.period + self.pull_tau_ms / 1000.)
        offset = self.pull_offset + alpha * (desired - self.pull_offset)
        return float(np.clip(reference + offset, 0., PULL_MAX_N))

    def clear_seated(self, clearance):
        return self.caps[1] < 5. and clearance > CLEARANCE_GATE_M and 20. <= self.shoes[1] <= 40.

    def air_reward(self, lifting, airborne, good, clearance, fell):
        paid = (lifting and good and airborne and not fell and self.clear_seated(clearance)
                and self.air_reward_ticks < self.need)
        self.air_reward_ticks += int(paid)
        return paid

    def phase_rewards(self, window_t, clearance, good, fell):
        terms, replanted = super().phase_rewards(window_t, clearance, good, fell)
        self.hold_place_credit = self.hold_place_credit / GAMMA + sum(
            terms[key] for key in ("hold_proximity", "hold_tick", "place_progress")
        )
        if replanted and not self.target_replanted:
            ratio = self.hold_at_replant / self.hold_s
            terms["replant"] = 3. * np.clip((ratio - .5) / .5, 0., 1.)
            terms["early_place"] = -1.5 * (1. - ratio)
            if ratio < .5:
                # Convert earlier paid credit to terminal-tick units before removing it.
                terms["early_place"] -= max(0., self.hold_place_credit)
        return terms, replanted

    def ready_alignment(self, offset, clearance):
        return np.exp(-offset / .035) if self.clear_seated(clearance) else 0.

    def pull_rewards(self, terms, force, clearance, speeds, fell):
        active = self.phase in ("lift", "hold")
        terms["pull_slew"] = pull_slew_cost(self.pull_delta) if active else 0.
        potential = 0.
        if active and not fell and self.k < self.end_tick and self.clear_seated(clearance):
            height = np.clip((clearance - CLEARANCE_GATE_M) / .010, 0., 1.)
            potential = .10 * height * min(force / 5., 1.) * np.exp(-speeds[1] / .05)
        terms["useful_pull"] = GAMMA * potential - self.useful_potential
        self.useful_potential = potential
