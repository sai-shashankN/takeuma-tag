"""Oracle-coordinate actions, calibration and checkpoint gate for v8g."""

import json
from zipfile import ZipFile

import numpy as np

from lift_task_v8 import encode_motor_action, policy_digest
from lift_v7_rules import VALIDATION_SEEDS


COORDINATES = "v6_preclip_oracle_v8"
SATURATION_FLOOR = .99
MEAN_CAP = 1.2
ARCHIVED_VALIDATION = {0.: {"successes": 66, "falls": 2}, .05: {"successes": 53, "falls": 3}}
GATE_REFERENCES = {
    0: ARCHIVED_VALIDATION,
    1: {0.: {"successes": 96, "falls": 2}, .05: {"successes": 90, "falls": 2}},
}


def oracle_action(task, action):
    bounded = np.clip(action, -1., 1.)
    centre = task.centre_by_tick.get(task.k - task.peak_tick)
    if centre is not None:
        bounded[:-1] = encode_motor_action(bounded[:-1], centre)
    return bounded


def oracle_env(env_type, **kwargs):
    """Keep sampling and RolloutBuffer actions in v6 coordinates at the v8 boundary."""
    class OracleEnv(env_type):
        def step(self, action):
            return super().step(oracle_action(self.task, action))

    return OracleEnv(**kwargs)


def squash_saturation(raw, mask, cap=MEAN_CAP):
    return np.where(mask, np.clip(raw, -cap, cap), raw)


def error_rows(names, target, students, teachers, active):
    raw_squared = np.square(students.astype(np.float64) - target)
    bounded_squared = np.square(np.clip(students, -1., 1.).astype(np.float64) - target)
    old_saturated = np.abs(teachers) >= 1.
    weights = np.where(active, 1., .10)
    square = raw_squared * weights[:, None]
    total = square.sum()
    rows = []
    for i, name in enumerate(names):
        sat = old_saturated[:, i]
        rows.append({"action": name, "v6_saturated_active_fraction": float(sat[active].mean()),
                     "raw_weighted_mse": float(square[:, i].sum() / weights.sum()),
                     "bounded_weighted_mse": float(np.average(bounded_squared[:, i], weights=weights)),
                     "raw_weighted_sse_share": float(square[:, i].sum() / total) if total else 0.,
                     "sse_on_v6_saturated_ticks_fraction": float(square[sat, i].sum() / square[:, i].sum())
                     if square[:, i].sum() else 0.})
    mask = [row["v6_saturated_active_fraction"] >= SATURATION_FLOOR for row in rows]
    mask[-1] = False  # Keep the hand-pull channel unchanged.
    return rows, mask


def checkpoint_metadata(checkpoint):
    with ZipFile(checkpoint) as archive:
        return json.loads(archive.read("data")).get("v8g_oracle")


def gate_result(reference, candidate):
    return (candidate["successes"] >= reference["successes"] - 3
            and candidate["falls"] <= reference["falls"] + 2)


def gate_case(sigma, reference, candidate, shoe_gap_ticks=0):
    archived = GATE_REFERENCES[shoe_gap_ticks][sigma]
    return (abs(reference["successes"] - archived["successes"]) <= 3
            and abs(reference["falls"] - archived["falls"]) <= 2
            and gate_result(reference, candidate))


def require_gate(report_path, checkpoint, bias_profile, shoe_gap_ticks=0):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    oracle = checkpoint_metadata(checkpoint)
    if not isinstance(oracle, dict) or oracle.get("coordinates") != COORDINATES:
        raise ValueError("v8g requires an oracle-coordinate checkpoint")
    cases = report.get("comparisons", [])
    if (not report.get("passed") or report.get("checkpoint_sha256") != policy_digest(checkpoint)
            or shoe_gap_ticks not in GATE_REFERENCES or report.get("shoe_gap_ticks", 0) != shoe_gap_ticks
            or oracle.get("bias_sha256") != policy_digest(bias_profile) or report.get("oracle") != oracle
            or report.get("validation_seeds") != list(VALIDATION_SEEDS)
            or [case["sigma"] for case in cases] != [0., .05]
            or not all(gate_case(case["sigma"], case["v6"], case["v8g"], shoe_gap_ticks) for case in cases)):
        raise ValueError("v8g requires a passing paired zero-shot gate for this checkpoint, bias profile and shoe gap")
    return oracle
