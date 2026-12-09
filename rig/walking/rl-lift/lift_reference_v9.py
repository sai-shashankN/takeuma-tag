"""Versioned overrides for the scripted lift reference."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from lift_search import NAMES


BOUNDS = {
    "shift_mm": (12., 33.),
    "shift_lead_s": (.035, .235),
    "lift_height_scale": (.45, 2.),
    "pull_hold_s": (.10, .42),
    "release_s": (.10, .35),
}
FIELDS = tuple(BOUNDS)
DWELL_BOUNDS = {**BOUNDS, "lift_height_scale": (.25, 2.25), "pull_hold_s": (.05, .50),
                "release_s": (.06, .42), "dwell_margin_s": (0., .20)}


def profile(parameters, *, goal_dwell=False):
    if goal_dwell:
        return {"schema": 2, "kind": "v9b_lift_reference", "parameters": dict(parameters)}
    return {"schema": 1, "kind": "v9_lift_reference", "parameters": dict(parameters)}


def read_profile(value):
    if value is None:
        return None
    if isinstance(value, (str, Path)):
        value = json.loads(Path(value).read_text(encoding="utf-8"))
    version = (value.get("schema"), value.get("kind"))
    goal_dwell = version == (2, "v9b_lift_reference")
    if not goal_dwell and version != (1, "v9_lift_reference"):
        raise ValueError("expected a v9 or v9b lift-reference profile")
    bounds = DWELL_BOUNDS if goal_dwell else BOUNDS
    parameters = value["parameters"]
    if set(parameters) != set(bounds):
        raise ValueError("reference parameters do not match the selected profile version")
    for name, (lo, hi) in bounds.items():
        if not lo <= parameters[name] <= hi:
            raise ValueError(f"{name} must be in [{lo}, {hi}]")
    return profile(parameters, goal_dwell=goal_dwell)


def resolve_goal_dwell(reference, enabled, margin=.05):
    """Enable v9b timing on the nominal reference or a supplied v9 profile."""
    if not enabled:
        return reference
    selected = read_profile(reference)
    if selected is not None and selected["schema"] == 2:
        return reference
    if selected is None:
        from lift_task import BASELINE

        defaults = json.loads(BASELINE.read_text(encoding="utf-8"))["best_x"]
        parameters = {name: defaults[name] if name in NAMES else 1. for name in FIELDS}
    else:
        parameters = selected["parameters"]
    return read_profile(profile({**parameters, "dwell_margin_s": margin}, goal_dwell=True))


def reference_digest(reference):
    """Retain file hashes for archived pools and hash synthesized profiles canonically."""
    if isinstance(reference, dict):
        return sha256(json.dumps(reference, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    from lift_task_v8 import policy_digest

    return policy_digest(reference)


def dwell_release_at(onset, goal, margin, nominal_release, release_duration, window, place_deadline):
    """Schedule release after the acknowledged hold onset, within the original action window."""
    if onset >= nominal_release:
        return nominal_release
    latest = min(place_deadline, window - release_duration)
    return max(nominal_release, min(onset + goal + margin, latest))


def dwell_level(window_t, level, rate, nominal_release, release_at, release_duration):
    """Keep the old ramp and plateau until the release would begin, then delay the descent."""
    if release_at is None or release_at <= nominal_release or window_t + .001 <= nominal_release:
        return level, rate
    now = float(np.clip((release_at + release_duration - window_t) / release_duration, 0., 1.))
    later = float(np.clip((release_at + release_duration - (window_t + .001)) / release_duration, 0., 1.))
    return now, later - now


def parameters_from_task(task):
    return {key: float(task.baseline[NAMES.index(key)]) if key in NAMES else 1. for key in FIELDS}


def apply_profile(task, value):
    selected = read_profile(value)
    if task.reference_profile is None and selected is None:
        return
    if task.reference_profile is None:
        task.nominal_reference = task.baseline.copy()
    task.baseline = task.nominal_reference.copy()
    task.reference_profile = selected
    if selected is not None:
        for key, val in selected["parameters"].items():
            if key in NAMES:
                task.baseline[NAMES.index(key)] = val
    task.build_shift_table()


def actuator_authority(task, factor):
    """Cap a motor's signed residual span using half its servo's full travel."""
    if not np.isfinite(factor) or factor < 1.:
        raise ValueError("authority scale must be finite and at least one")
    half_span = np.diff(task.m.actuator_ctrlrange, axis=1).ravel() / 2.
    if np.any(half_span < task.residual_limit):
        raise ValueError("an actuator cannot accommodate even its legacy residual span")
    capacities = np.minimum(factor, half_span / task.residual_limit)
    report = [
        {"action": task.m.actuator(i).name, "ctrlrange_rad": task.m.actuator_ctrlrange[i].tolist(),
         "requested_rad": float(factor * limit), "effective_span_rad": float(scale * limit),
         "scale": float(scale), "capped": bool(scale < factor)}
        for i, (limit, scale) in enumerate(zip(task.residual_limit, capacities))
    ]
    # Hand pull has a fixed physical 0–45 N range and retains its original normalization.
    report.append({"action": "hand_pull", "ctrlrange_N": [0., 45.], "scale": 1., "capped": factor > 1.})
    return np.r_[capacities, 1.], report


def encode_delta(teacher_action, delta, limits):
    base = np.clip(teacher_action, -1., 1.)
    u = base.astype(np.float64) / limits + delta
    executed = np.where(delta == 0., base, limits * np.clip(u, -1., 1.))
    return u, executed.astype(base.dtype)
