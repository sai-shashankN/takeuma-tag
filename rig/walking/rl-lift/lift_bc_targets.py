"""Control-unit labels and checkpoint provenance for v8 imitation."""

import json
from zipfile import ZipFile

import numpy as np

from lift_task_v8 import encode_motor_action, policy_digest


def motor_targets(applied_ctrl, bias_ctrl, limits):
    """Encode the teacher command about the bias; retain the old linear label for diagnostics."""
    raw = (applied_ctrl - bias_ctrl) / limits
    return encode_motor_action(applied_ctrl / limits, np.clip(bias_ctrl / limits, -1., 1.)), raw


def read_bc_provenance(checkpoint, bias_profile, teacher=None):
    with ZipFile(checkpoint) as archive:
        provenance = json.loads(archive.read("data")).get("v8_bc_provenance")
    if not isinstance(provenance, dict) or provenance.get("schema") != 2:
        raise ValueError("v8 PPO and BC comparison require a new checkpoint produced by bc_v8.py")
    if provenance.get("bias_sha256") != policy_digest(bias_profile):
        raise ValueError("the BC checkpoint was trained with a different v8 bias profile")
    if teacher is not None and provenance.get("teacher_sha256") != policy_digest(teacher):
        raise ValueError("the BC checkpoint was cloned from a different teacher")
    return provenance
