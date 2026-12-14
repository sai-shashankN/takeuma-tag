"""Validate the Takeuma batched IK against the frozen CPU controller.

Run with OMP_NUM_THREADS=4. CUDA is tested when available. CPU parity and
benchmarks still run when the process cannot initialize CUDA.
"""

import argparse
from contextlib import contextmanager
from dataclasses import fields
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "4")

import mink
import mujoco
import numpy as np
import torch
from mink.tasks import frame_task, relative_frame_task

from batch_ik import BatchIK, DAMPING, IKTargets, TICK

HERE = Path(__file__).resolve().parent
RIG = HERE.parents[1]
TOL = 1e-6


def load_snapshot(name, module_name):
    path = HERE / "spec" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def scratch_directory():
    original = Path.cwd()
    with TemporaryDirectory(prefix="takeuma-ik-") as scratch:
        os.chdir(scratch)
        try:
            yield
        finally:
            os.chdir(original)


def open_spec():
    sys.path[:0] = [str(HERE.parent / "v4"), str(RIG)]
    load_snapshot("step_ref", "step_ref")
    snapshot = load_snapshot("step_event", "takeuma_step_event_snapshot")
    assert snapshot.TICK == TICK
    # open_strapped uses HERE for the mount path. Point it at the frozen mount.
    snapshot.HERE = HERE / "spec"
    snapshot.STRAPPED_MODEL = RIG / "takeuma_v4.2.xml"
    return snapshot, snapshot.open_strapped()


def controller_targets(tasks, constraints):
    com, torso, posture, *poles = tasks
    return IKTargets(
        com.target_com.copy(), torso.transform_target_to_world.rotation().as_matrix(),
        posture.target_q.copy(),
        np.stack([pole.transform_target_to_world.rotation().as_matrix() for pole in poles]),
        np.stack([cap.target.copy() for cap in constraints[:2]]),
    )


def record_rollout(snapshot, ref):
    recorded = []
    solve_ik = mink.solve_ik

    def log_solve(cfg, tasks, *args, **kwargs):
        recorded.append((cfg.q.copy(), controller_targets(tasks, kwargs["constraints"])))
        return solve_ik(cfg, tasks, *args, **kwargs)

    with patch.object(mink, "solve_ik", log_solve):
        result, trace = snapshot.simulate(ref, snapshot.STRAPPED_INITIAL, 101, record=True)
    if not recorded or not trace:
        raise RuntimeError("CPU rollout did not record any IK inputs")
    print(f"Snapshot rollout seed 101: {len(recorded)} IK ticks, {len(trace)} physics samples, "
          f"{result['ik_failures']} QP failures, end {result['end_s']:.3f} s.")
    return recorded


class MinkReference:
    def __init__(self, snapshot, ref):
        ctrl = snapshot.StrappedController(ref, snapshot.STRAPPED_INITIAL, True)
        self.cfg = ctrl.cfg
        self.tasks = [ctrl.com, ctrl.torso, ctrl.posture, *ctrl.poles]
        self.constraints = [*ctrl.caps, *ctrl.seats]
        self.limits = ctrl.limits

    def set_problem(self, q, targets):
        self.cfg.update(q)
        com, torso, posture, *poles = self.tasks
        com.set_target(targets.com_target)
        posture.set_target(targets.posture_q)
        for task, rotation in zip([torso, *poles], [targets.torso_rotation, *targets.pole_rotations]):
            task.set_target(mink.SE3.from_rotation(mink.SO3.from_matrix(rotation)))
        for cap, point in zip(self.constraints[:2], targets.cap_targets):
            cap.target = point

    def solve(self, q, targets):
        self.set_problem(q, targets)
        dq = np.zeros(self.cfg.nv)
        try:
            v = mink.solve_ik(self.cfg, self.tasks, TICK, "daqp", damping=DAMPING,
                              constraints=self.constraints, limits=self.limits)
        except mink.NoSolutionFound:
            return q.copy(), dq, True, np.zeros(len(self.limits[0].indices), dtype=int)
        dq = v * TICK
        scale = max(1., np.max(np.abs(v[6:])) / 6.)
        q_new = self.cfg.integrate(v / scale, TICK)
        limits = self.limits[0]
        step = dq[limits.indices]
        bound = limits.compute_qp_inequalities(self.cfg, TICK).h.reshape(2, -1)
        active = np.isclose(step, bound[0], rtol=0, atol=1e-7).astype(int)
        active -= np.isclose(-step, bound[1], rtol=0, atol=1e-7)
        return q_new, dq, False, active


def validation_states(ref, recorded, reference):
    rng = np.random.default_rng(2026)
    samples = [("mount", ref.q0.copy(), recorded[0][1])]
    for i in range(128):
        q, targets = recorded[(7 * i) % len(recorded)]
        q = q.copy()
        mujoco.mj_integratePos(ref.m, q, rng.normal(0., 0.002 if i % 2 else 0.012, ref.m.nv), 1.)
        samples.append((f"perturbed-{i}", q, targets))

    # Probe both directions at every hinge limit. Use caps from the current pose
    # and shift posture past the tested bound to provoke a bound-constrained step.
    # Seats retain the actual mount targets, so some extreme poses are infeasible.
    limit = reference.limits[0]
    for index in range(len(limit.indices)):
        dof = limit.indices[index]
        joint = ref.m.dof_jntid[dof]
        adr = ref.m.jnt_qposadr[joint]
        for side, sign in (("lower", -1), ("upper", 1)):
            q = ref.q0.copy()
            q[adr] = (limit.lower if sign < 0 else limit.upper)[adr] - sign * 0.001
            reference.cfg.update(q)
            d = reference.cfg.data
            posture = q.copy()
            posture[adr] += sign * 0.3
            targets = IKTargets(d.subtree_com[1].copy(), d.xmat[ref.rider].reshape(3, 3).copy(),
                                posture, d.xmat[ref.pole].reshape(2, 3, 3).copy(),
                                d.geom_xpos[ref.tip].copy())
            samples.append((f"{ref.m.joint(joint).name}-{side}", q, targets))
    # Make a cap displacement that a near-limit leg cannot follow with local motion.
    # An exact rank-deficient, inconsistent QP is checked separately below.
    return samples + [(f"rollout-{i}", q, targets) for i, (q, targets) in enumerate(recorded)]


def tensor_targets(targets, device, dtype):
    return IKTargets(*(torch.as_tensor(np.stack([getattr(t, f.name) for t in targets]),
                                      dtype=dtype, device=device) for f in fields(IKTargets)))


def report_error(label, values):
    values = np.abs(values)
    print(f"{label}: max {values.max():.3e}, median {np.median(values):.3e}.")


def compare(solver, states, expected, cpu, device):
    labels, q, targets = zip(*states)
    dtype = solver.eye.dtype
    qs = torch.as_tensor(np.stack(q), device=device, dtype=dtype)
    qt, _, ft, info = solver.step(qs, tensor_targets(targets, device, dtype))
    config = qt.cpu().numpy()
    dq = info["delta_q"].cpu().numpy()
    failed = ft.cpu().numpy()
    active = info["active_limits"].cpu().numpy()
    ref_q, ref_dq, ref_failed, ref_active = (np.asarray(x) for x in zip(*expected))
    print(f"{device} one-step comparison: {len(q)} states, failures torch/Mink "
          f"{failed.sum()}/{ref_failed.sum()}, active bounds torch/Mink "
          f"{np.count_nonzero(active)}/{np.count_nonzero(ref_active)} "
          f"across {(active != 0).any(1).sum()}/{(ref_active != 0).any(1).sum()} states.")
    print(f"{device} active-set disagreements on jointly solved states: "
          f"{np.sum((active != ref_active).any(1) & ~failed & ~ref_failed)}.")
    both = ~failed & ~ref_failed
    report_error("  delta_q component error", dq[both] - ref_dq[both])
    report_error("  integrated qpos component error", config[both] - ref_q[both])
    q_error = solver.kin.difference(torch.as_tensor(ref_q, device=device, dtype=dtype), qt).cpu().numpy()
    report_error("  integrated tangent error", q_error[both])

    errors = np.maximum.reduce((np.abs(dq - ref_dq).max(1), np.abs(config - ref_q).max(1),
                                np.abs(q_error).max(1)))
    mismatch = np.flatnonzero((both & (errors > TOL)) | (failed != ref_failed))
    print(f"  states over {TOL:g} or with different failure status: {len(mismatch)}.")
    for i in mismatch:
        cpu.set_problem(q[i], targets[i])
        problem = mink.build_ik(cpu.cfg, cpu.tasks, TICK, damping=DAMPING,
                                constraints=cpu.constraints, limits=cpu.limits)
        sigma = np.linalg.svd(problem.A, compute_uv=False)
        violation = max(np.max(np.abs(problem.A @ ref_dq[i] - problem.b)),
                        np.max(problem.G @ ref_dq[i] - problem.h))
        torch_residual = info["equality_error"][i].item()
        print(f"    {labels[i]} (world {i}): torch/Mink failed {failed[i]}/{ref_failed[i]}, "
              f"max difference {errors[i]:.3e}, equality sigma_min {sigma[-1]:.3e}, "
              f"Mink max constraint residual {violation:.3e}, torch equality residual "
              f"{torch_residual:.3e}.")
    assert np.array_equal(config[failed], qs.cpu().numpy()[failed])
    return len(mismatch)


def closed_loop(solver, ref, cpu, recorded, device):
    q_ref = recorded[0][0].copy()
    dtype = solver.eye.dtype
    q = torch.as_tensor(q_ref[None], device=device, dtype=dtype)
    targets = tensor_targets([target for _, target in recorded], device, dtype)
    trajectory = []
    ref_trajectory = []
    failures, ref_failures = [], []
    for i, (_, target) in enumerate(recorded):
        q_ref, _, failed_ref, _ = cpu.solve(q_ref, target)
        one = IKTargets(*(getattr(targets, f.name)[i:i+1] for f in fields(IKTargets)))
        q, _, failed, _ = solver.step(q, one)
        trajectory.append(q)
        ref_trajectory.append(q_ref)
        failures.append(failed)
        ref_failures.append(failed_ref)
    qr = torch.as_tensor(np.stack(ref_trajectory), device=device, dtype=dtype)
    q = torch.cat(trajectory)
    drift = solver.kin.difference(qr, q).cpu().numpy()
    print(f"{device} independent IK replay: {len(drift)} ticks, torch/Mink failures "
          f"{torch.cat(failures).sum().item()}/{sum(ref_failures)}.")
    report_error("  tangent drift across all ticks", drift)
    report_error("  final tangent drift", drift[-1])
    report_error("  hinge drift across all ticks", drift[:, 6:])


def check_rank_deficiency(solver):
    a = solver.eye[None, :2].repeat(2, 1, 1)
    a[:, 1] = a[:, 0]
    b = solver.eye.new_tensor([[0.01, 0.01], [0.01, 0.02]])
    bound = solver.eye.new_full((2, len(solver.limit_d)), 1.)
    dq, failed, _, _ = solver._solve(solver.eye.expand(2, -1, -1), torch.zeros_like(a[:, 0]),
                                      a, b, -bound, bound)
    assert failed.tolist() == [False, True]
    assert abs(dq[0, 0].item() - 0.01) < (2e-6 if solver.eye.dtype == torch.float32 else 1e-9)
    print("Rank-deficiency check: redundant rows solved, inconsistent rows rejected.")


def benchmark(solver, recorded, device):
    timings = []
    dtype = solver.eye.dtype
    for n in (1024, 4096, 8192):
        mixed = [recorded[i % len(recorded)] for i in range(n)]
        q, targets = zip(*mixed)
        q = torch.as_tensor(np.stack(q), device=device, dtype=dtype)
        targets = tensor_targets(targets, device, dtype)
        for _ in range(3):
            solver.step(q, targets)
        if device == "cuda":
            torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(8):
            solver.step(q, targets)
        if device == "cuda":
            torch.cuda.synchronize()
        timings.append((perf_counter() - start) * 1000. / 8)
    print(f"{device} batched IK ms/tick (N=1024, 4096, 8192): "
          + ", ".join(f"{value:.3f}" for value in timings))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision", choices=("fp64", "fp32"), default="fp64")
    args = parser.parse_args()
    dtype = torch.float32 if args.precision == "fp32" else torch.float64
    torch.set_num_threads(4)
    print(f"torch {torch.__version__}, MuJoCo {mujoco.__version__}, "
          f"Mink native frame/relative frame: {frame_task._native is not None}/"
          f"{relative_frame_task._native is not None}.")
    with scratch_directory():
        snapshot, ref = open_spec()
        recorded = record_rollout(snapshot, ref)
        cpu = MinkReference(snapshot, ref)
        states = validation_states(ref, recorded, cpu)
        expected = [cpu.solve(q, t) for _, q, t in states]
        cuda = torch.cuda.is_available()
        if not cuda:
            print("CUDA unavailable: GPU parity, replay, and ms/tick at 1024/4096/8192 could not run.")
        devices = ("cpu", "cuda") if cuda else ("cpu",)
        if dtype == torch.float32:
            if not cuda:
                raise RuntimeError("float32 Warp validation requires CUDA")
            devices = ("cuda",)
        for device in devices:
            solver = BatchIK(ref.m, ref.d, device=device, dtype=dtype)
            check_rank_deficiency(solver)
            compare(solver, states, expected, cpu, device)
            closed_loop(solver, ref, cpu, recorded, device)
            benchmark(solver, recorded, device)


if __name__ == "__main__":
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        main()
    for message in sorted({str(w.message) for w in caught}):
        print(f"Reference warning: {message}")
