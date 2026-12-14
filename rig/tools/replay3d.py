"""3D replay of a recorded run in MuJoCo's interactive viewer (orbit with the mouse).

python rig/tools/replay3d.py                 # follow the newest *.qpos.npz under rig/walking (switches when a new one appears)
python rig/tools/replay3d.py path/run.qpos.npz

Mouse: left-drag rotate, right-drag pan, scroll zoom, double-click a body to track it.
Keys:  Space pause/resume, Right/Left step a frame while paused, Up/Down speed x2 / x0.5, Backspace restart, F toggle camera following the rider (off to pan freely).
A recording is an npz with `qpos` (frames x nq) and optionally `t` (seconds), `model` (xml path) and `caption`.
"""
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

RIG = Path(__file__).resolve().parents[1]
WALK = RIG / "walking"
DEFAULT_MODEL = RIG / "takeuma_v4.1.xml"

ctl = {"follow": True, "pause": False, "speed": 1.0, "step": 0, "restart": False, "source": "rl"}
SOURCES = ("rl", "any", "cpu", "gpu")


def key(code):
    if code == 32:
        ctl["pause"] = not ctl["pause"]
    elif code == 262:
        ctl["step"] += 1
    elif code == 263:
        ctl["step"] -= 1
    elif code == 265:
        ctl["speed"] = min(ctl["speed"] * 2, 8.)
    elif code == 264:
        ctl["speed"] = max(ctl["speed"] / 2, 1 / 16)
    elif code == 259:
        ctl["restart"] = True
    elif code == 70:
        ctl["follow"] = not ctl["follow"]
    elif code == 83:                                   # S: RL best -> newest of all -> CPU only -> GPU only
        ctl["source"] = SOURCES[(SOURCES.index(ctl["source"]) + 1) % len(SOURCES)]
        ctl["switch"] = True


def is_gpu(p):
    return "gpu-warp" in Path(p).parts


def newest():
    files = list(WALK.rglob("*.qpos.npz"))
    if ctl["source"] == "cpu":
        files = [f for f in files if not is_gpu(f)]
    elif ctl["source"] == "gpu":
        files = [f for f in files if is_gpu(f)]
    elif ctl["source"] == "rl":
        files = [WALK / "showcase" / "latest-best.qpos.npz"]
        files = [f for f in files if f.exists()]
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def load(path):
    z = np.load(path, allow_pickle=True)
    q = z["qpos"] if "qpos" in z else z["q"]
    t = z["t"] if "t" in z else np.arange(len(q)) * .012
    model = Path(str(z["model"])) if "model" in z else DEFAULT_MODEL
    cap = str(z["caption"]) if "caption" in z else ""
    return q, np.asarray(t, float), model, cap


def source_of(path):
    """Which pipeline produced the recording, from where it was saved."""
    parts = Path(path).parts
    if "showcase" in parts:
        return "RL best so far (trained on GPU, replayed in CPU MuJoCo)"
    if "rl-clock" in parts:
        return "RL training replay"
    if "gpu-warp" in parts:
        return "GPU search (best candidate, replayed in CPU MuJoCo)"
    return "CPU"


def overlay(v, path, cap, t_now, t_end):
    import textwrap
    rel = Path(path).relative_to(WALK) if Path(path).is_relative_to(WALK) else Path(path)
    mode = {"rl": "RL best", "any": "newest of all", "cpu": "CPU only", "gpu": "GPU only"}[ctl["source"]]
    lines = [f"SOURCE: {source_of(path)}   [S] switch: {mode}", f"file: {rel}", f"time {t_now:4.2f} / {t_end:4.2f} s   speed x{ctl['speed']:g}"
             + ("   PAUSED" if ctl["pause"] else "")]
    lines += textwrap.wrap(cap, 90)[:4]
    v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, "\n".join(lines), None))


def main():
    follow = len(sys.argv) < 2
    path = newest() if follow else Path(sys.argv[1])
    while path is None:
        print("waiting for a *.qpos.npz under", WALK, flush=True)
        time.sleep(3)
        path = newest()
    q, t, model_path, cap = load(path)
    m = mujoco.MjModel.from_xml_path(str(model_path))
    d = mujoco.MjData(m)
    print(f"playing {path}\n{cap}", flush=True)
    with mujoco.viewer.launch_passive(m, d, key_callback=key) as v:
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 3.6, -125, -10
        i, clock, last_check = 0, 0., time.time()
        wall = time.time()
        while v.is_running():
            now = time.time()
            dt, wall = now - wall, now
            if follow and (now - last_check > 3 or ctl.pop("switch", False)):
                last_check = now
                p = newest()
                if p is not None and p != path:
                    path = p
                    q, t, _, cap = load(path)
                    i, clock = 0, 0.
                    print(f"\nswitched to {path}\n{cap}", flush=True)
            if ctl["restart"]:
                i, clock, ctl["restart"] = 0, 0., False
            if ctl["pause"]:
                if ctl["step"]:
                    i = int(np.clip(i + ctl["step"], 0, len(q) - 1))
                    clock, ctl["step"] = t[i] - t[0], 0
            else:
                clock += dt * ctl["speed"]
                if clock > t[-1] - t[0] + 1.0:        # 1 s hold on the last frame, then loop
                    clock = 0.
                i = int(np.searchsorted(t - t[0], clock, side="right") - 1)
                i = int(np.clip(i, 0, len(q) - 1))
            d.qpos[:] = q[i]
            mujoco.mj_forward(m, d)
            overlay(v, path, cap, t[i] - t[0], t[-1] - t[0])
            if ctl["follow"] and v.cam.type == 0:
                v.cam.lookat[:] = [d.subtree_com[1, 0], d.subtree_com[1, 1], .95]
            v.sync()
            time.sleep(1 / 120)


if __name__ == "__main__":
    main()
