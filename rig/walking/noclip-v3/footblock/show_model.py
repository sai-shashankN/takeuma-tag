"""Show the v3 footrest-block model in its mount pose, without simulating anything.

    python rig/walking/noclip-v3/footblock/show_model.py            # interactive MuJoCo viewer (frozen pose)
    python rig/walking/noclip-v3/footblock/show_model.py --stills   # write side/front/close-up PNGs next to this file
"""
import sys, time
from pathlib import Path
import mujoco
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import standing_reset as sr

rig = sr.Standing(); m, d = rig.model, rig.data
d.qpos[:] = rig.initial
mujoco.mj_forward(m, d)
here = Path(__file__).parent
if "--stills" in sys.argv:
    from PIL import Image
    r = mujoco.Renderer(m, width=640, height=640)
    for name, look, dist, az, el in (("side", [.1, 0, .85], 2.9, -90, -5), ("front", [.1, 0, .85], 2.9, 180, -5),
                                     ("three-quarter", [.1, 0, .85], 2.9, -140, -12), ("feet-close-up", [.0, .17, .5], .9, -125, -25)):
        cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = look; cam.distance, cam.azimuth, cam.elevation = dist, az, el
        r.update_scene(d, camera=cam); Image.fromarray(r.render()).save(here / f"model-{name}.png")
    print("written to", here)
else:
    import mujoco.viewer
    with mujoco.viewer.launch_passive(m, d) as v:  # no physics stepping: the pose stays frozen
        while v.is_running():
            v.sync(); time.sleep(.05)
