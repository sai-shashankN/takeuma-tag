"""Render the v3 (no clipping) model standing under an LQR controller: a wide view and a close-up of the feet."""
import math, sys
from pathlib import Path
import mujoco, numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from continuous_train import read
from standing_lqr import LqrStanding

controller, out, seconds = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
rig = LqrStanding(read(controller))
m, d = rig.model, rig.data
mujoco.mj_resetData(m, d); d.qpos[:] = rig.initial; mujoco.mj_forward(m, d)
shafts = [i for i in range(m.ngeom) if m.geom_contype[i] == 32]
font = ImageFont.load_default(size=16)
wide, close = mujoco.MjvCamera(), mujoco.MjvCamera()
for cam, look, dist, az, el in ((wide, [.06, 0, .8], 3.4, -150, -6), (close, [.15, 0, .55], 1.3, -125, -18)):
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE; cam.lookat[:] = look
    cam.distance, cam.azimuth, cam.elevation = dist, az, el
renderer = mujoco.Renderer(m, width=480, height=420)
frames, next_frame = [], 0.
for tick in range(round(seconds / m.opt.timestep)):
    if tick % 6 == 0:
        rig.targets(None)
    mujoco.mj_step(m, d)
    if d.time >= next_frame:
        next_frame += 1 / 20
        touching = sorted({mujoco.mj_id2name(m, 1, m.geom_bodyid[c.geom2 if c.geom1 in shafts else c.geom1])
                           for c in d.contact[:d.ncon] if c.geom1 in shafts or c.geom2 in shafts})
        images = []
        for cam in (wide, close):
            renderer.update_scene(d, camera=cam); images.append(Image.fromarray(renderer.render()))
        frame = Image.new("RGB", (960, 460), "#17221e")
        frame.paste(images[0], (0, 40)); frame.paste(images[1], (480, 40))
        lean = math.degrees(math.acos(min(1., d.xmat[rig.body, 8])))
        ImageDraw.Draw(frame).text((12, 10), f"v3 model, stilts collide with legs and feet   {d.time:4.2f} s   lean {lean:4.1f} deg   "
                                   f"shaft contacts: {', '.join(touching) or 'none'}", font=font, fill="#edf0e7")
        frames.append(frame)
    if not np.isfinite(d.qpos).all() or math.degrees(math.acos(min(1., d.xmat[rig.body, 8]))) > 38:
        break
renderer.close()
frames[0].save(out, save_all=True, append_images=frames[1:], duration=50, loop=0)
print("frames", len(frames), "end", round(d.time, 3))
