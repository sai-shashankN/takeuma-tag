"""Render a trained PPO lift policy to a GIF: python render_policy.py model.zip out.gif [seed]"""
import sys
import mujoco, numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO
import os
from lift_env import LiftEnvV2, LiftEnvV3

model = PPO.load(sys.argv[1], device="cpu"); import lift_env as _e; env = getattr(_e, "LiftEnv" + os.environ.get("LIFT_VERSION", "v2").upper())(); seed = int(sys.argv[3]) if len(sys.argv) > 3 else 701
obs, _ = env.reset(seed=seed); t = env.task; m, d = t.m, t.d
r = mujoco.Renderer(m, width=640, height=450); font = ImageFont.load_default(size=15); frames = []; k = 0; done = False
while not done:
    a, _ = model.predict(obs, deterministic=True); obs, rew, term, trunc, info = env.step(a); done = term or trunc
    if k % 4 == 0:
        r.update_scene(d, camera="profile"); fr = Image.fromarray(r.render()); dr = ImageDraw.Draw(fr)
        dr.rectangle((0, 0, fr.width, 28), fill="#18252b")
        dr.text((10, 6), f"t {k * .012:4.2f}s  caps L/R {t.caps[0]:.0f}/{t.caps[1]:.0f} N  right shoe {t.shoes[1]:.0f} N  RL policy",
                font=font, fill="white"); frames.append(fr)
    k += 1
frames[0].save(sys.argv[2], save_all=True, append_images=frames[1:], duration=48, loop=0)
print("frames", len(frames), "ticks", k)
