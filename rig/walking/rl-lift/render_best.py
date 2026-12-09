"""Render frozen v6 (v8i-exact) on the v9 eval env at a hold goal; picks the first seed with a full success.
usage: render_best.py policy.zip out.gif goal [seed ...]"""
import sys, mujoco, numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO
from lift_v9_env import evaluation_env
pol, out, goal = sys.argv[1], sys.argv[2], float(sys.argv[3]); seeds = [int(s) for s in sys.argv[4:]] or list(range(2701, 2821))
model = PPO.load(pol, device="cpu"); env = evaluation_env("rig/walking/rl-lift/lift-bias-v8-raw.json")
def run(seed, render):
    env.assign_cases([seed], goal); obs, _ = env.reset(); t = env.task; frames = []; k = 0; info = {}; done = False
    r = mujoco.Renderer(t.m, width=640, height=450) if render else None; font = ImageFont.load_default(size=15)
    while not done:
        a, _ = model.predict(obs, deterministic=True); obs, rew, term, trunc, info = env.step(a); done = term or trunc
        if render and k % 3 == 0:
            r.update_scene(t.d, camera="profile"); fr = Image.fromarray(r.render()); dr = ImageDraw.Draw(fr)
            dr.rectangle((0, 0, fr.width, 50), fill="#18252b")
            dr.text((10, 6), f"t {k*.012:4.2f}s  phase {t.phase:<6} caps L/R {t.caps[0]:4.0f}/{t.caps[1]:4.0f} N  shoes {t.shoes[0]:3.0f}/{t.shoes[1]:3.0f} N", font=font, fill="white")
            dr.text((10, 28), f"seeded hold {t.seated_hold_ticks*.012:4.2f}s  best {t.best_hold_ticks*.012:4.2f}s / goal {goal:.2f}s   v6 policy, seed {seed}", font=font, fill="#9fe0a0")
            frames.append(fr)
        k += 1
    return info, t, frames
for s in seeds:
    info, t, _ = run(s, False)
    ok = info.get("success") or info.get("is_success") or info.get("full")
    print(s, {k: v for k, v in info.items() if not hasattr(v, "__len__")}, "best", t.best_hold_ticks * .012, flush=True)
    if ok:
        _, _, frames = run(s, True)
        frames[0].save(out, save_all=True, append_images=frames[1:], duration=36, loop=0); print("saved", out, len(frames)); break
