"""Render a v12 forward-step policy: render_v12.py policy.zip out.gif distance_mm [seed ...] (first step_success)."""
import sys, mujoco
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO
from train_v12 import make_env
from lift_v7_rules import VALIDATION_SEEDS
pol, out, dist = sys.argv[1], sys.argv[2], float(sys.argv[3])
seeds = [int(s) for s in sys.argv[4:]] or list(VALIDATION_SEEDS)
model = PPO.load(pol, device="cpu"); import os; env = make_env(strict_step=os.environ.get("STRICT") == "1"); env.set_distance(dist); font = ImageFont.load_default(size=15)
def run(seed, render):
    obs, _ = env.reset(seed=seed); t = env.task; r = mujoco.Renderer(t.m, width=640, height=450) if render else None
    frames, k, done, info = [], 0, False, {}
    while not done:
        a, _ = model.predict(obs, deterministic=True); obs, _, term, trunc, info = env.step(a); done = term or trunc
        if render and k % 3 == 0:
            r.update_scene(t.d, camera="profile"); fr = Image.fromarray(r.render()); dr = ImageDraw.Draw(fr)
            dr.rectangle((0, 0, fr.width, 50), fill="#18252b")
            dr.text((10, 6), f"t {k*.012:4.2f}s  caps L/R {t.caps[0]:4.0f}/{t.caps[1]:4.0f} N  shoes {t.shoes[0]:3.0f}/{t.shoes[1]:3.0f} N", font=font, fill="white")
            dr.text((10, 28), f"forward step, command {dist:.0f} mm, seed {seed}, pole moved {1000*info.get('forward_m',0):+.1f} mm", font=font, fill="#9fe0a0")
            frames.append(fr)
        k += 1
    return info, frames
for s in seeds:
    info, _ = run(s, False)
    print(s, "success", info.get("step_success"), "forward_mm", round(1000 * info.get("forward_m", 0), 1), "fell", info.get("fell"), flush=True)
    if info.get("step_success"):
        _, frames = run(s, True); frames[0].save(out, save_all=True, append_images=frames[1:], duration=36, loop=0); print("saved", len(frames)); break
