"""render_v4.py policy.zip|zero stage seed out.gif"""
import sys, numpy as np, mujoco
from PIL import Image, ImageDraw
from stable_baselines3 import PPO
from v4_env import V4LiftEnv
pol, stage, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
model = PPO.load(pol, device="cpu") if pol != "zero" else None
env = V4LiftEnv(stage=stage, evaluation=True); m = env.m
obs, _ = env.reset(seed=seed); frames = []; done = False; k = 0
with mujoco.Renderer(m, width=420, height=420) as r:
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0., 0., .85], 3.3, 160, -8
    while not done:
        a = model.predict(obs, deterministic=True)[0] if model else np.zeros(m.nu)
        obs, rew, te, tr, info = env.step(a); done = te or tr; k += 1
        if k % 3 == 0 or done:
            r.update_scene(env.d, camera=cam); im = Image.fromarray(r.render()); dr = ImageDraw.Draw(im)
            yaw = np.degrees(env.yaw() - env.yaw0)
            dr.text((8, 8), f"v4 stage {stage}  {env.phase}  t={env.t:.2f}s", fill=(255, 255, 255))
            dr.text((8, 24), f"caps L/R {env.caps[0]:.0f}/{env.caps[1]:.0f} N  shoe R {env.shoes[1]:.0f} N  twist {yaw:+.0f} deg", fill=(255, 255, 255))
            frames.append(im)
frames += [frames[-1]] * 20
frames[0].save(out, save_all=True, append_images=frames[1:], duration=36, loop=0)
print(out, len(frames), "frames", "success" if info["success"] else "fail", "fell" if info["fell"] else "", f"land {info['land_err_mm']:.0f} mm")
