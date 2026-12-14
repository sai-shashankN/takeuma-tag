"""Diagnose and test full transfer following right-cap touchdown."""
import argparse
import json
from dataclasses import replace

import mujoco
import numpy as np
from mujoco import rollout

from review_v4 import HERE, write_json
from step_mpc import N_WORKERS, Teacher, planning_model
from step_part2 import open_inputs
from step_ref import SEEDS, TICK, StepShape, make_reference
from step_transfer import OUT as PART3, cap_metrics, floor_support, run

OUT = HERE/"step-part4"


def pitch(mat):
    return float(np.rad2deg(np.arctan2(mat[2], mat[8])))


def hold(table, seconds=1.):
    n = int(np.ceil(seconds/TICK))
    grown = {}
    for k, a in table.items():
        if k in ("actuator_names", "model_sha256", "smoothed_knots"):
            grown[k] = a
        elif k == "t":
            grown[k] = np.r_[a, a[-1]+TICK*np.arange(1,n+1)]
        else:
            tail = np.repeat(a[-1:], n, axis=0)
            if k == "v":
                tail[:] = 0.
            grown[k] = np.concatenate((a,tail))
    return grown


class Trace:
    def __init__(self, ref, table):
        self.table = table
        self.nominal = mujoco.MjData(ref.m)
        self.rows = []

    def __call__(self, ref, d, index, contact):
        m, expected = ref.m, self.nominal
        expected.qpos[:] = self.table["q"][index+1]
        mujoco.mj_forward(m, expected)
        tips, _ = cap_metrics(ref, d, d.qvel)
        desired, _ = cap_metrics(ref, expected, expected.qvel)
        shoes,caps,_ = ref.rig.loads()
        com, cop, _ = floor_support(ref,d,tips,caps)
        com_ref = expected.subtree_com[ref.rider,:2]
        fraction = lambda p,s: float((p[1]-s[0,1])/(s[1,1]-s[0,1]))
        delta = np.abs(d.ctrl-d.qpos[ref.rig.qadr])
        top = np.argsort(delta)[-6:][::-1]
        joints = {m.actuator(i).name: dict(target=float(d.ctrl[i]), actual=float(d.qpos[ref.rig.qadr[i]]),
                                          torque=float(d.actuator_force[i]), limit=float(ref.flim[i])) for i in top}
        self.rows.append(dict(t=float(d.time), contact_s=contact[0] if contact else None,
                              phase=str(self.table["phase"][index]), caps_N=caps.tolist(), shoes_N=shoes.tolist(),
                              cap_xyz_m=tips.tolist(), target_cap_xyz_m=desired.tolist(),
                              com_xy_m=com.tolist(), com_ref_xy_m=com_ref.tolist(),
                              com_x_relative_caps_mm=(1000*(com[0]-tips[:,0])).tolist(),
                              com_ref_x_relative_caps_mm=(1000*(com_ref[0]-desired[:,0])).tolist(),
                              com_ref_fraction_x=float((com_ref[0]-desired[0,0])/(desired[1,0]-desired[0,0]))
                              if abs(desired[1,0]-desired[0,0])>.02 else None,
                              com_right_fraction_y=fraction(com,tips), com_ref_right_fraction_y=fraction(com_ref,desired),
                              com_right_fraction_xy=float((com-tips[0,:2])@(tips[1,:2]-tips[0,:2])/
                                                          np.sum((tips[1,:2]-tips[0,:2])**2)),
                              torso_pitch_deg=pitch(d.xmat[ref.rider]), torso_ref_pitch_deg=pitch(expected.xmat[ref.rider]),
                              pole_pitch_deg=pitch(d.xmat[ref.pole[1]]),
                              right_palm_xyz_m=d.site("right_palm").xpos.tolist(),
                              saturated=[m.actuator(i).name for i in np.flatnonzero(
                                  np.abs(d.actuator_force) >= .999*ref.flim)],
                              cop_xy_m=cop.tolist() if cop is not None else None, joints=joints, q=d.qpos.tolist()))


def metrics(result, rows):
    after = [r for r in rows if r["contact_s"] is not None]
    if not after:
        return dict(complete=False)
    unload = next((i for i,r in enumerate(after) if r["t"] >= result["touchdown_s"]+.08 and
                   r["caps_N"][1]<10.), None)
    tail = [r for r in rows if r["t"] >= rows[-1]["t"]-.30+1e-8]
    min_load = min(r["caps_N"][1] for r in tail)
    complete = (not result["fell"] and result["touchdown_error_mm"] <= 30. and result["slip_mm"] <= 20.
                and len(tail)>=25 and min_load >=150.)
    return dict(complete=bool(complete), peak_com_fraction=max(r["com_right_fraction_y"] for r in after),
                pitch_max=max(r["torso_pitch_deg"] for r in after), pitch_min=min(r["torso_pitch_deg"] for r in after),
                pitch_first=after[0]["torso_pitch_deg"], pitch_end=after[-1]["torso_pitch_deg"],
                unload_window=after[max(0,unload-3):unload+2] if unload is not None else [],
                final_300ms_min_cap_N=min_load)


def evaluate(ref, table, seeds, teacher=False, preload=True, extended=False):
    cases=[]
    model=planning_model(ref) if teacher else None
    runner=rollout.Rollout(nthread=N_WORKERS) if teacher else None
    scratch=[mujoco.MjData(model) for _ in range(N_WORKERS)] if teacher else None
    try:
        for seed in seeds:
            trace=Trace(ref,table)
            policy=Teacher(ref,table,1700+seed,runner,model,scratch,{"preload":preload},
                           sustained_transfer=extended) if teacher else None
            result, _, _ = run(ref,table,seed,preload=preload,collect=False,teacher=policy,sample=trace)
            cases.append(dict(result=result, metrics=metrics(result,trace.rows), trace=trace.rows,
                              plans=policy.logs if policy else []))
    finally:
        if runner is not None:
            runner.close()
    return cases


def compact(cases):
    def med(xs):
        return float(np.median(xs)) if xs else None
    return dict(full=sum(x["metrics"]["complete"] for x in cases), total=len(cases),
                falls=sum(x["result"]["fell"] for x in cases),
                contact=sum(x["result"]["touchdown_s"] is not None for x in cases),
                touchdown_mm=med([x["result"]["touchdown_error_mm"] for x in cases
                                  if x["result"]["touchdown_error_mm"] is not None]),
                end_cap_N=med([x["result"]["end_cap_N"] for x in cases]),
                peak_com=med([x["metrics"]["peak_com_fraction"] for x in cases if "peak_com_fraction" in x["metrics"]]),
                min_tail_load_N=med([x["metrics"]["final_300ms_min_cap_N"] for x in cases
                                    if "final_300ms_min_cap_N" in x["metrics"]]))


def diagnosis(ref, table):
    previous=json.loads((PART3/"preload.json").read_text())
    seeds=[x["seed"] for x in previous["cases"] if not x["fell"]]
    out={}
    for name, options in (("base",{}),("teacher",{"teacher":True}),("no_preload",{"preload":False}),
                          ("base_extended",{})):
        cases=evaluate(ref,hold(table) if name=="base_extended" else table,seeds,**options)
        out[name]=dict(summary=compact(cases),cases=cases)
        print(name,out[name]["summary"], flush=True)
    write_json(OUT/"diagnosis.json",out)


def render(ref, trace, path):
    from PIL import Image, ImageDraw
    data = mujoco.MjData(ref.m)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:], camera.distance, camera.azimuth, camera.elevation = [.12, 0., .88], 3.1, -110., -8.
    frames = []
    with mujoco.Renderer(ref.m,width=540,height=540) as renderer:
        for row in trace[::3]:
            data.qpos[:] = row["q"]
            mujoco.mj_forward(ref.m,data)
            renderer.update_scene(data,camera=camera)
            frame = Image.fromarray(renderer.render())
            ImageDraw.Draw(frame).text((10,10), f'{row["t"]:.2f} s   right cap {row["caps_N"][1]:.0f} N', fill="white")
            frames.append(frame)
    frames[0].save(path,save_all=True,append_images=frames[1:],duration=36,loop=0)


def repair(ref):
    inputs = json.loads((HERE/"step-part2"/"repair.json").read_text())
    shape = StepShape(**inputs["screened"]["touch_press"]["shape"])
    shape = replace(shape,swing_pre_shift=.28,transfer_y=-.25)
    variants = {
        "forward": dict(transfer_x=.17, transfer_y=-.45, forward_pitch_deg=4., carry_com_forward=True),
        "forward_later": dict(transfer_x=.177, transfer_y=-.52, forward_pitch_deg=5., carry_com_forward=True,
                              phase_ends=(60,70,120,137,224)),
        "forward_press": dict(transfer_x=.167, transfer_y=-.55, forward_pitch_deg=4., carry_com_forward=True,
                              touchdown_press=.013, press=.019, touchdown_shoe=195., transfer_shoe=355.),
        "forward_both": dict(transfer_x=.173, transfer_y=-.58, forward_pitch_deg=5., carry_com_forward=True,
                             swing_pre_shift=.40, phase_ends=(60,70,120,137,214)),
    }
    findings, tables = {}, {}
    for name, options in variants.items():
        table = hold(make_reference(ref,replace(shape,**options)))
        tables[name] = table
        cases = evaluate(ref,table,(101,102,103))
        row = cases[0]["trace"][-1]
        score = compact(cases)
        findings[name] = dict(summary=score, reference_end={k:row[k] for k in (
            "com_ref_fraction_x","com_ref_right_fraction_y","torso_ref_pitch_deg")})
        print(name, findings[name], flush=True)
    def rank(result):
        return (result["full"],result["contact"],-result["falls"],result["min_tail_load_N"] or 0.,
                -(result["touchdown_mm"] or 500.))
    chosen = max(findings,key=lambda name:rank(findings[name]["summary"]))
    write_json(OUT/"screen.json",dict(selected=chosen,variants=findings))
    table = tables[chosen]
    np.savez_compressed(OUT/"forward-reference.npz",**table)
    results = {}
    for mode, flags in (("base",{}),("teacher",{"teacher":True,"extended":True})):
        cases = evaluate(ref,table,SEEDS,**flags)
        score = compact(cases)
        results[mode] = score
        write_json(OUT/f"{mode}.json",dict(summary=score,cases=cases))
        print(mode,score,flush=True)
        success = next((case for case in cases if case["metrics"]["complete"]),None)
        if success:
            render(ref,success["trace"],OUT/f"{mode}-success.gif")
    write_json(OUT/"summary.json",dict(selected=chosen,**results))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["diagnose","repair"])
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    ref,*_=open_inputs()
    table=dict(np.load(PART3/"teacher-reference.npz"))
    if args.stage=="diagnose":
        diagnosis(ref,table)
    else:
        repair(ref)


if __name__=="__main__":
    main()
