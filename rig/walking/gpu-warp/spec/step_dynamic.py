"""Velocity, load-transfer, and dynamic-reference trials for v4.1."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from review_v4 import HERE, write_json
from step_part2 import open_inputs, point_jac
from step_part4 import Trace, evaluate, hold, pitch, render
from step_ref import SEEDS, TICK
from step_transfer import OUT as PART3, run

OUT = HERE/"step-part5"
OMEGA = np.sqrt(9.81/1.2)


def com_state(ref, data):
    com = data.subtree_com[ref.rider].copy()
    jac = np.empty((3,ref.m.nv))
    mujoco.mj_jacSubtreeCom(ref.m,data,jac,ref.rider)
    return com, jac@data.qvel


def torque_control(ref, data, tau):
    damping = ref.m.actuator_biasprm[:,2]*data.qvel[ref.act_dof]
    tau = np.clip(tau,-ref.flim,ref.flim)
    return np.clip(data.qpos[ref.rig.qadr]+(tau-damping)/ref.kp,ref.rig.lo,ref.rig.hi)


def capture_audit():
    prior = json.loads((HERE/"step-part4"/"diagnosis.json").read_text())
    audit = {}
    for name in ("base","teacher","base_extended"):
        cases = []
        for case in prior[name]["cases"]:
            rows = case["trace"]
            t = np.array([r["t"] for r in rows])
            x = np.array([r["com_xy_m"][0] for r in rows])
            target = np.array([r["cap_xyz_m"][1][0] for r in rows])
            td = case["result"]["touchdown_s"]
            i = int(np.searchsorted(t,td-1e-9))
            v = np.gradient(x,t)
            xi = x+v/OMEGA
            cases.append(dict(seed=case["result"]["seed"], time_s=t.tolist(), com_x=x.tolist(),
                              velocity_x=v.tolist(), capture_x=xi.tolist(), cap_x=target.tolist(),
                              touchdown_sample_s=float(t[i]), touchdown_v=float(v[i]),
                              touchdown_delta_mm=float(1000*(xi[i]-target[i])),
                              max_after_touch_delta_mm=float(1000*np.max(xi[i:]-target[i:]))))
        audit[name] = cases
    return audit


def load_ramp(ref, table, touchdown_state, idx):
    m = ref.m
    d = mujoco.MjData(m)
    mujoco.mj_setState(m,d,touchdown_state,mujoco.mjtState.mjSTATE_INTEGRATION)
    d.qvel[:] = 0.
    # Place both caps under load without adding a constraint or changing the grip.
    mujoco.mj_forward(m,d)
    d.qpos[2] -= max(0.,float(np.max(d.geom_xpos[ref.tip,2]-ref.r))) + .0007
    mujoco.mj_forward(m,d)
    ref.rig.d = d
    initial_com = d.subtree_com[ref.rider].copy()
    home = d.qpos[ref.rig.qadr].copy()
    right = np.char.startswith(table["actuator_names"],"right_")
    rows=[]
    for j in range(round(.5/m.opt.timestep)+1):
        u=j*m.opt.timestep/.5
        desired=np.array([0.,u*ref.weight])
        # Force-mode setpoint for the right arm and leg. Allocate the cap's
        # axial wrench over both chains by virtual work, with a posture anchor.
        axis=d.xmat[ref.pole[1]].reshape(3,3)[:,2].copy()
        axis/=max(axis[2],.2)
        cap=d.geom_xpos[ref.tip[1]]-[0.,0.,ref.r]
        jac=point_jac(m,d,ref.pole[1],cap)
        kp=np.where(right,45.,65.)
        request=d.qfrc_bias[ref.act_dof]-d.qfrc_passive[ref.act_dof]
        request+=kp*(home-d.qpos[ref.rig.qadr])-5.*d.qvel[ref.act_dof]
        request[right]-=desired[1]*(jac.T@axis)[ref.act_dof[right]]
        d.ctrl[:]=torque_control(ref,d,request)
        mujoco.mj_step(m,d)
        mujoco.mj_forward(m,d)
        shoes,caps,_=ref.rig.loads()
        com,vel=com_state(ref,d)
        rows.append(dict(t=j*m.opt.timestep, target_cap_N=desired.tolist(),cap_N=caps.tolist(),
                         com_forward_mm=float((com[0]-initial_com[0])*1000),vx=float(vel[0]),
                         torso_pitch_deg=pitch(d.xmat[ref.rider]),shoe_N=shoes.tolist(),
                         requested_right_torque_Nm=request[right].tolist()))
        if d.xmat[ref.rider,8]<np.cos(np.pi/6) or com[2]<1.:
            break
    return rows


def cheap_tests(ref, table):
    audit=capture_audit()
    write_json(OUT/"capture-audit.json",audit)
    print("capture delta at touchdown (median mm)",{k:round(float(np.median(
        [x["touchdown_delta_mm"] for x in v])),1) for k,v in audit.items()},flush=True)
    sweep=[]
    for vx in np.arange(.1,.61,.1):
        trace=Trace(ref,table)
        result,_,_=run(ref,table,0,preload=True,collect=False,initial_vx=float(vx),sample=trace)
        streak=0
        held=None
        for row in trace.rows:
            streak=streak+1 if row["contact_s"] is not None and row["caps_N"][1]>=.2*ref.weight else 0
            if streak>=5 and held is None:
                held=row["t"]-4*TICK
        sweep.append(dict(vx=float(vx),first_60ms_hold_s=held,result=result, trace=trace.rows))
        print("velocity",round(vx,2),"hold",held,"contact",result["touchdown_s"],"fell",result["fell"],flush=True)
    baseline=Trace(ref,table)
    result,_,snapshot=run(ref,table,0,preload=True,collect=False,sample=baseline)
    force_trial=load_ramp(ref,table,*snapshot)
    right_arm=np.array([i for i in range(ref.m.nu) if ref.m.actuator(i).name.startswith("right_")
                        and any(j in ref.m.actuator(i).name for j in ("shoulder","elbow","wrist"))])
    def zero_k(f,d,table,i,contact):
        ctrl=d.ctrl.copy()
        if contact is not None:
            # Keep the rigid pole-hand connection. Remove the position-error
            # term electrically while retaining planned torque and velocity damping.
            ctrl[right_arm]=d.qpos[f.rig.qadr[right_arm]]+table["tau"][i,right_arm]/f.kp[right_arm]
        return np.clip(ctrl,f.rig.lo,f.rig.hi)
    trace=Trace(ref,table)
    reduced,_,_=run(ref,table,0,preload=True,collect=False,sample=trace,physics_control=zero_k)
    write_json(OUT/"cheap-tests.json",dict(velocity=sweep,force_trial=force_trial,
                                           base=dict(result=result,trace=baseline.rows),
                                           zero_arm_stiffness=dict(result=reduced,trace=trace.rows)))
    print("force target end",force_trial[-1],"zero-k",reduced["fell"],reduced["end_cap_N"],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("diagnose",))
    parser.parse_args()
    OUT.mkdir(exist_ok=True)
    ref,*_=open_inputs()
    table=dict(np.load(PART3/"teacher-reference.npz"))
    cheap_tests(ref,table)


if __name__=="__main__":
    main()
