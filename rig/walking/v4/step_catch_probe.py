"""Measure the first catch and replay local actuator counterfactuals."""
import argparse

import numpy as np
import mujoco

import step_event as event
import step_frozen_plant as fp
from step_multistep import MultiStep, OUT, P
import step_cp_plant as cp


class CatchProbe(MultiStep):
    def __init__(self,ref,params,repaired,p=None):
        super().__init__(ref,params,repaired,p)
        self.catch_rows = []

    def command(self,d,t,com,v):
        command = super().command(d,t,com,v)
        if not self.steps or t-self.steps[0][0] > .25:
            return command
        f,m = self.ref,self.m
        actual = d.geom_xpos[f.tip].copy()
        _,caps,_ = f.rig.loads()
        damping = m.actuator_biasprm[:,2]*d.qvel[f.act_dof]
        torque = np.clip(f.kp*(command-d.qpos[f.rig.qadr])+damping,-f.flim,f.flim)
        row = dict(t=t,phase=self.phase,com_x=float(com[0]),vx=float(v[0]),caps_N=caps.tolist(),
                   cap_z=actual[:,2].tolist(),target_z=self.cap_targets[:,2].tolist(),
                   ik_z=self.cfg.data.geom_xpos[f.tip,2].tolist(),right_share=self.load_share,
                   hand_pull_N=self.arm_pull_N,requested_Nm=self.requested_torque.tolist(),
                   applied_Nm=torque.tolist(),limits_Nm=f.flim.tolist(),
                   strap_axial_N=event.strap_loads(f,d).tolist(),
                   strap_rows=[d.efc_force[ids].tolist() for ids in event.strap_rows(f,d)])
        delta = {}
        branch = mujoco.MjData(m)
        for group in ("normal","right_arm","right_leg","left_arm","left_leg"):
            mujoco.mj_copyData(branch,m,d)
            branch.ctrl[:] = command
            if group!="normal":
                side,limb = group.split("_")
                mask = np.array([n.startswith(side+"_") for n in self.act_names])
                mask &= self.arm_mask if limb=="arm" else ~self.arm_mask
                zero_tau = d.qpos[f.rig.qadr]-damping/f.kp
                branch.ctrl[mask] = np.clip(zero_tau[mask],f.rig.lo[mask],f.rig.hi[mask])
            mujoco.mj_step(m,branch,nstep=round(event.TICK/m.opt.timestep))
            mujoco.mj_kinematics(m,branch)
            delta[group] = 1000*float(branch.geom_xpos[f.tip[1],2]-actual[1,2])
        row["counterfactual_right_cap_dz_mm"] = delta
        self.catch_rows.append(row)
        return command


def run(controller=CatchProbe, seed=0, p=None):
    ref,frozen = fp.load_inputs()
    params = np.r_[frozen,cp.DESCENT,0.,P["margin"]]
    ctrl = controller(ref,params,True,p if p is not None else {"catch_fix":False})
    ctrl.initial_goal_x = float(ctrl.right_goal[0])
    d = mujoco.MjData(ref.m)
    d.qpos[:] = ref.q0
    mujoco.mj_kinematics(ref.m,d)
    ctrl.pole0_axis = [d.xmat[b].reshape(3,3)[:,2].copy() for b in ref.pole]
    result,trace = event.simulate(ref,params,seed,record=True,controller_factory=lambda *_:ctrl)
    return ref,ctrl,trace,result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant",nargs="?",default="baseline",choices=("baseline","corrected","short-start"))
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    event.OUT = OUT
    options = {"baseline":{"catch_fix":False},"corrected":{},"short-start":{"short_start":True}}
    ref,ctrl,trace,result = run(p=options[args.variant])
    event.write_json(OUT/f"catch-{args.variant}.json",dict(
        seed=0,names=ctrl.act_names,rows=ctrl.catch_rows,steps=ctrl.steps,metrics=result))
    if args.variant=="baseline":
        event.publish(ref,"catch-baseline",trace,"The baseline right cap lifts after the first catch and the rider falls.")
    print("catch samples",len(ctrl.catch_rows),"steps",ctrl.steps,flush=True)
