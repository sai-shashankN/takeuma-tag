"""Event-triggered v4.1 step and CPU CEM search."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from multiprocessing import get_context
from time import monotonic

import mink
import mujoco
import numpy as np

from review_v4 import HERE, MODEL, write_json
from step_dynamic import OMEGA, com_state
from step_fall import c2_move
from step_part2 import open_inputs, point_jac, position_error
from step_part4 import Trace, pitch, render
from step_ref import CapPoint, Ref, SEEDS, TICK
from step_transfer import run

OUT = HERE/"step-part6"
NAMES = ("pole_pitch_deg","ankle_share","step_m","swing_m","plant_progress","lift_share",
         "arm_impedance","trigger_vx","trigger_ahead_m")
STEP_INDEX, HEIGHT_INDEX = 2, 3
BOUNDS = np.array([[5.,20.],[.20,.85],[.20,.40],[.008,.050],[.68,.95],[.45,.78],
                   [.16,.65],[.10,.25],[.012,.065]])
INITIAL = np.array([11.,.55,.280,.024,.85,.55,.36,.12,.025])
INITIAL_SIGMA = .24
SEARCH_SEEDS = (101,102,103)
STRAPPED_SEARCH_SEEDS = (101,102,103,104)
LEAN_TIMEOUT = 1.50
HOLD_FRAMES = 84
import os
# Which strapped model to run: v4.2 (rigid full-pose straps, the default) or v4.3 (lift-off straps only, owner-approved).
STRAP_VERSION = os.environ.get("TAKEUMA_STRAP_MODEL", "v4.2")
STRAPPED_MODEL = MODEL.with_name(f"takeuma_{STRAP_VERSION}.xml")
STRAPPED_NAMES = (*NAMES, "transfer_s")
STRAPPED_BOUNDS = np.array([[10.,28.],[.20,.85],[.20,.40],[.008,.050],[.68,.95],[.45,.78],
                            [.16,.65],[.105,.155],[.015,.045],[.20,.55]])
STRAPPED_INITIAL = np.array([18.,.65,.280,.026,.82,.55,.36,.115,.025,.34])


def open_strapped():
    mount = json.loads((HERE/f"mount-{STRAP_VERSION}.json").read_text())
    if mount["model_sha256"] != hashlib.sha256(STRAPPED_MODEL.read_bytes()).hexdigest():
        raise RuntimeError(f"{STRAP_VERSION} model and mount hash differ")
    ref = Ref((mount["qpos"], mount["ctrl"]), model_path=STRAPPED_MODEL)
    ref.model_path = STRAPPED_MODEL
    ref.strap_ids = [ref.m.equality(f"{side}_strap").id for side in ("left","right")]
    return ref


def publish(ref, label, trace, caption):
    if not trace:
        raise ValueError("empty replay")
    poses = np.array([row["q"] for row in trace])
    poses = np.vstack((poses,np.repeat(poses[-1:],HOLD_FRAMES,axis=0)))
    time = np.arange(len(poses))*TICK
    frames = [dict(q=q,t=float(t),caps_N=trace[min(i,len(trace)-1)]["caps_N"])
              for i,(q,t) in enumerate(zip(poses,time))]
    gif = OUT/f"{label}.gif"
    gif.with_suffix(".gif.txt").write_text(caption+"\n",encoding="utf-8")
    render(ref,frames,gif)
    temp = OUT/f".{label}.qpos.tmp.npz"
    np.savez_compressed(temp,qpos=poses,t=time,caption=caption,
                        model=str(getattr(ref,"model_path",MODEL).resolve()))
    temp.replace(OUT/f"{label}.qpos.npz")


def diagnose(ref):
    table=dict(np.load(HERE/"step-part5"/"dynamic-reference.npz"))
    names=table["actuator_names"]
    demand=(np.abs(table["raw_tau"]) > ref.flim+1e-9).sum(axis=0)
    d=mujoco.MjData(ref.m)
    caps, distance, tilts=[],[],[]
    for q in table["q"]:
        d.qpos[:]=q
        mujoco.mj_kinematics(ref.m,d)
        caps.append(d.geom_xpos[ref.tip].copy())
        palms=[d.site(f"{side}_palm").xpos for side in ("left","right")]
        distance.append(np.linalg.norm(np.array(palms)-caps[-1],axis=1))
        tilts.append([pitch(d.xmat[pole]) for pole in ref.pole])
    cap = np.array(caps)
    planted=np.full(2,0.)
    planted[0]=np.linalg.norm(cap[table["t"]<table["touchdown"],0]-cap[0,0],axis=1).max()
    planted[1]=np.linalg.norm(cap[table["phase"]=="shift",1]-cap[0,1],axis=1).max()
    trace_cases={}
    for factor in (1,2):
        limits=ref.m.actuator_forcerange.copy()
        try:
            ref.m.actuator_forcerange[:]=factor*limits
            servo_tau=np.clip(table["raw_tau"],-factor*ref.flim,factor*ref.flim)
            control=table["q"][:,ref.rig.qadr]+(servo_tau-ref.m.actuator_biasprm[:,2]*table["v"][:,ref.act_dof])/ref.kp
            fade=c2_move(np.clip(table["t"]/.18,0.,1.))[:,None]
            candidate={**table,"u":np.clip((1.-fade)*ref.u0+fade*control,ref.rig.lo,ref.rig.hi)}
            trace=Trace(ref,candidate)
            trial,_,_=run(ref,candidate,10,collect=False,sample=trace,goal_x=.2)
            new={"result":trial,"trace":trace.rows,
                 "peak_pitch_before_swing":max(r["torso_pitch_deg"] for r in trace.rows if r["phase"]=="shift")}
            trace_cases[str(factor)]=new
            publish(ref,f"force-{factor}x-diagnostic",trace.rows,
                    f"The previous gravity step at {factor} times the force limits ends without a stable transfer.")
        finally:
            ref.m.actuator_forcerange[:]=limits
    value=dict(over_limit=dict(zip(names.tolist(),demand.tolist())),
               planted_cap_drift_m=planted.tolist(),
               palm_cap_distance_range_m=np.ptp(distance,axis=0).tolist(),
               max_lean_reference_pole_pitch_deg=np.max(np.array(tilts)[table["phase"]=="shift"],axis=0).tolist(),
               force_diagnostics=trace_cases)
    write_json(OUT/"diagnostics.json",value)
    print({k:v for k,v in value.items() if k!="force_diagnostics"},flush=True)
    print({k:{x:y for x,y in v.items() if x!="trace"} for k,v in trace_cases.items()},flush=True)


class EventController:
    strapped = False

    def __init__(self, ref, params):
        self.ref=ref
        m=self.m=ref.m
        self.lean,self.split,self.step,self.height,self.plant,self.lift_share,self.arm,self.vmin,self.dmin=params
        self.q=ref.q0.copy()
        self.cfg=mink.Configuration(m,self.q)
        self.cap0=ref.tip0.copy()
        self.cap_targets=self.cap0.copy()
        self.right_goal=self.cap0[1]+[self.step,0.,0.]
        self.com0=self.cfg.data.subtree_com[ref.rider].copy()
        self.caps=[CapPoint(g) for g in ref.tip]
        self.seats=[]
        for side,(p,r) in zip(("left","right"),ref.rel0):
            task=mink.RelativeFrameTask(f"{side}_shoe","geom",f"{side}_peg","geom",1.,1.)
            task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(r),p))
            self.seats.append(task)
        self.poles=[mink.FrameTask(f"{side}_pole","body",0.,[1.5,8.,2.5]) for side in ("left","right")]
        self.pole0=[self.cfg.get_transform_frame_to_world(f"{side}_pole","body").rotation()
                    for side in ("left","right")]
        self.com=mink.ComTask([43.,45.,20.])
        self.torso=mink.FrameTask("rider","body",0.,[3.,5.,3.])
        self.posture=mink.PostureTask(m,.45)
        self.act_names=[m.actuator(i).name for i in range(m.nu)]
        self.arm_mask=np.array([any(j in name for j in ("shoulder","elbow","wrist")) for name in self.act_names])
        self.ankles=[m.joint(f"{side}_ankle_pitch").qposadr[0] for side in ("left","right")]
        self.hips=[m.joint(f"{side}_hip_pitch").qposadr[0] for side in ("left","right")]
        self.limits=[mink.ConfigurationLimit(m)]
        self.velocity=np.zeros(m.nv)
        self.acc=np.zeros(m.nv)
        self.previous_v=None
        self.speed_smooth=None
        self.last_measured_vx=None
        self.phase="lean"
        self.enter=0.
        self.swing=None
        self.touch=None
        self.clear=False
        self.rear=False
        self.foot_catch_s=None
        self.released_shoe=False
        self.load_ticks=0
        self.lift_time=None
        self.qp_failures=0
        self.plant_action_start=None
        self.request_ratio=0.

    def advance(self,d,com,v,tips,shoes,caps):
        t=float(d.time)
        last=self.speed_smooth
        last_measured=self.last_measured_vx
        self.last_measured_vx=float(v[0])
        self.speed_smooth=float(v[0]) if last is None else .65*last+.35*float(v[0])
        # Keep the ground target until the measured, filtered speed is rising as
        # well as actually above its threshold on this tick.
        ahead=float(com[0]-tips[0,0])
        if self.phase=="lean" and t < LEAN_TIMEOUT:
            if (v[0]>=self.vmin and last is not None and self.speed_smooth>last+.00015
                    and v[0]>last_measured and ahead>=self.dmin):
                self.phase,self.enter="swing",t
                self.swing=dict(t=t,vx=float(v[0]),vx_rise=float(v[0]-last_measured),ahead_m=ahead)
        elif self.phase in ("swing","plant"):
            self.clear |= tips[1,2]-self.ref.r>.002 and caps[1]<5.
            if self.clear and caps[1]>=20.:
                self.touch=dict(t=t,vx=float(v[0]),x=float(tips[1,0]-self.cap0[1,0]),xy=tips[1,:2].copy())
                self.right_goal[:2]=tips[1,:2]
                self.phase,self.enter="transfer",t
            elif self.phase=="swing":
                actual_progress=(tips[1,0]-self.cap0[1,0])/self.step
                capture=com[0]+v[0]/OMEGA
                if actual_progress>=self.plant or (actual_progress>=.25 and capture>=self.right_goal[0]-.035):
                    self.phase,self.enter="plant",t
                    self.plant_action_start=self.cap_targets[1].copy()
        if self.swing is not None and self.touch is None:
            self.released_shoe |= shoes[1]<60.
            if self.released_shoe and self.foot_catch_s is None and shoes[1]>=150.:
                self.foot_catch_s=t
        if self.phase=="transfer":
            capture=com[:2]+v[:2]/OMEGA
            ready=(caps[1]>=self.lift_share*self.ref.weight and shoes[1]>=60.
                   and np.linalg.norm(capture-tips[1,:2])<=.105)
            self.load_ticks=self.load_ticks+1 if ready else 0
            if self.load_ticks>=5:
                self.phase,self.enter="roll",t
                self.lift_time=t
        if self.phase=="roll":
            self.rear |= tips[0,2]-self.ref.r>.002 and caps[0]<5.

    def targets(self,t,com,v):
        angle=np.deg2rad(self.lean)
        fraction=c2_move(np.clip(t/.58,0.,1.))
        self.cap_targets[:]=self.cap0
        body_pitch=angle*(1.-.48*self.split)*fraction
        com_target=self.com0.copy()
        com_target[2] -= .025*fraction
        # Use forward pitch of both pole axes about the fixed cap centres. The
        # rigid pole bodies locate the grips, and the closed-chain IK follows.
        pole_angles=[angle*fraction,angle*fraction]
        share=.5-.24*fraction
        com_target[0]+=1.00*np.sin(angle)*fraction
        com_target[1]=self.com0[1]+.44*(self.cap0[0,1]-self.com0[1])*fraction
        if self.phase=="swing":
            progress=c2_move(np.clip((t-self.enter)/.30,0.,1.))
            self.cap_targets[1] += [self.step*progress,0.,self.height*np.sin(.68*np.pi*progress)]
            pole_angles[1]*=1.-progress
            com_target[1]=self.cap0[0,1]-.022
            com_target[0]=max(com_target[0],com[0]+.012)
            share=0.
        elif self.phase=="plant":
            u=c2_move(np.clip((t-self.enter)/.14,0.,1.))
            touchdown=self.right_goal.copy()
            touchdown[2]-=.009
            self.cap_targets[1]=(1.-u)*self.plant_action_start+u*touchdown
            pole_angles[1]=0.
            com_target[1]=self.cap0[0,1]-.042
            com_target[0]=max(com_target[0],com[0]+.020)
            share=0.
        elif self.phase in ("transfer","roll"):
            u=c2_move(np.clip((t-self.touch["t"])/.216,0.,1.))
            self.cap_targets[1]=self.right_goal
            self.cap_targets[1,2]-=.004
            com_target[:2]=(1.-u)*(self.cap0[0,:2]+[.105,-.04])+u*(self.right_goal[:2]+[.012,.014])
            pole_angles=[angle+u*.04,angle*u*.45]
            body_pitch *= 1.-.55*u
            share=.9*u
            if self.phase=="roll":
                exit_blend=c2_move(np.clip((t-self.enter)/.25,0.,1.))
                self.cap_targets[0,2]+=.012*exit_blend
                com_target[:2]=self.right_goal[:2]+[.021,.011]
                share=.9+.1*exit_blend
        return float(share),body_pitch,pole_angles,com_target

    def scale_tracking_gains(self,kp,kv):
        pass

    def reference_problem(self):
        tasks = [self.com,self.torso,self.posture,*self.poles,*getattr(self,"posture_tasks",())]
        return tasks, [*self.caps,*self.seats], self.limits

    def enforce_reference_limits(self):
        pass

    def reference_velocity(self, q0):
        return position_error(self.m,q0,self.q)/TICK

    def command(self,d,t,com,v):
        f,m=self.ref,self.m
        share,body_pitch,pole_angles,com_target=self.targets(t,com,v)
        self.com.set_target(com_target)
        self.torso.set_target(mink.SE3.from_rotation(mink.SO3.from_y_radians(body_pitch)))
        bias=f.q0.copy()
        bias[self.ankles]-=.5*body_pitch*self.split
        bias[self.hips]+=.45*body_pitch*(1.-self.split)
        self.posture.set_target(bias)
        for task,angle,rotation in zip(self.poles,pole_angles,self.pole0):
            task.set_target(mink.SE3.from_rotation(mink.SO3.from_y_radians(angle) @ rotation))
        for task,target in zip(self.caps,self.cap_targets):
            task.target=target
        q0=self.cfg.q.copy()
        tasks,constraints,limits=self.reference_problem()
        try:
            velocity=mink.solve_ik(self.cfg,tasks,TICK,"daqp",damping=3e-5,constraints=constraints,limits=limits)
            # Bound the tracking update while keeping both feet on the loop.
            scale=max(1.,np.max(np.abs(velocity[6:]))/6.)
            self.cfg.integrate_inplace(velocity/scale,TICK)
        except mink.NoSolutionFound:
            self.qp_failures+=1
            self.cfg.update(q0)
        self.enforce_reference_limits()
        self.q=self.cfg.q.copy()
        v_ref=self.reference_velocity(q0)
        if self.previous_v is not None:
            self.acc=.75*self.acc+.25*np.clip((v_ref-self.previous_v)/TICK,-10.,10.)
        self.previous_v=v_ref
        inertia=np.empty(m.nv)
        mujoco.mj_mulM(m,d,inertia,self.acc)
        need=d.qfrc_bias-d.qfrc_passive+inertia
        # ID with the commanded normal-load split and a gravity-driven net
        # horizontal wrench about the virtual support. No external push is applied.
        pivot=(1.-share)*self.cap_targets[0,:2]+share*self.cap_targets[1,:2]
        total=np.r_[np.clip(f.weight/1.20*(com[:2]-pivot),-.32*f.weight,.32*f.weight),f.weight]
        for side,portion in enumerate((1.-share,share)):
            cap=d.geom_xpos[f.tip[side]]-[0.,0.,f.r]
            cap_jac=point_jac(m,d,f.pole[side],cap)
            need-=cap_jac.T@(portion*total)
            if not self.strapped:
                shoe=d.geom_xpos[f.shoe[side]]
                pad_normal=d.geom_xmat[f.peg[side]].reshape(3,3)[:,2]
                shoe_jac=point_jac(m,d,f.foot[side],shoe)-point_jac(m,d,f.pole[side],shoe)
                need-=shoe_jac.T@(pad_normal*(100.+350.*portion))
        q_error=position_error(m,d.qpos,self.q)[f.act_dof]
        kp=np.where(self.arm_mask,self.arm,.77)*f.kp
        kv=np.where(self.arm_mask,max(.28,self.arm),.8)*(-m.actuator_biasprm[:,2])
        self.scale_tracking_gains(kp,kv)
        requested=need[f.act_dof]+kp*q_error+kv*(v_ref[f.act_dof]-d.qvel[f.act_dof])
        if self.strapped:
            if self.repaired:
                if self.phase=="lean":
                    requested+=self.drive_lean(d,com,v)
                requested=self.allocate(d,requested)
            requested += self.hand_pull(d,t)
            self.add_task_torque(d,requested)
            self.requested_torque = requested
            self.actuator_demand = np.abs(requested)/f.flim
        self.request_ratio=float(np.max(np.abs(requested)/f.flim))
        tau=np.clip(requested,-f.flim,f.flim)
        # Convert torques to the frozen position actuators, including cancellation
        # of their built-in velocity term. There are no XML or gain edits.
        damp=m.actuator_biasprm[:,2]*d.qvel[f.act_dof]
        command=np.clip(d.qpos[f.rig.qadr]+(tau-damp)/f.kp,f.rig.lo,f.rig.hi)
        initial=c2_move(np.clip(t/.14,0.,1.))
        return (1.-initial)*f.u0+initial*command


class StrappedController(EventController):
    strapped = True
    transfer_timeout = .90
    arm_lead = .048

    def __init__(self, ref, params, repaired):
        super().__init__(ref,params[:len(NAMES)])
        self.transfer_s = float(params[-1])
        self.repaired = repaired
        self.lean_fraction = 0.
        self.lean_boost = 0.
        self.catch_pitch = None
        self.load_share = 0.
        self.arm_pull_N = 0.
        self.right_arm = self.arm_mask & np.array([name.startswith("right_") for name in self.act_names])
        self.right_hand = ref.m.body("right_hand").id

    def advance(self,d,com,v,tips,shoes,caps):
        t = float(d.time)
        last = self.speed_smooth
        last_measured = self.last_measured_vx
        self.last_measured_vx = float(v[0])
        self.speed_smooth = float(v[0]) if last is None else .65*last+.35*float(v[0])
        ahead = float(com[0]-tips[0,0])
        capture = com[:2]+v[:2]/OMEGA
        if self.phase == "lean" and t < LEAN_TIMEOUT:
            if self.repaired:
                # Advance continuously while forward progress is short of the gate.
                self.lean_boost = min(.45, self.lean_boost + TICK*2.8*max(0.,self.vmin-self.speed_smooth))
            if (v[0] >= self.vmin and last is not None and self.speed_smooth > last+.00015
                    and v[0] > last_measured and ahead >= self.dmin):
                self.phase,self.enter = "pull",t
                self.lean_fraction = self.lean_progress(t)
                self.swing = dict(t=t,vx=float(v[0]),vx_rise=float(v[0]-last_measured),ahead_m=ahead)
        elif self.phase == "pull" and t-self.enter >= self.arm_lead-1e-9:
            self.phase,self.enter = "swing",t
            self.swing["leg_drive_s"] = t
        if self.phase in ("pull","swing","plant"):
            self.clear |= tips[1,2]-self.ref.r > .002 and caps[1] < 5.
            if self.clear and self.touchdown_detected(d,tips,caps):
                self.touch = dict(t=t,vx=float(v[0]),x=float(tips[1,0]-self.cap0[1,0]),xy=tips[1,:2].copy())
                self.catch_pitch = self.targets(t,com,v)[1:3]
                self.right_goal[:2] = tips[1,:2]
                self.com_at_contact = com.copy()
                self.phase,self.enter = "transfer",t
            elif self.phase == "swing":
                progress = (tips[1,0]-self.cap0[1,0])/self.step
                if self.start_descent(t,progress,capture[0]):
                    self.phase,self.enter = "plant",t
                    self.plant_action_start = self.cap_targets[1].copy()
        if self.phase == "transfer":
            ready = self.rear_ready(capture,tips,caps)
            self.load_ticks = self.load_ticks+1 if ready else 0
            if self.load_ticks >= 5 and self.allow_rear_lift():
                self.phase,self.enter = "roll",t
                self.lift_time = t
        if self.phase == "roll":
            self.rear |= tips[0,2]-self.ref.r > .002 and caps[0] < 5.

    def touchdown_detected(self,d,tips,caps):
        return caps[1] >= 20.

    def start_descent(self,t,progress,capture_x):
        return progress >= self.plant or (progress >= .25 and capture_x >= self.right_goal[0]-.035)

    def add_task_torque(self,d,requested):
        pass

    def rear_ready(self,capture,tips,caps):
        return (caps[1] >= self.lift_share*self.ref.weight
                and np.linalg.norm(capture-tips[1,:2]) <= .105)

    def allow_rear_lift(self):
        return True

    def lean_progress(self,t):
        rate_time = .54 if self.repaired else .58
        return c2_move(np.clip(t/rate_time,0.,1.)) + self.lean_boost

    def targets(self,t,com,v):
        angle = np.deg2rad(self.lean)
        fraction = self.lean_progress(t) if self.phase == "lean" else self.lean_fraction
        self.cap_targets[:] = self.cap0
        body_pitch = angle*(1.-.48*self.split)*fraction
        com_target = self.com0.copy()
        com_target[2] -= .025*min(fraction,1.)
        pole_angles = [angle*fraction,angle*fraction]
        com_target[0] += np.sin(angle)*fraction
        lateral_progress = min(fraction,1.)
        if self.repaired:
            # Establish the fore-aft lean before committing to the lateral
            # weight shift. Keep that timing continuous through the hand lead.
            lean_time = self.swing["t"] if self.swing else t
            lateral_progress = c2_move(np.clip((lean_time-.30)/.60,0.,1.))
        com_target[1] += .44*(self.cap0[0,1]-self.com0[1])*lateral_progress
        share = max(0.,.5-.24*lateral_progress)
        if self.phase in ("swing","plant"):
            if self.phase == "swing":
                progress = c2_move(np.clip((t-self.enter)/.30,0.,1.))
                self.cap_targets[1] += [self.step*progress,0.,self.height*np.sin(.68*np.pi*progress)]
                pole_angles[1] *= 1.-progress
                landing = 0.
            else:
                landing = c2_move(np.clip((t-self.enter)/.14,0.,1.))
                self.cap_targets[1] = (1.-landing)*self.plant_action_start+landing*self.right_goal
                pole_angles[1] = 0.
            if self.repaired:
                # Keep the lean-to-swing handoff continuous, then begin the
                # lateral catch over the new cap during its descent.
                start = self.swing["leg_drive_s"]
                blend = c2_move(np.clip((t-start)/.17,0.,1.))
                lateral = self.cap0[0,1]-.012-.15*landing*(self.cap0[0,1]-self.right_goal[1])
                com_target[1] = (1.-blend)*com_target[1]+blend*lateral
                com_target[0] = max(com_target[0],com[0]+.012*blend)
            else:
                com_target[1] = self.cap0[0,1]-.022-.020*(self.phase=="plant")
                com_target[0] = max(com_target[0],com[0]+(.020 if self.phase=="plant" else .012))
            share = 0.
        elif self.phase in ("transfer","roll"):
            self.cap_targets[1] = self.right_goal
            blend = c2_move(np.clip((t-self.touch["t"])/self.transfer_s,0.,1.))
            end = self.right_goal[:2]+[.012,.014]
            if self.repaired:
                # Follow through from the measured catch instead of resetting
                # the pelvis target to the old stance cap at contact.
                capture_error = self.right_goal[:2]-(com[:2]+v[:2]/OMEGA)
                lead = np.clip(capture_error,-.065,.065)
                coasting = self.com_at_contact[:2]+np.clip(v[:2],-.25,.45)*.085
                com_target[:2] = (1.-blend)*coasting+blend*end + blend*(1.-.5*blend)*lead
                body_pitch = self.catch_pitch[0]*(1.-.55*blend)
                pole_angles = (1.-blend)*np.array(self.catch_pitch[1])+blend*np.array([angle+.04,angle*.45])
            else:
                com_target[:2] = (1.-blend)*(self.cap0[0,:2]+[.105,-.04])+blend*end
                pole_angles = [angle+blend*.04,angle*blend*.45]
                body_pitch *= 1.-.55*blend
            share = .9*blend
            if self.phase == "roll":
                progress = c2_move(np.clip((t-self.enter)/.25,0.,1.))
                self.cap_targets[0,2] += .012*progress
                if not self.repaired:
                    com_target[:2] = self.right_goal[:2]+[.021,.011]
                share += (1.-share)*progress
        self.load_share = float(share)
        return self.load_share,body_pitch,pole_angles,com_target

    def hand_pull(self,d,t):
        self.arm_pull_N = 0.
        if self.phase in ("pull","swing"):
            elapsed = t-self.swing["t"]
            rise = np.clip((elapsed+TICK)/.036,0.,1.)
            fade = 1.-c2_move(np.clip((elapsed-.10)/.16,0.,1.))
            self.arm_pull_N = float(38.*rise*fade)
        palm = d.site("right_palm").xpos
        jac = point_jac(self.m,d,self.right_hand,palm)
        return self.right_arm*jac[2,self.ref.act_dof]*self.arm_pull_N

    def allocate(self,d,requested):
        # Weld reactions can transmit moments between the actuated arm and leg.
        # Remove torque in directions the weld already constrains, preferring
        # actuator margin and limiting the fitted downward strap reaction.
        ids = np.concatenate(strap_rows(self.ref,d))
        if len(ids) == 0:                                  # v4.3: no full-pose weld to share the torque with
            return requested
        jac = d.efc_J.reshape(d.nefc,self.m.nv)[ids]
        limits = self.ref.flim
        mapping = jac[:,self.ref.act_dof].T/limits[:,None]
        regularize = np.diag(np.tile([1/190.,1/190.,1/190.,1/38.,1/38.,1/38.],2))
        desired = requested/limits
        matrix = mapping.T@mapping+regularize.T@regularize
        rhs = mapping.T@desired
        reaction = np.linalg.solve(matrix,rhs)
        for side in range(2):
            start = 6*side
            normal = d.geom_xmat[self.ref.peg[side]].reshape(3,3)[:,2]
            if reaction[start:start+3]@normal > 50.:
                axis = np.zeros(12)
                axis[start:start+3] = normal
                matrix += .002*np.outer(axis,axis)
                rhs += .1*axis
        reaction = np.linalg.solve(matrix,rhs)
        return requested-jac[:,self.ref.act_dof].T@reaction

    def drive_lean(self,d,com,v):
        """Bias the actuated lean along a direction compatible with both planted caps."""
        f = self.ref
        weld = d.efc_J.reshape(d.nefc,self.m.nv)[np.concatenate(strap_rows(f,d))]
        cap = [point_jac(self.m,d,body,d.geom_xpos[tip]-[0.,0.,f.r]) for body,tip in zip(f.pole,f.tip)]
        fixed = np.vstack((weld,*cap))
        jac = np.empty((3,self.m.nv))
        mujoco.mj_jacSubtreeCom(self.m,d,jac,f.rider)
        forward = jac[0]-fixed.T@np.linalg.solve(fixed@fixed.T+1e-5*np.eye(len(fixed)),fixed@jac[0])
        speed_gap = self.vmin-float(v[0])
        ahead_gap = self.dmin+.015-float(com[0]-d.geom_xpos[f.tip[0],0])
        ramp = c2_move(np.clip(d.time/.35,0.,1.))
        return ramp*np.clip(9000.*ahead_gap+1800.*speed_gap,-140.,900.)*forward[f.act_dof]


def strap_rows(ref,d):
    rows = [np.flatnonzero((d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id == eq))
            for eq in ref.strap_ids]
    if not ref.m.eq_active0[ref.strap_ids[0]]:        # v4.3: full-pose welds off, nothing for the allocation to protect
        return [np.zeros(0, int), np.zeros(0, int)]
    if any(len(group)!=6 for group in rows):
        raise RuntimeError("expected six constraint rows per strap")
    return rows


def liftoff_strap_tension(ref,d):
    """v4.3: total tension in each foot's toe and heel lift-off straps (they only ever pull)."""
    result = np.zeros(2)
    limit = d.efc_type == mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON
    for i in np.flatnonzero(limit):
        name = mujoco.mj_id2name(ref.m, mujoco.mjtObj.mjOBJ_TENDON, int(d.efc_id[i])) or ""
        result[0 if name.startswith("left") else 1] += abs(float(d.efc_force[i]))
    return result


def strap_loads(ref,d):
    """Downward weld force on each foot, projected on the pad normal (v4.3: lift-off strap tension)."""
    if not ref.m.eq_active0[ref.strap_ids[0]]:
        return liftoff_strap_tension(ref,d)
    result = np.zeros(2)
    for side,rows in enumerate(strap_rows(ref,d)):
        # Weld translational residual is pole anchor minus foot anchor.
        normal = d.geom_xmat[ref.peg[side]].reshape(3,3)[:,2]
        result[side] = d.efc_force[rows[:3]]@normal
    return result


def simulate(ref,params,seed,record=False,repaired=True,*,controller_factory=None,tension_observer=None,step_observer=None):
    """Return metrics from a fresh reset with no dependency on other seeds."""
    d=mujoco.MjData(ref.m)
    ref.rig.d=d
    rng=np.random.default_rng(seed)
    d.qpos[:],d.ctrl[:]=ref.q0,ref.u0
    mujoco.mj_integratePos(ref.m,d.qpos,rng.normal(0.,.0003,ref.m.nv),1.)
    d.qvel[:]=rng.normal(0.,.004,ref.m.nv)
    mujoco.mj_forward(ref.m,d)
    strapped = hasattr(ref,"strap_ids")
    if controller_factory is not None:
        ctrl=controller_factory(ref,params,repaired)
    else:
        ctrl=StrappedController(ref,params,repaired) if strapped else EventController(ref,params)
    trace=[]
    slip=0.
    margin=0.
    peak_speed=0.
    peak_ahead=0.
    peak_pitch=-90.
    peak_cap=0.
    peak_share=0.
    premature=False
    fell=False
    tail=[]
    samples=0
    peak_tension=np.zeros(2)
    tension_penalty=0.
    transfer_peak_arm=np.zeros(ref.m.nu)
    if record:
        trace.append(dict(q=d.qpos.tolist(),t=0.,caps_N=ref.rig.loads()[1].tolist(),phase="lean"))
    dt=ref.m.opt.timestep
    prepare_substep=getattr(ctrl,"prepare_substep",None)
    for j in range(round(getattr(ctrl,"horizon_s",4.0)/TICK)):
        shoes,caps,_=ref.rig.loads()
        com,v=com_state(ref,d)
        tips=d.geom_xpos[ref.tip].copy()
        ctrl.advance(d,com,v,tips,shoes,caps)
        if getattr(ctrl,"failure",None):
            break
        if ctrl.swing is None and caps[1]<5. and tips[1,2]-ref.r>.002:
            premature=True
            break
        if ctrl.swing is None and d.time>=LEAN_TIMEOUT:
            break
        if ctrl.lift_time is not None and d.time-ctrl.lift_time>=1.02:
            break
        if ctrl.touch is not None and ctrl.lift_time is None and d.time-ctrl.touch["t"]>getattr(ctrl,"transfer_timeout",.90):
            break
        if (ctrl.swing is not None and ctrl.touch is None
                and d.time-ctrl.swing["t"] > getattr(ctrl, "first_swing_timeout", 1.)):
            break
        peak_speed=max(peak_speed,float(v[0]))
        peak_ahead=max(peak_ahead,float(com[0]-tips[0,0]))
        peak_pitch=max(peak_pitch,pitch(d.xmat[ref.rider]))
        peak_cap=max(peak_cap,float(tips[1,2]-ref.r))
        peak_share=max(peak_share,float(caps[1]/ref.weight) if ctrl.touch is not None else 0.)
        d.ctrl[:]=ctrl.command(d,float(d.time),com,v)
        if strapped and ctrl.touch is not None:
            transfer_peak_arm=np.maximum(transfer_peak_arm,ctrl.actuator_demand)
        margin+=max(0.,ctrl.request_ratio-.85)
        samples+=1
        for _ in range(round(TICK/dt)):
            if prepare_substep is not None:
                prepare_substep(d,dt)
            mujoco.mj_step(ref.m,d)
            if step_observer is not None:
                step_observer(d,dt)
            if strapped:
                tension=strap_loads(ref,d)
                if tension_observer is not None:
                    tension_observer(float(d.time-dt),tension)
                peak_tension=np.maximum(peak_tension,tension)
                tension_penalty+=dt*np.sum(np.maximum(tension-50.,0.)/50.)
            if ctrl.swing is None and d.geom_xpos[ref.tip[1],2]-ref.r>.002:
                _,sub_caps,_=ref.rig.loads()
                premature |= sub_caps[1]<5.
            if ctrl.touch is not None:
                _,sub_caps,_=ref.rig.loads()
                if sub_caps[1]>=20.:
                    point=d.geom_xpos[ref.tip[1]]-[0.,0.,ref.r]
                    slip+=dt*np.linalg.norm((point_jac(ref.m,d,ref.pole[1],point)@d.qvel)[:2])
        mujoco.mj_forward(ref.m,d)
        shoes,caps,_=ref.rig.loads()
        tail.append(float(caps[1]))
        if record:
            row=dict(q=d.qpos.tolist(),t=float(d.time),caps_N=caps.tolist(),phase=ctrl.phase,
                     com_vx=float(v[0]),com_ahead_m=float(com[0]-tips[0,0]))
            if strapped:
                measured_com,measured_v=com_state(ref,d)
                actual_tips=d.geom_xpos[ref.tip].copy()
                row.update(strap_axial_N=strap_loads(ref,d).tolist(),com=measured_com.tolist(),
                           cap_xyz=actual_tips.tolist(),capture_xy=(measured_com[:2]+measured_v[:2]/OMEGA).tolist(),
                           hand_pull_N=ctrl.arm_pull_N,requested_right_share=ctrl.load_share,
                           arm_saturated=[name for name, arm, ratio in zip(ctrl.act_names,ctrl.arm_mask,
                                                                                 ctrl.actuator_demand)
                                          if arm and ratio>1.])
            else:
                row["shoe_N"]=shoes.tolist()
            trace.append(row)
        fell=bool(d.xmat[ref.rider,8]<np.cos(np.pi/6) or d.subtree_com[ref.rider,2]<1. or getattr(ctrl,"tilt_fail",False))
        if fell:
            break
        if premature:
            break
    shoes,caps,_=ref.rig.loads()
    td=ctrl.touch
    goal=ctrl.cap0[1,:2]+[ctrl.step,0.]
    error=float(np.linalg.norm(td["xy"]-goal)) if td else None
    ordered=ctrl.foot_catch_s is None or td is not None and td["t"]<=ctrl.foot_catch_s+1e-9
    planted=ctrl.lift_time is not None and d.time-ctrl.lift_time>=1.-1e-8 and not fell
    min_load=min(tail[-25:],default=0.) if planted else 0.
    full=bool(planted and ctrl.rear and error is not None and error<=.030 and min_load>=150.
              and slip<=.020 and ordered)
    result=dict(seed=seed,full=full,fell=fell,no_lean=ctrl.swing is None,premature_liftoff=premature,
                swing=ctrl.swing,touchdown_s=td["t"] if td else None,touchdown_vx=td["vx"] if td else None,
                touchdown_x_error_mm=1000*(td["x"]-ctrl.step) if td else None,
                touchdown_error_mm=1000*error if error is not None else None,
                foot_catch_s=ctrl.foot_catch_s,cap_before_foot=bool(ordered),rear_lift=ctrl.rear,
                settled=bool(planted),end_s=float(d.time),end_right_N=float(caps[1]),min_tail_right_N=min_load,
                slip_mm=float(slip*1000),peak_vx=peak_speed,peak_ahead_m=peak_ahead,
                peak_pitch_deg=peak_pitch,peak_right_clearance_mm=1000*peak_cap,
                peak_right_share=peak_share,ik_failures=ctrl.qp_failures,torque_excess=margin/max(1,samples))
    if strapped:
        del result["foot_catch_s"],result["cap_before_foot"]
        result.update(peak_strap_tension_N=peak_tension.tolist(),strap_excess_integral=float(tension_penalty),
                      transfer_peak_arm_ratio={name:float(ratio) for name,arm,ratio
                                               in zip(ctrl.act_names,ctrl.arm_mask,transfer_peak_arm) if arm})
    return result,trace


def objective(r):
    strap_cost = 6.*r.get("strap_excess_integral",0.)
    if r["no_lean"]:
        return (350.+180.*r["premature_liftoff"]+100.*r["fell"]
                -200.*min(.25,r["peak_vx"])-160.*min(.12,r["peak_ahead_m"])+strap_cost)
    if r["touchdown_s"] is None:
        return 240.+45.*r["fell"]-20.*min(1.,r["end_s"])+strap_cost
    return (18.*r["fell"]+30.*(not r["settled"])+18.*(not r["rear_lift"])
            +30.*(not r.get("cap_before_foot",True))+.08*max(0.,abs(r["touchdown_x_error_mm"])-20.)
            +.05*r["touchdown_error_mm"]+45.*abs(r["touchdown_vx"]-.35)
            +.10*max(0.,150.-r["end_right_N"])+.2*max(0.,r["slip_mm"]-20.)
            +7.*r["torque_excess"]-12.*r["full"]+strap_cost)


def search_trial(params,seed,*,strapped=False):
    """Public deterministic parameters + seed to metrics entry point."""
    ref = open_strapped() if strapped else open_inputs()[0]
    return simulate(ref,np.asarray(params,dtype=float),seed)[0]


def init_worker(strapped):
    global WORKER_REF
    WORKER_REF = open_strapped() if strapped else open_inputs()[0]


def trial(params):
    seeds = STRAPPED_SEARCH_SEEDS if hasattr(WORKER_REF,"strap_ids") else SEARCH_SEEDS
    cases=[simulate(WORKER_REF,params,seed)[0] for seed in seeds]
    values=[objective(r) for r in cases]
    return float(.75*np.mean(values)+.25*max(values)),cases


def describe(r):
    if r["full"]:
        return "catches the step, lifts the trailing pole and holds on the right pole"
    if r["premature_liftoff"]:
        return "halts when the right pole rises before the measured lean gate"
    if r["no_lean"]:
        return "keeps the swing locked because the measured forward-lean gate never opens"
    if r["touchdown_s"] is None:
        return "starts the swing after the forward-lean gate and fails to plant the right pole"
    return "plants the right pole but does not finish the weight transfer"


def replay_best(ref,params,cases,name):
    chosen=min(cases,key=objective)["seed"]
    replay,trace=simulate(ref,params,chosen,record=True)
    if replay!=next(r for r in cases if r["seed"]==chosen):
        raise RuntimeError("best seed replay diverged")
    publish(ref,name,trace,"The state-triggered step "+describe(replay)+".")
    return chosen


def diagnose_strapped(ref):
    old=json.loads((HERE/"step-part6"/"larger-steps"/"validation.json").read_text())
    baseline=np.array([*(old["params"][name] for name in NAMES),.216])
    reports={}
    for label,params,repaired in (("straps-baseline",baseline,False),("catch-feedback",STRAPPED_INITIAL,True)):
        runs=[simulate(ref,params,seed,record=True,repaired=repaired) for seed in SEEDS]
        best,trace=min(runs,key=lambda run:objective(run[0]))
        publish(ref,label,trace,"The "+label.replace("-"," ")+" controller "+describe(best)+".")
        reports[label]=dict(params=params.tolist(),repaired=repaired,
                            cases=[result for result,_ in runs],
                            planted_traces={str(result["seed"]):trace for result,trace in runs
                                            if result["touchdown_s"] is not None})
        write_json(OUT/"diagnostics.json",reports)
        print(label, {key:sum(bool(result[key]) for result,_ in runs)
                     for key in ("swing","touchdown_s","fell","settled","full")}, "best",best,flush=True)


def search(ref,workers,population,round_limit,*,strapped=False):
    rng=np.random.default_rng(640)
    names,bounds,initial = (STRAPPED_NAMES,STRAPPED_BOUNDS,STRAPPED_INITIAL) if strapped else (NAMES,BOUNDS,INITIAL)
    span=bounds[:,1]-bounds[:,0]
    mean=(initial-bounds[:,0])/span
    sigma=np.full(len(mean),INITIAL_SIGMA)
    best=None
    stagnant=0
    elapsed=monotonic()
    history=[]
    converged=False
    write_json(OUT/"search-config.json",dict(
        bounds=dict(zip(names,bounds.tolist())),initial=dict(zip(names,initial.tolist())),
        initial_sigma=INITIAL_SIGMA,height_ceiling_at_step=[[.20,.028],[.40,.050]],
        population=population,workers=workers,seeds=STRAPPED_SEARCH_SEEDS if strapped else SEARCH_SEEDS))
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn"),initializer=init_worker,
                             initargs=(strapped,)) as pool:
        for generation in range(round_limit):
            if monotonic()-elapsed>=7200:
                break
            samples=np.clip(mean+rng.normal(size=(population,len(mean)))*sigma,0.,1.)
            samples[0]=mean
            if best:
                samples[1]=(best[1]-bounds[:,0])/span
            params=bounds[:,0]+samples*span
            ceiling=np.interp(params[:,STEP_INDEX],[.20,.40],[.028,.050])
            params[:,HEIGHT_INDEX]=np.minimum(params[:,HEIGHT_INDEX],ceiling)
            samples[:,HEIGHT_INDEX]=(params[:,HEIGHT_INDEX]-bounds[HEIGHT_INDEX,0])/span[HEIGHT_INDEX]
            reports=list(pool.map(trial,params))
            order=np.argsort([r[0] for r in reports])
            i=int(order[0])
            score,cases=reports[i]
            improved=best is None or score < best[0]-1e-9
            if improved:
                stagnant=0 if best is None or score < best[0]-.40 else stagnant+1
                best=(score,params[i].copy(),cases)
            else:
                stagnant+=1
            elite=samples[order[:max(4,population//5)]]
            mean=.25*mean+.75*elite.mean(axis=0)
            sigma=.3*sigma+.7*np.maximum(.025,elite.std(axis=0))
            history.append(dict(round=generation+1,score=best[0],sigma=sigma.tolist(),stagnant=stagnant,
                                sampled=len(reports),cases=best[2],params=dict(zip(names,best[1].tolist()))))
            write_json(OUT/"search.json",history)
            print("round",generation+1,"best",round(best[0],3),"progress",
                  [(r["swing"] is not None,r["touchdown_s"] is not None,r["full"]) for r in best[2]],
                  "sigma",round(float(sigma.max()),3),flush=True)
            converged=stagnant>=9 or (stagnant>=5 and sigma.max()<.06)
            replay_best(ref,best[1],best[2],f"round-{generation+1:03d}-best")
            if converged:
                break
    return best,history,"converged" if converged else "two-hour cap" if monotonic()-elapsed>=7200 else "round cap"


def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("diagnose","smoke","search","replays"))
    parser.add_argument("--workers",type=int,default=12)
    parser.add_argument("--population",type=int,default=32)
    parser.add_argument("--rounds",type=int,default=250)
    parser.add_argument("--v42",action="store_true",help="use the approved strapped v4.2 model")
    parser.add_argument("--out",type=type(HERE))
    args=parser.parse_args()
    if not (1<=args.workers<=24 and args.population>=8 and args.rounds>=1):
        parser.error("need 1–24 workers, at least 8 candidates and at least one round")
    OUT=args.out or (HERE/"step-part7" if args.v42 else HERE/"step-part6"/"larger-steps")
    OUT.mkdir(parents=True,exist_ok=True)
    ref = open_strapped() if args.v42 else open_inputs()[0]
    names = STRAPPED_NAMES if args.v42 else NAMES
    initial = STRAPPED_INITIAL if args.v42 else INITIAL
    if args.stage=="diagnose":
        if args.v42:
            diagnose_strapped(ref)
        else:
            diagnose(ref)
    elif args.stage=="smoke":
        result,trace=simulate(ref,initial,101,record=True)
        print(result,flush=True)
        publish(ref,"initial-controller",trace,"The initial state-triggered step "+describe(result)+".")
    elif args.stage=="replays":
        for row in json.loads((OUT/"search.json").read_text()):
            label=f'round-{row["round"]:03d}-best'
            if not (OUT/f"{label}.qpos.npz").exists():
                replay_best(ref,np.array([row["params"][name] for name in names]),row["cases"],label)
        gate=json.loads((OUT/"validation.json").read_text())
        replay_best(ref,np.array([gate["params"][name] for name in names]),gate["cases"],"validation-best")
    else:
        best,history,reason=search(ref,args.workers,args.population,args.rounds,strapped=args.v42)
        cases=[simulate(ref,best[1],seed)[0] for seed in SEEDS]
        selected=replay_best(ref,best[1],cases,"validation-best")
        summary=dict(params=dict(zip(names,best[1].tolist())),rounds=len(history),stop=reason,
                     full=sum(r["full"] for r in cases),falls=sum(r["fell"] for r in cases),
                     swings=sum(r["swing"] is not None for r in cases),
                     touchdowns=sum(r["touchdown_s"] is not None for r in cases),
                     best_seed=selected, cases=cases)
        write_json(OUT/"validation.json",summary)
        print({k:v for k,v in summary.items() if k!="cases"},flush=True)


if __name__=="__main__":
    main()
