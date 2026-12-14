"""Planting-arm load, stance brake, retraction, and the next catch."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from time import monotonic

import mink
import mujoco
import numpy as np

import step_event as event
import step_multistep as walk
from step_capture import OMEGA
from step_frozen_plant import load_inputs
from step_hand_lift import simulate

OUT = event.HERE/"step-part14"
TRAIN = (101,102,103,104)
ARM_RAMP = .150
PITCH_RATE = .12
RETRACT_M, HOLD_S = .044,.300
STOP_LATCH_S = .050
BOUNDS = dict(knee_deg=(25.,40.),hip_gain=(.75,1.55),pitch_damping=(18.,60.),
              hand_share=(.10,.38),swing_s=(.23,.34),margin=(0.,.045))
START = dict(knee_deg=32.,hip_gain=1.12,pitch_damping=42.,hand_share=.24,swing_s=.28,margin=.025)


class CatchPhases(walk.MultiStep):
    horizon_s = 5.5

    def __init__(self,ref,params,repaired,p):
        super().__init__(ref,params,repaired,p)
        self.posture_tasks = ()
        self.knee_task = None
        self.phase_log = []
        self.strap_trace = []
        self.control_trace = []
        self.peak_tension = np.zeros(2)
        self.full_pd_peak = np.zeros(2)
        self.high_s = 0.
        self.max_high_s = 0.
        self.support_s = 0.
        self.max_support_s = 0.
        self.low_since = None
        self.hold_since = None
        self.arm_blend = 0.
        self.knee_pose_ok = False
        self.knee_deg_seen = None
        self.knee_ahead_seen = None
        self.pitch_rate = 0.
        self.retract_origin = None
        self.retract_foot_z = None
        self.cap_clear = None
        self.capture_errors = []
        self.leg_qpos = []
        self.leg_dofs = []
        for side in ("left","right"):
            joints = [ref.m.joint(f"{side}_{k}") for k in ("hip_pitch","knee","ankle_pitch")]
            self.leg_qpos.append(np.array([j.qposadr[0] for j in joints]))
            self.leg_dofs.append(np.array([j.dofadr[0] for j in joints]))

    def side_mask(self,side):
        return np.array([n.startswith(("left_","right_")[side]) for n in self.act_names])

    def init_catch(self,d,com,tips):
        super().init_catch(d,com,tips)
        self.catch_q = d.qpos.copy()
        self.catch_pole_angle = self.measured_pole_angle(self.stance)
        self.phase_log.append(dict(t=float(d.time),phase="ms_load",stance=self.stance))
        self.low_since = self.hold_since = self.retract_origin = self.retract_foot_z = self.cap_clear = None
        self.knee_task = None
        self.high_s = self.support_s = self.arm_blend = 0.

    def change_phase(self,t,phase):
        self.phase,self.ms_enter = phase,t
        self.phase_log.append(dict(t=t,phase=phase,stance=self.stance,pitch_rate=self.pitch_rate))

    def bend_reference(self,d):
        st = self.stance
        weights = np.zeros(self.m.nv)
        weights[self.leg_dofs[st]] = [9.,12.,4.]
        task = mink.PostureTask(self.m,weights,lm_damping=1e-5)
        self.bend_stamp = float(d.time)
        self.bend_q = d.qpos.copy()
        self.bend_goal = self.bend_q.copy()
        idx = self.leg_qpos[st]
        self.bend_goal[idx[0]] += .36*self.p["hip_gain"]
        self.bend_goal[idx[1]] = -np.deg2rad(self.p["knee_deg"])
        self.bend_goal[idx[2]] -= np.sum(self.bend_goal[idx[:2]]-self.bend_q[idx[:2]])
        bounds = self.m.jnt_range[self.m.actuator_trnid[:,0]]
        self.bend_goal[self.ref.rig.qadr] = np.clip(self.bend_goal[self.ref.rig.qadr],bounds[:,0],bounds[:,1])
        task.set_target(self.bend_q)
        self.knee_task = task

    def start_swing(self,d,t,tip,side):
        self.change_phase(t,"ms_swing")
        self.swing_t0 = t
        self.swing_start = tip.copy()
        self.goal = tip.copy()
        hand = d.site(f'{("left","right")[side]}_palm').xpos
        delta = hand-tip
        theta = np.arctan2(delta[0],delta[2])
        self.arc_lift = self.p["arc_gain"]*np.linalg.norm(delta)*(1.-np.cos(theta))+self.p["arc_clear"]

    def advance(self,d,com,v,tips,shoes,caps):
        if self.stance is None:
            super().advance(d,com,v,tips,shoes,caps)
            if self.stance is not None:
                self.capture_errors.append(self.steps[0][3])
            return
        t = float(d.time)
        st,sw = self.stance,1-self.stance
        ang = np.empty((3,self.m.nv))
        mujoco.mj_jacBody(self.m,d,None,ang,self.ref.pole[st])
        self.pitch_rate = float(ang[1]@d.qvel)
        pitch_quiet = abs(self.pitch_rate)<=PITCH_RATE
        front_loaded = caps[st]>=120.
        clearance = float(tips[sw,2]-self.floor_z-self.ref.r)
        knee = -float(np.degrees(d.qpos[self.leg_qpos[st][1]]))
        shin = d.xpos[self.m.body(f'{("left","right")[st]}_shin').id]
        knee_ahead = 1000*float(shin[0]-d.geom_xpos[self.ref.peg[st],0])
        if len(self.steps)==1 and front_loaded:
            self.knee_deg_seen = knee
            self.knee_ahead_seen = knee_ahead
            self.knee_pose_ok |= 25.<=knee<=40. and knee_ahead>0.
        if self.phase=="ms_load" and pitch_quiet and front_loaded:
            self.change_phase(t,"ms_bend")
            self.bend_reference(d)
        if self.phase in ("ms_load","ms_bend"):
            if shoes[sw]<30. and front_loaded:
                self.low_since = t if self.low_since is None else self.low_since
            else:
                self.low_since = None
            if (self.phase=="ms_bend" and self.low_since is not None and
                    t-self.low_since>=.050-1e-9 and pitch_quiet and front_loaded):
                self.retract_origin = tips[sw].copy()
                self.retract_foot_z = float(d.geom_xpos[self.ref.shoe[sw],2])
                self.change_phase(t,"ms_retract")
        foot_rise = (float(d.geom_xpos[self.ref.shoe[sw],2]-self.retract_foot_z)
                     if self.retract_foot_z is not None else 0.)
        retracted = foot_rise>=.040 and clearance>=.030
        if self.phase=="ms_retract" and retracted:
            self.hold_since = t
            self.change_phase(t,"ms_hold")
        if self.phase=="ms_hold" and self.hold_since is not None:
            if not retracted:
                self.hold_since = None
                self.change_phase(t,"ms_retract")
            elif t-self.hold_since>=HOLD_S-1e-9:
                self.change_phase(t,"ms_ready")
        if self.phase=="ms_ready" and front_loaded and com[0]>=tips[st,0] and v[0]>=.30:
            self.start_swing(d,t,tips[sw],sw)
        if self.phase in ("ms_swing","ms_plant"):
            age = t-self.ms_enter
            remaining = (max(self.p["swing_s"]-age,0.)+self.p["descent_s"] if self.phase=="ms_swing"
                         else max(self.p["descent_s"]-age,0.))
            xst = float(tips[st,0])
            self.xi_pred = xst+(com[0]+v[0]/OMEGA-xst)*np.exp(OMEGA*remaining)
            if self.phase=="ms_swing":
                self.goal[0] = np.clip(self.xi_pred+self.p["margin"],xst+.20,xst+.40)
                if age>=self.p["swing_s"]-1e-9 and tips[sw,0]>tips[st,0]:
                    self.descent_from = self.cap_targets[sw].copy()
                    self.change_phase(t,"ms_plant")
            if self.phase=="ms_plant" and self.cap_clear is not None and self.cap_clear>0.>=clearance:
                error = float(tips[sw,0]-(com[0]+v[0]/OMEGA))
                self.capture_errors.append(error)
                self.steps.append((t,sw,float(tips[sw,0]),error))
                self.stance = sw
                self.phase,self.ms_enter = "ms_load",t
                self.init_catch(d,com,tips)
                return
        self.cap_clear = clearance
        self.control_trace.append(dict(t=t,phase=self.phase,stance=st,pitch_rate_rad_s=self.pitch_rate,
              knee_deg=knee,knee_ahead_mm=knee_ahead,plate_N=shoes.tolist(),caps_N=caps.tolist(),
              clearance_mm=1000*clearance,foot_rise_mm=1000*foot_rise,com_from_tip_mm=1000*float(com[0]-tips[st,0]),vx=float(v[0])))

    def targets(self,t,com,v):
        if self.stance is None:
            return super().targets(t,com,v)
        st,sw = self.stance,1-self.stance
        phase = self.phase
        age = t-self.ms_enter
        a = event.c2_move(np.clip((t-self.catch_time)/ARM_RAMP,0.,1.))
        self.arm_blend = float(a)
        self.cap_targets[:] = self.catch_anchor
        body = np.deg2rad(4.)
        angles = [self.measured_pole_angle(i) for i in range(2)]
        target = self.catch_com.copy()
        front = self.catch_anchor[st]
        # During the braking stage the hip, knee and cap constraints determine
        # the pose. The arm sees a pitch-neutral target and applies vertical load.
        if self.knee_task is not None:
            bend = event.c2_move(np.clip((t-self.bend_stamp)/ARM_RAMP,0.,1.))
            self.knee_task.set_target((1.-bend)*self.bend_q+bend*self.bend_goal)
            target[0] = (1.-bend)*self.catch_com[0]+bend*(front[0]+.010)
            target[1] = (1.-bend)*self.catch_com[1]+bend*front[1]
            target[2] -= .045*bend
        lift_active = phase in ("ms_retract","ms_hold","ms_ready","ms_swing","ms_plant")
        if lift_active:
            if phase in ("ms_retract","ms_hold","ms_ready"):
                blend = event.c2_move(np.clip(age/.10,0.,1.)) if phase=="ms_retract" else 1.
                self.cap_targets[sw,:2] = self.retract_origin[:2]
                self.cap_targets[sw,2] = self.floor_z+self.ref.r+RETRACT_M*blend
            elif phase=="ms_swing":
                q = event.c2_move(np.clip(age/self.p["swing_s"],0.,1.))
                self.cap_targets[sw,:2] = (1.-q)*self.swing_start[:2]+q*self.goal[:2]
                self.cap_targets[sw,2] = self.floor_z+self.ref.r+max(RETRACT_M,self.arc_lift*np.sin(np.pi*q))
                angles[sw] = (1.-q)*angles[sw]+q*self.p["land_pitch"]
            else:
                q = event.c2_move(np.clip(age/self.p["descent_s"],0.,1.))
                goal = self.goal.copy()
                goal[2] = self.floor_z+self.ref.r-.002
                self.cap_targets[sw] = (1.-q)*self.descent_from+q*goal
                angles[sw] = self.p["land_pitch"]
        front_share = 1. if lift_active else .66+.30*a
        self.load_share = front_share if st else 1.-front_share
        return float(self.load_share),body,angles,target

    def scale_tracking_gains(self,kp,kv):
        if self.stance is None:
            return
        front_arm = self.side_mask(self.stance)&self.arm_mask
        a = self.arm_blend
        kp[front_arm] = (1.-a)*kp[front_arm]+a*self.ref.kp[front_arm]
        kv[front_arm] = (1.-a)*kv[front_arm]-a*self.m.actuator_biasprm[front_arm,2]

    def hand_pull(self,d,t):
        if self.stance is None:
            return super().hand_pull(d,t)
        self.arm_pull_N = 0.
        side = ("left","right")[self.stance]
        jac = event.point_jac(self.m,d,self.m.body(f"{side}_hand").id,d.site(f"{side}_palm").xpos)
        return (self.side_mask(self.stance)&self.arm_mask)*(-jac[2,self.ref.act_dof])*(
            self.ref.weight*self.p["hand_share"]*self.arm_blend)

    def add_task_torque(self,d,requested):
        if self.stance is None:
            return super().add_task_torque(d,requested)
        st,sw = self.stance,1-self.stance
        trailing_arm = self.side_mask(sw)&self.arm_mask
        # Taper every contribution, including inverse dynamics. With a zero
        # torque request the existing actuator conversion cancels servo damping.
        requested[trailing_arm] *= 1.-self.arm_blend
        stance_leg = self.side_mask(st)&~self.arm_mask
        jac = np.empty((3,self.m.nv))
        mujoco.mj_jacBody(self.m,d,None,jac,self.ref.pole[st])
        f = self.ref
        cap = event.point_jac(self.m,d,f.pole[st],d.geom_xpos[f.tip[st]]-[0.,0.,f.r])
        weld = d.efc_J.reshape(d.nefc,self.m.nv)[np.concatenate(event.strap_rows(f,d))]
        fixed = np.vstack((weld,cap))
        pitch = jac[1]-fixed.T@np.linalg.solve(fixed@fixed.T+.003*np.eye(len(fixed)),fixed@jac[1])
        limb = pitch[f.act_dof]*stance_leg
        requested -= np.clip(self.p["pitch_damping"]*self.pitch_rate*limb,-.25*f.flim,.25*f.flim)

    def command(self,d,t,com,v):
        self.posture_tasks = () if self.knee_task is None else (self.knee_task,)
        ctrl = super().command(d,t,com,v)
        if self.control_trace and self.control_trace[-1]["t"]==t and self.stance is not None:
            f = self.ref
            trailing = self.side_mask(1-self.stance)&self.arm_mask
            torque = np.clip(f.kp*(ctrl-d.qpos[f.rig.qadr])
                             +self.m.actuator_biasprm[:,2]*d.qvel[f.act_dof],-f.flim,f.flim)
            self.control_trace[-1].update(planting_arm_pd_fraction=self.arm_blend,
                trailing_arm_requested_peak_Nm=float(np.max(np.abs(self.requested_torque[trailing]))),
                trailing_arm_applied_peak_Nm=float(np.max(np.abs(torque[trailing]))))
        return ctrl

    def observe_substep(self,d,dt):
        signed = event.strap_loads(self.ref,d)
        self.peak_tension = np.maximum(self.peak_tension,signed)
        if self.stance is None:
            return
        st,sw = self.stance,1-self.stance
        f = self.ref
        plate,caps,_ = f.rig.loads()
        clearance = float(d.geom_xpos[f.tip[sw],2]-self.floor_z-f.r)
        self.strap_trace.append(dict(t=float(d.time-dt),phase=self.phase,stance=st,
                                     signed_N=signed.tolist(),arm_blend=self.arm_blend,front_cap_N=float(caps[st])))
        if self.arm_blend>=1.-1e-9 and caps[st]>=120.:
            self.full_pd_peak = np.maximum(self.full_pd_peak,signed)
            self.high_s = self.high_s+dt if signed[st]>150. else 0.
            self.max_high_s = max(self.max_high_s,self.high_s)
        else:
            self.high_s = 0.
        if len(self.steps)==1:
            qualified = plate[sw]<30. and clearance>=.030
            self.support_s = self.support_s+dt if qualified else 0.
            self.max_support_s = max(self.max_support_s,self.support_s)


def evaluate(ref,frozen,seed,params,record=False):
    r,replay,c = simulate(ref,frozen,seed,params,CatchPhases,record)
    second = c.steps[1] if len(c.steps)>=2 else None
    error = second[3] if second else None
    catch_pass = bool(second and abs(error)<=.020 and r["end_s"]>=second[0]+1.-1e-9)
    peak = float(max(c.peak_tension))
    assert abs(peak-r["peak_strap_N"])<1e-8
    r.update(phases=c.phase_log,unloaded_clear_ms=1000*c.max_support_s,
             unload_pass=c.max_support_s>=.100-1e-9,second_catch_pass=catch_pass,
             second_capture_error_mm=1000*error if second else None,knee_pose_pass=bool(c.knee_pose_ok),
             last_loaded_knee_deg=c.knee_deg_seen,last_loaded_knee_ahead_mm=c.knee_ahead_seen,
             full_pd_strap_peak_N=c.full_pd_peak.tolist(),sustained_front_tension_ms=1000*c.max_high_s,
             stop_owner=c.max_high_s>=STOP_LATCH_S-1e-9)
    return r,replay,c


def totals(cases):
    return dict(n=len(cases),first_touches=sum(r["n_steps"]>0 for r in cases),
                second_touches=sum(r["n_steps"]>1 for r in cases),
                **{k:sum(r[k] for r in cases) for k in ("unload_pass","second_catch_pass","knee_pose_pass","stop_owner","fell")},
                peak_tension_N=max(r["peak_strap_N"] for r in cases))


def ranking(cases):
    return (sum(r["unload_pass"] for r in cases),sum(r["second_catch_pass"] for r in cases),
            sum(r["knee_pose_pass"] for r in cases),
            sum(min(r["unloaded_clear_ms"],100.)-.04*max(0.,r["peak_strap_N"]-100.) for r in cases))


def worker_init():
    global REF,FROZEN
    REF,FROZEN = load_inputs()


def trial(params):
    return [evaluate(REF,FROZEN,s,params)[0] for s in TRAIN]


def save_replay(ref,frozen,cases,params,name):
    best = max(cases,key=lambda r:ranking([r])) if any(r["n_steps"] for r in cases) else cases[0]
    if best["n_steps"]==0:
        best = max((r for r in cases if r["n_steps"]),key=lambda r:ranking([r]),default=best)
    row,replay,ctrl = evaluate(ref,frozen,best["seed"],params,True)
    assert row==best
    event.OUT = OUT
    result = "takes a second step" if row["n_steps"]>1 else "tries to load the planted hand and keep the trailing pole clear"
    event.publish(ref,name,replay,f"The planting-hand controller {result}.")
    return dict(seed=best["seed"],control=ctrl.control_trace,strap_samples=ctrl.strap_trace)


def probe_one_ms(frozen,params):
    probe_ref,_ = load_inputs()
    probe_ref.m.opt.timestep = .001
    rows = []
    for seed in event.SEEDS:
        result,_,controller = evaluate(probe_ref,frozen,seed,params)
        rows.append(dict(seed=seed,strap_samples=controller.strap_trace,case=result))
    event.write_json(OUT/"strap-1ms.json",dict(timestep_s=.001,diagnostic_only=True,cases=rows,
                                             counts=totals([r["case"] for r in rows])))


def main():
    start = monotonic()
    OUT.mkdir(exist_ok=True)
    ref,frozen = load_inputs()
    baseline = [evaluate(ref,frozen,s,START)[0] for s in TRAIN]
    best = ranking(baseline),START,baseline
    initial = save_replay(ref,frozen,baseline,START,"round-00-pilot")
    event.write_json(OUT/"pilot.json",dict(params=START,counts=totals(baseline),cases=baseline,trace=initial))
    print("pilot",totals(baseline),flush=True)
    history = []
    reason = "STOP-OWNER"
    if not any(r["stop_owner"] for r in baseline):
        rng = np.random.default_rng(914)
        keys = tuple(BOUNDS)
        lo,hi = np.array(list(BOUNDS.values())).T
        span = hi-lo
        mean = (np.array(list(START.values()))-lo)/span
        sigma = np.full(len(keys),.22)
        stale = 0
        reason = "2 h limit"
        with ProcessPoolExecutor(max_workers=12,mp_context=get_context("spawn"),initializer=worker_init) as pool:
            while monotonic()-start<7200.:
                samples = np.clip(mean+rng.normal(size=(24,len(keys)))*sigma,0.,1.)
                samples[0] = (np.array([best[1][k] for k in keys])-lo)/span
                candidates = [dict(zip(keys,(lo+row*span).tolist())) for row in samples]
                cases = list(pool.map(trial,candidates))
                ranks = [ranking(c) for c in cases]
                order = sorted(range(len(ranks)),key=lambda i:ranks[i],reverse=True)
                j = order[0]
                if ranks[j]>best[0]:
                    best = ranks[j],candidates[j],cases[j]
                    stale = 0
                else:
                    stale += 1
                elite = samples[order[:5]]
                mean = .25*mean+.75*elite.mean(axis=0)
                sigma = .35*sigma+.65*np.maximum(.025,elite.std(axis=0))
                index = len(history)+1
                trace = save_replay(ref,frozen,best[2],best[1],f"round-{index:02d}-best")
                history.append(dict(round=index,params=best[1],cases=best[2],counts=totals(best[2]),seed=trace["seed"]))
                event.write_json(OUT/"search.json",history)
                print("round",index,totals(best[2]),flush=True)
                if any(r["stop_owner"] for r in best[2]):
                    reason = "STOP-OWNER"
                    break
                if stale>=7 or (stale>=4 and max(sigma)<.055):
                    reason = "converged"
                    break
    gate = [evaluate(ref,frozen,s,best[1])[0] for s in event.SEEDS]
    if any(r["stop_owner"] for r in gate):
        reason = "STOP-OWNER"
    replay = save_replay(ref,frozen,gate,best[1],"catch-phases-best")
    probe_one_ms(frozen,best[1])
    event.write_json(OUT/"panel.json",dict(reason=reason,rounds=len(history),params=best[1],train_seeds=TRAIN,
                     gate=totals(gate),cases=gate,replay=replay,gate_timestep_s=.002,
                     stop_owner_duration_ms=1000*STOP_LATCH_S))
    print("gate",reason,totals(gate),flush=True)


def diagnostics():
    path = OUT/"panel.json"
    panel = json.loads(path.read_text())
    ref,frozen = load_inputs()
    params = panel["params"]
    cases = [evaluate(ref,frozen,seed,params)[0] for seed in event.SEEDS]
    assert json.loads(json.dumps(cases))==panel["cases"]
    panel["replay"] = save_replay(ref,frozen,cases,params,"catch-phases-best")
    event.write_json(path,panel)
    probe_one_ms(frozen,params)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics",action="store_true",help="refresh traces for the frozen selected case")
    if parser.parse_args().diagnostics:
        diagnostics()
    else:
        main()
