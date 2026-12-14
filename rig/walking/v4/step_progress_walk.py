"""Cross the planted tip and start the next swing on measured progress."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from time import monotonic

import mujoco
import numpy as np

import step_event as event
import step_leg_brake as brake
from step_capture import OMEGA
from step_catch_phases import CatchPhases
from step_frozen_plant import load_inputs
from step_hand_lift import simulate

OUT = event.HERE/"step-part16"
TRAIN = (101,102,103,104)
DEADLINE = .250
START = dict(knee_deg=32.,hip_gain=1.30,hand_lift_N=16.,swing_s=.28,margin=.018,
             cross_target_m=.105,lift_threshold_m=.030,arm_clip=.05,swing_start_vx=.15)
BOUNDS = dict(knee_deg=(25.,40.),hip_gain=(.80,1.65),hand_lift_N=(8.,24.),swing_s=(.21,.34),
              margin=(0.,.045),cross_target_m=(.045,.16),lift_threshold_m=(.014,.030),
              arm_clip=(.022,.05),swing_start_vx=(.15,.24))


class ProgressWalk(CatchPhases):
    def __init__(self,ref,params,repaired,p):
        super().__init__(ref,params,repaired,p)
        self.failure = None
        self.progress_log = []
        self.lift_samples = []
        self.cross_sample = None
        self.clearance_sample = None
        self.deadline_trace = None
        self.peak_actual_arm_ratio = 0.
        self.peak_servo_arm_ratio = 0.
        self.ablation_rows = []
        self.grip_at_contact = self.p.get("diagnostic_contact_only",False)

    def grip_only(self):
        return not self.grip_at_contact or self.stance is not None

    def init_catch(self,d,com,tips):
        super().init_catch(d,com,tips)
        self.bend_reference(d)
        self.cross_anchor = self.catch_anchor[self.stance].copy()

    def store_progress(self,d,tips,com,v,caps):
        st = self.stance
        sw = 1-st
        first = len(self.steps)==1
        age = float(d.time)-self.catch_time
        x = float(com[0]-tips[st,0])
        height = float(tips[sw,2]-self.floor_z-self.ref.r)
        jac = np.empty((3,self.m.nv))
        mujoco.mj_jacBody(self.m,d,None,jac,self.ref.pole[st])
        axis = d.xmat[self.ref.pole[st]].reshape(3,3)[:,2]
        row = dict(t=float(d.time),age_s=age,phase=self.phase,step=len(self.steps)+1,stance=st,
                   com_from_tip_mm=1000*x,vx=float(v[0]),front_cap_N=float(caps[st]),rear_cap_N=float(caps[sw]),
                   rear_clearance_mm=1000*height,pitch_deg=float(np.degrees(np.arctan2(axis[0],axis[2]))),
                   pitch_rate_rad_s=float(jac[1]@d.qvel),strap_signed_N=event.strap_loads(self.ref,d).tolist())
        self.progress_log.append(row)
        if first and age<=.200+1e-9 and x>0. and v[0]>=.20 and self.cross_sample is None:
            self.cross_sample = row
        if first and self.phase in ("ms_swing","ms_plant") and height>=.030 and v[0]>=.15 and self.clearance_sample is None:
            self.clearance_sample = row
        return row,x,height

    def advance(self,d,com,v,tips,shoes,caps):
        if self.stance is None:
            # Preserve the original, hard forward-lean trigger and first-swing
            # timing. Only actuator authority changes under grip-only.
            super().advance(d,com,v,tips,shoes,caps)
            return
        st,sw = self.stance,1-self.stance
        t = float(d.time)
        row,x,clear = self.store_progress(d,tips,com,v,caps)
        if self.phase=="ms_load":
            feasible = (x > -self.p["lift_threshold_m"] and caps[st]>=80.
                        and v[0]>=self.p["swing_start_vx"])
            if feasible and (row["age_s"]<=DEADLINE+1e-9 or self.p.get("late_probe",False)):
                self.lift_samples.append(row)
                self.start_swing(d,t,tips[sw],sw)
            elif row["age_s"]>=DEADLINE-1e-9 and self.deadline_trace is None:
                self.deadline_trace = row
                if not self.p.get("late_probe",False):
                    self.failure = "no joint CoM progress, forward speed, and front-contact sample by 250 ms"
                    return
        if self.phase in ("ms_swing","ms_plant"):
            age = t-self.ms_enter
            remaining = (max(self.p["swing_s"]-age,0.)+self.p["descent_s"] if self.phase=="ms_swing"
                         else max(self.p["descent_s"]-age,0.))
            xst = float(tips[st,0])
            xi = float(com[0]+v[0]/OMEGA)
            self.xi_pred = xst+(xi-xst)*np.exp(OMEGA*remaining)
            if self.phase=="ms_swing":
                self.goal[0] = float(np.clip(self.xi_pred+self.p["margin"],xst+.20,xst+.40))
                if age>=self.p["swing_s"]-1e-9 and tips[sw,0]>tips[st,0]:
                    self.descent_from = self.cap_targets[sw].copy()
                    self.change_phase(t,"ms_plant")
            if self.phase=="ms_plant" and self.cap_clear is not None and self.cap_clear>0.>=clear:
                error = float(tips[sw,0]-xi)
                self.capture_errors.append(error)
                self.steps.append((t,sw,float(tips[sw,0]),error))
                self.stance = sw
                self.phase,self.ms_enter = "ms_load",t
                self.init_catch(d,com,tips)
                return
        self.cap_clear = clear

    def targets(self,t,com,v):
        if self.stance is None:
            return super().targets(t,com,v)
        st,sw = self.stance,1-self.stance
        self.cap_targets[:] = self.catch_anchor
        target = self.catch_com.copy()
        age = t-self.catch_time
        progress = event.c2_move(np.clip(age/.20,0.,1.))
        front = self.cross_anchor
        # Carry the posture forward on the new support, with no pitch-rate
        # target and no horizontal braking wrench.
        goal = max(front[0]+self.p["cross_target_m"],com[0]+.018)
        target[0] = (1.-progress)*self.catch_com[0]+progress*goal
        target[1] = (1.-progress)*self.catch_com[1]+progress*(front[1]+.012*np.sign(-front[1]))
        target[2] -= .030*progress
        self.knee_task.set_target((1.-progress)*self.bend_q+progress*self.bend_goal)
        angles = [self.measured_pole_angle(i) for i in range(2)]
        phase = self.phase
        if phase=="ms_swing":
            elapsed = t-self.ms_enter
            f = event.c2_move(np.clip(elapsed/self.p["swing_s"],0.,1.))
            up = event.c2_move(np.clip(elapsed/.090,0.,1.))
            self.cap_targets[sw,:2] = self.swing_start[:2]+f*(self.goal[:2]-self.swing_start[:2])
            # Retain the measured rear-pole arc. The hand only adds a small
            # upward torque; closure carries the foot with the plate.
            height = max(.052*up,self.arc_lift*np.sin(np.pi*f))
            self.cap_targets[sw,2] = self.swing_start[2]+height
        elif phase=="ms_plant":
            f = event.c2_move(np.clip((t-self.ms_enter)/self.p["descent_s"],0.,1.))
            goal = self.goal.copy()
            goal[2] = self.floor_z+self.ref.r-.002
            self.cap_targets[sw] = (1.-f)*self.descent_from+f*goal
        requested_front_share = 1. if phase in ("ms_swing","ms_plant") else .60+.32*progress
        self.load_share = requested_front_share if st else 1.-requested_front_share
        return float(self.load_share),np.deg2rad(5.),angles,target

    def scale_tracking_gains(self,kp,kv):
        if self.grip_only():
            kp[self.arm_mask] = 0.
            kv[self.arm_mask] = 0.
        else:
            super().scale_tracking_gains(kp,kv)

    def hand_pull(self,d,t):
        if not self.grip_only():
            return super().hand_pull(d,t)
        return np.zeros(self.m.nu)

    def add_task_torque(self,d,requested):
        if not self.grip_only():
            return super().add_task_torque(d,requested)
        requested[self.arm_mask] = 0.
        side = 1 if self.stance is None and self.phase in ("pull","swing") else (
            1-self.stance if self.stance is not None and self.phase=="ms_swing" else None)
        if side is not None:
            arm = self.side_mask(side)&self.arm_mask
            lift = brake.vertical_arm_jacobian(self.ref,d,side)
            limit = self.p["arm_clip"]*self.ref.flim[arm]
            requested[arm] = np.clip(self.p["hand_lift_N"]*lift[arm],-limit,limit)

    def command(self,d,t,com,v):
        if self.grip_only():
            for task in self.poles:
                task.set_orientation_cost([0.,0.,0.])
        result = super().command(d,t,com,v)
        if self.grip_only():
            f = self.ref
            arm = self.arm_mask
            # The inherited mount blend also gets capped. Choose the bounded
            # servo target closest to the requested small torque.
            damping = self.m.actuator_biasprm[:,2]*d.qvel[f.act_dof]
            torque = f.kp*(result-d.qpos[f.rig.qadr])+damping
            lim = self.p["arm_clip"]*f.flim[arm]
            limited = np.clip(torque[arm],-lim,lim)
            result[arm] = np.clip(d.qpos[f.rig.qadr[arm]]+(limited-damping[arm])/f.kp[arm],
                                  f.rig.lo[arm],f.rig.hi[arm])
        return result

    def ablation_window(self,d,dt):
        if not self.lift_samples:
            return None
        first = self.lift_samples[0]
        t = float(d.time-dt)
        return first if first["t"]-1e-9<=t<first["t"]+.150-1e-9 else None

    def add_rear_ablation(self,d):
        if not self.lift_samples:
            return
        group = self.p.get("ablate_rear")
        first = self.lift_samples[0]
        side = 1-first["stance"]
        names = ("hip","knee","ankle") if group=="all" else (group,)
        mask = self.side_mask(side)&np.array([any(n and n in a for n in names) for a in self.act_names])
        if not np.any(mask):
            return
        f = self.ref
        dofs = f.act_dof[mask]
        d.qfrc_applied[dofs] = 0.
        if self.ablation_window(d,0.) is not None:
            servo = f.kp[mask]*(d.ctrl[mask]-d.qpos[f.rig.qadr[mask]])+self.m.actuator_biasprm[mask,2]*d.qvel[dofs]
            d.qfrc_applied[dofs] = -np.clip(servo,-f.flim[mask],f.flim[mask])

    def prepare_substep(self,d,dt):
        if not self.grip_only():
            return
        # Apply the clip to net internal joint torque. The frozen position
        # servo can otherwise exceed a small limit between 12 ms commands,
        # especially while its control angle is bounded at a joint stop.
        f = self.ref
        arm = self.arm_mask
        dof = f.act_dof[arm]
        servo = f.kp[arm]*(d.ctrl[arm]-d.qpos[f.rig.qadr[arm]])+self.m.actuator_biasprm[arm,2]*d.qvel[dof]
        servo = np.clip(servo,-f.flim[arm],f.flim[arm])
        limit = self.p["arm_clip"]*f.flim[arm]
        d.qfrc_applied[dof] = np.clip(servo,-limit,limit)-servo
        if self.p.get("ablate_rear"):
            self.add_rear_ablation(d)

    def observe_substep(self,d,dt):
        super().observe_substep(d,dt)
        if self.grip_only():
            arm = self.arm_mask
            raw = d.actuator_force[arm]
            net = raw+d.qfrc_applied[self.ref.act_dof[arm]]
            self.peak_servo_arm_ratio = max(self.peak_servo_arm_ratio,float(np.max(np.abs(raw)/self.ref.flim[arm])))
            self.peak_actual_arm_ratio = max(self.peak_actual_arm_ratio,float(np.max(np.abs(net)/self.ref.flim[arm])))

        if self.p.get("collect_ablation") and (first:=self.ablation_window(d,dt)) is not None:
            f = self.ref
            st,sw = first["stance"],1-first["stance"]
            _,caps,_ = f.rig.loads()
            shoe = f.shoe[sw]
            size = f.m.geom_size[shoe]
            heel = d.geom_xpos[shoe]+d.geom_xmat[shoe].reshape(3,3)@[-size[0],0.,-size[2]]
            ankle = self.m.actuator(f'{("left","right")[sw]}_ankle_pitch').id
            self.ablation_rows.append(dict(t=float(d.time-dt),rear_cap_N=float(caps[sw]),
                front_cap_N=float(caps[st]),straps_N=event.strap_loads(f,d).tolist(),heel_z=float(heel[2]),
                rear_ankle_Nm=float(d.actuator_force[ankle]+d.qfrc_applied[f.act_dof[ankle]])))


def evaluate(ref,frozen,seed,p,record=False,controller=ProgressWalk):
    r,replay,c = simulate(ref,frozen,seed,p,controller,record)
    td = c.steps[1] if len(c.steps)>=2 else None
    error = td[3] if td else None
    r.update(cross_pass=c.cross_sample is not None,cross_sample=c.cross_sample,
             clearance_pass=c.clearance_sample is not None,clearance_sample=c.clearance_sample,
             second_pass=bool(td and abs(error)<=.020),second_error_mm=1000*error if td else None,
             strap_pass=r["peak_strap_N"]<100.,lift_samples=c.lift_samples,failed_fast=bool(c.failure),
             deadline=c.deadline_trace,peak_actual_arm_ratio=c.peak_actual_arm_ratio,
             peak_servo_arm_ratio=c.peak_servo_arm_ratio)
    return r,replay,c


def counts(rows):
    return dict(n=len(rows),first_touches=sum(r["n_steps"]>=1 for r in rows),
                second_touches=sum(r["n_steps"]>=2 for r in rows),
                lift=sum(bool(r["lift_samples"]) for r in rows),
                **{k:sum(r[k] for r in rows) for k in ("cross_pass","clearance_pass","second_pass","strap_pass",
                                                       "fell","failed_fast")},
                peak_strap_N=max(r["peak_strap_N"] for r in rows),
                peak_arm_ratio=max(r["peak_actual_arm_ratio"] for r in rows))


def rank(cases):
    cost = 0.
    for r in cases:
        cost += .045*max(0.,r["peak_strap_N"]-100.)
        if r["second_error_mm"] is not None:
            cost += .035*abs(r["second_error_mm"])
        if not r["n_steps"]:
            cost += 35.
        if r["deadline"]:
            cost += .075*max(0.,-30.-r["deadline"]["com_from_tip_mm"])
    return (sum(r["second_pass"] for r in cases),sum(r["n_steps"]>=2 for r in cases),
            sum(r["clearance_pass"] for r in cases),sum(r["cross_pass"] for r in cases),
            sum(bool(r["lift_samples"]) for r in cases),-cost)


def init_worker():
    global REF,FROZEN
    REF,FROZEN = load_inputs()


def trial(params):
    return [evaluate(REF,FROZEN,seed,params)[0] for seed in TRAIN]


def publish(ref,frozen,p,cases,label):
    best = max(cases,key=lambda r:rank([r]))
    row,replay,c = evaluate(ref,frozen,best["seed"],p,True)
    assert row==best
    if row["n_steps"]>=2:
        desc = "plants the trailing pole on its next step"
    elif row["lift_samples"]:
        desc = "starts the trailing swing but fails to plant it"
    elif row["n_steps"]:
        desc = "reaches the first catch and misses the progress trigger"
    else:
        desc = "keeps the first swing locked because the lean gate never opens"
    event.OUT = OUT
    event.publish(ref,label,replay,f"The grip-only controller {desc}.")
    return dict(seed=row["seed"],ticks=c.progress_log,strap_samples=c.strap_trace)


def search(ref,frozen):
    start = monotonic()
    keys = tuple(BOUNDS)
    lo,hi = np.array(list(BOUNDS.values())).T
    span = hi-lo
    centre = (np.array([START[k] for k in keys])-lo)/span
    sigma = np.full(len(keys),.18)
    rng = np.random.default_rng(1116)
    base = [evaluate(ref,frozen,seed,START)[0] for seed in TRAIN]
    best = rank(base),START,base
    print("initial",counts(base),flush=True)
    history = []
    stale = 0
    reason = "2 h limit"
    with ProcessPoolExecutor(max_workers=12,mp_context=get_context("spawn"),initializer=init_worker) as pool:
        while monotonic()-start<7200.:
            samples = np.clip(centre+rng.normal(size=(20,len(keys)))*sigma,0.,1.)
            samples[0] = (np.array([best[1][k] for k in keys])-lo)/span
            params = [dict(zip(keys,(lo+x*span).tolist())) for x in samples]
            cases = list(pool.map(trial,params))
            ranks = [rank(rows) for rows in cases]
            order = sorted(range(len(ranks)),key=lambda j:ranks[j],reverse=True)
            j = order[0]
            value = ranks[j]
            stale = 0 if value[:5]>best[0][:5] or value[-1]>best[0][-1]+.10 else stale+1
            if value>best[0]:
                best = value,params[j],cases[j]
            elite = samples[order[:4]]
            centre = .25*centre+.75*elite.mean(axis=0)
            sigma = .35*sigma+.65*np.maximum(.025,elite.std(axis=0))
            index = len(history)+1
            replay = publish(ref,frozen,best[1],best[2],f"round-{index:02d}-best")
            history.append(dict(round=index,params=best[1],counts=counts(best[2]),cases=best[2],replay_seed=replay["seed"]))
            event.write_json(OUT/"search.json",history)
            print("round",index,counts(best[2]),flush=True)
            if stale>=6 or (stale>=4 and max(sigma)<.06):
                reason = "converged"
                break
    gate = [evaluate(ref,frozen,seed,best[1])[0] for seed in event.SEEDS]
    replay = publish(ref,frozen,best[1],gate,"progress-walk-best")
    event.write_json(OUT/"panel.json",dict(rounds=len(history),reason=reason,params=best[1],train_seeds=TRAIN,
                     gate=counts(gate),cases=gate,replay=replay))
    print("gate",counts(gate),flush=True)


class HistoricalPeak(brake.LegBrake):
    """Locate the old reported peak relative to the new lift geometry."""
    def __init__(self,ref,params,repaired,p):
        super().__init__(ref,params,repaired,p)
        self.global_peak = dict(N=0.)
        self.first_progress = None

    def observe_substep(self,d,dt):
        super().observe_substep(d,dt)
        f = self.ref
        force = event.strap_loads(f,d)
        i = int(np.argmax(force))
        t = float(d.time-dt)
        if force[i]>self.global_peak["N"]:
            self.global_peak = dict(N=float(force[i]),t=t,phase=self.phase,side=i)
        if self.stance is None or self.first_progress is not None:
            return
        st = self.stance
        _,caps,_ = f.rig.loads()
        com,v = event.com_state(f,d)
        x = float(com[0]-d.geom_xpos[f.tip[st],0])
        if x>-.030 and caps[st]>=80. and v[0]>=.15:
            self.first_progress = dict(t=t,age_s=t-self.catch_time,com_from_tip_mm=1000*x,
                                       front_cap_N=float(caps[st]),vx=float(v[0]))


def historical_peak(ref,frozen):
    old = json.loads((brake.OUT/"minimum-arm.json").read_text())
    selected = max(old["cases"],key=lambda r:r["peak_strap_N"])
    result,_,ctrl = simulate(ref,frozen,selected["seed"],old["params"],HistoricalPeak)
    assert result["peak_strap_N"]==selected["peak_strap_N"]==ctrl.global_peak["N"]
    return dict(seed=selected["seed"],peak=ctrl.global_peak,first_progress=ctrl.first_progress)


def ablation(ref,frozen):
    # Use the nominal live trigger on the one training seed known to lift.
    # Each intervention starts from the same deterministic pre-lift trajectory.
    seed = 101
    rows = []
    for group in (None,"hip","knee","ankle","all"):
        options = dict(START,collect_ablation=True,ablate_rear=group)
        result,replay,c = evaluate(ref,frozen,seed,options,True)
        samples = c.ablation_rows
        if not samples:
            raise RuntimeError("nominal one-seed ablation has no trigger")
        first = result["lift_samples"][0]
        before = [x for x in c.strap_trace if x["t"] < first["t"]-1e-9]
        case = dict(group=group or "baseline",lift=first,
                    pre_lift_peak_N=max((max(x["signed_N"]) for x in before),default=0.),
                    rear_cap_mean_N=float(np.mean([r["rear_cap_N"] for r in samples])),
                    peak_signed_strap_N=float(np.max([r["straps_N"] for r in samples])),
                    heel_rise_mm=1000*(max(r["heel_z"] for r in samples)-samples[0]["heel_z"]),
                    samples=samples,trajectory=result)
        rows.append(case)
        print(case["group"],round(case["rear_cap_mean_N"],1),round(case["peak_signed_strap_N"],1),flush=True)
        if group in (None,"all"):
            event.OUT = OUT
            event.publish(ref,f"rear-ablation-{case['group']}",replay,
                          "The live progress trigger starts a rear swing for a joint torque comparison.")
    event.write_json(OUT/"rear-leg-ablation.json",dict(seed=seed,window_s=.150,
                     previous_minimum_arm_peak=historical_peak(ref,frozen),cases=rows))



if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("ablation","search"))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.stage=="ablation":
        ablation(*load_inputs())
    else:
        search(*load_inputs())
