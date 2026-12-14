"""Hand-led trailing pole and four-seed / twelve-seed walking gates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context

import mink
import mujoco
import numpy as np

import step_event as event
import step_multistep as walk
import step_swing_clearance as clear
from step_capture import OMEGA
from step_frozen_plant import load_inputs

OUT = event.HERE/"step-part11"
NORMAL = tuple(range(4))
LIFT_CLEARANCE = .060
MIN_LOAD_SHARE = .70
HAND_RISE = .016
START = dict(margin=.040,swing_s=.30,arc_gain=1.4,arc_clear=.03,lift_m=.08,hand_pull=60.,
             load_share=.45,knee_drop=.030,body_lean=1.,land_pitch=-.17,
             pitch_amplitude=.30,lift_rate=.70)
BOUNDS = dict(margin=(0.,.06),swing_s=(.22,.38),arc_gain=(1.,1.65),arc_clear=(.020,.045),
              lift_m=(.060,.100),hand_pull=(35.,65.),load_share=(.40,.55),knee_drop=(.015,.045),
              body_lean=(.80,1.15),land_pitch=(-.23,-.09),pitch_amplitude=(.18,.48),
              lift_rate=(.45,1.10))


class ForceTrace(clear.ClearanceStep):
    def __init__(self,ref,params,repaired,p):
        super().__init__(ref,params,repaired,p)
        self.force_rows = []
        self.knee_dof = [ref.m.joint(f"{side}_knee").dofadr[0] for side in ("left","right")]

    def command(self,d,t,com,v):
        control = super().command(d,t,com,v)
        if self.stance is None:
            return control
        st,sw,f = self.stance,1-self.stance,self.ref
        shoe,caps,_ = f.rig.loads()
        axial = event.strap_loads(f,d)
        applied = np.clip(f.kp*(control-d.qpos[f.rig.qadr])
                          +self.m.actuator_biasprm[:,2]*d.qvel[f.act_dof],-f.flim,f.flim)
        pad = d.geom_xmat[f.peg[sw]].reshape(3,3)[:,2]
        offset = float(pad@(d.geom_xpos[f.shoe[sw]]-d.geom_xpos[f.peg[sw]])-f.rel0[sw][0][2])
        total = float(sum(caps))
        requested = self.requested_torque
        self.force_rows.append(dict(t=float(t),phase=self.phase,step=len(self.steps)+1,stance=st,
            trailing_cap_mm=1000*float(d.geom_xpos[f.tip[sw],2]-self.floor_z-f.r),
            trailing_plate_normal_N=float(shoe[sw]),trailing_strap_axial_N=float(axial[sw]),
            shoe_plate_offset_mm=1000*offset,trailing_knee_velocity_rad_s=float(d.qvel[self.knee_dof[sw]]),
            caps_N=caps.tolist(),stance_share_measured=float(caps[st]/total) if total>1e-9 else None,
            stance_share_commanded=float(self.load_share if st else 1.-self.load_share),
            com_ahead_mm=1000*float(com[0]-d.geom_xpos[f.tip[st],0]),
            torque_requested_Nm=requested.tolist(),torque_applied_Nm=applied.tolist(),
            saturated=[name for name,req,lim in zip(self.act_names,requested,f.flim) if abs(req)>lim]))
        return control


def setup_options(candidate):
    return dict(min_step=.25,max_step=.35,com_ahead_m=0.,ahead_m=.08,
                clearance_m=LIFT_CLEARANCE,**candidate)


def simulate(ref,frozen,seed,candidate,controller,record=False):
    instances = []
    def make(*args):
        ctrl = controller(*args)
        instances.append(ctrl)
        return ctrl
    result,trace = walk.run(ref,frozen,seed,setup_options(candidate),controller=make,record=record)
    ctrl = instances[0]
    return result,trace,ctrl


def diagnose(ref,frozen):
    path = clear.OUT/"clearance-traces.json"
    saved = json.loads(path.read_text())
    results = []
    for seed in NORMAL:
        options = dict(min_step=.25,max_step=.35,com_ahead_m=0.,ahead_m=.080,clearance_m=.050)
        instances = []
        def make(*args):
            ctrl = ForceTrace(*args)
            instances.append(ctrl)
            return ctrl
        walk.run(ref,frozen,seed,options,controller=make)
        ctrl = instances[0]
        rows = ctrl.force_rows
        first = next((row for row in rows if row["trailing_strap_axial_N"]>50.),None)
        peak = max(rows,key=lambda r:r["trailing_strap_axial_N"])
        counts = {name:sum(name in row["saturated"] for row in rows) for name in ctrl.act_names}
        crossing = next((r for r in rows if r["com_ahead_mm"]>=0. and
                         (r["stance_share_measured"] or 0.)>=MIN_LOAD_SHARE),None)
        swing = [r for r in rows if r["phase"]=="ms_swing"]
        peak_swing = max(swing,key=lambda r:r["trailing_strap_axial_N"])
        results.append(dict(seed=seed,actuators=ctrl.act_names,limits_Nm=ref.flim.tolist(),
                            first_over_50=first,peak=peak,swing_peak=peak_swing,
                            earliest_load_crossing=crossing,saturation_counts=counts,ticks=rows))
        print("forces",seed,"onset",first["t"] if first else None,
              "peak",peak["t"],peak["trailing_strap_axial_N"],
              "normal",peak["trailing_plate_normal_N"],"knee",peak["trailing_knee_velocity_rad_s"],
              "saturated",[(name,n) for name,n in counts.items() if n],flush=True)
    saved["hand_lift_diagnostics"] = results
    event.write_json(path,saved)


class HandLift(ForceTrace):
    def __init__(self,ref,params,repaired,p):
        super().__init__(ref,params,repaired,p)
        self.conditions = None
        self.crossings = []
        self.hand_start = None
        self.pitch_start = None
        self.hand_task = None
        self.profile = []

    def advance(self,d,com,v,tips,shoes,caps):
        old_phase = self.phase
        st = self.stance
        if st is not None:
            total = float(sum(caps))
            share = float(caps[st]/total) if total>1e-9 else 0.
            self.conditions = share, float(caps[st])
            if self.phase=="ms_load" and self.pickup_allowed(com,tips[st]):
                step = len(self.steps)+1
                if not self.crossings or self.crossings[-1]["step"]!=step:
                    self.crossings.append(dict(step=step,t=float(d.time),share=share,
                                               front_N=float(caps[st]),rear_N=float(caps[1-st]),
                                               com_ahead_mm=1000*float(com[0]-tips[st,0])))
        super().advance(d,com,v,tips,shoes,caps)
        if old_phase!="ms_pickup" and self.phase=="ms_pickup":
            sw = 1-self.stance
            side = ("left","right")[sw]
            self.hand_start = d.site(f"{side}_palm").xpos.copy()
            self.tip_start = tips[sw].copy()
            self.pickup_start = float(d.time)
            self.pitch_start = self.measured_pole_angle(sw)
            self.hand_reach = float(np.linalg.norm(self.hand_start-self.tip_start))
            self.hand_task = mink.FrameTask(f"{side}_palm","site",[0.,0.,3.],0.)
        if self.phase not in ("ms_pickup","ms_swing"):
            self.hand_task = None

    def pickup_support_ready(self):
        return True

    def pickup_allowed(self,com,stance_tip):
        return (self.conditions is not None and self.conditions[0]>=MIN_LOAD_SHARE
                and self.conditions[1]>=20. and com[0]>=stance_tip[0])

    def targets(self,t,com,v):
        share,body,angles,com_target = super().targets(t,com,v)
        if self.phase not in ("ms_pickup","ms_swing"):
            return share,body,angles,com_target
        st,sw = self.stance,1-self.stance
        period = LIFT_CLEARANCE/self.p["lift_rate"]
        rise = event.c2_move(np.clip((t-self.pickup_start)/period,0.,1.))
        rate = event.c2_move(np.clip((t-self.pickup_start)/(2.*period),0.,1.))
        # The swing rotates the pole and attached plate about the wrist.
        # Angle increases during pickup and eases toward the landing angle.
        pitch_lift = self.pitch_start+self.p["pitch_amplitude"]*rate
        hand_target = self.hand_start+[0.,0.,HAND_RISE*rise]
        if self.phase=="ms_pickup":
            angles[sw] = pitch_lift
            theta0 = float(np.arctan2(self.pole0_axis[sw][0],self.pole0_axis[sw][2]))
            swing_back = self.hand_reach*(np.sin(theta0+angles[sw])-np.sin(theta0+self.pitch_start))
            self.cap_targets[sw,:2] = self.tip_start[:2]-[swing_back,0.]
        else:
            pace = event.c2_move(np.clip((t-self.ms_enter)/self.p["swing_s"],0.,1.))
            angles[sw] = (1.-pace)*pitch_lift+pace*self.p["land_pitch"]
            hand_target[0] += pace*(self.goal[0]-self.tip_start[0])
        axis0 = self.pole0_axis[sw]
        theta0 = float(np.arctan2(axis0[0],axis0[2]))
        measured_back = theta0+self.pitch_start
        pole_arc = self.hand_reach*(np.cos(measured_back)-np.cos(theta0+angles[sw]))
        # Pole rise plus a 16 mm palm-rise preference. During forward swing
        # maintain the clearance floor instead of dropping through vertical.
        height = HAND_RISE*rise + max(0.,pole_arc)
        if self.phase=="ms_swing":
            height = max(height,LIFT_CLEARANCE*rise,
                         self.peaked_z-self.floor_z-self.ref.r if self.peaked_z is not None else 0.)
        self.cap_targets[sw,2] = self.floor_z+self.ref.r+height
        if self.hand_task is not None:
            self.hand_task.set_target(mink.SE3.from_translation(hand_target))
        return share,body,angles,com_target

    def command(self,d,t,com,v):
        # Add the palm-height preference to the existing solve without
        # replacing the hard shoe-in-plate constraint.
        palm = self.hand_task
        if palm is not None:
            self.posture_tasks = (palm,)
        control = super().command(d,t,com,v)
        if palm is not None:
            sw = 1-self.stance
            side = ("left","right")[sw]
            hand = d.site(f"{side}_palm").xpos
            self.profile.append(dict(t=float(t),phase=self.phase,step=len(self.steps)+1,
                                target_cap_mm=1000*float(self.cap_targets[sw,2]-self.floor_z-self.ref.r),
                                measured_hand_rise_mm=1000*float(hand[2]-self.hand_start[2])))
        self.posture_tasks = ()
        return control

    def add_task_torque(self,d,requested):
        super().add_task_torque(d,requested)
        if self.phase in ("ms_pickup","ms_swing"):
            # The strapped foot is carried vertically by the pole and hand.
            # Leg motor effort tracks forward motion in swing, while removing
            # the instantaneous upward foot-on-pole pulling direction.
            sw = 1-self.stance
            f,m = self.ref,self.m
            side = ("left","right")[sw]
            mask = np.array([name.startswith(side+"_") for name in self.act_names]) & ~self.arm_mask
            if self.phase=="ms_pickup":
                requested[mask] = 0.
                return
            shoe = d.geom_xpos[f.shoe[sw]]
            n = d.geom_xmat[f.peg[sw]].reshape(3,3)[:,2]
            foot = event.point_jac(m,d,f.foot[sw],shoe)
            plate = event.point_jac(m,d,f.pole[sw],shoe)
            direction = (n@(foot-plate))[f.act_dof][mask]
            upward = float(direction@requested[mask])
            if upward>0.:
                requested[mask] -= direction*upward/(direction@direction+1e-8)


def evaluate(ref,frozen,seed,candidate,record=False):
    result,replay,ctrl = simulate(ref,frozen,seed,candidate,HandLift,record)
    step2 = {r["kind"]:r for r in ctrl.events if r["step"]==2}
    td,ds = step2.get("touchdown"),step2.get("descent")
    swing = [r for r in ctrl.samples if r["prior_touches"]==1 and r["phase"]=="ms_swing"]
    clearance = max((r["clearance_mm"] for r in swing),default=0.)
    eligible = bool(ds and ds["clearance_mm"]>50.)
    result.update(events=ctrl.events,load_crossings=ctrl.crossings,
                  peak_swing_clearance_mm=clearance,step2_td=td,step2_descent=ds,
                  peak_shoe_offset_mm=max((abs(r["shoe_plate_offset_mm"]) for r in ctrl.force_rows),default=0.),
                  peak_target_clearance_mm=max((r["target_cap_mm"] for r in ctrl.profile),default=0.),
                  passed=bool(eligible and td and .35<=td["vx"]<=.45 and abs(td["capture_error_mm"])<=20.
                              and result["peak_strap_N"]<50. and not result["fell"] and result["n_steps"]>=2))
    return result,replay,ctrl


def score(r):
    penalty = (12. if r["fell"] else 0.) + max(0.,r["peak_strap_N"]-50.)*.045
    penalty += 2.*max(0.,r["peak_shoe_offset_mm"]-10.)
    if not r["load_crossings"]:
        return 200.+penalty
    if not r["step2_descent"]:
        return 120.+penalty-.35*min(r["peak_swing_clearance_mm"],60.)
    if not (td:=r["step2_td"]):
        return 80.+penalty
    return (penalty+.04*max(0.,abs(td["capture_error_mm"])-20.)
            +80.*max(0.,abs(td["vx"]-.40)-.05)-5.*min(r["n_steps"],4)-40.*r["passed"])


def tally(cases):
    return dict(n=len(cases),passed=sum(r["passed"] for r in cases),
                falls=sum(r["fell"] for r in cases),steps=[r["n_steps"] for r in cases],
                load_crossings=sum(bool(r["load_crossings"]) for r in cases),
                descents=sum(bool(r["step2_descent"]) for r in cases),
                second_touchdown=sum(bool(r["step2_td"]) for r in cases))


def init_worker():
    global REF,FROZEN
    REF,FROZEN = load_inputs()


def evaluate_candidate(candidate):
    return [evaluate(REF,FROZEN,s,candidate)[0] for s in NORMAL]


def publish(ref,frozen,candidate,cases,label):
    best = min(cases,key=score)
    result,replay,ctrl = evaluate(ref,frozen,best["seed"],candidate,True)
    assert result==best
    if result["step2_td"]:
        description = f'records {result["n_steps"]} forward catches'
    elif result["load_crossings"]:
        description = "starts the hand-led lift but misses the second catch"
    else:
        description = "holds both poles down while waiting for the front load gate"
    event.publish(ref,label,replay,f"The hand-led controller {description}.")
    return dict(seed=best["seed"],ticks=ctrl.force_rows,profile=ctrl.profile)


def search(ref,frozen):
    OUT.mkdir(exist_ok=True)
    event.OUT = OUT
    rng = np.random.default_rng(411)
    base = [evaluate(ref,frozen,s,START)[0] for s in NORMAL]
    print("baseline",tally(base),flush=True)
    base_trace = publish(ref,frozen,START,base,"hand-lift-baseline")
    event.write_json(OUT/"baseline.json",dict(params=START,cases=base,trace=base_trace))
    names = tuple(BOUNDS)
    bounds = np.array(list(BOUNDS.values()))
    low,high = bounds.T
    mean = (np.array([START[k] for k in names])-low)/(high-low)
    sigma = np.full(len(mean),.23)
    best = (float(np.mean([score(r) for r in base])),START,base)
    history = []
    # Fixed round budget keeps this diagnostic search separate from full gait training.
    with ProcessPoolExecutor(max_workers=8,mp_context=get_context("spawn"),initializer=init_worker) as pool:
        for i in range(4):
            population = np.clip(mean+rng.normal(size=(16,len(mean)))*sigma,0.,1.)
            population[0] = (np.array([best[1][k] for k in names])-low)/(high-low)
            candidates = [dict(zip(names,(low+x*(high-low)).tolist())) for x in population]
            results = list(pool.map(evaluate_candidate,candidates))
            scores = [float(np.mean([score(r) for r in cases])) for cases in results]
            order = np.argsort(scores)
            chosen = int(order[0])
            if scores[chosen]<best[0]:
                best = (scores[chosen],candidates[chosen],results[chosen])
            elite = population[order[:4]]
            mean = .25*mean+.75*elite.mean(axis=0)
            sigma = .35*sigma+.65*np.maximum(.055,elite.std(axis=0))
            replay = publish(ref,frozen,best[1],best[2],f"round-{i+1:02d}-best")
            history.append(dict(round=i+1,score=best[0],params=best[1],counts=tally(best[2]),
                                cases=best[2],best_seed=replay["seed"]))
            event.write_json(OUT/"search.json",history)
            print("round",i+1,round(best[0],2),tally(best[2]),flush=True)
            if all(r["passed"] for r in best[2]):
                break
    gate = [evaluate(ref,frozen,s,best[1])[0] for s in event.SEEDS]
    trace = publish(ref,frozen,best[1],gate,"hand-lift-best")
    event.write_json(OUT/"panel.json",dict(params=best[1],four=dict(counts=tally(best[2]),cases=best[2]),
                                         twelve=dict(counts=tally(gate),cases=gate),trace=trace))
    print("gate",tally(gate),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("diagnose","search"))
    args = parser.parse_args()
    ref,frozen = load_inputs()
    if args.stage=="diagnose":
        diagnose(ref,frozen)
    else:
        search(ref,frozen)
