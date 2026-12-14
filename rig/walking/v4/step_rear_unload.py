"""Frozen-vector rear unload, then a coupled hand-and-knee lift."""
import argparse
import json

import numpy as np

import step_event as event
import step_progress_walk as previous
from step_frozen_plant import load_inputs
from step_hand_lift import simulate

OUT = event.HERE/"step-part17"
RAMP_S = .150
QUIET_S = .050
KNEE_GAIN = .30  # N m per N; at most 3 N m per 10 N of excess tension.
KNEE_MAX = 12.   # N m
HIP_NAMES = ("left_hip_pitch","right_hip_pitch")
KNEE_NAMES = ("left_knee","right_knee")


class RearUnload(previous.ProgressWalk):
    def __init__(self,ref,params,repaired,p):
        super().__init__(ref,params,repaired,p)
        self.hip = [self.m.actuator(n).id for n in HIP_NAMES]
        self.knee = [self.m.actuator(n).id for n in KNEE_NAMES]
        self.unload = None
        self.lift_command_s = None
        self.liftoff_s = None
        self.cross_250 = None
        self.quiet_since = None
        self.quiet_duration = 0.
        self.max_quiet = 0.
        self.pre_liftoff_quiet_ms = None
        self.pre_liftoff_qualified = False
        self.late_clear = None
        self.recontact = False
        self.lift_window_end = None
        self.max_hip_extension = 0.
        self.max_plate_offset = 0.
        self.force_samples = []
        self.last_foot_feedback = 0.
        self.assist_started = None

    def ramp(self,t):
        return float(event.c2_move(np.clip((t-self.lift_command_s)/RAMP_S,0.,1.))) if self.lift_command_s is not None else 0.

    def advance(self,d,com,v,tips,shoes,caps):
        if self.stance is None:
            super().advance(d,com,v,tips,shoes,caps)
            return
        st,sw = self.stance,1-self.stance
        t = float(d.time)
        age = t-self.catch_time
        x = float(com[0]-tips[st,0])
        if len(self.steps)==1 and age<=.250+1e-9 and x>0. and self.cross_250 is None:
            self.cross_250 = dict(t=t,age_ms=1000*age,vx=float(v[0]),x_mm=1000*x)
        if self.phase=="ms_load" and self.unload is None:
            if (x > -self.p["lift_threshold_m"] and caps[st]>=80.
                    and v[0]>=self.p["swing_start_vx"] and age<=previous.DEADLINE+1e-9):
                row,_,_ = self.store_progress(d,tips,com,v,caps)
                self.unload = dict(row,plate_N=float(shoes[sw]),strap_N=float(row["strap_signed_N"][sw]),
                                   hand_z=float(d.site(f'{("left","right")[sw]}_palm').xpos[2]))
                self.change_phase(t,"ms_unload")
                return
        if self.phase=="ms_unload":
            self.store_progress(d,tips,com,v,caps)
            if (self.quiet_duration>=QUIET_S-1e-9 and shoes[sw]<20.
                    and event.strap_loads(self.ref,d)[sw]<50.):
                self.lift_command_s = t
                self.lift_samples.append(dict(t=t,age_s=age,stance=st,plate_N=float(shoes[sw]),
                                              strap_N=float(event.strap_loads(self.ref,d)[sw]),
                                              quiet_ms=1000*self.quiet_duration,vx=float(v[0])))
                self.start_swing(d,t,tips[sw],sw)
            return
        super().advance(d,com,v,tips,shoes,caps)

    def targets(self,t,com,v):
        share,body,angles,goal = super().targets(t,com,v)
        if self.phase=="ms_swing" and self.lift_command_s is not None:
            sw = self.unload["stance"]^1
            # One envelope drives the prescribed height, hand assist and
            # additional knee flexion. Keep the parent's measured swing arc.
            z = float(self.cap_targets[sw,2])
            self.cap_targets[sw,2] = self.swing_start[2]+self.ramp(t)*max(.052,z-self.swing_start[2])
        return share,body,angles,goal

    def foot_offset(self,d,sw):
        f = self.ref
        n = d.geom_xmat[f.peg[sw]].reshape(3,3)[:,2]
        return float(n@(d.geom_xpos[f.shoe[sw]]-d.geom_xpos[f.peg[sw]])-f.rel0[sw][0][2])

    def add_task_torque(self,d,requested):
        super().add_task_torque(d,requested)
        if self.unload is None:
            return
        st = self.unload["stance"]
        if self.stance!=st:
            return
        sw = 1-st
        # Hip pitch extension is prohibited from the progress trigger.
        # Choose zero, not an added hip torquing bias.
        requested[self.hip[sw]] = 0.
        tension = float(event.strap_loads(self.ref,d)[sw])
        foot = abs(self.foot_offset(d,sw))
        guard = float(np.clip((.010-foot)/.004,0.,1.))
        # The knee's flexion direction is negative in this rig.
        feedback = min(KNEE_MAX,KNEE_GAIN*max(0.,tension-40.))*guard
        self.last_foot_feedback = feedback
        requested[self.knee[sw]] -= feedback
        if self.phase=="ms_swing":
            requested[self.side_mask(sw)&self.arm_mask] *= self.ramp(float(d.time))
            requested[self.knee[sw]] -= 4.*self.ramp(float(d.time))*guard

    def prepare_substep(self,d,dt):
        super().prepare_substep(d,dt)
        if self.unload is None:
            return
        st,sw = self.unload["stance"],1-self.unload["stance"]
        f = self.ref
        hip = self.hip[sw]
        dof = f.act_dof[hip]
        if self.stance==st:
            # Cancel the residual position-servo effort each physics substep,
            # including damping or control-angle saturation.
            servo = f.kp[hip]*(d.ctrl[hip]-d.qpos[f.rig.qadr[hip]])+self.m.actuator_biasprm[hip,2]*d.qvel[dof]
            d.qfrc_applied[dof] = -np.clip(servo,-f.flim[hip],f.flim[hip])
        elif not self.p.get("ablate_rear"):
            d.qfrc_applied[dof] = 0.
        if self.p.get("trunk_assist"):
            self.apply_diagnostic_assist(d,dt)

    def apply_diagnostic_assist(self,d,dt):
        window = float(d.time)-self.unload["t"]
        f = self.ref
        wrench = d.xfrc_applied[f.rider]
        wrench[:] = 0.
        group = self.p.get("diagnostic_rear_group")
        dofs = None
        if group is not None:
            sw = 1-self.unload["stance"]
            fields = ("hip","knee","ankle") if group=="all" else (group,)
            mask = self.side_mask(sw)&np.array([any(item in name for item in fields) for name in self.act_names])
            dofs = f.act_dof[mask]
            # Clear the previous substep's non-hip ablation when its window
            # ends; the fixed pitch-hip zeroing still remains in force.
            extra_dofs = dofs[dofs!=f.act_dof[self.hip[sw]]]
            d.qfrc_applied[extra_dofs] = 0.
        if not 0.<=window<.150-1e-9:
            return
        if self.assist_started is None:
            self.assist_started = max(float(d.qpos[2]),float(f.q0[2]-.02))
        # Temporary diagnostic support only. A vertical support and a bounded
        # roll/pitch stabilizer keep the ablation window observable.
        wrench[2] = np.clip(.45*f.weight+2800.*(self.assist_started-d.qpos[2])-420.*d.qvel[2],
                            0.,1.30*f.weight)
        up = d.xmat[f.rider].reshape(3,3)[:,2]
        wrench[3] = np.clip(900.*up[1]-90.*d.qvel[3],-300.,300.)
        wrench[4] = np.clip(-900.*up[0]-90.*d.qvel[4],-300.,300.)
        if dofs is not None:
            servo = f.kp[mask]*(d.ctrl[mask]-d.qpos[f.rig.qadr[mask]])+self.m.actuator_biasprm[mask,2]*d.qvel[dofs]
            d.qfrc_applied[dofs] = -np.clip(servo,-f.flim[mask],f.flim[mask])

    def observe_substep(self,d,dt):
        super().observe_substep(d,dt)
        if self.unload is None:
            return
        st = self.unload["stance"]
        sw = 1-st
        f = self.ref
        shoes,caps,_ = f.rig.loads()
        force = event.strap_loads(f,d)
        t = float(d.time-dt)
        quiet = shoes[sw]<20. and force[sw]<50.
        if quiet:
            self.quiet_since = t if self.quiet_since is None else self.quiet_since
            self.quiet_duration = float(d.time-self.quiet_since)
            self.max_quiet = max(self.max_quiet,self.quiet_duration)
        else:
            self.quiet_since = None
            self.quiet_duration = 0.
        z = float(d.geom_xpos[f.tip[sw],2]-self.floor_z-f.r)
        off = z>.001 and caps[sw]<5.
        if off and self.liftoff_s is None:
            self.liftoff_s = t
            # Lift-off geometry and force come from the beginning of the
            # substep. Do not credit the interval after that instant.
            duration = t-self.quiet_since if self.quiet_since is not None else 0.
            self.pre_liftoff_quiet_ms = 1000*duration
            self.pre_liftoff_qualified = (self.lift_command_s is not None and quiet and duration>=QUIET_S-1e-9)
        if self.liftoff_s is not None and t-self.liftoff_s<=RAMP_S+1e-9:
            if t>self.liftoff_s and (z<=0. or caps[sw]>=5.):
                self.recontact = True
            if z>=.030 and self.late_clear is None:
                self.late_clear = t
            self.lift_window_end = t
        side = ("left","right")[sw]
        hip = self.hip[sw]
        hip_net = float(d.actuator_force[hip]+d.qfrc_applied[f.act_dof[hip]])
        self.max_hip_extension = max(self.max_hip_extension,-hip_net)
        offset = float(self.foot_offset(d,sw))
        self.max_plate_offset = max(self.max_plate_offset,abs(offset))
        self.force_samples.append(dict(t=t,phase=self.phase,strap_left_N=float(force[0]),strap_right_N=float(force[1]),
            rear_strap_N=float(force[sw]),rear_footrest_N=float(shoes[sw]),rear_cap_N=float(caps[sw]),
            rear_cap_clearance_mm=1000*z,hand_lift_mm=1000*float(d.site(f"{side}_palm").xpos[2]-self.unload["hand_z"]),
            rear_hip_deg=float(np.degrees(d.qpos[f.rig.qadr[hip]])),
            rear_knee_deg=float(np.degrees(d.qpos[f.rig.qadr[self.knee[sw]]])),
            rear_hip_net_Nm=hip_net,extra_knee_flex_Nm=self.last_foot_feedback,
            footrest_offset_mm=1000*offset,assist_vertical_N=float(d.xfrc_applied[f.rider,2])))


def resample(rows):
    if not rows:
        return []
    t0,t1 = rows[0]["t"],rows[-1]["t"]
    native = np.array([r["t"] for r in rows])
    grid = t0+np.arange(1+int((t1-t0+1e-9)/.005))*.005
    keys = [k for k in rows[0] if k not in ("t","phase")]
    signals = {k:np.interp(grid,native,[r[k] for r in rows]) for k in keys}
    indices = np.searchsorted(native,grid+1e-9,side="right")-1
    return [dict(t=float(t),phase=rows[indices[i]]["phase"],**{k:float(v[i]) for k,v in signals.items()})
            for i,t in enumerate(grid)]


def evaluate(ref,frozen,seed,params,record=False):
    row,replay,c = simulate(ref,frozen,seed,params,RearUnload,record)
    window = c.lift_window_end-c.liftoff_s if c.lift_window_end is not None else 0.
    clear = c.late_clear is not None and not c.recontact and window>=RAMP_S-2e-3-1e-9
    second = c.steps[1] if len(c.steps)>=2 else None
    strap_and_hip = row["peak_strap_N"]<100. and c.max_hip_extension<=1e-8
    row.update(trigger=c.unload,lift_command_s=c.lift_command_s,liftoff_s=c.liftoff_s,
               trigger_to_liftoff_ms=1000*(c.liftoff_s-c.unload["t"]) if c.liftoff_s is not None else None,
               min_plate_N=min((r["rear_footrest_N"] for r in c.force_samples),default=None),
               max_quiet_ms=1000*c.max_quiet,pre_liftoff_quiet_ms=c.pre_liftoff_quiet_ms,
               unload_gate=c.pre_liftoff_qualified,clearance_gate=bool(clear),recontact=bool(c.recontact),
               clearance_window_ms=1000*window,cross_gate=c.cross_250 is not None,cross=c.cross_250,
               max_hip_extension_Nm=c.max_hip_extension,max_footrest_offset_mm=1000*c.max_plate_offset,
               strap_and_hip_gate=strap_and_hip,
               second_touchdown_vx=None if second is None else next(
                   (x["vx"] for x in reversed(c.progress_log) if abs(x["t"]-second[0])<1e-9),None),
               second_capture_error_mm=1000*second[3] if second is not None and second[3] is not None else None)
    return row,replay,c.force_samples


def totals(cases):
    return dict(n=len(cases),triggered=sum(r["trigger"] is not None for r in cases),
                commanded=sum(r["lift_command_s"] is not None for r in cases),
                liftoffs=sum(r["liftoff_s"] is not None for r in cases),
                **{k:sum(r[k] for r in cases) for k in ("unload_gate","clearance_gate","cross_gate",
                                                       "strap_and_hip_gate","fell")},
                peak_strap_N=max(r["peak_strap_N"] for r in cases))


def ranking(r):
    return (r["unload_gate"],r["clearance_gate"],r["n_steps"],r["trigger"] is not None,
            r["max_quiet_ms"],-r["peak_strap_N"])


def ablation(ref,frozen,params):
    seed = 10
    cases = []
    for group in (None,"hip","knee","ankle","all"):
        options = dict(params,trunk_assist=True,diagnostic_rear_group=group)
        row,replay,trace = evaluate(ref,frozen,seed,options,True)
        if row["trigger"] is None:
            raise RuntimeError("assisted diagnostic has no shared progress trigger")
        start = row["trigger"]["t"]
        samples = [r for r in trace if r["t"]<start+.150-1e-9]
        cases.append(dict(group=group or "baseline",trigger_s=start,samples=samples,
                          count=len(samples),rear_cap_mean_N=float(np.mean([r["rear_cap_N"] for r in samples])),
                          tension_peak_N=float(max(max(r["strap_left_N"],r["strap_right_N"]) for r in samples)),
                          clearance_peak_mm=float(max(r["rear_cap_clearance_mm"] for r in samples)),
                          min_plate_N=float(min(r["rear_footrest_N"] for r in samples)),
                          lift_command_s=row["lift_command_s"]))
        if group in (None,"all"):
            label = "assisted-unload-"+(group or "baseline")
            event.publish(ref,label,replay,"The diagnostic temporarily supports the trunk while testing rear-leg torque removal.")
        print("assist",cases[-1]["group"],len(samples),round(cases[-1]["rear_cap_mean_N"],1),
              round(cases[-1]["tension_peak_N"],1),flush=True)
    assert len({r["trigger_s"] for r in cases})==1
    event.write_json(OUT/"assisted-ablation.json",dict(seed=seed,window_ms=150,
                     diagnostic_only=True,source="temporary vertical torso support and roll/pitch torque",
                     cases=cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation",action="store_true",help="run the separate assisted torque isolation")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    event.OUT = OUT
    ref,frozen = load_inputs()
    earlier = json.loads((previous.OUT/"panel.json").read_text())
    params = earlier["params"]
    if args.ablation:
        ablation(ref,frozen,params)
        return
    cases,forces = [],[]
    for seed in event.SEEDS:
        r,_,trace = evaluate(ref,frozen,seed,params)
        cases.append(r)
        forces.append(dict(seed=seed,native_500_hz=trace,resampled_200_hz=resample(trace)))
        print(seed,r["trigger"] is not None,r["lift_command_s"],r["liftoff_s"],
              round(r["max_quiet_ms"],1),round(r["peak_strap_N"],1),flush=True)
    best = max(cases,key=ranking)
    row,replay,trace = evaluate(ref,frozen,best["seed"],params,True)
    assert row==best
    if best["liftoff_s"] is not None:
        outcome = "starts the trailing lift after the unload check"
    elif best["trigger"] is not None:
        outcome = "waits for the plate and strap to unload before starting the lift"
    else:
        outcome = "never reaches the trailing-leg unload trigger"
    event.publish(ref,"rear-unload-best",replay,f"The rear-leg controller {outcome}.")
    event.write_json(OUT/"panel.json",dict(params=params,gate=totals(cases),cases=cases,best_seed=best["seed"],
                     search=False))
    event.write_json(OUT/"tension-force-trace.json",dict(native_hz=500,output_hz=200,
                     interpolation="linear between physics samples; gate uses native physics",
                     cases=forces))
    print("gate",totals(cases),flush=True)


if __name__=="__main__":
    main()
