"""Measure the old arm load, then search the stance-leg catch brake."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from time import monotonic
from multiprocessing import get_context

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import step_event as event
import step_catch_phases as previous
import step_multistep as walk
from step_catch_phases import CatchPhases
from step_frozen_plant import load_inputs
from step_hand_lift import simulate

OUT = event.HERE/"step-part15"
TRAIN = (101,102,103)
START = dict(knee_deg=32.,hip_gain=1.30,pitch_deg=4.,brake_kp=20.,brake_kd=10.,
             arm_impedance=.12,hand_lift_N=16.,swing_s=.28,margin=.02)
BOUNDS = dict(knee_deg=(25.,40.),hip_gain=(.80,1.65),pitch_deg=(0.,8.),brake_kp=(8.,36.),brake_kd=(5.,16.),
              arm_impedance=(.05,.30),hand_lift_N=(6.,24.),swing_s=(.23,.34),margin=(0.,.05))
REAR_DEADLINE = .150
REAR_HOLD = .030


def vertical_arm_jacobian(ref,d,side):
    palm = d.site(f'{("left","right")[side]}_palm').xpos
    hand = ref.m.body(f'{("left","right")[side]}_hand').id
    return event.point_jac(ref.m,d,hand,palm)[2,ref.act_dof]


class ArmAudit(CatchPhases):
    def __init__(self,ref,params,repaired,p):
        super().__init__(ref,params,repaired,p)
        self.audit = []
        self.clone = mujoco.MjData(self.m)

    def actuator_force(self,d,command):
        f = self.ref
        damp = self.m.actuator_biasprm[:,2]*d.qvel[f.act_dof]
        return np.clip(f.kp*(command-d.qpos[f.rig.qadr])+damp,-f.flim,f.flim)

    def probe_front_force(self,d,command,mask,st):
        f = self.ref
        vals = []
        for remove_arm in (False,True):
            mujoco.mj_copyData(self.clone,self.m,d)
            self.clone.ctrl[:] = command
            if remove_arm:
                damp = self.m.actuator_biasprm[:,2]*d.qvel[f.act_dof]
                no_torque = d.qpos[f.rig.qadr]-damp/f.kp
                self.clone.ctrl[mask] = np.clip(no_torque[mask],f.rig.lo[mask],f.rig.hi[mask])
            mujoco.mj_step(self.m,self.clone)
            f.rig.d = self.clone
            try:
                _,cap,_ = f.rig.loads()
            finally:
                f.rig.d = d
            vals.append((float(cap[st]),float(event.strap_loads(f,self.clone)[st])))
        return vals

    def command(self,d,t,com,v):
        command = super().command(d,t,com,v)
        if self.stance is None:
            return command
        st,sw,f = self.stance,1-self.stance,self.ref
        mask = self.side_mask(st)&self.arm_mask
        torque = self.actuator_force(d,command)
        J = vertical_arm_jacobian(f,d,st)[mask]
        equivalent = float(J@torque[mask]/(J@J+1e-10))
        body = d.xmat[f.pole[st]].reshape(3,3)[:,2]
        pitch = float(np.arctan2(body[0],body[2]))
        cap = d.geom_xpos[f.tip[st]]
        palm = d.site(f'{("left","right")[st]}_palm').xpos
        _,loads,_ = f.rig.loads()
        (full,strap_full),(zero,strap_zero) = self.probe_front_force(d,command,mask,st)
        # A vertical palm force contributes pitch moment -lever_x * Fz.
        # This virtual-work projection is separate from the measured one-step
        # cap-load counterfactual, since a closed chain has multiple load paths.
        self.audit.append(dict(t=float(t),phase=self.phase,front_side=st,
            arm_joint_names=[n for n,b in zip(self.act_names,mask) if b],
            arm_torque_Nm=torque[mask].tolist(),arm_torque_norm_Nm=float(np.linalg.norm(torque[mask])),
            equivalent_palm_vertical_N=equivalent,palm_moment_arm_m=float(palm[0]-cap[0]),
            equivalent_moment_about_cap_Nm=float(-(palm[0]-cap[0])*equivalent),
            arm_added_front_cap_N=full-zero,clone_front_cap_full_N=full,clone_front_cap_zero_arm_N=zero,
            arm_added_signed_strap_N=strap_full-strap_zero,clone_strap_full_N=strap_full,
            clone_strap_zero_arm_N=strap_zero,
            strap_signed_N=event.strap_loads(f,d).tolist(),front_cap_N=float(loads[st]),rear_cap_N=float(loads[sw]),
            pitch_deg=float(np.degrees(pitch)),pitch_rate_rad_s=self.pitch_rate,
            com_minus_tip_mm=1000*float(com[0]-cap[0])))
        return command


def audit_plot(path,rows,plant,seed):
    im = Image.new("RGB",(1140,920),"white")
    draw = ImageDraw.Draw(im)
    regular = ImageFont.load_default(size=15)
    title = ImageFont.load_default(size=24)
    draw.text((28,16),f"Planting-arm audit, seed {seed} · dashed marker: plant + 100 ms",
              fill="#172638",font=title)
    draw.text((28,46),"Moment = horizontal palm lever × virtual-work vertical force; cap effect is the cloned-step torque removal.",
              fill="#38475a",font=regular)
    t0,t1 = rows[0]["t"],rows[-1]["t"]
    colors = ("#116593","#a94d00","#704594","#16824e")
    groups = [
        ("Torque and cap moment (N·m)",[("Arm/wrist torque norm","arm_torque_norm_Nm"),
                                         ("Equivalent pitch moment","equivalent_moment_about_cap_Nm")]),
        ("Forces (N)",[("Front cap","front_cap_N"),("Rear cap","rear_cap_N"),
                        ("Front signed strap","front_strap"),("Arm added front load","arm_added_front_cap_N")]),
        ("Front pole pitch (deg)",[("Pitch","pitch_deg")]),
        ("Front pole pitch rate (rad/s)",[("Pitch rate","pitch_rate_rad_s")]),
        ("CoM − front tip (mm)",[("CoM − tip","com_minus_tip_mm")])]
    for i,(heading,series) in enumerate(groups):
        y0,y1 = 117+156*i,222+156*i
        xx = lambda t: 104+(t-t0)/(t1-t0)*995
        values = [[r["strap_signed_N"][r["front_side"]] if key=="front_strap" else r[key] for r in rows]
                  for _,key in series]
        low,high = min(map(min,values)),max(map(max,values))
        pad = max(.01,(high-low)*.05)
        low,high = low-pad,high+pad
        yy = lambda y: y1-(y-low)/(high-low)*(y1-y0)
        draw.text((28,y0-36),heading,fill="#172638",font=regular)
        for j,((label,_),data) in enumerate(zip(series,values)):
            draw.text((104+j*225,y0-19),label,fill=colors[j],font=regular)
        for y in np.linspace(low,high,4):
            draw.line((104,yy(y),1099,yy(y)),fill="#dfe5eb")
            draw.text((21,yy(y)-8),f"{y:.1f}",fill="#48596b",font=regular)
        mark = xx(plant+.10)
        for y in range(y0,y1,8):
            draw.line((mark,y,mark,y+4),fill="#6c7580",width=2)
        for j,data in enumerate(values):
            draw.line([(xx(r["t"]),yy(v)) for r,v in zip(rows,data)],fill=colors[j],width=3)
    for t in np.linspace(t0,t1,7):
        draw.text((xx(t)-14,852),f"{1000*(t-plant):.0f}",fill="#48596b",font=regular)
    draw.text((104,880),"Time after first plant (ms)",fill="#172638",font=regular)
    im.save(path)


def diagnose(ref,frozen):
    prior = json.loads((previous.OUT/"panel.json").read_text())
    seed = prior["replay"]["seed"]
    result,replay,ctrl = simulate(ref,frozen,seed,prior["params"],ArmAudit,True)
    assert result["n_steps"] and ctrl.audit
    plant = result["steps"][0][0]
    sample = min(ctrl.audit,key=lambda r:abs(r["t"]-(plant+.100)))
    peak = max(ctrl.audit,key=lambda r:r["strap_signed_N"][r["front_side"]])
    jac_names = dict(seed=seed,plant_s=plant,sample_near_100ms=sample,largest_logged_front_tension=peak,
                     samples=ctrl.audit)
    event.write_json(OUT/"arm-audit.json",jac_names)
    audit_plot(OUT/"arm-audit.png",ctrl.audit,plant,seed)
    event.OUT = OUT
    event.publish(ref,"arm-audit",replay,"The previous planting arm applies torque while the front strap tension rises.")
    print("arm audit",seed,"offset ms",round(1000*(sample["t"]-plant)),
          "force delta N",round(sample["arm_added_front_cap_N"],1),
          "equivalent upward palm N",round(sample["equivalent_palm_vertical_N"],1),
          "front cap N",round(sample["front_cap_N"],1),flush=True)


class LegBrake(CatchPhases):
    def __init__(self,ref,params,repaired,p):
        super().__init__(ref,params,repaired,p)
        self.rear_low_s = 0.
        self.rear_ready_s = None
        self.low_arm_front_s = 0.
        self.low_arm_high_s = 0.
        self.low_arm_peak_N = np.zeros(2)
        self.deadline = None
        self.failure = None
        self.lift_started = False
        self.deadline_sample = None
        self.stable_since = None
        self.stance_gate = False
        self.stance_sample = None
        self.tension_feedback = np.ones(2)

    def init_catch(self,d,com,tips):
        super().init_catch(d,com,tips)
        self.rear_low_s = 0.
        self.rear_ready_s = None
        self.low_arm_front_s = 0.
        self.lift_started = False
        self.stable_since = None
        self.deadline = float(d.time)+REAR_DEADLINE

    def advance(self,d,com,v,tips,shoes,caps):
        if self.stance is None:
            super().advance(d,com,v,tips,shoes,caps)
            return
        st,sw = self.stance,1-self.stance
        t = float(d.time)
        first = len(self.steps)==1
        age = t-self.catch_time
        J = np.empty((3,self.m.nv))
        mujoco.mj_jacBody(self.m,d,None,J,self.ref.pole[st])
        rate = float(J[1]@d.qvel)
        self.pitch_rate = rate
        xerr = float(com[0]-tips[st,0])
        if first:
            if abs(rate)<.1:
                self.stable_since = t if self.stable_since is None else self.stable_since
            else:
                self.stable_since = None
            if age>=.300-1e-9 and self.stance_sample is None:
                duration = t-self.stable_since if self.stable_since is not None else 0.
                self.stance_sample = dict(t=t,age_s=age,pitch_rate=rate,com_error_mm=1000*xerr,
                                          stable_ms=1000*duration)
                self.stance_gate = abs(xerr)<=.030 and duration>=.100-1e-9
        if (not self.lift_started and self.rear_ready_s is None
                and t>=self.deadline-1e-9 and self.deadline_sample is None):
            self.deadline_sample = dict(t=t,step=len(self.steps)+1,age_s=age,rear_cap_N=float(caps[sw]),
                front_cap_N=float(caps[st]),rear_low_ms=1000*self.rear_low_s,com_error_mm=1000*xerr,pitch_rate=rate)
            if not self.p.get("brake_only_probe",False):
                self.failure = "rear cap did not remain below 20 N for 30 ms by the lift deadline"
                return
        # Engage the knee/hip posture when the CoM has passed the front tip.
        # The damping torque is active independently, starting at contact.
        if self.phase=="ms_load" and xerr>=.010 and caps[st]>=20.:
            self.change_phase(t,"ms_bend")
            self.bend_reference(d)
        if (not self.lift_started and self.phase in ("ms_load","ms_bend")
                and self.rear_ready_s is not None and caps[st]>=20. and caps[sw]<20.):
            self.lift_started = True
            self.retract_origin = tips[sw].copy()
            self.retract_foot_z = float(d.geom_xpos[self.ref.shoe[sw],2])
            self.change_phase(t,"ms_retract")
        foot_rise = (float(d.geom_xpos[self.ref.shoe[sw],2]-self.retract_foot_z)
                     if self.retract_foot_z is not None else 0.)
        clear = float(tips[sw,2]-self.floor_z-self.ref.r)
        self.control_trace.append(dict(t=t,phase=self.phase,stance=st,pitch_rate_rad_s=rate,
            com_from_tip_mm=1000*xerr,vx=float(v[0]),caps_N=caps.tolist(),plate_N=shoes.tolist(),
            clearance_mm=1000*clear,foot_rise_mm=1000*foot_rise))
        if self.phase=="ms_retract" and clear>=.030 and foot_rise>=.030:
            self.start_swing(d,t,tips[sw],sw)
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

    def scale_tracking_gains(self,kp,kv):
        if self.stance is None:
            return super().scale_tracking_gains(kp,kv)
        scale = self.p["arm_impedance"]
        kp[self.arm_mask] = scale*self.ref.kp[self.arm_mask]
        kv[self.arm_mask] = -scale*self.m.actuator_biasprm[self.arm_mask,2]

    def hand_pull(self,d,t):
        if self.stance is None:
            return super().hand_pull(d,t)
        if self.phase not in ("ms_retract","ms_swing"):
            return np.zeros(self.m.nu)
        sw = 1-self.stance
        mask = self.side_mask(sw)&self.arm_mask
        return mask*vertical_arm_jacobian(self.ref,d,sw)*self.p["hand_lift_N"]

    def add_task_torque(self,d,requested):
        if self.stance is None:
            return super().add_task_torque(d,requested)
        f,m,st = self.ref,self.m,self.stance
        tension = event.strap_loads(f,d)
        for side in range(2):
            mask = self.side_mask(side)&self.arm_mask
            vertical = vertical_arm_jacobian(f,d,side)[mask]
            force = max(0.,float(vertical@requested[mask]/(vertical@vertical+1e-9)))
            self.tension_feedback[side] = np.clip((60.-tension[side])/20.,0.,1.)
            # Keep only the upward hand direction. At or above 60 N, the arm
            # has zero torque authority; the passive weld force is still measured.
            requested[mask] = force*vertical*self.tension_feedback[side]*self.p["arm_impedance"]

        jac = np.empty((3,m.nv))
        mujoco.mj_jacBody(m,d,None,jac,f.pole[st])
        M = np.empty((m.nv,m.nv))
        mujoco.mj_fullM(m,d,M)
        weld = d.efc_J.reshape(d.nefc,m.nv)[np.concatenate(event.strap_rows(f,d))]
        cap = event.point_jac(m,d,f.pole[st],d.geom_xpos[f.tip[st]]-[0.,0.,f.r])
        fixed = np.vstack((weld,cap))
        inv_j = np.linalg.solve(M,fixed.T)
        raw = np.linalg.solve(M,jac[1])
        effect = raw-inv_j@np.linalg.solve(fixed@inv_j+.002*np.eye(len(fixed)),fixed@raw)
        mask = self.side_mask(st)&~self.arm_mask
        limb = effect[f.act_dof]*mask
        pole = d.xmat[f.pole[st]].reshape(3,3)[:,2]
        pitch = float(np.arctan2(pole[0],pole[2]))
        front_x = d.geom_xpos[f.tip[st],0]
        error = pitch-np.deg2rad(self.p["pitch_deg"])+1.4*(d.subtree_com[f.rider,0]-front_x)
        rate = float(jac[1]@d.qvel)
        accel = -self.p["brake_kp"]*error-self.p["brake_kd"]*rate
        requested += np.clip(limb*accel/(limb@limb+.002),-.40*f.flim,.40*f.flim)

    def observe_substep(self,d,dt):
        super().observe_substep(d,dt)
        if self.stance is not None:
            _,caps,_ = self.ref.rig.loads()
            st = self.stance
            if caps[1-st]<20. and caps[st]>=20.:
                self.rear_low_s += dt
                if self.rear_low_s>=REAR_HOLD-1e-9 and d.time<=self.deadline+1e-9:
                    self.rear_ready_s = float(d.time)
            else:
                self.rear_low_s = 0.
                if not self.lift_started:
                    self.rear_ready_s = None
            tension = event.strap_loads(self.ref,d)
            if caps[st]>=120.:
                self.low_arm_peak_N = np.maximum(self.low_arm_peak_N,tension)
                self.low_arm_front_s = self.low_arm_front_s+dt if tension[st]>150. else 0.
                self.low_arm_high_s = max(self.low_arm_high_s,self.low_arm_front_s)
            else:
                self.low_arm_front_s = 0.


def evaluate(ref,frozen,seed,params,record=False):
    from step_hand_lift import setup_options
    instances = []
    def make(*args):
        c = LegBrake(*args)
        instances.append(c)
        return c
    r,replay = walk.run(ref,frozen,seed,setup_options(params),controller=make,record=record)
    c = instances[0]
    second = c.steps[1] if len(c.steps)>=2 else None
    r.update(stance_gate=c.stance_gate,stance_sample=c.stance_sample,failed_fast=bool(c.failure),
             deadline=c.deadline_sample,reason=c.failure,unload_pass=c.max_support_s>=.10-1e-9,
             unload_ms=1000*c.max_support_s,second_pass=bool(second and abs(second[3])<=.020),
             lift_pass=any(e["phase"]=="ms_retract" for e in c.phase_log),
             loaded_low_arm_peak_N=c.low_arm_peak_N.tolist(),sustained_front_ms=1000*c.low_arm_high_s,
             phases=c.phase_log)
    return r,replay,c


def counts(rows):
    return dict(n=len(rows),first_touches=sum(r["n_steps"]>=1 for r in rows),
                peak_strap_N=max(r["peak_strap_N"] for r in rows),
                **{key:sum(r[key] for r in rows) for key in
                   ("stance_gate","unload_pass","second_pass","lift_pass","failed_fast","fell")})


def score(rows):
    loss = 0.
    for r in rows:
        sample = r["stance_sample"]
        if sample:
            loss += .09*max(0.,abs(sample["com_error_mm"])-30.)+20.*max(0.,abs(sample["pitch_rate"])-.1)
        elif r["deadline"]:
            loss += 18.+.10*max(0.,r["deadline"]["rear_cap_N"]-20.)
            loss -= .22*min(r["deadline"]["rear_low_ms"],30.)
        else:
            loss += 50.
        loss += .04*max(0.,r["peak_strap_N"]-80.)+.10*r["unload_ms"]*(-1.)
    return (sum(r["stance_gate"] for r in rows),sum(r["unload_pass"] for r in rows),
            sum(r["second_pass"] for r in rows),sum(r["lift_pass"] for r in rows),-loss)


def worker_init():
    global REF,FROZEN
    REF,FROZEN = load_inputs()


def trial(params):
    return [evaluate(REF,FROZEN,seed,params)[0] for seed in TRAIN]


def publish(ref,frozen,params,cases,name):
    best = max(cases,key=lambda r:score([r]))
    row,replay,c = evaluate(ref,frozen,best["seed"],params,True)
    assert row==best
    event.OUT = OUT
    outcome = "stops when the rear pole misses its unload deadline" if row["failed_fast"] else (
        "takes the second catch" if row["n_steps"]>=2 else "brakes over the front pole without a second catch")
    event.publish(ref,name,replay,f"The stance-leg controller {outcome}.")
    return dict(seed=row["seed"],control=c.control_trace,straps=c.strap_trace)


def search(ref,frozen):
    started = monotonic()
    seed = 1015
    rng = np.random.default_rng(seed)
    lo,hi = np.array(list(BOUNDS.values())).T
    span = hi-lo
    keys = tuple(BOUNDS)
    mean = (np.array([START[k] for k in keys])-lo)/span
    sigma = np.full(len(keys),.06)
    base = [evaluate(ref,frozen,s,START)[0] for s in TRAIN]
    best = score(base),START,base
    history = []
    stale = 0
    with ProcessPoolExecutor(max_workers=12,mp_context=get_context("spawn"),initializer=worker_init) as pool:
        for i in range(16):
            if monotonic()-started>=7200.:
                break
            samples = np.clip(mean+rng.normal(size=(20,len(keys)))*sigma,0.,1.)
            samples[0] = (np.array([best[1][k] for k in keys])-lo)/span
            params = [dict(zip(keys,(lo+x*span).tolist())) for x in samples]
            cases = list(pool.map(trial,params))
            scores = [score(x) for x in cases]
            order = sorted(range(len(scores)),key=lambda j:scores[j],reverse=True)
            j = order[0]
            new = scores[j]
            stale = 0 if new[:4]>best[0][:4] or new[4]>best[0][4]+.10 else stale+1
            if new>best[0]:
                best = new,params[j],cases[j]
            elite = samples[order[:4]]
            mean = .25*mean+.75*elite.mean(axis=0)
            sigma = .35*sigma+.65*np.maximum(.018,elite.std(axis=0))
            replay = publish(ref,frozen,best[1],best[2],f"round-{i+1:02d}-best")
            history.append(dict(round=i+1,params=best[1],counts=counts(best[2]),cases=best[2],
                                score=best[0],replay_seed=replay["seed"]))
            event.write_json(OUT/"search.json",history)
            print("round",i+1,counts(best[2]),flush=True)
            if stale>=6:
                break
    gate = [evaluate(ref,frozen,s,best[1])[0] for s in event.SEEDS]
    replay = publish(ref,frozen,best[1],gate,"leg-brake-best")
    # A fail-fast episode cannot supply a 300 ms stance observation. Probe
    # the selected brake gains with minimum arm impedance and no early exit;
    # the probe still cannot initiate a late rear lift.
    minimum = dict(best[1],arm_impedance=.05,brake_only_probe=True)
    probe = [evaluate(ref,frozen,s,minimum)[0] for s in event.SEEDS]
    min_replay = publish(ref,frozen,minimum,probe,"minimum-arm-best")
    event.write_json(OUT/"minimum-arm.json",dict(params=minimum,cases=probe,counts=counts(probe),
                     diagnostic_only=True,trace=min_replay))
    totals = counts(gate)
    event.write_json(OUT/"panel.json",dict(rounds=len(history),params=best[1],gate=totals,cases=gate,
                     trace=replay,minimum_arm_gate=counts(probe),stop_owner_candidate=counts(probe)["stance_gate"]<10))
    print("gate",totals,"minimum arm",counts(probe),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("diagnose","search"))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.stage=="diagnose":
        diagnose(*load_inputs())
    else:
        search(*load_inputs())
