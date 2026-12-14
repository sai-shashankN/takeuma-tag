"""One pole-and-trunk reference for both limbs of the strapped rider."""
from dataclasses import dataclass
import hashlib
import json

import mink
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

import step_event as event
from step_frozen_plant import load_inputs

OUT = event.HERE/"step-part19"
BLEND_S = .060
TORQUE_SLEW = .15


def transform(position,rotation):
    return mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(rotation),position)


def pose_error(d,f,side):
    """Translation in pole coordinates and rotation vector in weld coordinates."""
    pole,foot = f.pole[side],f.foot[side]
    R = d.xmat[pole].reshape(3,3)
    F = d.xmat[foot].reshape(3,3)
    eq = f.m.eq_data[f.strap_ids[side]]
    weld_R = Rotation.from_quat(eq[6:10],scalar_first=True).as_matrix()
    translation = R.T@(d.xpos[foot]-d.xpos[pole])-eq[3:6]
    rotation = Rotation.from_matrix(weld_R.T@R.T@F).as_rotvec()
    return np.r_[translation,rotation]


@dataclass(frozen=True)
class PoseReference:
    tips: np.ndarray
    pitch: np.ndarray
    trunk: np.ndarray
    trunk_pitch: float

    def blend(self,other,f):
        return PoseReference((1.-f)*self.tips+f*other.tips,(1.-f)*self.pitch+f*other.pitch,
                             (1.-f)*self.trunk+f*other.trunk,(1.-f)*self.trunk_pitch+f*other.trunk_pitch)


class SharedPose(event.StrappedController):
    """Arm and leg poses are derived from the same rigid transform."""
    def __init__(self,ref,params,repaired):
        super().__init__(ref,params,repaired)
        f,m = ref,ref.m
        d = self.cfg.data
        self.trunk_R0 = d.xmat[f.rider].reshape(3,3).copy()
        self.trunk_p0 = d.xpos[f.rider].copy()
        self.trunk_com = self.trunk_R0.T@(self.com0-self.trunk_p0)
        self.pole_R0 = [d.xmat[i].reshape(3,3).copy() for i in f.pole]
        self.hand_local = []
        self.foot_local = []
        self.hands = []
        self.feet = []
        self.welds = []
        for i,side in enumerate(("left","right")):
            hand = int(m.body_parentid[f.pole[i]])
            R = self.pole_R0[i]
            self.hand_local.append(transform(R.T@(d.xpos[hand]-d.xpos[f.pole[i]]),
                                             R.T@d.xmat[hand].reshape(3,3)))
            eq = m.eq_data[f.strap_ids[i]]
            foot = transform(eq[3:6],Rotation.from_quat(eq[6:10],scalar_first=True).as_matrix())
            self.foot_local.append(foot)
            self.hands.append(mink.FrameTask(f"{side}_hand","body",23.,3.))
            self.feet.append(mink.FrameTask(f"{side}_foot","body",26.,5.))
            weld = mink.RelativeFrameTask(f"{side}_foot","body",f"{side}_pole","body",1.,1.)
            weld.set_target(foot)
            self.welds.append(weld)
        self.trunk_task = mink.FrameTask("rider","body",[35.,35.,25.],[10.,15.,9.])
        self.last = PoseReference(f.tip0.copy(),np.zeros(2),self.trunk_p0.copy(),0.)
        self.anchor = self.last
        self.reference_phase = "lean"
        self.switches = []
        self.reference_ticks = []
        self.force_samples = []
        self.phase_steps = []
        self.applied_previous = None
        self.request_previous = f.kp*(f.u0-f.q0[f.rig.qadr])
        self.tau = self.request_previous.copy()
        self.previous_actual_tau = None
        self.max_actual_step = 0.
        self.min_rear = None
        self.max_rear = None

    def raw_reference(self,t,com,v):
        _,trunk_pitch,angles,target_com = super().targets(t,com,v)
        rotation = Rotation.from_rotvec([0.,trunk_pitch,0.]).as_matrix()@self.trunk_R0
        return PoseReference(self.cap_targets.copy(),np.array(angles),
                             target_com-rotation@self.trunk_com,trunk_pitch)

    def command(self,d,t,com,v):
        f,m = self.ref,self.m
        raw = self.raw_reference(t,com,v)
        if self.phase!=self.reference_phase:
            self.anchor = self.last
            self.switches.append(dict(t=t,from_phase=self.reference_phase,to_phase=self.phase,blend_ms=1000*BLEND_S))
            self.reference_phase = self.phase
        if self.switches:
            w = event.c2_move(np.clip((t-self.switches[-1]["t"])/BLEND_S,0.,1.))
            target = self.anchor.blend(raw,w)
        else:
            target = raw
        self.last = target
        # Arm and leg targets are two fixed children of one pole reference.
        # The foot relative transform here is the exact XML weld transform.
        for i in range(2):
            rot = Rotation.from_rotvec([0.,target.pitch[i],0.]).as_matrix()@self.pole_R0[i]
            pole = transform(target.tips[i]-rot@m.geom_pos[f.tip[i]],rot)
            self.hands[i].set_target(pole@self.hand_local[i])
            self.feet[i].set_target(pole@self.foot_local[i])
        trunk_R = Rotation.from_rotvec([0.,target.trunk_pitch,0.]).as_matrix()@self.trunk_R0
        self.trunk_task.set_target(transform(target.trunk,trunk_R))
        self.posture.set_target(f.q0)
        before = self.cfg.q.copy()
        for _ in range(3):
            try:
                dq = mink.solve_ik(self.cfg,[self.trunk_task,*self.hands,*self.feet,self.posture],
                                    event.TICK,"daqp",damping=4e-5,constraints=self.welds,limits=self.limits)
            except mink.NoSolutionFound:
                self.qp_failures += 1
                break
            # Project the local solution before moving to the next target.
            # The actual torque command is separately rate-limited.
            self.cfg.integrate_inplace(dq/max(1.,np.max(np.abs(dq))/7.),event.TICK)
        self.q = self.cfg.q.copy()
        self.cap_targets[:] = target.tips
        v_ref = event.position_error(m,before,self.q)/event.TICK
        error = event.position_error(m,d.qpos,self.q)[f.act_dof]
        arm = self.arm_mask
        pgain = f.kp*np.where(arm,.15,.62)
        dgain = -m.actuator_biasprm[:,2]*np.where(arm,.18,.70)
        request = f.kp*(f.u0-f.q0[f.rig.qadr])+pgain*error+dgain*(v_ref[f.act_dof]-d.qvel[f.act_dof])
        delta = np.clip(request-self.request_previous,-TORQUE_SLEW*f.flim,TORQUE_SLEW*f.flim)
        self.tau = np.clip(self.request_previous+delta,-f.flim,f.flim)
        self.request_previous = self.tau.copy()
        self.actuator_demand = np.abs(request)/f.flim
        self.request_ratio = float(np.max(self.actuator_demand))
        wrench = [self.weld_force(d,i) for i in range(2)]
        errors = [pose_error(d,f,i) for i in range(2)]
        error_ref = [pose_error(self.cfg.data,f,i) for i in range(2)]
        _,caps,_ = f.rig.loads()
        if self.touch is not None:
            left = float(caps[0])
            self.min_rear = left if self.min_rear is None else min(self.min_rear,left)
            self.max_rear = left if self.max_rear is None else max(self.max_rear,left)
        row = dict(t=float(t),phase=self.phase,strap_force_world_N=[v.tolist() for v in wrench],
                   strap_signed_N=event.strap_loads(f,d).tolist(),pose_error_6d=[x.tolist() for x in errors],
                   reference_pose_error_6d=[x.tolist() for x in error_ref],commanded_torque_Nm=self.tau.tolist(),
                   caps_N=caps.tolist(),com_minus_front_mm=1000*float(com[0]-d.geom_xpos[f.tip[1],0]),
                   com_vx=float(v[0]),tip_targets=target.tips.tolist(),pole_pitch_targets_rad=target.pitch.tolist(),
                   trunk_target=target.trunk.tolist())
        self.reference_ticks.append(row)
        damping = m.actuator_biasprm[:,2]*d.qvel[f.act_dof]
        return np.clip(d.qpos[f.rig.qadr]+(self.tau-damping)/f.kp,f.rig.lo,f.rig.hi)

    def weld_force(self,d,side):
        rows = event.strap_rows(self.ref,d)[side]
        return d.efc_force[rows[:3]].copy()

    def prepare_substep(self,d,dt):
        f = self.ref
        actuator_torque = np.clip(f.kp*(d.ctrl-d.qpos[f.rig.qadr])
                                  +f.m.actuator_biasprm[:,2]*d.qvel[f.act_dof],-f.flim,f.flim)
        # Preserve the frozen servo and subtract its residual effort inside
        # the joint. This makes the slew limit apply to delivered motor torque
        # even between command ticks or at a control angle limit.
        d.qfrc_applied[f.act_dof] = self.tau-actuator_torque

    def observe_substep(self,d,dt):
        f = self.ref
        t = float(d.time-dt)
        torque = d.actuator_force+d.qfrc_applied[f.act_dof]
        if self.previous_actual_tau is not None:
            self.max_actual_step = max(self.max_actual_step,
                                       float(np.max(np.abs(torque-self.previous_actual_tau)/f.flim)))
        self.previous_actual_tau = torque.copy()
        rows = event.strap_rows(f,d)
        force = np.array([d.efc_force[ids[:3]] for ids in rows])
        error = np.array([pose_error(d,f,i) for i in range(2)])
        self.force_samples.append(dict(t=t,phase=self.phase,force_norm_N=np.linalg.norm(force,axis=1).tolist(),
            force_world_N=force.tolist(),pose_error_6d=error.tolist()))


def corr(a,b):
    if len(a)<2 or np.std(a)<1e-12 or np.std(b)<1e-12:
        return None
    return float(np.corrcoef(a,b)[0,1])


def run(ref,frozen,seed,record=False):
    c = SharedPose(ref,frozen,True)
    case,replay = event.simulate(ref,frozen,seed,record=True,controller_factory=lambda *_:c,
                                 step_observer=c.observe_substep)
    trigger = case["swing"]["t"] if case["swing"] else None
    protected = trigger is not None and case["end_s"]>=trigger+.100-1e-9
    stats = []
    examples = []
    for side in range(2):
        rows = c.force_samples
        forces = np.array([r["force_norm_N"][side] for r in rows])
        errors = np.array([r["pose_error_6d"][side] for r in rows])
        translation = np.linalg.norm(errors[:,:3],axis=1)*1000
        rotation = np.degrees(np.linalg.norm(errors[:,3:],axis=1))
        i = int(np.argmax(forces))
        stats.append(dict(peak_N=float(forces[i]),peak_s=rows[i]["t"],phase=rows[i]["phase"],
                          translation_at_peak_mm=float(translation[i]),rotation_at_peak_deg=float(rotation[i]),
                          correlation_translation=corr(forces,translation),correlation_rotation=corr(forces,rotation)))
        # A witness must use the simulated weld error colocated with the force
        # sample, not the near-zero error of the separate IK reference.
        small = np.flatnonzero((forces>=100.)&(translation<=.25)&(rotation<=.20))
        if len(small):
            j = int(small[np.argmax(forces[small])])
            examples.append(dict(side=side,t=rows[j]["t"],phase=rows[j]["phase"],force_N=float(forces[j]),
                                 translation_mm=float(translation[j]),rotation_deg=float(rotation[j]),
                                 pose_error_6d=errors[j].tolist()))
    peak = max(s["peak_N"] for s in stats)
    arm = c.arm_mask
    lows = [r for r in c.reference_ticks if r["phase"] in ("transfer","roll") and r["caps_N"][0]<=150.]
    gate = dict(force_pass=peak<50.,slew_pass=c.max_actual_step<=.20,trigger_survival=bool(protected),
                rear_load_pass=c.max_rear is not None and c.max_rear<=150.)
    case.update(straps=stats,max_peak_N=peak,max_torque_step_fraction=c.max_actual_step,
                reference_max_translation_mm=max((1000*np.linalg.norm(x[:3]) for r in c.reference_ticks
                                                 for x in r["reference_pose_error_6d"]),default=0.),
                reference_max_rotation_deg=max((np.degrees(np.linalg.norm(x[3:])) for r in c.reference_ticks
                                                 for x in r["reference_pose_error_6d"]),default=0.),
                max_rear_after_transfer_N=c.max_rear,min_rear_after_transfer_N=c.min_rear,
                first_rear_under_150_s=lows[0]["t"] if lows else None,near_zero_high_force=examples,
                switch_blends=c.switches,**gate,passed=all(gate.values()))
    trace = dict(seed=seed,actuator_names=c.act_names,arm_actuators=[n for n,a in zip(c.act_names,arm) if a],
                 ticks=c.reference_ticks,physics_samples=c.force_samples)
    return case,replay if record else None,trace


def hold_baseline(ref):
    f,m = ref,ref.m
    d = mujoco.MjData(m)
    d.qpos[:]=f.q0
    d.ctrl[:]=f.u0
    mujoco.mj_forward(m,d)
    values = []
    for _ in range(round(3./m.opt.timestep)):
        mujoco.mj_step(m,d)
        rows = event.strap_rows(f,d)
        values.append([float(np.linalg.norm(d.efc_force[ids[:3]])) for ids in rows])
    return dict(duration_s=3.,peak_force_N=np.max(values,axis=0).tolist())


def main():
    OUT.mkdir(exist_ok=True)
    event.OUT = OUT
    ref,frozen = load_inputs()
    results,traces = [],[]
    for seed in event.SEEDS:
        r,_,log = run(ref,frozen,seed)
        results.append(r)
        traces.append(log)
        print(seed,round(r["max_peak_N"],1),round(r["max_torque_step_fraction"],3),
              r["swing"] is not None,r["touchdown_s"],r["near_zero_high_force"],flush=True)
    # Prefer the strongest measured weld witness for replay. If there is none,
    # show the best gate progress and then the smallest force.
    witnesses=[dict(w,seed=r["seed"]) for r in results for w in r["near_zero_high_force"]]
    witness = max(witnesses,key=lambda r:r["force_N"],default=None)
    if witness is not None:
        selected = results[witness["seed"]]
    else:
        selected = max(results,key=lambda r:(r["passed"],r["touchdown_s"] is not None,r["trigger_survival"],-r["max_peak_N"]))
    obs,replay,_ = run(ref,frozen,selected["seed"],True)
    assert obs==selected
    if witness:
        wording = "runs a shared pole and trunk reference, and still loads the weld near its mounted pose"
    elif selected["touchdown_s"] is not None:
        wording = "plants using arm and leg targets from the same pole pose"
    else:
        wording = "runs arm and leg targets from the same pole pose and misses the first catch"
    event.publish(ref,"shared-pose-best",replay,f"The rider {wording}.")
    event.write_json(OUT/"strap-force-pose-error.json",dict(model=str(ref.model_path),
        note="Each pose error is pole-frame translation in m and weld-relative rotation vector in rad.",
        cases=traces))
    counts = {k:sum(r[k] for r in results) for k in
              ("force_pass","slew_pass","trigger_survival","rear_load_pass","passed")}
    counts.update(triggers=sum(r["swing"] is not None for r in results),
                  touchdowns=sum(r["touchdown_s"] is not None for r in results),
                  falls=sum(r["fell"] for r in results))
    prior = json.loads((event.HERE/"step-part7"/"validation.json").read_text())
    event.write_json(OUT/"panel.json",dict(gate=counts,params=prior["params"],
        model_sha256=hashlib.sha256(ref.model_path.read_bytes()).hexdigest(),
        mount_hold=hold_baseline(ref),near_zero_thresholds=dict(translation_mm=.25,rotation_deg=.20,force_N=100.),
        witness=witness,best_seed=selected["seed"],cases=results,search=False))
    print("gate",counts,"witness",witness,flush=True)


if __name__=="__main__":
    main()
