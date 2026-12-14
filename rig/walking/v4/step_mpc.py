"""Predictive-sampling teacher for the v4.1 swing and first transfer."""
import json
from time import perf_counter

import mujoco
from mujoco import rollout
import numpy as np
from scipy.interpolate import CubicHermiteSpline

from review_v4 import MODEL, write_json
from step_part2 import open_inputs
from step_ref import SEEDS, STEP, TICK
from step_transfer import OUT, run

N_WORKERS = 28
CANDIDATES = 64
REPLAN_TICKS = 7
KNOTS = 5
KEEP = 8


def planning_model(ref):
    spec = mujoco.MjSpec.from_file(str(MODEL))
    geom, body = mujoco.mjtObj.mjOBJ_GEOM, mujoco.mjtObj.mjOBJ_BODY
    for name in ("left_tip", "right_tip", "right_shoe", "right_peg"):
        for term, sensor_type in (("pos", mujoco.mjtSensor.mjSENS_FRAMEPOS),
                                  ("vel", mujoco.mjtSensor.mjSENS_FRAMELINVEL),
                                  ("omega", mujoco.mjtSensor.mjSENS_FRAMEANGVEL),
                                  ("up", mujoco.mjtSensor.mjSENS_FRAMEZAXIS)):
            spec.add_sensor(name=f"{name}_{term}", type=sensor_type, objtype=geom, objname=name)
    for name, a, b in (("left_N", "left_tip", "floor"), ("right_N", "right_tip", "floor"),
                       ("shoe_N", "right_shoe", "right_peg")):
        spec.add_sensor(name=name, type=mujoco.mjtSensor.mjSENS_CONTACT, objtype=geom, objname=a,
                        reftype=geom, refname=b, intprm=[2, 3, 1])
    for term, kind in (("com", mujoco.mjtSensor.mjSENS_SUBTREECOM),
                       ("momentum", mujoco.mjtSensor.mjSENS_SUBTREEANGMOM),
                       ("root_up", mujoco.mjtSensor.mjSENS_FRAMEZAXIS)):
        spec.add_sensor(name=term, type=kind, objtype=body, objname="rider")
    spec.add_sensor(name="contact_count", type=mujoco.mjtSensor.mjSENS_CONTACT, intprm=[1, 0, 1])
    model = spec.compile()
    model.opt.ls_iterations = ref.m.opt.ls_iterations
    assert (model.nq, model.nv, model.nu, model.na) == (ref.m.nq, ref.m.nv, ref.m.nu, 0)
    return model


class Teacher:
    def __init__(self, ref, table, seed, runner, model, scratch, transfer_mode, sustained_transfer=False):
        self.ref, self.table, self.runner, self.m, self.scratch = ref, table, runner, model, scratch
        self.sensor = {model.sensor(i).name: slice(model.sensor_adr[i], model.sensor_adr[i]+model.sensor_dim[i])
                       for i in range(model.nsensor)}
        self.rng = np.random.default_rng(seed)
        self.lift = int(np.flatnonzero(table["phase"] == "swing")[0])
        self.touch = int(np.flatnonzero(table["phase"] == "touchdown")[0])
        self.transfer = int(np.flatnonzero(table["phase"] == "transfer")[0])
        self.start = self.lift+max(1, (self.touch-self.lift)//2)
        self.sustained_transfer = sustained_transfer
        self.stop = len(table["t"])-1 if sustained_transfer else self.transfer+21
        self.span = ref.rig.hi-ref.rig.lo
        self.noise = .5*self.span*np.array([.06 if "_hip_" in name or "_knee" in name or "_ankle_" in name else .10
                                          for name in table["actuator_names"]])
        self.goal = ref.tip0[1,:2]+[STEP, 0.]
        self.previous = np.zeros(model.nu)
        self.plan = None
        self.plan_at = None
        self.logs = []
        self.air = False
        self.contact = False
        self.transfer_mode = transfer_mode

    def terms(self, state, sensors, commands, baseline, index, landed):
        f, m = self.ref, self.m
        # Keep dense costs at six-millisecond spacing, with the last physics state retained.
        frame = np.r_[np.arange(0, state.shape[1]-1, 3), state.shape[1]-1]
        state, sensors, commands = state[:,frame], sensors[:,frame], commands[:,frame]
        baseline, index = baseline[frame], index[frame]
        weight_dt = np.diff(frame, prepend=-1)*m.opt.timestep
        sense = lambda name: sensors[..., self.sensor[name]]
        norm = lambda value: np.linalg.norm(value, axis=-1)
        q = state[..., 1:1+m.nq]
        vel = state[..., 1+m.nq:1+m.nq+m.nv]
        qref, vref = self.table["q"][index], self.table["v"][index]
        rpos, lpos = sense("right_tip_pos"), sense("left_tip_pos")
        rh = rpos[...,2]-f.r
        rn = np.maximum(0., -sense("right_N")[...,2])
        ln = np.maximum(0., -sense("left_N")[...,2])
        sn = np.maximum(0., -np.sum(sense("shoe_N")*sense("right_peg_up"), axis=-1))
        rvel = sense("right_tip_vel")
        lvel = sense("left_tip_vel")
        bottom = np.array([0., 0., -f.r])
        rslip = norm((rvel+np.cross(sense("right_tip_omega"), bottom))[...,:2])
        lslip = norm((lvel+np.cross(sense("left_tip_omega"), bottom))[...,:2])
        shoe_v = sense("right_shoe_vel")-sense("right_peg_vel")-np.cross(
            sense("right_peg_omega"), sense("right_shoe_pos")-sense("right_peg_pos"))
        normal = sense("right_peg_up")
        shoe_slip = norm(shoe_v-np.sum(shoe_v*normal, axis=-1)[...,None]*normal)
        # A valid touchdown follows clearance in the real state or within the sample.
        flew = self.air | np.maximum.accumulate((rh > .002) & (rn < 5.), axis=1)
        touch = flew & (rn >= 40.)
        touched = landed | np.maximum.accumulate(touch, axis=1)
        flight = ~touched & (index[None,:] < self.transfer)
        desired_transfer = touched | (index[None,:] >= self.transfer)
        cap_target = self.table["cap_target"][index]
        moment = norm(sense("momentum")[:,-1])
        request = (f.kp*(commands-q[..., f.rig.qadr])+m.actuator_biasprm[:,2]*vel[..., f.act_dof])/f.flim
        near_joint = m.jnt_range[m.actuator_trnid[:,0]]
        joint = np.abs((q[..., f.rig.qadr]-near_joint.mean(axis=1))/(np.diff(near_joint,axis=1)[:,0]/2.))
        root_error = 2.*np.arccos(np.clip(np.abs(np.sum(q[...,3:7]*qref[...,3:7], axis=-1)), 0., 1.))
        expected_load = np.where(desired_transfer, 150., 0.)
        # Use leg/arm commands only with room in the servo limits. This barrier is on
        # requested torque because applied torque is already clipped by the model.
        running = {
            "pelvis_position": (100, norm(q[...,:3]-qref[...,:3])/.02),
            "pelvis_rotation": (100, root_error/.05),
            "pelvis_height": (50,np.maximum(0.,np.abs(q[...,2]-qref[...,2])-.02)/.02),
            "support_drift": (500,norm(lpos-cap_target[:,0])/.005),
            "support_speed": (200,norm(lvel)/.02),
            "support_slip": (500,np.where(ln>20., lslip, 0.)/.02),
            "swing_clearance": (300,np.where(flight,np.maximum(0.,.005-rh)+np.maximum(0.,rh-.017),0.)/.010),
            "swing_lateral": (200,np.where(flight,np.abs(rpos[...,1]-cap_target[:,1,1]),0.)/.010),
            "swing_apex": (200,np.where(flight & (index < (self.touch+self.lift)//2),
                                        np.maximum(0.,cap_target[:,1,2]-f.r-rh),0.)/.010),
            "com_support": (200,norm(sense("com")[...,:2]-np.where(desired_transfer[...,None],
                                                   .5*(rpos[...,:2]+lpos[...,:2]),lpos[...,:2]))/.02),
            "yaw": (500,np.abs(2.*np.arctan2(q[...,6],q[...,3])-2.*np.arctan2(qref[...,6],qref[...,3]))/.02),
            "tilt": (300,norm(sense("root_up")[...,:2])/.02),
            "joint_speed": (10,norm(vel[...,6:])),
            "control_offset": (20,norm(commands-baseline)/.1),
            "control_rate": (20,norm(np.diff(commands, axis=1, prepend=commands[:,:1]))/.05),
            "joint_limit": (500,norm(np.logaddexp(0.,20.*(joint-.95))/20.)),
            "extra_contacts": (500,np.maximum(0.,sense("contact_count")[...,0]-9.-desired_transfer)),
            "shoe_force": (500,np.maximum(0.,60.-sn)/20.),
            "shoe_slip": (500,np.where(sn>1.,shoe_slip,0.)/.02),
            "normal_retention": (800,np.maximum(0.,expected_load-rn)/100.),
            "relift": (1000,np.where(desired_transfer,np.maximum(0.,rh),0.)/.010),
            "torque_barrier": (500,norm(np.maximum(0.,np.abs(request)-.9))/.1),
        }
        horizon = float(np.sum(weight_dt))
        scores = {name: w*np.sum(value**2*weight_dt,axis=-1)/horizon for name,(w,value) in running.items()}
        scores["post_touch_slip"] = 1000*(np.sum(np.where(touched & (rn>20.),rslip,0.)*weight_dt,axis=-1)/.02)**2
        first = np.where(np.any(touch,axis=1), np.argmax(touch,axis=1), len(frame)-1)
        rows = np.arange(len(state))
        touchdown = rpos[rows,first]
        touchdown_vel = rvel[rows,first]
        # Once the measured first touch has happened, score the final planted location.
        if landed:
            touchdown, touchdown_vel = rpos[:,-1], rvel[:,-1]
        scores["terminal_landing"] = (500*(norm(touchdown[:,:2]-self.goal)/.010)**2
                                     +300*(norm(touchdown_vel[:,:2])/.05)**2
                                     +300*((touchdown_vel[:,2]+(0. if landed else .08))/.10)**2)
        scores["terminal_full_state"] = 5.*(100*(norm(q[:,-1,:3]-qref[-1,:3])/.02)**2
            +100*(root_error[:,-1]/.05)**2+scores["terminal_landing"]
            +800*(np.maximum(0.,150.-rn[:,-1])/100.)**2+200*(norm(vel[:,-1]-vref[-1])/2.)**2)
        scores["terminal_momentum"] = 50*np.minimum(moment/.05, 10.)**2
        if self.sustained_transfer:
            # Penalize the full terminal hold, including a drop just before the endpoint.
            tail = frame >= frame[-1]-round(.30/m.opt.timestep)
            com = sense("com")[...,:2]
            def fraction(axis):
                span = rpos[...,axis]-lpos[...,axis]
                delta = com[...,axis]-lpos[...,axis]
                return delta*span/np.maximum(span**2,.02**2)
            load_deficit = np.maximum(0.,150.-rn[:,tail])/100.
            scores["terminal_transfer"] = 2500.*np.mean(load_deficit**2,axis=1) + 2000.*load_deficit[:,-1]**2
            for axis in (0,1):
                scores["terminal_transfer"] += 1200.*(np.maximum(0.,.4-fraction(axis)[:,-1])/.20)**2
        scores["fall"] = np.where(np.any((q[...,2]<.9) | (sense("root_up")[...,2]<np.cos(np.pi/6)),axis=1), 30000.,0.)
        return scores

    def replan(self, data, j):
        started = perf_counter()
        m, f = self.m, self.ref
        dt = m.opt.timestep
        count = max(round(.48/dt), round(((self.transfer-j)*TICK+.112)/dt))
        if self.sustained_transfer and j >= self.touch:
            count = max(count,round(.60/dt))
        steps = np.arange(count)*dt
        knot_t = np.linspace(0., count*dt, KNOTS)
        index = np.minimum(j+(steps/TICK+1e-8).astype(int), len(self.table["u"])-1)
        nominal = self.table["u"][index]
        center = np.zeros((KNOTS,m.nu))
        if self.plan is not None:
            center[:] = self.plan(np.clip((j-self.plan_at)*TICK+knot_t, self.plan.x[0], self.plan.x[-1]))
        noise = self.rng.normal(size=(CANDIDATES,KNOTS,m.nu))*self.noise
        noise[:, -1] *= .7
        noise[0] = 0.
        delta = np.clip(center+noise, -.3*self.span, .3*self.span)
        slopes = np.gradient(delta, knot_t, axis=1)
        curves = CubicHermiteSpline(knot_t,delta,slopes,axis=1)(steps)
        planned = np.clip(nominal+np.clip(curves, -.3*self.span, .3*self.span), f.rig.lo, f.rig.hi)
        # Approximate the real preloader in the open-loop candidates after planned touchdown.
        if self.transfer_mode.get("preload"):
            jac = np.empty((3, m.nv))
            mujoco.mj_jacGeom(f.m,data,jac,None,f.tip[1])
            right = np.char.startswith(self.table["actuator_names"], "right_")
            torque = np.clip(-145.*jac[2,f.act_dof[right]],-.18*f.flim[right],.18*f.flim[right])
            ramp = np.clip((steps-(0. if self.contact else max(0.,(self.transfer-j)*TICK)))/.084,0.,1.)
            planned[...,right] = np.clip(planned[...,right]+(ramp*ramp*(3.-2.*ramp))[:,None]
                                          *torque/f.kp[right],f.rig.lo[right],f.rig.hi[right])
        state_kind = mujoco.mjtState.mjSTATE_FULLPHYSICS
        fixed = np.empty(mujoco.mj_stateSize(m,state_kind))
        mujoco.mj_getState(f.m,data,fixed,state_kind)
        states = np.tile(fixed,(3,1))
        dq = self.rng.normal(0.,.001,m.nv)
        dq[:3] *= 2.
        dv = self.rng.normal(0.,.05,m.nv)
        for i,sign in enumerate((-1.,1.),1):
            mujoco.mj_integratePos(m,states[i,1:1+m.nq],sign*dq,1.)
            states[i,1+m.nq:] += sign*dv
        states = np.tile(states,(CANDIDATES,1))
        warm = np.tile(data.qacc_warmstart,(len(states),1))
        controls = np.repeat(planned,3,axis=0)
        xs, sensors = self.runner.rollout(m,self.scratch,states,controls,initial_warmstart=warm)
        terms = self.terms(xs,sensors,controls,nominal,index,self.contact)
        score = sum(terms.values()).reshape(CANDIDATES,3)
        risk = np.mean(score,axis=1)+.25*np.max(score,axis=1)
        winners = np.argsort(np.where(np.isfinite(risk),risk,np.inf))[:KEEP]
        finite = winners[np.isfinite(risk[winners])]
        chosen = delta[finite].mean(axis=0) if len(finite) else center
        self.plan = CubicHermiteSpline(knot_t,chosen,np.gradient(chosen,knot_t,axis=0))
        self.plan_at = j
        best = finite[0] if len(finite) else 0
        self.logs.append(dict(t=j*TICK, milliseconds=1000*(perf_counter()-started), trajectories=len(states),
                              best_cost=float(risk[best]) if np.isfinite(risk[best]) else None,
                              nominal_cost=float(risk[0]) if np.isfinite(risk[0]) else None,
                              costs={k:float(a.reshape(CANDIDATES,3)[best].mean()) for k,a in terms.items()}
                              if np.isfinite(risk[best]) else {}))

    def command(self, data, j, nominal):
        if j < self.start:
            return nominal
        shoes,caps,_ = self.ref.rig.loads()
        self.air |= caps[1] < 5. and data.geom_xpos[self.ref.tip[1],2]-self.ref.r>.002
        self.contact |= self.air and caps[1]>=40.
        if j<self.stop and (j-self.start)%REPLAN_TICKS==0:
            self.replan(data,j)
        if self.plan is None:
            return nominal
        fade = float(np.clip(1.-(j-self.stop)/12,0.,1.))
        correction = np.clip(self.plan(np.clip((j-self.plan_at)*TICK,0.,self.plan.x[-1])), -.3*self.span,.3*self.span)
        # Low-pass emitted control before the contact-conditioned inner controller.
        self.previous = .5*self.previous+.5*fade*correction
        return np.clip(nominal+self.previous,self.ref.rig.lo,self.ref.rig.hi)


def main():
    gate = json.loads((OUT/"summary.json").read_text())
    selected = gate["selected"]
    if selected is None or not gate["variants"][selected]["gate"]:
        raise RuntimeError("transfer panel must pass before teacher sampling")
    table = dict(np.load(OUT/"teacher-reference.npz"))
    base = json.loads((OUT/f"{selected}.json").read_text())
    ref, _, _, _ = open_inputs()
    model = planning_model(ref)
    scratch = [mujoco.MjData(model) for _ in range(N_WORKERS)]
    cases = []
    with rollout.Rollout(nthread=N_WORKERS) as runner:
        for seed in SEEDS:
            teacher = Teacher(ref,table,1700+seed,runner,model,scratch,gate["controller_options"])
            case,trace,_ = run(ref,table,seed,teacher=teacher,**gate["controller_options"])
            cases.append(dict(case=case, plans=teacher.logs, executed_trace=trace))
            print(seed, case, flush=True)
            write_json(OUT/"teacher.json", dict(base=selected, base_summary=base["summary"], seeds=cases))
    print("teacher totals", {key:sum(bool(row["case"][key]) for row in cases)
                            for key in ("fell","survived_100ms","retained_100ms")}, flush=True)


if __name__=="__main__":
    main()
