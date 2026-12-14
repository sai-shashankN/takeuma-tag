"""A gravity-driven v4.1 catch step with a left-cap lift and right-support settle."""
import hashlib

import mink
import mujoco
import numpy as np
from scipy.interpolate import BPoly, CubicSpline
from mujoco import rollout

from review_v4 import MODEL, write_json
from step_dynamic import OUT, OMEGA
from step_mpc import N_WORKERS, Teacher, planning_model
from step_part2 import open_inputs, point_jac
from step_part4 import Trace, render
from step_ref import CapPoint, SEEDS, TICK
from step_transfer import run

STEP = .20
LEAN = 60
SWING = 25
CATCH = 1
TRANSFER = 28
SETTLE = 87


def c2_move(x):
    return x**3*(10.+x*(-15.+6.*x))


def blend(t, a, b):
    return c2_move(np.clip((t-a)/(b-a),0.,1.))


def targets(ref):
    ref._kin(ref.q0)
    com0 = ref.d.subtree_com[ref.rider].copy()
    left, right = ref.tip0
    # From rest around the planted rear cap, speed is tied to displacement.
    # Choose the longest allowed step to keep the DCM lead as small as possible.
    x_start, x_touch = .019, .126
    y_touch = -.132
    fall_time = np.arccosh(x_touch/x_start)/OMEGA
    fall_ticks = round(fall_time/TICK)
    fall_time = fall_ticks*TICK
    x_start = x_touch/np.cosh(OMEGA*fall_time)
    y_start = y_touch/np.cosh(OMEGA*fall_time)
    td = (LEAN+fall_ticks)*TICK
    start = LEAN*TICK
    swing = td-SWING*TICK
    finish = td+(CATCH+TRANSFER)*TICK
    end = finish+SETTLE*TICK
    t = np.arange(round(end/TICK)+1)*TICK
    offset = np.array([x_start,y_start])
    lean_xy = left[:2]+offset
    com_td = left[:2]+offset*np.cosh(OMEGA*fall_time)
    vel_td = OMEGA*offset*np.sinh(OMEGA*fall_time)
    acc_td = OMEGA**2*(com_td-left[:2])
    goal = right[:2]+[STEP,0.]
    settled = goal+[.008,.010]
    lean_plan = BPoly.from_derivatives([0.,start], [
        [com0[:2],np.zeros(2),np.zeros(2)],[lean_xy,np.zeros(2),OMEGA**2*offset]])
    capture_plan = BPoly.from_derivatives([td,finish,end], [
        [com_td,vel_td,acc_td],
        [settled,np.array([.024,0.]),np.zeros(2)],
        [settled+[.010,0.],np.zeros(2),np.zeros(2)]])
    com = np.empty((len(t),3))
    com[:,2] = 1.20+(com0[2]-1.20)*(1.-blend(t,0.,start))
    before, free = t<start-1e-8,(t>=start-1e-8)&(t<td-1e-8)
    com[before,:2] = lean_plan(t[before])
    com[free,:2] = left[:2]+np.cosh(OMEGA*(t[free]-start))[:,None]*offset
    com[~(before|free),:2] = capture_plan(t[~(before|free)])
    tips = np.tile(ref.tip0,(len(t),1,1))
    swing_progress = np.clip((t-swing)/(td-swing),0.,1.)
    tips[:,1,0] += STEP*c2_move(swing_progress)
    # Clearance is a C² hump. The planned cap is planted with zero horizontal motion.
    tips[:,1,2] += .016*64.*swing_progress**3*(1.-swing_progress)**3
    rear_lift = blend(t,td+.216,finish+.12)
    tips[:,0,2] += .012*rear_lift
    right_share = .5*(1.-blend(t,0.,start)) + blend(t,td,td+.216)
    phase = np.select([t<swing-1e-8,t<td-1e-8,t<td+CATCH*TICK-1e-8],
                      ["shift","swing","touchdown"],default="transfer")
    return dict(t=t,phase=phase,com_target=com,cap_target=tips,right_share=right_share,
                virtual_pivot_xy=left[:2]+right_share[:,None]*(goal-left[:2]),
                swing_start=swing,touchdown=td,transfer_end=finish,
                target_v_td=vel_td, target_capture_lead= com_td+vel_td/OMEGA-goal)


def fit(ref, plan):
    m = ref.m
    config = mink.Configuration(m,ref.q0)
    caps = [CapPoint(g) for g in ref.tip]
    seats = [mink.RelativeFrameTask(f"{side}_shoe","geom",f"{side}_peg","geom",1.,1.)
             for side in ("left","right")]
    for task,(pos,rot) in zip(seats,ref.rel0):
        task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(rot),pos))
    torso = mink.FrameTask("rider","body",0.,[3.,9.,3.])
    body_start = config.get_transform_frame_to_world("rider","body")
    body_lean = mink.SE3.from_rotation_and_translation(mink.SO3.from_y_radians(np.deg2rad(7.)),
                                                       body_start.translation())
    pole = mink.FrameTask("right_pole","body",0.,[1.,6.,2.])
    pole_start = config.get_transform_frame_to_world("right_pole","body")
    pole_upright = mink.SE3.from_rotation(mink.SO3.identity())
    com = mink.ComTask([60.,60.,24.])
    posture = mink.PostureTask(m,.1)
    posture.set_target_from_configuration(config)
    rate = {m.joint(j).name:4. for j in range(1,m.njnt)}
    limits = [mink.ConfigurationLimit(m),mink.VelocityLimit(m,rate),
              mink.FreeJointVelocityLimit(m,max_linear_velocity=[1.2]*3,max_angular_velocity=[2.5]*3)]
    vectors, hard = [], []
    for i,t in enumerate(plan["t"]):
        for task,target in zip(caps,plan["cap_target"][i]):
            task.target=target
        com.set_target(plan["com_target"][i])
        torso.set_target(body_start.interpolate(body_lean,float(blend(t,0.,LEAN*TICK))))
        pole.set_target(pole_start.interpolate(pole_upright,float(blend(t,plan["swing_start"],plan["touchdown"]))))
        if i:
            v=mink.solve_ik(config,[com,torso,pole,posture],TICK,"daqp",damping=1e-5,
                            constraints=[*caps,*seats],limits=limits,safety_break=True)
            config.integrate_inplace(v,TICK)
            for _ in range(4):
                error=max(np.max(np.abs(task.compute_error(config))) for task in (*caps,*seats))
                if error<2e-8:
                    break
                v=mink.solve_ik(config,[],TICK,"daqp",damping=1.,constraints=[*caps,*seats],limits=limits)
                config.integrate_inplace(v,TICK)
        error=max(np.max(np.abs(task.compute_error(config))) for task in (*caps,*seats))
        if error > 1e-6:
            raise RuntimeError(f"hard contact pose error at knot {i}: {error}")
        dq=np.empty(m.nv)
        mujoco.mj_differentiatePos(m,dq,1.,ref.q0,config.q)
        vectors.append(dq)
        hard.append(error)
    return CubicSpline(plan["t"],vectors,bc_type="clamped"),np.array(hard)


def inverse_table(ref, plan, spline):
    m = ref.m
    d = mujoco.MjData(m)
    q, v, accel, tau, raw, residual, ik_com, pole_angle = ([] for _ in range(8))
    com_spline = CubicSpline(plan["t"],plan["com_target"],bc_type="clamped")
    for i,t in enumerate(plan["t"]):
        d.qpos[:]=ref.q0
        mujoco.mj_integratePos(m,d.qpos,spline(t),1.)
        d.qvel[:]=spline(t,1)
        mujoco.mj_forward(m,d)
        acc = spline(t,2)
        inertia=np.empty(m.nv)
        mujoco.mj_mulM(m,d,inertia,acc)
        need = inertia+d.qfrc_bias-d.qfrc_passive
        # Net virtual-pivot acceleration and the commanded unilateral split.
        com_acc = com_spline(t,2)
        com_acc[:2] = OMEGA**2*(plan["com_target"][i,:2]-plan["virtual_pivot_xy"][i])
        total = ref.weight/9.81*(com_acc-np.array([0.,0.,-9.81]))
        total[2] = max(0.,total[2])
        total[:2] = np.clip(total[:2],-1.5*total[2],1.5*total[2])
        proportion=plan["right_share"][i]
        for side,part in enumerate((1.-proportion,proportion)):
            point=d.geom_xpos[ref.tip[side]]-[0.,0.,ref.r]
            jac=point_jac(m,d,ref.pole[side],point)
            need -= jac.T@(part*total)

        # Internal shoe forces redistribute leg and arm effort. Their
        # generalized wrenches cancel on the floating base.
        blocks=[]
        for side in range(2):
            point=d.geom_xpos[ref.shoe[side]]
            rotation=d.geom_xmat[ref.peg[side]].reshape(3,3)
            shoe_jac = point_jac(m,d,ref.foot[side],point)
            pole_jac = point_jac(m,d,ref.pole[side],point)
            blocks.append((shoe_jac-pole_jac).T@rotation)
        shoe_map=np.hstack(blocks)
        shoe_force=np.array([0.,0.,110.+353.*(1.-proportion),0.,0.,110.+353.*proportion])
        maps=shoe_map[ref.act_dof]
        weight=1./ref.flim
        penalty=np.diag([.025,.025,.20]*2)
        change=np.linalg.lstsq(np.vstack((weight[:,None]*maps,penalty)),
            np.r_[weight*(need[ref.act_dof]-maps@shoe_force),np.zeros(6)],rcond=1e-7)[0]
        shoe_force+=change
        for side in (0,3):
            shoe_force[side+2] = max(0.,shoe_force[side+2])
            tangent=shoe_force[side:side+2]
            tangent*=min(1.,1.3*shoe_force[side+2]/max(np.linalg.norm(tangent),1e-9))
        required=(need-shoe_map@shoe_force)[ref.act_dof]
        q.append(d.qpos.copy()); v.append(d.qvel.copy()); accel.append(acc)
        tau.append(np.clip(required,-ref.flim,ref.flim))
        raw.append(required)
        residual.append(need[:6])
        ik_com.append(d.subtree_com[ref.rider].copy())
        pole_angle.append(float(np.rad2deg(np.arccos(np.clip(d.xmat[ref.pole[1],8],-1.,1.)))))
    q,v,accel,tau=map(np.array,(q,v,accel,tau))
    control=np.clip(q[:,ref.rig.qadr]+(tau-m.actuator_biasprm[:,2]*v[:,ref.act_dof])/ref.kp,ref.rig.lo,ref.rig.hi)
    # Begin at the fitted standing equilibrium, then blend into ID as the lean starts.
    w=blend(plan["t"],0.,.18)[:,None]
    control=(1.-w)*ref.u0+w*control
    return dict(q=q,v=v,qacc=accel,tau=tau,u=control,raw_tau=np.array(raw),base_residual=np.array(residual),
                ik_com=np.array(ik_com),pole_angle_deg=np.array(pole_angle),
                actuator_names=np.array([m.actuator(i).name for i in range(m.nu)]),
                model_sha256=np.array(hashlib.sha256(MODEL.read_bytes()).hexdigest()))


def panel(ref, table, with_teacher=False):
    results=[]
    model=planning_model(ref) if with_teacher else None
    runner=rollout.Rollout(nthread=N_WORKERS) if with_teacher else None
    scratch=[mujoco.MjData(model) for _ in range(N_WORKERS)] if with_teacher else None
    servo=CubicSpline(table["t"],table["u"],bc_type="clamped")
    def control(f,d,tb,j,contact):
        return np.clip(d.ctrl+servo(d.time)-tb["u"][j],f.rig.lo,f.rig.hi)
    try:
        for seed in SEEDS:
            tracker=Trace(ref,table)
            teacher=Teacher(ref,table,3500+seed,runner,model,scratch,{},sustained_transfer=True) if with_teacher else None
            if teacher:
                teacher.goal=ref.tip0[1,:2]+[STEP,0.]
            result,_,_=run(ref,table,seed,collect=False,sample=tracker,teacher=teacher,
                           physics_control=control,goal_x=STEP)
            tail=[row for row in tracker.rows if row["t"] > table["t"][-1]-.30]
            min_load=min((row["caps_N"][1] for row in tail),default=0.)
            completed=bool(not result["fell"] and result["end_s"] >= table["transfer_end"]+1.
                and result["touchdown_error_mm"] is not None and result["touchdown_error_mm"] <= 30.
                and min_load >=150. and result["slip_mm"] <=20.)
            results.append(dict(result=result,complete=completed,tail_load_N=min_load,trace=tracker.rows,
                                plans=teacher.logs if teacher else []))
            print(("teacher" if teacher else "base"),seed,result["end_s"],result["touchdown_error_mm"],
                  min_load,completed,flush=True)
    finally:
        if runner:
            runner.close()
    return results


def best(cases):
    def rank(case):
        r=case["result"]
        return (case["complete"],r["touchdown_s"] is not None,not r["fell"],
                case["tail_load_N"],-(r["touchdown_error_mm"] if r["touchdown_error_mm"] is not None else 1000.),
                r["end_s"])
    return max(cases,key=rank)


def main():
    ref,*_=open_inputs()
    plan=targets(ref)
    spline,errors=fit(ref,plan)
    plan.update(inverse_table(ref,plan,spline),hard_error=errors)
    np.savez_compressed(OUT/"dynamic-reference.npz",**plan)
    i=np.searchsorted(plan["t"],plan["touchdown"]-1e-8)
    print("reference touchdown target velocity",plan["target_v_td"],"DCM lead",
          plan["target_capture_lead"],"shaft tilt",plan["pole_angle_deg"][i],flush=True)
    summary={}
    for label,teacher in (("base",False),("teacher",True)):
        cases=panel(ref,plan,teacher)
        picked=best(cases)
        summary[label]=dict(full=sum(c["complete"] for c in cases),
                            touched=sum(c["result"]["touchdown_s"] is not None for c in cases),
                            falls=sum(c["result"]["fell"] for c in cases),
                            best_seed=picked["result"]["seed"])
        write_json(OUT/f"{label}-panel.json",dict(summary=summary[label],cases=cases))
        gif=OUT/f"{label}-best.gif"
        render(ref,picked["trace"],gif)
        r=picked["result"]
        outcome=("catches the step and balances on the front pole" if picked["complete"] else
                 "touches down but falls before settling" if r["touchdown_s"] else "loses balance before planting the right pole")
        gif.with_suffix(".gif.txt").write_text(
            f"The gravity-driven {'step with the landing teacher' if teacher else 'reference step'} {outcome}.\n")
    write_json(OUT/"summary.json",summary)


if __name__=="__main__":
    main()
