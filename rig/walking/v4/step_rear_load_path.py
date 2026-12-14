"""Released-actuator comparison at the frozen rear-unload trigger."""
import hashlib
import json

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import step_event as event
import step_rear_unload as prior
from step_frozen_plant import load_inputs
from step_hand_lift import simulate

OUT = event.HERE/"step-part18"
WINDOW = .150
GATE_WINDOW = .200
BRANCHES = ("baseline","A","B","C","D")
DESCRIPTIONS = dict(baseline="frozen unload controller",A="rear arm with feedforward removed and 5% PD",
                    B="rear ankle torque removed",C="rear arm and ankle release combined",
                    D="rear arm and ankle release with hip and knee flexion",
                    passive="all rear motor torque removed with temporary trunk support",
                    unsupported="all rear motor torque removed without trunk support")


class LoadPath(prior.RearUnload):
    def __init__(self,ref,params,repaired,p):
        super().__init__(ref,params,repaired,p)
        self.branch = self.p.get("branch","baseline")
        self.trigger_hash = None
        self.trigger_pose = None
        self.rear_names = []
        self.release = []
        self.frames = []
        self.last_low = None
        self.longest_low_s = 0.
        self.first_low_success = None
        self.first_clear = None
        self.window_peak_tension = 0.

    def advance(self,d,com,v,tips,shoes,caps):
        before = self.unload
        super().advance(d,com,v,tips,shoes,caps)
        if before is None and self.unload is not None:
            spec = mujoco.mjtState.mjSTATE_INTEGRATION
            state = np.empty(mujoco.mj_stateSize(self.m,spec))
            mujoco.mj_getState(self.m,d,state,spec)
            self.trigger_hash = hashlib.sha256(state.tobytes()).hexdigest()
            self.trigger_pose = d.qpos.copy()
            side = 1-self.unload["stance"]
            self.rear_names = [self.act_names[i] for i in np.flatnonzero(self.side_mask(side))]

    def active(self,t):
        return self.unload is not None and 0.<=t-self.unload["t"]<WINDOW-1e-9

    def servo(self,d,indices):
        f = self.ref
        ctrl = np.clip(d.ctrl[indices],f.rig.lo[indices],f.rig.hi[indices])
        torques = f.kp[indices]*(ctrl-d.qpos[f.rig.qadr[indices]])
        torques += self.m.actuator_biasprm[indices,2]*d.qvel[f.act_dof[indices]]
        return np.clip(torques,-f.flim[indices],f.flim[indices])

    def prepare_substep(self,d,dt):
        super().prepare_substep(d,dt)
        if self.unload is None or self.branch=="baseline":
            return
        f = self.ref
        sw = 1-self.unload["stance"]
        rear = self.side_mask(sw)
        arm = rear&self.arm_mask
        ankle = rear&np.array(["ankle" in n for n in self.act_names])
        pitch = np.array([self.hip[sw],self.knee[sw]])
        if not self.active(float(d.time)):
            # The parent resets the arm and hip-pitch compensation every
            # substep. Clear the remaining overrides after the test window.
            restore = rear&~self.arm_mask
            restore[self.hip[sw]] = False
            d.qfrc_applied[f.act_dof[restore]] = 0.
            if self.branch=="passive":
                d.xfrc_applied[f.rider] = 0.
            return
        if self.branch in ("A","C","D"):
            # Use exactly 5% full joint PD and no inverse-dynamics, hand
            # feedforward, or top-pose servo contribution.
            qerr = event.position_error(self.m,d.qpos,self.q)[f.act_dof[arm]]
            rate = self.previous_v[f.act_dof[arm]]-d.qvel[f.act_dof[arm]]
            pd = .05*(f.kp[arm]*qerr-self.m.actuator_biasprm[arm,2]*rate)
            limit = self.p["arm_clip"]*f.flim[arm]
            d.qfrc_applied[f.act_dof[arm]] = np.clip(pd,-limit,limit)-self.servo(d,arm)
        if self.branch in ("B","C","D"):
            d.qfrc_applied[f.act_dof[ankle]] = -self.servo(d,ankle)
        if self.branch=="D":
            blend = event.c2_move(np.clip((d.time-self.unload["t"])/WINDOW,0.,1.))
            q_goal = self.trigger_pose[f.rig.qadr[pitch]]+np.array([.18,-.36])*blend
            torques = .48*f.kp[pitch]*(q_goal-d.qpos[f.rig.qadr[pitch]])-9.*d.qvel[f.act_dof[pitch]]
            # Extension at either joint would push the footrest down.
            torques = np.clip(torques,[0.,-60.],[45.,0.])
            d.qfrc_applied[f.act_dof[pitch]] = torques-self.servo(d,pitch)
        if self.branch in ("passive","unsupported"):
            d.qfrc_applied[f.act_dof[rear]] = -self.servo(d,rear)
            if self.branch=="passive":
                self.apply_diagnostic_assist(d,dt)

    def observe_substep(self,d,dt):
        super().observe_substep(d,dt)
        if self.unload is None:
            return
        t = float(d.time-dt)
        age = t-self.unload["t"]
        if age>GATE_WINDOW+1e-9:
            return
        f,m = self.ref,self.m
        sw = 1-self.unload["stance"]
        rear = self.side_mask(sw)
        tip,body = f.tip[sw],f.pole[sw]
        plate,caps,_ = f.rig.loads()
        axial = event.strap_loads(f,d)
        # The pole is a fixed child of the hand. Recursive Newton-Euler
        # returns the parent-on-pole spatial force in world axes. Named
        # actuator torque is neither this force nor its vertical component.
        mujoco.mj_rnePostConstraint(m,d)
        force = d.cfrc_int[body,3:].copy()
        weld_ids = event.strap_rows(f,d)[sw]
        weld_force = d.efc_force[weld_ids[:3]].copy()
        hip = self.hip[sw]
        dof = f.act_dof[hip]
        eq_jac = d.efc_J.reshape(d.nefc,m.nv)[weld_ids,dof]
        net = d.actuator_force[rear]+d.qfrc_applied[f.act_dof[rear]]
        height = float(d.geom_xpos[f.shoe[sw],2]-self.start_shoe_z)
        cap_z = float(d.geom_xpos[tip,2]-self.floor_z-f.r)
        row = dict(t=t,age_ms=1000*age,phase=self.phase,rear_cap_N=float(caps[sw]),
                   rear_plate_N=float(plate[sw]),rear_foot_rise_mm=1000*height,rear_cap_clearance_mm=1000*cap_z,
                   hand_vertical_N=float(force[2]),weld_vertical_on_pole_N=float(weld_force[2]),
                   strap_left_N=float(axial[0]),strap_right_N=float(axial[1]),rear_strap_N=float(axial[sw]),
                   rear_torques_Nm=net.tolist(),hip_motor_Nm=float(d.actuator_force[hip]),
                   hip_correction_Nm=float(d.qfrc_applied[dof]),
                   hip_net_motor_Nm=float(d.actuator_force[hip]+d.qfrc_applied[dof]),
                   hip_constraint_Nm=float(d.qfrc_constraint[dof]),hip_weld_Nm=float(eq_jac@d.efc_force[weld_ids]),
                   hip_passive_Nm=float(d.qfrc_passive[dof]),assist_N=float(d.xfrc_applied[f.rider,2]))
        self.release.append(row)
        self.window_peak_tension = max(self.window_peak_tension,float(max(axial)))
        if age<GATE_WINDOW-1e-9 and caps[sw]<=120.:
            self.last_low = t if self.last_low is None else self.last_low
            span = min(float(d.time),self.unload["t"]+GATE_WINDOW)-self.last_low
            self.longest_low_s = max(self.longest_low_s,span)
            if span>=.050-1e-9 and self.first_low_success is None:
                self.first_low_success = t
        else:
            self.last_low = None
        toe_floor_mm = cap_z*1000
        if height>=.030 and toe_floor_mm>=30. and self.first_clear is None:
            self.first_clear = t
        if self.branch in ("passive","unsupported"):
            self.frames.append((row,d.qpos.copy(),sw))

    def command(self,d,t,com,v):
        if self.unload is not None and not hasattr(self,"start_shoe_z"):
            self.start_shoe_z = float(d.geom_xpos[self.ref.shoe[1-self.unload["stance"]],2])
        return super().command(d,t,com,v)


def resample(rows):
    # Preserve named vector channels when interpolating the 2 ms samples.
    if not rows:
        return []
    x = np.array([r["t"] for r in rows])
    grid = x[0]+np.arange(1+int((x[-1]-x[0]+1e-9)/.005))*.005
    indices = np.searchsorted(x,grid+1e-9,side="right")-1
    scalars = {key:np.interp(grid,x,[r[key] for r in rows]) for key in rows[0]
               if key not in ("t","phase","rear_torques_Nm")}
    vec = np.array([r["rear_torques_Nm"] for r in rows])
    torques = np.array([np.interp(grid,x,v) for v in vec.T]).T
    return [dict(t=float(t),phase=rows[indices[i]]["phase"],rear_torques_Nm=torques[i].tolist(),
                 **{key:float(value[i]) for key,value in scalars.items()}) for i,t in enumerate(grid)]


def evaluate(ref,frozen,seed,params,branch,record=False):
    result,replay,c = simulate(ref,frozen,seed,dict(params,branch=branch),LoadPath,record)
    rows = c.release
    during = [r for r in rows if r["age_ms"]<1000*WINDOW-1e-7]
    low = c.first_low_success is not None
    clear = c.first_clear is not None
    safe = result["peak_strap_N"]<=50.
    result.update(branch=branch,trigger=c.unload,trigger_hash=c.trigger_hash,
                  intervention_ms=2*len(during),rear_cap_min_N=min((r["rear_cap_N"] for r in rows),default=None),
                  rear_cap_mean_window_N=float(np.mean([r["rear_cap_N"] for r in during])) if during else None,
                  rear_hand_mean_window_N=float(np.mean([r["hand_vertical_N"] for r in during])) if during else None,
                  longest_cap_under_120_ms=1000*c.longest_low_s,cap_pass=low,clearance_pass=clear,
                  max_cap_clearance_mm=max((r["rear_cap_clearance_mm"] for r in rows),default=None),
                  max_foot_rise_mm=max((r["rear_foot_rise_mm"] for r in rows),default=None),
                  window_peak_strap_N=c.window_peak_tension,strap_pass=safe,passed=low and clear and safe,
                  hip_net_motor_max_abs_Nm=max((abs(r["hip_net_motor_Nm"]) for r in rows),default=None),
                  hip_constraint_max_abs_Nm=max((abs(r["hip_constraint_Nm"]) for r in rows),default=None),
                  hip_weld_max_abs_Nm=max((abs(r["hip_weld_Nm"]) for r in rows),default=None))
    return result,replay,c


def totals(cases):
    return dict(n=len(cases),triggered=sum(r["trigger"] is not None for r in cases),
                falls=sum(r["fell"] for r in cases),
                **{k:sum(r[k] for r in cases) for k in ("cap_pass","clearance_pass","strap_pass","passed")},
                peak_strap_N=max(r["peak_strap_N"] for r in cases))


def rank(r):
    return (r["passed"],r["cap_pass"] and r["clearance_pass"],r["cap_pass"],r["clearance_pass"],
            r["trigger"] is not None,r["longest_cap_under_120_ms"],
            r["max_foot_rise_mm"] if r["max_foot_rise_mm"] is not None else -1000.,
            -r["window_peak_strap_N"])


def publish(ref,frozen,params,branch,rows,name):
    best = max(rows,key=rank)
    row,replay,_ = evaluate(ref,frozen,best["seed"],params,branch,True)
    assert row==best
    event.OUT = OUT
    event.publish(ref,name,replay,f"The {DESCRIPTIONS[branch]} branch tests whether the rear pole unloads.")
    return best["seed"]


def render_still(ref,frame,path):
    row,q,sw = frame
    data = mujoco.MjData(ref.m)
    data.qpos[:] = q
    mujoco.mj_forward(ref.m,data)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [.18,0.,.85]
    camera.distance,camera.azimuth,camera.elevation = 3.4, -111., -14.
    tip = data.geom_xpos[ref.tip[sw]].copy()-[0.,0.,ref.r]
    pad = data.geom_xpos[ref.peg[sw]].copy()
    # Offset the glyphs toward the camera so the shaft and boot do not
    # hide them. The vertical directions and displayed forces are unchanged.
    arrows = ((tip+[-.22,-.20,0.],[0.,0.,row["rear_cap_N"]*.0013],[.18,.8,.3,1.]),
              (pad+[.19,-.20,0.],[0.,0.,row["weld_vertical_on_pole_N"]*.0013],[.9,.2,.68,1.]))
    with mujoco.Renderer(ref.m,width=760,height=640) as renderer:
        renderer.update_scene(data,camera=camera)
        scene = renderer.scene
        for point,v,color in arrows:
            if np.linalg.norm(v)<.001:
                continue
            item = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(item,mujoco.mjtGeom.mjGEOM_ARROW,np.zeros(3),np.zeros(3),np.eye(3).ravel(),color)
            mujoco.mjv_connector(item,mujoco.mjtGeom.mjGEOM_ARROW,.013,point,point+v)
            scene.ngeom += 1
        im = Image.fromarray(renderer.render())
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=18)
    draw.rectangle((0,0,760,89),fill="#142434")
    support = "temporary trunk support" if row["assist_N"]>0. else "no trunk support"
    draw.text((12,9),f"All rear motors released · {support} · +{row['age_ms']:.0f} ms",
              fill="white",font=font)
    draw.text((12,35),f"Green: rear cap normal {row['rear_cap_N']:.0f} N",fill="#6ff38f",font=font)
    draw.text((12,61),f"Magenta: vertical weld force on pole {row['weld_vertical_on_pole_N']:+.0f} N",
              fill="#f296d3",font=font)
    im.save(path)


def passive_witness(ref,frozen,params):
    seed = 10
    witnesses = {}
    for branch in ("passive","unsupported"):
        result,_,ctrl = evaluate(ref,frozen,seed,params,branch)
        if not ctrl.frames:
            continue
        view = min(ctrl.frames,key=lambda frame:abs(frame[0]["age_ms"]-100.))
        residual = [frame for frame in ctrl.frames if 80.<=frame[0]["age_ms"]<150.]
        diagnostic = residual or ctrl.frames
        largest = max(diagnostic,key=lambda frame:frame[0]["rear_cap_N"])
        label = "all-rear-released" if branch=="passive" else "all-rear-released-unsupported"
        if abs(view[0]["age_ms"]-100.)<1e-6:
            render_still(ref,view,OUT/f"{label}-plus-100ms.png")
        render_still(ref,largest,OUT/f"{label}-load.png")
        witnesses[branch] = dict(seed=seed,case=result,nearest_100ms=view[0],largest_load=largest[0],
            min_late_rear_cap_N=min((frame[0]["rear_cap_N"] for frame in residual),default=None),
            max_rear_torque_Nm=max(max(map(abs,r[0]["rear_torques_Nm"])) for r in diagnostic),
            samples=ctrl.release,assisted=branch=="passive")
    return witnesses


def main():
    OUT.mkdir(exist_ok=True)
    ref,frozen = load_inputs()
    params = json.loads((prior.OUT/"panel.json").read_text())["params"]
    panels,traces = {},{}
    for branch in BRANCHES:
        cases,outputs = [],[]
        for seed in event.SEEDS:
            row,_,ctrl = evaluate(ref,frozen,seed,params,branch)
            cases.append(row)
            outputs.append(dict(seed=seed,rear_joint_names=ctrl.rear_names,
                                native_500_hz=ctrl.release,resampled_200_hz=resample(ctrl.release)))
        panels[branch] = dict(cases=cases,counts=totals(cases))
        traces[branch] = outputs
        print(branch,totals(cases),flush=True)
    for seed in event.SEEDS:
        assert len({panels[b]["cases"][seed]["trigger_hash"] for b in BRANCHES})==1
    pick = max(BRANCHES[1:],key=lambda b:(panels[b]["counts"]["passed"],
                   sum(r["cap_pass"] and r["clearance_pass"] for r in panels[b]["cases"]),
                   panels[b]["counts"]["cap_pass"],panels[b]["counts"]["clearance_pass"],
                   sum(r["longest_cap_under_120_ms"] for r in panels[b]["cases"]),
                   -sum(r["window_peak_strap_N"] for r in panels[b]["cases"])))
    for branch in BRANCHES:
        panels[branch]["replay_seed"] = publish(ref,frozen,params,branch,panels[branch]["cases"],f"branch-{branch}")
    best = publish(ref,frozen,params,pick,panels[pick]["cases"],"best-branch")
    witness = passive_witness(ref,frozen,params) if panels[pick]["counts"]["passed"]<8 else None
    event.write_json(OUT/"ablation.json",dict(params=params,branches=panels,winning_branch=pick,best_seed=best,
                     passed=panels[pick]["counts"]["passed"]>=8,passive_witness=witness))
    event.write_json(OUT/"force-trace-200hz.json",dict(sample_rate_hz=200,
                     physics_sample_rate_hz=500,branches=traces))
    print("selected",pick,panels[pick]["counts"],flush=True)


if __name__=="__main__":
    main()
