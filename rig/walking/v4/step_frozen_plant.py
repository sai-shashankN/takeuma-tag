"""Part 7c frozen-plant diagnostic grid and held-out transfer gate."""
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from multiprocessing import get_context

import mujoco
import numpy as np

import step_event as event
from step_capture import OMEGA

OUT = event.HERE/"step-part7c"
GRID_SEEDS = (101,102,103,104)
DESCENTS = (.040,.060,.080,.100)
BIASES = (-.120,-.080,-.040,0.)
SWING_S = .30
TERMINAL_SPEED = .10
NAMES = (*event.STRAPPED_NAMES,"descent_s","b_plant_m")


class FrozenPlant(event.StrappedController):
    def __init__(self,ref,params,repaired):
        super().__init__(ref,params[:len(event.STRAPPED_NAMES)],repaired)
        self.descent_s,self.bias = params[-2:]
        self.transfer_timeout = self.transfer_s+1.+event.TICK
        self.floor_z = float(ref.m.geom_pos[ref.rig.floor,2])
        self.unbiased_x = self.raw_x = self.planned_x = None
        self.last_clearance = None
        self.descent_xyz = None
        self.issued_xyz = self.cap0[1].copy()
        self.contact = None
        self.terminal = []

    def advance(self,d,com,v,tips,shoes,caps):
        previous_phase = self.phase
        super().advance(d,com,v,tips,shoes,caps)
        if previous_phase == "lean" and self.phase == "pull":
            origin = self.cap0[1,0]
            old_step = self.step
            self.unbiased_x = float(com[0]+v[0]/OMEGA)
            self.raw_x = self.unbiased_x+self.bias
            self.planned_x = float(np.clip(self.raw_x,origin+.20,origin+.40))
            self.step = self.planned_x-origin
            self.right_goal[0] = self.planned_x
            self.height = min(self.height*self.step/old_step,np.interp(self.step,[.20,.40],[.028,.050]))
        if previous_phase != "plant" and self.phase == "plant":
            self.descent_xyz = self.right_goal.copy()
            self.descent_xyz[2] = self.cap0[1,2]+self.height
        if self.phase == "plant":
            velocity = self.cap_velocity(d)
            self.terminal.append(dict(t=float(d.time),vx_mps=float(velocity[0]),
                                      horizontal_mps=float(np.linalg.norm(velocity[:2])),
                                      vz_mps=float(velocity[2])))
        self.last_clearance = self.clearance(tips)

    def clearance(self,tips):
        return float(tips[1,2]-self.ref.r-self.floor_z)

    def cap_velocity(self,d):
        jac = np.empty((3,self.m.nv))
        mujoco.mj_jacGeom(self.m,d,jac,None,self.ref.tip[1])
        return jac@d.qvel

    def touchdown_detected(self,d,tips,caps):
        height = self.clearance(tips)
        if self.last_clearance is None or not self.last_clearance>0.>=height:
            return False
        velocity = self.cap_velocity(d)
        actual = float(tips[1,0])
        commanded = float(self.issued_xyz[0])
        self.contact = dict(
            time_s=float(d.time), raw_x_m=float(self.raw_x),
            capture_at_trigger_x_m=self.unbiased_x, planned_x_m=self.planned_x,
            spline_x_m=commanded, actual_x_m=actual, actual_vx_mps=float(velocity[0]),
            actual_vz_mps=float(velocity[2]), horizontal_mps=float(np.linalg.norm(velocity[:2])),
            previous_clearance_mm=1000*self.last_clearance, clearance_mm=1000*height,
            plan_shift_from_237_mm=1000*(self.planned_x-self.cap0[1,0]-self.original_step),
            clamp_shift_mm=1000*(self.planned_x-self.raw_x),
            unfinished_mm=1000*(self.planned_x-commanded),
            tracking_mm=1000*(commanded-actual), miss_mm=1000*(self.planned_x-actual),
            cap_load_N=float(caps[1]), terminal_phase=self.phase=="plant",
            terminal_elapsed_s=float(d.time-self.enter) if self.phase=="plant" else None)
        return True

    @property
    def original_step(self):
        return self.initial_goal_x-self.cap0[1,0]

    def start_descent(self,t,progress,capture_x):
        return t-self.enter >= SWING_S-1e-9

    def allow_rear_lift(self):
        return False

    def targets(self,t,com,v):
        share,pitch,angles,com_target = super().targets(t,com,v)
        if self.phase == "swing":
            age = t-self.enter
            self.cap_targets[1,:2] = self.cap0[1,:2]+event.c2_move(np.clip(age/SWING_S,0.,1.))*(
                self.right_goal[:2]-self.cap0[1,:2])
            self.cap_targets[1,2] = self.cap0[1,2]+self.height*event.c2_move(np.clip(age/.14,0.,1.))
        elif self.phase == "plant":
            f = event.c2_move(np.clip((t-self.enter)/self.descent_s,0.,1.))
            self.cap_targets[1] = self.descent_xyz
            ground = self.floor_z+self.ref.r-.004
            self.cap_targets[1,2] = (1.-f)*self.descent_xyz[2]+f*ground
        return share,pitch,angles,com_target

    def command(self,d,t,com,v):
        command = super().command(d,t,com,v)
        self.issued_xyz = self.cap_targets[1].copy()
        return command

    def add_task_torque(self,d,requested):
        if self.phase != "plant":
            return
        # Translate measured cap velocity into a braking wrench. Project its
        # Jacobian into directions compatible with the straps and stance cap.
        f,m = self.ref,self.m
        jac = np.empty((3,m.nv))
        mujoco.mj_jacGeom(m,d,jac,None,f.tip[1])
        pos = d.geom_xpos[f.tip[1]]
        velocity = (jac@d.qvel)[:2]
        desired = np.clip(7.*(self.cap_targets[1,:2]-pos[:2]),-TERMINAL_SPEED,TERMINAL_SPEED)
        force = np.clip(300.*(desired-velocity),-160.,160.)
        left = event.point_jac(m,d,f.pole[0],d.geom_xpos[f.tip[0]]-[0.,0.,f.r])
        weld = d.efc_J.reshape(d.nefc,m.nv)[np.concatenate(event.strap_rows(f,d))]
        fixed = np.vstack((weld,left))
        projected = jac[:2]-((fixed.T@np.linalg.solve(fixed@fixed.T+1e-5*np.eye(len(fixed)),
                                                      fixed@jac[:2].T)).T)
        requested += projected[:,f.act_dof].T@force


def run(ref,frozen,descent_s,bias,seed,record=False):
    params = np.r_[frozen,descent_s,bias]
    ctrl = FrozenPlant(ref,params,True)
    ctrl.initial_goal_x = float(ctrl.right_goal[0])
    case,trace = event.simulate(ref,params,seed,record=True,controller_factory=lambda *_:ctrl)
    td = ctrl.contact
    transfer_done = td["time_s"]+ctrl.transfer_s if td else None
    survived = bool(td and not case["fell"] and case["end_s"] >= transfer_done+1.-1e-8)
    trailing = [r["caps_N"][1] for r in trace if case["end_s"]-.30-1e-8 <= r["t"] <= case["end_s"]]
    min_load = min(trailing) if td and case["end_s"]>=td["time_s"]+.30 and trailing else None
    peak_vxy = max((s["horizontal_mps"] for s in ctrl.terminal),default=None)
    plant_pass = td is not None and abs(td["miss_mm"]) <= 30.
    load_pass = min_load is not None and min_load >= 150.
    slip_pass = td is not None and case["slip_mm"] <= 20.
    result = dict(case,contact=td,plant_pass=plant_pass,stood_1s=survived,
                  transfer_done_s=transfer_done,transfer_tail_min_N=min_load,
                  load_pass=load_pass,slip_pass=slip_pass,
                  passed=plant_pass and survived and load_pass and slip_pass,
                  descent_start_s=ctrl.terminal[0]["t"] if ctrl.terminal else None,
                  descent_peak_horizontal_mps=peak_vxy,
                  descent_speed_pass=bool(td and td["terminal_phase"] and peak_vxy is not None
                                          and max(peak_vxy,td["horizontal_mps"])<=TERMINAL_SPEED),
                  descent_samples=ctrl.terminal)
    return result,trace if record else None


def load_inputs():
    prior = json.loads((event.HERE/"step-part7"/"validation.json").read_text())
    return event.open_strapped(),np.array([prior["params"][key] for key in event.STRAPPED_NAMES])


def init_worker():
    global REF, FROZEN
    REF,FROZEN = load_inputs()


def trial(task):
    descent,bias,seed = task
    return run(REF,FROZEN,descent,bias,seed)[0]


def score(cases):
    # Prefer whole transfers, then accurate plants. Give missed touchdowns
    # a fixed error so a single good touchdown cannot win a four-seed cell.
    worst = [abs(c["contact"]["miss_mm"]) if c["contact"] else 1000. for c in cases]
    return (-sum(c["passed"] for c in cases),-sum(c["plant_pass"] for c in cases),
            float(np.median(worst)),float(np.mean(worst)))


def counts(cases):
    return dict(n=len(cases),swings=sum(bool(c["swing"]) for c in cases),
                touchdowns=sum(c["contact"] is not None for c in cases),
                falls=sum(c["fell"] for c in cases),
                **{name:sum(c[name] for c in cases) for name in
                   ("plant_pass","stood_1s","load_pass","slip_pass","passed","descent_speed_pass")})


def write_table(cells,gate,descent,bias):
    columns = ("panel","descent_ms","b_plant_mm","seed","time_s","raw_x_m","capture_at_trigger_x_m",
               "planned_x_m","spline_x_m","actual_x_m","actual_vx_mps","actual_vz_mps",
               "plan_shift_from_237_mm","clamp_shift_mm","unfinished_mm","tracking_mm","miss_mm",
               "terminal_elapsed_s","descent_peak_horizontal_mps","left_peak_strap_N",
               "stood_1s","transfer_tail_min_N","slip_mm","passed")
    with (OUT/"decomposition.csv").open("w",newline="") as handle:
        writer = csv.DictWriter(handle,fieldnames=columns,extrasaction="ignore")
        writer.writeheader()
        for panel,ds,b,cases in [*(("grid",c["descent_s"],c["b_plant_m"],c["cases"]) for c in cells),
                                 ("gate",descent,bias,gate)]:
            for r in cases:
                writer.writerow({**r,**(r["contact"] or {}),"panel":panel,"descent_ms":round(1000*ds),
                                 "b_plant_mm":round(1000*b),"left_peak_strap_N":r["peak_strap_tension_N"][0]})


def render_best(ref,params,ds,bias,cases,label,panel):
    picked = min(cases,key=lambda case:score([case]))
    metrics,trace = run(ref,params,ds,bias,picked["seed"],record=True)
    assert metrics==picked
    if picked["passed"]:
        description = "lands the frozen target and holds the transfer"
    elif picked["contact"]:
        description = "touches down but fails the full transfer gate"
    else:
        description = "ends without a detected touchdown"
    event.publish(ref,label,trace,f"The best {panel} frozen-plant run {description}.")
    return picked["seed"]


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    event.OUT = OUT
    ref,frozen = load_inputs()
    cells = []
    with ProcessPoolExecutor(max_workers=8,mp_context=get_context("spawn"),initializer=init_worker) as pool:
        for descent,bias in product(DESCENTS,BIASES):
            cases = list(pool.map(trial,[(descent,bias,seed) for seed in GRID_SEEDS]))
            cells.append(dict(descent_s=descent,b_plant_m=bias,cases=cases,counts=counts(cases),rank=score(cases)))
        selected = min(cells,key=lambda c:c["rank"])
        ds,bias = selected["descent_s"],selected["b_plant_m"]
        gate = list(pool.map(trial,[(ds,bias,seed) for seed in event.SEEDS]))
    panel = dict(frozen_params=dict(zip(event.STRAPPED_NAMES,frozen.tolist())),parameter_names=NAMES,
                 grid_seeds=GRID_SEEDS,gate_seeds=list(event.SEEDS),workers=8,cells=cells,
                 selection=dict(descent_s=ds,b_plant_m=bias,counts=selected["counts"],rank=selected["rank"]),
                 gate=dict(counts=counts(gate),passed=sum(c["passed"] for c in gate)>=10,cases=gate))
    write_table(cells,gate,ds,bias)
    event.write_json(OUT/"panel.json",panel)
    panel["selection"]["best_seed"] = render_best(ref,frozen,ds,bias,selected["cases"],"grid-best","grid")
    panel["gate"]["best_seed"] = render_best(ref,frozen,ds,bias,gate,"best","gate")
    event.write_json(OUT/"panel.json",panel)
    print(panel["selection"],panel["gate"]["counts"],flush=True)


if __name__ == "__main__":
    main()
