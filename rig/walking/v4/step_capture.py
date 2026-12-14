"""Replay the frozen Part 7 controller and test a moving capture-point plant."""
import argparse
import json
from math import ceil

import numpy as np

import step_event as event
from step_part4 import pitch

OUT = event.HERE/"step-part7b"
OMEGA = 2.86
MARGIN = .040
SWING_S, DESCENT_S = .30, .14
SUPPORT_S, UNLOAD_S = .200, .050
CONTACT_N = 20.


def plant_goal(origin, support, com_x, vx, remaining):
    capture_at_contact = support + np.exp(OMEGA*remaining)*(com_x + vx/OMEGA - support)
    goal = float(np.clip(capture_at_contact + MARGIN, origin+.20, origin+.40))
    return goal, float(capture_at_contact)


class CaptureController(event.StrappedController):
    def __init__(self, ref, params, repaired, *, adaptive, lift, rows):
        super().__init__(ref,params,repaired)
        self.adaptive = adaptive
        self.lift = lift
        self.rows = rows
        self.fixed_x = float(self.right_goal[0])
        self.fixed_step = self.step
        self.fixed_height = self.height
        self.issued_x = self.fixed_x-self.fixed_step
        self.issued_ik_x = self.issued_x
        self.plan_at_contact = None
        self.plant_start = None
        self.support_broken = False
        self.hold_at = None
        self.unload_ticks = 0
        self.max_unload_ticks = 0
        self.tensions = [dict(onset_s=None,above_300_N_s=None,peak_s=None,peak_N=0.) for _ in range(2)]

    def observe_strap(self,t,tension):
        for axis,force in zip(self.tensions,tension):
            if axis["onset_s"] is None and force > 50.:
                axis["onset_s"] = t
            if axis["above_300_N_s"] is None and force > 300.:
                axis["above_300_N_s"] = t
            if force > axis["peak_N"]:
                axis.update(peak_s=t,peak_N=float(force))

    def retarget(self,t,com,v,tips):
        if not self.adaptive or self.phase not in ("pull","swing","plant"):
            return
        if self.phase == "plant":
            remaining = self.enter+DESCENT_S-t
        elif self.phase == "swing":
            remaining = self.enter+SWING_S+DESCENT_S-t
        else:
            remaining = self.enter+self.arm_lead+SWING_S+DESCENT_S-t
        origin = self.cap0[1,0]
        self.right_goal[0],self.predicted_capture_x = plant_goal(origin,tips[0,0],com[0],v[0],max(0.,remaining))
        self.step = self.right_goal[0]-origin
        ceiling = np.interp(self.step,[.20,.40],[.028,.050])
        self.height = min(ceiling,self.fixed_height*self.step/self.fixed_step)

    def advance(self,d,com,v,tips,shoes,caps):
        t = float(d.time)
        old_phase = self.phase
        # Compare impact with the endpoint and setpoint actually issued before
        # impact; the base controller latches the measured cap position there.
        former_goal = float(self.right_goal[0])
        former_capture = getattr(self,"predicted_capture_x",None)
        impact = self.phase in ("pull","swing","plant") and self.clear and caps[1] >= CONTACT_N
        if not impact:
            self.retarget(t,com,v,tips)
        supported = min(tips[:,0]) <= com[0] <= max(tips[:,0]) and np.all(caps>=CONTACT_N)
        if self.adaptive and (impact or self.touch is not None) and self.hold_at is None:
            self.support_broken |= not supported
            if not self.support_broken and self.touch is not None and t-self.touch["t"] >= SUPPORT_S-1e-9:
                self.hold_at = t
        if self.adaptive and self.hold_at is not None:
            self.unload_ticks = self.unload_ticks+1 if caps[0] <= .1*self.ref.weight else 0
            self.max_unload_ticks = max(self.max_unload_ticks,self.unload_ticks)
        plan = float(self.right_goal[0])
        super().advance(d,com,v,tips,shoes,caps)
        if self.phase == "plant" and old_phase != "plant":
            self.plant_start = t
        if self.touch is not None and self.plan_at_contact is None:
            actual = float(tips[1,0])
            ideal, capture = plant_goal(self.cap0[1,0],tips[0,0],com[0],v[0],0.)
            # Positive errors place the pole short of the compared target.
            self.plan_at_contact = dict(
                t=t, fixed_x=self.fixed_x, endpoint_x=former_goal,
                spline_x=self.issued_x, ik_x=self.issued_ik_x, actual_x=actual,
                com_x=float(com[0]), com_vx=float(v[0]), capture_x=capture,
                predicted_capture_previous_tick_x=former_capture,
                capture_goal_x=ideal, planning_mm=1000*(ideal-former_goal),
                spline_remaining_mm=1000*(former_goal-self.issued_x),
                tracking_mm=1000*(self.issued_x-actual),
                endpoint_tracking_mm=1000*(former_goal-actual),
                capture_miss_mm=1000*(ideal-actual),
                lateral_error_mm=1000*float(tips[1,1]-self.cap0[1,1]),
            )
        self.rows.append(dict(t=t,phase=self.phase,plan_endpoint_x=plan,
                              last_issued_spline_x=self.issued_x,last_issued_ik_x=self.issued_ik_x,
                              actual_right_x=float(tips[1,0]),actual_left_x=float(tips[0,0]),
                              com_x=float(com[0]),com_vx=float(v[0]),torso_pitch_deg=pitch(d.xmat[self.ref.rider]),
                              caps_N=caps.tolist(),strap_axial_N=event.strap_loads(self.ref,d).tolist(),
                              actual_torque_Nm=d.actuator_force.tolist(),
                              applied_torque_to_limit=(np.abs(d.actuator_force)/self.ref.flim).tolist()))
        self.rows[-1]["capture_x"] = float(com[0]+v[0]/OMEGA)

    def rear_ready(self,capture,tips,caps):
        if self.adaptive and self.lift:
            return self.hold_at is not None and caps[0] <= .1*self.ref.weight and caps[1] >= CONTACT_N
        return super().rear_ready(capture,tips,caps)

    def allow_rear_lift(self):
        if not self.adaptive:
            return True
        return self.lift and self.hold_at is not None and self.unload_ticks > ceil(UNLOAD_S/event.TICK)

    def command(self,d,t,com,v):
        command = super().command(d,t,com,v)
        self.issued_x = float(self.cap_targets[1,0])
        self.issued_ik_x = float(self.cfg.data.geom_xpos[self.ref.tip[1],0])
        self.rows[-1].update(issued_spline_x=self.issued_x,issued_ik_x=self.issued_ik_x,
                             requested_torque_Nm=self.requested_torque.tolist(),
                             requested_torque_to_limit=self.actuator_demand.tolist())
        return command


def summarize(result,rows,ctrl):
    contact = ctrl.plan_at_contact
    events = dict(lean_s=ctrl.swing["t"] if ctrl.swing else None,
                  leg_drive_s=ctrl.swing.get("leg_drive_s") if ctrl.swing else None,
                  plant_s=ctrl.plant_start, touchdown_s=result["touchdown_s"],
                  rear_release_s=ctrl.lift_time, fall_s=result["end_s"] if result["fell"] else None)
    result = dict(result,events=events,plant=contact,hold_s=0.,rear_lift=bool(result["rear_lift"]),
                  longest_left_unloaded_after_hold_s=max(0,ctrl.max_unload_ticks-1)*event.TICK)
    if contact is None:
        return result
    # Count contiguous intervals from the first detected touchdown.
    tail = [row for row in rows if row["t"] >= contact["t"]-1e-9]
    for row in tail:
        low,high = sorted((row["actual_left_x"],row["actual_right_x"]))
        if min(row["caps_N"]) < CONTACT_N or not low <= row["com_x"] <= high:
            break
        result["hold_s"] = row["t"]-contact["t"]
    result["transfer_holds"] = result["hold_s"] >= SUPPORT_S-1e-9
    result["endpoint_miss_mm"] = float(np.hypot(contact["endpoint_tracking_mm"],contact["lateral_error_mm"]))
    result["capture_goal_miss_mm"] = float(np.hypot(contact["capture_miss_mm"],contact["lateral_error_mm"]))
    result["plant_pass"] = result["endpoint_miss_mm"] <= 30.
    result["left_tension"],result["right_tension"] = ctrl.tensions
    result["com_left_cap_interval_s"] = next((row["t"] for row in tail
        if not min(row["actual_left_x"],row["actual_right_x"]) <= row["com_x"]
        <= max(row["actual_left_x"],row["actual_right_x"])),None)
    return result


def run(ref,params,seed,*,adaptive,lift=False):
    rows = []
    ctrl = CaptureController(ref,params,True,adaptive=adaptive,lift=lift,rows=rows)
    metrics,replay = event.simulate(ref,params,seed,record=True,controller_factory=lambda *_:ctrl,
                                    tension_observer=ctrl.observe_strap)
    return summarize(metrics,rows,ctrl),rows,replay


def save_run(ref,label,case,caption):
    metrics,rows,replay = case
    event.write_json(OUT/f"{label}.json",dict(metrics=metrics,
                     actuator_names=[ref.m.actuator(i).name for i in range(ref.m.nu)],
                     actuator_limits_Nm=ref.flim.tolist(),ticks=rows))
    event.publish(ref,label,replay,caption)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("baseline","gate","rear-check"))
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    event.OUT = OUT
    ref = event.open_strapped()
    frozen = json.loads((event.HERE/"step-part7"/"validation.json").read_text())
    params = np.array([frozen["params"][k] for k in event.STRAPPED_NAMES])
    if args.stage == "baseline":
        case = run(ref,params,0,adaptive=False)
        expected = frozen["cases"][0]
        assert all(case[0][key] == value for key,value in expected.items())
        save_run(ref,"baseline-seed-0",case,
                 "The frozen Part 7 controller plants on seed 0 and falls during transfer.")
        print(case[0]["events"],case[0]["plant"],flush=True)
        return
    if args.stage == "rear-check":
        validation = json.loads((OUT/"validation.json").read_text())
        follow = [run(ref,params,c["seed"],adaptive=True,lift=True)
                  for c in validation["cases"] if c.get("transfer_holds")]
        event.write_json(OUT/"rear-check.json",dict(cases=[c[0] for c in follow]))
        if any(case[0]["events"]["rear_release_s"] is not None for case in follow):
            best = min(follow,key=lambda case:(not case[0]["rear_lift"], case[0]["fell"],
                                              case[0]["endpoint_miss_mm"]))
            save_run(ref,"rear-lift-best",best,
                     "The capture-point controller tests rear lift after sustained support and unloading.")
        historical = run(ref,params,10,adaptive=False)
        save_run(ref,"baseline-tension-seed-10",historical,
                 "The frozen controller records left strap tension before failure on seed 10.")
        print([(c[0]["seed"],c[0]["longest_left_unloaded_after_hold_s"],
                c[0]["events"]["rear_release_s"]) for c in follow],flush=True)
        return
    runs = [run(ref,params,seed,adaptive=True) for seed in event.SEEDS]
    cases = [case[0] for case in runs]
    # The promotion gate requires both accuracy and support on the same seed.
    eligible = [c for c in cases if c.get("plant_pass") and c.get("transfer_holds")]
    summary = dict(params=frozen["params"],omega=OMEGA,margin_m=MARGIN,contact_threshold_N=CONTACT_N,
                   swings=sum(bool(c["swing"]) for c in cases),
                   touchdowns=sum(c["plant"] is not None for c in cases),
                   planted_within_30_mm=sum(c.get("plant_pass",False) for c in cases),
                   capture_within_30_mm=sum(c.get("capture_goal_miss_mm",1000.)<=30. for c in cases),
                   forward_within_30_mm=sum(abs((c["plant"] or {}).get("endpoint_tracking_mm",1000.))<=30.
                                            for c in cases),
                   transfers=sum(c.get("transfer_holds",False) for c in cases),both=len(eligible),
                   falls=sum(c["fell"] for c in cases),passed=len(eligible)>=10,cases=cases)
    best = min(runs,key=lambda case:(not case[0].get("transfer_holds",False),
                                    case[0].get("endpoint_miss_mm",1000.),case[0]["fell"]))
    summary["best_seed"] = best[0]["seed"]
    event.write_json(OUT/"validation.json",summary)
    description = ("holds both caps after touchdown" if best[0].get("transfer_holds") else
                   "fails to hold both caps after the catch" if best[0]["plant"] else
                   "ends without a detected touchdown")
    save_run(ref,"validation-best",best,f"The moving capture-point target {description}.")
    print({k:v for k,v in summary.items() if k not in ("cases","params")},flush=True)


if __name__ == "__main__":
    main()
