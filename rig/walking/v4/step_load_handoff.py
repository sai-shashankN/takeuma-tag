"""Search a measured load handoff with an axial, tension-limited retraction."""
import csv
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from time import monotonic

import numpy as np

import step_event as event
from step_frozen_plant import load_inputs
from step_hand_lift import ForceTrace, simulate

OUT = event.HERE/"step-part12"
NORMAL = tuple(range(4))
HOLD_S = .060
ABORT_N = 45.
FILTER_N = 60.
SEED = 712
START = dict(plate_N=20., front_N=120., com_m=.030, speed_mps=.45,
             retract_m=.0075, retract_rate_mps=.085, shoulder_share=.85,
             step_m=.30, height_scale=1.)
BOUNDS = dict(plate_N=(10.,20.),front_N=(120.,180.),com_m=(.018,.030),speed_mps=(.36,.45),
              retract_m=(.005,.010),retract_rate_mps=(.045,.120),shoulder_share=(.65,1.),
              step_m=(.20,.40),height_scale=(.75,1.35))


class LoadHandoff(ForceTrace):
    def __init__(self,ref,params,repaired,p):
        super().__init__(ref,params,repaired,p)
        # A candidate specifies a single nominal step length. Retain the
        # inherited capture-point prediction as the touchdown error target.
        self.p["min_step"] = self.p["max_step"] = self.p["step_m"]
        self.p["lift_m"] *= self.p["height_scale"]
        self.p["arc_gain"] *= self.p["height_scale"]
        self.p["arc_clear"] *= self.p["height_scale"]
        self.since = None
        self.max_hold = 0.
        self.handoff_ticks = []
        self.handoffs = []
        self.aborts = []
        self.early_lift = False
        self.high_before_unload = False
        self.plate_unloaded = False
        self.abort_pending = None
        self.reseating = False
        self.retract_tip = None
        self.retract_axis = None
        self.current = None
        self.tick_count = 0
        self.wrist_saturated_ticks = 0
        self.wrist_pitch_idx = [ref.m.actuator(f"{side}_wrist_pitch").id for side in ("left","right")]

    def init_catch(self,d,com,tips):
        super().init_catch(d,com,tips)
        self.since = None
        self.plate_unloaded = False
        self.reseating = False
        self.retract_tip = None

    def observe_substep(self,d,dt):
        if self.stance is None:
            return
        st,sw = self.stance,1-self.stance
        f = self.ref
        shoes,caps,_ = f.rig.loads()
        z = float(d.geom_xpos[f.tip[sw],2]-self.floor_z-f.r)
        if z>.020 and not self.plate_unloaded and shoes[sw]>=20.:
            self.high_before_unload = True
        self.plate_unloaded |= shoes[sw]<20.
        if self.phase in ("ms_pickup","ms_swing","ms_plant"):
            tension = float(event.strap_loads(f,d)[sw])
            if tension>ABORT_N and self.abort_pending is None:
                self.abort_pending = (float(d.time-dt),tension)

    def advance(self,d,com,v,tips,shoes,caps):
        t = float(d.time)
        st = self.stance
        if st is not None:
            sw = 1-st
            tension = float(event.strap_loads(self.ref,d)[sw])
            if self.phase in ("ms_pickup","ms_swing","ms_plant") and (
                    tension>ABORT_N or self.abort_pending is not None):
                when,peak = self.abort_pending or (t,tension)
                self.aborts.append(dict(t=t,threshold_cross_s=when,strap_N=peak,step=len(self.steps)+1))
                self.abort_pending = None
                self.reseating = True
                self.phase,self.ms_enter = "ms_load",t
                self.catch_anchor[sw,:2] = tips[sw,:2]
                self.cfg.update(d.qpos)
                self.previous_v = None
                self.acc[:] = 0.
                self.since = None
                self.support_ticks = self.ready_ticks = 0
                self.prev_clear = None
            clearance = float(tips[sw,2]-self.floor_z-self.ref.r)
            if self.reseating and caps[sw]>=20. and clearance<=0.:
                self.reseating = False
            p = self.p
            com_error = float(com[0]-tips[st,0])
            valid = (shoes[sw]<p["plate_N"] and caps[st]>=p["front_N"]
                     and abs(com_error)<=p["com_m"] and abs(v[0])<=p["speed_mps"])
            if self.phase=="ms_load":
                if valid and not self.reseating:
                    self.since = t if self.since is None else self.since
                    self.max_hold = max(self.max_hold,t-self.since)
                else:
                    self.since = None
            row = dict(t=t,step=len(self.steps)+1,phase=self.phase,plate_N=float(shoes[sw]),
                       front_cap_N=float(caps[st]),rear_cap_N=float(caps[sw]),strap_N=tension,
                       com_error_mm=1000*com_error,vx_mps=float(v[0]),clearance_mm=1000*clearance,
                       conditions_met=bool(valid),held_ms=1000*(t-self.since) if self.since is not None else 0.)
            self.current = row
            self.handoff_ticks.append(row)
        before = self.phase
        super().advance(d,com,v,tips,shoes,caps)
        if before=="ms_load" and self.phase=="ms_pickup":
            trigger = dict(self.current,latency_ms=1000*(t-self.steps[0][0]))
            self.handoffs.append(trigger)
            self.early_lift |= trigger["plate_N"]>=20.
            self.retract_tip = tips[1-self.stance].copy()
            self.retract_axis = d.xmat[self.ref.pole[1-self.stance]].reshape(3,3)[:,2].copy()
            self.retract_start = t
            self.retract_pitch = self.measured_pole_angle(1-self.stance)

    def pickup_support_ready(self):
        return True

    def pickup_allowed(self,com,stance_tip):
        row = self.current
        if row is None or not row["conditions_met"] or self.reseating:
            return False
        if self.phase=="ms_load":
            # Use elapsed sampled time, rather than counting the first tick
            # as a full interval.
            return self.since is not None and row["held_ms"]>=1000*HOLD_S-1e-7
        return True

    def hand_ready(self,t):
        if self.retract_tip is None:
            return False
        tip = self.ref.rig.d.geom_xpos[self.ref.tip[1-self.stance]]
        travel = float((tip-self.retract_tip)@self.retract_axis)
        return travel>=.80*self.p["retract_m"]

    def targets(self,t,com,v):
        share,body,angles,com_target = super().targets(t,com,v)
        if self.phase == "ms_pickup" and self.retract_tip is not None:
            sw = 1-self.stance
            depth = min(self.p["retract_m"],(t-self.retract_start)*self.p["retract_rate_mps"])
            self.cap_targets[sw] = self.retract_tip+depth*self.retract_axis
            angles[sw] = self.retract_pitch
        return share,body,angles,com_target

    def scale_tracking_gains(self,kp,kv):
        if self.phase=="ms_pickup":
            wrist = self.wrist_pitch_idx[1-self.stance]
            kp[wrist] *= .30
            kv[wrist] *= .30

    def hand_pull(self,d,t):
        if self.stance is None:
            return super().hand_pull(d,t)
        self.arm_pull_N = 0.
        if self.phase!="ms_pickup" or self.retract_axis is None:
            return np.zeros(self.m.nu)
        side = ("left","right")[1-self.stance]
        jac = event.point_jac(self.m,d,self.m.body(f"{side}_hand").id,d.site(f"{side}_palm").xpos)
        shoulder_share = self.p["shoulder_share"]
        weights = np.array([shoulder_share if n.startswith(side+"_shoulder")
                            else 1.-shoulder_share if n==side+"_elbow" else 0. for n in self.act_names])
        self.arm_pull_N = 18.
        return weights*(self.retract_axis@jac[:,self.ref.act_dof])*self.arm_pull_N

    def command(self,d,t,com,v):
        result = super().command(d,t,com,v)
        self.tick_count += 1
        self.wrist_saturated_ticks += bool(np.any(self.actuator_demand[self.wrist_pitch_idx]>1.))
        return result


def evaluate(ref,frozen,seed,params,record=False):
    result,replay,ctrl = simulate(ref,frozen,seed,params,LoadHandoff,record)
    wrist_rate = ctrl.wrist_saturated_ticks/max(1,ctrl.tick_count)
    violations = []
    if result["peak_strap_N"]>FILTER_N:
        violations.append("strap_over_60_N")
    if ctrl.early_lift:
        violations.append("lift_before_plate_under_20_N")
    if ctrl.high_before_unload:
        violations.append("cap_over_20_mm_before_unload")
    touchdown = [r for r in ctrl.events if r["kind"]=="touchdown"]
    capture = [abs(step[3]) for step in ctrl.steps if step[3] is not None]
    gate = bool(not violations and len(capture)>=2 and max(capture)<=.020
                and result["peak_strap_N"]<50. and wrist_rate<.05 and not result["fell"])
    result.update(violations=violations,search_survival_s=0. if violations else result["end_s"],
                  handoffs=ctrl.handoffs,aborts=ctrl.aborts,max_hold_ms=1000*ctrl.max_hold,
                  wrist_saturation_fraction=wrist_rate,touchdowns=touchdown,passed=gate)
    return result,replay,ctrl


def init_worker():
    global REF,FROZEN
    REF,FROZEN = load_inputs()


def trial(params):
    return [evaluate(REF,FROZEN,seed,params)[0] for seed in NORMAL]


def candidate_score(cases):
    if any(r["violations"] for r in cases):
        return None
    return (sum(r["passed"] for r in cases),sum(r["n_steps"] for r in cases),
            sum(r["search_survival_s"] for r in cases),sum(r["max_hold_ms"] for r in cases))


def counts(cases):
    return dict(n=len(cases),passes=sum(r["passed"] for r in cases),
                falls=sum(r["fell"] for r in cases),steps=[r["n_steps"] for r in cases],
                triggered=sum(bool(r["handoffs"]) for r in cases),
                hard_filtered=sum(bool(r["violations"]) for r in cases))


def publish(ref,frozen,params,cases,directory):
    # If no candidate is eligible, replay the frozen nominal candidate rather
    # than labeling a high-tension trial the search winner.
    best = max(cases,key=lambda r:(not r["violations"],r["passed"],r["n_steps"],r["max_hold_ms"]))
    result,replay,ctrl = evaluate(ref,frozen,best["seed"],params,True)
    assert result==best
    directory.mkdir(parents=True,exist_ok=True)
    event.OUT = directory
    if best["handoffs"]:
        outcome = "starts an axial retraction after the load handoff"
    else:
        outcome = "waits for a sustained load handoff without lifting the trailing pole"
    event.publish(ref,"hand-lift-best",replay,f"The load-gated controller {outcome}.")
    event.write_json(directory/"lift-timing.json",dict(cases=cases,replay_seed=best["seed"],
                   handoff_ticks=ctrl.handoff_ticks))
    return best["seed"]


def write_table(history,validation):
    fields = ("panel","seed","trigger_ms","held_ms","plate_N","front_cap_N","rear_cap_N","strap_N",
              "max_hold_ms","peak_strap_N","wrist_saturation_pct","n_steps","passed","violations")
    with (OUT/"lift-timing.csv").open("w",newline="") as handle:
        out = csv.DictWriter(handle,fieldnames=fields,extrasaction="ignore")
        out.writeheader()
        for name,cases in [(f"round-{h['round']:02d}",h["cases"]) for h in history]+[("gate",validation)]:
            for r in cases:
                triggers = r["handoffs"] or [{}]
                for lift in triggers:
                    out.writerow(dict(r,**lift,panel=name,trigger_ms=lift.get("latency_ms"),
                                      wrist_saturation_pct=100*r["wrist_saturation_fraction"]))


def main():
    started = monotonic()
    OUT.mkdir(exist_ok=True)
    ref,frozen = load_inputs()
    nominal = [evaluate(ref,frozen,seed,START)[0] for seed in NORMAL]
    selected_params,selected_cases = START,nominal
    best = candidate_score(nominal)
    names = tuple(BOUNDS)
    low,high = np.array([BOUNDS[n] for n in names]).T
    span = high-low
    centre = (np.array([START[n] for n in names])-low)/span
    sigma = np.full(len(names),.06)
    rng = np.random.default_rng(SEED)
    history = []
    with ProcessPoolExecutor(max_workers=8,mp_context=get_context("spawn"),initializer=init_worker) as pool:
        for i in range(6):
            if monotonic()-started>=5400.:
                break
            samples = np.clip(centre+rng.normal(size=(16,len(centre)))*sigma,0.,1.)
            samples[0] = (np.array([selected_params[n] for n in names])-low)/span
            candidates = [dict(zip(names,(low+row*span).tolist())) for row in samples]
            all_cases = list(pool.map(trial,candidates))
            scores = [candidate_score(cases) for cases in all_cases]
            valid = sorted((j for j,s in enumerate(scores) if s is not None),key=lambda j:scores[j],reverse=True)
            if valid:
                j = valid[0]
                if best is None or scores[j]>best:
                    best,selected_params,selected_cases = scores[j],candidates[j],all_cases[j]
                elite = samples[valid[:4]]
                centre = .25*centre+.75*elite.mean(axis=0)
                sigma = .30*sigma+.70*np.maximum(.015,elite.std(axis=0))
            # A fully rejected population has no admissible elite.
            replay_seed = publish(ref,frozen,selected_params,selected_cases,OUT/f"round-{i+1:02d}")
            rejected = [dict(seed=r["seed"],violations=r["violations"],peak_strap_N=r["peak_strap_N"],
                             max_hold_ms=r["max_hold_ms"],handoffs=r["handoffs"]) for cases in all_cases for r in cases]
            history.append(dict(round=i+1,eligible=len(valid),counts=counts(selected_cases),
                                best_is_nominal_diagnostic=best is None,params=selected_params,
                                replay_seed=replay_seed,cases=selected_cases,trials=rejected))
            event.write_json(OUT/"search.json",history)
            print("round",i+1,len(valid),"eligible",counts(selected_cases),flush=True)
            if best is not None and all(r["passed"] for r in selected_cases):
                break
    validation = [evaluate(ref,frozen,seed,selected_params)[0] for seed in event.SEEDS]
    replay_seed = publish(ref,frozen,selected_params,validation,OUT)
    write_table(history,validation)
    event.write_json(OUT/"panel.json",dict(initial_sigma=.06,rounds=len(history),seed=SEED,
                     params=selected_params,best_is_nominal_diagnostic=best is None,
                     validation=counts(validation),cases=validation,replay_seed=replay_seed))
    print("gate",counts(validation),flush=True)


if __name__=="__main__":
    main()
