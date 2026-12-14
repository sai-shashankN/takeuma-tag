"""Signed strap audit and staged search for the post-catch transfer."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from time import monotonic

import mink

import mujoco
import numpy as np

import step_event as event
import step_load_handoff as handoff
from step_frozen_plant import load_inputs
from step_hand_lift import simulate

OUT = event.HERE/"step-part13"


class SignedAudit(handoff.LoadHandoff):
    def __init__(self,ref,params,repaired,p):
        super().__init__(ref,params,repaired,p)
        self.tension = [dict(N=0.,t=None,phase=None) for _ in range(2)]
        self.compression = [dict(N=0.,t=None,phase=None) for _ in range(2)]
        self.transfer_ticks = []

    def observe_substep(self,d,dt):
        super().observe_substep(d,dt)
        t = float(d.time-dt)
        for i,force in enumerate(event.strap_loads(self.ref,d)):
            if force>self.tension[i]["N"]:
                self.tension[i] = dict(N=float(force),t=t,phase=self.phase)
            if -force>self.compression[i]["N"]:
                self.compression[i] = dict(N=float(-force),t=t,phase=self.phase)

    def command(self,d,t,com,v):
        ctrl = super().command(d,t,com,v)
        if self.stance is None:
            return ctrl
        f,st = self.ref,self.stance
        sw = 1-st
        tips = d.geom_xpos[f.tip]
        plate,caps,_ = f.rig.loads()
        midpoint = float(np.mean(tips[:,0]))
        drives = [i for i,n in enumerate(self.act_names) if any(s in n for s in ("hip","knee","ankle"))]
        applied = np.clip(f.kp*(ctrl-d.qpos[f.rig.qadr])+self.m.actuator_biasprm[:,2]*d.qvel[f.act_dof],
                          -f.flim,f.flim)
        self.transfer_ticks.append(dict(t=float(t),step=len(self.steps)+1,phase=self.phase,stance=st,
            front_x=float(tips[st,0]),rear_x=float(tips[sw,0]),midpoint_x=midpoint,
            com_x=float(com[0]),com_vx=float(v[0]),com_from_midpoint_mm=1000*float(com[0]-midpoint),
            com_from_front_mm=1000*float(com[0]-tips[st,0]),plate_N=plate.tolist(),
            caps_N=caps.tolist(),strap_signed_N=event.strap_loads(f,d).tolist(),
            leg_requested_Nm=self.requested_torque[drives].tolist(),leg_applied_Nm=applied[drives].tolist()))
        self.leg_names = [self.act_names[i] for i in drives]
        return ctrl


def recreate_previous_candidates():
    history = json.loads((handoff.OUT/"search.json").read_text())
    names = tuple(handoff.BOUNDS)
    low,high = np.array([handoff.BOUNDS[k] for k in names]).T
    span = high-low
    centre = (np.array([handoff.START[k] for k in names])-low)/span
    rng = np.random.default_rng(handoff.SEED)
    ranked = []
    for r in history:
        if r["eligible"]:
            raise RuntimeError("previous search has elites and reconstruction must include the update")
        sample = np.clip(centre+rng.normal(size=(16,len(centre)))*r.get("sigma",.06),0.,1.)
        for slot in range(1,16):
            seed0 = r["trials"][slot*len(handoff.NORMAL)]
            assert seed0["seed"]==0
            ranked.append((seed0["peak_strap_N"],r["round"],slot,
                           dict(zip(names,(low+sample[slot]*span).tolist())),seed0["violations"]))
    return history,sorted(ranked,key=lambda x:x[:3])[:2]


def verify_sign(ref):
    d = mujoco.MjData(ref.m)
    d.qpos[:] = ref.q0
    mujoco.mj_forward(ref.m,d)
    actual = d.efc_J.reshape(d.nefc,ref.m.nv)
    errors = []
    for side,rows in enumerate(event.strap_rows(ref,d)):
        foot = ref.foot[side]
        pole = ref.pole[side]
        pos = d.xpos[foot]
        expected = event.point_jac(ref.m,d,pole,pos)-event.point_jac(ref.m,d,foot,pos)
        errors.append(float(np.max(np.abs(expected-actual[rows[:3]]))))
    assert max(errors)<1e-5
    return errors


def audit(ref,frozen):
    errors = verify_sign(ref)
    history,ranked = recreate_previous_candidates()
    labels = [("nominal",handoff.START,None),*((f"round-{i:02d}-candidate-{j:02d}",p,(peak,violations))
                                                for peak,i,j,p,violations in ranked)]
    rows = []
    for label,params,previous in labels:
        result,_,ctrl = simulate(ref,frozen,0,params,SignedAudit)
        signed = max(item["N"] for item in ctrl.tension)
        assert abs(result["peak_strap_N"]-signed)<1e-8
        if previous:
            assert abs(signed-previous[0])<1e-8 and previous[1]==["strap_over_60_N"]
        rows.append(dict(label=label,params=params,tension=ctrl.tension,compression=ctrl.compression,
                         leg_names=ctrl.leg_names,ticks=ctrl.transfer_ticks))
        detail = " | ".join(f'{s} T {t["N"]:.1f} N ({t["phase"]}), C {c["N"]:.1f} N ({c["phase"]})'
                            for s,t,c in zip(("left","right"),ctrl.tension,ctrl.compression))
        print(f"{label}: {detail}",flush=True)
    former = [trial for r in history for trial in r["trials"]]
    proved = sum(t["peak_strap_N"]>60. and "strap_over_60_N" in t["violations"] for t in former)
    assert proved==len(former)==384
    event.write_json(OUT/"strap-audit.json",dict(rows=rows,jacobian_max_abs_errors=errors,
                     coordinate_convention="Positive is downward force on the foot along the pad normal, hence tension.",
                     filtered=proved,verdict="signed_tension"))


TRAIN = (101,102,103,104)
START = dict(knee_deg=32.,hip_gain=1.,ramp_s=.18,hold_s=.025,pitch_deg=4.)
BOUNDS = dict(knee_deg=(25.,40.),hip_gain=(.40,1.70),ramp_s=(.10,.32),hold_s=(0.,.07),pitch_deg=(0.,8.))
MIDPOINT_S = .200
UNLOAD_S = .250


class Transfer(SignedAudit):
    def __init__(self,ref,params,repaired,p):
        super().__init__(ref,params,repaired,p)
        self.transfers = []
        self.front_task = None
        self.knee_target = None
        self.leg_dofs = [np.array([ref.m.joint(f"{side}_{joint}").dofadr[0]
                                  for joint in ("hip_pitch","knee","ankle_pitch")])
                         for side in ("left","right")]
        self.leg_qpos = [np.array([ref.m.joint(f"{side}_{joint}").qposadr[0]
                                  for joint in ("hip_pitch","knee","ankle_pitch")])
                         for side in ("left","right")]

    def init_catch(self,d,com,tips):
        super().init_catch(d,com,tips)
        st = self.stance
        dofs,indices = self.leg_dofs[st],self.leg_qpos[st]
        self.catch_q = d.qpos.copy()
        self.catch_pitch = self.measured_pole_angle(st)
        self.catch_midpoint = float(np.mean(tips[:,0]))
        weights = np.zeros(self.m.nv)
        weights[dofs] = [3.,11.,1.5]
        self.front_task = mink.PostureTask(self.m,weights,lm_damping=1e-5)
        self.knee_target = -np.deg2rad(self.p["knee_deg"])
        self.finish_q = self.catch_q.copy()
        self.finish_q[indices[0]] += .22*self.p["hip_gain"]
        self.finish_q[indices[1]] = self.knee_target
        # Relative pitch through the ankle keeps the measured pad under the foot.
        self.finish_q[indices[2]] -= np.sum(self.finish_q[indices[:2]]-self.catch_q[indices[:2]])
        joints = self.m.actuator_trnid[:,0]
        self.finish_q[self.ref.rig.qadr] = np.clip(self.finish_q[self.ref.rig.qadr],
                                                   self.m.jnt_range[joints,0],self.m.jnt_range[joints,1])
        self.transfers.append(dict(catch_s=float(d.time),midpoint_s=None,unload_s=None,transfer_s=None,
                                   min_rear_plate_N=None,max_midpoint_mm=None,
                                   knee_deg_at_transfer=None,knee_ahead_mm_at_transfer=None))

    def advance(self,d,com,v,tips,shoes,caps):
        super().advance(d,com,v,tips,shoes,caps)
        if self.stance is None or self.phase not in ("ms_load","ms_pickup"):
            return
        st,sw = self.stance,1-self.stance
        tr = self.transfers[-1]
        t = float(d.time)
        elapsed = t-tr["catch_s"]
        midpoint = float(np.mean(tips[:,0]))
        delta = 1000*float(com[0]-midpoint)
        rear = float(shoes[sw])
        if elapsed<=MIDPOINT_S+1e-9:
            tr["max_midpoint_mm"] = delta if tr["max_midpoint_mm"] is None else max(delta,tr["max_midpoint_mm"])
            if delta>=0. and tr["midpoint_s"] is None:
                tr["midpoint_s"] = t
        if elapsed<=UNLOAD_S+1e-9:
            tr["min_rear_plate_N"] = rear if tr["min_rear_plate_N"] is None else min(rear,tr["min_rear_plate_N"])
            if rear<10. and caps[st]>=120. and tr["unload_s"] is None:
                tr["unload_s"] = t
            if (tr["midpoint_s"] is not None and rear<10. and caps[st]>=120.
                    and delta>=0. and tr["transfer_s"] is None):
                tr["transfer_s"] = t
                knee = self.m.body(f'{("left","right")[st]}_shin').id
                tr["knee_deg_at_transfer"] = -float(np.degrees(d.qpos[self.leg_qpos[st][1]]))
                tr["knee_ahead_mm_at_transfer"] = 1000*float(d.xpos[knee,0]-d.geom_xpos[self.ref.peg[st],0])

    def pickup_allowed(self,com,stance_tip):
        if self.phase=="ms_load":
            tr = self.transfers[-1]
            if tr["transfer_s"] is None or self.current["t"]-tr["transfer_s"] < self.p["hold_s"]-1e-9:
                return False
        return super().pickup_allowed(com,stance_tip)

    def transfer_blend(self,t):
        return event.c2_move(np.clip((t-self.catch_time)/self.p["ramp_s"],0.,1.))

    def targets(self,t,com,v):
        share,body,angles,target = super().targets(t,com,v)
        if self.phase!="ms_load" or self.reseating:
            return share,body,angles,target
        st = self.stance
        blend = self.transfer_blend(t)
        front = self.catch_anchor[st]
        # Drive the body through the midpoint toward the new support while
        # maintaining both cap contacts through the posture transition.
        target_x = front[0]+.028*self.p["hip_gain"]
        target[0] = (1.-blend)*self.catch_com[0]+blend*target_x
        target[1] = (1.-blend)*self.catch_com[1]+blend*(front[1]+.012*np.sign(-front[1]))
        target[2] = self.catch_com[2]-.052*blend
        bias = (1.-blend)*self.catch_q+blend*self.finish_q
        self.front_task.set_target(bias)
        theta0 = float(np.arctan2(self.pole0_axis[st][0],self.pole0_axis[st][2]))
        angles[st] = (1.-blend)*self.catch_pitch+blend*(np.deg2rad(self.p["pitch_deg"])-theta0)
        front_share = .55+.43*blend
        self.load_share = front_share if st else 1.-front_share
        return self.load_share,body,angles,target

    def rear_effort(self):
        if self.phase=="ms_load" and not self.reseating:
            return 1.-self.transfer_blend(float(self.ref.rig.d.time))
        return super().rear_effort()

    def command(self,d,t,com,v):
        self.posture_tasks = (self.front_task,) if self.phase=="ms_load" and not self.reseating else ()
        command = super().command(d,t,com,v)
        if self.stance is not None:
            st = self.stance
            self.transfer_ticks[-1].update(
                knee_deg=-float(np.degrees(d.qpos[self.leg_qpos[st][1]])),
                knee_target_deg=self.p["knee_deg"],front_share_cmd=float(self.load_share if st else 1.-self.load_share))
        return command


def measure(ref,frozen,seed,candidate,record=False):
    params = dict(handoff.START,**candidate)
    result,replay,ctrl = simulate(ref,frozen,seed,params,Transfer,record)
    tr = ctrl.transfers[0] if ctrl.transfers else {}
    peak = max(s["N"] for s in ctrl.tension)
    assert abs(result["peak_strap_N"]-peak)<1e-8
    result.update(transfers=ctrl.transfers,
                  transfer_pass=tr.get("transfer_s") is not None,
                  midpoint_pass=tr.get("midpoint_s") is not None,
                  unload_pass=tr.get("unload_s") is not None,
                  lift_pass=bool(ctrl.handoffs),
                  second_catch=result["n_steps"]>=2,
                  handoffs=ctrl.handoffs,aborts=ctrl.aborts,
                  tension=ctrl.tension,compression=ctrl.compression,
                  tension_penalty=max(0.,peak-50.)**2)
    return result,replay,ctrl


def ordering(cases):
    # First count actual transfers, then handoffs, then next catches.
    # Within a stage, retain millimetre/newton shaping and a soft tension cost.
    lead = (sum(r["transfer_pass"] for r in cases),sum(r["lift_pass"] for r in cases),
            sum(r["second_catch"] for r in cases))
    secondary = 0.
    for r in cases:
        tr = r["transfers"][0] if r["transfers"] else {}
        unload = tr.get("min_rear_plate_N")
        ahead = tr.get("max_midpoint_mm")
        secondary += (-.20*(unload if unload is not None else 300.)
                      +.10*min(ahead if ahead is not None else -200.,0.)
                      -.00015*r["tension_penalty"]
                      -.50*r["fell"])
    return (*lead,secondary)


def counts(cases):
    return dict(n=len(cases),**{key:sum(r[key] for r in cases) for key in
                ("midpoint_pass","unload_pass","transfer_pass","lift_pass","second_catch","fell")},
                peak_tension_N=max(r["peak_strap_N"] for r in cases))


def init_worker():
    global REF,FROZEN
    REF,FROZEN = load_inputs()


def trial(params):
    return [measure(REF,FROZEN,seed,params)[0] for seed in TRAIN]


def publish(ref,frozen,params,cases,name):
    chosen = max(cases,key=lambda r:ordering([r]))
    result,replay,ctrl = measure(ref,frozen,chosen["seed"],params,True)
    assert result==chosen
    event.OUT = OUT
    if chosen["second_catch"]:
        text = "unloads the trailing plate and catches a second step"
    elif chosen["transfer_pass"]:
        text = "transfers weight onto the front pole before the next catch fails"
    else:
        text = "tries the knee-led weight transfer but misses the unload gate"
    event.publish(ref,name,replay,f"The front-pole controller {text}.")
    return dict(seed=chosen["seed"],leg_names=getattr(ctrl,"leg_names",[]),ticks=ctrl.transfer_ticks)


def search(ref,frozen):
    start = monotonic()
    rng = np.random.default_rng(813)
    names = tuple(BOUNDS)
    lo,hi = np.array(list(BOUNDS.values())).T
    span = hi-lo
    centre = (np.array(list(START.values()))-lo)/span
    sigma = np.full(len(names),.24)
    base = [measure(ref,frozen,seed,START)[0] for seed in TRAIN]
    best = ordering(base),START,base
    trace = publish(ref,frozen,START,base,"transfer-initial")
    event.write_json(OUT/"initial.json",dict(cases=base,trace=trace))
    history = []
    stale = 0
    reason = "90 minute limit"
    with ProcessPoolExecutor(max_workers=12,mp_context=get_context("spawn"),initializer=init_worker) as pool:
        while monotonic()-start<5400.:
            samples = np.clip(centre+rng.normal(size=(24,len(names)))*sigma,0.,1.)
            samples[0] = (np.array([best[1][name] for name in names])-lo)/span
            params = [dict(zip(names,(lo+s*span).tolist())) for s in samples]
            cases = list(pool.map(trial,params))
            scores = [ordering(r) for r in cases]
            elite = sorted(range(len(scores)),key=lambda j:scores[j],reverse=True)[:5]
            j = elite[0]
            ranked = scores[j]
            if ranked[:3]>best[0][:3] or ranked[3]>best[0][3]+.10:
                stale = 0
            else:
                stale += 1
            if ranked > best[0]:
                best = ranked,params[j],cases[j]
            centre = .25*centre+.75*samples[elite].mean(axis=0)
            sigma = .35*sigma+.65*np.maximum(.028,samples[elite].std(axis=0))
            index = len(history)+1
            trace = publish(ref,frozen,best[1],best[2],f"round-{index:02d}-best")
            history.append(dict(round=index,params=best[1],score=best[0],
                                counts=counts(best[2]),best_seed=trace["seed"],cases=best[2]))
            event.write_json(OUT/"search.json",history)
            print("round",index,tuple(round(x,2) for x in best[0]),counts(best[2]),flush=True)
            if stale>=8 or (stale>=5 and max(sigma)<.065):
                reason = "converged"
                break
    gate = [measure(ref,frozen,seed,best[1])[0] for seed in event.SEEDS]
    totals = counts(gate)
    trace = publish(ref,frozen,best[1],gate,"transfer-best")
    event.write_json(OUT/"transfer-traces.json",dict(leg_names=trace["leg_names"],best=trace))
    event.write_json(OUT/"panel.json",dict(rounds=len(history),reason=reason,params=best[1],train_seeds=TRAIN,
                     gate=totals,cases=gate,best_seed=trace["seed"],
                     timing_gate=totals["transfer_pass"]>=10 and totals["lift_pass"]>=8,
                     tension_benchmark_met=totals["peak_tension_N"]<50.))
    print("gate",totals,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("audit","search"))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.stage=="audit":
        audit(*load_inputs())
    else:
        search(*load_inputs())
