"""Gate trailing-pole pickup and descent on measured geometry."""
from PIL import Image, ImageDraw, ImageFont

import numpy as np

import step_event as event
import step_multistep as walk
from step_frozen_plant import load_inputs

OUT = event.HERE/"step-part10"
LABEL = "step-part10-clearance"
# Tighten only geometry thresholds. Candidate zero uses the requested minima.
THRESHOLDS = ((0.,.080,.050),(.008,.080,.050),(0.,.095,.050),(.008,.095,.050),
              (0.,.080,.060),(.008,.080,.060),(0.,.095,.060),(.008,.095,.060))


class ClearanceStep(walk.MultiStep):
    def __init__(self,ref,params,repaired,p):
        super().__init__(ref,params,repaired,p)
        self.peaked_z = None
        self.events = []
        self.samples = []

    def pickup_allowed(self,com,stance_tip):
        return com[0]-stance_tip[0] > self.p["com_ahead_m"]

    def hand_ready(self,t):
        return self.arm_pull_N >= .70*self.p["hand_pull"]

    def rear_effort(self):
        # Keep the trailing leg participating in double support until pickup.
        return 1. if self.phase=="ms_load" else super().rear_effort()

    def descent_allowed(self,age,swing_tip,stance_tip,clearance):
        return (swing_tip[0]-stance_tip[0] >= self.p["ahead_m"]
                and clearance >= self.p["clearance_m"])

    def contact_allowed(self,swing_frac):
        return self.phase == "ms_plant"

    def targets(self,t,com,v):
        result = super().targets(t,com,v)
        if self.stance is None:
            return result
        st,sw = self.stance,1-self.stance
        if self.phase == "ms_load":
            # Both caps remain fixed. Keep both in the requested load split
            # while the rider rolls forward far enough for pickup.
            left,right = self.catch_anchor[:,0]
            span = right-left
            share = float(np.clip((com[0]-left)/span,.20,.80)) if abs(span)>.02 else .50
            self.load_share = share
            return (share,*result[1:])
        if self.phase == "ms_swing":
            z = float(self.cap_targets[sw,2])
            self.peaked_z = z if self.peaked_z is None else max(z,self.peaked_z)
            # The arc can rise, but its descending half waits for the
            # measured cap to cross ahead with enough ground clearance.
            self.cap_targets[sw,2] = self.peaked_z
        return result

    def advance(self,d,com,v,tips,shoes,caps):
        old_phase,old_stance = self.phase,self.stance
        steps = len(self.steps)
        super().advance(d,com,v,tips,shoes,caps)
        if self.stance is None:
            return
        st = self.stance if old_stance is None else old_stance
        sw = 1-st
        clear = float(tips[sw,2]-self.floor_z-self.ref.r)
        row = dict(t=float(d.time),phase=self.phase,stance=int(st),com_x=float(com[0]),vx=float(v[0]),
                   stance_x=float(tips[st,0]),cap_x=float(tips[sw,0]),clearance_mm=clear*1000,
                   stance_N=float(caps[st]),swing_N=float(caps[sw]),
                   strap_N=event.strap_loads(self.ref,d).tolist(),
                   prior_touches=steps)
        self.samples.append(row)
        kind = None
        if self.phase != old_phase:
            if self.phase == "ms_pickup":
                kind = "lift"
            elif self.phase == "ms_swing":
                kind = "swing"
                self.peaked_z = None
            elif self.phase == "ms_plant":
                kind = "descent"
        if steps and len(self.steps)>steps:
            kind = "touchdown"
        if kind:
            self.events.append(dict(row,kind=kind,step=steps+1,
                                    com_ahead_mm=1000*(row["com_x"]-row["stance_x"]),
                                    cap_ahead_mm=1000*(row["cap_x"]-row["stance_x"]),
                                    capture_error_mm=1000*self.steps[-1][3] if kind=="touchdown" else None))


def run(ref,frozen,seed,thresholds,record=False):
    delay,ahead,clearance = thresholds
    options = dict(min_step=.25,max_step=.35,com_ahead_m=delay,ahead_m=ahead,clearance_m=clearance)
    controllers = []
    def make(*args):
        controller = ClearanceStep(*args)
        controllers.append(controller)
        return controller
    result,replay = walk.run(ref,frozen,seed,options,record=record,controller=make)
    ctrl = controllers[0]
    step2 = {row["kind"]:row for row in ctrl.events if row["step"]==2}
    td,ds = step2.get("touchdown"),step2.get("descent")
    passed = bool(ds and td and ds["clearance_mm"]>=50. and td["cap_ahead_mm"]>=50.
                  and .35 <= td["vx"] <= .45 and abs(td["capture_error_mm"])<=20.
                  and result["peak_strap_N"]<50.)
    waiting = [row for row in ctrl.samples if row["prior_touches"]==1 and row["phase"]=="ms_load"]
    swing = [row for row in ctrl.samples if row["prior_touches"]==1 and row["phase"]=="ms_swing"]
    result.update(events=ctrl.events,step2_gate=passed,
                  max_wait_com_ahead_mm=max((1000*(r["com_x"]-r["stance_x"]) for r in waiting),default=None),
                  max_swing_cap_ahead_mm=max((1000*(r["cap_x"]-r["stance_x"]) for r in swing),default=None))
    return result,ctrl.samples,replay


def stats(runs):
    cases = [r[0] for r in runs]
    totals = {kind:sum(any(e["kind"]==kind and e["step"]==2 for e in r["events"]) for r in cases)
              for kind in ("lift","swing","descent","touchdown")}
    return dict(totals,n=len(cases),passed=sum(r["step2_gate"] for r in cases),
                falls=sum(r["fell"] for r in cases),
                step_counts=[r["n_steps"] for r in cases])


def rank(run):
    r = run[0]
    return (r["step2_gate"],r["n_steps"],len(r["events"]),
            r["max_swing_cap_ahead_mm"] if r["max_swing_cap_ahead_mm"] is not None else -1000.,
            r["max_wait_com_ahead_mm"] if r["max_wait_com_ahead_mm"] is not None else -1000.)


def plot(path,samples,events,seed):
    """Render the time traces on shared horizontal axes."""
    im = Image.new("RGB",(1080,880),"white")
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=16)
    big = ImageFont.load_default(size=24)
    draw.text((56,24),f"Trailing-pole clearance gate, seed {seed}",fill="#111827",font=big)
    colors = ("#004e89","#c25700","#199460","#a1164d","#6850a0")
    traces = [("CoM x","com_x"),("Stance tip x","stance_x"),("Trailing cap x","cap_x")]
    t0,t1 = samples[0]["t"],max(samples[-1]["t"],samples[0]["t"]+.012)
    left,right = 94,1040

    def x(t):
        return left+(t-t0)/(t1-t0)*(right-left)

    def chart(top,bottom,series,units,reference=None):
        values = [val for _,vals,_ in series for val in vals]
        if reference is not None:
            values.append(reference)
        lo,hi = min(values),max(values)
        pad = max(.04*(hi-lo),.001)
        lo,hi = lo-pad,hi+pad
        def y(value):
            return bottom-(value-lo)/(hi-lo)*(bottom-top)
        for val in np.linspace(lo,hi,5):
            yv = y(val)
            draw.line((left,yv,right,yv),fill="#dae0e8")
            tick = f"{val:.2f}" if units=="m" else f"{val:.0f}"
            draw.text((12,yv-10),f"{tick} {units}",fill="#374151",font=font)
        for event_row in events:
            if event_row["kind"] not in ("lift","descent","touchdown"):
                continue
            xv = x(event_row["t"])
            draw.line((xv,top,xv,bottom),fill="#7a5266",width=2)
            if top==112:
                draw.text((xv+4,top+2),event_row["kind"],fill="#7a5266",font=font)
        if reference is not None:
            draw.line((left,y(reference),right,y(reference)),fill="#7a5266",width=2)
        for label,vals,color in series:
            points = [(x(row["t"]),y(val)) for row,val in zip(samples,vals)]
            if len(points)>=2:
                draw.line(points,fill=color,width=3)
        for i,(label,_,color) in enumerate(series):
            draw.text((left+i*200,top-26),label,fill=color,font=font)
    chart(112,358,[(label,[r[key] for r in samples],c) for (label,key),c in zip(traces,colors)],"m")
    chart(419,575,[("Trailing cap clearance",[r["clearance_mm"] for r in samples],colors[2])],
          "mm",reference=50.)
    chart(633,809,[(f"{side} strap tension",[max(0.,r["strap_N"][j]) for r in samples],colors[j+3])
                   for j,side in enumerate(("Left","Right"))],"N",reference=50.)
    for t in np.linspace(t0,t1,7):
        draw.text((x(t)-15,818),f"{t:.2f}",fill="#374151",font=font)
    draw.text((left,848),"Simulation time (s)",fill="#111827",font=font)
    if not any(e["kind"]=="descent" for e in events):
        draw.text((680,24),"Descent did not trigger",fill="#7a5266",font=font)
    im.save(path)


def publish(ref,frozen,thresholds,runs,label):
    best = max(runs,key=rank)
    result,samples,replay = run(ref,frozen,best[0]["seed"],thresholds,record=True)
    assert result==best[0]
    if any(e["kind"]=="descent" for e in result["events"]):
        outcome = f'commands descent and records {result["n_steps"]} forward catches'
    elif any(e["kind"]=="lift" for e in result["events"]):
        outcome = "starts pickup but never clears the descent gate"
    else:
        outcome = "keeps both poles down while waiting for the body to pass the stance tip"
    event.publish(ref,label,replay,f"The clearance controller {outcome}.")
    if label==LABEL and samples:
        plot(OUT/f"{LABEL}.png",samples,result["events"],result["seed"])
    return result["seed"]


def main():
    OUT.mkdir(exist_ok=True)
    event.OUT = OUT
    ref,frozen = load_inputs()
    entries = []
    tested = []
    for index,thresholds in enumerate(THRESHOLDS,1):
        runs = [run(ref,frozen,seed,thresholds) for seed in range(4)]
        counts = stats(runs)
        tested.append(runs)
        entries.append(dict(thresholds_m=dict(zip(("com_ahead","cap_ahead","cap_clearance"),thresholds)),
                            counts=counts,cases=[r for r,_,_ in runs]))
        print(index,counts,flush=True)
        if counts["passed"]>=3 or (index==1 and counts["descent"]==0):
            break
    chosen = max(range(len(entries)),key=lambda i:(entries[i]["counts"]["passed"],
                 entries[i]["counts"]["touchdown"],entries[i]["counts"]["descent"],
                 entries[i]["counts"]["lift"],max(map(rank,tested[i]))))
    thresholds,runs = THRESHOLDS[chosen],tested[chosen]
    blocked = len(entries)==1 and entries[0]["counts"]["descent"]==0
    validation = None
    if not blocked:
        validation = [run(ref,frozen,seed,thresholds) for seed in event.SEEDS]
        print("validation",stats(validation),flush=True)
    event.write_json(OUT/"panel.json",dict(grid=entries,chosen=chosen+1,stopped_all_blocked=blocked,
                     gate_4_passed=entries[chosen]["counts"]["passed"]>=3,
                     validation=dict(counts=stats(validation),cases=[r for r,_,_ in validation]) if validation else None))
    for i,(candidate,rr) in enumerate(zip(THRESHOLDS,tested),1):
        publish(ref,frozen,candidate,rr,f"clearance-candidate-{i:02d}")
    best_seed = publish(ref,frozen,thresholds,validation or runs,LABEL)
    event.write_json(OUT/"clearance-traces.json",dict(best_seed=best_seed,
                     four_starts=[dict(seed=r["seed"],ticks=rows) for r,rows,_ in runs],
                     validation=[dict(seed=r["seed"],ticks=rows) for r,rows,_ in validation] if validation else None))


if __name__=="__main__":
    main()
