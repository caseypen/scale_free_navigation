"""Counterfactual certificate recheck on the unchanged original B4 path."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import examples.verify_option_a_safety_veto as v
from scale_free_nav.study.field_policy import verify_candidate_tier2

original=v._audit_step
counts=Counter()
lost=[]
class Sensor(v.TrackSensor):
    def observe(self,inner,scan):
        global ticks,dt
        nav=super().observe(inner,scan)
        ticks=self.packet_ticks
        dt=inner.dt
        return nav

def step(ctrl,act,nav,model,fp,mv,kwargs):
    out=original(ctrl,act,nav,model,fp,mv,kwargs)
    counts[f'age_{ticks}']+=1
    counts['steps']+=1
    tr=ctrl.last_trace
    old=tr['final_cert_ok']
    if not old:
        counts['uncert']+=1
        if verify_candidate_tier2(act,nav,model,fp,min_linear_command=mv,**kwargs)[0]:
            counts['false_negative']+=1
    if ticks is not None and ticks>2:
        kw={**kwargs,'obs_packet_age':(ticks or 0)*dt}
        ok,b,eps=verify_candidate_tier2(act,nav,model,fp,min_linear_command=mv,**kw)
        if old and not ok:
            counts['lost_cert']+=1
            zero=verify_candidate_tier2(np.zeros(2),nav,model,fp,min_linear_command=mv,**kw)[0]
            counts['lost_with_zero']+=int(zero)
            lost.append([counts['steps'],ticks,tr['final_source'],b,eps,bool(zero)])
        if not old and ok:
            counts['gained_cert']+=1
    return out

def run(job):
    counts.clear()
    lost.clear()
    v.TrackSensor=Sensor
    v._audit_step=step
    r=v._run_runn_ir_job(job)
    return (r,dict(counts),list(lost))

if __name__=='__main__':
    jobs=[]
    for i,s in enumerate(range(735000,735008)):
        for sp in v.HOLDOUTS:
            for c in ('fast_cut_in','dyna_barn','gate_sync'):
                p=tuple(v.PROFILES)[i%len(v.PROFILES)] if c=='gate_sync' else None
                jobs.append(dict(bucket='B4_delay_loss',split=sp,course=c,sensor='exact_repaired',delay=2,profile=p,seed=s,ckpt='runs/theory_v2/rl_s1/runN_v4_nochunk_delay/s1_rl_350k_ema.pt'))
    with ProcessPoolExecutor(10,initializer=v._init_worker) as pool:
        rows=list(pool.map(run,jobs))
    old=[r for r in map(json.loads,Path('runs/theory_v2/option_a_veto_eval/episodes.jsonl').read_text().splitlines()) if r['group']=='B4_delay_loss']
    print('per-episode match',len(old),sum(x==y[0] for x,y in zip(old,rows,strict=True)))
    print(sum((Counter(x[1]) for x in rows),Counter()))
    print('affected episodes',sum(bool(x[2]) for x in rows),'formerly certified strict',sum(x[0]['certified_strict'] for x in rows if x[2]))
    print('first changed steps',[(x[0]['layout_seed'],x[0]['split'],x[0]['course'],x[2][0]) for x in rows if x[2]][:4])
    print('age distribution among changed',Counter(r[1] for _,_,steps in rows for r in steps))
