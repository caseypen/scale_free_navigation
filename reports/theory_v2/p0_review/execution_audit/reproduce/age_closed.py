"""Diagnostic closed loop only. Align all consumers of tracker age without editing the frozen tree."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import examples.verify_option_a_safety_veto as v
from scale_free_nav.study.field_policy import verify_candidate_tier2

base_input=v.network_input
base_check=v._audit_step

class Sensor(v.TrackSensor):
    def observe(self,inner,scan):
        global age
        nav=super().observe(inner,scan)
        # No delayed track means the sensor returned this step's unbuffered scan.
        age=(self.packet_ticks or 0)*inner.dt
        return nav

def build(*a,**kw):
    return base_input(*a,**{**kw,'obs_packet_age':age})

class Controller(v.UnifiedScaleFreeController):
    def act(self,*a,**kw):
        self.field_kwargs['obs_packet_age']=age
        self.mppi.cfg=replace(self.mppi.cfg,obs_packet_age=age)
        return super().act(*a,**{**kw,'obs_age_star':age})

def check(ctrl,act,nav,model,fp,mv,kwargs):
    kw={**kwargs,'obs_packet_age':age}
    out=base_check(ctrl,act,nav,model,fp,mv,kw)
    if out[1]:
        assert not verify_candidate_tier2(act,nav,model,fp,min_linear_command=mv,**kw)[0]
    return out

def run(job):
    v.TrackSensor=Sensor
    v.UnifiedScaleFreeController=Controller
    v.network_input=build
    v._audit_step=check
    return v._run_runn_ir_job(job)

if __name__=='__main__':
    jobs=[]
    for i,s in enumerate(range(735000,735008)):
        for sp in v.HOLDOUTS:
            for c in ('fast_cut_in','dyna_barn','gate_sync'):
                p=tuple(v.PROFILES)[i%len(v.PROFILES)] if c=='gate_sync' else None
                jobs.append(dict(bucket='B4_delay_loss',split=sp,course=c,sensor='exact_repaired',delay=2,profile=p,seed=s,ckpt='runs/theory_v2/rl_s1/runN_v4_nochunk_delay/s1_rl_350k_ema.pt'))
    with ProcessPoolExecutor(12,initializer=v._init_worker) as pool:
        rows=list(pool.map(run,jobs))
    old=[r for r in map(json.loads,Path('runs/theory_v2/option_a_veto_eval/episodes.jsonl').read_text().splitlines()) if r['group']=='B4_delay_loss']
    print('nominal',v._summarize(old))
    print('live',v._summarize(rows))
    print('paired collision changes',Counter((o['collision'],n['collision']) for o,n in zip(old,rows,strict=True)))
    print('strict changes',Counter((o['strict'],n['strict']) for o,n in zip(old,rows,strict=True)))
