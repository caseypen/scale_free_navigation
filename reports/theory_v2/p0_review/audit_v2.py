"""Read the original Theory v2 episode logs from the project root.
Pair keys include traffic profile, split and training seed where applicable.
Exploratory scene-seed bootstrap conditional on the archived learned policies.
"""
import numpy as np
from collections import Counter
import csv,json
import argparse
from pathlib import Path
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", type=Path, default=Path("outputs/theory_v2/p0_review"))
out = parser.parse_args().output_dir
out.mkdir(parents=True, exist_ok=True)
root=Path('runs/theory_v2')
def rows(name):
    return list(map(json.loads,(root/(name+'.jsonl')).read_text().splitlines()))
def index(data, condition, label):
    d={}
    for r in data:
        if condition(r) and label(r):
            key=tuple(r.get(k) for k in ('seed','sim','suite','bucket','course','split','profile','model_seed','robot_key','robot','scenario','sensor'))
            assert key not in d,key
            d[key]=r
    return d
records=[]
def diff(title,data,condition,group,first,second,metric='swept_strict'):
    get=lambda name:index(data,condition,lambda r:r[group]==name)
    a,b=get(first),get(second)
    assert a and a.keys()==b.keys(),(title,len(a),len(b),list(a.keys()^b.keys())[:2])
    keys=sorted(a)
    assert all(a[k].get('scene_hash')==b[k].get('scene_hash') for k in keys)
    def val(r):
        if metric=='arrival': return int(r['outcome']=='success')
        if metric=='collision_flag': return int(r['outcome']=='collision')
        return float(r[metric])
    x,y=np.array([[val(a[k]),val(b[k])] for k in keys]).T
    _,i=np.unique([k[0] for k in keys],return_inverse=True)
    sizes=np.bincount(i)
    n=len(sizes)
    sums=np.bincount(i,weights=x-y)
    rng=np.random.default_rng(20261222)
    w=rng.multinomial(n,np.ones(n)/n,size=30000)
    ci=np.percentile(100*(w@sums)/(w@sizes),[2.5,97.5])
    rec=dict(test=title,endpoint=metric,first=first,second=second,rows_each=len(x),clusters=n,
             hashed_pairs=sum('scene_hash' in a[k] for k in keys),first_pct=round(x.mean()*100,3),second_pct=round(y.mean()*100,3),
             delta_pp=round((x-y).mean()*100,3),lower=round(ci[0],3),upper=round(ci[1],3),
             first_higher=int((x>y).sum()),second_higher=int((x<y).sum()))
    records.append(rec)
    print(title,metric, len(x),n,'|',rec['first_pct'],rec['second_pct'],'|',rec['delta_pp'],rec['lower'],rec['upper'])
anyrow=lambda r:True
a=rows('stage_a/episodes')
sel=[r for r in a if r['part']=='A2' and r['gate_mode']=='tier1_tier2' and r['grid_size']==11]
print("A2 11 tier1+tier2",len(sel),{k:sum(r[k] for r in sel) for k in ('tier1_steps','tier2_steps','s1_steps','s1_fa_coll_steps','s1_fa_breach_steps')},Counter(r["outcome"] for r in sel))
print("P2 microbench",json.loads((root/'p2_ablation/microbench.json').read_text())['scale_audit'])
r=rows('phase3/eval_episodes')
print('Phase3', len(r),len(set((z['sim'],z['suite'],z['seed'],z['course'],z['split'],z['profile']) for z in r)))
for dual in [False,True]:
    for first,second in [('R11_D3','R-V1'),('R15','R11_D3'),('D4_11','R11_D3')]:
        diff('Phase3 '+('dual' if dual else 'pure')+' '+first+'-'+second,r,lambda z:z['dual_system']==dual,'model_name',first,second,'arrival')
    for suite in sorted({z['suite'] for z in r}):
        diff('Phase3 '+('dual' if dual else 'pure')+' '+suite,r,lambda z:z['dual_system']==dual and z['suite']==suite,'model_name','R11_D3','R-V1','arrival')
for name,x,y in [('s15_ablation','P1_hocbf_full','P0_base'),('p2_ablation','C1_s15_proj','C0_s15_zero')]:
    r=rows(name+'/episodes')
    for m in ['arrival','swept_strict','s2_rate','collision_flag']:
        diff(name+' mixed',r,anyrow,'group_id',x,y,m)
    for bucket in ['irsim','magrobot','turns_visible','turns_tracked','narrow_cutin']:
        diff(name+' '+bucket,r,lambda z:bucket in (z['bucket'],z['sim']),'group_id',x,y)
r=rows('p4_fleet/episodes')
for robot in ['limo','scout']:
    for x,y in [('S2_P4_64x2','S2_base_64x2'),('VFG_P1_P2_P4','VFG_base')]:
        diff('P4 '+robot+' '+x,r,lambda z:z['robot_key']==robot,'group',x,y,'strict_arrival')
r=rows('step4_occlusion/episodes')
for y in ['Base_no_occ','Naive_slow_cap']:
    diff('Step4 vs '+y,r,lambda z:z['bucket'] in ('blind_rand_occ','turns_visible'),'group_id','Step4_occ_28',y)
r=rows('p3_unified/audit_episodes')
for name,condition in [('mixed',anyrow),('IR only',lambda z:z['sim']=='irsim'),('Mag only',lambda z:z['sim']=='magrobot'),('turns visible',lambda z:z['bucket']=='turns_visible')]:
    diff('P3 runtime '+name,r,condition,'group_id','V1_frozen_v2stack','V1_legacy')
    for s in (31,47,83):
        diff('P3 retrain s'+str(s)+' '+name,r,condition,'group_id','V2_p3_full_s'+str(s),'V1_frozen_v2stack')
v='rl_s1_sota_runN350ema/'
for stream,regions,by,metric in [('irsim_final',['turns_visible','B4_delay_loss','blind_rand_occ'],'bucket','strict'),('fleet_final',['limo','scout'],'robot','strict'),('zhou_final',['stress'],'suite','success')]:
    r=rows(v+stream)
    for region in regions:
        diff('RunN full vs S1+1.5 '+region,r,lambda z:z[by]==region,'group','V2_S1_S2','V2_S1_S15',metric)
b4=[]
for name in ['dyn_ablation_scalar_min','dyn_ablation_lex']:
    for z in rows(name+'/episodes'):
        if z['controller']=='field_gate' and z['bucket']=='B4_delay_loss':
            z['method']=name+' '+z['group_id']
            b4.append(z)
            z['static_contact']=int(z['impact']=='static' and z['outcome']=='collision')
            z['moving_contact']=int(z['impact']=='moving' and z['outcome']=='collision')
for metric in ('arrival','static_contact','moving_contact'):
    diff('B4 recovery change',b4,anyrow,'method','dyn_ablation_lex D3_conf_a10','dyn_ablation_scalar_min D3_conf_a10',metric)
diff('B4 tube vs constant',b4,anyrow,'method','dyn_ablation_lex D3_conf_a10','dyn_ablation_lex D2_const15','arrival')
with (out/'contrasts.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,lineterminator='\n',fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
# Sensitivity of the two paired contrasts to the same scenario seeds.
interactions=[]
def interaction(name,data,groups,keys,endpoint):
    d={}
    for z in data:
        g=groups(z)
        if g is None: continue
        k=tuple(z[c] for c in keys)
        if k not in d:d[k]={}
        assert g not in d[k]
        d[k][g]=int(endpoint(z))
    assert all(set(z)==set(range(4)) for z in d.values())
    seed=sorted({k[0] for k in d})
    a=np.array([[sum((z[0]-z[1]-z[2]+z[3]) for k,z in d.items() if k[0]==s),sum(k[0]==s for k in d)] for s in seed])
    vals=np.random.default_rng(20261222).multinomial(len(a),np.ones(len(a))/len(a),size=30000)@a
    pct=100*a[:,0].sum()/a[:,1].sum()
    lo,hi=np.percentile(100*vals[:,0]/vals[:,1],[2.5,97.5])
    interactions.append(dict(contrast=name,paired_keys=len(d),clusters=len(seed),delta_pp=pct,lower=lo,upper=hi))
    print(name,'matched keys',len(d),'seed clusters',len(a),'pp',pct,'CI',np.percentile(100*vals[:,0]/vals[:,1],[2.5,97.5]))
interaction('P2 (projected minus zero) tracked minus visible',rows('p2_ablation/episodes'),
 lambda z:{('C1_s15_proj','turns_tracked'):0,('C0_s15_zero','turns_tracked'):1,('C1_s15_proj','turns_visible'):2,('C0_s15_zero','turns_visible'):3}.get((z['group_id'],z['bucket'])),('seed','course','split'),lambda z:z['swept_strict'])
interaction('Phase3 (11 minus V1) pure minus dual',rows('phase3/eval_episodes'),
 lambda z:{('R11_D3',False):0,('R-V1',False):1,('R11_D3',True):2,('R-V1',True):3}.get((z['model_name'],z['dual_system'])),('seed','sim','course','suite','profile','split','model_seed'),lambda z:z['outcome']=='success')

with (out/'interactions.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,lineterminator='\n',fieldnames=list(interactions[0]))
    writer.writeheader()
    writer.writerows(interactions)
# Inventory keeps non-matched case studies separate.
print('RunN file inventory')
for path in sorted((root/v).glob('*_final.jsonl')):
    data=list(map(json.loads,path.read_text().splitlines()))
    print(path.name,len(data),Counter((z['group'], z.get('suite') or z.get('robot') or z.get('bucket')) for z in data))
jack=rows(v+'jackal_final')
for suite in ('barn','dynabarn'):
    def jack_keys(g):
        subset=[z for z in jack if z['suite']==suite and z['group']==g]
        by_key={(z['world'],z['seed']):int(z['strict']) for z in subset}
        assert len(by_key)==len(subset)
        return by_key
    a,b=jack_keys('V2_S1_S2'),jack_keys('V2_S1_S15')
    assert a.keys()==b.keys()
    print(suite,len(a),'full vs no MPPI strict counts',sum(a.values()),sum(b.values()),'full failures by world',Counter(k[0] for k in a if not a[k]))
# Sensitivity of IR-SIM P2 to the choice of a swept lower-bound cutoff.
p2=rows('p2_ablation/episodes')
def paired_turns(bucket,gid):
    subset=[z for z in p2 if z['bucket']==bucket and z['group_id']==gid]
    kv={(z['seed'],z['split'],z['course']):z for z in subset}
    assert len(kv)==len(subset)==72
    assert all((z['outcome']=='success' and z['swept_lo_L']>=0.025)==z['swept_strict'] for z in subset)
    return kv
packs=[paired_turns(b,g) for b in ['turns_tracked','turns_visible'] for g in ['C1_s15_proj','C0_s15_zero']]
assert all(p.keys()==packs[0].keys() for p in packs)
keys=sorted(packs[0])
seed_ids=sorted(set(k[0] for k in keys))
for p in packs:
    label=next(iter(p.values()))
    print(label['bucket'],label['group_id'],Counter((z['outcome'],z['impact'],z['swept_strict']) for z in p.values()))
w=np.random.default_rng(20261222).multinomial(len(seed_ids),np.ones(len(seed_ids))/len(seed_ids),size=30000)
checks=[]
for cut in [None,0.,.01,.015,.02,.025,.03,.035,.04,.05,.075]:
    def passed(z): return int(z['outcome']=='success' and (cut is None or z['swept_lo_L']>=cut))
    by_seed=np.array([[sum(passed(p[k]) for k in keys if k[0]==s) for p in packs]+[sum(k[0]==s for k in keys)] for s in seed_ids])
    vals=w@by_seed
    lo,hi=np.percentile(100*(vals[:,0]-vals[:,1]-vals[:,2]+vals[:,3])/vals[:,4],[2.5,97.5])
    a,b,c,d,n=map(int,by_seed.sum(axis=0))
    checks.append(dict(cutoff_L='arrival only' if cut is None else cut,n_per_group=n,tracked_projected=a,tracked_passive=b,visible_projected=c,visible_passive=d,tracked_pp=100*(a-b)/n,visible_pp=100*(c-d)/n,interaction_pp=100*(a-b-c+d)/n,lower=lo,upper=hi))
with (out/'p2_thresholds.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,lineterminator='\n',fieldnames=list(checks[0]))
    writer.writeheader()
    writer.writerows(checks)
