"""Read-only cross-check of manifests, trajectories, training state, outcomes and paired effects."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from scale_free_nav.p03_main.audit import audit
from scale_free_nav.p03_main.core import ROOT, SEEDS, checksum, digest
from scale_free_nav.p03_main.evaluate import manifest, model_file

def load(name):
    return json.loads((ROOT/name).read_text())

def verify():
    torch.set_num_threads(1)
    data=audit()
    assert data==load('verified_data.json')
    print('data',sum(v['kept_episodes'] for v in data.values()),sum(v['kept_frames'] for v in data.values()))
    lock=load('weight_lock.json')
    frozen=load('freeze.json')
    assert frozen['sources']['scale_free_nav/p03_main/analyze.py']==checksum(Path('scale_free_nav/p03_main/analyze.py'))
    print('sources, weights, training chains, resets, max logp delta',len(frozen['sources']),len(lock['weights']),len(lock['runs']),sum(sum(v['resets'].values()) for v in lock['runs'].values()),max(v['max_logp_diff'] for v in lock['runs'].values()))
    assert load('test_manifest.json')==manifest(True)
    rows={}
    for test in [False,True]:
        folder=ROOT/('test' if test else 'development')
        files=sorted(folder.glob('*.jsonl'))
        cases=manifest(test)
        scenes={}
        counts=Counter()
        total_steps=0
        assert len(files)==(48 if test else 150)
        for file in files:
            arm=file.name[0]
            s,it=map(int,file.stem[1:].split('_'))
            assert arm in 'ABC' and s in (SEEDS if test else SEEDS+[907])
            assert it in ((0,86) if test else (0,10) if s==907 else (0,10,20,40,60,86))
            path=model_file(arm,s,it)
            weight=checksum(path)
            assert weight==(lock if s!=907 else frozen['pilot'])['weights'][file.stem]
            if not test:
                snap=torch.load(path.parent/f'state_{it}.pt',map_location='cpu',weights_only=True)
                target=torch.load(path,map_location='cpu',weights_only=True)
                assert snap['it']==it and target['kwargs']['rep']==arm
                assert all(torch.equal(x,snap['ema'][name]) for name,x in target['state_dict'].items())
                if it:
                    assert snap['scheduler']['last_epoch']==it
                    assert set(int(v['step']) for v in snap['opt']['state'].values())=={it*32}
            with np.load(file.with_suffix('.npz')) as z:
                trace,off=z['steps'],z['offsets']
            assert len(off)==len(cases)+1 and off[0]==0 and off[-1]==len(trace)
            assert np.isfinite(trace).all() and np.array_equal(trace[:,5:7],trace[:,7:9])
            assert (np.abs(trace[:,5:7])<=1).all()
            total_steps+=len(trace)
            records=list(map(json.loads,file.read_text().splitlines()))
            for i,(case,r) in enumerate(zip(cases,records,strict=True)):
                assert (r['arm'],r['seed'],r['iteration'],r['weight'])==(arm,s,it,weight)
                assert {k:r[k] for k in case}==case and r['capability']==digest(case['cap'])
                assert scenes.setdefault(case['layout'],r['scene'])==r['scene']
                assert r['outcome'] in ('strict','low_margin','collision','timeout')
                assert r['strict']==int(r['outcome']=='strict')
                assert r['collision']==int(r['outcome']=='collision')
                assert r['swept_lo_L']<=r['swept_hi_L']
                if r['outcome'] in ('strict','low_margin'):
                    assert bool(r['strict'])==(r['swept_lo_L']>=.025)
                arr=trace[off[i]:off[i+1]]
                assert len(arr)==r['steps'] and np.min(arr[:,9])>=r['swept_lo_L']-1e-7
                assert np.allclose(np.percentile(arr[:,10],[50,95]),[r['p50_ms'],r['p95_ms']])
                counts['episodes']+=1
                counts['pilot' if s==907 else 'formal']+=1
                if test:
                    key=(arm,it,s,case['block'],case['course'],case['cell'])
                    assert key not in rows
                    rows[key]=r
        print(folder.name,counts,'steps',total_steps,'layouts',len(scenes),'unique hashes',len(set(scenes.values())))
    assert len(rows)==27648
    return rows

def effects(rows):
    rng=np.random.default_rng(2026122402)
    def freq(n):
        ids=rng.integers(0,n,(30000,n))
        return np.array([np.bincount(x,minlength=n) for x in ids])
    ws,wb=freq(8),freq(48)
    def stat(x):
        # Multinomial multiplicity weights, using a different implementation than analyze.py.
        boot=(ws@x*wb).sum(1)/384
        return np.round(np.r_[x.mean(),np.percentile(boot,[2.5,97.5])]*100,2).tolist()
    def tensor(arm,it,field):
        return np.array([[[[rows[arm,it,s,b,c,cell][field] for c in ('gate_bend','gate_slalom','gate_split')]
                           for b in range(48)] for s in SEEDS]
                           for cell in ('strong_short','strong_long','weak_short','weak_long')])
    summary=load('analysis_summary.json')
    for metric in ('strict','collision'):
        for arm in 'ABC':
            x=tensor(arm,86,metric)
            delta=x[-1]-tensor(arm,0,metric)[-1]
            print(metric,arm,'count',x[-1].sum(),'PPO-BC',stat(delta.mean(-1)),'by seed',np.round(100*delta.mean((1,2)),2).tolist())
            if arm=='C':
                continue
            d=tensor('C',86,metric)-x
            label='ppo_ema_final|C_minus_'+('B_prime' if arm=='B' else 'A')
            compare=summary['comparisons'][metric][label]
            for k,val in [('weak_long',d[-1]),('held_minus_seen_mean',d[-1]-d[:-1].mean(0)),('did_2x2',d[-1]-d[1]-d[2]+d[0])]:
                q=stat(val.mean(-1))
                ref=compare['cells'][k] if k=='weak_long' else compare[k]
                assert np.allclose(q,[ref['delta_pp'],*ref['ci95_pp']])
                print('C-'+arm,k,q)
            print('by course bend/slalom/split',np.round(d[-1].mean((0,1))*100,2).tolist(),'without slalom',stat(d[-1][:,:,[0,2]].mean(-1)))
            print('paired C-only/other-only',int((d[-1]>0).sum()),int((d[-1]<0).sum()))
    for arm in 'ABC':
        x=tensor(arm,0,'strict')[-1]
        y=tensor(arm,86,'collision')[-1]
        print(arm,'BC strict -> PPO collision',int((x*y).sum()))

if __name__=='__main__':
    effects(verify())
