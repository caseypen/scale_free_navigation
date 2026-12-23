"""Independent reroll of three held-out courses per model plus pilot."""
import json
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np
from scale_free_nav.p03_main.evaluate import episode,manifest,model_file
from scale_free_nav.p03_main.core import SEEDS,ROOT,init
def check(pair):
    a,s,it=pair
    test=s!=907
    path=ROOT/('test' if test else 'development')/f'{a}{s}_{it}.jsonl'
    rows=list(map(json.loads,path.read_text().splitlines()))
    cases=manifest(test)
    with np.load(path.with_suffix('.npz')) as npz:
        tr,offsets=npz['steps'],npz['offsets']
    result=Counter()
    details=[]
    for i,c in enumerate(cases):
        if test and (c['block']!=SEEDS.index(s)*6 or c['cell']!='weak_long'):continue
        row,arr=episode((a,s,it,c))
        truth=rows[i]
        ref=tr[offsets[i]:offsets[i+1]]
        result['n']+=1
        result['same_outcome']+=int(row['outcome']==truth['outcome'])
        result['same_scene']+=int(row['scene']==truth['scene'])
        result['same_exact_trajectory']+=int(np.array_equal(ref[:,:-1],arr[:,:-1]))
        result['same_fields']+=int(all(row[k]==truth[k] for k in row if k not in ('p50_ms','p95_ms')))
        result['same_steps']+=int(row['steps']==truth['steps'])
        result['same_first_action']+=int(np.allclose(ref[0,5:7],arr[0,5:7],atol=1e-5))
        result['strict']+=row['strict']
        if truth['outcome']!=row['outcome']:
            details.append([i,truth['outcome'],row['outcome']])
    return pair,result,details
if __name__=='__main__':
    init()
    with ProcessPoolExecutor(12) as pool:
        for ss in (SEEDS,[907]):
            jobs=[(a,s,it) for s in ss for a in 'ABC' for it in (0,86 if s!=907 else 10)]
            results=list(pool.map(check,jobs))
            print(ss,sum((x[1] for x in results), Counter()),flush=True)
            for i,r,d in results:
                if d or i[1]==907:print(i,r,d[:7],flush=True)
