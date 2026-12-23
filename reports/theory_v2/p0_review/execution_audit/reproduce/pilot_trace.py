from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scale_free_nav.p03_main.evaluate import episode,manifest
from scale_free_nav.p03_main.core import ROOT,init
init()
with np.load(ROOT/'development/C907_0.npz') as z:
    t,off=z['steps'],z['offsets']
X=manifest(False)
with ProcessPoolExecutor(6) as p:
    for i,(r,a) in enumerate(p.map(episode,[('C',907,0,c) for c in X])):
        b=t[off[i]:off[i+1]]
        if not np.array_equal(b[:,:-1],a[:,:-1]):
            print(i,r['course'],r['layout'],r['cell'],r['outcome'],'max_abs_by_column',np.max(abs(a[:,:-1]-b[:,:-1]),axis=0))
print('checked',len(X))
