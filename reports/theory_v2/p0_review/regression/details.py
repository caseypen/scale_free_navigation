"""Independent checks of the archived input shapes and several theory claims."""
from pathlib import Path
import json
import hashlib
import numpy as np
from scale_free_nav.scale_free_mppi import _solve_rc_propess_weights, ScaleFreeMPPIConfig
from scale_free_nav.representation import _conformal_radius
from examples.study_theory_v2_p3_unified import v2_field_kwargs

root=Path('runs/theory_v2')
run=root/'rl_s1_sota_runN350ema'
ckpt=Path(json.loads((run/'summary.json').read_text())['ckpt'])
print("checkpoint",ckpt.name,hashlib.sha256(ckpt.read_bytes()).hexdigest())
test={r['seed'] for r in map(json.loads,(run/'irsim_final.jsonl').read_text().splitlines())}
for f in [root/'p3_unified/dataset_v2.npz', *sorted((root/'final_v2/domains').glob('*.npz'))]:
    with np.load(f) as d:
        print(f.name,{a:d[a].shape for a in d.files})
        if f.name.startswith(('d2_', 'd3_', 'dataset_')):
            print('IR-SIM test seed intersection', len(test.intersection(d['seed'])))
# Eq 4.3 and the implementation of time and space caps.
kw=v2_field_kwargs(0.,0.15,conformal=True)
kw.pop('backup_model')
r=_conformal_radius(np.array([1.]),**kw)[0]
kw.pop('dyn_conformal_t_cap')
kw.pop('dyn_conformal_cap')
print('Eq 4.3 radius at t=1',_conformal_radius(np.array([1.]),**kw)[0],'implemented',r)
# Eq 5.2 counterexample. All quantities are dimensionless. A point approaches a
# forward-moving robot head-on. The brake command and max deceleration coincide
# until the speed falls to b*tau. Over this interval the displacement is exact.
v,vc,b,tau,dt,h0,reserve,substep=1.,1.,2.,0.1,0.05,0.5,0.025,0.01
dstop=v*v/(2*b)+b*tau*tau/2
lt=1+vc+np.hypot(0.5,0.25)
phi=dstop+dt*(1+vc)+0.5*lt*substep
t=(v-b*tau)/b
closure=(v+vc)*t-0.5*b*t*t
print('Eq 5.2, dstop, phi, h0, t, closure, physical gap',dstop,phi,h0,t,closure,h0+reserve)
assert phi<h0 and closure>h0+reserve
# Theorem 5.1. A strictly feasible target ESS with an unconstrained root.
cfg=ScaleFreeMPPIConfig()
for a in [1.,1000.]:
    w,lam=_solve_rc_propess_weights(a*np.arange(10.),cfg.ess_ratio,cfg.lambda_min,cfg.lambda_max)
    print('cost factor',a,'temperature',lam,'ESS',1/np.sum(w*w),'weight of first',w[0])
