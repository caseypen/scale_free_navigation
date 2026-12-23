"""Numerical unit probes, independent of the training and evaluation rollouts."""
import numpy as np
from scale_free_nav import DimensionlessDrive,PolygonFootprint,Observation,native,static_delayed_stop_distance
from scale_free_nav.study.field_policy import certify_final_candidate_tier2 as select, verify_candidate_tier2 as test
from dataclasses import replace
d=DimensionlessDrive(1.,1.,1.,2.,.2,.2)
fp=PolygonFootprint([[-.5,-.25],[.5,-.25],[.5,.25],[-.5,.25]])
z=np.zeros(2)
o=Observation(np.array([[1.,0.]]),z,np.array([2.,0.]),safety_clearance=.025)
for backend in ('reference','compiled'):
    native.configure(backend)
    eps=test(z,o,d,fp)[-1]
    near=np.array([8e-7,0.])
    nav=replace(o,points=np.array([[.5+.025+eps+2e-7,0.]]))
    print(backend,'primary',test(near,nav,d,fp),'zero',test(z,nav,d,fp))
    print('selected',select([('primary',near),('zero_brake',z)],nav,d,fp)[:4])
    print('kinematic boundary',select([('primary',np.array([-5e-7,0.])),('zero_brake',z)],o,d,fp,min_linear_command=0.)[:4])
    # With a single head-on moving point the static ablation ignores approach.
    moving=replace(o,obstacle_velocity=np.array([[-.5,0.]]))
    print('head-on full',test(z,moving,d,fp),'static',test(z,moving,d,fp,backup_model='static'))
print('queue negative',static_delayed_stop_distance(d,.5,1.,queue_cmd=-1.))
print('forward excursion prior reversal',.5**2/2.)
