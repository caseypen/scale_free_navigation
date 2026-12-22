"""Constructed certificate probe, with a prescribed action and no trained policy."""
import numpy as np
from scale_free_nav import (
    DimensionlessDrive, Observation, PolygonFootprint, backup_clearance_single,
    lipschitz_constants, native, viability_field,
)
from scale_free_nav.study.field_policy import accepts_certified
from scale_free_nav.study.vor_network import UnifiedScaleFreeController

drive = DimensionlessDrive(
    turn=1.0, acceleration=1.5, braking=1.5, angular_acceleration=3.0,
    linear_lag=0.2, angular_lag=0.1,
)
body = PolygonFootprint([(-0.5,-0.25),(0.5,-0.25),(0.5,0.25),(-0.5,0.25)])
nav = Observation(
    points=[[2.8,0]], velocity=[0.25,0], goal=[4,0],
    obstacle_velocity=[[-1.35,0]], safety_clearance=0.025,
)
action = np.array([0.08,0.0])

class ConstantProposal:
    vor_head = None

    def propose_chunk(self, *args, **kwargs):
        return np.tile(action,(8,1)), None


def probe(backend, mode):
    native.configure(backend)
    cfg = dict(steps_per_phase=12, terminal_hold=0.5,
               min_linear_command=0.0, backup_model=mode)
    field = viability_field(drive,body,nav,**cfg)
    raw = dict(backup_raw=field.backup_clearance, backup_zero_raw=field.backup_zero_clearance)
    decision = accepts_certified(field.channels,action,nav,drive,body,**raw,**cfg)
    lv,_,lt = lipschitz_constants(drive,body,max_obs_speed=1.35,terminal_hold=0.5)
    threshold = lv*0.08 + 0.5*lt*max(0.8,drive.stop_time(np.ones(2),0.01),0.5)/12
    print(backend,mode,'decision',decision,'threshold',threshold)
    for u in [np.zeros(2),action]:
        b,dt,ts = backup_clearance_single(drive,body,nav,u,**cfg)
        print('command',u,'B',b,'tier2 threshold',0.5*lt*dt,'end',1.3+ts)
    # Independent passive-braking calculation. No lateral motion or angular rate.
    # Both portions are in the exponential regime. Integrating the response gives
    # x(t) = H*u + tau*(v0 - v(t)) for t >= H.
    h, tau = 0.8, drive.linear_lag
    vh = action[0] + (nav.velocity[0] - action[0])*np.exp(-h/tau)
    end = h + tau*np.log(vh/0.01) + 0.5
    x = h*action[0] + tau*(nav.velocity[0] - vh*np.exp(-(end-h)/tau))
    x_obs = nav.points[0,0] + nav.obstacle_velocity[0,0]*end
    print("analytic terminal point in body frame", x_obs-x,
          "margin", x_obs-x-0.5-0.025)
    assert 0 < x_obs-x < 0.5
    c = UnifiedScaleFreeController(
        ConstantProposal(),gate_mode='tier1_tier2',field_kwargs={'backup_model':mode},
        use_s15_projection=True,s15_verify_mode='full',use_occlusion_guard=True,
    )
    u,planned = c.act(dict(field=field.channels,aux=None,**raw),drive,body,nav,
                      aspect=0.5,min_linear_command=0.,prev_u=np.zeros(2),dt_star=0.15)
    print('first action',u,'S1.5 attempts',c.s15_attempts,'S2 used',planned)

if __name__ == '__main__':
    for backend in ('reference','compiled'):
        for mode in ('full','projected_cbf'):
            probe(backend,mode)
