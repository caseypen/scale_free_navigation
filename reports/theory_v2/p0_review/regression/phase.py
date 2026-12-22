"""Reconstruct the unclipped placement draws for the 72 RunN blind-crossing tests."""
from pathlib import Path
from collections import Counter
import json
import numpy as np
from scale_free_nav.capabilities import sample_capability
from scale_free_nav.envs.irsim_courses import make_course

archive = Path('runs/theory_v2/rl_s1_sota_runN350ema/irsim_final.jsonl')
data = [r for r in map(json.loads, archive.read_text().splitlines())
        if r['group']=='V2_S1_S2' and r['bucket']=='blind_rand_occ']
flags = []
for r in data:
    rng = np.random.default_rng(r['seed'])
    sample_capability(rng,r['split'])
    saved = rng.bit_generator.state
    rng.choice([-1,1])
    hw = rng.uniform(.42,.50)
    vx = rng.uniform(.60,.95)
    approach = rng.uniform(.85,3.15)
    gap = rng.uniform(.32,.42)
    radius = rng.uniform(.14,.22)
    vy = rng.uniform(.75,1.25)
    phase = rng.uniform(.68,1.32)
    t_nom = max(.35,approach/max(vx,.25))
    raw = t_nom*vy*phase
    lo,hi = hw+radius+.22,2.38-radius
    rng.bit_generator.state = saved
    # Unit factors suffice to check the generator before physical rescaling.
    layout = make_course(r['course'],rng,1.,1.)
    obs = layout.obstacles[-1]
    assert np.isclose(abs(obs["state"][1]-2.5),np.clip(raw,lo,hi))
    flags.append('upper' if raw>hi else 'lower' if raw<lo else 'interior')
print(len(flags),Counter(flags),len({r['seed'] for r in data}),'seeds')
