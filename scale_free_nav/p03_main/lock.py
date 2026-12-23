"""Validate all repetitions before admitting a test run."""
import argparse
import json
from collections import Counter
from pathlib import Path
from .core import ROOT, ARMS, SEEDS, HERE, held, checksum, digest, save_json
from .train import CHECKS, PILOT
from .evaluate import manifest, model_file, check_pairing


def source_manifest():
    paths=[]
    for p in ('scale_free_nav','examples','simulators'):
        paths.extend(q for q in Path(p).rglob('*') if q.suffix in ('.py','.cpp','.yaml','.json','.sh')
                     and '__pycache__' not in q.parts)
    return {str(p):checksum(p) for p in sorted(paths)}


def read(path):
    return json.loads(path.read_text())


def validate(seeds,end):
    rows={}
    weights={}
    for s in seeds:
        initial={}
        indices=set()
        for arm in ARMS:
            path=model_file(arm,s,0).parent
            bc=read(path/'bc.json')
            assert bc['seed']==s and bc['arm']==arm
            assert bc['data']==checksum(ROOT/'verified_data.json')
            indices.add(tuple(bc['indices']))
            initial[arm]=bc['initial_weights']
            iters=[read(path/f'iter_{i}.json') for i in range(1,end+1)]
            assert all(x['it']==j and x['max_logp_diff']<.002 for j,x in enumerate(iters,1))
            exposure=Counter()
            completed=Counter()
            ndone=0
            visited=set()
            for i in range(end+1):
                for x in read(path/f'resets_{i}.json'):
                    for name in ('cap','true'):
                        drive=x[name]
                        assert not held(drive['braking'],drive['linear_lag'])
                    k=x['worker'],x['episode']
                    assert k not in visited
                    visited.add(k)
                    exposure[x['course']]+=1
                if i>0:
                    ndone+=iters[i-1]['episodes']
                    for k,v in iters[i-1]['outcomes'].items():
                        completed[k]+=sum(v)
            assert sum(exposure.values())==ndone+16==sum(completed.values())+16
            key=path.name
            rows[key]={'resets':dict(exposure),'completed':dict(completed),'seed':s,'indices':bc['indices'],
                       'initial':bc['initial_weights'],'params':bc['params'],'bc_s':bc['elapsed'],
                       'ppo_s':sum(x['elapsed_s'] for x in iters),'max_logp_diff':max(x['max_logp_diff'] for x in iters),
                       'timeouts':sum(x['terminal_bootstraps'] for x in iters)}
            for i in CHECKS:
                if i<=end:
                    f=model_file(arm,s,i)
                    weights[f'{key}_{i}']=checksum(f)
                    assert (path/f'state_{i}.pt').stat().st_size>0
                    if i==0:
                        assert weights[f'{key}_{i}']==bc['weights']
        assert initial['B']==initial['C'] and len(indices)==1
    return {'runs':rows,'weights':weights}


def freeze():
    p=read(ROOT/'pilot_10.json')
    end=86 if p['continue'] else 10
    summary=read(ROOT/f'pilot_{end}.json')
    assert summary['cases_sha256']==digest(manifest(False))
    records=[]
    for arm in ARMS:
        for i in CHECKS:
            if i<=end:
                records.extend(json.loads(line) for line in (ROOT/'development'/f'{arm}{PILOT}_{i}.jsonl').read_text().splitlines())
    check_pairing(records,3*len([i for i in CHECKS if i<=end])*len(manifest(False)))
    pilot=validate([PILOT],end)
    cases=manifest(True)
    assert len(cases)==576
    assert not {x['layout'] for x in cases}&{x['layout'] for x in manifest(False)}
    lock={'sources':source_manifest(),'cases_sha256':digest(cases),
          'config':checksum(HERE/'design.json'),'verified_data':checksum(ROOT/'verified_data.json'),
          'pilot':pilot,'pilot_until':end}
    if (ROOT/'freeze.json').exists():
        assert read(ROOT/'freeze.json')==lock
    else:
        save_json(ROOT/'test_manifest.json',cases)
        save_json(ROOT/'freeze.json',lock)
    print('frozen',checksum(ROOT/'freeze.json'),end,flush=True)


def lock_models():
    lock=read(ROOT/'freeze.json')
    assert lock['sources']==source_manifest()
    assert lock['verified_data']==checksum(ROOT/'verified_data.json')
    assert lock['cases_sha256']==digest(read(ROOT/'test_manifest.json'))
    data=validate(SEEDS,86)
    assert len(data['weights'])==144
    data['freeze']=checksum(ROOT/'freeze.json')
    save_json(ROOT/'weight_lock.json',data)
    print('models locked',checksum(ROOT/'weight_lock.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['protocol','weights'])
    if p.parse_args().stage=='protocol':
        freeze()
    else:
        lock_models()
