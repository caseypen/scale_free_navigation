"""Recompute study and veto statistics from the small archived files with NumPy."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results'


def read(name):
    return json.loads((DATA / name).read_text())


def verify_files():
    expected = {Path(p).name: h for h, p in
                (s.split() for s in (ROOT / 'evidence/before.sha256').read_text().splitlines())}
    for line in (ROOT / 'evidence/exports.sha256').read_text().splitlines():
        digest, filename = line.split()
        expected[filename] = digest
    for p in DATA.iterdir():
        assert hashlib.sha256(p.read_bytes()).hexdigest() == expected[p.name.removeprefix('veto_')]


def study():
    ref = read('analysis_summary.json')
    seeds = ref['seeds']
    courses = ['gate_bend', 'gate_slalom', 'gate_split']
    cells = ['strong_short', 'strong_long', 'weak_short', 'weak_long']
    keycols = ['seed', 'block', 'course', 'cell']
    with (DATA / 'paired_outcomes.csv').open() as f:
        rows = list(csv.DictReader(f))
    indexed = {tuple(r[k] for k in keycols): r for r in rows}
    assert len(indexed) == len(rows) == 8 * 48 * 3 * 4 == ref['total_episodes'] // 6
    keys = [(str(s), str(b), c, cell) for cell in cells for s in seeds
            for b in range(48) for c in courses]
    assert set(indexed) == set(keys)
    rng = np.random.default_rng(ref['bootstrap_seed'])

    def counts(n):
        samples = rng.integers(n, size=(ref['bootstrap_draws'], n))
        return np.array([np.bincount(sample, minlength=n) for sample in samples])

    ws, wb = counts(8), counts(48)

    def estimate(values, target=None):
        x = values.mean(axis=-1)
        draws = (ws @ x * wb).sum(axis=1) / (8 * 48)
        stat = np.round(100 * np.r_[x.mean(), np.percentile(draws, [2.5, 97.5])], 2)
        if target:
            np.testing.assert_allclose(stat, [target['delta_pp'], *target['ci95_pp']])
        return stat.tolist()

    for stage, tag in [('bc', 'bc_8000'), ('ppo', 'ppo_ema_final')]:
        outcomes = {}
        for arm in 'ABC':
            col = stage + '_' + ('Bprime' if arm == 'B' else arm)
            outcomes[arm] = np.array([indexed[k][col] for k in keys]).reshape(4, 8, 48, 3)
            for i, cell in enumerate(cells):
                rates = ref['rates'][arm][tag][cell]
                for name in ('strict', 'collision', 'low_margin', 'timeout'):
                    pct = np.mean(outcomes[arm][i] == name) * 100
                    assert abs(pct - rates[name + '_pct']) <= 0.005000001
        for metric in ('strict', 'collision'):
            x = {a: (v == metric).astype(int) for a, v in outcomes.items()}
            print(stage, metric, 'held-out', {a: int(v[-1].sum()) for a, v in x.items()})
            for arm in 'AB':
                contrast = 'C_minus_A' if arm == 'A' else 'C_minus_B_prime'
                comp = ref['comparisons'][metric][tag + '|' + contrast]
                d = x['C'] - x[arm]
                for i, cell in enumerate(cells):
                    result = estimate(d[i], comp['cells'][cell])
                    if cell == 'weak_long':
                        print(contrast, result)
                estimate(d[-1] - d[:-1].mean(axis=0), comp['held_minus_seen_mean'])
                estimate(d[-1] - d[1] - d[2] + d[0], comp['did_2x2'])
                if metric == 'strict' and stage == 'ppo':
                    print('by course', (100 * d[-1].mean(axis=(0, 1))).round(2).tolist(),
                          'without slalom', estimate(d[-1][:, :, [0, 2]]))


def veto():
    rows = [json.loads(s) for s in (DATA / 'veto_episodes.jsonl').read_text().splitlines()]
    assert len(rows) == 864
    for group, record in read('veto_summary.json')['groups'].items():
        items = [r for r in rows if r['suite'] + '|' + r['group'] == group]
        assert len(items) == record['episodes']
        for k, alias in [('strict', 'strict'), ('certified_strict', 'certified_strict'),
                         ('collision', 'collisions'), ('uncertified_steps', 'uncertified_steps'),
                         ('steps', 'total_steps'), ('cert_mismatches', 'cert_mismatches'),
                         ('zero_alt_on_uncertified', 'zero_alt_on_uncertified')]:
            assert sum(r[k] for r in items) == record[alias]
    assert all(bool(r['certified_strict']) == (bool(r['strict']) and not r['uncertified_steps'])
               for r in rows)
    assert all(r['uncertified_steps'] > 0 for r in rows if r['collision'])
    print('veto', len(rows), 'episodes', sum(r['uncertified_steps'] > 0 for r in rows),
          'with uncertified actions')


if __name__ == '__main__':
    verify_files()
    study()
    veto()
    print('PASS')
