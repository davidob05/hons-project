import json, sys, numpy as np
from pathlib import Path
R = Path('docs/tuning_results')
DESIGNS = {
    'design A (mix, own)': ('own', 'mix:lq'),
    'mix + floor': ('floor', 'mix:lq'),
    'and': ('own', 'and:lq'),
    'and50': ('own_and50', 'and:lq'),
    'and + floor': ('floor', 'and:lq'),
    'and50 + floor': ('floor_and50', 'and:lq'),
}
LEVELS = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
MEAS = ['rr', 'ap', 'ndcg', 'rbp']
data = {}
for name, (tag, sig) in DESIGNS.items():
    rows = [json.loads(l) for l in open(R / f'gate_sweep_combo_joint_{tag}_topics_official.jsonl')]
    data[name] = [r for r in rows if r['signal'] == sig]
topics = sorted({t for rs in data.values() for r in rs for t in r['topics']})
def arr(rows, m, i):
    return np.array([[r['topics'].get(t, {}).get(m, [0.0, 0])[i] for t in topics] for r in rows])
mats = {n: {m: (arr(rs, m, 0), arr(rs, m, 1)) for m in MEAS + ['abstention']} for n, rs in data.items()}
def frontier(n, m, w):
    qs, qc = mats[n]['abstention']; vs, vc = mats[n][m]
    a = (qs @ w.T) / (qc @ w.T); v = (vs @ w.T) / np.maximum(vc @ w.T, 1e-9)
    return np.stack([np.where(a >= l - 1e-12, v, -np.inf).max(axis=0) for l in LEVELS])
ones = np.ones((1, len(topics)))
print('points per design:', {n: len(rs) for n, rs in data.items()})
for m in MEAS:
    print(f'== {m} frontier: best over all (topic gate, q) settings abstaining at least')
    print(f"{'design':20s} " + ' '.join(f'{l:>6}' for l in LEVELS))
    for n in DESIGNS:
        f = frontier(n, m, ones)[:, 0]
        print(f'{n:20s} ' + ' '.join('   -  ' if np.isinf(x) else f'{x:6.3f}' for x in f))
print('== settings on the RR frontier')
for n in DESIGNS:
    rs = data[n]; qs, qc = mats[n]['abstention']; vs, vc = mats[n]['rr']
    a = qs.sum(1) / qc.sum(1); v = vs.sum(1) / vc.sum(1)
    cells = []
    for l in LEVELS:
        ok = np.where(a >= l - 1e-12)[0]
        if len(ok) == 0: cells.append('-'); continue
        i = ok[np.argmax(v[ok])]
        cells.append(f"{l}: {rs[i]['base'].replace(':quantile:', '@')} q{rs[i]['param']} (a{a[i]:.2f})")
    print(f'  {n}: ' + ' | '.join(cells))
rng = np.random.default_rng(20261210)
W = np.stack([np.bincount(rng.integers(0, len(topics), len(topics)), minlength=len(topics)) for _ in range(3000)]).astype(float)
ref = 'design A (mix, own)'
for m in ('rr', 'ap'):
    print(f'== {m} frontier minus design A: point [95% interval] share above 0 (3,000 topic resamples)')
    base_point, base_boot = frontier(ref, m, ones)[:, 0], frontier(ref, m, W)
    for n in DESIGNS:
        if n == ref: continue
        p = frontier(n, m, ones)[:, 0] - base_point
        b = frontier(n, m, W) - base_boot
        b = np.where(np.isfinite(b), b, np.nan)
        print(f'  {n:16s} ' + '  '.join(f'{l}: {pp:+.3f} [{np.nanpercentile(bb,2.5):+.3f},{np.nanpercentile(bb,97.5):+.3f}] {np.nanmean(bb>0):.2f}' for l, pp, bb in zip(LEVELS, p, b)))
print('== per topic, RR frontier minus design A, at', LEVELS[1:7])
for n in DESIGNS:
    if n == ref: continue
    for i, t in enumerate(topics):
        w = np.zeros((1, len(topics))); w[0, i] = 1
        d = (frontier(n, 'rr', w) - frontier(ref, 'rr', w))[1:7, 0]
        print(f'  {n:16s} {t} ' + ' '.join(f'{x:+.3f}' if np.isfinite(x) else '   -  ' for x in d))
