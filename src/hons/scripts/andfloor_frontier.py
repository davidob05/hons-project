import csv, json, numpy as np
R = 'docs/tuning_results/'
sets = {'A': (R + 'gate_sweep_combo_joint_own_official.csv', R + 'gate_sweep_combo_joint_own_topics_official.jsonl', 'mix:lq'),
        'and+floor': (R + 'gate_sweep_andfloor_full_official.csv', R + 'gate_sweep_andfloor_full_topics_official.jsonl', 'and:lq')}
M = ['rr', 'ap', 'ndcg', 'rbp']
L = [0.0, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.925, 0.95, 0.97]
rows = {k: [r for r in csv.DictReader(open(c)) if r['signal'] == s] for k, (c, _, s) in sets.items()}
for k in rows:
    a = sorted(float(r['abstention']) for r in rows[k])
    gaps = max(b - x for x, b in zip(a, a[1:]))
    print(f'{k}: {len(rows[k])} settings, abstention {a[0]:.3f} to {a[-1]:.3f}, largest gap between settings {gaps:.3f}')
def front(rs, m, l):
    c = [float(r[m]) for r in rs if float(r['abstention']) >= l - 1e-12]
    return max(c) if c else float('nan')
print(f"{'abst':>5} " + '  '.join(f'{m.upper():>17}' for m in M))
print(f"{'':>5} " + '  '.join(f'{"A  and+fl  diff":>17}' for m in M))
for l in L:
    print(f'{l:5.3f} ' + '  '.join(f'{front(rows["A"], m, l):.3f} {front(rows["and+floor"], m, l):.3f} {front(rows["and+floor"], m, l) - front(rows["A"], m, l):+.3f}' for m in M))
tops = {k: [json.loads(x) for x in open(t)] for k, (_, t, _) in sets.items()}
tops = {k: [r for r in v if r['signal'] == sets[k][2]] for k, v in tops.items()}
topics = sorted({t for r in tops['A'] for t in r['topics']})
def mats(rs, m):
    g = lambda r, t, mm, i: r['topics'].get(t, {}).get(mm, [0.0, 0])[i]
    return [np.array([[g(r, t, mm, i) for t in topics] for r in rs]) for mm, i in ((m, 0), (m, 1), ('abstention', 0), ('abstention', 1))]
def fr(mt, w):
    vs, vc, qs, qc = mt
    a = (qs @ w.T) / (qc @ w.T); v = (vs @ w.T) / np.maximum(vc @ w.T, 1e-9)
    return np.stack([np.where(a >= l - 1e-12, v, -np.inf).max(axis=0) for l in L])
rng = np.random.default_rng(20261210)
W = np.stack([np.bincount(rng.integers(0, 6, 6), minlength=6) for _ in range(3000)]).astype(float)
one = np.ones((1, 6))
print('bootstrap over topics, and+floor minus A frontier: diff [95%] share>0')
for m in M:
    a, b = mats(tops['A'], m), mats(tops['and+floor'], m)
    p = (fr(b, one) - fr(a, one))[:, 0]; d = fr(b, W) - fr(a, W); d = np.where(np.isfinite(d), d, np.nan)
    print(f'  {m.upper():5s} ' + '  '.join(f'{l}: {pp:+.3f} [{np.nanpercentile(dd,2.5):+.3f},{np.nanpercentile(dd,97.5):+.3f}] {np.nanmean(dd>0):.2f}' for l, pp, dd in zip(L, p, d) if 0.5 <= l <= 0.95))
print('per topic RR/AP/NDCG/RBP diff at .6 .7 .8 .9')
for i, t in enumerate(topics):
    w = np.zeros((1, 6)); w[0, i] = 1
    cells = []
    for m in M:
        d = (fr(mats(tops['and+floor'], m), w) - fr(mats(tops['A'], m), w))[:, 0]
        cells.append(' '.join(f'{d[L.index(l)]:+.3f}' for l in (0.6, 0.7, 0.8, 0.9)))
    print(f'  {t} ' + ' | '.join(cells))
print('settings maximising the mean of the four measures at abstention at least .60 / .701 / .80')
for k in rows:
    for l in (0.6, 0.701, 0.8):
        c = [r for r in rows[k] if float(r['abstention']) >= l]
        r = max(c, key=lambda r: sum(float(r[m]) for m in M))
        print(f"  {k:9s} >= {l}: {r['base']} q{r['param']} abst {float(r['abstention']):.3f} RR {float(r['rr']):.3f} AP {float(r['ap']):.3f} NDCG {float(r['ndcg']):.3f} RBP {float(r['rbp']):.3f} found {float(r['found']):.0f} returned {float(r['returned']):.0f}")
