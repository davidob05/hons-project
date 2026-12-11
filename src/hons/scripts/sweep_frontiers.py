import argparse, csv, json
import numpy as np

M = ['rr', 'ap', 'ndcg', 'rbp']
L = [0.0, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.925, 0.95, 0.97]


def load(prefix, signal):
    rows = [r for r in csv.DictReader(open(prefix + '_official.csv')) if r['signal'] == signal]
    tops = [r for r in map(json.loads, open(prefix + '_topics_official.jsonl')) if r['signal'] == signal]
    return rows, tops


def front(rs, m, l):
    c = [float(r[m]) for r in rs if float(r['abstention']) >= l - 1e-12]
    return max(c) if c else float('nan')


def mats(rs, topics, m):
    g = lambda r, t, mm, i: r['topics'].get(t, {}).get(mm, [0.0, 0])[i]
    return [np.array([[g(r, t, mm, i) for t in topics] for r in rs]) for mm, i in ((m, 0), (m, 1), ('abstention', 0), ('abstention', 1))]


def fr(mt, w):
    vs, vc, qs, qc = mt
    a = (qs @ w.T) / (qc @ w.T)
    v = (vs @ w.T) / np.maximum(vc @ w.T, 1e-9)
    return np.stack([np.where(a >= l - 1e-12, v, -np.inf).max(axis=0) for l in L])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sets', nargs='+', required=True, help='LABEL=PREFIX:SIGNAL; the first is the reference')
    p.add_argument('--pairs', nargs='*', default=[], help='B-A pairs of labels to bootstrap; default each against the first')
    p.add_argument('--boot', type=int, default=3000)
    p.add_argument('--seed', type=int, default=20261211)
    a = p.parse_args()
    sets = {}
    for s in a.sets:
        label, rest = s.split('=', 1)
        prefix, signal = rest.rsplit(':', 2)[0], ':'.join(rest.rsplit(':', 2)[1:])
        sets[label] = load(prefix, signal)
    labels = list(sets)
    ref = labels[0]
    for k, (rows, _) in sets.items():
        ab = sorted(float(r['abstention']) for r in rows)
        gap = max(y - x for x, y in zip(ab, ab[1:]))
        print(f'{k}: {len(rows)} settings, abstention {ab[0]:.3f} to {ab[-1]:.3f}, largest gap {gap:.3f}')
    for m in M:
        print(f'\n{m.upper()} frontier (best at or above each abstention level)')
        print(f"{'abst':>5} " + ' '.join(f'{k:>12}' for k in labels))
        for l in L:
            print(f'{l:5.3f} ' + ' '.join(f'{front(sets[k][0], m, l):12.3f}' for k in labels))
    topics = sorted({t for r in sets[ref][1] for t in r['topics']})
    n = len(topics)
    rng = np.random.default_rng(a.seed)
    W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(a.boot)]).astype(float)
    one = np.ones((1, n))
    pairs = [x.split('-', 1) for x in a.pairs] or [(k, ref) for k in labels[1:]]
    for b, c in pairs:
        print(f'\nbootstrap over {n} topics, {b} minus {c}: diff [95%] share>0')
        for m in M:
            x, y = mats(sets[b][1], topics, m), mats(sets[c][1], topics, m)
            pt = (fr(x, one) - fr(y, one))[:, 0]
            d = fr(x, W) - fr(y, W)
            d = np.where(np.isfinite(d), d, np.nan)
            print(f'  {m.upper():5s} ' + '  '.join(f'{l}: {q:+.3f} [{np.nanpercentile(dd, 2.5):+.3f},{np.nanpercentile(dd, 97.5):+.3f}] {np.nanmean(dd > 0):.2f}' for l, q, dd in zip(L, pt, d) if 0.5 <= l <= 0.9))
        print(f'  per topic, RR/AP/NDCG/RBP diff at .6 .7 .8')
        for i, t in enumerate(topics):
            w = np.zeros((1, n))
            w[0, i] = 1
            cells = []
            for m in M:
                d = (fr(mats(sets[b][1], topics, m), w) - fr(mats(sets[c][1], topics, m), w))[:, 0]
                cells.append(' '.join(f'{d[L.index(l)]:+.3f}' for l in (0.6, 0.7, 0.8)))
            print(f'    {t} ' + ' | '.join(cells))
    print('\nsettings maximising the mean of the four measures at abstention at least .60 / .701 / .80')
    for k, (rows, _) in sets.items():
        for l in (0.6, 0.701, 0.8):
            c = [r for r in rows if float(r['abstention']) >= l]
            r = max(c, key=lambda r: sum(float(r[m]) for m in M))
            print(f"  {k:12s} >= {l}: {r['base']} q{r['param']} abst {float(r['abstention']):.3f} RR {float(r['rr']):.3f} AP {float(r['ap']):.3f} NDCG {float(r['ndcg']):.3f} RBP {float(r['rbp']):.3f} found {float(r['found']):.0f} returned {float(r['returned']):.0f}")


if __name__ == '__main__':
    main()
