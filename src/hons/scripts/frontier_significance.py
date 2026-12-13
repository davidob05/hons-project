import argparse
import itertools
import json
from pathlib import Path

import numpy as np

MEASURES = ['rr', 'ap', 'ndcg', 'rbp']
NAMES = {'rr': 'RR′', 'ap': 'AP′', 'ndcg': 'NDCG′', 'rbp': 'RBP′'}


def load(path: Path, signal: str) -> dict:
    rows = {}
    for line in open(path):
        r = json.loads(line)
        if r['signal'] == signal:
            rows[(r['stage'], r['base'], r['param'])] = r['topics']
    return rows


def matrices(rows: dict, keys: list, topics: list, measure: str) -> np.ndarray:
    out = np.zeros((4, len(keys), len(topics)))
    for i, k in enumerate(keys):
        for j, t in enumerate(topics):
            cell = rows[k].get(t, {})
            out[0, i, j], out[1, i, j] = cell.get(measure, [0.0, 0])
            out[2, i, j], out[3, i, j] = cell.get('abstention', [0.0, 0])
    return out


def frontier(m: np.ndarray, w: np.ndarray, levels: np.ndarray) -> np.ndarray:
    vs, vc, qs, qc = m
    a = (qs @ w.T) / (qc @ w.T)
    v = (vs @ w.T) / np.maximum(vc @ w.T, 1e-9)
    f = np.stack([np.where(a >= l - 1e-12, v, -np.inf).max(axis=0) for l in levels])
    return np.where(np.isfinite(f), f, np.nan)


def main() -> None:
    p = argparse.ArgumentParser(description='Paired bootstrap and exact topic-swap randomisation test for the difference between two gate-sweep frontiers')
    p.add_argument('--sets', nargs='+', required=True, help='LABEL=TOPICS_JSONL:SIGNAL')
    p.add_argument('--pairs', nargs='+', required=True, help='B-A: B minus A')
    p.add_argument('--lo', type=float, default=0.30)
    p.add_argument('--hi', type=float, default=0.95)
    p.add_argument('--step', type=float, default=0.05)
    p.add_argument('--boot', type=int, default=3000)
    p.add_argument('--seed', type=int, default=20261213)
    p.add_argument('--out', type=Path)
    a = p.parse_args()

    sets = {}
    for s in a.sets:
        label, rest = s.split('=', 1)
        path, signal = rest.rsplit(':', 2)[0], ':'.join(rest.rsplit(':', 2)[1:])
        sets[label] = load(Path(path), signal)
    levels = np.round(np.arange(a.lo, a.hi + 1e-9, a.step), 3)
    curve_levels = np.round(np.arange(a.lo, a.hi + 1e-9, 0.01), 3)
    any_rows = next(iter(sets.values()))
    topics = sorted({t for v in any_rows.values() for t in v})
    n = len(topics)
    rng = np.random.default_rng(a.seed)
    W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(a.boot)]).astype(float)
    one = np.ones((1, n))
    swaps = np.array(list(itertools.product([0, 1], repeat=n)), dtype=bool)
    print(f'{n} topics: {", ".join(topics)}; {a.boot} bootstrap resamples; {len(swaps)} topic swaps (smallest two-sided p {2 / len(swaps):.3f})')
    report = []
    for pair in a.pairs:
        b, c = pair.split('-', 1)
        keys = sorted(set(sets[b]) & set(sets[c]), key=str)
        print(f'\n{b} minus {c}: {len(keys)} shared settings ({len(sets[b])} and {len(sets[c])})')
        print(f"  {'abst':>5}  " + '  '.join(f'{NAMES[m]:^33s}' for m in MEASURES))
        rows_out = {}
        perm_curve = {}
        for m in MEASURES:
            x, y = matrices(sets[b], keys, topics, m), matrices(sets[c], keys, topics, m)
            obs = (frontier(x, one, levels) - frontier(y, one, levels))[:, 0]
            boot = frontier(x, W, levels) - frontier(y, W, levels)
            perm = np.zeros((len(levels), len(swaps)))
            curve = np.zeros(len(swaps))
            for i, s in enumerate(swaps):
                xs = np.where(s[None, None, :], y, x)
                ys = np.where(s[None, None, :], x, y)
                perm[:, i] = (frontier(xs, one, levels) - frontier(ys, one, levels))[:, 0]
                curve[i] = np.nanmean(frontier(xs, one, curve_levels) - frontier(ys, one, curve_levels))
            pv = np.array([np.mean(np.abs(perm[k]) >= abs(obs[k]) - 1e-12) for k in range(len(levels))])
            obs_curve = curve[0]
            perm_curve[m] = (obs_curve, np.mean(np.abs(curve) >= abs(obs_curve) - 1e-12), float(np.mean(curve >= obs_curve - 1e-12)) if obs_curve > 0 else float(np.mean(curve <= obs_curve + 1e-12)))
            rows_out[m] = [(float(obs[k]), float(np.nanpercentile(boot[k], 2.5)), float(np.nanpercentile(boot[k], 97.5)), float(np.nanmean(boot[k] > 0)), float(pv[k])) for k in range(len(levels))]
        for k, l in enumerate(levels):
            print(f'  {l:5.2f}  ' + '  '.join(f'{rows_out[m][k][0]:+.3f} [{rows_out[m][k][1]:+.3f},{rows_out[m][k][2]:+.3f}] p={rows_out[m][k][4]:.3f}' for m in MEASURES))
        print(f'  mean difference over {a.lo:.2f} to {a.hi:.2f} (every .01): ' + '  '.join(f'{NAMES[m]} {perm_curve[m][0]:+.4f} p={perm_curve[m][1]:.3f} (one-sided {perm_curve[m][2]:.3f})' for m in MEASURES))
        report.append({'pair': pair, 'levels': levels.tolist(), 'by_level': rows_out, 'mean_curve': {m: dict(zip(['diff', 'p_two_sided', 'p_one_sided'], perm_curve[m])) for m in MEASURES}})
    if a.out:
        a.out.write_text(json.dumps({'topics': topics, 'boot': a.boot, 'seed': a.seed, 'swaps': len(swaps), 'results': report}, indent=1))
        print(f'\nwrote {a.out}')


if __name__ == '__main__':
    main()
