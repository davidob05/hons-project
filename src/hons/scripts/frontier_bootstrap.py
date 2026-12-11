import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np

from hons.scripts.compare_published import SYSTEMS, corners, envelope, ratios

PANELS = [('rr', "RR′", 3), ('ap', "AP′", 1), ('ndcg', "NDCG′", 1), ('rbp', "RBP′", 1)]
DOC_PANELS = [('rr', "RR′", 'doc'), ('ap', "AP′", 'doc'), ('ndcg', "NDCG′", 'doc'), ('rbp', "RBP′", 'doc')]
LEVELS = [0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.925, 0.95]
GRID = [round(0.01 * i, 2) for i in range(96)]


def signal_of(base: str) -> str:
    return 'open' if base == 'open' else base.split(':quantile:')[0]


def load(paths: list[Path]) -> tuple[list[str], dict[int | str, list[dict]]]:
    points: dict[int | str, list[dict]] = {}
    topics: set[str] = set()
    for path in paths:
        depth = 'doc' if 'docgate' in path.name else 3 if '_d3_' in path.name else 1
        warmup = 'silent' if '_silent_' in path.name else 'open'
        for line in open(path):
            row = json.loads(line)
            topics.update(row['topics'])
            points.setdefault(depth, []).append({'base': row['base'], 'param': row['param'], 'warmup': warmup, 'topics': row['topics']})
    return sorted(topics), points


def arrays(points: list[dict], topics: list[str], measure: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    value_sum = np.array([[p['topics'][t][measure][0] if measure in p['topics'].get(t, {}) else 0.0 for t in topics] for p in points])
    value_count = np.array([[p['topics'][t][measure][1] if measure in p['topics'].get(t, {}) else 0 for t in topics] for p in points])
    quiet_sum = np.array([[p['topics'][t]['abstention'][0] if 'abstention' in p['topics'].get(t, {}) else 0.0 for t in topics] for p in points])
    quiet_count = np.array([[p['topics'][t]['abstention'][1] if 'abstention' in p['topics'].get(t, {}) else 0 for t in topics] for p in points])
    return value_sum, value_count, quiet_sum, quiet_count


def pooled(sums: np.ndarray, counts: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return (sums @ weights.T) / (counts @ weights.T)


def curve_at(abstention: np.ndarray, value: np.ndarray, levels: list[float]) -> list[float]:
    f = envelope(list(zip(abstention.tolist(), value.tolist())))
    return [np.nan if f(a) is None else f(a) for a in levels]


def summary(samples: np.ndarray) -> dict:
    kept = samples[~np.isnan(samples)]
    if len(kept) < 0.9 * len(samples):
        return {'sd': None, 'lo': None, 'hi': None, 'share': len(kept) / len(samples)}
    return {'sd': float(np.std(kept, ddof=1)), 'lo': float(np.percentile(kept, 2.5)), 'hi': float(np.percentile(kept, 97.5)), 'share': len(kept) / len(samples)}


def main() -> None:
    parser = argparse.ArgumentParser(description='Bootstrap over the 6 test tuning topics to put noise on each topic-gate system\'s frontier (best of its own settings at each abstention) as scored with the official judgments and scaled to 31 topics; the settings on each line are fixed at the corners chosen on all 6 topics (and, as a check, re-picked on every resample)')
    parser.add_argument('--per-topic', type=Path, nargs='+', default=sorted(Path('docs/tuning_results').glob('gate_sweep_*_joint_official_d*_jevorder_topics.jsonl')))
    parser.add_argument('--published', type=Path, default=Path('docs/tuning_results/published_table1.csv'))
    parser.add_argument('--offsets', type=Path, default=Path('docs/tuning_results/subset_offsets_official.json'))
    parser.add_argument('--samples', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=20261209)
    parser.add_argument('--out', type=Path, default=Path('docs/tuning_results/frontier_bootstrap.json'))
    args = parser.parse_args()
    topics, points = load(args.per_topic)
    print(f'{len(topics)} topics, {sum(len(v) for v in points.values())} scored points from {len(args.per_topic)} files, {args.samples} resamples')
    rng = np.random.default_rng(args.seed)
    draws = rng.integers(0, len(topics), size=(args.samples, len(topics)))
    weights = np.stack([np.bincount(row, minlength=len(topics)) for row in draws]).astype(float)
    published = list(csv.DictReader(open(args.published)))
    offsets = json.load(open(args.offsets))
    results = {}
    bands: dict[str, dict] = {}
    for key, name, depth in (DOC_PANELS if 'doc' in points else PANELS):
        factors = ratios(offsets, depth)[key]
        mid = statistics.median(factors)
        ratio_draws = rng.choice(np.array(factors), size=args.samples)
        pub = envelope([(float(r['abstention']), float(r[key])) for r in published])
        pub_at = np.array([pub(a) for a in LEVELS])
        lines = {}
        for signal, label, _ in SYSTEMS:
            system = [p for p in points[depth] if signal_of(p['base']) in (signal, 'open')]
            value_sum, value_count, quiet_sum, quiet_count = arrays(system, topics, key)
            full_value = value_sum.sum(1) / value_count.sum(1)
            full_abstention = quiet_sum.sum(1) / quiet_count.sum(1)
            rows = [{'abstention': a, key: v, 'index': i} for i, (a, v) in enumerate(zip(full_abstention, full_value))]
            chosen = [r['index'] for r in corners(rows, key, 0.95)]
            full_line = np.array(curve_at(full_abstention[chosen], full_value[chosen], LEVELS)) * mid
            value = pooled(value_sum, value_count, weights)
            abstention = pooled(quiet_sum, quiet_count, weights)
            fixed = np.array([curve_at(abstention[chosen, b], value[chosen, b], LEVELS) for b in range(args.samples)]) * mid
            repicked = np.array([curve_at(abstention[:, b], value[:, b], LEVELS) for b in range(args.samples)]) * mid
            combined = fixed / mid * ratio_draws[:, None]
            band = np.array([curve_at(abstention[chosen, b], value[chosen, b], GRID) for b in range(args.samples)]) * mid
            bands.setdefault(key, {})[label] = {'abstention': GRID, 'sd': [summary(band[:, i])['sd'] for i in range(len(GRID))]}
            lines[label] = {'line': full_line, 'fixed': fixed, 'repicked': repicked, 'combined': combined, 'settings': len(system), 'corners': len(chosen)}
        out = {}
        for label, line in lines.items():
            out[label] = {'settings': line['settings'], 'corners': line['corners'], 'levels': {}}
            for i, a in enumerate(LEVELS):
                lead = line['fixed'][:, i] - pub_at[i]
                kept = lead[~np.isnan(lead)]
                out[label]['levels'][f'{a:g}'] = {
                    'estimate': float(line['line'][i]), 'published': float(pub_at[i]),
                    'topics': summary(line['fixed'][:, i]), 'repicked': summary(line['repicked'][:, i]), 'topics_and_ratio': summary(line['combined'][:, i]),
                    'lead': float(line['line'][i] - pub_at[i]), 'lead_positive': float((kept > 0).mean()) if len(kept) else None,
                }
        labels = list(lines)
        pairs = {}
        for x in range(len(labels)):
            for y in range(x + 1, len(labels)):
                diff = lines[labels[x]]['fixed'] - lines[labels[y]]['fixed']
                pairs[f'{labels[x]} - {labels[y]}'] = {f'{a:g}': {'difference': float(lines[labels[x]]['line'][i] - lines[labels[y]]['line'][i]), **summary(diff[:, i]),
                                                                    'positive': float((diff[:, i][~np.isnan(diff[:, i])] > 0).mean())} for i, a in enumerate(LEVELS)}
        results[key] = {'depth': depth, 'median_ratio': mid, 'systems': out, 'differences': pairs}
        print(f'\n{name} ({"per-document gate" if depth == "doc" else f"depth {depth}"}), estimated on 31 topics; noise from resampling the 6 topics (settings fixed at the full-data corners)')
        print('  abstention | published | ' + ' | '.join(f'{l}: estimate ± sd [95%], lead, share of resamples ahead' for l in labels))
        for a in LEVELS:
            cells = []
            for label in labels:
                c = out[label]['levels'][f'{a:g}']
                t = c['topics']
                cells.append('-' if t['sd'] is None else f"{c['estimate']:.3f} ± {t['sd']:.3f} [{t['lo']:.3f}-{t['hi']:.3f}] {c['lead']:+.3f} {c['lead_positive']:.2f}")
            print(f'  {a:.3f} | {out[labels[0]]["levels"][f"{a:g}"]["published"]:.3f} | ' + ' | '.join(cells))
        print('  re-picking the settings on every resample, sd: ' + '; '.join(f"{l} " + ' '.join('-' if out[l]['levels'][f'{a:g}']['repicked']['sd'] is None else f"{out[l]['levels'][f'{a:g}']['repicked']['sd']:.3f}" for a in LEVELS) for l in labels))
        print('  topics and 31/6 ratio together, 95%: ' + '; '.join(f"{l} " + ' '.join('-' if out[l]['levels'][f'{a:g}']['topics_and_ratio']['lo'] is None else f"[{out[l]['levels'][f'{a:g}']['topics_and_ratio']['lo']:.3f}-{out[l]['levels'][f'{a:g}']['topics_and_ratio']['hi']:.3f}]" for a in [0.5, 0.8, 0.9, 0.95]) for l in labels) + '  (at .5, .8, .9, .95)')
        for pair, cells in pairs.items():
            print(f'  {pair}: ' + ' '.join('-' if c['sd'] is None else f"{a}:{c['difference']:+.3f}±{c['sd']:.3f}({c['positive']:.2f})" for a, c in cells.items()))
    args.out.write_text(json.dumps({'topics': topics, 'samples': args.samples, 'seed': args.seed, 'levels': LEVELS, 'measures': results, 'bands': bands}, indent=1))
    print(f'\nwrote {args.out}')


if __name__ == '__main__':
    main()
