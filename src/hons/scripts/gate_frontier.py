import argparse
import collections
import csv
from pathlib import Path

MEASURES = ('rr', 'ap', 'ndcg', 'rbp')
TITLES = {'rr': "RR′", 'ap': "AP′", 'ndcg': "NDCG′", 'rbp': "RBP′", 'mean': 'mean'}


def curve(points: list[tuple[float, float]]):
    points = sorted(points)

    def value(a: float) -> float | None:
        candidates = [v for a0, v in points if a0 >= a - 1e-12]
        for (a0, v0), (a1, v1) in zip(points, points[1:]):
            if a0 <= a <= a1 and a1 > a0:
                candidates.append(v0 + (v1 - v0) * (a - a0) / (a1 - a0))
        return max(candidates) if candidates else None

    return value


def main() -> None:
    parser = argparse.ArgumentParser(description='Summarise a gate_sweep CSV: each signal and gate type as a curve of a measure against abstention (straight lines between settings, best value at or above each abstention), its mean gap to the best curve, and which curves are kept')
    parser.add_argument('csv', type=Path)
    parser.add_argument('--base', help='only rows with this base topic gate (question sweeps)')
    parser.add_argument('--stage', choices=['topic', 'question'], help='only rows of this sweep stage')
    parser.add_argument('--systems', action='store_true', help='one curve per topic gate and question gate pair, instead of per gate')
    parser.add_argument('--prune-on', choices=MEASURES + ('mean',), default='rr', help='measure to rank and prune on; mean is the mean gap over the four measures')
    parser.add_argument('--margin', type=float, default=0.04, help='keep a curve whose mean gap to the best curve is at most this')
    parser.add_argument('--low', type=float, default=0.0)
    parser.add_argument('--high', type=float, default=0.97)
    parser.add_argument('--levels', type=float, nargs='+', default=[0.5, 0.7, 0.8, 0.85, 0.9, 0.95])
    parser.add_argument('--names', nargs='*', default=[], help='signal=label pairs used in the tables')
    parser.add_argument('--compact', action='store_true', help='one table of the prune measure with the mean gap on every measure, instead of one table per measure')
    args = parser.parse_args()

    names = dict(pair.split('=', 1) for pair in args.names)
    rows = [r for r in csv.DictReader(open(args.csv)) if (args.base is None or r['base'] == args.base) and (args.stage is None or r['stage'] == args.stage)]
    curves: dict[tuple[str, ...], dict[str, list[tuple[float, float]]]] = collections.defaultdict(lambda: {m: [] for m in MEASURES})
    for r in rows:
        key = (r['base'], r['signal'], r['rule']) if args.systems else (r['signal'], r['rule'])
        for m in MEASURES:
            curves[key][m].append((float(r['abstention']), float(r[m])))
    functions = {key: {m: curve(points) for m, points in by_measure.items()} for key, by_measure in curves.items()}
    lowest = {key: min(a for a, _ in by_measure['rr']) for key, by_measure in curves.items()}
    grid = [round(args.low + 0.01 * i, 2) for i in range(int(round((args.high - args.low) / 0.01)) + 1)]
    gaps: dict[tuple[str, ...], dict[str, float]] = {}
    frontier: dict[str, dict[float, float]] = {}
    for m in MEASURES:
        frontier[m] = {a: max(v for v in (f[m](a) for f in functions.values()) if v is not None) for a in grid}
        for key, f in functions.items():
            values = [frontier[m][a] - f[m](a) for a in grid if f[m](a) is not None]
            gaps.setdefault(key, {})[m] = sum(values) / len(values)
    for key in gaps:
        gaps[key]['mean'] = sum(gaps[key][m] for m in MEASURES) / len(MEASURES)
    order = sorted(gaps, key=lambda key: gaps[key][args.prune_on])
    kept = [key for key in order if gaps[key][args.prune_on] <= args.margin]
    dropped = [key for key in order if key not in kept]

    label = lambda key: f'{key[0]} + {names.get(key[1], key[1])}, {key[2]}' if len(key) == 3 else f'{names.get(key[0], key[0])}, {key[1]}'
    print(f'Kept ({len(kept)} of {len(order)}; mean {TITLES[args.prune_on]} gap to the best curve over abstention {args.low:.2f} to {args.high:.2f} at most {args.margin}):\n')
    shown = MEASURES if not args.compact else (('rr',) if args.prune_on == 'mean' else (args.prune_on,))
    gap_measures = MEASURES + ('mean',)
    for m in shown:
        print(f'{TITLES[m]} at abstention:\n')
        gap_titles = [f'{TITLES[g]} gap' for g in gap_measures] if args.compact else ['Mean gap']
        print('| Gate | ' + ' | '.join(f'{a:.2f}' for a in args.levels) + ' | ' + ' | '.join(gap_titles) + ' |')
        print('| --- | ' + ' | '.join('---' for _ in args.levels) + ' | ' + ' | '.join('---' for _ in gap_titles) + ' |')
        best = {a: max((functions[key][m](a) or 0.0) if a >= lowest[key] - 1e-9 else 0.0 for key in kept) for a in args.levels}
        for key in kept:
            cells = []
            for a in args.levels:
                v = functions[key][m](a) if a >= lowest[key] - 1e-9 else None
                text = '–' if v is None else f'{v:.3f}'.lstrip('0')
                cells.append(f'**{text}**' if v is not None and abs(v - best[a]) < 5e-4 else text)
            gap_cells = [f'{gaps[key][g]:.3f}'.lstrip('0') for g in gap_measures] if args.compact else [f'{gaps[key][m]:.3f}'.lstrip('0')]
            print(f'| {label(key)} | ' + ' | '.join(cells) + ' | ' + ' | '.join(gap_cells) + ' |')
        print()
    print('Best curve (all gates):\n')
    print('| Measure | ' + ' | '.join(f'{a:.2f}' for a in args.levels) + ' |')
    print('| --- | ' + ' | '.join('---' for _ in args.levels) + ' |')
    for m in MEASURES:
        best_all = {a: max([v for key, f in functions.items() for v in [f[m](a)] if v is not None and a >= lowest[key] - 1e-9], default=None) for a in args.levels}
        print(f'| {TITLES[m]} | ' + ' | '.join('–' if best_all[a] is None else f'{best_all[a]:.3f}'.lstrip('0') for a in args.levels) + ' |')
    print(f'\nDropped (mean {TITLES[args.prune_on]} gap):\n')
    print('; '.join(f'{label(key)} {gaps[key][args.prune_on]:.3f}'.replace(' 0.', ' .') for key in dropped))


if __name__ == '__main__':
    main()
