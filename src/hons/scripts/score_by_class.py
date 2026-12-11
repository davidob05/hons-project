import argparse
import collections
import glob
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from hons.scripts.gate_outcomes import load_run
from hons.scripts.score import DEFAULT_SCORER

SCORES = {'jev': 'runs/t6_j9_lq_p*/pair_scores.json', 't5': 'runs/t6_t5_lq_p*/pair_scores.json'}
CLASSES = ['TP', 'FP', 'FN', 'TN']


def spread(values: list[float]) -> dict:
    if not values:
        return {'n': 0}
    q = np.percentile(values, [10, 25, 50, 75, 90])
    return {'n': len(values), 'p10': q[0], 'p25': q[1], 'median': q[2], 'p75': q[3], 'p90': q[4], 'mean': float(np.mean(values))}


def auc(positive: list[float], negative: list[float]) -> float | None:
    if not positive or not negative:
        return None
    values = np.array(positive + negative)
    order = values.argsort(kind='mergesort')
    ranks = np.empty(len(values))
    sorted_values = values[order]
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(positive)].sum() - len(positive) * (len(positive) + 1) / 2) / (len(positive) * len(negative)))


def main() -> None:
    parser = argparse.ArgumentParser(description='A model\'s pair probabilities by topic: on relevant and non-relevant shortlisted pairs of the judged question-days, and on each run\'s true and false positives and negatives')
    parser.add_argument('--model', choices=sorted(SCORES), default='jev')
    parser.add_argument('--runs', nargs='*', default=[], metavar='LABEL=PATH', help='run files from gate_sweep --keep-runs')
    parser.add_argument('--qrels', type=Path, default=Path('ignored/cd2026-qrels.txt'))
    parser.add_argument('--topics', type=Path, default=Path('ignored/cd2026-test-topics.jsonl.jsonl'))
    parser.add_argument('--scorer', type=Path, default=DEFAULT_SCORER)
    parser.add_argument('--shortlist', type=int, default=5)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    began = time.monotonic()

    def log(message: str) -> None:
        print(f'[{time.monotonic() - began:5.0f}s] {message}', flush=True)

    scores: dict[str, float] = {}
    shortlist: dict[tuple[str, str], list[str]] = {}
    for path in sorted(glob.glob(SCORES[args.model])):
        data = json.load(open(path))
        scores.update({key: math.exp(value) for key, value in data['scores'].items()})
        for key, docs in data['shortlist'].items():
            tid, day = key.split('|')
            shortlist[(tid, day)] = docs[:args.shortlist]
    run_topics = {tid for tid, _ in shortlist}
    topics = {t['tid']: t for line in open(args.topics) for t in [json.loads(line)] if t['tid'] in run_topics}
    log(f'{args.model}: {len(scores):,} pair probabilities on {len(topics)} topics')

    sys.path.insert(0, str(args.scorer))
    from cdet_scorer.measures import Qrels, RelLevel
    qrels = Qrels(str(args.qrels), topics)
    seen: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    for line in args.qrels.read_text().splitlines():
        tid, day, _, doc, rel = line.split()
        if tid in topics and doc != 'qranking' and rel != 'unjudged':
            seen[(tid, day)].add(doc)

    pairs = []
    for tid in sorted(topics):
        for day in sorted(qrels.qrels[tid]):
            for qid in sorted(qrels.eval_qids(tid, day)):
                judged = qrels.get_qid(tid, day, qid)
                for doc in shortlist.get((tid, day), []):
                    key = f'{tid}|{day}|{doc}|{qid}'
                    if key in scores:
                        relevant = judged.get(doc, RelLevel.UNJUDGED) > RelLevel.NOT_RELEVANT
                        kind = 'relevant' if relevant else 'seen, not relevant' if doc in seen[(tid, day)] else 'never seen'
                        pairs.append((tid, day, qid, doc, scores[key], relevant, kind))
    log(f'{len(pairs):,} shortlisted pairs on judged question-days, {sum(p[5] for p in pairs):,} relevant')

    out: dict = {'model': args.model, 'labels': {}, 'runs': {}}
    log(f'{args.model} probability by topic and label: n, p25 / median / p75, and AUC of relevant against seen-not-relevant and against all non-relevant')
    for tid in sorted(topics) + ['all']:
        rows = [p for p in pairs if tid == 'all' or p[0] == tid]
        groups = {kind: [p[4] for p in rows if p[6] == kind] for kind in ('relevant', 'seen, not relevant', 'never seen')}
        cell = {kind: spread(values) for kind, values in groups.items()}
        cell['auc vs seen'] = auc(groups['relevant'], groups['seen, not relevant'])
        cell['auc vs all non-relevant'] = auc(groups['relevant'], groups['seen, not relevant'] + groups['never seen'])
        out['labels'][tid] = cell
        text = '  '.join(f"{kind} {c['n']:6,d} {c['p25']:.3f}/{c['median']:.3f}/{c['p75']:.3f}" for kind, c in cell.items() if isinstance(c, dict) and c['n'])
        log(f"  {tid:11s} {text}  AUC {cell['auc vs seen']:.3f} / {cell['auc vs all non-relevant']:.3f}")

    for spec in args.runs:
        label, _, path = spec.partition('=')
        returned = load_run(Path(path))
        out['runs'][label] = {}
        log(f'{label}: {args.model} probability by topic and outcome: n, p25 / median / p75')
        for tid in sorted(topics) + ['all']:
            groups = {name: [] for name in CLASSES}
            for p in pairs:
                if tid != 'all' and p[0] != tid:
                    continue
                hit = p[3] in returned.get(p[:3], [])
                groups['TP' if hit and p[5] else 'FP' if hit else 'FN' if p[5] else 'TN'].append(p[4])
            cell = {name: spread(values) for name, values in groups.items()}
            out['runs'][label][tid] = cell
            log(f'  {tid:11s} ' + '  '.join(f"{name} {c['n']:6,d} {c['p25']:.3f}/{c['median']:.3f}/{c['p75']:.3f}" if c['n'] else f'{name} {0:6d}' for name, c in cell.items()))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, default=float))
    log(f'wrote {args.out}')


if __name__ == '__main__':
    main()
