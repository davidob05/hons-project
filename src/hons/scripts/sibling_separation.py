import argparse
import collections
import glob
import json
import sys
from pathlib import Path

from hons.scripts.score import DEFAULT_SCORER

CLASSES = ('sibling', 'rejected', 'never seen')


def auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    ranked = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        mid = (i + j + 1) / 2
        rank_sum += mid * sum(1 for k in range(i, j) if ranked[k][1])
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main() -> None:
    parser = argparse.ArgumentParser(description='How well each score separates documents relevant to a question from documents relevant only to a sibling question that day, '
                                                 'from documents an assessor rejected outright, and from documents no assessor saw: AUC within each question, pooled over questions')
    parser.add_argument('--scores', nargs='+', required=True, metavar='LABEL=GLOB', help='pair_scores.json files for each score')
    parser.add_argument('--qrels', type=Path, default=Path('ignored/cd2026-qrels.txt'))
    parser.add_argument('--topics', type=Path, default=Path('ignored/cd2026-test-topics.jsonl.jsonl'))
    parser.add_argument('--scorer', type=Path, default=DEFAULT_SCORER)
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()

    scores = {}
    for spec in args.scores:
        label, pattern = spec.split('=', 1)
        merged = {}
        for path in sorted(glob.glob(pattern)):
            merged.update(json.load(open(path))['scores'])
        scores[label] = merged
        print(f'{label}: {len(merged):,} pair scores from {pattern}', flush=True)
    common = set.intersection(*(set(s) for s in scores.values()))
    tids = sorted({k.split('|')[0] for k in common})
    topics = {t['tid']: t for line in open(args.topics) for t in [json.loads(line)] if t['tid'] in tids}
    sys.path.insert(0, str(args.scorer))
    from cdet_scorer.measures import Qrels, RelLevel
    qrels = Qrels(str(args.qrels), topics)
    seen = collections.defaultdict(set)
    for line in args.qrels.read_text().splitlines():
        tid, day, _, doc, rel = line.split()
        if tid in topics and doc != 'qranking' and rel != 'unjudged':
            seen[(tid, day)].add(doc)
    relevant_to = collections.defaultdict(lambda: collections.defaultdict(set))
    eval_qids = {}
    for tid in tids:
        for day in qrels.qrels[tid]:
            eval_qids[(tid, day)] = set(qrels.eval_qids(tid, day))
            for qid in eval_qids[(tid, day)]:
                for doc, level in qrels.get_qid(tid, day, qid).items():
                    if level > RelLevel.NOT_RELEVANT:
                        relevant_to[(tid, day)][doc].add(qid)

    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for key in common:
        tid, day, doc, qid = key.split('|')
        if qid not in eval_qids.get((tid, day), ()):
            continue
        rel = relevant_to[(tid, day)].get(doc, set())
        cls = 'relevant' if qid in rel else 'sibling' if rel else 'rejected' if doc in seen[(tid, day)] else 'never seen'
        groups[(tid, qid)][cls].append(key)
    counts = collections.Counter(cls for g in groups.values() for cls, keys in g.items() for _ in keys)
    print(f'pairs on judged question-days: {dict(counts)}; {len(groups)} questions')

    result = {}
    print(f'\n{"score":12}' + ''.join(f'{"relevant vs " + c:>26}' for c in CLASSES) + f'{"questions":>11}')
    for label, s in scores.items():
        row = {}
        for cls in CLASSES:
            total, weight, per_topic = 0.0, 0.0, collections.defaultdict(lambda: [0.0, 0.0])
            for (tid, qid), g in groups.items():
                a = auc([s[k] for k in g['relevant']], [s[k] for k in g[cls]])
                if a is None:
                    continue
                w = len(g['relevant']) * len(g[cls])
                total += a * w
                weight += w
                per_topic[tid][0] += a * w
                per_topic[tid][1] += w
            row[cls] = {'auc': total / weight if weight else None, 'topics': {t: v[0] / v[1] for t, v in sorted(per_topic.items())}}
        result[label] = row
        print(f'{label:12}' + ''.join(f'{row[c]["auc"]:>26.3f}' for c in CLASSES) + f'{sum(1 for g in groups.values() if g["relevant"]):>11}')
    print('\nrelevant vs sibling, by topic')
    print(f'{"topic":12}' + ''.join(f'{label:>12}' for label in scores))
    for tid in tids:
        print(f'{tid:12}' + ''.join(f'{result[label]["sibling"]["topics"].get(tid, float("nan")):>12.3f}' for label in scores))
    if args.out:
        args.out.write_text(json.dumps({'counts': dict(counts), 'auc': result}, indent=1))
        print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
