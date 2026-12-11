import argparse
import collections
import glob
import json
import math
import statistics
import sys
import time
from pathlib import Path

from hons.scripts.score import DEFAULT_SCORER

SCORES = {'t5': 'runs/t6_t5_lq_p*/pair_scores.json', 'jev': 'runs/t6_j9_lq_p*/pair_scores.json'}


def load_run(path: Path) -> dict[tuple[str, str, str], list[str]]:
    out = {}
    with open(path) as f:
        next(f)
        for line in f:
            record = json.loads(line)
            for day, entries in record['results'].items():
                for entry in entries:
                    docs = [hit['doc_id'] for hit in entry['doc_ranking']]
                    if docs:
                        out[(record['topic'], day, entry['qid'])] = docs
    return out


def median(values: list[float]) -> str:
    return f'{statistics.median(values):.3f}' if values else '-'


def main() -> None:
    parser = argparse.ArgumentParser(description='Count what gate runs return on the judged question-days: false alarms, hits and misses, and what changes between a reference run and the others')
    parser.add_argument('--runs', nargs='+', required=True, metavar='LABEL=PATH', help='run files from gate_sweep --keep-runs; the first is the reference')
    parser.add_argument('--qrels', type=Path, default=Path('ignored/cd2026-qrels.txt'))
    parser.add_argument('--topics', type=Path, default=Path('ignored/cd2026-test-topics.jsonl.jsonl'))
    parser.add_argument('--scorer', type=Path, default=DEFAULT_SCORER)
    parser.add_argument('--shortlist', type=int, default=5)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    began = time.monotonic()

    def log(message: str) -> None:
        print(f'[{time.monotonic() - began:5.0f}s] {message}', flush=True)

    runs = {}
    for spec in args.runs:
        label, _, path = spec.partition('=')
        runs[label] = load_run(Path(path))
        log(f'{label}: {len(runs[label]):,} question-days with documents returned, from {path}')
    labels = list(runs)
    run_topics = {tid for run in runs.values() for tid, _, _ in run}
    topics = {t['tid']: t for line in open(args.topics) for t in [json.loads(line)] if t['tid'] in run_topics}

    sys.path.insert(0, str(args.scorer))
    from cdet_scorer.measures import Qrels, RelLevel
    qrels = Qrels(str(args.qrels), topics)
    seen: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    for line in args.qrels.read_text().splitlines():
        tid, day, _, doc, rel = line.split()
        if tid in topics and doc != 'qranking' and rel != 'unjudged':
            seen[(tid, day)].add(doc)

    scores: dict[str, dict[str, float]] = {}
    shortlist: dict[tuple[str, str], list[str]] = {}
    for name, pattern in SCORES.items():
        scores[name] = {}
        for path in sorted(glob.glob(pattern)):
            data = json.load(open(path))
            scores[name].update({key: value for key, value in data['scores'].items() if key.split('|', 1)[0] in topics})
            for key, docs in data['shortlist'].items():
                tid, day = key.split('|')
                if tid in topics:
                    shortlist[(tid, day)] = docs[:args.shortlist]
    prob = {name: {key: math.exp(value) for key, value in values.items()} for name, values in scores.items()}
    log(f'{len(prob["t5"]):,} monoT5 and {len(prob["jev"]):,} JEV pair scores, {len(shortlist):,} shortlisted topic-days')

    points = []
    for tid in sorted(topics):
        for day in sorted(qrels.qrels[tid]):
            for qid in sorted(qrels.eval_qids(tid, day)):
                judged = qrels.get_qid(tid, day, qid)
                relevant = {doc for doc, level in judged.items() if level > RelLevel.NOT_RELEVANT}
                points.append((tid, day, qid, relevant))
    relevant_per_question = collections.Counter()
    for tid, day, qid, relevant in points:
        relevant_per_question[(tid, qid)] += len(relevant)
    log(f'{len(points):,} judged question-days, {sum(1 for p in points if p[3]):,} with a relevant document, {sum(len(p[3]) for p in points):,} relevant documents')

    def busy(tid: str, qid: str) -> str:
        n = relevant_per_question[(tid, qid)]
        return 'quiet question (0-5 relevant in all)' if n <= 5 else 'middling (6-20)' if n <= 20 else 'busy (over 20)'

    def exposure(tid: str, day: str, doc: str) -> str:
        return 'seen by an assessor' if doc in seen[(tid, day)] else 'never seen'

    def pair(tid: str, day: str, doc: str, qid: str) -> tuple[float | None, float | None]:
        key = f'{tid}|{day}|{doc}|{qid}'
        return prob['t5'].get(key), prob['jev'].get(key)

    summary: dict = {}
    returned_sets: dict[str, set] = {}
    for label, run in runs.items():
        s = collections.Counter()
        returned = set()
        for tid, day, qid, relevant in points:
            docs = run.get((tid, day, qid), [])
            returned.update((tid, day, qid, doc) for doc in docs)
            listed = set(shortlist.get((tid, day), []))
            if not relevant:
                s['quiet question-days'] += 1
                if docs:
                    s['quiet: spoke (false-alarm days)'] += 1
                    s['quiet: documents returned'] += len(docs)
                else:
                    s['quiet: silent'] += 1
                continue
            s['answerable question-days'] += 1
            hits = [doc for doc in docs if doc in relevant]
            if not docs:
                s['answerable: silent (missed days)'] += 1
            elif hits:
                s['answerable: spoke, found at least one'] += 1
            else:
                s['answerable: spoke, found none'] += 1
            s['answerable: non-relevant documents returned'] += len(docs) - len(hits)
            s['relevant documents'] += len(relevant)
            s['relevant: found'] += len(hits)
            s['relevant: in the shortlist, blocked by a gate'] += len((relevant & listed) - set(hits))
            s['relevant: not in the shortlist (out of reach)'] += len(relevant - listed)
            for doc in docs:
                if doc not in relevant:
                    s[f'false alarm documents: {exposure(tid, day, doc)}'] += 1
        for tid, day, qid, relevant in points:
            if not relevant:
                for doc in run.get((tid, day, qid), []):
                    s[f'false alarm documents: {exposure(tid, day, doc)}'] += 1
        s['returned documents'] = sum(1 for t, d, q, doc in returned)
        s['false alarm documents'] = s['false alarm documents: seen by an assessor'] + s['false alarm documents: never seen']
        summary[label] = dict(s)
        returned_sets[label] = returned

    order = ['quiet question-days', 'quiet: silent', 'quiet: spoke (false-alarm days)', 'quiet: documents returned',
             'answerable question-days', 'answerable: spoke, found at least one', 'answerable: spoke, found none', 'answerable: silent (missed days)',
             'answerable: non-relevant documents returned', 'relevant documents', 'relevant: found', 'relevant: in the shortlist, blocked by a gate',
             'relevant: not in the shortlist (out of reach)', 'returned documents', 'false alarm documents', 'false alarm documents: seen by an assessor', 'false alarm documents: never seen']
    log('counts: ' + ' | '.join(labels))
    for key in order:
        log(f'  {key:55s} ' + '  '.join(f'{summary[label].get(key, 0):8,d}' for label in labels))

    point_relevant = {(tid, day, qid): relevant for tid, day, qid, relevant in points}
    reference = labels[0]
    changes: dict = {}
    for label in labels[1:]:
        gained = returned_sets[label] - returned_sets[reference]
        lost = returned_sets[reference] - returned_sets[label]
        both = returned_sets[label] & returned_sets[reference]
        missed = {(tid, day, qid, doc) for tid, day, qid, relevant in points for doc in relevant} - returned_sets[label] - returned_sets[reference]
        groups = {'relevant: found by both': [x for x in both if x[3] in point_relevant[x[:3]]],
                  f'relevant: found by {label} only': [x for x in gained if x[3] in point_relevant[x[:3]]],
                  f'relevant: found by {reference} only': [x for x in lost if x[3] in point_relevant[x[:3]]],
                  'relevant: missed by both, blocked by a gate': [x for x in missed if x[3] in shortlist.get(x[:2], [])],
                  'relevant: missed by both, not shortlisted': [x for x in missed if x[3] not in shortlist.get(x[:2], [])],
                  'false alarms: in both': [x for x in both if x[3] not in point_relevant[x[:3]]],
                  f'false alarms: {reference} only': [x for x in lost if x[3] not in point_relevant[x[:3]]],
                  f'false alarms: {label} only': [x for x in gained if x[3] not in point_relevant[x[:3]]]}
        cell = {}
        log(f'{label} against {reference}: what both return or miss, and what only one does')
        for name, items in groups.items():
            t5 = [v for x in items for v in [pair(x[0], x[1], x[3], x[2])[0]] if v is not None]
            jev = [v for x in items for v in [pair(x[0], x[1], x[3], x[2])[1]] if v is not None]
            by_busy = collections.Counter(busy(x[0], x[2]) for x in items)
            by_topic = collections.Counter(x[0] for x in items)
            on_quiet_days = sum(1 for x in items if not point_relevant[x[:3]])
            by_exposure = collections.Counter(exposure(x[0], x[1], x[3]) for x in items)
            near_zero_t5 = sum(1 for v in t5 if v < 0.01)
            cell[name] = {'count': len(items), 'monoT5 median': median(t5), 'JEV median': median(jev), 'monoT5 below .01': near_zero_t5,
                          'on quiet question-days': on_quiet_days, 'by question': dict(by_busy), 'by topic': dict(sorted(by_topic.items())), 'by exposure': dict(by_exposure)}
            log(f"  {name:45s} {len(items):5,d}  monoT5 median {median(t5)}, JEV median {median(jev)}, monoT5 < .01 on {near_zero_t5}; on quiet question-days {on_quiet_days}")
            log(f"  {'':45s}        by question: {dict(sorted(by_busy.items()))}")
            log(f"  {'':45s}        by topic: {dict(sorted(by_topic.items()))}")
            if name.startswith('false'):
                log(f"  {'':45s}        by exposure: {dict(by_exposure)}")
        days = {}
        for kind, test in (('quiet', lambda r: not r), ('answerable', lambda r: bool(r))):
            for tid, day, qid, relevant in points:
                if not test(relevant):
                    continue
                a, b = bool(runs[reference].get((tid, day, qid))), bool(runs[label].get((tid, day, qid)))
                if a != b:
                    days[f'{kind} days: {"silenced" if a else "now speaking"}'] = days.get(f'{kind} days: {"silenced" if a else "now speaking"}', 0) + 1
        cell['question-days that change'] = days
        log(f'  question-days that change: {days}')
        changes[label] = cell

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'runs': dict(spec.partition('=')[::2] for spec in args.runs), 'counts': summary, 'changes': changes}, indent=1))
    log(f'wrote {args.out}')


if __name__ == '__main__':
    main()
