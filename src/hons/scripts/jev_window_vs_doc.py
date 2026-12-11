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
from hons.scripts.score_by_class import auc

SOURCES = {'window': 'runs/t6_j9_lq_p*/pair_scores.json', 'document': 'runs/jd_j9_lq_p*/pair_scores.json'}


def main() -> None:
    parser = argparse.ArgumentParser(description='JEV on 200-word windows against JEV on whole documents, pair by pair: by label, by topic, and on the true and false positives and negatives of gate runs')
    parser.add_argument('--runs', nargs='*', default=[], metavar='LABEL=PATH', help='run files from gate_sweep --keep-runs; outcomes are taken from them, with the first as the reference for shared groups')
    parser.add_argument('--qrels', type=Path, default=Path('ignored/cd2026-qrels.txt'))
    parser.add_argument('--topics', type=Path, default=Path('ignored/cd2026-test-topics.jsonl.jsonl'))
    parser.add_argument('--scorer', type=Path, default=DEFAULT_SCORER)
    parser.add_argument('--shortlist', type=int, default=5)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    began = time.monotonic()

    def log(message: str) -> None:
        print(f'[{time.monotonic() - began:5.0f}s] {message}', flush=True)

    prob: dict[str, dict[str, float]] = {}
    shortlist: dict[tuple[str, str], list[str]] = {}
    for name, pattern in SOURCES.items():
        prob[name] = {}
        for path in sorted(glob.glob(pattern)):
            data = json.load(open(path))
            prob[name].update({key: math.exp(value) for key, value in data['scores'].items()})
            for key, docs in data['shortlist'].items():
                tid, day = key.split('|')
                shortlist[(tid, day)] = docs[:args.shortlist]
    keys = sorted(set(prob['window']) & set(prob['document']))
    log(f'{len(keys):,} pairs scored both ways ({len(prob["window"]):,} windowed, {len(prob["document"]):,} whole-document)')

    by_question: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for key in keys:
        tid, _, _, qid = key.split('|')
        by_question[(tid, qid)].append(key)
    percentile: dict[str, dict[str, float]] = {name: {} for name in SOURCES}
    for members in by_question.values():
        for name in SOURCES:
            values = np.array([prob[name][k] for k in members])
            order = values.argsort(kind='mergesort')
            ranks = np.empty(len(values))
            ranks[order] = np.arange(len(values))
            for k, r in zip(members, ranks / max(1, len(values) - 1)):
                percentile[name][k] = float(r)
    w = np.array([prob['window'][k] for k in keys]); d = np.array([prob['document'][k] for k in keys])
    rw = np.array([percentile['window'][k] for k in keys]); rd = np.array([percentile['document'][k] for k in keys])
    log(f'all pairs: median window {np.median(w):.3f}, document {np.median(d):.3f}; document higher on {np.mean(d > w):.1%}; '
        f'Pearson {np.corrcoef(w, d)[0, 1]:.3f}; rank correlation within question {np.corrcoef(rw, rd)[0, 1]:.3f}')

    run_topics = {k.split('|')[0] for k in keys}
    topics = {t['tid']: t for line in open(args.topics) for t in [json.loads(line)] if t['tid'] in run_topics}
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
                    if key in prob['window'] and key in prob['document']:
                        relevant = judged.get(doc, RelLevel.UNJUDGED) > RelLevel.NOT_RELEVANT
                        pairs.append({'key': key, 'tid': tid, 'day': day, 'qid': qid, 'doc': doc, 'relevant': relevant,
                                      'label': 'relevant' if relevant else 'seen, not relevant' if doc in seen[(tid, day)] else 'never seen'})
    log(f'{len(pairs):,} shortlisted pairs on judged question-days, {sum(p["relevant"] for p in pairs):,} relevant')

    def describe(rows: list[dict]) -> dict:
        if not rows:
            return {'n': 0}
        ks = [r['key'] for r in rows]
        a = np.array([prob['window'][k] for k in ks]); b = np.array([prob['document'][k] for k in ks])
        pa = np.array([percentile['window'][k] for k in ks]); pb = np.array([percentile['document'][k] for k in ks])
        return {'n': len(rows), 'window median': float(np.median(a)), 'document median': float(np.median(b)), 'document higher': float(np.mean(b > a)),
                'window percentile median': float(np.median(pa)), 'document percentile median': float(np.median(pb)), 'percentile up': float(np.mean(pb > pa))}

    def show(name: str, cell: dict) -> str:
        if not cell['n']:
            return f'{name} none'
        return (f"{name} {cell['n']:6,d}: score {cell['window median']:.3f} -> {cell['document median']:.3f} (higher on {cell['document higher']:.0%}), "
                f"percentile in question {cell['window percentile median']:.2f} -> {cell['document percentile median']:.2f} (up on {cell['percentile up']:.0%})")

    out: dict = {'labels': {}, 'auc': {}, 'runs': {}}
    log('by label (window -> whole document)')
    for tid in sorted(topics) + ['all']:
        rows = [p for p in pairs if tid == 'all' or p['tid'] == tid]
        out['labels'][tid] = {label: describe([p for p in rows if p['label'] == label]) for label in ('relevant', 'seen, not relevant', 'never seen')}
        cell = {}
        for name in SOURCES:
            rel = [prob[name][p['key']] for p in rows if p['relevant']]
            seen_nr = [prob[name][p['key']] for p in rows if p['label'] == 'seen, not relevant']
            all_nr = [prob[name][p['key']] for p in rows if not p['relevant']]
            cell[name] = {'vs seen': auc(rel, seen_nr), 'vs all non-relevant': auc(rel, all_nr)}
        out['auc'][tid] = cell
        log(f"  {tid:11s} AUC relevant vs seen-not-relevant {cell['window']['vs seen']:.3f} -> {cell['document']['vs seen']:.3f}; "
            f"vs all non-relevant {cell['window']['vs all non-relevant']:.3f} -> {cell['document']['vs all non-relevant']:.3f}")
        for label, c in out['labels'][tid].items():
            log('      ' + show(label, c))

    runs = {}
    for spec in args.runs:
        label, _, path = spec.partition('=')
        runs[label] = load_run(Path(path))
    outcome = {}
    for label, run in runs.items():
        groups = {'TP': [], 'FP': [], 'FN': [], 'TN': []}
        for p in pairs:
            hit = p['doc'] in run.get((p['tid'], p['day'], p['qid']), [])
            groups['TP' if hit and p['relevant'] else 'FP' if hit else 'FN' if p['relevant'] else 'TN'].append(p)
        outcome[label] = groups
        out['runs'][label] = {name: describe(rows) for name, rows in groups.items()}
        log(f'{label}: outcomes (window -> whole document)')
        for name, rows in groups.items():
            log('  ' + show(name, describe(rows)))
        fn = [prob['document'][p['key']] for p in groups['FN']]; fp = [prob['document'][p['key']] for p in groups['FP']]
        fn_w = [prob['window'][p['key']] for p in groups['FN']]; fp_w = [prob['window'][p['key']] for p in groups['FP']]
        log(f'  AUC of its misses against its false positives (above .5 means misses score higher): window {auc(fn_w, fp_w):.3f} -> document {auc(fn, fp):.3f}')
        out['runs'][label]['auc FN vs FP'] = {'window': auc(fn_w, fp_w), 'document': auc(fn, fp)}
    if len(runs) >= 2:
        first, second = list(outcome)[:2]
        ids = lambda rows: {p['key'] for p in rows}
        shared = {'FP in both': ids(outcome[first]['FP']) & ids(outcome[second]['FP']), 'FN in both': ids(outcome[first]['FN']) & ids(outcome[second]['FN']),
                  f'FP in {first} only': ids(outcome[first]['FP']) - ids(outcome[second]['FP']), f'FP in {second} only': ids(outcome[second]['FP']) - ids(outcome[first]['FP']),
                  f'FN in {first} only': ids(outcome[first]['FN']) - ids(outcome[second]['FN']), f'FN in {second} only': ids(outcome[second]['FN']) - ids(outcome[first]['FN'])}
        index = {p['key']: p for p in pairs}
        out['shared'] = {}
        log(f'groups across {first} and {second} (window -> whole document)')
        for name, members in shared.items():
            rows = [index[k] for k in members]
            out['shared'][name] = describe(rows)
            log('  ' + show(name, out['shared'][name]))
            if name == 'FN in both':
                by_topic = collections.defaultdict(list)
                for r in rows:
                    by_topic[r['tid']].append(r)
                for tid, rs in sorted(by_topic.items()):
                    log('      ' + show(tid, describe(rs)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    log(f'wrote {args.out}')


if __name__ == '__main__':
    main()
