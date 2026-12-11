import argparse
import bisect
import collections
import glob
import json
import math
import sqlite3
import statistics
import sys
import tempfile
import time
from pathlib import Path

from hons.scripts.gate_sweep import SETS, SOURCES, TEST_SPLIT, history_fire
from hons.scripts.score import DEFAULT_SCORER

GRADE_NAMES = {0.0: 'not_relevant', 1.0: 'awareness', 5.0: 'assessment', 20.0: 'action'}
BANDS = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.01]


def auc(positive: list[float], negative: list[float]) -> float | None:
    if not positive or not negative:
        return None
    ordered = sorted(negative)
    wins = 0.0
    for value in positive:
        below = bisect.bisect_left(ordered, value)
        ties = bisect.bisect_right(ordered, value) - below
        wins += below + ties / 2
    return wins / (len(positive) * len(negative))


def band_of(value: float) -> str:
    for low, high in zip(BANDS, BANDS[1:]):
        if low <= value < high:
            return f'{low:.2f}-{min(high, 1.0):.2f}'
    return 'below 0'


def design_records(qrels: Path, db_path: Path, topic_quantile: float, window: int, question_warmup: int, topic_warmup: int, log, scores: dict[str, dict[str, float]] | None = None) -> dict:
    tuning = set(json.load(open(TEST_SPLIT))['tuning'])
    topics = {t['tid']: t for t in (json.loads(line) for line in open(SETS['test']['topics']) if line.strip()) if t['tid'] in tuning}
    questions = {tid: [q['qid'] for q in topic['questions']] for tid, topic in topics.items()}
    db = sqlite3.connect(db_path)
    all_days = [row[0] for row in db.execute('select distinct day from documents order by day')]
    db.close()

    pair: dict[str, dict[str, float]] = {}
    shortlist: dict[tuple[str, str], list[str]] = {}
    series: dict[str, dict[str, list[float]]] = {}
    for name in ('t5:lq', 'jev:lq'):
        pair[name] = {}
        for path in sorted(p for pattern in SOURCES['test'][name] for p in glob.glob(pattern)):
            data = json.load(open(path))
            pair[name].update({key: value for key, value in data['scores'].items() if key.split('|', 1)[0] in topics})
            for key, docs in data['shortlist'].items():
                tid, day = key.split('|')
                if tid in topics:
                    shortlist[(tid, day)] = docs[:5]
            for tid, by_day in data.get('series', {}).items():
                if tid in topics:
                    series.setdefault(tid, {}).update(by_day)
        if scores and name in scores:
            missing = [key for key in pair[name] if key not in scores[name]]
            if missing:
                raise SystemExit(f'{len(missing)} {name} pairs have no replacement score, for example {missing[:3]}')
            pair[name] = {key: scores[name][key] for key in pair[name]}
    mix = {key: math.log((math.exp(value) + math.exp(pair['jev:lq'][key])) / 2) for key, value in pair['t5:lq'].items() if key in pair['jev:lq']}
    log(f'{len(topics)} topics, {len(mix):,} mix pair scores, {len(shortlist):,} shortlisted topic-days')

    sys.path.insert(0, str(DEFAULT_SCORER))
    from cdet_scorer.measures import Qrels, has_relevant, RelLevel
    tmp = Path(tempfile.mkdtemp(prefix='gate_separability_'))
    qrels_path = tmp / 'qrels.txt'
    qrels_path.write_text('\n'.join(line for line in qrels.read_text().splitlines() if line.split(' ', 1)[0] in topics) + '\n')
    judged = Qrels(str(qrels_path), topics)

    gap = {tid: [(day, (s[0] - s[9]) if len(s) > 9 else 0.0) for day in all_days for s in [series[tid].get(day) or [0.0]]] for tid in topics}
    topic_open = {tid: history_fire(gap[tid], 'quantile', topic_quantile, window, topic_warmup, True) for tid in topics}

    records = []
    for tid in topics:
        for qid in questions[tid]:
            recent: collections.deque = collections.deque()
            ranked: list[float] = []
            for day in all_days:
                docs = shortlist.get((tid, day), [])
                values = {doc: mix[f'{tid}|{day}|{doc}|{qid}'] for doc in docs if f'{tid}|{day}|{doc}|{qid}' in mix}
                if qid in judged.eval_qids(tid, day) and values:
                    rels = judged.get_qid(tid, day, qid)
                    answerable = has_relevant(rels)
                    warm = len(recent) < question_warmup
                    if not warm:
                        median = statistics.median(recent)
                        spread = 1.4826 * statistics.median(abs(x - median) for x in recent) or 1e-9
                    for doc, value in values.items():
                        key = f'{tid}|{day}|{doc}|{qid}'
                        records.append({'tid': tid, 'qid': qid, 'day': day, 'doc': doc, 'answerable': answerable, 'rank': docs.index(doc) + 1,
                                        'grade': GRADE_NAMES.get(float(rels[doc]), str(float(rels[doc]))) if doc in rels else 'unjudged',
                                        't5': math.exp(pair['t5:lq'][key]), 'jev': math.exp(pair['jev:lq'][key]),
                                        'relevant': rels.get(doc, RelLevel.UNJUDGED) > RelLevel.NOT_RELEVANT,
                                        'topic_open': day in topic_open[tid], 'warm': warm, 'probability': math.exp(value),
                                        'share': None if warm else bisect.bisect_left(ranked, value) / len(recent),
                                        'z': None if warm else (value - median) / spread})
                if values:
                    best = max(values.values())
                    recent.append(best)
                    bisect.insort(ranked, best)
                    if len(recent) > window:
                        del ranked[bisect.bisect_left(ranked, recent.popleft())]
    total_relevant = sum(len([d for d, rl in judged.get_qid(tid, day, qid).items() if rl > RelLevel.NOT_RELEVANT])
                         for tid in topics for day in judged.qrels[tid] for qid in judged.eval_qids(tid, day))
    log(f'{len(records):,} shortlisted pairs on judged question-days; {sum(r["relevant"] for r in records)} relevant of {total_relevant} judged relevant')
    return {'topics': topics, 'questions': questions, 'all_days': all_days, 'shortlist': shortlist, 'pair': pair, 'judged': judged,
            'records': records, 'total_relevant': total_relevant, 'RelLevel': RelLevel}


def main() -> None:
    parser = argparse.ArgumentParser(description='Where the per-document question gate loses relevant documents, on the official qrels of the test tuning topics: every shortlisted (document, question) pair on a judged question-day is placed on the gate\'s own scale (the share of the question\'s last daily best scores it beats, and its robust z against them), then the quantile and MAD gates are compared at matched abstention and the relevant and non-relevant pairs are counted by band')
    parser.add_argument('--qrels', type=Path, default=Path('ignored/cd2026-qrels.txt'))
    parser.add_argument('--db', type=Path, default=Path('docs.db'))
    parser.add_argument('--topic-quantile', type=float, default=0.6, help='history quantile of the BM25 gap topic gate')
    parser.add_argument('--pairs', nargs='+', default=['0.8:1.25', '0.9:2.25'], help='quantile:MAD settings to compare, chosen at matched abstention from the design sweep')
    parser.add_argument('--window', type=int, default=60)
    parser.add_argument('--question-warmup', type=int, default=20)
    parser.add_argument('--topic-warmup', type=int, default=30)
    parser.add_argument('--out', type=Path, default=Path('docs/tuning_results/gate_separability_official.json'))
    parser.add_argument('--examples-quantile', type=float, default=0.8, help='question quantile at which the false alarms and misses are listed')
    parser.add_argument('--examples-out', type=Path, default=Path('docs/tuning_results/gate_examples_official.json'), help='every false alarm (non-relevant pair that passes) and miss (relevant pair that reaches the question gate and fails) at --examples-quantile, with question text, document excerpt and scores')
    parser.add_argument('--excerpt', type=int, default=400, help='characters of document text in each example')
    args = parser.parse_args()
    began = time.monotonic()

    def log(message: str) -> None:
        print(f'[{time.monotonic() - began:6.0f}s] {message}', flush=True)

    built = design_records(args.qrels, args.db, args.topic_quantile, args.window, args.question_warmup, args.topic_warmup, log)
    topics, judged, records, total_relevant, RelLevel = built['topics'], built['judged'], built['records'], built['total_relevant'], built['RelLevel']

    scored = [r for r in records if not r['warm']]
    open_scored = [r for r in scored if r['topic_open']]
    out: dict = {'settings': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, 'total_relevant': total_relevant}

    where = collections.Counter()
    for r in records:
        if r['relevant']:
            where['warm-up' if r['warm'] else 'topic gate closed' if not r['topic_open'] else 'reaches the question gate'] += 1
    where['not in the shortlist'] = total_relevant - sum(r['relevant'] for r in records)
    out['relevant_by_stage'] = dict(where)
    log('relevant documents by stage: ' + ', '.join(f'{k} {v}' for k, v in where.items()))

    def split(rows, key):
        relevant = [r[key] for r in rows if r['relevant']]
        same_day = [r[key] for r in rows if not r['relevant'] and r['answerable']]
        quiet = [r[key] for r in rows if not r['answerable']]
        return relevant, same_day, quiet

    separation = {}
    for key in ('probability', 'share', 'z'):
        relevant, same_day, quiet = split(scored, key)
        separation[key] = {'auc_vs_non_relevant_same_question_day': auc(relevant, same_day), 'auc_vs_quiet_question_days': auc(relevant, quiet),
                           'auc_vs_all_non_relevant': auc(relevant, same_day + quiet),
                           'median_relevant': statistics.median(relevant), 'median_non_relevant_same_day': statistics.median(same_day), 'median_quiet': statistics.median(quiet)}
        log(f"{key:11s} AUC relevant vs non-relevant on the same question-day {separation[key]['auc_vs_non_relevant_same_question_day']:.3f}, "
            f"vs pairs on quiet question-days {separation[key]['auc_vs_quiet_question_days']:.3f}, vs all {separation[key]['auc_vs_all_non_relevant']:.3f}")
    out['separation'] = separation

    bands = collections.OrderedDict((band_of(low + 1e-9), {'relevant': 0, 'non_relevant_answerable_day': 0, 'quiet_day': 0}) for low in BANDS[:-1])
    for r in open_scored:
        cell = bands[band_of(r['share'])]
        cell['relevant' if r['relevant'] else 'non_relevant_answerable_day' if r['answerable'] else 'quiet_day'] += 1
    for name, cell in bands.items():
        total = sum(cell.values())
        cell['precision'] = cell['relevant'] / total if total else None
        log(f"  share {name}: {cell['relevant']:5d} relevant, {cell['non_relevant_answerable_day']:6d} non-relevant on answerable days, {cell['quiet_day']:6d} on quiet days, precision {cell['precision'] or 0:.3f}")
    out['bands_topic_open'] = bands

    comparisons = []
    for spec in args.pairs:
        q, m = (float(x) for x in spec.split(':'))
        by_quantile = {(r['tid'], r['qid'], r['day'], r['doc']) for r in open_scored if r['share'] > q}
        by_mad = {(r['tid'], r['qid'], r['day'], r['doc']) for r in open_scored if r['z'] > m}
        relevant = {(r['tid'], r['qid'], r['day'], r['doc']) for r in open_scored if r['relevant']}
        speak_q = {k[:3] for k in by_quantile}
        speak_m = {k[:3] for k in by_mad}
        row = {'quantile': q, 'mad': m, 'returned_quantile': len(by_quantile), 'returned_mad': len(by_mad), 'both': len(by_quantile & by_mad),
               'only_quantile': len(by_quantile - by_mad), 'only_mad': len(by_mad - by_quantile),
               'relevant_quantile': len(by_quantile & relevant), 'relevant_mad': len(by_mad & relevant),
               'relevant_only_quantile': len((by_quantile - by_mad) & relevant), 'relevant_only_mad': len((by_mad - by_quantile) & relevant),
               'question_days_speaking_quantile': len(speak_q), 'question_days_speaking_mad': len(speak_m), 'question_days_both': len(speak_q & speak_m),
               'jaccard': len(by_quantile & by_mad) / max(1, len(by_quantile | by_mad))}
        comparisons.append(row)
        log(f"quantile {q} vs MAD {m}: returned {row['returned_quantile']} / {row['returned_mad']}, both {row['both']} (Jaccard {row['jaccard']:.2f}), "
            f"only quantile {row['only_quantile']} ({row['relevant_only_quantile']} relevant), only MAD {row['only_mad']} ({row['relevant_only_mad']} relevant); "
            f"speaking question-days {row['question_days_speaking_quantile']} / {row['question_days_speaking_mad']}, both {row['question_days_both']}")
        missed = [r for r in open_scored if r['relevant'] and r['share'] <= q]
        missed_bands = collections.Counter(band_of(r['share']) for r in missed)
        row['missed_relevant_by_share'] = dict(sorted(missed_bands.items()))
        row['missed_relevant_probability_median'] = statistics.median(r['probability'] for r in missed) if missed else None
        passed_non = [r for r in open_scored if not r['relevant'] and r['share'] > q]
        row['passed_non_relevant_probability_median'] = statistics.median(r['probability'] for r in passed_non) if passed_non else None
        log(f"  quantile {q} misses {len(missed)} relevant that reach it: by share " + ', '.join(f'{k} {v}' for k, v in sorted(missed_bands.items()))
            + f"; median probability missed relevant {row['missed_relevant_probability_median']:.3f}, passed non-relevant {row['passed_non_relevant_probability_median']:.3f}")
    out['quantile_vs_mad'] = comparisons
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    log(f'wrote {args.out}')

    q = args.examples_quantile
    question_text = {(tid, qq['qid']): qq['question'] for tid, topic in topics.items() for qq in topic['questions']}
    day_rows = collections.defaultdict(list)
    for r in open_scored:
        day_rows[(r['tid'], r['qid'], r['day'])].append(r)
    relevant_for = collections.defaultdict(list)
    for tid in topics:
        for day in judged.qrels[tid]:
            for qid in judged.eval_qids(tid, day):
                for doc, rl in judged.get_qid(tid, day, qid).items():
                    if rl > RelLevel.NOT_RELEVANT:
                        relevant_for[(tid, day, doc)].append({'qid': qid, 'question': question_text.get((tid, qid)), 'grade': GRADE_NAMES.get(float(rl), str(float(rl)))})
    db = sqlite3.connect(args.db)
    excerpts: dict[str, str] = {}

    def excerpt(doc: str) -> str:
        if doc not in excerpts:
            row = db.execute('select text from documents where id=?', (doc,)).fetchone()
            excerpts[doc] = ' '.join((row[0] if row else '').split())[:args.excerpt]
        return excerpts[doc]

    def example(r: dict) -> dict:
        others = [x for x in relevant_for.get((r['tid'], r['day'], r['doc']), []) if x['qid'] != r['qid']]
        siblings = sorted(day_rows[(r['tid'], r['qid'], r['day'])], key=lambda x: -x['share'])
        return {'topic': r['tid'], 'label': topics[r['tid']]['label'], 'day': r['day'], 'qid': r['qid'], 'question': question_text[(r['tid'], r['qid'])],
                'doc': r['doc'], 'topic_rank': r['rank'], 'grade': r['grade'], 'question_day': 'answerable' if r['answerable'] else 'quiet',
                'mix': round(r['probability'], 4), 'monot5': round(r['t5'], 4), 'jev': round(r['jev'], 4),
                'share_of_history': round(r['share'], 3), 'z': round(r['z'], 2),
                'relevant_to_other_questions_that_day': others,
                'same_question_day': [{'doc': x['doc'], 'topic_rank': x['rank'], 'grade': x['grade'], 'mix': round(x['probability'], 4),
                                       'share_of_history': round(x['share'], 3), 'passes': x['share'] > q} for x in siblings if x['doc'] != r['doc']],
                'excerpt': excerpt(r['doc'])}

    false_alarms = sorted((r for r in open_scored if not r['relevant'] and r['share'] > q), key=lambda r: -r['probability'])
    misses = sorted((r for r in open_scored if r['relevant'] and r['share'] <= q), key=lambda r: r['probability'])
    summary = {
        'false_alarms': len(false_alarms),
        'false_alarms_on_quiet_question_days': sum(not r['answerable'] for r in false_alarms),
        'false_alarms_relevant_to_another_question_that_day': sum(bool([x for x in relevant_for.get((r['tid'], r['day'], r['doc']), []) if x['qid'] != r['qid']]) for r in false_alarms),
        'false_alarms_judged_not_relevant': sum(r['grade'] == 'not_relevant' for r in false_alarms),
        'false_alarms_unjudged': sum(r['grade'] == 'unjudged' for r in false_alarms),
        'misses': len(misses),
        'misses_relevant_to_another_question_that_day': sum(bool([x for x in relevant_for.get((r['tid'], r['day'], r['doc']), []) if x['qid'] != r['qid']]) for r in misses),
        'misses_by_grade': dict(collections.Counter(r['grade'] for r in misses)),
        'misses_by_topic': dict(collections.Counter(r['tid'] for r in misses)),
        'false_alarms_by_topic': dict(collections.Counter(r['tid'] for r in false_alarms)),
    }
    args.examples_out.write_text(json.dumps({'settings': {'design': 'BM25 gap topic gate at history quantile ' + str(args.topic_quantile) + ', per-document mix question gate', 'question_quantile': q,
                                                          'qrels': str(args.qrels), 'scope': 'topic gate open, after both warm-ups, judged question-days of the 6 test tuning topics',
                                                          'false_alarms': 'non-relevant (judged not relevant or unjudged) pairs that pass, by mix probability, highest first',
                                                          'misses': 'relevant pairs that reach the question gate and fail it, by mix probability, lowest first'},
                                             'summary': summary, 'false_alarms': [example(r) for r in false_alarms], 'misses': [example(r) for r in misses]}, indent=1))
    log(f'wrote {args.examples_out}: ' + ', '.join(f'{k} {v}' for k, v in summary.items()))


if __name__ == '__main__':
    main()
