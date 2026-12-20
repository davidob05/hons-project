import argparse
import bisect
import collections
import csv
import glob
import hashlib
import json
import math
import multiprocessing
import pickle
import re
import sqlite3
import sys
import statistics
import tempfile
import time
from pathlib import Path

from hons.scripts.score import DEFAULT_SCORER, days_of, load_judgments, number, score, summarise
from hons.scripts.topic_pairs import loose_gate_days
from hons.scripts.topic_system import DayIndex

SOURCES = {
    'all': {'t5:lq': ['runs/gx_ad_t5_lq/pair_scores.json'], 't5:q': ['runs/gx_ad_t5_q/pair_scores.json'],
            'jev:lq': ['runs/gx_ad_j9_lq/pair_scores.json'], 'jev:q': ['runs/gx_ad_j9_q/pair_scores.json']},
    'loose': {'t5:lq': ['runs/gx_tg_001_lq/pair_scores.json', 'runs/gx_tg_002_lq/pair_scores.json'],
              't5:q': ['runs/gx_tg_001_q/pair_scores.json', 'runs/gx_tg_002_q/pair_scores.json'],
              'jev:lq': ['runs/gx_tgl9_lq/pair_scores.json'], 'jev:q': ['runs/gx_tgl9_q/pair_scores.json']},
    'test': {'t5:lq': ['runs/t6_t5_lq_p*/pair_scores.json'], 't5:q': ['runs/t6_t5_q_p*/pair_scores.json'],
             'jev:lq': ['runs/t6_j9_lq_p*/pair_scores.json'], 'jev:q': ['runs/t6_j9_q_p*/pair_scores.json']},
    'heldout': {'t5:lq': ['runs/t10k_t5_lq_heldout/pair_scores.json'], 'jev:lq': ['runs/jh_j9_lq_p*/pair_scores.json']},
}
MIXES = {f'{combo}:{template}': (f't5:{template}', f'jev:{template}') for combo in ('mix', 'min', 'geo', 'and', 'soft') for template in ('lq', 'q')}
COMBINE = {'mix': lambda a, b: math.log((math.exp(a) + math.exp(b)) / 2), 'min': min, 'geo': lambda a, b: (a + b) / 2, 'and': lambda a, b: b, 'soft': lambda a, b: b}
COMBINED = {'mix': 'the mean of the probabilities', 'min': 'the smaller probability', 'geo': 'the geometric mean of the probabilities',
            'and': 'JEV, each document returned only if monoT5 also passes the rule against its own history',
            'soft': 'JEV, each document returned if the mean of its JEV and monoT5 ranks in their histories passes the quantile'}
SETS = {
    'dev': {'topics': Path('data/dev-topics-all-docs.jsonl'), 'judgments': [Path('data/dev-topics-all-docs.jsonl'), Path('data/silver-judgments.jsonl')],
            'base_run': 'bm25_doc_both'},
    'test': {'topics': Path('ignored/cd2026-test-topics-all-docs.jsonl.jsonl'), 'judgments': [Path('ignored/cd2026-test-topics-all-docs.jsonl.jsonl')],
             'base_run': 'test_bm25', 'only': 'tuning'},
    'heldout': {'topics': Path('ignored/cd2026-test-topics-all-docs.jsonl.jsonl'), 'judgments': [Path('ignored/cd2026-test-topics-all-docs.jsonl.jsonl')],
                'base_run': 'test_bm25', 'only': 'held_out'},
}
TEST_SPLIT = Path('docs/test_split.json')
QUANTILES = [None] + [round(0.05 * i, 2) for i in range(20)] + [0.975, 0.99]
MADS = [None] + [round(-3 + 0.25 * i, 2) for i in range(37)]
FIXED = [None] + [round(0.025 * i, 3) for i in range(1, 40)] + [0.99, 0.995]
FRACTIONS = [None] + [round(1 - 0.05 * i, 2) for i in range(1, 21)]
MARGINS = [None, 10.0, 8.0, 7.0, 6.0, 5.0, 4.5, 4.0, 3.5, 3.0, 2.5, 2.0, 1.75, 1.5, 1.25, 1.0, 0.75, 0.5, 0.25, 0.1, 0.0]

PER_TOPIC = {"recip_rank'": 'rr', "ap'": 'ap', "ndcg'": 'ndcg', "rbp'(p=0.8)": 'rbp', 'abstention': 'abstention'}
FIELDS = ['stage', 'base', 'level', 'signal', 'rule', 'param', 'threshold', 'uncovered', 'abstention', 'noise', 'rr', 'ap', 'ndcg', 'rbp', 'found', 'returned']

STATE: dict = {}


def point_key(row: dict) -> tuple:
    return (row['stage'], row['base'], row['signal'], row['rule'], row['param'])


def read_point(row: dict) -> dict:
    number = lambda text: None if text in ('', 'None') else float(text)
    out = {name: row[name] for name in ('stage', 'base', 'level', 'signal', 'rule')}
    out['param'] = None if row['param'] == 'open' else float(row['param'])
    out['threshold'] = number(row['threshold'])
    out['uncovered'] = int(row['uncovered'])
    out.update({name: number(row[name]) for name in FIELDS[8:] + ['returned_judged', 'abstention_condensed'] if name in row})
    return out


def history_fire(values: list[tuple[str, float]], rule: str, param: float | None, window: int, warmup: int, open_warmup: bool) -> set[str]:
    if param is None:
        return {day for day, _ in values}
    recent: collections.deque = collections.deque(maxlen=window)
    fired = set()
    for day, value in values:
        if len(recent) < warmup:
            if open_warmup:
                fired.add(day)
        elif rule == 'quantile':
            if sum(1 for x in recent if x < value) / len(recent) > param:
                fired.add(day)
        else:
            median = statistics.median(recent)
            spread = 1.4826 * statistics.median(abs(x - median) for x in recent) or 1e-9
            if (value - median) / spread > param:
                fired.add(day)
        recent.append(value)
    return fired


def history_pass(values: list[tuple[str, float]], doc_values: dict[str, dict[str, float]], rule: str, param: float | None,
                 window: int, warmup: int, open_warmup: bool, warm_docs) -> dict[str, list[str]]:
    if param is None:
        return {day: list(doc_values[day]) for day, _ in values}
    recent: collections.deque = collections.deque()
    ranked: list[float] = []
    passed = {}
    for day, value in values:
        if len(recent) < warmup:
            if open_warmup:
                passed[day] = warm_docs(day)
        else:
            if rule == 'quantile':
                keep = [doc for doc, v in doc_values[day].items() if bisect.bisect_left(ranked, v) / len(recent) > param]
            else:
                median = statistics.median(recent)
                spread = 1.4826 * statistics.median(abs(x - median) for x in recent) or 1e-9
                keep = [doc for doc, v in doc_values[day].items() if (v - median) / spread > param]
            if keep:
                passed[day] = keep
        recent.append(value)
        bisect.insort(ranked, value)
        if len(recent) > window:
            del ranked[bisect.bisect_left(ranked, recent.popleft())]
    return passed


def pooled_pass(values: list[tuple[str, float]], pooled_by_day: dict[str, list[float]], doc_values: dict[str, dict[str, float]], mode: str, param: float | None,
                window: int, warmup: int, open_warmup: bool, warm_docs) -> dict[str, list[str]]:
    if param is None:
        return {day: list(doc_values[day]) for day, _ in values}
    weight = float(mode.split(':')[1]) if mode.startswith('blend:') else None
    recent: collections.deque = collections.deque()
    ranked: list[float] = []
    pooled_recent: collections.deque = collections.deque()
    pooled_ranked: list[float] = []
    passed = {}
    for day, value in values:
        if len(recent) < warmup:
            if open_warmup:
                passed[day] = warm_docs(day)
        else:
            keep = []
            for doc, v in doc_values[day].items():
                own = bisect.bisect_left(ranked, v) / len(ranked)
                pooled = bisect.bisect_left(pooled_ranked, v) / len(pooled_ranked)
                if mode == 'pooled':
                    ok = pooled > param
                elif mode == 'floor':
                    ok = own > param and pooled > param
                else:
                    ok = weight * own + (1 - weight) * pooled > param
                if ok:
                    keep.append(doc)
            if keep:
                passed[day] = keep
        recent.append(value)
        bisect.insort(ranked, value)
        pooled_recent.append(pooled_by_day[day])
        for x in pooled_by_day[day]:
            bisect.insort(pooled_ranked, x)
        if len(recent) > window:
            del ranked[bisect.bisect_left(ranked, recent.popleft())]
            for x in pooled_recent.popleft():
                del pooled_ranked[bisect.bisect_left(pooled_ranked, x)]
    return passed


def history_ranks(values: list[tuple[str, float]], pooled_by_day: dict[str, list[float]] | None, doc_values: dict[str, dict[str, float]], mode: str,
                  window: int, warmup: int) -> dict[str, dict[str, float] | None]:
    weight = float(mode.split(':')[1]) if mode.startswith('blend:') else None
    recent: collections.deque = collections.deque()
    ranked: list[float] = []
    pooled_recent: collections.deque = collections.deque()
    pooled_ranked: list[float] = []
    out: dict[str, dict[str, float] | None] = {}
    for day, value in values:
        if len(recent) < warmup:
            out[day] = None
        else:
            ranks = {}
            for doc, v in doc_values[day].items():
                own = bisect.bisect_left(ranked, v) / len(ranked)
                if mode == 'own':
                    ranks[doc] = own
                    continue
                pooled = bisect.bisect_left(pooled_ranked, v) / len(pooled_ranked)
                ranks[doc] = pooled if mode == 'pooled' else min(own, pooled) if mode == 'floor' else weight * own + (1 - weight) * pooled
            out[day] = ranks
        recent.append(value)
        bisect.insort(ranked, value)
        if mode != 'own':
            pooled_recent.append(pooled_by_day[day])
            for x in pooled_by_day[day]:
                bisect.insort(pooled_ranked, x)
        if len(recent) > window:
            del ranked[bisect.bisect_left(ranked, recent.popleft())]
            if mode != 'own':
                for x in pooled_recent.popleft():
                    del pooled_ranked[bisect.bisect_left(pooled_ranked, x)]
    return out


def fuse(docs: list[str], values: list[dict[str, float]], k: int) -> list[str]:
    total = {doc: 0.0 for doc in docs}
    for value in values:
        for rank, doc in enumerate(sorted(docs, key=lambda doc: -value[doc]), 1):
            total[doc] += 1 / (k + rank)
    return sorted(docs, key=lambda doc: -total[doc])


def unit_fire(series: dict, rule: str, param: float | None, threshold: float | None, window: int, warmup: int, open_warmup: bool) -> dict:
    if rule == 'fixed':
        return {unit: {day for day, value in values if threshold is None or value > threshold} for unit, values in series.items()}
    return {unit: history_fire(values, rule, param, window, warmup, open_warmup) for unit, values in series.items()}


def within_day_speak(values: dict[tuple[str, str], dict[str, float]], rule: str, param: float | None) -> set[tuple[str, str, str]]:
    speak = set()
    for (tid, day), by_question in values.items():
        if param is None:
            speak.update((tid, qid, day) for qid in by_question)
            continue
        ordered = sorted(by_question, key=lambda qid: -by_question[qid])
        if rule == 'top fraction':
            keep = ordered[:max(1, math.ceil(param * len(ordered)))]
        else:
            best = by_question[ordered[0]]
            keep = [qid for qid in ordered if best - by_question[qid] <= param]
        speak.update((tid, qid, day) for qid in keep)
    return speak


def pooled_thresholds(series: dict, levels: list[float | None]) -> list[float | None]:
    pooled = sorted(value for values in series.values() for _, value in values)
    out = []
    for level in levels:
        out.append(None if level is None else pooled[min(len(pooled) - 1, int(level * len(pooled)))])
    return out


def write_run(rankings: dict[tuple[str, str, str], list[str]]) -> Path:
    with tempfile.NamedTemporaryFile('w', suffix='.json', dir=STATE['tmp'], delete=False) as f:
        f.write(STATE['header'] + '\n')
        by_topic: dict[str, dict[str, list]] = {tid: {day: [] for day in STATE['days']} for tid in STATE['topics']}
        for (tid, qid, day), docs in rankings.items():
            by_topic[tid][day].append({'qid': qid, 'question_rank': len(by_topic[tid][day]) + 1, 'question_text': None,
                                       'doc_ranking': [{'doc_id': doc, 'score': float(len(docs) - i)} for i, doc in enumerate(docs)], 'extra': None})
        for tid in STATE['topics']:
            f.write(json.dumps({'topic': tid, 'results': by_topic[tid], 'extra': None}) + '\n')
    return Path(f.name)


def score_point(job: dict) -> dict:
    ordered = STATE['ordered']
    keys = job['keys']
    chosen = None
    if 'chosen' in job:
        cache = STATE.setdefault('cache', {})
        if job['chosen'] not in cache:
            cache.clear()
            cache[job['chosen']] = STATE['question_docs'](*job['chosen'])
        chosen = cache[job['chosen']]
    rankings = {(tid, qid, day): chosen[(tid, qid, day)] if chosen is not None else ordered[(tid, qid, day)][:STATE['plain_depth']] for tid, qid, day in keys}
    path = write_run(rankings)
    values = score(STATE['scorer'], STATE['qrels'], STATE['topics_file'], path, 'awareness', 100)
    full = summarise(values)
    overall = full['overall']
    condensed = None
    if STATE.get('condense') is not None:
        judged_docs = STATE['condense']
        condensed_path = write_run({key: [doc for doc in docs if doc in judged_docs.get(key[0], ())] for key, docs in rankings.items()})
        values = score(STATE['scorer'], STATE['qrels'], STATE['topics_file'], condensed_path, 'awareness', 100)
        condensed_path.unlink()
        condensed = summarise(values)['overall']
    if STATE.get('keep'):
        name = '__'.join(str(job[k]) for k in ('stage', 'base', 'signal', 'rule', 'param'))
        path.rename(STATE['keep'] / (re.sub(r'[^A-Za-z0-9._-]+', '_', name) + '.json'))
    else:
        path.unlink()
    row = {name: job[name] for name in ('stage', 'base', 'level', 'signal', 'rule', 'param', 'threshold', 'uncovered')}
    measured = condensed if condensed is not None else overall
    row.update({'abstention': overall.get('abstention'), 'noise': overall.get('noise'), 'rr': measured.get("recip_rank'"), 'ap': measured.get("ap'"),
                'ndcg': measured.get("ndcg'"), 'rbp': measured.get("rbp'(p=0.8)"), 'found': overall.get('num_rel_ret'), 'returned': overall.get('num_ret')})
    if condensed is not None:
        row.update({'returned_judged': condensed.get('num_ret'), 'abstention_condensed': condensed.get('abstention')})
    if STATE.get('per_topic'):
        sums: dict[str, dict[str, list[float]]] = {}
        for (topic, day, qid, measure), value in values.items():
            if topic == 'all' or day == 'all' or qid == 'all' or measure not in PER_TOPIC or measure == 'abstention':
                continue
            number_value = number(value)
            if number_value is None:
                continue
            cell = sums.setdefault(topic, {}).setdefault(PER_TOPIC[measure], [0.0, 0])
            cell[0] += number_value
            cell[1] += 1
        means = full['topics']
        for topic, quiet in STATE['quiet'].items():
            if quiet and 'abstention' in means.get(topic, {}):
                sums.setdefault(topic, {})['abstention'] = [means[topic]['abstention'] * quiet, quiet]
        row['per_topic'] = sums
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description='Sweep every gate type over every saved rankable score on the dev topics, the test tuning topics, or both pooled, from fully open to nearly closed, with one fixed document order underneath; score each point with the official scorer on all days (days with no relevant document assumed quiet) and write one CSV')
    parser.add_argument('--sets', nargs='+', choices=sorted(SETS), default=['dev'], help='topic sets to pool; with more than one, topic ids are prefixed with the set name (dev_cd2026_001, test_cd2026_001); test is only ever its tuning topics and heldout its held-out topics, from docs/test_split.json')
    parser.add_argument('--exclude', nargs='*', default=[], help='topics to leave out, as set:tid (e.g. test:cd2026_016)')
    parser.add_argument('--scores', choices=['all', 'loose'], default='all', help='dev scores: all: the shortlist scored on every day (gx_ad_*); loose: the earlier scores, only on days the loose 0.6 topic gate fired. Test scores are always all days (t6_*)')
    parser.add_argument('--models', nargs='+', default=['t5:lq', 't5:q', 'jev:lq', 'jev:q'], help='which saved model scores to use, as model:template; combinations of monoT5 and JEV with that template: mix (mean of the probabilities), min (smaller probability), geo (geometric mean; a product ranks the same), and (JEV, each document also needing monoT5 to pass its own history; quantile and mad rules only)')
    parser.add_argument('--order', nargs='+', default=['bm25', 't5:lq'], help='the document order under every gate: reciprocal rank fusion of these (bm25 = the question\'s own BM25 in the shortlist, topic = the shortlist order, or a model:template)')
    parser.add_argument('--stage', choices=['topic', 'question', 'both'], default='both')
    parser.add_argument('--bases', nargs='*', default=['bm25 best:quantile:0.8'], help='topic gates the question sweep runs on, as signal:rule:param (for a fixed cut, param is the share of the pooled signal below the cut); the open topic gate is always included')
    parser.add_argument('--question-signals', nargs='*', help='only sweep these question signals (for example mix:lq); default all')
    parser.add_argument('--question-rules', nargs='*', choices=['quantile', 'mad', 'fixed', 'top fraction', 'margin'], help='only sweep these question rules; default all')
    parser.add_argument('--qrels', type=Path, help='score against this qrels file (for example the official ignored/cd2026-qrels.txt, judged days only) instead of the judgments with every unjudged day assumed quiet; only lines for the swept topics are kept, so use it with a single set')
    parser.add_argument('--per-topic', type=Path, help='also write, for every scored point, each topic\'s sum and count of RR′, AP′, NDCG′, RBP′ and abstention over its scored question-days, one JSON line per point, for bootstrapping over topics')
    parser.add_argument('--keep-runs', type=Path, help='also save every scored point\'s run file in this folder, named stage__base__signal__rule__param.json')
    parser.add_argument('--validate', action='store_true', help='score only the topic-first system as built (topic BM25 quantile 0.8, monoT5 {question} history 0.5, silent warm-up) to check against runs/final_dev')
    parser.add_argument('--silent-warmup', action='store_true', help='history gates stay silent until they have enough history, as in the topic-first system; by default they are open then')
    parser.add_argument('--topic-window', type=int, default=60)
    parser.add_argument('--topic-warmup', type=int, default=30)
    parser.add_argument('--question-window', type=int, default=60)
    parser.add_argument('--question-warmup', type=int, default=20)
    parser.add_argument('--shortlist', type=int, default=5)
    parser.add_argument('--extra-shortlist', nargs='*', default=[], metavar='SET=PATH',
                        help='append the documents a file lists (keyed tid|day with the set\'s own topic ids, as topic_expansion_trial writes) to those topic-days\' shortlists, for every question; their pair scores must be loadable')
    parser.add_argument('--extra-scores', nargs='*', default=[], metavar='MODEL@SET=GLOB',
                        help='more pair score files for a model, for example jev:lq@test=runs/xs_j9_lq/pair_scores.json; only their scores are read, and scores already loaded win')
    parser.add_argument('--replace-scores', nargs='*', default=[], metavar='MODEL@SET=GLOB',
                        help='score files whose scores replace every loaded score for a model, for example t5:lq@test=runs/t6w_t5_top2/pair_scores.json (window_tests writes them); the shortlist and series still come from the usual files, and every loaded pair must have a replacement')
    parser.add_argument('--model-scores', nargs='*', default=[], metavar='MODEL@SET=GLOB',
                        help='score files for a model the built-in sources lack, for example ex:dm@test=runs/ex_dense_margin_causal/pair_scores.json (example_similarity writes them); name the model in --models')
    parser.add_argument('--and-extra', nargs='*', default=[], metavar='MODEL',
                        help='for and: signals, more models each returned document must also pass, at the swept quantile, against the same history as JEV and monoT5; each must be in --models')
    parser.add_argument('--question-quantiles', nargs='+', help='the question gate quantiles to sweep, open for no bar (default: open, 0 to 0.95 in steps of 0.05, 0.975, 0.99); for the full range use open, 0 to 0.85 by 0.05, 0.86 to 0.99 by 0.01, 0.995')
    parser.add_argument('--question-history', default='own',
                        help='with --doc-gate and the quantile rule, the history a document is ranked against: own (the question\'s daily bests), pooled (the daily bests of every question of the topic), floor (must pass both), or blend:W (W times its rank in its own history plus 1 - W times its rank in the pooled one must pass)')
    parser.add_argument('--soft-weights', nargs='+', type=float, metavar='W',
                        help='for soft: signals, the weight of each model\'s history rank in the mean, in the order JEV, monoT5, then each --and-extra model; default all equal')
    parser.add_argument('--soft-vote', type=int, metavar='K',
                        help='for soft: signals, return a document if at least K of the models rank it above the swept quantile in their histories, instead of the mean rank')
    parser.add_argument('--soft-fit', metavar='MODEL',
                        help='for soft: signals, add how well the document fits this question against the topic\'s other questions as one more term in the mean, '
                             'from MODEL\'s probabilities (a model in --models, or mean for the mean probability of the soft gate\'s models)')
    parser.add_argument('--soft-fit-form', choices=['rank', 'ratio'], default='rank',
                        help='rank: the share of the topic\'s other questions this question beats (1 for the document\'s best question); ratio: its probability over the best question\'s')
    parser.add_argument('--soft-fit-weight', type=float, default=1.0, help='the fit term\'s weight in the mean, against the models\' --soft-weights')
    parser.add_argument('--route-source', metavar='MODEL',
                        help='for soft: signals, drop a passing document from a question whose probability is below --route-fraction of the document\'s best question, '
                             'by MODEL (a model in --models, or mean), when the document passed by less than --route-margin')
    parser.add_argument('--route-fraction', type=float, default=0.25)
    parser.add_argument('--route-margin', type=float, default=math.inf, help='only route documents whose mean rank is less than this above the swept quantile; default all of them')
    parser.add_argument('--and-quantile', type=float, help='for and:lq and and:q, the history quantile monoT5 must pass; default the swept quantile, as for JEV')
    parser.add_argument('--depth', type=int, default=3, help='the most documents a speaking question returns')
    parser.add_argument('--doc-gate', action='store_true', help='for history question gates on a model signal, gate each shortlisted document on its own: it is returned if its score passes the rule against the question\'s history of daily best scores, so the question speaks on the same days and returns between 1 and --depth documents')
    parser.add_argument('--doc-order', choices=['subset', 'filter'], default='subset', help='with --doc-gate: subset ranks the passing documents by reciprocal rank fusion among themselves; filter keeps them in their order in the fusion over the whole shortlist')
    parser.add_argument('--plain-depth', type=int, help='with --doc-gate: how many documents, in fused order, a speaking question returns under a gate with no per-document bar (topic gates alone, within-day rules, BM25 question signals); default --depth')
    parser.add_argument('--warmup-depth', type=int, default=1, help='with --doc-gate and an open warm-up: how many documents, in fused order, a question returns before it has history')
    parser.add_argument('--rrf-k', type=int, default=60)
    parser.add_argument('--db', type=Path, default=Path('docs.db'))
    parser.add_argument('--bm25-cache', type=Path, default=Path('cache/question_bm25'), help='folder for the question BM25 scores within the shortlist, saved under a hash of the database, topics and shortlist and reused by later sweeps')
    parser.add_argument('--no-bm25-cache', action='store_true', help='recompute the question BM25 scores and do not save them')
    parser.add_argument('--scorer', type=Path, default=DEFAULT_SCORER)
    parser.add_argument('--condense', action='store_true', help='with --qrels: score RR\', AP\', NDCG\' and RBP\' on condensed rankings, with every document the assessors never saw removed; abstention, noise, found and returned still come from the full rankings, and the condensed abstention is written as its own column')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--out', type=Path, default=Path('docs/dev_results/gate_sweep.csv'))
    args = parser.parse_args()
    start = time.monotonic()
    open_warmup = not args.silent_warmup

    def log(message: str) -> None:
        print(f'[{time.monotonic() - start:6.0f}s] {message}', flush=True)

    if {'test', 'heldout'} & set(args.sets) and args.scores != 'all':
        raise SystemExit('the test topics only have all-days scores; use --scores all')
    excluded = {tuple(spec.split(':', 1)) for spec in args.exclude}
    split = {part: set(tids) for part, tids in json.load(open(TEST_SPLIT)).items() if part in ('tuning', 'held_out')}
    rename = {name: (lambda tid, name=name: f'{name}_{tid}') if len(args.sets) > 1 else (lambda tid: tid) for name in args.sets}
    topics = {}
    origin: dict[str, str] = {}
    for set_name in args.sets:
        for line in open(SETS[set_name]['topics']):
            if not line.strip():
                continue
            topic = json.loads(line)
            if SETS[set_name].get('only') and topic['tid'] not in split[SETS[set_name]['only']]:
                continue
            if (set_name, topic['tid']) in excluded:
                continue
            tid = rename[set_name](topic['tid'])
            topics[tid] = {**topic, 'tid': tid}
            origin[tid] = set_name
    log(f'topics: {", ".join(sorted(topics))}')
    questions = {tid: [q['qid'] for q in topic['questions']] for tid, topic in topics.items()}
    db = sqlite3.connect(args.db)
    all_days = [row[0] for row in db.execute('select distinct day from documents order by day')]

    if args.condense and not args.qrels:
        sys.exit('--condense needs --qrels: without judgments there is nothing to condense to')
    question_quantiles = QUANTILES if not args.question_quantiles else [None if v == 'open' else float(v) for v in args.question_quantiles]
    mode = args.question_history
    if mode not in ('own', 'pooled', 'floor') and not (mode.startswith('blend:') and 0 <= float(mode.split(':')[1]) <= 1):
        raise SystemExit(f'--question-history {mode}: use own, pooled, floor or blend:W with W from 0 to 1')
    if mode != 'own' and (args.question_rules != ['quantile'] or args.stage != 'question' or not args.doc_gate):
        raise SystemExit(f'--question-history {mode} needs --stage question --doc-gate --question-rules quantile')
    for name in args.models:
        if name.startswith('soft:') and (args.question_rules != ['quantile'] or args.stage != 'question' or not args.doc_gate):
            raise SystemExit(f'{name} is a per-document question gate on history ranks: use it with --stage question --doc-gate --question-rules quantile')
        if name.startswith(('and:', 'soft:')):
            if not set(MIXES[name]) <= set(args.models):
                raise SystemExit(f'{name} needs {" and ".join(MIXES[name])} in --models too')
            if not args.question_rules or set(args.question_rules) - {'quantile', 'mad'} or args.stage != 'question' or not args.doc_gate:
                raise SystemExit(f'{name} is a per-document question gate: use it with --stage question --doc-gate --question-rules quantile (or mad)')
    if set(args.and_extra) - set(args.models):
        raise SystemExit(f'--and-extra {" ".join(sorted(set(args.and_extra) - set(args.models)))}: add them to --models too')
    soft_count = 2 + len(args.and_extra)
    if args.soft_weights is not None and (len(args.soft_weights) != soft_count or min(args.soft_weights) < 0 or sum(args.soft_weights) <= 0):
        raise SystemExit(f'--soft-weights needs {soft_count} non-negative weights (JEV, monoT5{"".join(", " + e for e in args.and_extra)}), not all zero')
    if args.soft_vote is not None and not 1 <= args.soft_vote <= soft_count:
        raise SystemExit(f'--soft-vote must be between 1 and {soft_count}')
    if args.soft_weights is not None and args.soft_vote is not None:
        raise SystemExit('--soft-weights and --soft-vote are two different rules: give one')
    soft_weights = args.soft_weights or [1.0] * soft_count
    for option, source in (('--soft-fit', args.soft_fit), ('--route-source', args.route_source)):
        if source is None:
            continue
        if args.soft_vote is not None:
            raise SystemExit(f'{option} works on the mean rank, not with --soft-vote')
        if source != 'mean' and source not in args.models:
            raise SystemExit(f'{option} {source}: add it to --models too, or use mean')
    if args.soft_fit is not None and args.soft_fit_weight <= 0:
        raise SystemExit('--soft-fit-weight must be above 0')
    custom_sources: dict[tuple[str, str], list[str]] = {}
    for spec in args.model_scores:
        target, _, pattern = spec.partition('=')
        spec_name, _, set_name = target.rpartition('@')
        custom_sources.setdefault((spec_name, set_name), []).append(pattern)
    models = sorted(set(args.models) | {part for part in args.order if ':' in part})
    loaded = sorted({part for name in models for part in MIXES.get(name, (name,))})
    pair: dict[str, dict[str, float]] = {}
    shortlist: dict[tuple[str, str], list[str]] = {}
    series_raw: dict[str, dict[str, list[float]]] = {}
    for name in loaded:
        pair[name] = {}
        for set_name in args.sets:
            patterns = custom_sources.get((name, set_name)) or SOURCES[args.scores if set_name == 'dev' else set_name].get(name, [])
            paths = sorted(p for pattern in patterns for p in glob.glob(pattern))
            if not paths:
                raise SystemExit(f'no {set_name} score files for {name}; copy them from the pod, or leave {name} out with --models')
            for path in paths:
                data = json.load(open(path))
                for key, value in data['scores'].items():
                    tid, rest = key.split('|', 1)
                    tid = rename[set_name](tid)
                    if tid in topics:
                        pair[name][f'{tid}|{rest}'] = value
                for key, docs in data['shortlist'].items():
                    tid, day = key.split('|')
                    tid = rename[set_name](tid)
                    if tid not in topics:
                        continue
                    docs = docs[:args.shortlist]
                    if shortlist.setdefault((tid, day), docs) != docs:
                        raise SystemExit(f'shortlists differ between score files on {key}')
                for tid, by_day in data.get('series', {}).items():
                    tid = rename[set_name](tid)
                    if tid in topics:
                        series_raw.setdefault(tid, {}).update(by_day)
        for spec in args.extra_scores:
            target, _, pattern = spec.partition('=')
            spec_name, _, set_name = target.rpartition('@')
            if spec_name != name or set_name not in args.sets:
                continue
            paths = sorted(glob.glob(pattern))
            if not paths:
                raise SystemExit(f'--extra-scores {spec}: no files match')
            before = len(pair[name])
            for path in paths:
                for key, value in json.load(open(path))['scores'].items():
                    tid, rest = key.split('|', 1)
                    tid = rename[set_name](tid)
                    if tid in topics:
                        pair[name].setdefault(f'{tid}|{rest}', value)
            log(f'  {spec}: {len(pair[name]) - before:,} more {name} pair scores from {len(paths)} files')
        for spec in args.replace_scores:
            target, _, pattern = spec.partition('=')
            spec_name, _, set_name = target.rpartition('@')
            if spec_name != name or set_name not in args.sets:
                continue
            paths = sorted(glob.glob(pattern))
            if not paths:
                raise SystemExit(f'--replace-scores {spec}: no files match')
            replacement = {}
            for path in paths:
                for key, value in json.load(open(path))['scores'].items():
                    tid, rest = key.split('|', 1)
                    tid = rename[set_name](tid)
                    if tid in topics:
                        replacement[f'{tid}|{rest}'] = value
            missing = [key for key in pair[name] if key not in replacement]
            if missing:
                raise SystemExit(f'--replace-scores {spec}: {len(missing)} loaded {name} pairs have no replacement, for example {missing[:3]}')
            pair[name] = {key: replacement[key] for key in pair[name]}
            log(f'  {spec}: all {len(pair[name]):,} {name} pair scores replaced from {len(paths)} files')
        log(f'loaded {name}: {len(pair[name]):,} pair scores')
    extra_pairs = []
    for spec in args.extra_shortlist:
        set_name, _, path = spec.partition('=')
        if set_name not in args.sets:
            continue
        for key, docs in json.load(open(path)).items():
            raw, day = key.split('|')
            tid = rename[set_name](raw)
            if (tid, day) not in shortlist:
                continue
            new = [doc for doc in docs if doc not in shortlist[(tid, day)]]
            shortlist[(tid, day)] = shortlist[(tid, day)] + new
            extra_pairs += [(tid, day, doc) for doc in new]
    if args.extra_shortlist:
        unscored = [(name, tid, day, doc, qid) for name in loaded for tid, day, doc in extra_pairs for qid in questions[tid] if f'{tid}|{day}|{doc}|{qid}' not in pair[name]]
        if unscored:
            raise SystemExit(f'{len(unscored)} extra shortlist pairs have no score, for example {unscored[:3]}; load them with --extra-scores')
        log(f'extra shortlist: {len(extra_pairs)} documents on {len({(t, d) for t, d, _ in extra_pairs})} topic-days, every pair scored')
    for name in models:
        if name in MIXES:
            first, second = (pair[part] for part in MIXES[name])
            combo = COMBINE[name.split(':')[0]]
            pair[name] = {key: combo(value, second[key]) for key, value in first.items() if key in second}
            log(f'built {name} from {" and ".join(MIXES[name])} as {COMBINED[name.split(":")[0]]}: {len(pair[name]):,} pair scores')
    missing_series = [tid for tid in topics if len(series_raw.get(tid, {})) < len(all_days)]
    if missing_series:
        raise SystemExit(f'the score files lack the all-days topic BM25 series for {missing_series}')

    best_series = {tid: [series_raw[tid][day][0] if series_raw[tid].get(day) else 0.0 for day in all_days] for tid in topics}
    if args.scores == 'loose':
        loose = {tid: loose_gate_days(all_days, best_series[tid], 0.6, args.topic_window, args.topic_warmup) for tid in topics}
    else:
        loose = {tid: set(all_days) for tid in topics}

    def model_ready(tid: str, day: str, name: str) -> bool:
        docs = shortlist.get((tid, day))
        return bool(docs) and day in loose[tid] and all(f'{tid}|{day}|{doc}|{qid}' in pair[name] for doc in docs for qid in questions[tid])

    ready = {name: {(tid, day) for tid in topics for day in all_days if model_ready(tid, day, name)} for name in models}
    log('topic-days with every shortlist pair scored: ' + ', '.join(f'{name} {len(days)}' for name, days in ready.items()))

    labels = {tid: topic['label'].replace('-', ' ').replace('_', ' ') for tid, topic in topics.items()}
    shortlist_days = sorted({day for tid, day in shortlist if day in loose[tid]})
    own: dict[tuple[str, str, str], dict[str, float]] = {}
    stat = args.db.stat()
    fingerprint = json.dumps({'db': [str(args.db.resolve()), stat.st_size, stat.st_mtime_ns],
                              'topics': {tid: [labels[tid], topics[tid]['narrative'], [[q['qid'], q['question']] for q in topics[tid]['questions']]] for tid in sorted(topics)},
                              'shortlist': sorted([tid, day, docs] for (tid, day), docs in shortlist.items() if day in loose[tid])}, sort_keys=True)
    bm25_path = args.bm25_cache / (hashlib.sha1(fingerprint.encode()).hexdigest() + '.pkl')
    if not args.no_bm25_cache and bm25_path.exists():
        loading = time.monotonic()
        own = pickle.load(bm25_path.open('rb'))
        log(f'question BM25 within the shortlist: {len(own):,} question-days loaded from {bm25_path} in {time.monotonic() - loading:.1f}s')
        shortlist_days = []
    else:
        log(f'question BM25 within the shortlist on {len(shortlist_days)} days (no cache at {bm25_path})')
    for number, day in enumerate(shortlist_days, 1):
        index = DayIndex(db.execute('select id, text from documents where day=?', (day,)).fetchall())
        for tid in topics:
            docs = shortlist.get((tid, day))
            if not docs or day not in loose[tid]:
                continue
            for q in topics[tid]['questions']:
                own[(tid, q['qid'], day)] = {doc: value for value, doc in index.scores(f"{labels[tid]}: {q['question']} {topics[tid]['narrative']}", docs)}
        if number % 200 == 0 or number == len(shortlist_days):
            log(f'  day {number}/{len(shortlist_days)}')
    if shortlist_days and not args.no_bm25_cache:
        args.bm25_cache.mkdir(parents=True, exist_ok=True)
        pickle.dump(own, bm25_path.open('wb'))
        log(f'saved the question BM25 scores to {bm25_path}')

    ordered: dict[tuple[str, str, str], list[str]] = {}
    part_values: dict[tuple[str, str, str], list[dict[str, float]]] = {}
    k = args.rrf_k
    for (tid, day), docs in shortlist.items():
        if day not in loose[tid] or any((tid, day) not in ready[name] for name in args.order if ':' in name):
            continue
        for qid in questions[tid]:
            values = []
            for part in args.order:
                if part == 'bm25':
                    values.append({doc: own[(tid, qid, day)].get(doc, -1e9) for doc in docs})
                elif part == 'topic':
                    values.append({doc: -docs.index(doc) for doc in docs})
                else:
                    values.append({doc: pair[part][f'{tid}|{day}|{doc}|{qid}'] for doc in docs})
            part_values[(tid, qid, day)] = values
            ordered[(tid, qid, day)] = fuse(docs, values, k)[:args.depth]
    if any(signal.startswith('soft:') for signal in (args.question_signals or [])):
        soft_names = ['JEV', 'monoT5', *args.and_extra]
        log('soft gate: ' + (f'a document passes if at least {args.soft_vote} of {", ".join(soft_names)} rank it above the quantile' if args.soft_vote is not None
                             else 'a document passes if the mean of its ranks, weighted ' + ', '.join(f'{n} {w:g}' for n, w in zip(soft_names, soft_weights)) + ', is above the quantile'))
        if args.soft_fit:
            log(f'soft gate fit term: the question\'s {args.soft_fit_form} among the topic\'s questions by {args.soft_fit} probability, weight {args.soft_fit_weight:g}')
        if args.route_source:
            log(f'soft gate routing: a passing document is dropped from a question below {args.route_fraction:g} of its best question by {args.route_source} probability'
                + ('' if math.isinf(args.route_margin) else f', if it passed by less than {args.route_margin:g}'))
    log(f'document order {" + ".join(args.order)} ready on {len({(t, d) for t, _, d in ordered})} topic-days')

    topic_signals: dict[str, dict[str, list[tuple[str, float]]]] = {'bm25 best': {}, 'bm25 gap': {}, 'bm25 top5': {}}
    for tid in topics:
        topic_signals['bm25 best'][tid] = [(day, best_series[tid][i]) for i, day in enumerate(all_days)]
        topic_signals['bm25 gap'][tid] = [(day, (s[0] - s[9]) if len(s) > 9 else 0.0) for day in all_days for s in [series_raw[tid].get(day) or [0.0]]]
        topic_signals['bm25 top5'][tid] = [(day, sum(s[:5]) / max(1, len(s[:5]))) for day in all_days for s in [series_raw[tid].get(day) or [0.0]]]
    for name in args.models:
        best_pair, top3 = {}, {}
        for tid in topics:
            best_pair[tid], top3[tid] = [], []
            for day in all_days:
                if (tid, day) not in ready[name]:
                    continue
                values = sorted((pair[name][f'{tid}|{day}|{doc}|{qid}'] for doc in shortlist[(tid, day)] for qid in questions[tid]), reverse=True)
                best_pair[tid].append((day, values[0]))
                top3[tid].append((day, math.log(sum(math.exp(v) for v in values[:3]) / 3)))
        topic_signals[f'{name} best pair'] = best_pair
        topic_signals[f'{name} top3 pairs'] = top3

    whole_day: dict[tuple[str, str], list[tuple[str, float]]] = {(tid, qid): [] for tid in topics for qid in questions[tid]}
    best_whole: dict[tuple[str, str, str], float] = {}
    for set_name in args.sets:
        base_run = SETS[set_name]['base_run']
        base_path = sorted(glob.glob(f'runs/{base_run}-*/run.json'))
        if not base_path:
            raise SystemExit(f'no runs/{base_run}-*/run.json for the whole-day question BM25 signal of {set_name}')
        with open(base_path[-1]) as f:
            next(f)
            for line in f:
                record = json.loads(line)
                tid = rename[set_name](record['topic'])
                if tid not in topics:
                    continue
                for day, entries in record['results'].items():
                    for entry in entries:
                        best_whole[(tid, entry['qid'], day)] = max((hit['score'] for hit in entry['doc_ranking']), default=0.0)
    for (tid, qid), values in whole_day.items():
        values.extend((day, best_whole.get((tid, qid, day), 0.0)) for day in all_days)
    question_signals: dict[str, dict[tuple[str, str], list[tuple[str, float]]]] = {'bm25 whole day': whole_day}
    shortlist_bm25 = {(tid, qid): [] for tid in topics for qid in questions[tid]}
    for (tid, qid), values in shortlist_bm25.items():
        values.extend((day, max(own[(tid, qid, day)].values(), default=0.0)) for day in all_days if (tid, qid, day) in own)
    question_signals['bm25 shortlist'] = shortlist_bm25
    for name in args.models:
        question_signals[name] = {(tid, qid): [(day, max(pair[name][f'{tid}|{day}|{doc}|{qid}'] for doc in shortlist[(tid, day)]))
                                               for day in all_days if (tid, day) in ready[name]] for tid in topics for qid in questions[tid]}
    log(f'{len(topic_signals)} topic signals, {len(question_signals)} question signals')

    judged: dict[tuple[str, str], set[str]] = {}
    for set_name in args.sets:
        for path in SETS[set_name]['judgments']:
            for (tid, qid), docs in load_judgments(path).items():
                tid = rename[set_name](tid)
                if tid in topics:
                    judged.setdefault((tid, qid), set()).update(docs)
    doc_day = days_of(args.db, set().union(*judged.values()))
    relq: dict[tuple[str, str, str], set[str]] = {}
    for (tid, qid), docs in judged.items():
        for doc in docs:
            if doc in doc_day:
                relq.setdefault((tid, qid, doc_day[doc]), set()).add(doc)
    active = collections.defaultdict(set)
    for tid, _, day in relq:
        active[tid].add(day)
    tmp = Path(tempfile.mkdtemp(prefix='gate_sweep_'))
    if args.qrels:
        qrels = tmp / 'qrels_given.txt'
        lines = [line for line in args.qrels.read_text().splitlines() if line.split(' ', 1)[0] in topics]
        log(f'scoring with {args.qrels}: {len(lines):,} qrels lines on {len({line.split()[0] for line in lines})} topics, judged days only')
        if args.condense:
            seen: dict[str, set[str]] = {}
            for line in lines:
                parts = line.split()
                if len(parts) == 5 and parts[4] in ('awareness', 'assessment', 'action', 'not-relevant'):
                    seen.setdefault(parts[0], set()).add(parts[3])
            STATE['condense'] = seen
            log(f'condensed scoring: {sum(map(len, seen.values())):,} documents an assessor saw, on {len(seen)} topics; all others removed from the rankings before the four measures are scored')
    else:
        qrels = tmp / 'qrels_assumed_quiet.txt'
        lines = [f'{tid} {day} {qid} {doc} awareness' for (tid, qid, day), docs in sorted(relq.items()) for doc in sorted(docs)]
        lines += [f'{tid} {day} * dummy_doc not-relevant' for tid in topics for day in all_days if day not in active[tid]]
    qrels.write_text('\n'.join(lines) + '\n')
    topics_file = tmp / 'topics.jsonl'
    topics_file.write_text(''.join(json.dumps(topics[tid]) + '\n' for tid in sorted(topics)))
    header = json.dumps({'runtag': 'gate_sweep', 'description': 'gate sweep point', 'run_type': 'automatic', 'models': [], 'extern': '', 'extra': None})
    STATE.update({'plain_depth': args.plain_depth or args.depth, 'ordered': ordered, 'days': all_days, 'topics': sorted(topics), 'tmp': tmp, 'header': header,
                  'scorer': args.scorer, 'qrels': qrels, 'topics_file': topics_file, 'keep': args.keep_runs, 'per_topic': args.per_topic is not None, 'quiet': {}})
    if args.per_topic is not None:
        sys.path.insert(0, str(args.scorer))
        from cdet_scorer.measures import Qrels, has_relevant
        judged = Qrels(str(qrels), {tid: json.loads(line) for line in open(topics_file) for tid in [json.loads(line)['tid']]})
        STATE['quiet'] = {tid: sum(1 for day in judged.qrels[tid] for qid in judged.eval_qids(tid, day) if not has_relevant(judged.get_qid(tid, day, qid))) for tid in judged.qrels}
        log('quiet question-days per topic: ' + ', '.join(f'{tid} {n}' for tid, n in sorted(STATE['quiet'].items())))
    if args.keep_runs:
        args.keep_runs.mkdir(parents=True, exist_ok=True)

    def topic_fire_for(signal: str, rule: str, param: float | None, threshold: float | None) -> dict[str, set[str]]:
        return unit_fire(topic_signals[signal], rule, param, threshold, args.topic_window, args.topic_warmup, open_warmup)

    def keys_for(fire: dict[str, set[str]], speak) -> tuple[list[tuple[str, str, str]], int]:
        keys, uncovered = [], 0
        for tid, days in fire.items():
            for day in days:
                for qid in questions[tid]:
                    if speak is not None and (tid, qid, day) not in speak:
                        continue
                    if (tid, qid, day) in ordered:
                        keys.append((tid, qid, day))
                    else:
                        uncovered += 1
        return sorted(keys), uncovered

    def question_speak(signal: str, rule: str, param: float | None, threshold: float | None) -> set[tuple[str, str, str]]:
        if signal.startswith(('and:', 'soft:')) or (args.question_history != 'own' and ':' in signal):
            return set(question_docs(signal, rule, param))
        series = question_signals[signal]
        if rule in ('top fraction', 'margin'):
            by_day: dict[tuple[str, str], dict[str, float]] = {}
            for (tid, qid), values in series.items():
                for day, value in values:
                    by_day.setdefault((tid, day), {})[qid] = value
            return within_day_speak(by_day, rule, param)
        fired = unit_fire(series, rule, param, threshold, args.question_window, args.question_warmup, open_warmup)
        return {(tid, qid, day) for (tid, qid), days in fired.items() for day in days}

    pooled_cache: dict = {}

    def gate_pass(signal: str, tid: str, qid: str, rule: str, param: float | None) -> dict[str, list[str]]:
        values = question_signals[signal][(tid, qid)]
        doc_values = {day: {doc: pair[signal][f'{tid}|{day}|{doc}|{qid}'] for doc in shortlist[(tid, day)]} for day, _ in values}
        warm = lambda day: ordered[(tid, qid, day)][:args.warmup_depth] if (tid, qid, day) in ordered else []
        if args.question_history != 'own':
            if signal not in pooled_cache:
                pooled_cache[signal] = collections.defaultdict(lambda: collections.defaultdict(list))
                for (t, _), series in question_signals[signal].items():
                    for day, value in series:
                        pooled_cache[signal][t][day].append(value)
            return pooled_pass(values, pooled_cache[signal][tid], doc_values, args.question_history, param, args.question_window, args.question_warmup, open_warmup, warm)
        return history_pass(values, doc_values, rule, param, args.question_window, args.question_warmup, open_warmup, warm)

    rank_cache: dict = {}

    def gate_ranks(signal: str, tid: str, qid: str) -> dict[str, dict[str, float] | None]:
        if (signal, tid, qid) not in rank_cache:
            values = question_signals[signal][(tid, qid)]
            doc_values = {day: {doc: pair[signal][f'{tid}|{day}|{doc}|{qid}'] for doc in shortlist[(tid, day)]} for day, _ in values}
            pooled = None
            if args.question_history != 'own':
                if signal not in pooled_cache:
                    pooled_cache[signal] = collections.defaultdict(lambda: collections.defaultdict(list))
                    for (t, _), series in question_signals[signal].items():
                        for day, value in series:
                            pooled_cache[signal][t][day].append(value)
                pooled = pooled_cache[signal][tid]
            rank_cache[(signal, tid, qid)] = history_ranks(values, pooled, doc_values, args.question_history, args.question_window, args.question_warmup)
        return rank_cache[(signal, tid, qid)]

    prob_cache: dict = {}

    def doc_probs(source: str, names: list[str], tid: str, day: str, doc: str) -> dict[str, float]:
        key = (source, tid, day, doc)
        if key not in prob_cache:
            used = names if source == 'mean' else [source]
            prob_cache[key] = {q: sum(math.exp(pair[n][f'{tid}|{day}|{doc}|{q}']) for n in used) / len(used) for q in questions[tid]}
        return prob_cache[key]

    def fit_value(names: list[str], tid: str, qid: str, day: str, doc: str) -> float:
        probs = doc_probs(args.soft_fit, names, tid, day, doc)
        if args.soft_fit_form == 'rank':
            return sum(v < probs[qid] for v in probs.values()) / (len(probs) - 1) if len(probs) > 1 else 1.0
        best = max(probs.values())
        return probs[qid] / best if best > 0 else 1.0

    def soft_mean(parts: list, names: list[str], tid: str, qid: str, day: str, doc: str) -> float:
        total = sum(w * part[day][doc] for w, part in zip(soft_weights, parts))
        weight = sum(soft_weights)
        if args.soft_fit:
            total += args.soft_fit_weight * fit_value(names, tid, qid, day, doc)
            weight += args.soft_fit_weight
        return total / weight

    def routed_out(names: list[str], tid: str, qid: str, day: str, doc: str, margin: float) -> bool:
        if not args.route_source or margin >= args.route_margin:
            return False
        probs = doc_probs(args.route_source, names, tid, day, doc)
        return probs[qid] < args.route_fraction * max(probs.values())

    def question_docs(signal: str, rule: str, param: float | None) -> dict[tuple[str, str, str], list[str]]:
        out = {}
        for tid, qid in question_signals[signal]:
            if signal.startswith('soft:'):
                t5_name, jev_name = MIXES[signal]
                names = [jev_name, t5_name, *args.and_extra]
                parts = [gate_ranks(name, tid, qid) for name in names]
                passed = {}
                for day, ranks in parts[0].items():
                    if param is None:
                        passed[day] = list(shortlist[(tid, day)])
                    elif ranks is None:
                        if open_warmup and (tid, qid, day) in ordered:
                            passed[day] = ordered[(tid, qid, day)][:args.warmup_depth]
                    else:
                        if args.soft_vote is not None:
                            keep = [doc for doc in ranks if sum(part[day][doc] > param for part in parts) >= args.soft_vote]
                        else:
                            means = {doc: soft_mean(parts, names, tid, qid, day, doc) for doc in ranks}
                            keep = [doc for doc in ranks if means[doc] > param and not routed_out(names, tid, qid, day, doc, means[doc] - param)]
                        if keep:
                            passed[day] = keep
            elif signal.startswith('and:'):
                t5_name, jev_name = MIXES[signal]
                jev_passed = gate_pass(jev_name, tid, qid, rule, param)
                t5_param = param if param is None or args.and_quantile is None else args.and_quantile
                t5_passed = gate_pass(t5_name, tid, qid, rule, t5_param)
                passed = {day: both for day, docs in jev_passed.items() for both in [[doc for doc in docs if doc in t5_passed.get(day, [])]] if both}
                for extra in args.and_extra:
                    extra_passed = gate_pass(extra, tid, qid, rule, param)
                    passed = {day: kept for day, docs in passed.items() for kept in [[doc for doc in docs if doc in extra_passed.get(day, [])]] if kept}
            else:
                passed = gate_pass(signal, tid, qid, rule, param)
            for day, docs in passed.items():
                key = (tid, qid, day)
                if key not in part_values:
                    continue
                if args.doc_order == 'subset':
                    chosen = fuse(docs, [{doc: value[doc] for doc in docs} for value in part_values[key]], k)
                else:
                    chosen = [doc for doc in fuse(shortlist[(tid, day)], part_values[key], k) if doc in docs]
                out[key] = chosen[:args.depth]
        return out

    def sweeps(signals: dict, level: str):
        for signal, series in signals.items():
            if level == 'question' and args.question_signals and signal not in args.question_signals:
                continue
            rules = [('quantile', question_quantiles if level == 'question' else QUANTILES), ('mad', MADS), ('fixed', FIXED)]
            if level == 'question':
                rules.append(('top fraction', FRACTIONS))
                if ':' in signal:
                    rules.append(('margin', MARGINS))
                if args.question_rules:
                    rules = [(rule, params) for rule, params in rules if rule in args.question_rules]
            for rule, params in rules:
                thresholds = pooled_thresholds(series, params) if rule == 'fixed' else [None] * len(params)
                for param, threshold in zip(params, thresholds):
                    yield signal, rule, param, threshold

    jobs = []
    chunk = 1
    if args.validate:
        open_warmup = False
        fire = topic_fire_for('bm25 best', 'quantile', 0.8, None)
        speak = question_speak('t5:q', 'quantile', 0.5, None)
        keys, uncovered = keys_for(fire, speak)
        jobs.append({'stage': 'validate', 'base': '-', 'level': 'question', 'signal': 't5:q', 'rule': 'quantile', 'param': 0.5, 'threshold': None, 'uncovered': uncovered, 'keys': keys})
    else:
        if args.stage in ('topic', 'both'):
            for signal, rule, param, threshold in sweeps(topic_signals, 'topic'):
                keys, uncovered = keys_for(topic_fire_for(signal, rule, param, threshold), None)
                jobs.append({'stage': 'topic', 'base': 'none', 'level': 'topic', 'signal': signal, 'rule': rule, 'param': param, 'threshold': threshold, 'uncovered': uncovered, 'keys': keys})
        if args.stage in ('question', 'both'):
            bases = {'open': {tid: set(all_days) for tid in topics}}
            for spec in args.bases:
                signal, rule, param = spec.rsplit(':', 2)
                threshold = pooled_thresholds(topic_signals[signal], [float(param)])[0] if rule == 'fixed' else None
                bases[spec] = topic_fire_for(signal, rule, float(param), threshold)
            if args.doc_gate:
                chunk = len(bases)
            for signal, rule, param, threshold in sweeps(question_signals, 'question'):
                speak = question_speak(signal, rule, param, threshold)
                per_document = args.doc_gate and ':' in signal and rule in ('quantile', 'mad')
                for base, fire in bases.items():
                    keys, uncovered = keys_for(fire, speak)
                    job = {'stage': 'question', 'base': base, 'level': 'question', 'signal': signal, 'rule': rule, 'param': param, 'threshold': threshold, 'uncovered': uncovered, 'keys': keys}
                    if per_document:
                        job['chosen'] = (signal, rule, param)
                    jobs.append(job)
    rows = []
    partial = args.out.with_suffix('.partial.csv')
    if not args.validate and partial.exists():
        rows = [read_point(row) for row in csv.DictReader(open(partial))]
        done = {point_key(row) for row in rows}
        jobs = [job for job in jobs if point_key(job) not in done]
        log(f'resuming: {len(rows)} points already scored in {partial}')
    log(f'{len(jobs)} points to score with {args.workers} workers')

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fresh = not partial.exists()
    progress = None if args.validate else open(partial, 'a', newline='')
    fields = FIELDS + (['returned_judged', 'abstention_condensed'] if args.condense else [])
    writer = None if progress is None else csv.DictWriter(progress, fieldnames=fields)
    if writer is not None and fresh:
        writer.writeheader()
    per_topic = None if args.per_topic is None else open(args.per_topic, 'a')
    context = multiprocessing.get_context('fork')
    STATE['question_docs'] = question_docs
    with context.Pool(args.workers) as pool:
        scoring = time.monotonic()
        for number, row in enumerate(pool.imap_unordered(score_point, jobs, chunksize=chunk), 1):
            sums = row.pop('per_topic', None)
            if per_topic is not None:
                per_topic.write(json.dumps({**{name: row[name] for name in ('stage', 'base', 'signal', 'rule')}, 'param': 'open' if row['param'] is None else row['param'], 'topics': sums}) + '\n')
                per_topic.flush()
            rows.append(row)
            if writer is not None:
                writer.writerow({**row, 'param': 'open' if row['param'] is None else row['param']})
                progress.flush()
            if number == 1 or number % 50 == 0 or number == len(jobs):
                rate = number / (time.monotonic() - scoring)
                log(f'scored {number}/{len(jobs)}: {rate:.1f} points/s, ETA {(len(jobs) - number) / rate / 60:.1f} min')
    if args.validate:
        row = rows[0]
        log(f"validation: abstention {row['abstention']:.4f}, noise {row['noise']:.4f}, RR' {row['rr']:.4f}, AP' {row['ap']:.4f}, NDCG' {row['ndcg']:.4f}, RBP' {row['rbp']:.4f}, found {row['found']:.0f}, returned {row['returned']:.0f}, uncovered {row['uncovered']}")
        return
    progress.close()
    rows.sort(key=lambda r: (r['stage'], r['base'], r['signal'], r['rule'], -1e9 if r['param'] is None else r['param']))
    with open(args.out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, 'param': 'open' if row['param'] is None else row['param']})
    partial.unlink()
    log(f'wrote {len(rows)} points to {args.out}')


if __name__ == '__main__':
    main()
