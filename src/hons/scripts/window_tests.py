import argparse
import collections
import glob
import json
import math
import pickle
import random
import sqlite3
import statistics
import time
from pathlib import Path

import numpy as np

from hons.scripts.gate_separability import auc, design_records
from hons.scripts.rerank_run import load_cache, pair_key, window_texts

MODELS = {'t5:lq': ('t5', 'castorini/monot5-base-msmarco'), 'jev:lq': ('jev', 'autotrust/JEV-9B')}
RAW_BINS = [1, 2, 3, 5, 8, 12, 18]
RELATIVE_BINS = [0.0, 0.67, 1.5]


def bin_label(value: float, edges: list[float]) -> str:
    for low, high in zip(edges, edges[1:]):
        if low <= value < high:
            return f'{low:g}-{high:g}'
    return f'{edges[-1]:g}+'


def rates(rows: list[dict], quantiles: list[float]) -> dict:
    relevant = [r for r in rows if r['relevant']]
    answerable_non = [r for r in rows if not r['relevant'] and r['answerable']]
    quiet = [r for r in rows if not r['answerable']]
    out = {'pairs': len(rows), 'relevant': len(relevant), 'non_relevant_answerable_day': len(answerable_non), 'quiet_day': len(quiet),
           'median_t5_non_relevant': statistics.median([r['t5'] for r in answerable_non + quiet]) if answerable_non + quiet else None,
           'median_jev_non_relevant': statistics.median([r['jev'] for r in answerable_non + quiet]) if answerable_non + quiet else None,
           'median_t5_relevant': statistics.median([r['t5'] for r in relevant]) if relevant else None,
           'median_jev_relevant': statistics.median([r['jev'] for r in relevant]) if relevant else None}
    for q in quantiles:
        out[f'hit_rate@{q}'] = sum(r['share'] > q for r in relevant) / len(relevant) if relevant else None
        out[f'false_alarm_rate_quiet@{q}'] = sum(r['share'] > q for r in quiet) / len(quiet) if quiet else None
        out[f'false_alarm_rate_answerable@{q}'] = sum(r['share'] > q for r in answerable_non) / len(answerable_non) if answerable_non else None
    return out


def show(value) -> str:
    return '  -  ' if value is None else f'{value:.3f}'


def expected_max_shift(pool: np.ndarray, n: int) -> float:
    size = len(pool)
    i = np.arange(1, size + 1)
    weights = (i / size) ** n - ((i - 1) / size) ** n
    return float(pool @ weights) - float(pool.mean())


def main() -> None:
    parser = argparse.ArgumentParser(description='Window tests for design A on the official qrels: (1) whether documents with more windows pass the per-document question gate more often, relevant or not, and three window aggregations that would undo it; (3) the best monoT5 and JEV window of sampled quiet-day false alarms and hits, for reading')
    parser.add_argument('--qrels', type=Path, default=Path('ignored/cd2026-qrels.txt'))
    parser.add_argument('--db', type=Path, default=Path('docs.db'))
    parser.add_argument('--topic-quantile', type=float, default=0.6)
    parser.add_argument('--window', type=int, default=60)
    parser.add_argument('--question-warmup', type=int, default=20)
    parser.add_argument('--topic-warmup', type=int, default=30)
    parser.add_argument('--quantiles', type=float, nargs='+', default=[0.7, 0.8, 0.9])
    parser.add_argument('--window-words', type=int, default=200)
    parser.add_argument('--window-stride', type=int, default=100)
    parser.add_argument('--caches', default='cache/t6_p*', help='folders holding the pod window-score pickles (castorini__monot5-base-msmarco.pkl, autotrust__JEV-9B.pkl)')
    parser.add_argument('--window-store', type=Path, default=Path('runs/t6_windows'), help='where the per-pair window scores are kept once built, so later runs skip the caches')
    parser.add_argument('--agg-out', default='runs/t6w', help='prefix of the score files written per model and aggregation, for gate_sweep --replace-scores')
    parser.add_argument('--sample', type=int, default=50)
    parser.add_argument('--sample-quantile', type=float, default=0.8)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=Path, default=Path('docs/tuning_results/window_tests_official.json'))
    parser.add_argument('--reading-out', type=Path, default=Path('docs/tuning_results/window_reading_official'))
    args = parser.parse_args()
    began = time.monotonic()

    def log(message: str) -> None:
        print(f'[{time.monotonic() - began:6.0f}s] {message}', flush=True)

    built = design_records(args.qrels, args.db, args.topic_quantile, args.window, args.question_warmup, args.topic_warmup, log)
    topics, shortlist, records, judged, RelLevel = built['topics'], built['shortlist'], built['records'], built['judged'], built['RelLevel']
    all_days = built['all_days']

    db = sqlite3.connect(args.db)
    memo: dict[str, list[str]] = {}
    docs = sorted({doc for listed in shortlist.values() for doc in listed})
    for count, doc in enumerate(docs, 1):
        window_texts(db, doc, args.window_words, args.window_stride, memo)
        if count % 5000 == 0 or count == len(docs):
            log(f'windows for {count:,}/{len(docs):,} shortlist documents')
    windows = {doc: max(1, len(memo[doc])) for doc in docs}

    trailing: dict[tuple[str, str], float] = {}
    for tid in topics:
        recent: collections.deque = collections.deque()
        for day in all_days:
            listed = shortlist.get((tid, day), [])
            if recent:
                trailing[(tid, day)] = statistics.median(n for day_counts in recent for n in day_counts)
            if listed:
                recent.append([windows[doc] for doc in listed])
                if len(recent) > args.window:
                    recent.popleft()

    scored = [r for r in records if not r['warm'] and r['topic_open']]
    for r in scored:
        r['windows'] = windows[r['doc']]
        r['relative'] = r['windows'] / trailing[(r['tid'], r['day'])] if (r['tid'], r['day']) in trailing else None
    out: dict = {'settings': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                 'window_count_quantiles': {f'p{p}': sorted(windows.values())[int(p / 100 * (len(windows) - 1))] for p in (10, 25, 50, 75, 90)}}
    log('shortlist documents by window count: ' + ', '.join(f'{k} {v}' for k, v in out['window_count_quantiles'].items()))

    def table(name: str, groups: dict[str, list[dict]]) -> dict:
        result = {}
        q = args.sample_quantile
        log(f'{name}: pairs, relevant, hit rate, false-alarm rate on quiet / answerable question-days at q {q}, median monoT5 / JEV non-relevant, relevant')
        for label, rows in groups.items():
            cell = rates(rows, args.quantiles)
            result[label] = cell
            log(f"  {label:>10s} {cell['pairs']:7,d} {cell['relevant']:5d}  hit {show(cell[f'hit_rate@{q}'])}  fa {show(cell[f'false_alarm_rate_quiet@{q}'])} / {show(cell[f'false_alarm_rate_answerable@{q}'])}"
                f"  t5 {show(cell['median_t5_non_relevant'])} {show(cell['median_t5_relevant'])}  jev {show(cell['median_jev_non_relevant'])} {show(cell['median_jev_relevant'])}")
        return result

    raw_groups = collections.OrderedDict((bin_label(edge, RAW_BINS), []) for edge in RAW_BINS)
    for r in scored:
        raw_groups[bin_label(r['windows'], RAW_BINS)].append(r)
    out['by_window_count'] = table('by window count', raw_groups)
    relative_groups = collections.OrderedDict((bin_label(edge + 1e-9, RELATIVE_BINS), []) for edge in RELATIVE_BINS)
    for r in scored:
        if r['relative'] is not None:
            relative_groups[bin_label(r['relative'], RELATIVE_BINS)].append(r)
    out['by_window_count_relative_to_topic_last_60_days'] = table('by window count over the topic\'s trailing median', relative_groups)
    per_topic = {}
    for tid in topics:
        rows = [r for r in scored if r['tid'] == tid]
        middle = statistics.median(r['windows'] for r in rows)
        per_topic[tid] = {'median_windows': middle, **table(f'{tid} split at its median of {middle:g} windows',
                                                             {'short': [r for r in rows if r['windows'] <= middle], 'long': [r for r in rows if r['windows'] > middle]})}
    out['per_topic_short_long'] = per_topic

    cache_dirs = sorted(glob.glob(args.caches))
    window_scores: dict[str, dict[str, list[float]]] = {}
    for name, (short, model) in MODELS.items():
        store = args.window_store / f'{short}.pkl'
        if store.exists():
            loading = time.monotonic()
            window_scores[name] = pickle.load(store.open('rb'))
            log(f'{name}: loaded window scores for {len(window_scores[name]):,} pairs from {store} in {time.monotonic() - loading:.0f}s')
            continue
        files = [Path(d) / (model.replace('/', '__') + '.pkl') for d in cache_dirs]
        files = [f for f in files if f.exists()]
        if not files:
            log(f'{name}: no window caches under {args.caches}, so the aggregations and window reading are skipped')
            continue
        cached: dict[str, float] = {}
        for f in files:
            loading = time.monotonic()
            part = load_cache(f)
            cached.update(part)
            log(f'{name}: {len(part):,} window scores from {f} in {time.monotonic() - loading:.0f}s')
        stored = built['pair'][name]
        per_pair: dict[str, list[float]] = {}
        missing_pairs, mismatched, worst = 0, 0, 0.0
        building = time.monotonic()
        for count, key in enumerate(stored, 1):
            tid, day, doc, qid = key.split('|')
            topic = topics[tid]
            label = topic['label'].replace('-', ' ').replace('_', ' ')
            question = next(q['question'] for q in topic['questions'] if q['qid'] == qid)
            query = f'{label}: {question}'
            scores = [cached.get(pair_key(query, passage)) for passage in memo[doc]]
            if not scores or any(s is None for s in scores):
                missing_pairs += 1
                continue
            per_pair[key] = scores
            gap = abs(max(scores) - stored[key])
            worst = max(worst, gap)
            mismatched += gap > 1e-5
            if count % 100000 == 0 or count == len(stored):
                rate = count / (time.monotonic() - building)
                log(f'{name}: {count:,}/{len(stored):,} pairs matched to windows, {rate:,.0f}/s, eta {(len(stored) - count) / rate:.0f}s')
        log(f'{name}: {len(per_pair):,} pairs with every window scored, {missing_pairs:,} with a window missing; best window differs from the stored score on {mismatched:,} (largest gap {worst:.2e})')
        del cached
        if missing_pairs or mismatched:
            raise SystemExit(f'{name}: the caches do not reproduce the stored scores; copy every t6_p* cache folder from the pod')
        args.window_store.mkdir(parents=True, exist_ok=True)
        pickle.dump(per_pair, store.open('wb'))
        log(f'{name}: wrote {store}')
        window_scores[name] = per_pair

    if len(window_scores) == len(MODELS):
        aggregated: dict[str, dict[str, dict[str, float]]] = {'max': {}, 'top2': {}, 'second': {}, 'expmax': {}}
        for name in MODELS:
            per_pair = window_scores[name]
            for agg in aggregated:
                aggregated[agg][name] = {}
            for key, scores in per_pair.items():
                ordered = sorted(scores, reverse=True)
                aggregated['max'][name][key] = ordered[0]
                aggregated['top2'][name][key] = sum(ordered[:2]) / len(ordered[:2])
                aggregated['second'][name][key] = ordered[1] if len(ordered) > 1 else ordered[0]
            shifting = time.monotonic()
            for tid, topic in topics.items():
                for question in topic['questions']:
                    qid = question['qid']
                    recent: collections.deque = collections.deque()
                    for day in all_days:
                        keys = [f'{tid}|{day}|{doc}|{qid}' for doc in shortlist.get((tid, day), [])]
                        keys = [k for k in keys if k in per_pair]
                        pool = np.sort(np.concatenate(recent)) if recent else None
                        shifts = {}
                        for key in keys:
                            n = len(per_pair[key])
                            if pool is None or n == 1:
                                shifts[n] = 0.0
                            elif n not in shifts:
                                shifts[n] = expected_max_shift(pool, n) - expected_max_shift(pool, 1)
                            aggregated['expmax'][name][key] = aggregated['max'][name][key] - shifts[n]
                        if keys:
                            recent.append(np.array([s for key in keys for s in per_pair[key]]))
                            if len(recent) > args.window:
                                recent.popleft()
            log(f'{name}: expected-maximum shift from each question\'s last {args.window} days of window scores in {time.monotonic() - shifting:.0f}s')
            short = MODELS[name][0]
            for agg, by_model in aggregated.items():
                path = Path(f'{args.agg_out}_{short}_{agg}/pair_scores.json')
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({'tag': path.parent.name, 'model': MODELS[name][1], 'template': '{label}: {question}', 'aggregate': agg,
                                            'window_words': args.window_words, 'window_stride': args.window_stride, 'scores': by_model[name]}))
            log(f'{name}: wrote {", ".join(f"{args.agg_out}_{short}_{agg}" for agg in aggregated)}')

        out['aggregations'] = {}
        for agg, by_model in aggregated.items():
            variant = design_records(args.qrels, args.db, args.topic_quantile, args.window, args.question_warmup, args.topic_warmup, lambda m: None, by_model)
            rows = [r for r in variant['records'] if not r['warm'] and r['topic_open']]
            for r in rows:
                r['windows'] = windows[r['doc']]
            relevant = [r['share'] for r in rows if r['relevant']]
            non = [r['share'] for r in rows if not r['relevant']]
            cell = {'auc_share_relevant_vs_non_relevant': auc(relevant, non)}
            for q in args.quantiles:
                passed = [r for r in rows if r['share'] > q]
                cell[f'passed@{q}'] = len(passed)
                cell[f'relevant_passed@{q}'] = sum(r['relevant'] for r in passed)
                cell[f'quiet_day_passed@{q}'] = sum(not r['answerable'] for r in passed)
            middle = statistics.median(r['windows'] for r in rows)
            for part, chosen in (('short', [r for r in rows if r['windows'] <= middle]), ('long', [r for r in rows if r['windows'] > middle])):
                cell[f'{part}_hit_rate@{args.sample_quantile}'] = rates(chosen, [args.sample_quantile])[f'hit_rate@{args.sample_quantile}']
                cell[f'{part}_false_alarm_rate_quiet@{args.sample_quantile}'] = rates(chosen, [args.sample_quantile])[f'false_alarm_rate_quiet@{args.sample_quantile}']
            out['aggregations'][agg] = cell
            q = args.sample_quantile
            log(f"{agg:>7s}: AUC {cell['auc_share_relevant_vs_non_relevant']:.3f}; at q {q} passed {cell[f'passed@{q}']:,}, relevant {cell[f'relevant_passed@{q}']}, on quiet days {cell[f'quiet_day_passed@{q}']:,}; "
                f"hit rate short/long {show(cell[f'short_hit_rate@{q}'])}/{show(cell[f'long_hit_rate@{q}'])}, quiet false-alarm rate short/long {show(cell[f'short_false_alarm_rate_quiet@{q}'])}/{show(cell[f'long_false_alarm_rate_quiet@{q}'])}")

        q = args.sample_quantile
        question_text = {(tid, qq['qid']): qq['question'] for tid, topic in topics.items() for qq in topic['questions']}
        relevant_for = collections.defaultdict(list)
        for tid in topics:
            for day in judged.qrels[tid]:
                for qid in judged.eval_qids(tid, day):
                    for doc, rl in judged.get_qid(tid, day, qid).items():
                        if rl > RelLevel.NOT_RELEVANT:
                            relevant_for[(tid, day, doc)].append(f'{qid} {question_text.get((tid, qid))}')
        generator = random.Random(args.seed)

        def sample(rows: list[dict]) -> list[dict]:
            rows = rows[:]
            generator.shuffle(rows)
            seen, picked = set(), []
            for r in rows:
                if r['doc'] not in seen:
                    seen.add(r['doc'])
                    picked.append(r)
                if len(picked) == args.sample:
                    break
            return picked

        def reading(r: dict, kind: str) -> dict:
            key = f"{r['tid']}|{r['day']}|{r['doc']}|{r['qid']}"
            t5 = [math.exp(s) for s in window_scores['t5:lq'][key]]
            jev = [math.exp(s) for s in window_scores['jev:lq'][key]]
            best_t5, best_jev = int(np.argmax(t5)), int(np.argmax(jev))
            return {'kind': kind, 'topic': r['tid'], 'label': topics[r['tid']]['label'], 'day': r['day'], 'qid': r['qid'], 'question': question_text[(r['tid'], r['qid'])],
                    'doc': r['doc'], 'grade': r['grade'], 'question_day': 'answerable' if r['answerable'] else 'quiet', 'topic_rank': r['rank'],
                    'mix': round(r['probability'], 4), 'share_of_history': round(r['share'], 3), 'windows': len(t5),
                    'relevant_to_other_questions_that_day': [x for x in relevant_for.get((r['tid'], r['day'], r['doc']), []) if not x.startswith(r['qid'] + ' ')],
                    't5_windows': [round(p, 4) for p in t5], 'jev_windows': [round(p, 4) for p in jev],
                    't5_best': best_t5, 'jev_best': best_jev, 't5_best_text': memo[r['doc']][best_t5], 'jev_best_text': memo[r['doc']][best_jev]}

        false_alarms = sample([r for r in scored if not r['relevant'] and not r['answerable'] and r['share'] > q])
        hits = sample([r for r in scored if r['relevant'] and r['share'] > q])
        chosen = [reading(r, 'quiet-day false alarm') for r in false_alarms] + [reading(r, 'hit') for r in hits]
        args.reading_out.with_suffix('.json').write_text(json.dumps({'settings': {'design': 'A', 'question_quantile': q, 'seed': args.seed, 'qrels': str(args.qrels)}, 'examples': chosen}, indent=1))
        lines = ['# Best windows of sampled quiet-day false alarms and hits', '',
                 f'Design A at question quantile {q}, official qrels, {len(false_alarms)} quiet-day false alarms and {len(hits)} hits drawn at random (seed {args.seed}), one per document.', '']
        for number, e in enumerate(chosen, 1):
            lines += [f"## {number}. {e['kind']} · {e['topic']} {e['qid']} · {e['day']}", '', f"**Question:** {e['question']}", '',
                      f"- doc {e['doc']}, grade {e['grade']}, topic rank {e['topic_rank']}, {e['windows']} windows; mix {e['mix']}, share of history {e['share_of_history']}",
                      f"- monoT5 windows: {', '.join(f'{p:.3f}' for p in e['t5_windows'])}",
                      f"- JEV windows: {', '.join(f'{p:.3f}' for p in e['jev_windows'])}"]
            if e['relevant_to_other_questions_that_day']:
                lines.append('- relevant that day to: ' + '; '.join(e['relevant_to_other_questions_that_day']))
            if e['t5_best'] == e['jev_best']:
                lines += ['', f"**Best window of both models ({e['t5_best'] + 1}):**", '', '> ' + e['t5_best_text'], '']
            else:
                lines += ['', f"**monoT5's best window ({e['t5_best'] + 1}):**", '', '> ' + e['t5_best_text'], '',
                          f"**JEV's best window ({e['jev_best'] + 1}):**", '', '> ' + e['jev_best_text'], '']
        args.reading_out.with_suffix('.md').write_text('\n'.join(lines))
        log(f'wrote {args.reading_out}.json and .md: {len(false_alarms)} quiet-day false alarms, {len(hits)} hits')

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    log(f'wrote {args.out}')


if __name__ == '__main__':
    main()
