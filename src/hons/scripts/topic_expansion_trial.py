import argparse
import bisect
import collections
import glob
import json
import multiprocessing
import sqlite3
import statistics
import time
from array import array
from pathlib import Path

from hons.scripts.gate_sweep import SETS, TEST_SPLIT, history_fire
from hons.scripts.topic_pairs import day_rankings, topic_query

STORED = {'dev': 'runs/gx_ad_t5_lq/pair_scores.json', 'test': 'runs/t6_t5_lq_p*/pair_scores.json'}
WORKER: dict = {}


def init_worker(db_path: str, queries: dict[str, str], keep: int) -> None:
    WORKER['db'] = sqlite3.connect(db_path)
    WORKER['queries'] = queries
    WORKER['keep'] = keep


def rank_day(day: str) -> tuple[str, dict[str, tuple[list[str], array]]]:
    found = day_rankings(WORKER['db'], day, WORKER['queries'], 10 ** 6)
    return day, {tid: (ids[:WORKER['keep']], array('d', sorted(scores))) for tid, (ids, scores) in found.items()}


def at_rank(ascending: array, rank: int) -> float | None:
    return ascending[-rank] if len(ascending) >= rank else None


def signal(ascending: array, reference: int | None) -> float:
    top = at_rank(ascending, 1)
    if top is None:
        return 0.0
    if reference is None:
        return top
    below = at_rank(ascending, reference)
    return top - below if below is not None else 0.0


def passing(ascending: array, reference: int | None, history: list[float], quantile: float, floor: int) -> int:
    base = 0.0 if reference is None else at_rank(ascending, reference)
    if base is None or not history:
        return min(floor, len(ascending))
    count = min(floor, len(ascending))
    while count < len(ascending) and bisect.bisect_left(history, ascending[-(count + 1)] - base) / len(history) > quantile:
        count += 1
    return count


def summary(counts: list[int], floor: int) -> dict:
    if not counts:
        return {'speaking_days': 0}
    ordered = sorted(counts)
    pick = lambda q: ordered[min(len(ordered) - 1, int(q * len(ordered)))]
    return {'speaking_days': len(counts), 'expanded_days': sum(1 for c in counts if c > floor),
            'expanded_share': round(sum(1 for c in counts if c > floor) / len(counts), 4),
            'mean': round(statistics.mean(counts), 3), 'median': pick(0.5), 'p90': pick(0.9), 'p95': pick(0.95),
            'p99': pick(0.99), 'max': ordered[-1], 'extra_docs': sum(c - floor for c in counts)}


def main() -> None:
    parser = argparse.ArgumentParser(description='Count, without models or judgments, how many documents a per-document topic gate would pass: the day-level BM25 gap gate decides whether a topic speaks, the top documents are always kept, and documents below them join if they pass an expansion test against the topic\'s own history')
    parser.add_argument('--sets', nargs='+', choices=['dev', 'test'], default=['dev', 'test'], help='topic sets; test is only its tuning topics from docs/test_split.json')
    parser.add_argument('--db', type=Path, default=Path('docs.db'))
    parser.add_argument('--gate-quantile', type=float, default=0.6, help='history quantile of the day-level BM25 gap (top score minus 10th) that decides whether a topic speaks')
    parser.add_argument('--floor', type=int, default=5, help='documents always kept when a topic speaks, and during its warm-up')
    parser.add_argument('--references', type=int, nargs='+', default=[10, 50, 100], help='gap variants: a document\'s score minus the day\'s score at this rank, against the history of the top score minus it')
    parser.add_argument('--expansion-quantiles', type=float, nargs='+', default=[0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99])
    parser.add_argument('--window', type=int, default=60)
    parser.add_argument('--warmup', type=int, default=30)
    parser.add_argument('--largest', type=int, default=15, help='largest candidate sets to list for each variant and quantile')
    parser.add_argument('--keep-ids', type=int, default=100, help='document ids kept per topic-day, so the extra documents can be listed')
    parser.add_argument('--extras-variant', default='gap@100', help='variant whose extra documents are written (gap@<rank> or best)')
    parser.add_argument('--extras-quantile', type=float, default=0.5, help='expansion quantile whose extra documents are written; must be one of --expansion-quantiles')
    parser.add_argument('--extras-out', type=Path, default=Path('docs/tuning_results/topic_expansion_extras'), help='prefix of the files listing, per set, the documents below the top ones that the chosen variant adds: <prefix>_<set>.json, keyed tid|day with the set\'s own topic ids')
    parser.add_argument('--workers', type=int, default=14)
    parser.add_argument('--out', type=Path, default=Path('docs/tuning_results/topic_expansion_trial.json'))
    args = parser.parse_args()
    began = time.monotonic()

    def log(message: str) -> None:
        print(f'[{time.monotonic() - began:7.0f}s] {message}', flush=True)

    tuning = set(json.load(open(TEST_SPLIT))['tuning'])
    topics, origin = {}, {}
    for set_name in args.sets:
        for line in open(SETS[set_name]['topics']):
            if not line.strip():
                continue
            topic = json.loads(line)
            if SETS[set_name].get('only') == 'tuning' and topic['tid'] not in tuning:
                continue
            tid = f'{set_name}_{topic["tid"]}'
            topics[tid] = topic
            origin[tid] = (set_name, topic['tid'])
    queries = {tid: topic_query(topic, 'label_narrative_questions') for tid, topic in topics.items()}
    questions = {tid: len(topic['questions']) for tid, topic in topics.items()}
    log(f'topics: {", ".join(sorted(topics))} ({sum(questions.values())} questions)')

    db = sqlite3.connect(args.db)
    days = [row[0] for row in db.execute('select distinct day from documents order by day')]
    db.close()
    log(f'topic BM25 search over every document of {len(days)} days, {args.workers} workers')
    rankings: dict[str, dict[str, tuple[list[str], array]]] = {}
    started = time.monotonic()
    if args.extras_quantile not in args.expansion_quantiles:
        raise SystemExit(f'--extras-quantile {args.extras_quantile} is not among --expansion-quantiles')
    if args.extras_variant not in [f'gap@{r}' for r in args.references] + ['best']:
        raise SystemExit(f'--extras-variant {args.extras_variant} is not best or gap@ one of --references')
    with multiprocessing.Pool(args.workers, initializer=init_worker, initargs=(str(args.db), queries, args.keep_ids)) as pool:
        for number, (day, found) in enumerate(pool.imap_unordered(rank_day, days, chunksize=4), 1):
            rankings[day] = found
            if number in (1, 10) or number % 100 == 0 or number == len(days):
                elapsed = time.monotonic() - started
                log(f'  day {number}/{len(days)}: {number / elapsed:.1f} days/s, ETA {elapsed / number * (len(days) - number):.0f}s')
    depth = collections.Counter(len(rankings[day][tid][1]) for day in days for tid in topics)
    log(f'documents ranked per topic-day: min {min(depth)}, max {max(depth)}')

    stored_series, stored_shortlist = {}, {}
    for set_name in args.sets:
        for path in sorted(glob.glob(STORED[set_name])):
            data = json.load(open(path))
            for raw, by_day in data.get('series', {}).items():
                stored_series.setdefault(f'{set_name}_{raw}', {}).update(by_day)
            for key, docs in data['shortlist'].items():
                raw, day = key.split('|')
                stored_shortlist[(f'{set_name}_{raw}', day)] = docs[:args.floor]
    score_off = shortlist_off = checked = 0
    for tid in topics:
        for day, stored in stored_series.get(tid, {}).items():
            ascending = rankings[day][tid][1]
            mine = [ascending[-i] for i in range(1, min(len(stored), len(ascending)) + 1)]
            checked += 1
            if len(mine) != len(stored) or any(abs(a - b) > 1e-6 for a, b in zip(mine, stored)):
                score_off += 1
            if (tid, day) in stored_shortlist and stored_shortlist[(tid, day)] != rankings[day][tid][0][:args.floor]:
                shortlist_off += 1
    log(f'check against the stored topic search: {checked} topic-days, {score_off} with different top-20 scores, {shortlist_off} with a different top {args.floor}')

    variants = [(f'gap@{r}', r) for r in args.references] + [('best', None)]
    results = {name: {q: [] for q in args.expansion_quantiles} for name, _ in variants}
    largest = {name: {q: [] for q in args.expansion_quantiles} for name, _ in variants}
    per_topic = {name: {q: {} for q in args.expansion_quantiles} for name, _ in variants}
    gate_check = 0
    gate_differs: list[str] = []
    extras: dict[str, dict[str, list[str]]] = {set_name: {} for set_name in args.sets}
    truncated = 0
    for tid in topics:
        gap10 = [(day, signal(rankings[day][tid][1], 10)) for day in days]
        fired = history_fire(gap10, 'quantile', args.gate_quantile, args.window, args.warmup, True)
        if tid in stored_series and len(stored_series[tid]) == len(days):
            stored_gap = [(day, (s[0] - s[9]) if len(s) > 9 else 0.0) for day in days for s in [stored_series[tid].get(day) or [0.0]]]
            if history_fire(stored_gap, 'quantile', args.gate_quantile, args.window, args.warmup, True) != fired:
                gate_differs.append(tid)
        histories = {name: collections.deque() for name, _ in variants}
        ranked = {name: [] for name, _ in variants}
        speaking = 0
        for index, day in enumerate(days):
            ascending = rankings[day][tid][1]
            values = {name: signal(ascending, r) for name, r in variants}
            warm = index < args.warmup
            if day in fired:
                speaking += 1
                for name, r in variants:
                    for q in args.expansion_quantiles:
                        count = min(args.floor, len(ascending)) if warm else passing(ascending, r, ranked[name], q, args.floor)
                        results[name][q].append(count)
                        cell = per_topic[name][q].setdefault(tid, [])
                        cell.append(count)
                        if count > args.floor:
                            largest[name][q].append((count, tid, day))
                            if name == args.extras_variant and q == args.extras_quantile:
                                set_name, raw = origin[tid]
                                ids = rankings[day][tid][0]
                                truncated += count > len(ids)
                                extras[set_name][f'{raw}|{day}'] = ids[args.floor:count]
            for name, _ in variants:
                histories[name].append(values[name])
                bisect.insort(ranked[name], values[name])
                if len(histories[name]) > args.window:
                    del ranked[name][bisect.bisect_left(ranked[name], histories[name].popleft())]
        gate_check += speaking
    log(f'day-level BM25 gap gate at quantile {args.gate_quantile}: {gate_check} speaking topic-days of {len(topics) * len(days)}; '
        f'differs from the gate on the stored series for {gate_differs or "no topic"}')

    out = {'settings': {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, 'topics': sorted(topics), 'days': len(days)},
           'check': {'topic_days_checked': checked, 'top20_scores_differ': score_off, 'shortlist_differs': shortlist_off, 'gate_differs': gate_differs},
           'speaking_topic_days': gate_check, 'variants': {}}
    for name, _ in variants:
        out['variants'][name] = {}
        for q in args.expansion_quantiles:
            counts = results[name][q]
            topics_summary = {tid: {**summary(c, args.floor), 'extra_pairs': sum(x - args.floor for x in c) * questions[tid]} for tid, c in per_topic[name][q].items()}
            out['variants'][name][str(q)] = {**summary(counts, args.floor), 'extra_pairs': sum(t['extra_pairs'] for t in topics_summary.values()),
                                             'topics': topics_summary,
                                             'largest': [{'candidates': c, 'topic': t, 'day': d} for c, t, d in sorted(largest[name][q], reverse=True)[:args.largest]]}
            s = out['variants'][name][str(q)]
            log(f'{name:8s} q {q:<5}: expanded on {s["expanded_days"]:4d} of {s["speaking_days"]} speaking days ({s["expanded_share"]:.1%}), '
                f'median {s["median"]}, p95 {s["p95"]}, p99 {s["p99"]}, max {s["max"]}, {s["extra_docs"]:,} extra documents, {s["extra_pairs"]:,} extra pairs')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    log(f'wrote {args.out}')
    if truncated:
        log(f'!! {truncated} topic-days pass more documents than --keep-ids {args.keep_ids}; their extra lists are cut there')
    for set_name, listed in extras.items():
        path = args.extras_out.parent / f'{args.extras_out.name}_{set_name}.json'
        path.write_text(json.dumps(dict(sorted(listed.items())), indent=1))
        log(f'wrote {path}: {args.extras_variant} at expansion quantile {args.extras_quantile} adds {sum(len(d) for d in listed.values())} documents on {len(listed)} {set_name} topic-days')


if __name__ == '__main__':
    main()
