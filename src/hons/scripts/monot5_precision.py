import argparse
import bisect
import collections
import json
import math
import time
from pathlib import Path

from hons.scripts.gate_separability import design_records

LEVELS = [0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995]
SHARES = [0.5, 0.8, 0.9, 0.95, 0.99]
NEVER_SEEN_RATES = [(0.2, 0.10), (0.5, 0.23), (1.01, 0.17)]


def never_seen_rate(mix: float) -> float:
    for high, rate in NEVER_SEEN_RATES:
        if mix < high:
            return rate
    return NEVER_SEEN_RATES[-1][1]


def summarise(rows: list[dict], total_relevant: int) -> dict:
    relevant = sum(r['relevant'] for r in rows)
    seen_non = sum(r['exposure'] == 'seen' for r in rows)
    never = [r for r in rows if r['exposure'] == 'never seen']
    expected = sum(never_seen_rate(r['probability']) for r in never)
    seen_total = relevant + seen_non
    return {'pairs': len(rows), 'relevant': relevant, 'seen_not_relevant': seen_non, 'never_seen': len(never),
            'precision_floor': relevant / len(rows) if rows else None,
            'precision_seen_only': relevant / seen_total if seen_total else None,
            'precision_estimate': (relevant + expected) / len(rows) if rows else None,
            'recall': relevant / total_relevant}


def show(value) -> str:
    return '  -  ' if value is None else f'{value:.3f}'


def main() -> None:
    parser = argparse.ArgumentParser(description='How precise a high monoT5 score is on the official qrels of the test tuning topics, by fixed level and by rank against the question\'s own history of daily best monoT5 scores, with the pairs no assessor saw kept apart; and what returning such pairs regardless of design A\'s gate would add')
    parser.add_argument('--qrels', type=Path, default=Path('ignored/cd2026-qrels.txt'))
    parser.add_argument('--db', type=Path, default=Path('docs.db'))
    parser.add_argument('--topic-quantile', type=float, default=0.6)
    parser.add_argument('--window', type=int, default=60)
    parser.add_argument('--question-warmup', type=int, default=20)
    parser.add_argument('--topic-warmup', type=int, default=30)
    parser.add_argument('--gate-quantile', type=float, default=0.8)
    parser.add_argument('--out', type=Path, default=Path('docs/tuning_results/monot5_precision_official.json'))
    args = parser.parse_args()
    began = time.monotonic()

    def log(message: str) -> None:
        print(f'[{time.monotonic() - began:6.0f}s] {message}', flush=True)

    built = design_records(args.qrels, args.db, args.topic_quantile, args.window, args.question_warmup, args.topic_warmup, log)
    topics, shortlist, records, pair, all_days = built['topics'], built['shortlist'], built['records'], built['pair'], built['all_days']
    seen: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    for line in args.qrels.read_text().splitlines():
        tid, day, _, doc, rel = line.split()
        if tid in topics and doc != 'qranking' and rel != 'unjudged':
            seen[(tid, day)].add(doc)
    for r in records:
        r['exposure'] = 'relevant' if r['relevant'] else 'seen' if r['doc'] in seen[(r['tid'], r['day'])] else 'never seen'

    t5_share: dict[tuple[str, str, str, str], float | None] = {}
    for tid, topic in topics.items():
        for question in topic['questions']:
            qid = question['qid']
            recent: collections.deque = collections.deque()
            ranked: list[float] = []
            for day in all_days:
                values = {doc: pair['t5:lq'][f'{tid}|{day}|{doc}|{qid}'] for doc in shortlist.get((tid, day), []) if f'{tid}|{day}|{doc}|{qid}' in pair['t5:lq']}
                for doc, value in values.items():
                    t5_share[(tid, qid, day, doc)] = bisect.bisect_left(ranked, value) / len(recent) if len(recent) >= args.question_warmup else None
                if values:
                    best = max(values.values())
                    recent.append(best)
                    bisect.insort(ranked, best)
                    if len(recent) > args.window:
                        del ranked[bisect.bisect_left(ranked, recent.popleft())]
    for r in records:
        r['t5_share'] = t5_share[(r['tid'], r['qid'], r['day'], r['doc'])]
    total = built['total_relevant']
    log(f'{len(records):,} pairs on judged question-days, {sum(r["relevant"] for r in records)} relevant of {total} judged relevant; '
        f'{sum(r["exposure"] == "seen" for r in records):,} seen and not relevant, {sum(r["exposure"] == "never seen" for r in records):,} never seen')

    out: dict = {'settings': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, 'never_seen_rates_by_mix': NEVER_SEEN_RATES, 'total_relevant': total}
    header = 'pairs  relevant  seen-NR  never-seen  precision floor / seen only / estimate   recall'

    def table(name: str, key: str, levels: list[float], rows: list[dict]) -> dict:
        result = {}
        log(f'{name}: {header}')
        for level in levels:
            cell = summarise([r for r in rows if r[key] is not None and r[key] >= level], total)
            result[str(level)] = cell
            log(f"  >= {level:<6} {cell['pairs']:7,d} {cell['relevant']:6d} {cell['seen_not_relevant']:7,d} {cell['never_seen']:8,d}      "
                f"{show(cell['precision_floor'])} / {show(cell['precision_seen_only'])} / {show(cell['precision_estimate'])}   {cell['recall']:.3f}")
        return result

    out['monot5_level'] = table('monoT5 probability at or above', 't5', LEVELS, records)
    out['jev_level'] = table('JEV probability at or above (for comparison)', 'jev', LEVELS, records)
    out['mix_level'] = table('mix probability at or above (for comparison)', 'probability', LEVELS, records)
    out['monot5_history_share'] = table("share of the question's last 60 daily best monoT5 scores beaten", 't5_share', SHARES, records)

    top = [r for r in records if r['t5'] >= 0.95]
    out['monot5_0.95_by_topic'] = {}
    log('monoT5 >= .95 by topic: pairs, relevant, seen not relevant, never seen')
    for tid in topics:
        cell = summarise([r for r in top if r['tid'] == tid], total)
        out['monot5_0.95_by_topic'][tid] = cell
        log(f"  {tid} {cell['pairs']:5d} {cell['relevant']:5d} {cell['seen_not_relevant']:5d} {cell['never_seen']:5d}  floor {show(cell['precision_floor'])}  seen only {show(cell['precision_seen_only'])}")

    q = args.gate_quantile
    gated = [r for r in records if not r['warm'] and r['topic_open']]
    blocked = [r for r in gated if r['share'] <= q]
    closed = [r for r in records if not r['warm'] and not r['topic_open']]
    log(f'design A at q {q}: {len(gated):,} pairs reach the question gate, {sum(r["relevant"] for r in blocked)} relevant blocked by it; {sum(r["relevant"] for r in closed)} relevant on days the topic gate is closed')
    override = {}
    log('returning blocked pairs anyway: relevant added, seen not relevant, never seen, precision floor / seen only / estimate')
    for scope, rows in (('question gate blocked', blocked), ('topic gate closed', closed)):
        override[scope] = {}
        for key, levels in (('t5', [0.9, 0.95, 0.98, 0.99]), ('t5_share', [0.95, 0.99])):
            for level in levels:
                cell = summarise([r for r in rows if r[key] is not None and r[key] >= level], total)
                override[scope][f'{key}>={level}'] = cell
                log(f"  {scope:22s} {key:8s} >= {level:<5} added {cell['relevant']:4d} relevant, {cell['seen_not_relevant']:5,d} seen-NR, {cell['never_seen']:5,d} never seen   "
                    f"{show(cell['precision_floor'])} / {show(cell['precision_seen_only'])} / {show(cell['precision_estimate'])}")
    out['override_design_a'] = override
    missed = [r for r in blocked if r['relevant']]
    out['blocked_relevant_monot5_quantiles'] = {f'p{p}': sorted(r['t5'] for r in missed)[int(p / 100 * (len(missed) - 1))] for p in (50, 75, 90, 95)} if missed else {}
    log('monoT5 on the relevant pairs the question gate blocks: ' + ', '.join(f'{k} {v:.3f}' for k, v in out['blocked_relevant_monot5_quantiles'].items()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    log(f'wrote {args.out}')


if __name__ == '__main__':
    main()
