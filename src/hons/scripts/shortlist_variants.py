import argparse
import json
import multiprocessing
import sqlite3
import time
from pathlib import Path

from hons.scripts.score import days_of, load_judgments

WORKER: dict = {}
DEPTH = 100
QUESTION_QUERIES = ('q', 'lqn')


def question_query(topic: dict, question: str, kind: str) -> str:
    if kind == 'q':
        return question
    label = topic['label'].replace('-', ' ').replace('_', ' ')
    return f"{label}: {question} {topic['narrative']}"


def init_worker(db_path: str, topics_path: str) -> None:
    from hons.scripts.topic_pairs import topic_query

    WORKER['db'] = sqlite3.connect(db_path)
    topics = {t['tid']: t for t in (json.loads(line) for line in open(topics_path) if line.strip())}
    WORKER['topics'] = topics
    WORKER['topic_query'] = {tid: topic_query(t, 'label_narrative_questions') for tid, t in topics.items()}
    WORKER['questions'] = {(tid, q['qid']): q['question'] for tid, t in topics.items() for q in t['questions']}


def day_lists(job: tuple[str, list[tuple[str, str]]]) -> tuple[str, dict, float]:
    from hons.scripts.topic_pairs import day_rankings

    day, wanted = job
    began = time.monotonic()
    topics = WORKER['topics']
    queries = {f'topic|{tid}': WORKER['topic_query'][tid] for tid in {tid for tid, _ in wanted}}
    for tid, qid in wanted:
        for kind in QUESTION_QUERIES:
            queries[f'{kind}|{tid}|{qid}'] = question_query(topics[tid], WORKER['questions'][(tid, qid)], kind)
    ranked = day_rankings(WORKER['db'], day, queries, DEPTH)
    return day, {key: ids[:DEPTH] for key, (ids, _) in ranked.items()}, time.monotonic() - began


def rrf(lists: list[list[str]], k: int) -> list[str]:
    fused: dict[str, float] = {}
    for ranking in lists:
        for rank, doc in enumerate(ranking, 1):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(fused, key=lambda doc: -fused[doc])


def union(first: list[str], second: list[str]) -> list[str]:
    seen = list(first)
    for doc in second:
        if doc not in seen:
            seen.append(doc)
    return seen


def variants(topic: list[str], own: dict[str, list[str]], rrf_k: int) -> dict[str, list[str]]:
    out = {f'E@{k}': topic[:k] for k in (3, 5, 10, 20, 50)}
    for kind, ranking in own.items():
        name = 'Q' if kind == 'q' else 'B'
        for k in (5, 10, 20):
            out[f'{name}@{k}'] = ranking[:k]
        fused = rrf([topic, ranking], rrf_k)
        for k in (5, 10, 20):
            out[f'RRF(E,{name})@{k}'] = fused[:k]
        for m in (1, 2, 3, 5):
            out[f'E@5+{name}@{m}'] = union(topic[:5], ranking[:m])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description='Oracle ceiling and query fixes for the topic shortlist: on every day with a judged relevant document, rebuild the topic search E and two question BM25 searches (question only, and label: question narrative) with the same per-day BM25, then score E at several depths, RRF of E with each question list, and E top 5 plus each question list top m; recall is over relevant pairs and the ceiling is the share of answerable question-days with a relevant document among the candidates')
    parser.add_argument('--topics', type=Path, required=True)
    parser.add_argument('--judgments', type=Path, nargs='+', required=True)
    parser.add_argument('--db', type=Path, default=Path('docs.db'))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--rrf-k', type=int, default=60)
    parser.add_argument('--out', type=Path, default=Path('docs/tuning_results/shortlist_variants_8.json'))
    args = parser.parse_args()
    start = time.monotonic()

    judged: dict[tuple[str, str], set[str]] = {}
    for path in args.judgments:
        for key, docs in load_judgments(path).items():
            judged.setdefault(key, set()).update(docs)
    doc_day = days_of(args.db, set().union(*judged.values()))
    relevant: dict[tuple[str, str, str], set[str]] = {}
    for (tid, qid), docs in judged.items():
        for doc in docs:
            if doc in doc_day:
                relevant.setdefault((tid, qid, doc_day[doc]), set()).add(doc)
    by_day: dict[str, list[tuple[str, str]]] = {}
    for tid, qid, day in relevant:
        by_day.setdefault(day, []).append((tid, qid))
    pairs = sum(len(docs) for docs in relevant.values())
    print(f'judgments loaded in {time.monotonic() - start:.0f}s: {pairs} relevant pairs, {len(relevant)} answerable question-days on {len(by_day)} days; '
          f'per day one topic search per topic and {len(QUESTION_QUERIES)} question searches per answerable question, depth {DEPTH}, {args.workers} workers', flush=True)

    lists: dict[str, dict] = {}
    loop_start = time.monotonic()
    worker_seconds = 0.0
    jobs = sorted(by_day.items())
    context = multiprocessing.get_context('spawn')
    with context.Pool(args.workers, initializer=init_worker, initargs=(str(args.db), str(args.topics))) as pool:
        for number, (day, found, taken) in enumerate(pool.imap_unordered(day_lists, jobs), 1):
            lists[day] = found
            worker_seconds += taken
            if number in (1, 8) or number % 50 == 0 or number == len(jobs):
                elapsed = time.monotonic() - loop_start
                rate = number / elapsed * 60
                eta = (len(jobs) - number) / rate if rate else 0.0
                print(f'day {number}/{len(jobs)}: {elapsed / 60:.1f} min elapsed, {rate:.0f} days/min, ETA {eta:.1f} min, mean {worker_seconds / number:.1f}s of worker time a day', flush=True)

    groups = {'8 topics': lambda tid: True, '6 tuning': lambda tid: tid.startswith('test_')}
    groups.update({tid.replace('_cd2026', ''): (lambda t: lambda tid: tid == t)(tid) for tid in sorted({tid for tid, _, _ in relevant})})
    tally: dict[str, dict[str, list[float]]] = {}
    for (tid, qid, day), docs in relevant.items():
        found = lists[day]
        own = {kind: found[f'{kind}|{tid}|{qid}'] for kind in QUESTION_QUERIES}
        for name, candidates in variants(found[f'topic|{tid}'], own, args.rrf_k).items():
            hits = len(docs & set(candidates))
            for group, member in groups.items():
                if member(tid):
                    row = tally.setdefault(group, {}).setdefault(name, [0, 0, 0, 0, 0])
                    row[0] += hits
                    row[1] += len(docs)
                    row[2] += 1 if hits else 0
                    row[3] += 1
                    row[4] += len(candidates)
    summary = {group: {name: {'recall': r[0] / r[1], 'ceiling': r[2] / r[3], 'candidates': r[4] / r[3], 'pairs': r[1], 'question_days': r[3]}
                       for name, r in rows.items()} for group, rows in tally.items()}
    for group, rows in summary.items():
        first = next(iter(rows.values()))
        print(f'\n{group}: {first["pairs"]} relevant pairs, {first["question_days"]} answerable question-days', flush=True)
        for name, row in rows.items():
            print(f'  {name:16s} recall {row["recall"]:.3f}  ceiling {row["ceiling"]:.3f}  candidates {row["candidates"]:.1f}', flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'rrf_k': args.rrf_k, 'depth': DEPTH, 'summary': summary}, indent=1))
    print(f'wrote {args.out} ({time.monotonic() - start:.0f}s since start)', flush=True)


if __name__ == '__main__':
    main()
