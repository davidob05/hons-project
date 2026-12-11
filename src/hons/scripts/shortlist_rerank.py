import argparse
import itertools
import json
import sqlite3
import time
from pathlib import Path

from hons.scripts.score import days_of, load_judgments
from hons.scripts.topic_system import DayIndex


def load_scores(paths: list[Path]) -> tuple[dict[str, float], dict[str, list[str]]]:
    scores: dict[str, float] = {}
    shortlist: dict[str, list[str]] = {}
    for path in paths:
        data = json.load(open(path))
        scores.update(data['scores'])
        shortlist.update(data['shortlist'])
    return scores, shortlist


def ranks(docs: list[str], value) -> dict[str, int]:
    return {doc: rank for rank, doc in enumerate(sorted(docs, key=lambda doc: -value(doc)), 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description='Rank the topic-first shortlist (the topic\'s top BM25 documents each day, offered to every question of the topic) on the judged dev days by BM25, monoT5, JEV and every reciprocal rank fusion of them, from saved pair scores, and write one run per system')
    parser.add_argument('--jev', type=Path, nargs='+', default=[Path('runs/gx_tgl9_lq/pair_scores.json')])
    parser.add_argument('--monot5', type=Path, nargs='+', default=[Path('runs/gx_tg_001_lq/pair_scores.json'), Path('runs/gx_tg_002_lq/pair_scores.json')])
    parser.add_argument('--topics', type=Path, default=Path('data/dev-topics-all-docs.jsonl'))
    parser.add_argument('--judgments', type=Path, nargs='+', default=[Path('data/dev-topics-all-docs.jsonl'), Path('data/silver-judgments.jsonl')])
    parser.add_argument('--db', type=Path, default=Path('docs.db'))
    parser.add_argument('--shortlist', type=int, default=5)
    parser.add_argument('--depth', type=int, default=3)
    parser.add_argument('--rrf-k', type=int, default=60)
    parser.add_argument('--out-dir', type=Path, default=Path('runs/dev_shortlist'))
    args = parser.parse_args()
    start = time.monotonic()

    topics = {}
    for line in open(args.topics):
        if line.strip():
            topic = json.loads(line)
            topics[topic['tid']] = topic
    judged: dict[tuple[str, str], set[str]] = {}
    for path in args.judgments:
        for key, docs in load_judgments(path).items():
            judged.setdefault(key, set()).update(docs)
    doc_day = days_of(args.db, set().union(*judged.values()))
    judged_days = {(tid, doc_day[doc]) for (tid, _), docs in judged.items() for doc in docs if doc in doc_day}
    jev, shortlist = load_scores(args.jev)
    monot5, monot5_shortlist = load_scores(args.monot5)
    todo = sorted((key.split('|')[0], key.split('|')[1]) for key in shortlist if tuple(key.split('|')) in judged_days)
    print(f'{len(shortlist)} shortlisted topic-days with JEV scores, {len(todo)} of them judged; {len(judged_days)} judged topic-days in all', flush=True)

    base = ['topic', 'bm25', 'monot5', 'jev']
    fusions = [combo for size in (2, 3) for combo in itertools.combinations(['bm25', 'monot5', 'jev'], size)]
    systems = base + ['+'.join(combo) for combo in fusions]
    db = sqlite3.connect(args.db)
    all_days = [row[0] for row in db.execute('select distinct day from documents order by day')]
    results = {name: {tid: {day: [] for day in all_days} for tid in topics} for name in systems}
    labels = {tid: topic['label'].replace('-', ' ').replace('_', ' ') for tid, topic in topics.items()}
    k = args.rrf_k
    missing = 0
    for number, (tid, day) in enumerate(todo, 1):
        docs = shortlist[f'{tid}|{day}'][:args.shortlist]
        if monot5_shortlist.get(f'{tid}|{day}', [])[:args.shortlist] != docs:
            raise SystemExit(f'the monoT5 and JEV shortlists differ on {tid} {day}')
        index = DayIndex(db.execute('select id, text from documents where day=?', (day,)).fetchall())
        entries: dict[str, list] = {name: [] for name in systems}
        for q in topics[tid]['questions']:
            qid = q['qid']
            keys = {doc: f'{tid}|{day}|{doc}|{qid}' for doc in docs}
            if any(keys[doc] not in jev or keys[doc] not in monot5 for doc in docs):
                missing += 1
                continue
            own = {doc: value for value, doc in index.scores(f"{labels[tid]}: {q['question']} {topics[tid]['narrative']}", docs)}
            rank = {'topic': {doc: i for i, doc in enumerate(docs, 1)},
                    'bm25': ranks(docs, lambda doc: own.get(doc, -1e9)),
                    'monot5': ranks(docs, lambda doc: monot5[keys[doc]]),
                    'jev': ranks(docs, lambda doc: jev[keys[doc]])}
            values = {name: {doc: 1 / (k + rank[name][doc]) for doc in docs} for name in base}
            for combo in fusions:
                values['+'.join(combo)] = {doc: sum(1 / (k + rank[name][doc]) for name in combo) for doc in docs}
            for name in systems:
                ordered = sorted(docs, key=lambda doc: -values[name][doc])[:args.depth]
                entries[name].append((values[name][ordered[0]], qid, q['question'], [{'doc_id': doc, 'score': values[name][doc]} for doc in ordered]))
        for name in systems:
            chosen = sorted(entries[name], key=lambda item: -item[0])
            results[name][tid][day] = [{'qid': qid, 'question_rank': i, 'question_text': text, 'doc_ranking': hits, 'extra': None}
                                       for i, (_, qid, text, hits) in enumerate(chosen, 1)]
        if number == 1 or number % 25 == 0 or number == len(todo):
            print(f'topic-day {number}/{len(todo)}: {time.monotonic() - start:.0f}s', flush=True)
    if missing:
        print(f'{missing} question-days skipped because a shortlist pair had no score', flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in systems:
        tag = name.replace('+', '_')
        with open(args.out_dir / f'{tag}.json', 'w') as f:
            f.write(json.dumps({'runtag': f'sl_{tag}'[:20], 'description': f'Topic-first shortlist of {args.shortlist} per topic-day on judged dev days, ordered by {name} (reciprocal rank fusion with k={k} where several), cut to depth {args.depth}. No gate.',
                                'run_type': 'automatic', 'models': ['castorini/monot5-base-msmarco', 'autotrust/JEV-9B'], 'extern': '', 'extra': None}) + '\n')
            for tid in sorted(topics):
                f.write(json.dumps({'topic': tid, 'results': results[name][tid], 'extra': None}) + '\n')
        print(f'wrote {args.out_dir / f"{tag}.json"}', flush=True)


if __name__ == '__main__':
    main()
