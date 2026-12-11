import argparse
import json
import multiprocessing
import sqlite3
import tempfile
import time
from pathlib import Path

from hons.scripts.gate_sweep import SETS, TEST_SPLIT
from hons.scripts.score import DEFAULT_SCORER, score, summarise
from hons.scripts.topic_pairs import day_rankings, topic_query

GAIN = {'action': 20, 'assessment': 5, 'awareness': 1}
WORKER: dict = {}


def init_worker(db_path: str, topics: dict, judged_days: dict, depth: int) -> None:
    WORKER.update({'db': sqlite3.connect(db_path), 'topics': topics, 'judged_days': judged_days, 'depth': depth})


def day_lists(day: str) -> tuple[str, dict[str, list[str]]]:
    queries = {}
    for tid, topic in WORKER['topics'].items():
        if day in WORKER['judged_days'][tid]:
            queries[f'topic|{tid}'] = topic_query(topic, 'label_narrative_questions')
            for question in topic['questions']:
                queries[f'q|{tid}|{question["qid"]}'] = question['question']
    depth = WORKER['depth']
    return day, {key: ids[:depth] for key, (ids, _) in day_rankings(WORKER['db'], day, queries, depth).items()}


def candidates(found: dict[str, list[str]], tid: str, qid: str, pool: str) -> list[str]:
    topic = found[f'topic|{tid}']
    if '+Q@' in pool:
        top, extra = pool[2:].split('+Q@')
        own = found[f'q|{tid}|{qid}'][:int(extra)]
        return topic[:int(top)] + [doc for doc in own if doc not in topic[:int(top)]]
    return topic[:int(pool[2:])]


def main() -> None:
    parser = argparse.ArgumentParser(description='Upper bounds on RR\', AP\', NDCG\' and RBP\' for candidate pools of the test tuning topics, with the official scorer on judged question-days: a perfect reranker of each pool cut to a depth with no gate, and a perfect selection that returns only the relevant candidates, best grade first')
    parser.add_argument('--qrels', type=Path, default=Path('ignored/cd2026-qrels.txt'))
    parser.add_argument('--db', type=Path, default=Path('docs.db'))
    parser.add_argument('--pools', nargs='+', default=['E@5', 'E@5+Q@2', 'E@10', 'E@20'], help='E@k is the topic search top k; E@k+Q@m adds the question search (question text only) top m')
    parser.add_argument('--depth', type=int, default=3, help='cut of the perfect reranker')
    parser.add_argument('--workers', type=int, default=14)
    parser.add_argument('--out', type=Path, default=Path('docs/tuning_results/pool_ceilings_official.json'))
    args = parser.parse_args()
    began = time.monotonic()

    def log(message: str) -> None:
        print(f'[{time.monotonic() - began:6.0f}s] {message}', flush=True)

    tuning = set(json.load(open(TEST_SPLIT))['tuning'])
    topics = {t['tid']: t for t in (json.loads(line) for line in open(SETS['test']['topics']) if line.strip()) if t['tid'] in tuning}
    tmp = Path(tempfile.mkdtemp(prefix='pool_ceilings_'))
    topics_file, qrels = tmp / 'topics.jsonl', tmp / 'qrels.txt'
    topics_file.write_text(''.join(json.dumps(topics[tid]) + '\n' for tid in sorted(topics)))
    lines = [line for line in args.qrels.read_text().splitlines() if line.split(' ', 1)[0] in topics]
    qrels.write_text('\n'.join(lines) + '\n')
    grade: dict[tuple[str, str, str, str], int] = {}
    judged_days: dict[str, set[str]] = {tid: set() for tid in topics}
    for line in lines:
        parts = line.split()
        if len(parts) < 5:
            continue
        judged_days[parts[0]].add(parts[1])
        if parts[2] != '*' and parts[4] in GAIN:
            grade[(parts[0], parts[1], parts[2], parts[3])] = GAIN[parts[4]]
    log(f'{len(topics)} tuning topics, {len(lines):,} qrels lines, {len(grade):,} relevant (question, document) pairs')

    deepest = max(int(part) for pool in args.pools for part in pool[2:].replace('+Q@', ' ').split())
    days = sorted(set().union(*judged_days.values()))
    db = sqlite3.connect(args.db)
    all_days = [row[0] for row in db.execute('select distinct day from documents order by day')]
    db.close()
    log(f'topic and question BM25 searches on {len(days)} judged days, depth {deepest}, {args.workers} workers')
    found: dict[str, dict[str, list[str]]] = {}
    with multiprocessing.Pool(args.workers, initializer=init_worker, initargs=(str(args.db), topics, judged_days, deepest)) as pool:
        for number, (day, lists) in enumerate(pool.imap_unordered(day_lists, days, chunksize=4), 1):
            found[day] = lists
            if number in (1, 10) or number % 100 == 0 or number == len(days):
                elapsed = time.monotonic() - began
                log(f'  day {number}/{len(days)}, ETA {elapsed / number * (len(days) - number):.0f}s')

    header = json.dumps({'runtag': 'pool_ceiling', 'description': 'perfect reranker or selection of a candidate pool', 'run_type': 'automatic', 'models': [], 'extern': '', 'extra': None})
    rows = []
    for pool_name in args.pools:
        for mode in (f'reranker@{args.depth}', 'selection'):
            by_topic = {tid: {day: [] for day in all_days} for tid in topics}
            for tid, topic in topics.items():
                for day in sorted(judged_days[tid]):
                    for question in topic['questions']:
                        qid = question['qid']
                        ordered = sorted(candidates(found[day], tid, qid, pool_name), key=lambda doc: -grade.get((tid, day, qid, doc), 0))
                        keep = ordered[:args.depth] if mode != 'selection' else [doc for doc in ordered if grade.get((tid, day, qid, doc), 0)]
                        if keep:
                            by_topic[tid][day].append({'qid': qid, 'question_rank': len(by_topic[tid][day]) + 1, 'question_text': None,
                                                       'doc_ranking': [{'doc_id': doc, 'score': float(len(keep) - i)} for i, doc in enumerate(keep)], 'extra': None})
            run = tmp / f'{pool_name}_{mode}.json'.replace('@', '_').replace('+', '_')
            run.write_text(header + '\n' + ''.join(json.dumps({'topic': tid, 'results': by_topic[tid], 'extra': None}) + '\n' for tid in sorted(topics)))
            overall = summarise(score(DEFAULT_SCORER, qrels, topics_file, run, 'awareness', 100))['overall']
            row = {'pool': pool_name, 'mode': mode, 'rr': overall["recip_rank'"], 'ap': overall["ap'"], 'ndcg': overall["ndcg'"], 'rbp': overall["rbp'(p=0.8)"],
                   'found': overall['num_rel_ret'], 'returned': overall['num_ret']}
            rows.append(row)
            log(f"{pool_name:10s} {mode:12s} RR' {row['rr']:.4f}  AP' {row['ap']:.4f}  NDCG' {row['ndcg']:.4f}  RBP' {row['rbp']:.4f}  found {row['found']:.0f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'qrels': str(args.qrels), 'depth': args.depth, 'rows': rows}, indent=1))
    log(f'wrote {args.out}')


if __name__ == '__main__':
    main()
