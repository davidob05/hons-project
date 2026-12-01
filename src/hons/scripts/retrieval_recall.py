import argparse
import json
import multiprocessing
import os
import sqlite3
import string
import time
from pathlib import Path

from hons.config import Config, load_config
from hons.scripts.score import days_of, load_judgments

WORKER: dict = {}
TOPIC_QUERIES = ('label', 'label_narrative', 'label_narrative_questions')


def deeper(config: Config, k: int, device: str | None) -> Config:
    raw = json.loads(json.dumps(config.raw, default=str))
    raw['s3_tail'] = {**raw.get('s3_tail', {}), 'k': k}
    if device and 'device' in raw['s2_score']:
        raw['s2_score']['device'] = device
    return Config.from_dict(raw)


def init_worker(db_path: str, raws: list[dict], threads: int, topic_kinds: list[str], topics_path: str, depth: int) -> None:
    import torch

    from cdet_api.models import db
    from hons.scripts.topic_pairs import topic_query

    torch.set_num_threads(threads)
    db.init(db_path)
    db.connect(reuse_if_open=True)
    WORKER['configs'] = [Config.from_dict(raw) for raw in raws]
    WORKER['stages'] = {}
    WORKER['sqlite'] = sqlite3.connect(db_path)
    WORKER['depth'] = depth
    topics = [json.loads(line) for line in open(topics_path) if line.strip()]
    WORKER['topic_queries'] = [{topic['tid']: topic_query(topic, kind) for topic in topics} for kind in topic_kinds]


def stages_for(index: int) -> tuple[dict, dict]:
    if index not in WORKER['stages']:
        from hons.registry import build_stages
        from hons.runner import initial_questions

        config = WORKER['configs'][index]
        with open(config.run.topics) as f:
            topics = [json.loads(line) for line in f if line.strip()]
        WORKER['stages'][index] = (build_stages(config), initial_questions(topics))
    return WORKER['stages'][index]


def pipeline_orders(index: int, day: str, wanted: dict[tuple[str, str], set[str]]) -> dict[tuple[str, str], list[str]]:
    from cdet_api.models import Day, Document
    from cdet_api.types import DocumentSchema

    from hons.types import DayBatch, QuestionKey

    stages, questions = stages_for(index)
    sequence = Day.get(Day.day == day).seq_day
    documents = tuple(DocumentSchema.model_validate(doc) for doc in Document.select().where(Document.day == day))
    batch = DayBatch(day=day, sequence_number=sequence, documents=documents)
    asked = {QuestionKey(tid, qid): questions[QuestionKey(tid, qid)] for tid, qid in wanted}
    fragments = stages['s0_fragment'].run(batch)
    scores = stages['s2_score'].run(fragments, stages['s1_questions'].represent(asked))
    candidates = stages['s3_tail'].run(scores)
    return {(tid, qid): [candidate.doc_id for candidate in candidates.per_question.get(QuestionKey(tid, qid), [])] for tid, qid in wanted}


def topic_orders(kind: int, day: str, wanted: dict[tuple[str, str], set[str]]) -> dict[tuple[str, str], list[str]]:
    from hons.scripts.topic_pairs import day_rankings

    queries = WORKER['topic_queries'][kind]
    rankings = day_rankings(WORKER['sqlite'], day, {tid: queries[tid] for tid, _ in wanted}, WORKER['depth'])
    return {(tid, qid): rankings[tid][0][:WORKER['depth']] for tid, qid in wanted}


def score_day(job: tuple[int, str, dict[tuple[str, str], set[str]]]) -> tuple[int, str, dict[str, int], float]:
    index, day, wanted = job
    began = time.monotonic()
    configs = len(WORKER['configs'])
    orders = pipeline_orders(index, day, wanted) if index < configs else topic_orders(index - configs, day, wanted)
    ranks = {}
    for (tid, qid), docs in wanted.items():
        position = {doc: rank for rank, doc in enumerate(orders[(tid, qid)], 1)}
        for doc in docs:
            if doc in position:
                ranks[f'{tid}|{qid}|{day}|{doc}'] = position[doc]
    return index, day, ranks, time.monotonic() - began


def main() -> None:
    parser = argparse.ArgumentParser(description='Recall at several depths of first-stage retrievers on the dev topics: each config is run through its own pipeline stages to a deeper cut, and each topic query is one BM25 search per topic per day whose list every question of the topic shares; only days with a judged relevant document are run, and counts are against the dev and silver judgments')
    parser.add_argument('configs', type=Path, nargs='*')
    parser.add_argument('--names', nargs='+', help='one label per config, default A, B, C, ...')
    parser.add_argument('--topic-queries', nargs='*', default=['label_narrative_questions'], choices=TOPIC_QUERIES,
                        help='topic-level BM25 retrievers to add, by topic query (the topic-first system uses label_narrative_questions); none to skip')
    parser.add_argument('--topic-names', nargs='+', help='one label per topic query, default the letters after the configs')
    parser.add_argument('--topics', type=Path, default=Path('data/dev-topics-all-docs.jsonl'), help='the topics the topic queries are built from')
    parser.add_argument('--judgments', type=Path, nargs='+', default=[Path('data/dev-topics-all-docs.jsonl'), Path('data/silver-judgments.jsonl')])
    parser.add_argument('--db', type=Path, default=Path('docs.db'))
    parser.add_argument('--depths', type=int, nargs='+', default=[100, 50, 20, 10, 5, 3, 1])
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--device', help='override the device of neural scorers in the configs, for example cpu on a machine with no GPU')
    parser.add_argument('--out', type=Path, default=Path('docs/dev_results/retrieval_recall.json'))
    args = parser.parse_args()
    start = time.monotonic()

    if not args.configs and not args.topic_queries:
        parser.error('give at least one config or topic query')
    letters = list(string.ascii_uppercase)
    names = args.names or letters[:len(args.configs)]
    if len(names) != len(args.configs):
        parser.error('give one name per config')
    topic_names = args.topic_names or letters[len(args.configs):len(args.configs) + len(args.topic_queries)]
    if len(topic_names) != len(args.topic_queries):
        parser.error('give one name per topic query')
    depth = max(args.depths)
    configs = [deeper(load_config(path), depth, args.device) for path in args.configs]
    retrievers = names + topic_names

    judged: dict[tuple[str, str], set[str]] = {}
    for path in args.judgments:
        for key, docs in load_judgments(path).items():
            judged.setdefault(key, set()).update(docs)
    doc_day = days_of(args.db, set().union(*judged.values()))
    by_day: dict[str, dict[tuple[str, str], set[str]]] = {}
    for (tid, qid), docs in judged.items():
        for doc in docs:
            if doc in doc_day:
                by_day.setdefault(doc_day[doc], {}).setdefault((tid, qid), set()).add(doc)
    total = sum(len(docs) for wanted in by_day.values() for docs in wanted.values())
    print(f'judgments loaded in {time.monotonic() - start:.0f}s: {total} relevant pairs on {len(by_day)} days; '
          f'{len(retrievers)} retrievers to depth {depth} with {args.workers} workers', flush=True)
    for name, path, config in zip(names, args.configs, configs):
        print(f'  {name}: {path} ({config.run.runtag}), s2 {config.stages["s2_score"].impl}, device {config.stages["s2_score"].params.get("device", "-")}', flush=True)
    for name, kind in zip(topic_names, args.topic_queries):
        print(f'  {name}: topic BM25, query {kind}, one list per topic-day shared by its questions', flush=True)
    print('each worker builds a retriever\'s stages on its first day for it (Terrier JVM, dense model load), so the first progress lines are slower', flush=True)

    jobs = [(index, day, by_day[day]) for day in sorted(by_day) for index in range(len(retrievers))]
    threads = max(1, (os.cpu_count() or 1) // args.workers)
    ranks: dict[str, dict[str, int]] = {name: {} for name in retrievers}
    seconds = {name: 0.0 for name in retrievers}
    loop_start = time.monotonic()
    context = multiprocessing.get_context('spawn')
    initargs = (str(args.db), [c.raw for c in configs], threads, list(args.topic_queries), str(args.topics), depth)
    with context.Pool(args.workers, initializer=init_worker, initargs=initargs) as pool:
        for number, (index, day, found, taken) in enumerate(pool.imap_unordered(score_day, jobs), 1):
            ranks[retrievers[index]].update(found)
            seconds[retrievers[index]] += taken
            if number == 1 or number % 40 == 0 or number == len(jobs):
                elapsed = time.monotonic() - loop_start
                rate = number / elapsed * 60
                eta = (len(jobs) - number) / rate if rate else 0.0
                per = ', '.join(f'{name} {seconds[name]:.0f}s' for name in retrievers)
                print(f'job {number}/{len(jobs)} (retriever-days): {elapsed / 60:.1f} min elapsed, {rate:.1f} jobs/min, ETA {eta:.0f} min; worker time so far {per}', flush=True)

    described = [(name, {'config': str(path), 'runtag': config.run.runtag, 'description': config.run.description})
                 for name, path, config in zip(names, args.configs, configs)]
    described += [(name, {'topic_query': kind, 'runtag': f'topic_{kind}', 'description': f'one BM25 search per topic per day with the {kind} topic query; every question of the topic shares the list'})
                  for name, kind in zip(topic_names, args.topic_queries)]
    summary = {}
    for name, info in described:
        found = {k: sum(1 for rank in ranks[name].values() if rank <= k) for k in sorted(args.depths)}
        summary[name] = {**info, 'found': found, 'recall': {k: found[k] / total for k in found}}
        print(f'{name} ({info["runtag"]}): ' + ', '.join(f'R@{k} {found[k] / total:.3f} ({found[k]})' for k in found), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'num_rel': total, 'depths': sorted(args.depths), 'days': len(by_day), 'summary': summary, 'ranks': ranks}, indent=1))
    print(f'wrote {args.out} ({time.monotonic() - start:.0f}s since start)', flush=True)


if __name__ == '__main__':
    main()
