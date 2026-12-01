import argparse
import json
import multiprocessing
import sqlite3
import sys
import time
from pathlib import Path

from hons.scripts.score import DEFAULT_SCORER
from hons.scripts.topic_system import DayIndex
from hons.stages.s1_questions import TemplateQuestions
from hons.stages.s2_scores import BM25Day
from hons.types import DocInfo, Fragment, Fragments, QuestionVersion

RICH = '{label}: {question} {narrative}'
RETRIEVERS = {
    'A': 'Terrier BM25, question only, minimum score 5 (test_toolkit)',
    'B': 'Terrier BM25, label: question narrative (test_bm25)',
    'C': 'own BM25, label: question narrative (bm25_top20 candidates)',
}

WORKER: dict = {}


def load_relevant(qrels_path: Path, topics: dict[str, dict], scorer_src: Path) -> dict[tuple[str, str, str], set[str]]:
    sys.path.insert(0, str(scorer_src))
    from cdet_scorer.measures import Qrels, RelLevel
    qrels = Qrels(str(qrels_path), topics)
    relevant: dict[tuple[str, str, str], set[str]] = {}
    for tid, days in qrels.qrels.items():
        for day, questions in days.items():
            for qid, docs in questions.items():
                found = {doc for doc, level in docs.items() if level >= RelLevel.AWARENESS}
                if found:
                    relevant[(tid, day, qid)] = found
    return relevant


def init_worker(db_path: str, topics: dict[str, dict], depth: int) -> None:
    WORKER['db'] = sqlite3.connect(db_path)
    WORKER['topics'] = topics
    WORKER['depth'] = depth
    WORKER['bm25'] = BM25Day()
    WORKER['rich'] = TemplateQuestions(RICH)


def ranks_of(ranked: list[str], wanted: dict[tuple[str, str], set[str]], key: tuple[str, str]) -> dict[str, int]:
    position = {doc: i for i, doc in enumerate(ranked, 1)}
    return {doc: position[doc] for doc in wanted[key] if doc in position}


def terrier_ranking(by_doc: dict, depth: int, min_score: float) -> list[str]:
    ordered = sorted(by_doc, key=lambda doc: by_doc[doc].score, reverse=True)[:depth]
    return [doc for doc in ordered if by_doc[doc].score > min_score]


def score_day(job: tuple[str, dict[tuple[str, str], set[str]]]) -> tuple[str, dict[str, dict[str, dict[str, int]]], float]:
    day, wanted = job
    began = time.monotonic()
    depth = WORKER['depth']
    topics = WORKER['topics']
    rows = WORKER['db'].execute('select id, text from documents where day=?', (day,)).fetchall()
    fragments = Fragments()
    for doc_id, text in rows:
        fragments.fragments[doc_id] = {0: Fragment(text)}
        fragments.docs[doc_id] = DocInfo()
    plain = {}
    for tid, qid in wanted:
        topic = topics[tid]
        text = next(q['question'] for q in topic['questions'] if q['qid'] == qid)
        version = QuestionVersion(qid=qid, tid=tid, text=text, label=topic.get('label', ''), narrative=topic.get('narrative', ''))
        plain[version.key] = version
    rich = WORKER['rich'].represent(plain)
    out: dict[str, dict[str, dict[str, int]]] = {name: {} for name in RETRIEVERS}
    for name, questions, min_score in (('A', plain, 5.0), ('B', rich, 0.0)):
        scores = WORKER['bm25'].run(fragments, questions)
        for key, by_doc in scores.per_question.items():
            pair = (key.tid, key.qid)
            out[name][f'{pair[0]}|{pair[1]}'] = ranks_of(terrier_ranking(by_doc, depth, min_score), wanted, pair)
    index = DayIndex(rows)
    for key, version in rich.items():
        pair = (version.tid, version.qid)
        scored = sorted((item for item in index.scores(version.text) if item[0] > 0), key=lambda item: -item[0])[:depth]
        out['C'][f'{pair[0]}|{pair[1]}'] = ranks_of([doc for _, doc in scored], wanted, pair)
    return day, out, time.monotonic() - began


def main() -> None:
    parser = argparse.ArgumentParser(description='Recall at several depths of the three first-stage BM25 retrievers on the test topics, counted against the official qrels on judged question-days')
    parser.add_argument('--topics', type=Path, default=Path('ignored/cd2026-test-topics.jsonl.jsonl'))
    parser.add_argument('--qrels', type=Path, default=Path('ignored/cd2026-qrels.txt'))
    parser.add_argument('--db', type=Path, default=Path('docs.db'))
    parser.add_argument('--scorer', type=Path, default=DEFAULT_SCORER)
    parser.add_argument('--depths', type=int, nargs='+', default=[100, 50, 20, 10, 5, 3, 1])
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--limit', type=int, help='only the first N judged days, for a timing check')
    parser.add_argument('--out', type=Path, default=Path('docs/test_results/retrieval_recall.json'))
    args = parser.parse_args()
    start = time.monotonic()

    topics = {}
    for line in open(args.topics):
        if line.strip():
            topic = json.loads(line)
            topics[topic['tid']] = topic
    relevant = load_relevant(args.qrels, topics, args.scorer)
    total = sum(len(docs) for docs in relevant.values())
    by_day: dict[str, dict[tuple[str, str], set[str]]] = {}
    for (tid, day, qid), docs in relevant.items():
        by_day.setdefault(day, {})[(tid, qid)] = docs
    days = sorted(by_day)
    if args.limit:
        days = days[:args.limit]
    depth = max(args.depths)
    print(f'qrels loaded in {time.monotonic() - start:.0f}s: {total:,} relevant pairs over {len(relevant):,} answerable question-days on {len(by_day):,} days; '
          f'scoring {len(days):,} days to depth {depth} with {args.workers} workers', flush=True)
    print('each worker starts its own Terrier JVM on its first day, so the first progress lines are slower', flush=True)

    ranks: dict[str, dict[str, int]] = {name: {} for name in RETRIEVERS}
    loop_start = time.monotonic()
    day_seconds = 0.0
    jobs = [(day, by_day[day]) for day in days]
    context = multiprocessing.get_context('spawn')
    with context.Pool(args.workers, initializer=init_worker, initargs=(str(args.db), topics, depth)) as pool:
        for number, (day, out, seconds) in enumerate(pool.imap_unordered(score_day, jobs), 1):
            day_seconds += seconds
            for name, per_question in out.items():
                for pair, found in per_question.items():
                    for doc, rank in found.items():
                        ranks[name][f'{pair}|{day}|{doc}'] = rank
            if number == 1 or number % 50 == 0 or number == len(jobs):
                elapsed = time.monotonic() - loop_start
                rate = number / elapsed * 60
                eta = (len(jobs) - number) / rate if rate else 0.0
                print(f'day {number}/{len(jobs)}: {elapsed / 60:.1f} min elapsed, {rate:.1f} days/min, {day_seconds / number:.1f}s per day per worker, ETA {eta:.0f} min', flush=True)

    scored = sum(len(by_day[day][key]) for day in days for key in by_day[day])
    summary = {}
    for name, description in RETRIEVERS.items():
        found = {k: sum(1 for rank in ranks[name].values() if rank <= k) for k in sorted(args.depths)}
        summary[name] = {'retriever': description, 'found': found, 'recall': {k: found[k] / scored for k in found}}
        print(f'{name} ({description}): ' + ', '.join(f'R@{k} {found[k] / scored:.3f} ({found[k]:,})' for k in found), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'num_rel': scored, 'depths': sorted(args.depths), 'days': len(days), 'summary': summary, 'ranks': ranks}, indent=1))
    print(f'wrote {args.out} ({time.monotonic() - start:.0f}s since start)', flush=True)


if __name__ == '__main__':
    main()
