import argparse
import collections
import json
import math
import pickle
import random
import sqlite3
import sys
import time
from pathlib import Path

from hons.scripts.gate_outcomes import load_run
from hons.scripts.rerank_run import window_texts
from hons.scripts.score import DEFAULT_SCORER

INSTRUCTIONS = ('Each item is a document that both design A and and + floor returned for a question on a day when, by the official qrels, '
                'it is not relevant to that question. Read the question, the topic narrative and the document, and fill in the judgement: '
                'answers_question is yes (it gives new information that answers this question), partly, no_other_aspect (on the topic but about something '
                'else the topic tracks), or no_off_topic. Relevance includes novelty: earlier_answers are the most recent documents judged relevant to '
                'the question before this day, so a document that only repeats them is not new. best_passage is the part of the document JEV scored '
                'highest. Scores and whether an assessor saw the document are in key.json, kept apart so they do not sway the judgement.')


def main() -> None:
    parser = argparse.ArgumentParser(description='Sample false alarms that two gate runs share, for reading by hand: a blind file to judge and a key with scores and assessor exposure')
    parser.add_argument('--runs', nargs=2, required=True, metavar='PATH', help='two run files from gate_sweep --keep-runs')
    parser.add_argument('--per-topic', type=int, default=50)
    parser.add_argument('--earlier', type=int, default=2, help='how many of the question\'s most recent earlier relevant documents to show')
    parser.add_argument('--examples', type=int, default=3, help='officially relevant examples shown for each question')
    parser.add_argument('--contrasts', type=int, default=2, help='examples shown for each question of documents an assessor judged not relevant to it but relevant to another question of the topic that day')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--qrels', type=Path, default=Path('ignored/cd2026-qrels.txt'))
    parser.add_argument('--topics', type=Path, default=Path('ignored/cd2026-test-topics.jsonl.jsonl'))
    parser.add_argument('--db', type=Path, default=Path('docs.db'))
    parser.add_argument('--window-store', type=Path, default=Path('runs/t6_windows'))
    parser.add_argument('--scorer', type=Path, default=DEFAULT_SCORER)
    parser.add_argument('--out-dir', type=Path, default=Path('docs/tuning_results/fp_review'))
    args = parser.parse_args()
    began = time.monotonic()

    def log(message: str) -> None:
        print(f'[{time.monotonic() - began:5.0f}s] {message}', flush=True)

    first, second = (load_run(Path(path)) for path in args.runs)
    run_topics = {tid for tid, _, _ in first} | {tid for tid, _, _ in second}
    topics = {t['tid']: t for line in open(args.topics) for t in [json.loads(line)] if t['tid'] in run_topics}
    questions = {(tid, q['qid']): q['question'] for tid, t in topics.items() for q in t['questions']}
    sys.path.insert(0, str(args.scorer))
    from cdet_scorer.measures import Qrels, RelLevel
    qrels = Qrels(str(args.qrels), topics)
    seen: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    for line in args.qrels.read_text().splitlines():
        tid, day, _, doc, rel = line.split()
        if tid in topics and doc != 'qranking' and rel != 'unjudged':
            seen[(tid, day)].add(doc)

    shared = collections.defaultdict(list)
    answers: dict[tuple[str, str], list[tuple[str, str]]] = collections.defaultdict(list)
    grades: dict[tuple[str, str, str, str], float] = {}
    relevant_to: dict[tuple[str, str], dict[str, set[str]]] = collections.defaultdict(lambda: collections.defaultdict(set))
    for tid in sorted(topics):
        for day in sorted(qrels.qrels[tid]):
            for qid in sorted(qrels.eval_qids(tid, day)):
                judged = qrels.get_qid(tid, day, qid)
                relevant = {doc for doc, level in judged.items() if level > RelLevel.NOT_RELEVANT}
                answers[(tid, qid)].extend((day, doc) for doc in sorted(relevant))
                for doc in relevant:
                    grades[(tid, qid, day, doc)] = float(judged[doc])
                    relevant_to[(tid, day)][doc].add(qid)
                both = set(first.get((tid, day, qid), [])) & set(second.get((tid, day, qid), []))
                shared[tid].extend((tid, day, qid, doc) for doc in sorted(both - relevant))
    log(f'shared false alarms on judged question-days: {sum(len(v) for v in shared.values()):,} ' + ', '.join(f'{tid} {len(v)}' for tid, v in sorted(shared.items())))

    rng = random.Random(args.seed)
    chosen = []
    for tid, items in sorted(shared.items()):
        items = items[:]
        rng.shuffle(items)
        used: set[str] = set()
        picked = []
        for item in items:
            if item[3] in used:
                continue
            used.add(item[3])
            picked.append(item)
            if len(picked) == args.per_topic:
                break
        chosen.extend(picked)
        log(f'{tid}: {len(picked)} sampled from {len(items):,} shared false alarms on {len({i[3] for i in items}):,} documents')

    loading = time.monotonic()
    windows = {name: pickle.load((args.window_store / f'{name}.pkl').open('rb')) for name in ('jev', 't5')}
    log(f'window scores loaded in {time.monotonic() - loading:.0f}s')
    db = sqlite3.connect(args.db)
    memo: dict[str, list[str]] = {}

    def best(tid: str, day: str, doc: str, qid: str, name: str) -> tuple[str | None, float | None, int]:
        scores = windows[name].get(f'{tid}|{day}|{doc}|{qid}')
        texts = window_texts(db, doc, 200, 100, memo)
        if not scores or len(scores) != len(texts):
            return None, None, len(texts)
        i = max(range(len(scores)), key=scores.__getitem__)
        return texts[i], math.exp(scores[i]), len(texts)

    def text_of(doc: str) -> tuple[str, str, str]:
        row = db.execute('select text, url, date from documents where id=?', (doc,)).fetchone()
        return row if row else ('', '', '')

    items, key = [], []
    rng.shuffle(chosen)
    chosen.sort(key=lambda x: x[0])
    for number, (tid, day, qid, doc) in enumerate(chosen, 1):
        text, url, date = text_of(doc)
        jev_window, jev_best, count = best(tid, day, doc, qid, 'jev')
        _, t5_best, _ = best(tid, day, doc, qid, 't5')
        earlier = [(d, a) for d, a in answers[(tid, qid)] if d < day][-args.earlier:]
        earlier_out = []
        for d, a in reversed(earlier):
            window, _, _ = best(tid, d, a, qid, 'jev')
            if window is None:
                words = text_of(a)[0].split()
                window = ' '.join(words[:200])
            earlier_out.append({'day': d, 'document_id': a, 'excerpt': window})
        item_id = f'fp{number:03d}'
        items.append({'id': item_id, 'topic': tid, 'topic_label': topics[tid]['label'], 'question_id': qid, 'question': questions[(tid, qid)], 'day': day,
                      'earlier_answers': earlier_out, 'document_id': doc, 'url': url, 'best_passage': jev_window, 'document_text': text,
                      'judgement': {'answers_question': None, 'notes': ''}})
        relevant_elsewhere = sorted(q for q in qrels.eval_qids(tid, day) if qrels.get_qid(tid, day, q).get(doc, RelLevel.UNJUDGED) > RelLevel.NOT_RELEVANT)
        key.append({'id': item_id, 'topic': tid, 'day': day, 'question_id': qid, 'document_id': doc,
                    'assessor': 'seen by an assessor (judged not relevant to this question)' if doc in seen[(tid, day)] else 'never seen by an assessor',
                    'relevant_to_other_questions_that_day': relevant_elsewhere, 'jev': jev_best, 'monot5': t5_best, 'windows': count,
                    'question_relevant_documents_in_all': len(answers[(tid, qid)])})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    grade_names = {1.0: 'awareness', 5.0: 'assessment', 20.0: 'action'}
    sampled_docs = {(tid, doc) for tid, _, _, doc in chosen}

    def excerpt(tid: str, day: str, doc: str, qid: str) -> str:
        window, _, _ = best(tid, day, doc, qid, 'jev')
        return window if window is not None else ' '.join(text_of(doc)[0].split()[:200])

    examples: dict[str, dict[str, dict]] = {}
    for tid, t in sorted(topics.items()):
        examples[tid] = {}
        for q in t['questions']:
            qid = q['qid']
            pool = [(day, doc) for day, doc in answers[(tid, qid)] if (tid, doc) not in sampled_docs]
            rng.shuffle(pool)
            pool.sort(key=lambda x: -grades[(tid, qid, x[0], x[1])])
            relevant_examples = [{'day': day, 'document_id': doc, 'official_grade': grade_names.get(grades[(tid, qid, day, doc)], str(grades[(tid, qid, day, doc)])),
                                  'excerpt': excerpt(tid, day, doc, qid)} for day, doc in sorted(pool[:args.examples])]
            contrast_pool = [(day, doc, sorted(others)) for (t2, day), by_doc in relevant_to.items() if t2 == tid for doc, others in by_doc.items()
                             if qid not in others and doc in seen[(tid, day)] and (tid, doc) not in sampled_docs]
            contrast_pool.sort()
            rng.shuffle(contrast_pool)
            contrast_examples = [{'day': day, 'document_id': doc, 'relevant_instead_to': [f'{o}: {questions[(tid, o)]}' for o in others],
                                  'excerpt': excerpt(tid, day, doc, qid)} for day, doc, others in sorted(contrast_pool[:args.contrasts])]
            examples[tid][qid] = {'question': q['question'], 'relevant': relevant_examples, 'not_relevant_contrast': contrast_examples}
        log(f"{tid}: examples for {len(examples[tid])} questions, {sum(len(e['relevant']) for e in examples[tid].values())} relevant and "
            f"{sum(len(e['not_relevant_contrast']) for e in examples[tid].values())} contrast excerpts")
    narratives = {tid: {'label': t['label'], 'narrative': t['narrative'],
                        'questions': {q['qid']: q['question'] for q in t['questions']}, 'question_examples': examples[tid]} for tid, t in topics.items()}
    (args.out_dir / 'items.json').write_text(json.dumps({'instructions': INSTRUCTIONS, 'runs': args.runs, 'topics': narratives, 'items': items}, indent=1, ensure_ascii=False))
    (args.out_dir / 'key.json').write_text(json.dumps({'runs': args.runs, 'items': key}, indent=1, ensure_ascii=False))
    counts = collections.Counter(k['assessor'].split(' (')[0] for k in key)
    log(f'wrote {len(items)} items to {args.out_dir / "items.json"} and their key to {args.out_dir / "key.json"}; {dict(counts)}')


if __name__ == '__main__':
    main()
