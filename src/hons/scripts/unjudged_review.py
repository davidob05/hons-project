import argparse
import collections
import csv
import json
import math
import pickle
import random
import sqlite3
import time
from pathlib import Path

from hons.scripts.rerank_run import window_texts

BANDS = [('low', 0.0, 0.2), ('middle', 0.2, 0.5), ('high', 0.5, 1.01)]
GRADES = {'awareness', 'assessment', 'action'}


def main() -> None:
    parser = argparse.ArgumentParser(description='Sample design A false alarms whose document no assessor saw that topic-day, stratified by mix, and write a review file showing both models\' best windows and the question\'s latest earlier relevant documents, so each can be labelled for relevance including novelty')
    parser.add_argument('--examples', type=Path, default=Path('docs/tuning_results/gate_examples_official.json'))
    parser.add_argument('--qrels', type=Path, default=Path('ignored/cd2026-qrels.txt'))
    parser.add_argument('--db', default='docs.db')
    parser.add_argument('--window-store', type=Path, default=Path('runs/t6_windows'))
    parser.add_argument('--per-band', type=int, default=30)
    parser.add_argument('--earlier', type=int, default=3, help='earlier relevant documents shown per item')
    parser.add_argument('--excerpt', type=int, default=300)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=Path, default=Path('docs/tuning_results/unjudged_review'))
    args = parser.parse_args()
    began = time.monotonic()

    def log(message: str) -> None:
        print(f'[{time.monotonic() - began:6.0f}s] {message}', flush=True)

    data = json.loads(args.examples.read_text())
    topics = {x['topic'] for x in data['false_alarms']}
    seen: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    relevant: dict[tuple[str, str], list[tuple[str, str, str]]] = collections.defaultdict(list)
    for line in args.qrels.read_text().splitlines():
        tid, day, qid, doc, rel = line.split()
        if tid not in topics or doc == 'qranking' or rel == 'unjudged':
            continue
        seen[(tid, day)].add(doc)
        if rel in GRADES:
            relevant[(tid, qid)].append((day, doc, rel))
    for key in relevant:
        relevant[key].sort()

    population = [x for x in data['false_alarms'] if x['grade'] == 'unjudged' and x['doc'] not in seen[(x['topic'], x['day'])]]
    log(f'{len(data["false_alarms"]):,} false alarms at q {data["settings"]["question_quantile"]}; {len(population):,} pairs on {len({(x["topic"], x["day"], x["doc"]) for x in population}):,} documents never seen by an assessor that topic-day')
    generator = random.Random(args.seed)
    picked, counts = [], {}
    for name, low, high in BANDS:
        rows = [x for x in population if low <= x['mix'] < high]
        counts[name] = {'pairs': len(rows), 'mix_from': low, 'mix_to': min(high, 1.0)}
        generator.shuffle(rows)
        used, chosen = set(), []
        for x in rows:
            if x['doc'] in used:
                continue
            used.add(x['doc'])
            chosen.append({**x, 'band': name})
            if len(chosen) == args.per_band:
                break
        picked += chosen
        log(f'{name} band (mix {low} to {min(high, 1.0)}): {len(rows):,} pairs, {len(chosen)} sampled')
    generator.shuffle(picked)

    windows = {name: pickle.load((args.window_store / f'{name}.pkl').open('rb')) for name in ('t5', 'jev')}
    db = sqlite3.connect(args.db)
    memo: dict[str, list[str]] = {}

    def text(doc: str) -> str:
        found = db.execute('select text from documents where id=?', (doc,)).fetchone()
        return ' '.join((found[0] if found else '').split())

    def url(doc: str) -> str:
        found = db.execute('select url from documents where id=?', (doc,)).fetchone()
        return found[0] if found else ''

    items = []
    for number, x in enumerate(picked, 1):
        key = f"{x['topic']}|{x['day']}|{x['doc']}|{x['qid']}"
        passages = window_texts(db, x['doc'], 200, 100, memo)
        t5 = windows['t5'][key]
        jev = windows['jev'][key]
        best_t5 = max(range(len(t5)), key=t5.__getitem__)
        best_jev = max(range(len(jev)), key=jev.__getitem__)
        before = [r for r in relevant[(x['topic'], x['qid'])] if r[0] < x['day']]
        items.append({'id': f'{number:03d}', 'band': x['band'], 'topic': x['topic'], 'label': x['label'], 'qid': x['qid'], 'question': x['question'], 'day': x['day'],
                      'doc': x['doc'], 'url': url(x['doc']), 'question_day': x['question_day'], 'mix': x['mix'], 'monot5': round(math.exp(t5[best_t5]), 4),
                      'jev': round(math.exp(jev[best_jev]), 4), 'windows': len(passages), 't5_best': best_t5, 'jev_best': best_jev,
                      't5_text': passages[best_t5], 'jev_text': passages[best_jev], 'earlier_relevant_count': len(before),
                      'earlier_relevant': [{'day': day, 'grade': grade, 'excerpt': text(doc)[:args.excerpt]} for day, doc, grade in before[-args.earlier:][::-1]]})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'items.json').write_text(json.dumps({'settings': {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, 'question_quantile': data['settings']['question_quantile']},
                                                     'population': counts, 'items': items}, indent=1))
    with (args.out / 'labels.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'band', 'topic', 'qid', 'day', 'doc', 'mix', 'label', 'reason'])
        for item in items:
            writer.writerow([item['id'], item['band'], item['topic'], item['qid'], item['day'], item['doc'], item['mix'], '', ''])

    lines = ['# Review of false alarms no assessor saw', '',
             f"Design A at question quantile {data['settings']['question_quantile']}, official qrels. Each item is a document the system returned for a question on a day when no assessor saw that document, so it scores as not relevant. "
             f"{len(items)} items, {args.per_band} from each mix band, one per document, in random order (seed {args.seed}). The band is hidden here so it does not sway the label; it is in `labels.csv`.", '',
             'The track counts a document as relevant only if it gives information about the question that is **new** to an assessor who has read the earlier relevant documents (awareness: "some new information … not previously aware of"). The latest earlier relevant documents for the question are shown to help judge that.', '',
             '**Labels** (put one in `labels.csv`)',
             '- `R` relevant: answers the question with information that looks new',
             '- `O` answers the question, but only with what the earlier relevant documents already say',
             '- `T` about the topic, but does not answer this question',
             '- `N` not relevant to the topic',
             '- `?` cannot tell from the windows (open the URL)', '']
    for item in items:
        lines += [f"## {item['id']} · {item['topic']} {item['qid']} · {item['day']}", '', f"**Question:** {item['question']}", '',
                  f"- {item['url']}", f"- {item['windows']} windows; {item['earlier_relevant_count']} relevant documents judged for this question before this day", '']
        if item['t5_best'] == item['jev_best']:
            lines += [f"**Best window of both models ({item['t5_best'] + 1}):**", '', '> ' + item['t5_text'], '']
        else:
            lines += [f"**monoT5's best window ({item['t5_best'] + 1}):**", '', '> ' + item['t5_text'], '', f"**JEV's best window ({item['jev_best'] + 1}):**", '', '> ' + item['jev_text'], '']
        if item['earlier_relevant']:
            lines += ['**Latest earlier relevant documents:**', '']
            lines += [f"- {e['day']} ({e['grade']}): {e['excerpt']}" for e in item['earlier_relevant']]
            lines.append('')
    (args.out / 'review.md').write_text('\n'.join(lines))
    log(f'wrote {args.out}/review.md, items.json and labels.csv')


if __name__ == '__main__':
    main()
