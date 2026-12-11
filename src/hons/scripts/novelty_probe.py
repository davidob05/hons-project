import argparse
import collections
import csv
import glob
import json
import math
import pickle
import random
import re
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from hons.scripts.gate_sweep import history_fire
from hons.scripts.score import DEFAULT_SCORER, days_of, load_judgments, score, summarise
from hons.scripts.topic_system import DayIndex

SETS = {
    'dev': {'topics': Path('data/dev-topics-all-docs.jsonl'), 'judgments': [Path('data/dev-topics-all-docs.jsonl'), Path('data/silver-judgments.jsonl')],
            'jev': ['runs/gx_ad_j9_lq/pair_scores.json'], 't5': ['runs/gx_ad_t5_lq/pair_scores.json'], 'qrels': None},
    'test': {'topics': Path('ignored/cd2026-test-topics-all-docs.jsonl.jsonl'), 'judgments': [Path('ignored/cd2026-test-topics-all-docs.jsonl.jsonl')],
             'jev': ['runs/t6_j9_lq_p*/pair_scores.json'], 't5': ['runs/t6_t5_lq_p*/pair_scores.json'], 'qrels': Path('ignored/cd2026-qrels.txt')},
}
GAIN = {'awareness': 1, 'assessment': 5, 'action': 20}
SPLIT = re.compile(r'(?<=[.!?])["”’)]?\s+(?=["“(]?[A-Z0-9])')


def sentences(text: str) -> list[str]:
    out = []
    for block in re.split(r'\n+', text or ''):
        for piece in SPLIT.split(block.strip()):
            words = piece.split()
            if len(words) >= 6:
                out.append(' '.join(words[:60]))
    return out


class Claims:
    def __init__(self, db: sqlite3.Connection, cache: Path, embed_name: str, nli_name: str, top: int, floor: float, near: float, log):
        from sentence_transformers import CrossEncoder, SentenceTransformer
        self.db, self.cache, self.top, self.floor, self.near, self.log = db, cache, top, floor, near, log
        self.embedder = SentenceTransformer(embed_name, device='cpu')
        self.nli = CrossEncoder(nli_name, device='cpu')
        labels = {v.lower(): int(k) for k, v in self.nli.model.config.id2label.items()}
        self.entail, self.contra = labels['entailment'], labels['contradiction']
        stored = pickle.load(open(cache, 'rb')) if cache.exists() else {}
        self.doc_sents: dict[str, list[str]] = stored.get('doc_sents', {})
        self.doc_emb: dict[str, np.ndarray] = stored.get('doc_emb', {})
        self.q_emb: dict[str, np.ndarray] = stored.get('q_emb', {})
        self.nli_memo: dict[tuple[str, str], tuple[float, float]] = stored.get('nli', {})
        self.nli_calls = 0

    def checkpoint(self) -> None:
        if self.nli_calls - getattr(self, 'saved_at', 0) >= 20000:
            self.save()
            self.saved_at = self.nli_calls

    def save(self) -> None:
        pickle.dump({'doc_sents': self.doc_sents, 'doc_emb': self.doc_emb, 'q_emb': self.q_emb, 'nli': self.nli_memo}, open(self.cache, 'wb'))

    def prepare(self, docs: set[str], queries: set[str]) -> None:
        missing = sorted(d for d in docs if d not in self.doc_sents)
        began = time.monotonic()
        for start in range(0, len(missing), 200):
            chunk = missing[start:start + 200]
            rows = dict(self.db.execute(f'select id, text from documents where id in ({",".join("?" * len(chunk))})', chunk).fetchall())
            flat, owner = [], []
            for doc in chunk:
                sents = sentences(rows.get(doc, ''))
                self.doc_sents[doc] = sents
                flat.extend(sents)
                owner.extend([doc] * len(sents))
            vectors = self.embedder.encode(flat, batch_size=128, normalize_embeddings=True) if flat else np.zeros((0, 384))
            by_doc = collections.defaultdict(list)
            for doc, vector in zip(owner, vectors):
                by_doc[doc].append(vector)
            for doc in chunk:
                self.doc_emb[doc] = np.array(by_doc[doc]) if by_doc[doc] else np.zeros((0, 384))
            done = min(start + 200, len(missing))
            if done == len(missing) or (start // 200) % 10 == 0:
                rate = done / max(1e-9, time.monotonic() - began)
                self.log(f'  embedded {done}/{len(missing)} documents, {rate:.1f}/s, ETA {(len(missing) - done) / rate / 60:.1f} min')
        new_q = sorted(q for q in queries if q not in self.q_emb)
        if new_q:
            for q, v in zip(new_q, self.embedder.encode(new_q, normalize_embeddings=True)):
                self.q_emb[q] = v
        self.save()

    def of(self, doc: str, query: str) -> list[tuple[str, np.ndarray]]:
        sents, emb = self.doc_sents.get(doc, []), self.doc_emb.get(doc)
        if not sents:
            return []
        sims = emb @ self.q_emb[query]
        order = [i for i in np.argsort(-sims)[:self.top] if sims[i] >= self.floor]
        return [(sents[i], emb[i]) for i in order]

    def judge(self, claims: list[tuple[str, np.ndarray]], bank: list[tuple[str, np.ndarray]]) -> list[str]:
        if not claims:
            return []
        if not bank:
            return ['new'] * len(claims)
        bank_emb = np.array([e for _, e in bank])
        wanted, plan = [], []
        for text, vector in claims:
            sims = bank_emb @ vector
            near = [i for i in np.argsort(-sims)[:5] if sims[i] >= self.near]
            pairs = [(bank[i][0], text) for i in near]
            plan.append(pairs)
            wanted.extend(p for p in pairs if p not in self.nli_memo)
        wanted = list(dict.fromkeys(wanted))
        if wanted:
            probs = self.nli.predict(wanted, batch_size=64, apply_softmax=True, show_progress_bar=False)
            for pair, p in zip(wanted, probs):
                self.nli_memo[pair] = (float(p[self.entail]), float(p[self.contra]))
            self.nli_calls += len(wanted)
        labels = []
        for pairs in plan:
            scores = [self.nli_memo[p] for p in pairs]
            if any(e >= 0.5 for e, _ in scores):
                labels.append('known')
            elif any(c >= 0.5 for _, c in scores):
                labels.append('update')
            else:
                labels.append('new')
        return labels


def doc_class(labels: list[str]) -> str:
    if not labels:
        return 'no claim'
    if all(label == 'known' for label in labels):
        return 'all known'
    if 'update' in labels:
        return 'has update'
    return 'has new'


def load_set(name: str, prefix: bool, only: set[str] | None, db_path: Path):
    spec = SETS[name]
    rename = (lambda t: f'{name}_{t}') if prefix else (lambda t: t)
    topics = {}
    for line in open(spec['topics']):
        if line.strip():
            t = json.loads(line)
            if only is None or t['tid'] in only:
                topics[rename(t['tid'])] = {**t, 'tid': rename(t['tid'])}
    judged = {}
    for path in spec['judgments']:
        for (tid, qid), docs in load_judgments(path).items():
            if rename(tid) in topics:
                judged.setdefault((rename(tid), qid), set()).update(docs)
    grades, qrel_day, assessed, qranking = {}, {}, collections.defaultdict(set), {}
    if spec['qrels']:
        for line in open(spec['qrels']):
            tid, day, qid, doc, rel = line.split()
            tid = rename(tid)
            if tid not in topics:
                continue
            if doc == 'qranking':
                qranking[(tid, day)] = rel.split(',')
                continue
            if rel != 'unjudged':
                assessed[tid].add(day)
            if rel in GAIN:
                grades[(tid, qid, doc)] = max(GAIN[rel], grades.get((tid, qid, doc), 0))
                qrel_day[doc] = day
    doc_day = days_of(db_path, set().union(*judged.values()) if judged else set())
    relq = collections.defaultdict(set)
    for (tid, qid), docs in judged.items():
        for doc in docs:
            if doc in doc_day:
                relq[(tid, qid, doc_day[doc])].add(doc)
    if not spec['qrels']:
        for tid, _, day in relq:
            assessed[tid].add(day)
    return topics, relq, grades, assessed, qranking


def query_of(topic: dict, question: dict) -> str:
    return f"{topic['label'].replace('-', ' ').replace('_', ' ')}: {question['question']}"


def main() -> None:
    parser = argparse.ArgumentParser(description='Probe whether claim-level novelty explains the judgments, the leading design\'s false alarms, and the reference question rankings, on the tuning topics only')
    parser.add_argument('--sweep', type=Path, default=Path('docs/tuning_results/gate_sweep_8.csv'))
    parser.add_argument('--run', type=Path, help='a run file from gate_sweep --keep-runs (8 topics, prefixed ids): probe the documents it returns instead of rebuilding the gates and order below')
    parser.add_argument('--topic-signal', default='jev:lq top3 pairs')
    parser.add_argument('--topic-param', default='0.7')
    parser.add_argument('--question-signal', default='mix:lq')
    parser.add_argument('--question-rule', choices=['fixed', 'quantile'], default='fixed', help='fixed: a cut on the pooled signal; quantile: each question against its own history, as in gate_sweep')
    parser.add_argument('--question-param', default='0.825')
    parser.add_argument('--question-window', type=int, default=60)
    parser.add_argument('--question-warmup', type=int, default=20)
    parser.add_argument('--exclude', nargs='*', default=[], help='topics left out of the false-alarm and ceiling parts, as set:tid')
    parser.add_argument('--embed', default='sentence-transformers/all-MiniLM-L6-v2')
    parser.add_argument('--nli', default='cross-encoder/nli-deberta-v3-base')
    parser.add_argument('--claims', type=int, default=3, help='claims per (document, question): the sentences closest to the question')
    parser.add_argument('--floor', type=float, default=0.3, help='a sentence is a claim only if its cosine to the question is at least this')
    parser.add_argument('--near', type=float, default=0.5, help='a bank claim is checked with NLI only if its cosine to the claim is at least this')
    parser.add_argument('--answers', type=float, default=0.5, help='a returned document answers its question if its JEV P(true) is at least this')
    parser.add_argument('--db', type=Path, default=Path('docs.db'))
    parser.add_argument('--cache', type=Path, default=Path('runs/novelty_probe/cache.pkl'))
    parser.add_argument('--out', type=Path, default=Path('docs/tuning_results/novelty_probe.json'))
    parser.add_argument('--scorer', type=Path, default=DEFAULT_SCORER)
    args = parser.parse_args()
    start = time.monotonic()

    def log(message: str) -> None:
        print(f'[{time.monotonic() - start:6.0f}s] {message}', flush=True)

    args.cache.parent.mkdir(parents=True, exist_ok=True)
    tuning = set(json.load(open('docs/test_split.json'))['tuning'])
    db = sqlite3.connect(args.db)
    all_days = [row[0] for row in db.execute('select distinct day from documents order by day')]
    claims = Claims(db, args.cache, args.embed, args.nli, args.claims, args.floor, args.near, log)
    results: dict = {'settings': {k: str(v) for k, v in vars(args).items()}}

    log('part 1: do relevant documents repeat earlier relevant claims? (test tuning topics, official graded qrels)')
    t_topics, _, t_grades, t_assessed, t_qranking = load_set('test', False, tuning, args.db)
    rel_by_q = collections.defaultdict(list)
    q_text = {}
    for tid, topic in t_topics.items():
        for q in topic['questions']:
            q_text[(tid, q['qid'])] = query_of(topic, q)
    t_day = {}
    for line in open(SETS['test']['qrels']):
        tid, day, qid, doc, rel = line.split()
        if tid in t_topics and rel in GAIN:
            t_day[(tid, qid, doc)] = day
    for (tid, qid, doc), day in t_day.items():
        rel_by_q[(tid, qid)].append((day, doc))
    claims.prepare({doc for (_, _, doc) in t_day}, set(q_text.values()))
    rows1 = []
    for (tid, qid), items in sorted(rel_by_q.items()):
        items.sort()
        query = q_text[(tid, qid)]
        for i, (day, doc) in enumerate(items):
            mine = claims.of(doc, query)
            bank = [c for d, other in items if d < day for c in claims.of(other, query)]
            control_bank = [c for (t2, q2), others in rel_by_q.items() if t2 == tid and q2 != qid
                            for d, other in others if d < day and (tid, qid, other) not in t_grades for c in claims.of(other, q_text[(t2, q2)])]
            rows1.append({'tid': tid, 'qid': qid, 'day': day, 'doc': doc, 'grade': t_grades[(tid, qid, doc)], 'first': not bank,
                          'labels': claims.judge(mine, bank), 'control': claims.judge(mine, control_bank)})
    claims.save()
    log(f'  {len(rows1)} relevant (document, question) pairs judged; {claims.nli_calls} NLI pairs so far')

    def summary1(rows: list[dict], key: str) -> dict:
        classes = collections.Counter(doc_class(r[key]) for r in rows)
        flat = collections.Counter(label for r in rows for label in r[key])
        n = sum(classes.values()) - classes['no claim']
        m = sum(flat.values())
        return {'pairs': len(rows), 'with claims': n, 'all known': classes['all known'] / max(1, n), 'has update': classes['has update'] / max(1, n),
                'has new': classes['has new'] / max(1, n), 'claims': m, 'claims known': flat['known'] / max(1, m), 'claims update': flat['update'] / max(1, m)}

    later = [r for r in rows1 if not r['first']]
    part1 = {'all relevant, own-question bank': summary1(later, 'labels'), 'all relevant, other-question bank (control)': summary1(later, 'control')}
    for grade, name in ((1, 'awareness'), (5, 'assessment'), (20, 'action')):
        part1[f'grade {name}'] = summary1([r for r in later if r['grade'] == grade], 'labels')
    for tid in sorted(t_topics):
        part1[f'topic {tid}'] = summary1([r for r in later if r['tid'] == tid], 'labels')
    results['part1'] = part1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))

    log('part 4: does claim novelty explain the reference question ranking? (test tuning topics)')
    by_day_q = collections.defaultdict(list)
    for r in rows1:
        by_day_q[(r['tid'], r['day'], r['qid'])].append(r)
    order_index = {tid: {q['qid']: i for i, q in enumerate(t['questions'])} for tid, t in t_topics.items()}
    sys.path.insert(0, str(args.scorer))
    from cdet_scorer.measures import RBO
    rankers = {
        'topic question order': lambda tid, day, q: 0,
        'relevant documents': lambda tid, day, q: len(by_day_q[(tid, day, q)]),
        'highest grade': lambda tid, day, q: max((r['grade'] for r in by_day_q[(tid, day, q)]), default=0),
        'summed grades': lambda tid, day, q: sum(r['grade'] for r in by_day_q[(tid, day, q)]),
        'new or updated claims': lambda tid, day, q: sum(l in ('new', 'update') for r in by_day_q[(tid, day, q)] for l in r['labels']),
        'updated claims, then new': lambda tid, day, q: (sum(l == 'update' for r in by_day_q[(tid, day, q)] for l in r['labels']),
                                                          sum(l == 'new' for r in by_day_q[(tid, day, q)] for l in r['labels'])),
        'summed grades x novel share': lambda tid, day, q: sum(r['grade'] * (sum(l != 'known' for l in r['labels']) / max(1, len(r['labels'])) if r['labels'] else 1) for r in by_day_q[(tid, day, q)]),
    }
    rbo = collections.defaultdict(list)
    coverage = []
    rng = random.Random(20261207)
    for (tid, day), ref in sorted(t_qranking.items()):
        with_rel = {q for (t, d, q) in by_day_q if t == tid and d == day}
        coverage.append(len(set(ref) & with_rel) / max(1, len(set(ref) | with_rel)))
        if len(ref) < 2:
            continue
        for name, key in rankers.items():
            ranked = sorted(ref, key=lambda q: (key(tid, day, q), -order_index[tid].get(q, 99)), reverse=True)
            rbo[name].append(RBO._rbo(ranked, ref, 0.8))
        shuffles = []
        for _ in range(200):
            perm = list(ref)
            rng.shuffle(perm)
            shuffles.append(RBO._rbo(perm, ref, 0.8))
        rbo['random order (mean of 200)'].append(sum(shuffles) / len(shuffles))
    results['part4'] = {'topic-days with a reference ranking of 2 or more': len(rbo['relevant documents']),
                        'reference set equals questions with relevant documents (mean Jaccard)': sum(coverage) / max(1, len(coverage)),
                        'mean RBO(p=0.8)': {name: sum(v) / len(v) for name, v in rbo.items()}}
    args.out.write_text(json.dumps(results, indent=1))

    log('parts 2 and 3: rebuild the leading design on the sweep topics')
    excluded = {tuple(s.split(':', 1)) for s in args.exclude}
    topics, relq, origin = {}, collections.defaultdict(set), {}
    assessed = collections.defaultdict(set)
    jev, t5, shortlist = {}, {}, {}
    for name in ('dev', 'test'):
        only = None if name == 'dev' else {t for t in tuning if (name, t) not in excluded}
        s_topics, s_relq, _, s_assessed, _ = load_set(name, True, only, args.db)
        topics.update(s_topics)
        for k, v in s_relq.items():
            relq[k] |= v
        for k, v in s_assessed.items():
            assessed[k] |= v
        for tid in s_topics:
            origin[tid] = name
        for model, store in (('jev', jev), ('t5', t5)):
            for path in sorted(p for pattern in SETS[name][model] for p in glob.glob(pattern)):
                data = json.load(open(path))
                for key, value in data['scores'].items():
                    tid, rest = key.split('|', 1)
                    if f'{name}_{tid}' in s_topics:
                        store[f'{name}_{tid}|{rest}'] = value
                for key, docs in data['shortlist'].items():
                    tid, day = key.split('|')
                    if f'{name}_{tid}' in s_topics:
                        shortlist[(f'{name}_{tid}', day)] = docs[:5]
    questions = {tid: [q['qid'] for q in t['questions']] for tid, t in topics.items()}
    if args.run:
        ordered = {}
        with open(args.run) as f:
            next(f)
            for line in f:
                record = json.loads(line)
                if record['topic'] not in topics:
                    continue
                for day, entries in record['results'].items():
                    for entry in entries:
                        ordered[(record['topic'], entry['qid'], day)] = [hit['doc_id'] for hit in entry['doc_ranking']]
        q_row = None
        log(f'  using the documents returned by {args.run}: {len(ordered)} question-days')
    else:
        sweep = list(csv.DictReader(open(args.sweep)))
        topic_row = next(r for r in sweep if r['stage'] == 'topic' and r['signal'] == args.topic_signal and r['rule'] == 'fixed' and r['param'] == args.topic_param)
        base = f'{args.topic_signal}:fixed:{args.topic_param}'
        q_row = next(r for r in sweep if r['stage'] == 'question' and r['base'] == base and r['signal'] == args.question_signal and r['rule'] == args.question_rule and r['param'] == args.question_param)
        topic_cut = float(topic_row['threshold'])
        q_cut = float(q_row['threshold']) if args.question_rule == 'fixed' else None
        question_text = f'question cut {math.exp(q_cut):.3f}' if q_cut is not None else f'question quantile {args.question_param} over {args.question_window} days'
        log(f'  topic cut {math.exp(topic_cut):.3f}, {question_text}; sweep point: abstention {float(q_row["abstention"]):.4f}, RR\' {float(q_row["rr"]):.4f}')
        mix = {k: math.log((math.exp(v) + math.exp(jev[k])) / 2) for k, v in t5.items() if k in jev}
        fired = set()
        for (tid, day), docs in shortlist.items():
            values = sorted((jev[f'{tid}|{day}|{d}|{q}'] for d in docs for q in questions[tid]), reverse=True)
            if math.log(sum(math.exp(v) for v in values[:3]) / 3) > topic_cut:
                fired.add((tid, day))
        best_mix = {(tid, q, day): max(mix[f'{tid}|{day}|{d}|{q}'] for d in docs) for (tid, day), docs in shortlist.items() for q in questions[tid]}
        if q_cut is not None:
            speak = {(tid, q, day) for (tid, day) in fired for q in questions[tid] if best_mix[(tid, q, day)] > q_cut}
        else:
            history = collections.defaultdict(list)
            for (tid, q, day), value in sorted(best_mix.items(), key=lambda item: item[0][2]):
                history[(tid, q)].append((day, value))
            speaks_on = {key: history_fire(values, 'quantile', float(args.question_param), args.question_window, args.question_warmup, True) for key, values in history.items()}
            speak = {(tid, q, day) for (tid, day) in fired for q in questions[tid] if day in speaks_on[(tid, q)]}
        log(f'  topic gate fires on {len(fired)} topic-days; {len(speak)} question-days speak; ranking them by BM25 + monoT5')
        ordered = {}
        for day in sorted({d for _, d in fired}):
            todays = [tid for tid in topics if (tid, day) in fired]
            index = DayIndex(db.execute('select id, text from documents where day=?', (day,)).fetchall())
            for tid in todays:
                docs = shortlist[(tid, day)]
                topic = topics[tid]
                label = topic['label'].replace('-', ' ').replace('_', ' ')
                for q in topic['questions']:
                    if (tid, q['qid'], day) not in speak:
                        continue
                    own = {doc: v for v, doc in index.scores(f"{label}: {q['question']} {topic['narrative']}", docs)}
                    total = {doc: 0.0 for doc in docs}
                    for value in (lambda d: own.get(d, -1e9), lambda d, q=q: t5[f"{tid}|{day}|{d}|{q['qid']}"]):
                        for rank, doc in enumerate(sorted(docs, key=lambda d: -value(d)), 1):
                            total[doc] += 1 / (60 + rank)
                    ordered[(tid, q['qid'], day)] = sorted(docs, key=lambda d: -total[d])[:3]

    tmp = Path(tempfile.mkdtemp(prefix='novelty_probe_'))
    qrels = tmp / 'qrels_assumed_quiet.txt'
    active = collections.defaultdict(set)
    for tid, _, day in relq:
        active[tid].add(day)
    lines = [f'{tid} {day} {qid} {doc} awareness' for (tid, qid, day), docs in sorted(relq.items()) for doc in sorted(docs)]
    lines += [f'{tid} {day} * dummy_doc not-relevant' for tid in topics for day in all_days if day not in active[tid]]
    qrels.write_text('\n'.join(lines) + '\n')
    topics_file = tmp / 'topics.jsonl'
    topics_file.write_text(''.join(json.dumps(topics[t]) + '\n' for t in sorted(topics)))

    def evaluate(run: dict) -> dict:
        path = tmp / 'run.json'
        with open(path, 'w') as f:
            f.write(json.dumps({'runtag': 'novelty_probe', 'description': 'novelty probe', 'run_type': 'automatic', 'models': [], 'extern': '', 'extra': None}) + '\n')
            for tid in sorted(topics):
                by_day = {day: [] for day in all_days}
                for (t, qid, day), docs in sorted(run.items()):
                    if t == tid and docs:
                        by_day[day].append({'qid': qid, 'question_rank': len(by_day[day]) + 1, 'question_text': None,
                                            'doc_ranking': [{'doc_id': d, 'score': float(len(docs) - i)} for i, d in enumerate(docs)], 'extra': None})
                f.write(json.dumps({'topic': tid, 'results': by_day, 'extra': None}) + '\n')
        overall = summarise(score(args.scorer, qrels, topics_file, path, 'awareness', 100))['overall']
        return {'abstention': overall.get('abstention'), 'noise': overall.get('noise'), 'rr': overall.get("recip_rank'"), 'ap': overall.get("ap'"),
                'ndcg': overall.get("ndcg'"), 'found': overall.get('num_rel_ret'), 'returned': overall.get('num_ret')}

    built = evaluate(ordered)
    sweep_text = 'given run' if q_row is None else f'sweep: {float(q_row["abstention"]):.4f}, {float(q_row["rr"]):.4f}'
    log(f'  rebuilt design: abstention {built["abstention"]:.4f}, RR\' {built["rr"]:.4f} ({sweep_text})')

    log('part 2: sort the design\'s false alarms (oracle bank: earlier relevant documents for the same question)')
    q_query = {(tid, q['qid']): query_of(topics[tid], q) for tid in topics for q in topics[tid]['questions']}
    rel_docs_q = collections.defaultdict(list)
    for (tid, qid, day), docs in relq.items():
        for doc in docs:
            rel_docs_q[(tid, qid)].append((day, doc))
    needed = {d for docs in ordered.values() for d in docs} | {d for items in rel_docs_q.values() for _, d in items}
    claims.prepare(needed, set(q_query.values()))
    alarms = []
    returned_rel = 0
    began = time.monotonic()
    for number, ((tid, qid, day), docs) in enumerate(sorted(ordered.items(), key=lambda kv: kv[0][2]), 1):
        if number % 1000 == 0 or number == len(ordered):
            rate = number / (time.monotonic() - began)
            log(f'  part 2: {number}/{len(ordered)} question-days, {claims.nli_calls} NLI pairs, ETA {(len(ordered) - number) / rate / 60:.1f} min')
            claims.checkpoint()
        query = q_query[(tid, qid)]
        bank = [c for d, other in rel_docs_q[(tid, qid)] if d < day for c in claims.of(other, query)]
        for doc in docs:
            if doc in relq.get((tid, qid, day), set()):
                returned_rel += 1
                continue
            answers = math.exp(jev[f'{tid}|{day}|{doc}|{qid}']) >= args.answers
            labels = claims.judge(claims.of(doc, query), bank) if answers else []
            cls = 'does not answer' if not answers else {'all known': 'old news', 'has update': 'answers, has update', 'has new': 'answers, has new', 'no claim': 'answers, no claim'}[doc_class(labels)]
            alarms.append({'tid': tid, 'qid': qid, 'day': day, 'doc': doc, 'class': cls, 'assessed': day in assessed[tid],
                           'answerable': (tid, qid, day) in relq})
    claims.save()
    log(f'  {len(alarms)} false-alarm documents, {returned_rel} relevant documents returned; {claims.nli_calls} NLI pairs so far')
    part2 = {}
    for scope, rows in (('all days', alarms), ('assessed days', [a for a in alarms if a['assessed']]), ('unassessed days', [a for a in alarms if not a['assessed']])):
        counts = collections.Counter(a['class'] for a in rows)
        part2[scope] = {'false alarms': len(rows), **{k: v / max(1, len(rows)) for k, v in sorted(counts.items())}}
    part2['relevant documents returned'] = returned_rel
    part2['by topic (all days)'] = {tid: {'false alarms': len(rs), 'old news': sum(a['class'] == 'old news' for a in rs) / max(1, len(rs))}
                                    for tid in sorted(topics) for rs in [[a for a in alarms if a['tid'] == tid]]}
    results['part2'] = part2
    args.out.write_text(json.dumps(results, indent=1))

    log('part 3: rescore with false alarms removed')
    drop_old = {(a['tid'], a['qid'], a['day'], a['doc']) for a in alarms if a['class'] == 'old news'}
    drop_all = {(a['tid'], a['qid'], a['day'], a['doc']) for a in alarms}
    drop_answering = {(a['tid'], a['qid'], a['day'], a['doc']) for a in alarms if a['class'] != 'does not answer'}
    variants = {'leading design as built': ordered}
    for name, drop in (('drop old-news false alarms (oracle, the novelty ceiling)', drop_old),
                       ('drop every false alarm that answers its question', drop_answering),
                       ('drop every false alarm (perfect precision)', drop_all)):
        variants[name] = {k: [d for d in docs if (*k, d) not in drop] for k, docs in ordered.items()}
    self_run = {}
    self_bank = collections.defaultdict(list)
    dropped_rel = dropped_nonrel = 0
    began = time.monotonic()
    for number, ((tid, qid, day), docs) in enumerate(sorted(ordered.items(), key=lambda kv: kv[0][2]), 1):
        if number % 500 == 0 or number == len(ordered):
            rate = number / (time.monotonic() - began)
            log(f'  part 3 self-bank: {number}/{len(ordered)} question-days, {claims.nli_calls} NLI pairs, bank claims {sum(len(b) for b in self_bank.values())}, ETA {(len(ordered) - number) / rate / 60:.1f} min')
            claims.checkpoint()
        query = q_query[(tid, qid)]
        keep = []
        for doc in docs:
            mine = claims.of(doc, query)
            labels = claims.judge(mine, self_bank[(tid, qid)])
            if labels and all(l == 'known' for l in labels):
                if doc in relq.get((tid, qid, day), set()):
                    dropped_rel += 1
                else:
                    dropped_nonrel += 1
                continue
            keep.append(doc)
        self_bank[(tid, qid)].extend(c for doc in keep for c in claims.of(doc, query))
        self_run[(tid, qid, day)] = keep
    variants['drop documents whose claims the system already returned (realistic self-bank)'] = self_run
    claims.save()
    part3 = {name: evaluate(run) for name, run in variants.items()}
    part3['realistic self-bank: dropped relevant / dropped non-relevant'] = [dropped_rel, dropped_nonrel]
    results['part3'] = part3
    results['nli pairs'] = claims.nli_calls
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))
    log(f'wrote {args.out}')
    print(json.dumps(results, indent=1))


if __name__ == '__main__':
    main()
