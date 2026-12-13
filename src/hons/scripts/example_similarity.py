import argparse
import collections
import json
import sqlite3
import time
from pathlib import Path

import numpy as np


def chunks(text: str, words: int, most: int) -> list[str]:
    tokens = text.split()
    out = [' '.join(tokens[i:i + words]) for i in range(0, max(len(tokens), 1), words)]
    return out[:most] or ['']


def main() -> None:
    p = argparse.ArgumentParser(description='Score every shortlisted document against the example documents the topic file gives for each question: '
                                            'the best similarity to the question\'s own examples (own), and that minus the best similarity to any sibling question\'s examples (margin). '
                                            'The question text always counts as one example. causal uses only examples dated on or before the day; a document never matches itself')
    p.add_argument('--pairs', type=Path, default=Path('runs/t10k_t5_lq/pair_scores.json'), help='a pair_scores.json whose pairs and shortlist are scored')
    p.add_argument('--topics', type=Path, default=Path('ignored/cd2026-test-topics.jsonl.jsonl'))
    p.add_argument('--db', type=Path, default=Path('docs.db'))
    p.add_argument('--model', default='sentence-transformers/all-MiniLM-L6-v2')
    p.add_argument('--chunk-words', type=int, default=200)
    p.add_argument('--max-chunks', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--out', type=Path, default=Path('runs'))
    a = p.parse_args()
    start = time.time()
    log = lambda m: print(f'[{time.time() - start:7.0f}s] {m}', flush=True)

    base = json.load(open(a.pairs))
    keys = list(base['scores'])
    topics_needed = sorted({k.split('|', 1)[0] for k in keys})
    shortlist = {k: v for k, v in base['shortlist'].items() if k.split('|')[0] in topics_needed}
    topics = {t['tid']: t for t in map(json.loads, open(a.topics)) if t['tid'] in topics_needed}
    log(f'{len(keys):,} pairs over {len(topics_needed)} topics from {a.pairs}')

    db = sqlite3.connect(a.db)
    docs_by_topic = {t: sorted({d for k, v in shortlist.items() if k.split('|')[0] == t for d in v}) for t in topics_needed}
    examples = {}
    for t, topic in topics.items():
        for q in topic['questions']:
            examples[(t, q['qid'])] = list(q.get('rel_docs', []))
    wanted = sorted({d for v in docs_by_topic.values() for d in v} | {d for v in examples.values() for d in v})
    text, day_of = {}, {}
    for i in range(0, len(wanted), 900):
        part = wanted[i:i + 900]
        for doc, body, day in db.execute(f"select id, text, day from documents where id in ({','.join('?' * len(part))})", part):
            text[doc], day_of[doc] = body, day
    found = {k: [d for d in v if d in text] for k, v in examples.items()}
    log(f'{len(wanted):,} documents wanted, {len(text):,} found; examples {sum(map(len, examples.values()))} given, {sum(map(len, found.values()))} in the collection')

    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import TfidfVectorizer

    encoder = SentenceTransformer(a.model, device='cpu')
    reps = {}
    for t in topics_needed:
        topic_docs = sorted(set(docs_by_topic[t]) | {d for (tt, _), v in found.items() if tt == t for d in v})
        qids = [q['qid'] for q in topics[t]['questions']]
        qtext = {q['qid']: q['question'] for q in topics[t]['questions']}
        pieces, owner = [], []
        for i, d in enumerate(topic_docs):
            for c in chunks(text.get(d, ''), a.chunk_words, a.max_chunks):
                pieces.append(c)
                owner.append(i)
        log(f'{t}: {len(topic_docs):,} documents, {len(pieces):,} chunks to embed')
        emb = encoder.encode(pieces, batch_size=a.batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        qemb = encoder.encode([qtext[q] for q in qids], normalize_embeddings=True, convert_to_numpy=True)
        owner = np.array(owner)
        index = {d: i for i, d in enumerate(topic_docs)}
        ex_ids = sorted({d for q in qids for d in found[(t, q)]})
        ex_rows = {d: emb[owner == index[d]] for d in ex_ids}
        dense_doc_ex = np.zeros((len(topic_docs), len(ex_ids)), dtype=np.float32)
        for j, e in enumerate(ex_ids):
            s = emb @ ex_rows[e].T
            best = s.max(axis=1)
            dense_doc_ex[:, j] = np.maximum.reduceat(best, np.r_[0, np.flatnonzero(np.diff(owner)) + 1])
        chunk_q = emb @ qemb.T
        dense_doc_q = np.stack([np.maximum.reduceat(chunk_q[:, k], np.r_[0, np.flatnonzero(np.diff(owner)) + 1]) for k in range(len(qids))], axis=1)
        vec = TfidfVectorizer(sublinear_tf=True, min_df=2, max_df=0.5, stop_words='english')
        m = vec.fit_transform([text.get(d, '') for d in topic_docs])
        mq = vec.transform([qtext[q] for q in qids])
        ex_cols = [index[e] for e in ex_ids]
        tfidf_doc_ex = (m @ m[ex_cols].T).toarray().astype(np.float32) if ex_ids else np.zeros((len(topic_docs), 0), dtype=np.float32)
        tfidf_doc_q = (m @ mq.T).toarray().astype(np.float32)
        reps[t] = {'index': index, 'qids': qids, 'ex_ids': ex_ids, 'dense': (dense_doc_ex, dense_doc_q), 'tfidf': (tfidf_doc_ex, tfidf_doc_q)}
        log(f'{t}: {len(ex_ids)} example documents; similarities done')

    out = {f'{rep}_{sig}_{mode}': {} for rep in ('dense', 'tfidf') for sig in ('own', 'margin') for mode in ('all', 'causal')}
    by_day = collections.defaultdict(list)
    for k in keys:
        t, day, doc, qid = k.split('|')
        by_day[(t, day)].append((doc, qid, k))
    for (t, day), items in by_day.items():
        r = reps[t]
        qpos = {q: i for i, q in enumerate(r['qids'])}
        expos = {e: j for j, e in enumerate(r['ex_ids'])}
        for mode in ('all', 'causal'):
            usable = {q: [expos[e] for e in found[(t, q)] if mode == 'all' or day_of[e] <= day] for q in r['qids']}
            for rep in ('dense', 'tfidf'):
                doc_ex, doc_q = r[rep]
                cache = {}
                for doc in {d for d, _, _ in items}:
                    i = r['index'][doc]
                    own = {}
                    for q in r['qids']:
                        cols = [j for j in usable[q] if r['ex_ids'][j] != doc]
                        v = float(doc_q[i, qpos[q]])
                        if cols:
                            v = max(v, float(doc_ex[i, cols].max()))
                        own[q] = v
                    cache[doc] = own
                for doc, qid, k in items:
                    own = cache[doc]
                    sib = max((v for q, v in own.items() if q != qid), default=0.0)
                    out[f'{rep}_own_{mode}'][k] = own[qid]
                    out[f'{rep}_margin_{mode}'][k] = own[qid] - sib
    for name, scores in out.items():
        folder = a.out / f'ex_{name}'
        folder.mkdir(parents=True, exist_ok=True)
        json.dump({'tag': f'ex_{name}', 'model': a.model if name.startswith('dense') else 'tfidf', 'template': name, 'scores': scores, 'shortlist': base['shortlist']},
                  open(folder / 'pair_scores.json', 'w'))
        log(f'wrote {folder}/pair_scores.json: {len(scores):,} pairs')


if __name__ == '__main__':
    main()
