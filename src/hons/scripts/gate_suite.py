import argparse
import collections
import json
import math
import statistics
import tempfile
from collections import deque
from pathlib import Path

import numpy as np

from hons.scripts.score import DEFAULT_SCORER, days_of, load_judgments, score, summarise
from hons.scripts.topic_pairs import loose_gate_days


def auc(pos, neg) -> float:
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    if not len(pos) or not len(neg):
        return float('nan')
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def history(values: list[float], window: int = 60, warmup: int = 30):
    z: list = [None] * len(values)
    pct: list = [None] * len(values)
    recent: deque = deque(maxlen=window)
    for i, value in enumerate(values):
        if len(recent) >= warmup:
            ordered = sorted(recent)
            median = statistics.median(ordered)
            spread = 1.4826 * statistics.median(abs(x - median) for x in ordered) or 1e-9
            z[i] = (value - median) / spread
            pct[i] = sum(1 for x in ordered if x < value) / len(ordered)
        recent.append(value)
    return z, pct


def main():
    parser = argparse.ArgumentParser(description='Test every gate on the all-days topic scoring results: detection of active days, then the promising ones end to end with the official scorer')
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--db', type=Path, default=Path('docs.db'))
    parser.add_argument('--topics', type=Path, default=Path('data/dev-topics-all-docs.jsonl'))
    parser.add_argument('--judgments', type=Path, nargs='*', default=[Path('data/dev-topics-all-docs.jsonl'), Path('data/silver-judgments.jsonl')])
    parser.add_argument('--base', default='bm25_doc_both')
    parser.add_argument('--skip-end-to-end', action='store_true')
    parser.add_argument('--skip-detection', action='store_true')
    parser.add_argument('--only-rule', help='run only the end-to-end rows whose question rule contains this text')
    args = parser.parse_args()

    topics = {}
    for line in open(args.topics):
        topic = json.loads(line)
        topics[topic['tid']] = topic
    judged: dict[tuple[str, str], set[str]] = {}
    for path in args.judgments:
        for key, docs in load_judgments(path).items():
            judged.setdefault(key, set()).update(docs)
    doc_day = days_of(args.db, set().union(*judged.values()))
    relq: dict[tuple[str, str, str], set[str]] = {}
    for (tid, qid), docs in judged.items():
        for doc_id in docs:
            if doc_id in doc_day:
                relq.setdefault((tid, qid, doc_day[doc_id]), set()).add(doc_id)
    active = collections.defaultdict(set)
    for tid, _, day in relq:
        active[tid].add(day)

    data = {}
    for tid in topics:
        short = tid[-3:]
        data[tid] = {cell: json.load(open(args.runs / f'gx_tg_{short}_{cell}' / 'pair_scores.json')) for cell in ('q', 'lq')}
    all_days = sorted(data[next(iter(topics))]['q']['series'][next(iter(topics))])
    day_index = {d: i for i, d in enumerate(all_days)}
    eval_days = set(all_days[30:])
    names = {'cd2026_001': 'French', 'cd2026_002': 'Satell.'}

    series, loose, rerank = {}, {}, {}
    gates: dict[str, dict[str, tuple[dict, set]]] = collections.defaultdict(dict)
    for tid in topics:
        ser = data[tid]['q']['series'][tid]
        best = [ser[d][0] if ser.get(d) else 0.0 for d in all_days]
        gap = [ser[d][0] - ser[d][9] if len(ser.get(d, [])) > 9 else 0.0 for d in all_days]
        top5 = [sum(ser[d][:5]) / 5 if len(ser.get(d, [])) >= 5 else 0.0 for d in all_days]
        series[tid] = {'best': best, 'gap': gap, 'top5': top5}
        loose[tid] = loose_gate_days(all_days, best, data[tid]['q']['selected_days'] and 0.6, 60, 30)
        feats = {'best score': best, 'gap best-10th': gap, 'top-5 mean': top5}
        for fname, vals in feats.items():
            z, pct = history(vals)
            zmap = {d: z[i] for i, d in enumerate(all_days) if z[i] is not None}
            for q in (0.8, 0.9, 0.95):
                gates[f'topic BM25 {fname}, quantile {q}'][tid] = (zmap, {d for i, d in enumerate(all_days) if pct[i] is not None and pct[i] > q})
            for c in (1, 2, 3):
                gates[f'topic BM25 {fname}, MAD c={c}'][tid] = (zmap, {d for i, d in enumerate(all_days) if z[i] is not None and z[i] > c})
        for cell in ('q', 'lq'):
            scores = data[tid][cell]['scores']
            shortlist = data[tid][cell]['shortlist']
            probs = {}
            for day in sorted(loose[tid]):
                docs = shortlist.get(f'{tid}|{day}', [])[:5]
                values = [math.exp(scores[f'{tid}|{day}|{doc}|{q["qid"]}']) for doc in docs for q in topics[tid]['questions'] if f'{tid}|{day}|{doc}|{q["qid"]}' in scores]
                if values:
                    probs[day] = values
            rerank[(tid, cell)] = probs
            ordered_days = [d for d in all_days if d in probs]
            logmax = [math.log(max(max(probs[d]), 1e-12)) for d in ordered_days]
            top3 = [math.log(max(sum(sorted(probs[d], reverse=True)[:3]) / 3, 1e-12)) for d in ordered_days]
            for fname, vals in (('best pair', logmax), ('top-3 pair mean', top3)):
                z, pct = history(vals, 60, 20)
                zmap = {d: z[i] for i, d in enumerate(ordered_days) if z[i] is not None}
                for q in (0.5, 0.7, 0.8, 0.9):
                    gates[f'reranker [{cell}] {fname}, history quantile {q}'][tid] = (zmap, {d for i, d in enumerate(ordered_days) if pct[i] is not None and pct[i] > q})
                for c in (1, 2):
                    gates[f'reranker [{cell}] {fname}, history MAD c={c}'][tid] = (zmap, {d for i, d in enumerate(ordered_days) if z[i] is not None and z[i] > c})
            pmap = {d: max(v) for d, v in probs.items()}
            for t in (0.5, 0.2, 0.1, 0.05, 0.02):
                gates[f'reranker [{cell}] best pair probability >= {t}'][tid] = (pmap, {d for d, v in pmap.items() if v >= t})
            for k in (1, 3, 5):
                cmap = {d: sum(1 for x in v if x >= 0.2) for d, v in probs.items()}
                gates[f'reranker [{cell}] at least {k} pairs with probability >= 0.2'][tid] = (cmap, {d for d, v in cmap.items() if v >= k})
    for tid in topics:
        for cell in ('q', 'lq'):
            t1 = gates['topic BM25 best score, quantile 0.8'][tid][1]
            t1b = gates['topic BM25 best score, quantile 0.9'][tid][1]
            t1c = gates['topic BM25 best score, quantile 0.95'][tid][1]
            cut = gates[f'reranker [{cell}] best pair probability >= 0.1'][tid][1]
            hist5 = gates[f'reranker [{cell}] best pair, history quantile 0.5'][tid][1]
            strong = gates[f'reranker [{cell}] best pair probability >= 0.5'][tid][1]
            gates[f'cascade [{cell}]: BM25 q0.8 AND reranker probability >= 0.1'][tid] = ({}, t1 & cut)
            gates[f'cascade [{cell}]: BM25 q0.9 AND reranker history quantile 0.5'][tid] = ({}, t1b & hist5)
            gates[f'cascade [{cell}]: BM25 q0.95 OR reranker probability >= 0.5'][tid] = ({}, t1c | strong)

    if not args.skip_detection:
      print('DETECTION: does the topic fire on active days and stay silent on quiet days? (days without a relevant document in the dev judgments are assumed quiet; first 30 days excluded)')
      print(f"{'gate':70}" + ''.join(f'{names[t]:>8} act%{names[t]:>8} sil%{names[t]:>8} AUC' for t in topics) + f"{'  fired% (all days)':>22}")
      summary = []
      for gname in sorted(gates):
          row = f'{gname:70}'
          fired_all = []
          for tid in topics:
              zmap, fire = gates[gname][tid]
              act = active[tid] & eval_days
              quiet = eval_days - active[tid]
              fire_e = fire & eval_days
              act_fired = len(fire_e & act) / len(act)
              quiet_silent = 1 - len(fire_e & quiet) / len(quiet)
              fired_all.append(len(fire_e) / len(eval_days))
              area = auc([zmap.get(d, -1e9) for d in act], [zmap.get(d, -1e9) for d in quiet]) if zmap else float('nan')
              row += f'{100 * act_fired:13.0f}{100 * quiet_silent:13.0f}{area:12.3f}'
              summary.append((gname, tid, act_fired, quiet_silent, area))
          print(row + f'{100 * statistics.mean(fired_all):14.0f}')

    if args.skip_end_to_end:
        return
    shortlist_ids = {tid: data[tid]['q']['top_ids'] for tid in topics}
    qscores = {tid: data[tid]['q']['scores'] for tid in topics}
    lqscores = {tid: data[tid]['lq']['scores'] for tid in topics}
    question_ids = {tid: [q['qid'] for q in topics[tid]['questions']] for tid in topics}
    qbest_hist: dict[tuple[str, str], dict[str, float]] = {}
    for tid in topics:
        for qid in question_ids[tid]:
            ordered_days = sorted(loose[tid])
            values = []
            for day in ordered_days:
                docs = data[tid]['q']['shortlist'].get(f'{tid}|{day}', [])[:5]
                got = [qscores[tid][f'{tid}|{day}|{doc}|{qid}'] for doc in docs if f'{tid}|{day}|{doc}|{qid}' in qscores[tid]]
                values.append(max(got) if got else -30.0)
            z, pct = history(values, 60, 20)
            qbest_hist[(tid, qid)] = {d: (pct[i] if pct[i] is not None else 0.0, values[i]) for i, d in enumerate(ordered_days)}

    def lists_for(tid: str, fire: set[str], rule: str) -> dict[tuple[str, str, str], list[str]]:
        out = {}
        if rule.startswith('per-question fusion'):
            for day in fire:
                docs = shortlist_ids[tid].get(f'{tid}|{day}', [])[:5]
                for qid in question_ids[tid]:
                    own = base_scores.get((tid, qid, day), {})
                    by_bm25 = sorted(docs, key=lambda doc: -own.get(doc, -1e9))
                    by_t5 = sorted(docs, key=lambda doc: -lqscores[tid].get(f'{tid}|{day}|{doc}|{qid}', -99.0))
                    fused = {doc: 1 / (60 + by_bm25.index(doc) + 1) + 1 / (60 + by_t5.index(doc) + 1) for doc in docs}
                    keep = sorted(docs, key=lambda doc: -fused[doc])[:3]
                    if 'history' in rule:
                        info = qbest_hist[(tid, qid)].get(day)
                        if info is None or info[0] <= 0.5:
                            keep = []
                    out[(tid, qid, day)] = keep
            return out
        if rule == 'each question own BM25 top 3':
            for day in fire:
                for qid in question_ids[tid]:
                    out[(tid, qid, day)] = base_lists.get((tid, qid, day), [])
            return out
        nq = len(question_ids[tid])
        for day in fire:
            docs = shortlist_ids[tid].get(f'{tid}|{day}', [])[:5]
            table = {doc: {qid: qscores[tid][f'{tid}|{day}|{doc}|{qid}'] for qid in question_ids[tid] if f'{tid}|{day}|{doc}|{qid}' in qscores[tid]} for doc in docs}
            for qid in question_ids[tid]:
                keep = []
                for doc in docs:
                    row = table[doc]
                    ok = True
                    if row and qid in row:
                        if rule in ('margin 6', 'question cut 0.1 + margin 6') and max(row.values()) - row[qid] > 6:
                            ok = False
                        if rule == 'top 50% of questions' and sorted(row.values(), reverse=True).index(row[qid]) >= max(1, round(0.5 * nq)):
                            ok = False
                    if ok:
                        keep.append(doc)
                if rule in ('question history 0.5', 'question cut 0.1', 'question cut 0.1 + margin 6'):
                    info = qbest_hist[(tid, qid)].get(day)
                    if info is None:
                        keep = []
                    elif rule == 'question history 0.5' and info[0] <= 0.5:
                        keep = []
                    elif rule.startswith('question cut') and math.exp(info[1]) < 0.1:
                        keep = []
                if rule.startswith('order by question score'):
                    source = lqscores[tid] if rule.endswith('[lq]') else qscores[tid]
                    keep = sorted(keep, key=lambda doc: -source.get(f'{tid}|{day}|{doc}|{qid}', -99.0))
                out[(tid, qid, day)] = keep[:3]
        return out

    base_lists: dict[tuple[str, str, str], list[str]] = {}
    base_scores: dict[tuple[str, str, str], dict[str, float]] = {}
    base_file = open(next(args.runs.glob(f'{args.base}-*/run.json')))
    next(base_file)
    for line in base_file:
        record = json.loads(line)
        for day, questions_of_day in record['results'].items():
            for question in questions_of_day:
                ranked = sorted(question['doc_ranking'], key=lambda hit: -hit['score'])
                base_lists[(record['topic'], question['qid'], day)] = [hit['doc_id'] for hit in ranked[:3]]
                base_scores[(record['topic'], question['qid'], day)] = {hit['doc_id']: hit['score'] for hit in ranked}

    judged_docs = {(tid, qid, day): docs for (tid, qid, day), docs in relq.items()}
    qrels_lines = []
    for (tid, qid, day), docs in sorted(judged_docs.items()):
        for doc in sorted(docs):
            qrels_lines.append(f'{tid} {day} {qid} {doc} awareness')
    for tid in topics:
        for day in all_days:
            if day not in active[tid]:
                qrels_lines.append(f'{tid} {day} * dummy_doc not-relevant')
    tmp = Path(tempfile.mkdtemp())
    qrels_path = tmp / 'qrels'
    qrels_path.write_text('\n'.join(qrels_lines) + '\n')
    base_header = json.loads(open(next(args.runs.glob(f'{args.base}-*/run.json'))).readline())

    def run_and_score(tag: str, fire_by_topic: dict[str, set[str]], rule: str):
        lists = {}
        for tid, fire in fire_by_topic.items():
            lists.update(lists_for(tid, fire, rule))
        path = tmp / f'{tag}.json'
        with open(path, 'w') as f:
            header = dict(base_header)
            header['runtag'] = tag[:20]
            f.write(json.dumps(header) + '\n')
            for tid in topics:
                results = {}
                for day in all_days:
                    entries = []
                    for qid in question_ids[tid]:
                        docs = lists.get((tid, qid, day), [])
                        if docs:
                            entries.append({'qid': qid, 'question_rank': 1, 'question_text': None, 'doc_ranking': [{'doc_id': d, 'score': float(len(docs) - i)} for i, d in enumerate(docs)]})
                    results[day] = entries
                f.write(json.dumps({'topic': tid, 'results': results, 'extra': None}) + '\n')
        values = score(DEFAULT_SCORER, qrels_path, args.topics, path, 'awareness', 100)
        path.unlink()
        return summarise(values)['overall']

    wanted = [
        ('topic BM25 best score, quantile 0.9', ['none', 'margin 6', 'top 50% of questions']),
        ('topic BM25 best score, quantile 0.8', ['none', 'margin 6', 'top 50% of questions']),
        ('topic BM25 best score, quantile 0.95', ['margin 6']),
        ('topic BM25 best score, MAD c=2', ['none', 'margin 6']),
        ('topic BM25 gap best-10th, quantile 0.9', ['margin 6']),
        ('reranker [q] best pair, history quantile 0.8', ['none', 'margin 6']),
        ('reranker [q] best pair probability >= 0.2', ['none', 'margin 6']),
        ('reranker [q] best pair probability >= 0.5', ['margin 6']),
        ('reranker [lq] best pair, history quantile 0.8', ['margin 6']),
        ('cascade [q]: BM25 q0.8 AND reranker probability >= 0.1', ['none', 'margin 6']),
        ('cascade [q]: BM25 q0.9 AND reranker history quantile 0.5', ['margin 6']),
        ('cascade [q]: BM25 q0.95 OR reranker probability >= 0.5', ['none', 'margin 6']),
        ('topic BM25 best score, quantile 0.9', ['question history 0.5', 'question cut 0.1', 'question cut 0.1 + margin 6']),
        ('topic BM25 best score, quantile 0.9', ['order by question score [q]', 'order by question score [lq]']),
        ('topic BM25 best score, quantile 0.8', ['order by question score [q]', 'order by question score [lq]']),
        ('topic BM25 best score, quantile 0.9', ['each question own BM25 top 3']),
        ('topic BM25 best score, quantile 0.8', ['each question own BM25 top 3']),
        ('reranker [q] best pair probability >= 0.2', ['each question own BM25 top 3']),
        ('topic BM25 best score, quantile 0.9', ['per-question fusion', 'per-question fusion + question history 0.5']),
        ('topic BM25 best score, quantile 0.8', ['per-question fusion', 'per-question fusion + question history 0.5']),
        ('reranker [lq] best pair probability >= 0.2', ['per-question fusion', 'per-question fusion + question history 0.5']),
    ]
    if args.only_rule:
        wanted = [(g, [r for r in rules if args.only_rule in r]) for g, rules in wanted]
    print('\nEND TO END (official scorer, all days, depth 3; quiet days scored as no-answer days by an added not-relevant judgment)')
    print(f"{'gate':58}{'question rule':>30}{'returned':>9}{'relevant':>9}{'abstain':>8}{'noise':>7}{'RR':>7}{'AP':>7}{'NDCG':>7}")
    for gname, rules in wanted:
        if gname not in gates:
            continue
        fire = {tid: gates[gname][tid][1] for tid in topics}
        for rule in rules:
            o = run_and_score(f'gs_{abs(hash((gname, rule))) % 10**6}', fire, rule)
            print(f"{gname:58}{rule:>30}{o['num_ret']:9.0f}{o['num_rel_ret']:9.0f}{o['abstention']:8.2f}{o['noise']:7.2f}{o[chr(114) + 'ecip_rank' + chr(39)]:7.3f}{o['ap' + chr(39)]:7.3f}{o['ndcg' + chr(39)]:7.3f}", flush=True)


if __name__ == '__main__':
    main()
