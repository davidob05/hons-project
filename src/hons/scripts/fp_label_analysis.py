import json, collections, re, math
L = json.load(open('llm_labels.json'))
items = {i['id']: i for i in json.load(open('docs/tuning_results/fp_review/items.json'))['items']}
key = {k['id']: k for k in json.load(open('docs/tuning_results/fp_review/key.json'))['items']}
VALID = {'yes', 'partly', 'not_new', 'no_other_aspect', 'no_off_topic', 'unreadable'}
ids = [l['id'] for l in L]
print('records', len(L), 'unique ids', len(set(ids)), 'missing', sorted(set(items) - set(ids))[:5], 'unknown', sorted(set(ids) - set(items))[:5])
print('invalid labels', [l['id'] for l in L if l['answers_question'] not in VALID])
norm = lambda s: re.sub(r'\s+', ' ', s).strip().lower()
bad_quotes = [l['id'] for l in L if l['evidence'] and norm(l['evidence']) not in norm(items[l['id']]['document_text'])]
print('evidence present', sum(bool(l['evidence']) for l in L), 'evidence not found verbatim in the article', len(bad_quotes), bad_quotes[:10])
print('yes with no evidence', [l['id'] for l in L if l['answers_question'] == 'yes' and not l['evidence']])
print('grade on non-yes', [l['id'] for l in L if l['answers_question'] != 'yes' and l['grade']])
lab = {l['id']: l for l in L}
C = collections.Counter(l['answers_question'] for l in L)
order = ['yes', 'partly', 'not_new', 'no_other_aspect', 'no_off_topic', 'unreadable']
def wilson(k, n, z=1.96):
    if n == 0: return (float('nan'),) * 2
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)
def row(name, ids):
    c = collections.Counter(lab[i]['answers_question'] for i in ids); n = len(ids)
    y = c['yes']; yp = y + c['partly']
    lo, hi = wilson(y, n)
    return f"{name:38s} {n:4d}  " + ' '.join(f'{c[o]:4d}' for o in order) + f"   yes {y / n:5.1%} [{lo:.0%}-{hi:.0%}]  yes+partly {yp / n:5.1%}"
print(f"\n{'group':38s} {'n':>4s}  " + ' '.join(f'{o[:4]:>4s}' for o in order))
print(row('all', list(lab)))
for a in sorted({k['assessor'] for k in key.values()}):
    print(row(a.split(' (')[0], [i for i in lab if key[i]['assessor'] == a]))
for t in sorted({k['topic'] for k in key.values()}):
    print(row(t, [i for i in lab if key[i]['topic'] == t]))
for t in sorted({k['topic'] for k in key.values()}):
    for a in sorted({k['assessor'] for k in key.values()}):
        ids_ = [i for i in lab if key[i]['topic'] == t and key[i]['assessor'] == a]
        if ids_: print(row(f'  {t} {a.split(" (")[0]}', ids_))
def band(v, edges):
    for lo, hi in zip(edges, edges[1:]):
        if lo <= v < hi: return f'{lo:.2f}-{hi:.2f}'
    return f'>={edges[-1]}'
for m, edges in (('jev', [0, .2, .3, .45, .6, 1.01]), ('monot5', [0, .01, .1, .5, .9, 1.01])):
    print(f'\nby {m}')
    for b in sorted({band(key[i][m], edges) for i in lab}):
        print(row(f'  {m} {b}', [i for i in lab if band(key[i][m], edges) == b]))
print('\nby question busyness (relevant documents in all)')
for name, f in (('quiet 0-5', lambda n: n <= 5), ('middling 6-20', lambda n: 6 <= n <= 20), ('busy >20', lambda n: n > 20)):
    print(row('  ' + name, [i for i in lab if f(key[i]['question_relevant_documents_in_all'])]))
print('\nby whether officially relevant to another question that day')
sib = [i for i in lab if key[i]['relevant_to_other_questions_that_day']]
print(row('  relevant to a sibling', sib)); print(row('  not', [i for i in lab if i not in sib]))
agree = sum(1 for i in sib if lab[i]['answers_other_question'] and set(lab[i]['answers_other_question'].replace(' ', '').split(',')) & set(key[i]['relevant_to_other_questions_that_day']))
named = sum(1 for i in sib if lab[i]['answers_other_question'])
print(f'  of {len(sib)} officially sibling-relevant: LLM named some other question on {named}, and named an officially relevant sibling on {agree}')
others = [i for i in lab if i not in sib]
print(f'  of {len(others)} not officially sibling-relevant: LLM named another question on {sum(1 for i in others if lab[i]["answers_other_question"])}')
print('\nconfidence by label'); 
for o in order:
    cc = collections.Counter(lab[i]['confidence'] for i in lab if lab[i]['answers_question'] == o)
    if cc: print(f'  {o:16s} {dict(cc)}')
print('grades of yes', dict(collections.Counter(lab[i]['grade'] for i in lab if lab[i]['answers_question'] == 'yes')))
print('\nyes items')
for i in sorted(lab):
    if lab[i]['answers_question'] == 'yes':
        k = key[i]; it = items[i]
        print(f"  {i} {k['topic']} {k['question_id']} {k['assessor'].split(' (')[0]:20s} jev {k['jev']:.2f} t5 {k['monot5']:.2f} {lab[i]['confidence']:6s} | {it['question'][:70]} | {lab[i]['reason'][:150]}")
