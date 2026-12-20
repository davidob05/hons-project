import argparse
import json
import math
import os
import sqlite3
import time
import tomllib
from pathlib import Path

SYSTEM = ('You help a news analyst who follows a topic through a fixed list of questions. '
          'You read one article at a time and say which of the questions it answers.')
INSTRUCTION = ('For each question, answer yes if the article contains information that answers that question, and no otherwise. '
               'Most articles answer none of the questions or only one or two. '
               'Count a question only if the information is about that question itself, not about the topic in general or about one of the other questions. '
               'Reply with one line per question, in order, in the form "Q1: yes" or "Q1: no".')
BEST_INSTRUCTION = ('Which one of these questions does the article answer most directly? '
                    'Many questions are about the same topic, so choose the question the article\'s new information is about, not one it only touches on. '
                    'Reply with the letter of that question only, or with none if the article answers none of them.')
LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'


def load_model(name: str, device: str, quantize: str | None = None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    extra = {}
    if quantize == 'nf4':
        from transformers import BitsAndBytesConfig

        extra['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    elif quantize == 'int8':
        from transformers import BitsAndBytesConfig

        extra['quantization_config'] = BitsAndBytesConfig(load_in_8bit=True)
    tokenizer = AutoTokenizer.from_pretrained(name)
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map=device, **extra)
        kind = 'AutoModelForCausalLM'
    except (ValueError, KeyError) as error:
        from transformers import AutoModelForImageTextToText

        print(f'AutoModelForCausalLM refused {name} ({error}); loading with AutoModelForImageTextToText', flush=True)
        model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16, device_map=device, **extra)
        kind = 'AutoModelForImageTextToText'
    return tokenizer, model.eval(), kind


def single_token(tokenizer, text: str) -> int:
    ids = tokenizer(text, add_special_tokens=False)['input_ids']
    if len(ids) != 1:
        raise SystemExit(f'{text!r} is {len(ids)} tokens for this tokenizer ({ids}); the verifier needs it to be one')
    return ids[0]


def truncate(tokenizer, text: str, most: int) -> str:
    ids = tokenizer(text, add_special_tokens=False)['input_ids']
    if len(ids) <= most:
        return text
    head = int(most * 0.6)
    return tokenizer.decode(ids[:head]) + '\n[...]\n' + tokenizer.decode(ids[len(ids) - (most - head):])


def prompt_ids(tokenizer, topic: dict, asked: list[dict], day: str, article: str, prompt: str = 'yesno') -> list[int]:
    if prompt == 'best':
        questions = '\n'.join(f'{LETTERS[i]}: {q["question"]}' for i, q in enumerate(asked))
        instruction, lead = BEST_INSTRUCTION, 'Answer:'
    else:
        questions = '\n'.join(f'Q{i}: {q["question"]}' for i, q in enumerate(asked, 1))
        instruction, lead = INSTRUCTION, 'Q1:'
    user = (f'Topic: {topic["label"].replace("-", " ")}\nNarrative: {topic["narrative"]}\n\nQuestions:\n{questions}\n\n'
            f'Article (published {day}):\n{article}\n\n{instruction}')
    messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]
    try:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer(text + lead, add_special_tokens=False)['input_ids']


def choose(model, ids: list[int], options: list[int], device: str) -> list[float]:
    import torch

    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids], device=device)).logits[0, -1].float()
    return [float(v) for v in torch.log_softmax(logits[options], dim=0)]


def verify(model, tokenizer, ids: list[int], n: int, yes: int, no: int, device: str) -> list[float]:
    import torch

    out = []
    with torch.no_grad():
        result = model(input_ids=torch.tensor([ids], device=device), use_cache=True)
        for i in range(1, n + 1):
            logits = result.logits[0, -1].float()
            pair = torch.log_softmax(torch.stack([logits[yes], logits[no]]), dim=0)
            out.append(float(pair[0]))
            if i == n:
                break
            choice = yes if pair[0] >= pair[1] else no
            step = [choice] + tokenizer(f'\nQ{i + 1}:', add_special_tokens=False)['input_ids']
            result = model(input_ids=torch.tensor([step], device=device), past_key_values=result.past_key_values, use_cache=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description='Score every shortlisted document against all of its topic\'s questions in one prompt with an instruction-tuned LLM: '
                                            'the model answers Q1 to Qn in order with yes or no, and each pair\'s score is the log probability of yes against no at that question')
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--smoke', type=int, default=0, help='score only this many documents, print the first in full, and write nothing')
    a = p.parse_args()
    cfg = tomllib.load(open(a.config, 'rb'))['run']
    order = cfg.get('order', 'given')
    if order not in ('given', 'reversed'):
        raise SystemExit(f'order must be "given" or "reversed", got {order!r}')
    prompt = cfg.get('prompt', 'yesno')
    if prompt not in ('yesno', 'best'):
        raise SystemExit(f'prompt must be "yesno" or "best", got {prompt!r}')
    start = time.time()
    log = lambda m: print(f'[{time.strftime("%H:%M:%S")} +{(time.time() - start) / 60:5.1f}m] {m}', flush=True)

    out_dir = Path(cfg['out'])
    topics = {t['tid']: t for t in map(json.loads, open(cfg['topics'])) if t['tid'] in cfg['topics_only']}
    missing = sorted(set(cfg['topics_only']) - set(topics))
    if missing:
        raise SystemExit(f'topics not in {cfg["topics"]}: {missing}')
    shortlist_all = json.load(open(cfg['shortlist']))
    shortlist = {k: v[:cfg.get('shortlist_size', 5)] for k, v in shortlist_all.items() if k.split('|')[0] in topics}
    items = sorted((k.split('|')[0], k.split('|')[1], doc) for k, docs in shortlist.items() for doc in docs)
    quantize = cfg.get('quantize')
    if quantize not in (None, 'nf4', 'int8'):
        raise SystemExit(f'quantize must be "nf4" or "int8", got {quantize!r}')
    candidates = None
    if cfg.get('candidates'):
        candidates = {k: set(v) for k, v in json.load(open(cfg['candidates'])).items() if k.split('|')[0] in topics}
        before = len(items)
        items = [it for it in items if '|'.join(it) in candidates]
        log(f'candidates {cfg["candidates"]}: {len(items):,} of {before:,} documents, asked only about their {sum(len(candidates["|".join(it)]) for it in items):,} candidate questions')
    parts, part = cfg.get('parts', 1), cfg.get('part', 1)
    if not 1 <= part <= parts:
        raise SystemExit(f'part must be between 1 and parts ({parts}), got {part}')
    if parts > 1:
        items = items[part - 1::parts]
        log(f'part {part} of {parts}: every {parts}th document from the {part}th, {len(items):,} documents')
    log(f'config {a.config}: topics {", ".join(sorted(topics))}; {len(shortlist):,} topic-days, {len(items):,} documents to verify, '
        f'{sum(len(topics[t]["questions"]) for t, _, _ in items):,} pairs; questions asked in {order} order, ' + ('which one it answers best, as letters' if prompt == 'best' else 'yes or no each'))

    db = sqlite3.connect(cfg['db'])
    wanted = sorted({doc for _, _, doc in items})
    text = {}
    for i in range(0, len(wanted), 900):
        part = wanted[i:i + 900]
        text.update(db.execute(f"select id, text from documents where id in ({','.join('?' * len(part))})", part).fetchall())
    absent = [d for d in wanted if d not in text]
    log(f'{len(text):,} of {len(wanted):,} document texts read from {cfg["db"]}' + (f'; {len(absent)} missing, scored on an empty article' if absent else ''))

    partial = out_dir / 'partial.json'
    scores: dict[str, float] = {}
    done: set[str] = set()
    if partial.exists() and not a.smoke:
        saved = json.load(open(partial))
        scores, done = saved['scores'], set(saved['done'])
        log(f'resuming: {len(done):,} documents already verified ({len(scores):,} pairs) from {partial}')

    device = cfg.get('device', 'cuda')
    log(f'loading {cfg["model"]} on {device}')
    tokenizer, model, kind = load_model(cfg['model'], device, quantize)
    yes, no = single_token(tokenizer, ' yes'), single_token(tokenizer, ' no')
    log(f'model loaded with {kind}' + (f', weights in {quantize}' if quantize else '') + f'; " yes" is token {yes}, " no" is token {no}; articles cut to {cfg["max_doc_tokens"]} tokens (first 60%, last 40%)')
    if prompt == 'best':
        most = max(len(topic['questions']) for topic in topics.values())
        if most > len(LETTERS):
            raise SystemExit(f'a topic has {most} questions, more than the {len(LETTERS)} letters')
        letters = [single_token(tokenizer, ' ' + letter) for letter in LETTERS]
        none = single_token(tokenizer, ' none')
        log(f'best-question prompt: letters A to {LETTERS[most - 1]} and " none" are single tokens; each pair scores the log probability of its letter among the topic\'s letters and none')

    todo = [it for it in items if '|'.join(it) not in done]
    if a.smoke:
        todo = todo[:a.smoke]
    save_every = cfg.get('save_every', 250)
    run_start, tokens, last_save = time.time(), 0, 0
    for number, (tid, day, doc) in enumerate(todo, 1):
        topic = topics[tid]
        asked = topic['questions'] if candidates is None else [q for q in topic['questions'] if q['qid'] in candidates[f'{tid}|{day}|{doc}']]
        asked = asked if order == 'given' else asked[::-1]
        ids = prompt_ids(tokenizer, topic, asked, day, truncate(tokenizer, text.get(doc, ''), cfg['max_doc_tokens']))
        if prompt == 'best':
            values = choose(model, ids, letters[:len(asked)] + [none], device)
            none_value, values = values[-1], values[:-1]
        else:
            values = verify(model, tokenizer, ids, len(asked), yes, no, device)
        tokens += len(ids)
        for q, v in zip(asked, values):
            scores[f'{tid}|{day}|{doc}|{q["qid"]}'] = v
        done.add(f'{tid}|{day}|{doc}')
        if a.smoke and number == 1:
            print(tokenizer.decode(ids)[-3000:], flush=True)
            if prompt == 'best':
                print('P(best) by question as asked: ' + ', '.join(f'{LETTERS[i]} ({q["qid"]}) {math.exp(v):.2f}' for i, (q, v) in enumerate(zip(asked, values))) + f', none {math.exp(none_value):.2f}', flush=True)
            else:
                print('P(yes) by question as asked: ' + ', '.join(f'Q{i} ({q["qid"]}) {math.exp(v):.2f}' for i, (q, v) in enumerate(zip(asked, values), 1)), flush=True)
        if number in (1, 5, 20, 100) or number % 250 == 0 or number == len(todo):
            rate = number / (time.time() - run_start)
            log(f'{number:,}/{len(todo):,} documents, {rate:.2f}/s, {tokens / number:,.0f} prompt tokens each, ETA {(len(todo) - number) / rate / 60:.0f} min')
        if not a.smoke and number - last_save >= save_every:
            out_dir.mkdir(parents=True, exist_ok=True)
            tmp = partial.with_suffix('.tmp')
            json.dump({'scores': scores, 'done': sorted(done)}, open(tmp, 'w'))
            os.replace(tmp, partial)
            last_save = number
    if a.smoke:
        log(f'smoke run of {len(todo)} documents finished; nothing written')
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump({'tag': cfg['tag'], 'model': cfg['model'], 'template': f'multi-question {"best question" if prompt == "best" else "yes/no"}, {order} order', 'order': order, 'prompt': prompt, 'max_doc_tokens': cfg['max_doc_tokens'],
               'scores': scores, 'shortlist': shortlist}, open(out_dir / 'pair_scores.json', 'w'))
    log(f'wrote {out_dir / "pair_scores.json"}: {len(scores):,} pairs over {len(done):,} documents')


if __name__ == '__main__':
    main()
