import math
import os
import pickle
import uuid
from hashlib import sha1
from pathlib import Path
from string import Formatter

from hons.registry import REGISTRY, register
from hons.stages.s2_scores import DenseEncoder
from hons.types import DocScore, Fragments, QuestionKey, QuestionVersion, Scores

STAGE = 's2_score'


class MonoT5:
    def __init__(self, name: str, device: str | None):
        import torch
        from transformers import AutoTokenizer, T5ForConditionalGeneration

        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = T5ForConditionalGeneration.from_pretrained(name).to(self.device).eval()
        self.false_id, self.true_id = self.tokenizer.convert_tokens_to_ids(['▁false', '▁true'])

    def predict(self, pairs: list[tuple[str, str]], batch_size: int = 32, show_progress_bar: bool = False) -> list[float]:
        scores: list[float] = []
        with self.torch.no_grad():
            for start in range(0, len(pairs), batch_size):
                part = pairs[start:start + batch_size]
                encoded = self.tokenizer([f'Query: {query} Document: {passage} Relevant:' for query, passage in part],
                                         padding=True, truncation=True, max_length=512, return_tensors='pt').to(self.device)
                start_ids = self.torch.full((len(part), 1), self.model.config.decoder_start_token_id, dtype=self.torch.long, device=self.device)
                logits = self.model(**encoded, decoder_input_ids=start_ids).logits[:, 0, :]
                two = logits[:, [self.false_id, self.true_id]]
                scores.extend(self.torch.log_softmax(two, dim=1)[:, 1].tolist())
        return scores


class QuestionAnswering:
    def __init__(self, name: str, device: str | None, max_length: int = 384, max_answer_tokens: int = 30):
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(name).to(self.device).eval()
        self.max_length = max_length
        self.max_answer_tokens = max_answer_tokens

    def predict(self, pairs: list[tuple[str, str]], batch_size: int = 32, show_progress_bar: bool = False) -> list[float]:
        import numpy as np

        scores: list[float] = []
        with self.torch.no_grad():
            for start in range(0, len(pairs), batch_size):
                part = pairs[start:start + batch_size]
                encoded = self.tokenizer([query for query, _ in part], [passage for _, passage in part],
                                         truncation='only_second', max_length=self.max_length, padding=True, return_tensors='pt')
                output = self.model(**{key: value.to(self.device) for key, value in encoded.items() if key != 'offset_mapping'})
                starts = output.start_logits.float().cpu().numpy()
                ends = output.end_logits.float().cpu().numpy()
                for row in range(len(part)):
                    context = [i for i, sequence in enumerate(encoded.sequence_ids(row)) if sequence == 1]
                    if not context:
                        scores.append(-100.0)
                        continue
                    s = starts[row][context]
                    e = ends[row][context]
                    grid = s[:, None] + e[None, :]
                    width = len(context)
                    allowed = np.triu(np.ones((width, width), dtype=bool)) & ~np.triu(np.ones((width, width), dtype=bool), k=self.max_answer_tokens)
                    best = np.where(allowed, grid, -1e9).max()
                    null = starts[row][0] + ends[row][0]
                    scores.append(float(best - null))
        return scores


class SystemOne:
    def __init__(self, name: str, base_url: str | None = None, workers: int | None = None, timeout: float = 120.0, max_wait: float | None = None):
        import requests

        self.requests = requests
        self.name = name
        self.url = (base_url or os.environ.get('IDA_LLM_BASE_URL', 'http://api.llm.apps.os.dcs.gla.ac.uk/v1')).rstrip('/') + '/systemone'
        key = os.environ.get('IDA_LLM_API_KEY')
        if not key:
            key_file = Path(os.environ.get('IDA_LLM_KEY_FILE', Path.home() / '.ida_llm_key'))
            if not key_file.exists():
                raise RuntimeError(f'set IDA_LLM_API_KEY or put the key in {key_file}')
            key = key_file.read_text().strip()
        self.headers = {'Authorization': f'Bearer {key}'}
        self.workers = workers or int(os.environ.get('IDA_LLM_WORKERS', '8'))
        self.timeout = timeout
        self.max_wait = max_wait if max_wait is not None else float(os.environ.get('IDA_LLM_MAX_WAIT', '900'))
        self.instructions = os.environ.get('IDA_LLM_INSTRUCTIONS', 'Does this passage contain information that answers the question: {query}')
        self.warm = False

    def post(self, body: dict, pause: float | None = None) -> dict:
        import time

        started = time.monotonic()
        attempt = 0
        while True:
            try:
                response = self.requests.post(self.url, headers=self.headers, json=body, timeout=self.timeout)
                if response.status_code not in (429, 500, 502, 503, 504):
                    if response.status_code >= 400:
                        raise RuntimeError(f'{self.name}: HTTP {response.status_code}: {response.text[:500]}')
                    return response.json()
                problem = f'HTTP {response.status_code}: {response.text[:200].strip()}'
            except self.requests.RequestException as error:
                problem = str(error)
            waited = time.monotonic() - started
            if waited >= self.max_wait:
                raise RuntimeError(f'{self.name}: gave up after {waited:.0f}s: {problem}')
            delay = pause if pause is not None else min(60.0, 5.0 * 2 ** attempt)
            print(f'{self.name}: {problem}; retrying in {delay:.0f}s ({waited:.0f}s so far)', flush=True)
            time.sleep(delay)
            attempt += 1

    def warm_up(self) -> None:
        if self.warm:
            return
        print(f'{self.name}: checking the model is up (it can take a few minutes to start)', flush=True)
        self.post({'model': self.name, 'state': 'The sky is blue.',
                   'questions': {'q0': {'type': 'noul', 'instructions': 'Is the sky blue?'}}}, pause=30.0)
        print(f'{self.name}: ready', flush=True)
        self.warm = True

    def ask(self, passage: str, queries: list[str]) -> list[float]:
        body = {'model': self.name, 'state': passage,
                'questions': {f'q{i}': {'type': 'noul', 'instructions': self.instructions.format(query=query)} for i, query in enumerate(queries)}}
        answers = self.post(body)['answers']
        return [self.true_logprob(answers[f'q{i}']) for i in range(len(queries))]

    @staticmethod
    def true_logprob(answer) -> float:
        if isinstance(answer, dict) and isinstance(answer.get('noul'), (int, float)):
            return math.log(max(float(answer['noul']), 1e-12))
        if isinstance(answer, dict) and 'probabilities' in answer:
            answer = answer['probabilities']
        if isinstance(answer, dict) and 'true' in answer:
            return math.log(max(float(answer['true']), 1e-12))
        raise ValueError(f'unexpected systemone answer: {answer!r}')

    def predict(self, pairs: list[tuple[str, str]], batch_size: int = 32, show_progress_bar: bool = False) -> list[float]:
        from concurrent.futures import ThreadPoolExecutor

        self.warm_up()
        groups: dict[str, list[int]] = {}
        for index, (_, passage) in enumerate(pairs):
            groups.setdefault(passage, []).append(index)
        scores = [0.0] * len(pairs)
        passages = list(groups)
        with ThreadPoolExecutor(self.workers) as pool:
            for passage, values in zip(passages, pool.map(lambda p: self.ask(p, [pairs[i][0] for i in groups[p]]), passages)):
                for index, value in zip(groups[passage], values):
                    scores[index] = value
        return scores


class JevLocal:
    def __init__(self, name: str, device: str | None):
        import json

        import torch
        from huggingface_hub import hf_hub_download
        from peft import PeftModel
        from safetensors.torch import load_file
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device or 'cuda'
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.tokenizer.padding_side = 'right'
        base = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map=self.device)
        self.model = PeftModel.from_pretrained(base, name, subfolder='adapter').merge_and_unload().eval()
        head = load_file(hf_hub_download(name, 'head.safetensors'))
        config = json.load(open(hf_hub_download(name, 'judge_config.json')))
        self.temperature = json.load(open(hf_hub_download(name, 'calibration.json')))['per_kind']['noul']
        start, end = config['slots']['ranges']['noul']
        self.weight = head['proj.weight'][start:end].float().to(self.device)
        self.bias = head['proj.bias'][start:end].float().to(self.device)
        self.instructions = os.environ.get('IDA_LLM_INSTRUCTIONS', 'Does this passage contain information that answers the question: {query}')
        self.max_tokens = int(os.environ.get('JEV_MAX_TOKENS', '1024'))

    def prompt(self, query: str, passage: str) -> list[int]:
        def build(state: str) -> str:
            return f'[kind] noul\n[state] {state}\n[question] {self.instructions.format(query=query)}\n[options]\nfalse\ntrue\n[decision]:'

        ids = self.tokenizer(build(passage), add_special_tokens=False)['input_ids']
        if len(ids) <= self.max_tokens:
            return ids
        state = self.tokenizer(passage, add_special_tokens=False)['input_ids']
        budget = max(1, len(state) - (len(ids) - self.max_tokens))
        head = int(budget * 0.6)
        kept = self.tokenizer.decode(state[:head]) + self.tokenizer.decode(state[len(state) - (budget - head):])
        return self.tokenizer(build(kept), add_special_tokens=False)['input_ids']

    def predict(self, pairs: list[tuple[str, str]], batch_size: int = 32, show_progress_bar: bool = False) -> list[float]:
        torch = self.torch
        scores: list[float] = []
        with torch.no_grad():
            for start in range(0, len(pairs), batch_size):
                encoded = [self.prompt(query, passage) for query, passage in pairs[start:start + batch_size]]
                width = max(len(ids) for ids in encoded)
                pad = self.tokenizer.pad_token_id
                input_ids = torch.tensor([ids + [pad] * (width - len(ids)) for ids in encoded], device=self.device)
                mask = torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids in encoded], device=self.device)
                hidden = self.model.model(input_ids=input_ids, attention_mask=mask).last_hidden_state
                last = hidden[torch.arange(len(encoded), device=self.device), mask.sum(1) - 1].float()
                logits = (last @ self.weight.T + self.bias) / self.temperature
                scores.extend(torch.log_softmax(logits, dim=1)[:, 1].tolist())
        return scores


def load_scorer(name: str, device: str | None):
    if name.lower().startswith('openjev'):
        return SystemOne(name)
    if name.lower().startswith('autotrust/jev'):
        return JevLocal(name, device)
    if 'monot5' in name.lower():
        return MonoT5(name, device)
    if 'squad' in name.lower() and 't5' not in name.lower():
        return QuestionAnswering(name, device)
    from sentence_transformers import CrossEncoder

    return CrossEncoder(name, device=device)


# Ref: Standard technique, no source read (reranking a first-stage candidate list with a cross-encoder that reads the
# question and a passage together). The briefing's Stage 2 "Reranker" option describes it: a cross-encoder or language
# model reranks each question's top candidates and its score feeds Stage 3. The nearest paper in References by Pipeline
# Stage.md is Nogueira, Jiang and Lin 2020 (monoT5, arXiv:2003.06713, status partial), which is a different model. The
# default model is an MS MARCO cross-encoder from sentence-transformers; its release date has not been verified, so
# results from it carry the "may be contaminated" label. Not listed in the references document as an implementation.
@register(STAGE, 'rerank')
class CrossEncoderRerank:
    ref = 'Cross-encoder reranking, standard technique, model release date unverified'

    def __init__(self, first: str = 'bm25_day', first_params: dict | None = None, candidates: int = 30,
                 model: str = 'cross-encoder/ms-marco-MiniLM-L-12-v2', device: str | None = None,
                 passage: str = 'lead', words: int = 100, batch_size: int = 64, probability: bool = False,
                 cache_dir: str | None = 'cache/rerank_scores', template: str | None = None,
                 blend: str = 'none', blend_k: int = 60, blend_weight: float = 1.0, select_weight: float = 0.0,
                 window_words: int = 300, window_overlap: int = 75,
                 select_model: str = 'sentence-transformers/all-MiniLM-L6-v2', select_batch_size: int = 128):
        if candidates < 1:
            raise ValueError(f'candidates must be at least 1, got {candidates}')
        if blend not in ('none', 'rrf', 'sum'):
            raise ValueError(f'blend must be "none", "rrf" or "sum", got {blend!r}')
        if blend_k <= 0:
            raise ValueError(f'blend_k must be positive, got {blend_k}')
        if template is not None:
            used = {name for _, name, _, _ in Formatter().parse(template) if name}
            if not used <= {'label', 'narrative', 'question'} or 'question' not in used:
                raise ValueError(f'template must use {{question}} and may use only label, narrative and question, got {template!r}')
        if passage not in ('lead', 'best', 'encoder'):
            raise ValueError(f'passage must be "lead", "best" or "encoder", got {passage!r}')
        if window_words < 1 or not 0 <= window_overlap < window_words:
            raise ValueError(f'window_overlap must be at least 0 and below window_words, got {window_overlap} and {window_words}')
        if words < 1:
            raise ValueError(f'words must be at least 1, got {words}')
        first_stages = REGISTRY.get(STAGE, {})
        if first not in first_stages or first == 'rerank':
            known = ', '.join(sorted(name for name in first_stages if name != 'rerank'))
            raise ValueError(f'first must name another Stage 2 implementation (known: {known}), got {first!r}')
        self.first = first_stages[first](**(first_params or {}))
        self.candidates = candidates
        self.model_name = model
        self.passage = passage
        self.words = words
        self.batch_size = batch_size
        self.probability = probability
        self.template = template
        self.blend = blend
        self.blend_k = blend_k
        self.blend_weight = blend_weight
        self.select_weight = select_weight
        self.model = load_scorer(model, device)
        self.is_monot5 = isinstance(self.model, MonoT5)
        self.window_words = window_words
        self.window_overlap = window_overlap
        self.select_batch_size = select_batch_size
        self.selector = None
        if passage == 'encoder':
            from sentence_transformers import SentenceTransformer

            self.selector = SentenceTransformer(select_model, device=device)
        self.cache_dir = Path(cache_dir) / model.replace('/', '__') if cache_dir else None

    def load_cache(self, digest: str) -> dict[str, float]:
        if self.cache_dir is None:
            return {}
        try:
            with (self.cache_dir / f'{digest}.pkl').open('rb') as f:
                return pickle.load(f)
        except (OSError, EOFError, pickle.UnpicklingError):
            return {}

    def save_cache(self, digest: str, cached: dict[str, float]) -> None:
        if self.cache_dir is None:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / f'{digest}.pkl'
        tmp = path.with_suffix(f'.{uuid.uuid4().hex}.tmp')
        with tmp.open('wb') as f:
            pickle.dump(cached, f)
        os.replace(tmp, path)

    def query_of(self, version: QuestionVersion) -> str:
        if self.template is None:
            return version.text
        return self.template.format(label=version.label.replace('-', ' ').replace('_', ' '),
                                    narrative=version.narrative, question=version.original or version.text)

    def blended(self, entries: list[tuple[str, int, str]], raw: dict[str, float], first: dict[str, DocScore],
                similarity: dict[str, float]) -> dict[str, float]:
        if self.blend == 'sum':
            return {doc_id: raw[doc_id] + self.blend_weight * first[doc_id].score + self.select_weight * similarity.get(doc_id, 0.0)
                    for doc_id, _, _ in entries}
        if self.blend == 'rrf':
            first_rank = {doc_id: rank for rank, (doc_id, _, _) in enumerate(entries, start=1)}
            ordered = sorted(raw, key=lambda doc_id: raw[doc_id], reverse=True)
            model_rank = {doc_id: rank for rank, doc_id in enumerate(ordered, start=1)}
            return {doc_id: 1 / (self.blend_k + first_rank[doc_id]) + 1 / (self.blend_k + model_rank[doc_id]) for doc_id in raw}
        if not self.probability:
            return dict(raw)
        if self.is_monot5:
            return {doc_id: math.exp(value) for doc_id, value in raw.items()}
        return {doc_id: 1 / (1 + math.exp(-value)) for doc_id, value in raw.items()}

    def windows_of(self, text: str) -> list[str]:
        words = text.split()
        if len(words) <= self.window_words:
            return [' '.join(words)] if words else []
        stride = self.window_words - self.window_overlap
        out = []
        for start in range(0, len(words), stride):
            out.append(' '.join(words[start:start + self.window_words]))
            if start + self.window_words >= len(words):
                break
        return out

    def select_passages(self, fragments: Fragments, questions: dict[QuestionKey, QuestionVersion],
                        wanted: dict[QuestionKey, list[tuple[str, int, str]]]) -> dict[tuple[QuestionKey, str], tuple[str, float]]:
        docs = sorted({doc_id for entries in wanted.values() for doc_id, _, _ in entries})
        per_doc = {doc_id: self.windows_of(' '.join(fragments.fragments[doc_id][i].text for i in sorted(fragments.fragments[doc_id])))
                   for doc_id in docs}
        flat = [window for doc_id in docs for window in per_doc[doc_id]]
        if not flat:
            return {}
        vectors = self.selector.encode(flat, batch_size=self.select_batch_size, normalize_embeddings=True,
                                       convert_to_numpy=True, show_progress_bar=False)
        spans = {}
        position = 0
        for doc_id in docs:
            spans[doc_id] = (position, position + len(per_doc[doc_id]))
            position += len(per_doc[doc_id])
        texts = sorted({questions[key].text for key in wanted})
        encoded = dict(zip(texts, self.selector.encode(texts, normalize_embeddings=True, convert_to_numpy=True,
                                                       show_progress_bar=False)))
        chosen: dict[tuple[QuestionKey, str], tuple[str, float]] = {}
        for key, entries in wanted.items():
            query = encoded[questions[key].text]
            for doc_id, _, _ in entries:
                start, end = spans[doc_id]
                if end == start:
                    continue
                similarities = vectors[start:end] @ query
                best = int(similarities.argmax())
                chosen[(key, doc_id)] = (' '.join(per_doc[doc_id][best].split()[:self.words]), float(similarities[best]))
        return chosen

    def text_of(self, fragments: Fragments, doc_id: str, best_fragment: int) -> str:
        by_index = fragments.fragments[doc_id]
        if self.passage == 'best':
            return ' '.join(by_index[best_fragment].text.split()[:self.words])
        words: list[str] = []
        for index in sorted(by_index):
            words.extend(by_index[index].text.split())
            if len(words) >= self.words:
                break
        return ' '.join(words[:self.words])

    def run(self, fragments: Fragments, questions: dict[QuestionKey, QuestionVersion]) -> Scores:
        first = self.first.run(fragments, questions)
        scores = Scores(per_question={key: {} for key in questions})
        queries = {key: self.query_of(version) for key, version in questions.items()}

        wanted: dict[QuestionKey, list[tuple[str, int, str]]] = {}
        for key, version in questions.items():
            ranked = sorted(first.per_question[key], key=lambda doc_id: first.per_question[key][doc_id].score, reverse=True)
            wanted[key] = []
            for doc_id in ranked[:self.candidates]:
                best = first.per_question[key][doc_id].best_fragment
                text = '' if self.passage == 'encoder' else self.text_of(fragments, doc_id, best)
                if text or self.passage == 'encoder':
                    wanted[key].append((doc_id, best, text))
        if self.passage == 'encoder':
            chosen = self.select_passages(fragments, questions, wanted)
            wanted = {key: [(doc_id, best, chosen[(key, doc_id)][0]) for doc_id, best, _ in entries if (key, doc_id) in chosen]
                      for key, entries in wanted.items()}
            similarity = {key: {doc_id: chosen[(key, doc_id)][1] for doc_id, _, _ in entries} for key, entries in wanted.items()}
        else:
            similarity = {}
        if not any(wanted.values()):
            return scores

        keys_list = [(doc_id, index) for doc_id, index, _ in fragments]
        texts_list = [fragment.text for _, _, fragment in fragments]
        digest = DenseEncoder.fragments_digest(keys_list, texts_list)
        cached = self.load_cache(digest)

        def pair_key(question: str, text: str) -> str:
            return sha1(f'{question}\x00{text}'.encode()).hexdigest()

        missing: dict[str, tuple[str, str]] = {}
        for key, entries in wanted.items():
            for _, _, text in entries:
                pk = pair_key(queries[key], text)
                if pk not in cached and pk not in missing:
                    missing[pk] = (queries[key], text)
        if missing:
            order = list(missing)
            predicted = self.model.predict([missing[pk] for pk in order], batch_size=self.batch_size, show_progress_bar=False)
            for pk, score in zip(order, predicted):
                cached[pk] = float(score)
            self.save_cache(digest, cached)

        for key, entries in wanted.items():
            raw = {doc_id: cached[pair_key(queries[key], text)] for doc_id, _, text in entries}
            final = self.blended(entries, raw, first.per_question[key], similarity.get(key, {}))
            per_doc = scores.per_question[key]
            for doc_id, best, _ in entries:
                per_doc[doc_id] = DocScore(score=final[doc_id], best_fragment=best)
        return scores
