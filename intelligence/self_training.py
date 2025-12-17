import ast
import hashlib
import queue
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


TASK_EXPLAIN = "<EXPLAIN_PT>"
TASK_COMPLETE = "<COMPLETE>"
TASK_TEST_GEN = "<TEST_GEN>"
TASK_DEBUG_FIX = "<DEBUG_FIX>"
TASK_CODE_GEN = "<CODE_GEN>"
TASK_CHAT = "<CHAT>"


def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode('utf-8', errors='ignore')).hexdigest()


def _try_parse(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except Exception:
        return False


def _extract_code(text: str) -> str:
    if not isinstance(text, str):
        return ''
    t = text.strip()
    if '```' in t:
        parts = t.split('```')
        if len(parts) >= 3:
            code = parts[1].strip()
            if code.lower().startswith('python'):
                code = code[len('python'):].strip()
            return code.strip()
    for marker in ['def ', 'class ', 'async def ']:
        idx = t.find(marker)
        if idx >= 0:
            return t[idx:].strip()
    return t


def _extract_first_function(code: str) -> Tuple[str, List[str]]:
    try:
        tree = ast.parse(code)
    except Exception:
        return '', []
    for n in getattr(tree, 'body', []) or []:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = []
            for a in n.args.args:
                if getattr(a, 'arg', '') != 'self':
                    args.append(a.arg)
            return n.name or '', args
    return '', []


def _split_for_completion(code: str) -> Optional[Tuple[str, str]]:
    if not isinstance(code, str) or len(code.strip()) < 80:
        return None
    lines = code.splitlines()
    if len(lines) < 8:
        return None
    cut_min = max(3, int(len(lines) * 0.55))
    cut_max = max(cut_min + 1, int(len(lines) * 0.80))
    cut = min(cut_max, len(lines) - 2)
    prefix = "\n".join(lines[:cut]).rstrip()
    suffix = "\n".join(lines[cut:]).lstrip()
    if len(prefix) < 50 or len(suffix) < 20:
        return None
    return prefix, suffix


def _make_bug_variant(code: str) -> Optional[str]:
    if not isinstance(code, str) or len(code.strip()) < 60:
        return None
    lines = code.splitlines()
    for i, line in enumerate(lines[:12]):
        s = line.lstrip()
        if s.startswith('def ') and s.rstrip().endswith(':'):
            buggy = list(lines)
            buggy[i] = buggy[i].rstrip()[:-1]
            return "\n".join(buggy)
    if 'return' in code:
        return code.replace('return', 'retun', 1)
    return None


@dataclass
class SelfTrainStats:
    generated: int = 0
    validated: int = 0
    accepted: int = 0
    rejected: int = 0
    accepted_by_task: Dict[str, int] = field(default_factory=dict)
    rejected_by_reason: Dict[str, int] = field(default_factory=dict)
    current_threshold: float = 0.0
    current_step: int = 0
    last_accept_ts: float = 0.0
    last_error: str = ''


class SelfTrainingPipeline:
    """Self-training leve para MODELO ÚNICO.

    - Geração acontece no thread do treino (chame tick_generate), para não competir com o treino.
    - Validação pesada (execução isolada) acontece em threads paralelas.
    - Exemplos aprovados ficam em uma fila; o treino puxa via pull_texts e injeta via stream_provider.
    """

    def __init__(self, corpus_texts: List[str], executor, config: Dict):
        self.config = dict(config or {})
        self.executor = executor

        self._config_lock = threading.Lock()

        texts = [t for t in (corpus_texts or []) if isinstance(t, str) and t.strip()]
        max_corpus = int(self.config.get('selftrain_corpus_max', 2000))
        if max_corpus > 0 and len(texts) > max_corpus:
            random.seed(int(self.config.get('selftrain_seed', 1337)))
            texts = random.sample(texts, max_corpus)
        self._texts = texts

        self._stop = threading.Event()
        self._accepted_q = queue.Queue(maxsize=int(self.config.get('selftrain_queue_max', 128)))
        self._validate_q = queue.Queue(maxsize=int(self.config.get('selftrain_validate_queue_max', 128)))
        self._seen = set()
        self._seen_lock = threading.Lock()

        self.stats = SelfTrainStats()

        self._start_ts = time.time()
        self._start_step = None
        self._pull_counter = 0
        self._last_tick_ts = 0.0

        self._workers = []
        self._start_workers()

    def stop(self):
        self._stop.set()

    def update_config(self, patch: Dict):
        if not isinstance(patch, dict) or not patch:
            return
        with self._config_lock:
            for k, v in patch.items():
                if not isinstance(k, str):
                    continue
                self.config[k] = v

    def get_status(self) -> Dict:
        with self._config_lock:
            cfg = dict(self.config)
        return {
            'enabled': True,
            'stats': {
                'generated': int(self.stats.generated),
                'validated': int(self.stats.validated),
                'accepted': int(self.stats.accepted),
                'rejected': int(self.stats.rejected),
                'accepted_by_task': dict(self.stats.accepted_by_task),
                'rejected_by_reason': dict(self.stats.rejected_by_reason),
                'current_threshold': float(self.stats.current_threshold),
                'current_step': int(self.stats.current_step),
                'last_accept_ts': float(self.stats.last_accept_ts),
                'last_error': str(self.stats.last_error or ''),
            },
            'queues': {
                'accepted': int(getattr(self._accepted_q, 'qsize', lambda: 0)()),
                'validate': int(getattr(self._validate_q, 'qsize', lambda: 0)()),
            },
            'config': {
                'delay_steps': int(cfg.get('selftrain_delay_steps', 0) or 0),
                'every_n_steps': int(cfg.get('selftrain_every_n_steps', 0) or 0),
                'confidence_start': float(cfg.get('selftrain_confidence_start', cfg.get('selftrain_confidence_threshold', 0.85)) or 0.85),
                'confidence_min': float(cfg.get('selftrain_confidence_min', 0.75) or 0.75),
                'confidence_warmup_steps': int(cfg.get('selftrain_confidence_warmup_steps', 400) or 400),
                'validate_workers': int(cfg.get('selftrain_validate_workers', 1) or 1),
            }
        }

    def pull_texts(self, max_n: int = 4) -> List[str]:
        out = []
        for _ in range(max(1, int(max_n))):
            try:
                out.append(self._accepted_q.get_nowait())
            except Exception:
                break
        return out

    def submit_texts(self, texts: List[str], task: str = TASK_CHAT):
        if not isinstance(texts, (list, tuple)) or not texts:
            return
        for t in texts:
            if self._stop.is_set():
                break
            if not isinstance(t, str) or not t.strip():
                continue
            example = t.strip()
            key = _sha1(example[:2000])
            with self._seen_lock:
                if key in self._seen:
                    self._reject(task, 'duplicate')
                    continue
                self._seen.add(key)
            try:
                self._accepted_q.put(example, timeout=0.01)
                self.stats.accepted += 1
                self.stats.accepted_by_task[task] = int(self.stats.accepted_by_task.get(task, 0)) + 1
                self.stats.last_accept_ts = float(time.time())
            except Exception:
                self._reject(task, 'accepted_queue_full')
                continue

    def tick_generate(self, model, tokenizer, n: int = 1, step: Optional[int] = None):
        if not self._texts:
            return

        if step is None:
            try:
                step = int(self.stats.current_step)
            except Exception:
                step = 0

        if self._start_step is None:
            self._start_step = int(step)

        self.stats.current_step = int(step)
        self._pull_counter += 1

        with self._config_lock:
            delay_steps = int(self.config.get('selftrain_delay_steps', 0) or 0)
            every_n_steps = int(self.config.get('selftrain_every_n_steps', 0) or 0)

        if delay_steps > 0 and int(step) < int(self._start_step + delay_steps):
            return

        if every_n_steps > 0 and (int(step) % int(every_n_steps) != 0):
            return

        n = max(1, int(n))
        for _ in range(n):
            if self._stop.is_set():
                break
            self._generate_one(model, tokenizer)

    def _start_workers(self):
        workers = int(self.config.get('selftrain_validate_workers', 1))
        workers = max(1, min(workers, 2))

        for _ in range(workers):
            t = threading.Thread(target=self._validator_loop)
            t.daemon = True
            t.start()
            self._workers.append(t)

    def _validator_loop(self):
        while not self._stop.is_set():
            try:
                item = self._validate_q.get(timeout=0.25)
            except Exception:
                continue

            kind = item.get('kind')
            prompt = item.get('prompt')
            payload = item.get('payload')
            stats = item.get('stats') or {}
            task = item.get('task')

            ok = False
            try:
                if kind == 'tests':
                    ok = self._validate_tests(payload.get('base_code', ''), payload.get('tests', ''), stats)
                elif kind == 'code_gen':
                    ok = self._validate_code_gen(payload.get('code', ''), stats)
                else:
                    ok = True
            except Exception:
                try:
                    self.stats.last_error = f"validator_exception:{str(kind)}"
                except Exception:
                    pass
                ok = False

            if not ok:
                self._reject(str(kind or 'unknown'), 'validator_failed')
                continue

            try:
                self._accepted_q.put(prompt, timeout=0.01)
                self.stats.accepted += 1
                if isinstance(task, str) and task:
                    self.stats.accepted_by_task[task] = int(self.stats.accepted_by_task.get(task, 0)) + 1
                self.stats.last_accept_ts = float(time.time())
            except Exception:
                pass

    def _generate_text(self, model, tokenizer, prompt: str, max_new_tokens: int) -> Tuple[str, Dict]:
        self.stats.generated += 1
        try:
            prompt_ids = tokenizer.encode(prompt)
            out = model.generate(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                temperature=float(self.config.get('selftrain_temperature', 0.7)),
                top_k=int(self.config.get('selftrain_top_k', 40)),
                return_stats=True
            )
            if isinstance(out, tuple) and len(out) == 2:
                ids, stats = out
            else:
                ids, stats = out, {'avg_max_prob': 0.0, 'avg_entropy': 0.0}
            gen_ids = ids[len(prompt_ids):]
            gen_text = tokenizer.decode(gen_ids)
            self.stats.validated += 1
            return gen_text, stats
        except Exception:
            return '', {'avg_max_prob': 0.0, 'avg_entropy': 0.0}

    def _generate_one(self, model, tokenizer):
        code = random.choice(self._texts)

        tasks = self.config.get('selftrain_tasks')
        if not isinstance(tasks, (list, tuple)) or not tasks:
            tasks = [TASK_COMPLETE, TASK_TEST_GEN, TASK_DEBUG_FIX, TASK_EXPLAIN, TASK_CODE_GEN]

        task = random.choice(list(tasks))
        example = None

        if task == TASK_COMPLETE:
            split = _split_for_completion(code)
            if not split:
                return
            prefix, gold = split
            prompt = f"{TASK_COMPLETE}\n{prefix}\n\n<ANSWER>\n"
            gen, stats = self._generate_text(model, tokenizer, prompt, max_new_tokens=int(self.config.get('selftrain_max_new_tokens', 220)))
            gen = _extract_code(gen)
            example = prompt + gen
            ok = self._validate_completion(gen, gold, stats)
            if not ok:
                self._reject(task, 'completion_invalid')
                return

        elif task == TASK_DEBUG_FIX:
            buggy = _make_bug_variant(code)
            if not buggy:
                return
            prompt = f"{TASK_DEBUG_FIX}\n{buggy}\n\n<ANSWER>\n"
            gen, stats = self._generate_text(model, tokenizer, prompt, max_new_tokens=int(self.config.get('selftrain_max_new_tokens', 260)))
            gen = _extract_code(gen)
            example = prompt + gen
            ok = self._validate_debug_fix(gen, code, stats)
            if not ok:
                self._reject(task, 'debug_fix_invalid')
                return

        elif task == TASK_TEST_GEN:
            fname, _args = _extract_first_function(code)
            if not fname:
                return
            prompt = f"{TASK_TEST_GEN}\n{code}\n\n<ANSWER>\n"
            gen, stats = self._generate_text(model, tokenizer, prompt, max_new_tokens=int(self.config.get('selftrain_max_new_tokens', 260)))
            example = prompt + gen

            if not gen or not self._confidence_ok(stats) or 'assert' not in gen:
                self._reject(task, 'tests_low_confidence')
                return

            try:
                self._validate_q.put({
                    'kind': 'tests',
                    'task': task,
                    'prompt': example,
                    'payload': {'base_code': code, 'tests': gen},
                    'stats': stats
                }, timeout=0.01)
            except Exception:
                self._reject(task, 'tests_queue_full')
                pass
            return

        elif task == TASK_EXPLAIN:
            prompt = f"{TASK_EXPLAIN}\n{code}\n\n<ANSWER>\n"
            gen, stats = self._generate_text(model, tokenizer, prompt, max_new_tokens=int(self.config.get('selftrain_max_new_tokens', 180)))
            example = prompt + gen
            ok = self._validate_explain(code, gen, stats)
            if not ok:
                self._reject(task, 'explain_invalid')
                return

        elif task == TASK_CODE_GEN:
            fname, args = _extract_first_function(code)
            if not fname:
                return
            doc = f"Escreva uma função Python chamada {fname} com parâmetros {', '.join(args) if args else 'adequados'} e retorne a implementação completa."
            prompt = f"{TASK_CODE_GEN}\n{doc}\n\n<ANSWER>\n"
            gen, stats = self._generate_text(model, tokenizer, prompt, max_new_tokens=int(self.config.get('selftrain_max_new_tokens', 260)))
            code_out = _extract_code(gen)
            example = prompt + code_out

            if not self._confidence_ok(stats):
                self._reject(task, 'code_gen_low_confidence')
                return
            if not _try_parse(code_out):
                self._reject(task, 'code_gen_syntax')
                return
            try:
                self._validate_q.put({
                    'kind': 'code_gen',
                    'task': task,
                    'prompt': example,
                    'payload': {'code': code_out},
                    'stats': stats
                }, timeout=0.01)
            except Exception:
                self._reject(task, 'code_gen_queue_full')
            return

        if not example:
            return

        key = _sha1(example[:2000])
        with self._seen_lock:
            if key in self._seen:
                self._reject(task, 'duplicate')
                return
            self._seen.add(key)

        try:
            self._accepted_q.put(example, timeout=0.01)
            self.stats.accepted += 1
            self.stats.accepted_by_task[task] = int(self.stats.accepted_by_task.get(task, 0)) + 1
            self.stats.last_accept_ts = float(time.time())
        except Exception:
            self._reject(task, 'accepted_queue_full')
            return

    def _confidence_ok(self, stats: Dict) -> bool:
        with self._config_lock:
            start = float(self.config.get('selftrain_confidence_start', self.config.get('selftrain_confidence_threshold', 0.85)) or 0.85)
            end = float(self.config.get('selftrain_confidence_min', 0.75) or 0.75)
            warm = int(self.config.get('selftrain_confidence_warmup_steps', 400) or 400)

        step = int(self.stats.current_step or 0)
        if warm <= 0:
            thr = start
        else:
            t = min(1.0, max(0.0, float(step) / float(warm)))
            thr = start + (end - start) * t

        self.stats.current_threshold = float(thr)
        try:
            return float(stats.get('avg_max_prob', 0.0)) >= thr
        except Exception:
            return False

    def _reject(self, task: str, reason: str):
        self.stats.rejected += 1
        if reason:
            self.stats.rejected_by_reason[reason] = int(self.stats.rejected_by_reason.get(reason, 0)) + 1

    def _validate_code_gen(self, code: str, stats: Dict) -> bool:
        if not code or len(str(code).strip()) < 30:
            return False
        if not self._confidence_ok(stats):
            return False
        code = _extract_code(str(code))
        if not _try_parse(code):
            return False
        if self.executor is None:
            return False

        fname, args = _extract_first_function(code)
        if not fname:
            return False

        call_args = []
        for _i in range(min(2, max(0, len(args)))):
            call_args.append('1')
        if not call_args:
            call = f"{fname}()"
        else:
            call = f"{fname}({', '.join(call_args)})"

        tests = "\n".join([
            f"r = {call}",
            "assert r is not None",
        ]) + "\n"

        try:
            timeout = float(self.config.get('selftrain_code_timeout', self.config.get('selftrain_test_timeout', 1.5)) or 1.5)
        except Exception:
            timeout = 1.5
        try:
            r = self.executor.execute_isolated(code, tests=tests, timeout=timeout)
            return bool(r.success)
        except Exception:
            return False

    def _validate_completion(self, gen: str, gold: str, stats: Dict) -> bool:
        if not gen or len(gen.strip()) < 10:
            return False
        if not self._confidence_ok(stats):
            return False
        g = gen.strip()
        if len(g) > int(self.config.get('selftrain_completion_max_chars', 2000)):
            return False
        if gold.strip()[:40] and gold.strip()[:40] not in g:
            return False
        return True

    def _validate_debug_fix(self, gen: str, gold: str, stats: Dict) -> bool:
        if not gen or len(gen.strip()) < 20:
            return False
        if not self._confidence_ok(stats):
            return False
        if _sha1(gen.strip()) == _sha1(gold.strip()):
            return True
        if not _try_parse(gen):
            return False
        return True

    def _validate_code_only(self, gen: str, stats: Dict) -> bool:
        if not gen or len(gen.strip()) < 30:
            return False
        if not self._confidence_ok(stats):
            return False
        return _try_parse(gen)

    def _validate_tests(self, base_code: str, tests: str, stats: Dict) -> bool:
        if not tests or len(tests.strip()) < 20:
            return False
        if not self._confidence_ok(stats):
            return False
        if self.executor is None:
            return False
        if 'assert' not in tests:
            return False
        try:
            r = self.executor.execute_isolated(base_code, tests=tests, timeout=float(self.config.get('selftrain_test_timeout', 1.5)))
            return bool(r.success)
        except Exception:
            return False

    def _validate_explain(self, code: str, explain: str, stats: Dict) -> bool:
        if not explain or len(explain.strip()) < 40:
            return False
        if not self._confidence_ok(stats):
            return False
        if len(explain) > int(self.config.get('selftrain_explain_max_chars', 1200)):
            return False
        fname, _ = _extract_first_function(code)
        if fname and fname.lower() not in explain.lower():
            return False
        return True
