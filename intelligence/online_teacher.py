import ast
import threading
import time
import queue
from dataclasses import dataclass
from typing import List, Optional, Tuple


TASK_COMPLETE = "<COMPLETE>"
TASK_DEBUG_FIX = "<DEBUG_FIX>"
TASK_TEST_GEN = "<TEST_GEN>"


def _safe_parse(code: str) -> Optional[ast.AST]:
    try:
        return ast.parse(code)
    except Exception:
        return None


def _first_func_signature(code: str) -> Tuple[str, List[str]]:
    tree = _safe_parse(code)
    if not tree:
        return '', []
    for n in getattr(tree, 'body', []) or []:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = []
            for a in n.args.args:
                if a.arg != 'self':
                    args.append(a.arg)
            return n.name or '', args
    return '', []


def make_complete_example(code: str) -> Optional[str]:
    if not isinstance(code, str) or len(code.strip()) < 60:
        return None
    lines = code.splitlines()
    if len(lines) < 6:
        return None

    cut_min = max(2, int(len(lines) * 0.55))
    cut_max = max(cut_min + 1, int(len(lines) * 0.80))
    cut = min(max(cut_min, cut_max), len(lines) - 2)

    prefix = "\n".join(lines[:cut]).rstrip()
    suffix = "\n".join(lines[cut:]).lstrip()
    if len(prefix) < 40 or len(suffix) < 20:
        return None

    return f"{TASK_COMPLETE}\n{prefix}\n\n<ANSWER>\n{suffix}\n"


def make_debug_fix_example(code: str) -> Optional[str]:
    if not isinstance(code, str) or len(code.strip()) < 60:
        return None
    tree = _safe_parse(code)
    if not tree:
        return None

    buggy = None
    lines = code.splitlines()
    for i, line in enumerate(lines[:10]):
        s = line.lstrip()
        if s.startswith('def ') and s.rstrip().endswith(':'):
            buggy_lines = list(lines)
            buggy_lines[i] = buggy_lines[i].rstrip()[:-1]
            buggy = "\n".join(buggy_lines)
            break

    if buggy is None:
        buggy = code.replace('return', 'retun', 1) if 'return' in code else None

    if buggy is None or buggy == code:
        return None

    return f"{TASK_DEBUG_FIX}\n{buggy}\n\n<ANSWER>\n{code}\n"


def make_test_gen_example(code: str) -> Optional[Tuple[str, str]]:
    if not isinstance(code, str) or len(code.strip()) < 60:
        return None
    name, args = _first_func_signature(code)
    if not name:
        return None

    test_lines = [
        f"def test_{name}_exists():",
        f"    assert callable({name})",
    ]

    if 1 <= len(args) <= 2:
        call_args = '1' if len(args) == 1 else '1, 2'
        test_lines.extend([
            f"def test_{name}_runs():",
            f"    _ = {name}({call_args})",
        ])

    tests = "\n".join(test_lines) + "\n"

    prompt = f"{TASK_TEST_GEN}\n{code}\n\n<ANSWER>\n{tests}\n"
    return prompt, tests


@dataclass
class TeacherStats:
    received_texts: int = 0
    generated_examples: int = 0
    verified_examples: int = 0
    trained_steps: int = 0


class OnlineTeacher:
    def __init__(self, teacher_trainer, executor, config: dict):
        self.teacher = teacher_trainer
        self.executor = executor
        self.config = config or {}

        self._texts_q = queue.Queue(maxsize=int(self.config.get('teacher_text_queue_max', 256)))
        self._examples_q = queue.Queue(maxsize=int(self.config.get('teacher_examples_queue_max', 512)))
        self._stop = threading.Event()

        self.stats = TeacherStats()

        self._threads = []

    def start(self):
        gen_workers = max(1, int(self.config.get('teacher_gen_workers', 1)))
        gen_workers = min(gen_workers, 2)

        for _ in range(gen_workers):
            t = threading.Thread(target=self._generator_loop)
            t.daemon = True
            t.start()
            self._threads.append(t)

        t = threading.Thread(target=self._train_loop)
        t.daemon = True
        t.start()
        self._threads.append(t)

    def stop(self):
        self._stop.set()

    def submit_texts(self, texts: List[str]):
        for t in texts or []:
            if not isinstance(t, str) or not t.strip():
                continue
            try:
                self._texts_q.put(t, timeout=0.01)
                self.stats.received_texts += 1
            except Exception:
                break

    def _generator_loop(self):
        while not self._stop.is_set():
            try:
                code = self._texts_q.get(timeout=0.25)
            except Exception:
                continue

            examples = []
            ex1 = make_complete_example(code)
            if ex1:
                examples.append(('text', ex1, None))

            ex2 = make_debug_fix_example(code)
            if ex2:
                examples.append(('text', ex2, None))

            tg = make_test_gen_example(code)
            if tg:
                prompt, tests = tg
                examples.append(('tests', prompt, tests))

            for kind, prompt, tests in examples:
                try:
                    self._examples_q.put((kind, code, prompt, tests), timeout=0.01)
                    self.stats.generated_examples += 1
                except Exception:
                    break

    def _train_loop(self):
        min_batch = max(4, int(self.config.get('teacher_min_batch', 16)))
        tick_s = float(self.config.get('teacher_tick_seconds', 2.0))
        steps = max(1, int(self.config.get('teacher_steps_per_tick', 4)))
        batch_size = max(1, int(self.config.get('teacher_batch_size', 1)))

        while not self._stop.is_set():
            items = []
            while len(items) < min_batch:
                try:
                    items.append(self._examples_q.get_nowait())
                except Exception:
                    break

            if not items:
                self._stop.wait(tick_s)
                continue

            verified_texts = []
            for kind, base_code, prompt, tests in items:
                if kind == 'tests' and self.executor is not None:
                    try:
                        r = self.executor.execute_isolated(base_code, tests=tests or '', timeout=float(self.config.get('teacher_verify_timeout', 1.5)))
                        if not r.success:
                            continue
                    except Exception:
                        continue
                verified_texts.append(prompt)

            if not verified_texts:
                self._stop.wait(tick_s)
                continue

            try:
                self.teacher.add_texts(verified_texts, max_sequences=int(self.config.get('teacher_max_sequences', 8000)))
                self.stats.verified_examples += len(verified_texts)
            except Exception:
                self._stop.wait(tick_s)
                continue

            try:
                self.teacher.train(
                    num_steps=steps,
                    batch_size=batch_size,
                    gradient_accumulation=1,
                    log_interval=max(1, steps),
                    save_dir=str(self.config.get('teacher_save_dir', 'models')),
                    callback=None,
                    stream_provider=None,
                    save_final=False,
                    save_history=False,
                    save_best=False
                )
                self.stats.trained_steps += int(steps)
            except Exception:
                pass

            self._stop.wait(tick_s)
