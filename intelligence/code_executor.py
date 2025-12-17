"""
intelligence/code_executor.py - EXECUTOR DE CÓDIGO (SANDBOX)
Sistema seguro para executar e testar código gerado pela IA
"""

import sys
import io
import ast
import traceback
import threading
import time
import os
import tempfile
import subprocess
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from contextlib import redirect_stdout, redirect_stderr

@dataclass
class ExecutionResult:
    """Resultado da execução de código"""
    success: bool
    output: str
    error: str
    return_value: Any
    execution_time: float
    tests_passed: int
    tests_total: int
    memory_used: int

class CodeExecutor:
    """
    Executor seguro de código Python
    
    Features:
    - Sandbox com timeout
    - Captura de output
    - Execução de testes
    - Métricas de performance
    - Proteção contra código malicioso
    """
    
    def __init__(self, timeout: float = 5.0, max_memory_mb: int = 100):
        self.timeout = timeout
        self.max_memory_mb = max_memory_mb
        
        # Funções/módulos bloqueados por segurança
        self.blocked_imports = {
            'os', 'subprocess', 'shutil', 'sys', 'importlib',
            'ctypes', 'multiprocessing', 'socket', 'requests',
            'urllib', 'http', 'ftplib', 'smtplib', 'telnetlib'
        }
        
        self.blocked_builtins = {
            'exec', 'eval', 'compile', 'open', 'input',
            '__import__', 'globals', 'locals', 'vars'
        }
        
        print("✓ Code Executor inicializado")
    
    def execute(self, code: str, test_cases: List[Dict] = None) -> ExecutionResult:
        """
        Executa código de forma segura
        
        Args:
            code: Código Python para executar
            test_cases: Lista de casos de teste [{'input': ..., 'expected': ...}]
        
        Returns:
            ExecutionResult com detalhes da execução
        """
        start_time = time.time()
        
        # Valida código primeiro
        validation = self._validate_code(code)
        if not validation['safe']:
            return ExecutionResult(
                success=False,
                output='',
                error=f"Código bloqueado: {validation['reason']}",
                return_value=None,
                execution_time=0,
                tests_passed=0,
                tests_total=len(test_cases) if test_cases else 0,
                memory_used=0
            )
        
        # Prepara ambiente seguro
        safe_globals = self._create_safe_globals()
        
        # Captura output
        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()
        
        result = {
            'success': False,
            'output': '',
            'error': '',
            'return_value': None,
            'tests_passed': 0,
            'tests_total': 0
        }
        
        # Executa com timeout
        def run_code():
            nonlocal result
            try:
                with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
                    exec(code, safe_globals)
                result['success'] = True
                result['output'] = stdout_capture.getvalue()
            except Exception as e:
                result['error'] = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
        
        thread = threading.Thread(target=run_code)
        thread.start()
        thread.join(timeout=self.timeout)
        
        if thread.is_alive():
            result['error'] = f"Timeout: execução excedeu {self.timeout}s"
            result['success'] = False
        
        # Executa testes se fornecidos
        if test_cases and result['success']:
            test_results = self._run_tests(code, test_cases, safe_globals)
            result['tests_passed'] = test_results['passed']
            result['tests_total'] = test_results['total']
            result['output'] += f"\n\nTestes: {test_results['passed']}/{test_results['total']} passaram"
            
            if test_results['failures']:
                result['output'] += f"\n\nFalhas:\n" + '\n'.join(test_results['failures'])
        
        execution_time = time.time() - start_time
        
        return ExecutionResult(
            success=result['success'],
            output=result['output'],
            error=result['error'],
            return_value=result.get('return_value'),
            execution_time=execution_time,
            tests_passed=result['tests_passed'],
            tests_total=result['tests_total'],
            memory_used=0  # Simplificado
        )

    def execute_isolated(self, code: str, tests: str = '', timeout: Optional[float] = None) -> ExecutionResult:
        start_time = time.time()
        timeout_s = float(timeout) if timeout is not None else float(self.timeout)
        full_code = (code or '') + ("\n\n" + tests if tests else '')

        validation = self._validate_code(full_code)
        if not validation['safe']:
            return ExecutionResult(
                success=False,
                output='',
                error=f"Código bloqueado: {validation['reason']}",
                return_value=None,
                execution_time=0,
                tests_passed=0,
                tests_total=0,
                memory_used=0
            )

        runner = self._build_isolated_script(code or '', tests or '')

        stdout = ''
        stderr = ''
        success = False
        err_msg = ''

        with tempfile.TemporaryDirectory(prefix='nexusai_sandbox_') as td:
            script_path = os.path.join(td, 'run.py')
            try:
                with open(script_path, 'w', encoding='utf-8') as f:
                    f.write(runner)
            except Exception as e:
                return ExecutionResult(
                    success=False,
                    output='',
                    error=str(e),
                    return_value=None,
                    execution_time=0,
                    tests_passed=0,
                    tests_total=0,
                    memory_used=0
                )

            env = os.environ.copy()
            env.pop('PYTHONPATH', None)
            env.pop('PYTHONHOME', None)
            env['PYTHONIOENCODING'] = 'utf-8'

            try:
                proc = subprocess.run(
                    [sys.executable, '-I', '-S', script_path],
                    cwd=td,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s
                )
                stdout = proc.stdout or ''
                stderr = proc.stderr or ''
                success = (proc.returncode == 0)
                if not success:
                    err_msg = (stderr.strip() or stdout.strip() or f"ExitCode={proc.returncode}")
            except subprocess.TimeoutExpired:
                success = False
                err_msg = f"Timeout: execução excedeu {timeout_s}s"
            except Exception as e:
                success = False
                err_msg = str(e)

        execution_time = time.time() - start_time

        return ExecutionResult(
            success=success,
            output=stdout,
            error=err_msg,
            return_value=None,
            execution_time=execution_time,
            tests_passed=0,
            tests_total=0,
            memory_used=0
        )

    def _build_isolated_script(self, code: str, tests: str) -> str:
        blocked_imports = sorted(list(self.blocked_imports))
        blocked_builtins = sorted(list(self.blocked_builtins | {'open'}))

        prelude = "\n".join([
            "import builtins",
            f"_BLOCKED_IMPORTS = {blocked_imports!r}",
            f"_BLOCKED_BUILTINS = {blocked_builtins!r}",
            "_real_import = builtins.__import__",
            "def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):",
            "    root = (name or '').split('.')[0]",
            "    if root in _BLOCKED_IMPORTS:",
            "        raise ImportError(f'Import bloqueado: {root}')",
            "    return _real_import(name, globals, locals, fromlist, level)",
            "builtins.__import__ = _safe_import",
            "def _blocked(*a, **k):",
            "    raise PermissionError('Operação bloqueada')",
            "for _n in _BLOCKED_BUILTINS:",
            "    try:",
            "        setattr(builtins, _n, _blocked)",
            "    except Exception:",
            "        pass",
        ])

        body = (code or '').rstrip() + "\n\n" + (tests or '').strip() + "\n"
        return prelude + "\n\n" + body
    
    def _validate_code(self, code: str) -> Dict:
        """Valida se código é seguro para executar"""
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return {'safe': False, 'reason': f'Erro de sintaxe: {e}'}
        
        for node in ast.walk(tree):
            # Verifica imports bloqueados
            if isinstance(node, ast.Import):
                for alias in node.names:
                    module = alias.name.split('.')[0]
                    if module in self.blocked_imports:
                        return {'safe': False, 'reason': f'Import bloqueado: {module}'}
            
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    module = node.module.split('.')[0]
                    if module in self.blocked_imports:
                        return {'safe': False, 'reason': f'Import bloqueado: {module}'}
            
            # Verifica chamadas bloqueadas
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    if node.func.id in self.blocked_builtins:
                        return {'safe': False, 'reason': f'Função bloqueada: {node.func.id}'}
            
            # Verifica acesso a atributos perigosos
            elif isinstance(node, ast.Attribute):
                if node.attr in ['__class__', '__bases__', '__subclasses__', '__mro__']:
                    return {'safe': False, 'reason': f'Acesso bloqueado: {node.attr}'}

            elif isinstance(node, ast.Name):
                if node.id in ['__import__']:
                    return {'safe': False, 'reason': f'Nome bloqueado: {node.id}'}
        
        return {'safe': True, 'reason': None}
    
    def _create_safe_globals(self) -> Dict:
        """Cria ambiente global seguro"""
        safe_builtins = {}
        
        # Permite apenas builtins seguros
        allowed = [
            'abs', 'all', 'any', 'bin', 'bool', 'chr', 'dict', 'dir',
            'divmod', 'enumerate', 'filter', 'float', 'format', 'frozenset',
            'hash', 'hex', 'int', 'isinstance', 'issubclass', 'iter',
            'len', 'list', 'map', 'max', 'min', 'next', 'oct', 'ord',
            'pow', 'print', 'range', 'repr', 'reversed', 'round', 'set',
            'slice', 'sorted', 'str', 'sum', 'tuple', 'type', 'zip',
            'True', 'False', 'None'
        ]
        
        import builtins
        for name in allowed:
            if hasattr(builtins, name):
                safe_builtins[name] = getattr(builtins, name)
        
        # Adiciona módulos seguros
        import math
        import random
        import json
        import re
        import collections
        import itertools
        import functools
        
        return {
            '__builtins__': safe_builtins,
            'math': math,
            'random': random,
            'json': json,
            're': re,
            'collections': collections,
            'itertools': itertools,
            'functools': functools
        }
    
    def _run_tests(self, code: str, test_cases: List[Dict], safe_globals: Dict) -> Dict:
        """Executa casos de teste"""
        passed = 0
        total = len(test_cases)
        failures = []
        
        # Executa código para definir funções
        try:
            exec(code, safe_globals)
        except:
            return {'passed': 0, 'total': total, 'failures': ['Erro ao executar código']}
        
        for i, test in enumerate(test_cases):
            try:
                test_code = test.get('test_code', '')
                expected = test.get('expected')
                
                # Executa teste
                result = eval(test_code, safe_globals)
                
                if expected is not None:
                    if result == expected:
                        passed += 1
                    else:
                        failures.append(f"Teste {i+1}: esperado {expected}, obteve {result}")
                else:
                    # Se não tem expected, só verifica se não deu erro
                    passed += 1
                    
            except AssertionError as e:
                failures.append(f"Teste {i+1}: Assertion falhou - {e}")
            except Exception as e:
                failures.append(f"Teste {i+1}: {type(e).__name__}: {e}")
        
        return {'passed': passed, 'total': total, 'failures': failures}
    
    def evaluate_solution(self, code: str, problem: Dict) -> Dict:
        """
        Avalia uma solução completa
        
        Args:
            code: Código da solução
            problem: Definição do problema com test_cases
        
        Returns:
            Avaliação detalhada
        """
        # Executa código
        result = self.execute(code, problem.get('test_cases', []))
        
        # Calcula score
        if result.tests_total > 0:
            test_score = result.tests_passed / result.tests_total
        else:
            test_score = 1.0 if result.success else 0.0
        
        # Penaliza por tempo de execução
        time_penalty = min(result.execution_time / self.timeout, 1.0) * 0.1
        
        # Score final
        final_score = max(0, test_score - time_penalty)
        
        return {
            'success': result.success,
            'score': final_score,
            'tests_passed': result.tests_passed,
            'tests_total': result.tests_total,
            'execution_time': result.execution_time,
            'output': result.output,
            'error': result.error,
            'feedback': self._generate_feedback(result, final_score)
        }
    
    def _generate_feedback(self, result: ExecutionResult, score: float) -> str:
        """Gera feedback sobre a execução"""
        if score >= 0.9:
            return "Excelente! Todos os testes passaram."
        elif score >= 0.7:
            return f"Bom! {result.tests_passed}/{result.tests_total} testes passaram."
        elif score >= 0.5:
            return f"Parcial. {result.tests_passed}/{result.tests_total} testes passaram. Revise a lógica."
        elif result.error:
            return f"Erro na execução: {result.error[:100]}"
        else:
            return "A solução não passou nos testes. Tente novamente."


class ProblemGenerator:
    """Gera problemas de programação para treino/teste"""
    
    def __init__(self):
        self.problems = self._load_problems()
    
    def _load_problems(self) -> List[Dict]:
        """Carrega banco de problemas"""
        return [
            # BÁSICO
            {
                'id': 'hello_world',
                'name': 'Hello World',
                'difficulty': 'basic',
                'category': 'sintaxe',
                'description': 'Crie uma função hello_world() que retorna a string "Hello, World!"',
                'template': 'def hello_world():\n    # Seu código aqui\n    pass',
                'test_cases': [
                    {'test_code': 'hello_world()', 'expected': 'Hello, World!'}
                ]
            },
            {
                'id': 'soma',
                'name': 'Soma de Dois Números',
                'difficulty': 'basic',
                'category': 'math',
                'description': 'Crie uma função soma(a, b) que retorna a soma de dois números',
                'template': 'def soma(a, b):\n    # Seu código aqui\n    pass',
                'test_cases': [
                    {'test_code': 'soma(2, 3)', 'expected': 5},
                    {'test_code': 'soma(-1, 1)', 'expected': 0},
                    {'test_code': 'soma(0, 0)', 'expected': 0}
                ]
            },
            {
                'id': 'par_impar',
                'name': 'Par ou Ímpar',
                'difficulty': 'basic',
                'category': 'condicionais',
                'description': 'Crie uma função is_par(n) que retorna True se n é par, False caso contrário',
                'template': 'def is_par(n):\n    # Seu código aqui\n    pass',
                'test_cases': [
                    {'test_code': 'is_par(2)', 'expected': True},
                    {'test_code': 'is_par(3)', 'expected': False},
                    {'test_code': 'is_par(0)', 'expected': True}
                ]
            },
            # INTERMEDIÁRIO
            {
                'id': 'fibonacci',
                'name': 'Fibonacci',
                'difficulty': 'intermediate',
                'category': 'algorithm',
                'description': 'Crie uma função fibonacci(n) que retorna o n-ésimo número de Fibonacci',
                'template': 'def fibonacci(n):\n    # Seu código aqui\n    pass',
                'test_cases': [
                    {'test_code': 'fibonacci(0)', 'expected': 0},
                    {'test_code': 'fibonacci(1)', 'expected': 1},
                    {'test_code': 'fibonacci(10)', 'expected': 55}
                ]
            },
            {
                'id': 'palindromo',
                'name': 'Palíndromo',
                'difficulty': 'intermediate',
                'category': 'string',
                'description': 'Crie uma função is_palindrome(s) que verifica se uma string é palíndromo',
                'template': 'def is_palindrome(s):\n    # Seu código aqui\n    pass',
                'test_cases': [
                    {'test_code': 'is_palindrome("radar")', 'expected': True},
                    {'test_code': 'is_palindrome("hello")', 'expected': False},
                    {'test_code': 'is_palindrome("a")', 'expected': True}
                ]
            },
            {
                'id': 'fatorial',
                'name': 'Fatorial',
                'difficulty': 'intermediate',
                'category': 'math',
                'description': 'Crie uma função fatorial(n) que calcula o fatorial de n',
                'template': 'def fatorial(n):\n    # Seu código aqui\n    pass',
                'test_cases': [
                    {'test_code': 'fatorial(0)', 'expected': 1},
                    {'test_code': 'fatorial(5)', 'expected': 120},
                    {'test_code': 'fatorial(10)', 'expected': 3628800}
                ]
            },
            # AVANÇADO
            {
                'id': 'bubble_sort',
                'name': 'Bubble Sort',
                'difficulty': 'advanced',
                'category': 'algorithm',
                'description': 'Implemente o algoritmo bubble sort',
                'template': 'def bubble_sort(arr):\n    # Seu código aqui\n    pass',
                'test_cases': [
                    {'test_code': 'bubble_sort([3, 1, 4, 1, 5])', 'expected': [1, 1, 3, 4, 5]},
                    {'test_code': 'bubble_sort([5, 4, 3, 2, 1])', 'expected': [1, 2, 3, 4, 5]},
                    {'test_code': 'bubble_sort([])', 'expected': []}
                ]
            },
            {
                'id': 'binary_search',
                'name': 'Binary Search',
                'difficulty': 'advanced',
                'category': 'algorithm',
                'description': 'Implemente busca binária que retorna o índice do elemento ou -1',
                'template': 'def binary_search(arr, target):\n    # Seu código aqui\n    pass',
                'test_cases': [
                    {'test_code': 'binary_search([1, 2, 3, 4, 5], 3)', 'expected': 2},
                    {'test_code': 'binary_search([1, 2, 3, 4, 5], 6)', 'expected': -1},
                    {'test_code': 'binary_search([], 1)', 'expected': -1}
                ]
            },
            {
                'id': 'two_sum',
                'name': 'Two Sum',
                'difficulty': 'advanced',
                'category': 'algorithm',
                'description': 'Encontre dois índices cujos valores somam ao target',
                'template': 'def two_sum(nums, target):\n    # Seu código aqui\n    pass',
                'test_cases': [
                    {'test_code': 'sorted(two_sum([2, 7, 11, 15], 9))', 'expected': [0, 1]},
                    {'test_code': 'sorted(two_sum([3, 2, 4], 6))', 'expected': [1, 2]}
                ]
            }
        ]
    
    def get_problem(self, problem_id: str) -> Optional[Dict]:
        """Retorna problema por ID"""
        for p in self.problems:
            if p['id'] == problem_id:
                return p
        return None
    
    def get_problems_by_difficulty(self, difficulty: str) -> List[Dict]:
        """Retorna problemas por dificuldade"""
        return [p for p in self.problems if p['difficulty'] == difficulty]
    
    def get_random_problem(self, difficulty: str = None) -> Dict:
        """Retorna problema aleatório"""
        import random
        if difficulty:
            problems = self.get_problems_by_difficulty(difficulty)
        else:
            problems = self.problems
        return random.choice(problems) if problems else None
    
    def get_all_problems(self) -> List[Dict]:
        """Retorna todos os problemas"""
        return self.problems
