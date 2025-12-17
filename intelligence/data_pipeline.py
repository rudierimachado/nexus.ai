"""
intelligence/data_pipeline.py - PIPELINE DE DADOS INTELIGENTE
Sistema avançado para coleta, limpeza e organização de dados de treino
"""

import os
import re
import ast
import json
import hashlib
import random
import keyword
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict
from datetime import datetime

@dataclass
class CodeSample:
    """Representa uma amostra de código processada"""
    id: str
    code: str
    language: str
    category: str  # function, class, algorithm, etc
    difficulty: str  # basic, intermediate, advanced
    quality_score: float
    tokens_count: int
    has_docstring: bool
    has_tests: bool
    complexity: int
    tags: List[str]
    source: str
    created_at: str

class DataPipeline:
    """
    Pipeline inteligente para preparação de dados de treino
    
    Features:
    - Coleta de múltiplas fontes (repos, arquivos, URLs)
    - Limpeza automática (remove código ruim)
    - Classificação por dificuldade
    - Balanceamento de dataset
    - Deduplicação
    - Augmentation (variações de código)
    """
    
    def __init__(
        self,
        data_dir: str = 'data',
        enable_augmentation: bool = False,
        augmentation_ratio: float = 0.15,
        max_aug_per_sample: int = 2,
        enable_bug_pairs: bool = False,
        seed: int = 1337
    ):
        self.data_dir = data_dir
        self.processed_dir = os.path.join(data_dir, 'processed')
        self.raw_dir = os.path.join(data_dir, 'raw')
        
        # Cria diretórios
        os.makedirs(self.processed_dir, exist_ok=True)
        os.makedirs(self.raw_dir, exist_ok=True)
        
        # Cache de hashes para deduplicação
        self.seen_hashes = set()

        self.enable_augmentation = bool(enable_augmentation)
        self.augmentation_ratio = float(augmentation_ratio)
        self.max_aug_per_sample = int(max_aug_per_sample)
        self.enable_bug_pairs = bool(enable_bug_pairs)
        self._rng = random.Random(int(seed))
        
        # Estatísticas
        self.stats = {
            'total_collected': 0,
            'total_accepted': 0,
            'total_rejected': 0,
            'by_language': {},
            'by_difficulty': {'basic': 0, 'intermediate': 0, 'advanced': 0},
            'by_category': {}
        }
        
        # Padrões de código ruim
        self.bad_patterns = [
            r'TODO',
            r'FIXME',
            r'HACK',
            r'XXX',
            r'print\s*\(\s*["\']debug',
            r'password\s*=\s*["\']',
            r'api_key\s*=\s*["\']',
        ]
        
        print("✓ Data Pipeline inicializado")
    
    def process_repository(self, repo_path: str) -> List[CodeSample]:
        """Processa um repositório inteiro"""
        samples = []
        
        extensions = {
            '.py': 'python',
            '.js': 'javascript',
            '.ts': 'typescript',
            '.java': 'java',
            '.go': 'go',
            '.rs': 'rust',
            '.cpp': 'cpp',
            '.c': 'c'
        }
        
        for root, dirs, files in os.walk(repo_path):
            # Ignora diretórios comuns
            dirs[:] = [d for d in dirs if d not in {
                '.git', 'node_modules', '__pycache__', 'venv', 
                '.venv', 'dist', 'build', 'test', 'tests', '.idea'
            }]
            
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in extensions:
                    filepath = os.path.join(root, file)
                    language = extensions[ext]
                    
                    try:
                        file_samples = self.process_file(filepath, language)
                        samples.extend(file_samples)
                    except Exception as e:
                        pass  # Ignora arquivos problemáticos
        
        return samples
    
    def process_file(self, filepath: str, language: str) -> List[CodeSample]:
        """Processa um arquivo e extrai amostras de código"""
        samples = []
        
        try:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
        except:
            return []
        
        self.stats['total_collected'] += 1
        
        # Extrai funções/classes
        if language == 'python':
            samples = self._extract_python_samples(content, filepath)
        else:
            samples = self._extract_generic_samples(content, filepath, language)
        
        return samples

    def process_file_content(self, content: str, source: str, language: str) -> List[CodeSample]:
        samples = []
        try:
            if not isinstance(content, str) or not content.strip():
                return []
        except Exception:
            return []

        self.stats['total_collected'] += 1

        if language == 'python':
            samples = self._extract_python_samples(content, source)
        else:
            samples = self._extract_generic_samples(content, source, language)

        return samples
    
    def _extract_python_samples(self, code: str, source: str) -> List[CodeSample]:
        """Extrai amostras de código Python usando AST"""
        samples = []
        
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return []
        
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                sample = self._process_python_function(node, code, source)
                if sample:
                    samples.append(sample)
            
            elif isinstance(node, ast.ClassDef):
                sample = self._process_python_class(node, code, source)
                if sample:
                    samples.append(sample)
        
        if self.enable_augmentation and samples:
            samples = self._augment_python_samples(samples)

        return samples
    
    def _safe_ast_parse(self, code: str) -> Optional[ast.AST]:
        try:
            return ast.parse(code)
        except Exception:
            return None

    def _is_reserved_name(self, name: str) -> bool:
        if not name:
            return True
        if keyword.iskeyword(name):
            return True
        if name in dir(__builtins__):
            return True
        return False

    def _first_def_name(self, code: str) -> str:
        tree = self._safe_ast_parse(code)
        if not tree:
            return ''
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                return getattr(n, 'name', '') or ''
        return ''

    def _add_docstring_to_first_def(self, code: str) -> Optional[str]:
        tree = self._safe_ast_parse(code)
        if not tree or not getattr(tree, 'body', None):
            return None
        target = None
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                target = n
                break
        if target is None:
            return None
        existing = ast.get_docstring(target)
        if existing:
            return None

        args = []
        if isinstance(target, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for a in target.args.args:
                if a.arg != 'self':
                    args.append(a.arg)

        name = getattr(target, 'name', 'func')
        doc = f"{name}.\n\nArgs:\n" + ("\n".join([f"    {a}: ..." for a in args]) if args else "    None")
        doc_expr = ast.Expr(value=ast.Constant(value=doc))
        target.body.insert(0, doc_expr)
        ast.fix_missing_locations(tree)

        try:
            return ast.unparse(tree)
        except Exception:
            return None

    def _rename_variables_in_first_func(self, code: str, variant_idx: int) -> Optional[str]:
        tree = self._safe_ast_parse(code)
        if not tree:
            return None

        func = None
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                func = n
                break
        if func is None:
            return None

        reserved = set(keyword.kwlist)
        reserved.update(dir(__builtins__))

        names = set()
        for a in func.args.args:
            if a.arg and a.arg != 'self' and a.arg not in reserved:
                names.add(a.arg)
        for n in ast.walk(func):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                if n.id and n.id not in reserved:
                    names.add(n.id)
            if isinstance(n, ast.arg):
                if n.arg and n.arg != 'self' and n.arg not in reserved:
                    names.add(n.arg)

        if not names:
            return None

        pool_sets = [
            ['x', 'y', 'z', 'i', 'j', 'k', 'value', 'item', 'result', 'tmp', 'num', 'count'],
            ['a', 'b', 'c', 'idx', 'pos', 'val', 'acc', 'data', 'out', 'n', 'm'],
            ['num1', 'num2', 'left', 'right', 'current', 'next_item', 'total', 'sum_', 'diff']
        ]

        pool = pool_sets[variant_idx % len(pool_sets)]
        available = [p for p in pool if p not in reserved and p not in names]
        if len(available) < len(names):
            for n in range(1, 200):
                candidate = f"v{n}"
                if candidate not in reserved and candidate not in names:
                    available.append(candidate)
                if len(available) >= len(names):
                    break
        if len(available) < len(names):
            return None

        mapping = {}
        for old in sorted(names):
            new = available[len(mapping) % len(available)]
            mapping[old] = new

        class Renamer(ast.NodeTransformer):
            def __init__(self, m):
                self.m = m

            def visit_Name(self, node):
                if isinstance(node.ctx, (ast.Load, ast.Store, ast.Del)) and node.id in self.m:
                    return ast.copy_location(ast.Name(id=self.m[node.id], ctx=node.ctx), node)
                return node

            def visit_arg(self, node):
                if node.arg in self.m:
                    node.arg = self.m[node.arg]
                return node

        tree = Renamer(mapping).visit(tree)
        ast.fix_missing_locations(tree)
        try:
            return ast.unparse(tree)
        except Exception:
            return None

    def _make_snippet_program(self, code: str) -> Optional[str]:
        name = self._first_def_name(code)
        if not name:
            return None
        test_block = (
            f"\n\ndef test_{name}_exists():\n"
            f"    assert callable({name})\n"
        )
        example_block = (
            "\n\ndef __nexusai_example__():\n"
            f"    return {name}\n"
            "\n\nif __name__ == '__main__':\n"
            "    print(__nexusai_example__())\n"
        )
        merged = code.rstrip() + test_block + example_block
        return merged if self._safe_ast_parse(merged) else None

    def _make_bug_fixed_pair(self, code: str) -> List[str]:
        if not self.enable_bug_pairs:
            return []
        tree = self._safe_ast_parse(code)
        if not tree:
            return []

        func = None
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                func = n
                break
        if func is None:
            return []

        ret = None
        for st in func.body:
            if isinstance(st, ast.Return):
                ret = st
                break
        if ret is None or not isinstance(ret.value, ast.BinOp):
            return []
        if not isinstance(ret.value.op, (ast.Add, ast.Sub)):
            return []

        original_name = func.name

        def clone_and_rename(new_name: str, flip: bool) -> Optional[str]:
            t2 = self._safe_ast_parse(code)
            if not t2:
                return None
            f2 = None
            for nn in t2.body:
                if isinstance(nn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    f2 = nn
                    break
            if f2 is None:
                return None
            f2.name = new_name
            for st2 in f2.body:
                if isinstance(st2, ast.Return) and isinstance(st2.value, ast.BinOp):
                    if flip:
                        st2.value.op = ast.Sub() if isinstance(st2.value.op, ast.Add) else ast.Add()
                    break
            ast.fix_missing_locations(t2)
            try:
                return ast.unparse(t2)
            except Exception:
                return None

        buggy = clone_and_rename(f"buggy_{original_name}", flip=True)
        fixed = clone_and_rename(f"fixed_{original_name}", flip=False)
        out = []
        if buggy and self._safe_ast_parse(buggy):
            out.append(buggy)
        if fixed and self._safe_ast_parse(fixed):
            out.append(fixed)
        return out

    def _make_synthetic_sample(self, base: CodeSample, new_code: str, synthetic_tag: str) -> Optional[CodeSample]:
        if not isinstance(new_code, str) or not new_code.strip():
            return None
        if not self._safe_ast_parse(new_code):
            return None

        quality = self._evaluate_quality(new_code, base.language)
        if quality < 0.3:
            return None

        code_hash = hashlib.md5(new_code.encode()).hexdigest()
        if code_hash in self.seen_hashes:
            return None
        self.seen_hashes.add(code_hash)

        has_docstring = ('"""' in new_code) or ("'''" in new_code)
        complexity = base.complexity
        try:
            t = ast.parse(new_code)
            for n in t.body:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    complexity = self._calculate_complexity(n)
                    break
        except Exception:
            pass

        tags = []
        if 'synthetic' not in tags:
            tags.append('synthetic')
        if synthetic_tag and synthetic_tag not in tags:
            tags.append(synthetic_tag)
        for t in (base.tags or []):
            if t and t not in tags:
                tags.append(t)
            if len(tags) >= 5:
                break

        sample = CodeSample(
            id=code_hash[:12],
            code=new_code,
            language=base.language,
            category=base.category,
            difficulty=self._classify_difficulty(new_code, complexity),
            quality_score=quality,
            tokens_count=len(new_code.split()),
            has_docstring=has_docstring,
            has_tests=('assert' in new_code) or ('test_' in new_code),
            complexity=complexity,
            tags=tags[:5],
            source=f"synthetic:{base.source}",
            created_at=datetime.now().isoformat()
        )

        self._update_stats(sample)
        return sample

    def _augment_python_samples(self, samples: List[CodeSample]) -> List[CodeSample]:
        if self.max_aug_per_sample <= 0 or self.augmentation_ratio <= 0:
            return samples
        base = list(samples)
        k = int(len(base) * min(1.0, max(0.0, self.augmentation_ratio)))
        if k <= 0:
            return samples

        indices = list(range(len(base)))
        self._rng.shuffle(indices)
        selected = indices[:k]

        synthetic_samples = []
        for idx in selected:
            s = base[idx]
            if s.language != 'python':
                continue

            produced = 0

            ops = ['var_rename', 'docstring', 'program', 'bug_pair']
            self._rng.shuffle(ops)

            for op in ops:
                if produced >= self.max_aug_per_sample:
                    break

                if op == 'var_rename':
                    v = self._rng.randint(0, 10)
                    new_code = self._rename_variables_in_first_func(s.code, v)
                    if new_code:
                        syn = self._make_synthetic_sample(s, new_code, 'var_rename')
                        if syn:
                            synthetic_samples.append(syn)
                            produced += 1

                elif op == 'docstring':
                    new_code = self._add_docstring_to_first_def(s.code)
                    if new_code:
                        syn = self._make_synthetic_sample(s, new_code, 'docstring')
                        if syn:
                            synthetic_samples.append(syn)
                            produced += 1

                elif op == 'program':
                    new_code = self._make_snippet_program(s.code)
                    if new_code:
                        syn = self._make_synthetic_sample(s, new_code, 'program')
                        if syn:
                            synthetic_samples.append(syn)
                            produced += 1

                elif op == 'bug_pair':
                    pairs = self._make_bug_fixed_pair(s.code)
                    for p in pairs:
                        if produced >= self.max_aug_per_sample:
                            break
                        syn = self._make_synthetic_sample(s, p, 'bug_pair')
                        if syn:
                            synthetic_samples.append(syn)
                            produced += 1

        return base + synthetic_samples
    
    def _process_python_function(self, node: ast.FunctionDef, full_code: str, source: str) -> Optional[CodeSample]:
        """Processa uma função Python"""
        # Extrai código da função
        try:
            lines = full_code.split('\n')
            start = node.lineno - 1
            end = node.end_lineno if hasattr(node, 'end_lineno') else start + 20
            func_code = '\n'.join(lines[start:end])
        except:
            return None
        
        # Verifica qualidade
        quality = self._evaluate_quality(func_code, 'python')
        if quality < 0.3:
            self.stats['total_rejected'] += 1
            return None
        
        # Verifica duplicata
        code_hash = hashlib.md5(func_code.encode()).hexdigest()
        if code_hash in self.seen_hashes:
            return None
        self.seen_hashes.add(code_hash)
        
        # Analisa características
        has_docstring = ast.get_docstring(node) is not None
        complexity = self._calculate_complexity(node)
        difficulty = self._classify_difficulty(func_code, complexity)
        category = self._classify_category(node.name, func_code)
        tags = self._extract_tags(func_code, node.name)
        
        sample = CodeSample(
            id=code_hash[:12],
            code=func_code,
            language='python',
            category=category,
            difficulty=difficulty,
            quality_score=quality,
            tokens_count=len(func_code.split()),
            has_docstring=has_docstring,
            has_tests='assert' in func_code or 'test' in node.name.lower(),
            complexity=complexity,
            tags=tags,
            source=source,
            created_at=datetime.now().isoformat()
        )
        
        self._update_stats(sample)
        return sample
    
    def _process_python_class(self, node: ast.ClassDef, full_code: str, source: str) -> Optional[CodeSample]:
        """Processa uma classe Python"""
        try:
            lines = full_code.split('\n')
            start = node.lineno - 1
            end = node.end_lineno if hasattr(node, 'end_lineno') else start + 50
            class_code = '\n'.join(lines[start:end])
        except:
            return None
        
        # Limita tamanho
        if len(class_code) > 5000:
            return None
        
        quality = self._evaluate_quality(class_code, 'python')
        if quality < 0.3:
            self.stats['total_rejected'] += 1
            return None
        
        code_hash = hashlib.md5(class_code.encode()).hexdigest()
        if code_hash in self.seen_hashes:
            return None
        self.seen_hashes.add(code_hash)
        
        has_docstring = ast.get_docstring(node) is not None
        complexity = self._calculate_complexity(node)
        difficulty = self._classify_difficulty(class_code, complexity)
        tags = self._extract_tags(class_code, node.name)
        
        sample = CodeSample(
            id=code_hash[:12],
            code=class_code,
            language='python',
            category='class',
            difficulty=difficulty,
            quality_score=quality,
            tokens_count=len(class_code.split()),
            has_docstring=has_docstring,
            has_tests=False,
            complexity=complexity,
            tags=tags,
            source=source,
            created_at=datetime.now().isoformat()
        )
        
        self._update_stats(sample)
        return sample
    
    def _extract_generic_samples(self, code: str, source: str, language: str) -> List[CodeSample]:
        """Extrai amostras de linguagens não-Python"""
        samples = []
        
        # Padrões para detectar funções
        patterns = {
            'javascript': r'(function\s+\w+|const\s+\w+\s*=\s*(?:async\s*)?\([^)]*\)\s*=>)',
            'typescript': r'(function\s+\w+|const\s+\w+\s*=\s*(?:async\s*)?\([^)]*\)\s*=>)',
            'java': r'(public|private|protected)?\s*(static)?\s*\w+\s+\w+\s*\([^)]*\)\s*\{',
            'go': r'func\s+\w+\s*\([^)]*\)',
            'rust': r'fn\s+\w+\s*\([^)]*\)',
            'cpp': r'\w+\s+\w+\s*\([^)]*\)\s*\{',
            'c': r'\w+\s+\w+\s*\([^)]*\)\s*\{'
        }
        
        pattern = patterns.get(language, r'function\s+\w+')
        
        # Split por funções
        chunks = re.split(pattern, code)
        
        for chunk in chunks:
            if len(chunk) > 50 and len(chunk) < 3000:
                quality = self._evaluate_quality(chunk, language)
                if quality >= 0.3:
                    code_hash = hashlib.md5(chunk.encode()).hexdigest()
                    if code_hash not in self.seen_hashes:
                        self.seen_hashes.add(code_hash)
                        
                        sample = CodeSample(
                            id=code_hash[:12],
                            code=chunk,
                            language=language,
                            category='function',
                            difficulty=self._classify_difficulty(chunk, 5),
                            quality_score=quality,
                            tokens_count=len(chunk.split()),
                            has_docstring='//' in chunk or '/*' in chunk,
                            has_tests=False,
                            complexity=5,
                            tags=self._extract_tags(chunk, ''),
                            source=source,
                            created_at=datetime.now().isoformat()
                        )
                        
                        self._update_stats(sample)
                        samples.append(sample)
        
        return samples
    
    def _evaluate_quality(self, code: str, language: str) -> float:
        """Avalia qualidade do código (0.0 a 1.0)"""
        score = 1.0
        
        # Penaliza código muito curto
        if len(code) < 50:
            score -= 0.3
        
        # Penaliza código muito longo
        if len(code) > 2000:
            score -= 0.2
        
        # Penaliza padrões ruins
        for pattern in self.bad_patterns:
            if re.search(pattern, code, re.IGNORECASE):
                score -= 0.15
        
        # Penaliza muitos comentários (pode ser código comentado)
        comment_ratio = code.count('#') / max(len(code.split('\n')), 1)
        if comment_ratio > 0.5:
            score -= 0.2
        
        # Bonifica docstrings
        if '"""' in code or "'''" in code:
            score += 0.1
        
        # Bonifica type hints (Python)
        if language == 'python' and ('->' in code or ': ' in code):
            score += 0.1
        
        # Penaliza linhas muito longas
        lines = code.split('\n')
        long_lines = sum(1 for line in lines if len(line) > 120)
        if long_lines > len(lines) * 0.3:
            score -= 0.15
        
        return max(0.0, min(1.0, score))
    
    def _calculate_complexity(self, node) -> int:
        """Calcula complexidade ciclomática"""
        complexity = 1
        
        for child in ast.walk(node):
            if isinstance(child, (ast.If, ast.While, ast.For, ast.ExceptHandler)):
                complexity += 1
            elif isinstance(child, ast.BoolOp):
                complexity += len(child.values) - 1
        
        return complexity
    
    def _classify_difficulty(self, code: str, complexity: int) -> str:
        """Classifica dificuldade do código"""
        # Baseado em complexidade e características
        
        advanced_patterns = [
            'async', 'await', 'yield', 'decorator', '@',
            'metaclass', '__new__', 'threading', 'multiprocessing',
            'lambda', 'comprehension', 'generator'
        ]
        
        intermediate_patterns = [
            'class', 'try', 'except', 'with', 'import',
            'dict', 'list', 'set', 'tuple'
        ]
        
        code_lower = code.lower()
        
        # Conta padrões
        advanced_count = sum(1 for p in advanced_patterns if p in code_lower)
        intermediate_count = sum(1 for p in intermediate_patterns if p in code_lower)
        
        if complexity > 10 or advanced_count >= 2:
            return 'advanced'
        elif complexity > 5 or intermediate_count >= 2:
            return 'intermediate'
        else:
            return 'basic'
    
    def _classify_category(self, name: str, code: str) -> str:
        """Classifica categoria do código"""
        name_lower = name.lower()
        code_lower = code.lower()
        
        categories = {
            'algorithm': ['sort', 'search', 'find', 'binary', 'merge', 'quick', 'heap', 'graph', 'tree', 'dfs', 'bfs'],
            'data_structure': ['stack', 'queue', 'linked', 'node', 'tree', 'graph', 'hash', 'heap'],
            'api': ['request', 'response', 'endpoint', 'route', 'api', 'http', 'rest'],
            'database': ['query', 'select', 'insert', 'update', 'delete', 'sql', 'db', 'database'],
            'file_io': ['read', 'write', 'file', 'open', 'save', 'load', 'path'],
            'string': ['string', 'str', 'text', 'parse', 'format', 'split', 'join'],
            'math': ['calculate', 'compute', 'sum', 'average', 'mean', 'factorial', 'fibonacci'],
            'utility': ['helper', 'util', 'convert', 'transform', 'validate', 'check'],
            'test': ['test', 'assert', 'mock', 'fixture']
        }
        
        for category, keywords in categories.items():
            if any(kw in name_lower or kw in code_lower for kw in keywords):
                return category
        
        return 'general'
    
    def _extract_tags(self, code: str, name: str) -> List[str]:
        """Extrai tags do código"""
        tags = []
        code_lower = code.lower()
        
        # Tags baseadas em padrões
        tag_patterns = {
            'recursion': ['recursive', 'recursion', 'self.'],
            'iteration': ['for ', 'while '],
            'async': ['async', 'await'],
            'decorator': ['@'],
            'generator': ['yield'],
            'comprehension': ['[', 'for', 'in', ']'],
            'exception_handling': ['try:', 'except'],
            'file_handling': ['open(', 'read(', 'write('],
            'oop': ['class ', 'self.', '__init__'],
            'functional': ['lambda', 'map(', 'filter(', 'reduce(']
        }
        
        for tag, patterns in tag_patterns.items():
            if any(p in code_lower for p in patterns):
                tags.append(tag)
        
        return tags[:5]  # Limita a 5 tags
    
    def _update_stats(self, sample: CodeSample):
        """Atualiza estatísticas"""
        self.stats['total_accepted'] += 1
        
        # Por linguagem
        if sample.language not in self.stats['by_language']:
            self.stats['by_language'][sample.language] = 0
        self.stats['by_language'][sample.language] += 1
        
        # Por dificuldade
        self.stats['by_difficulty'][sample.difficulty] += 1
        
        # Por categoria
        if sample.category not in self.stats['by_category']:
            self.stats['by_category'][sample.category] = 0
        self.stats['by_category'][sample.category] += 1
    
    def create_training_dataset(self, samples: List[CodeSample], 
                                balance: bool = True) -> Dict:
        """
        Cria dataset de treino organizado
        
        Args:
            samples: Lista de amostras
            balance: Se deve balancear por dificuldade
        
        Returns:
            Dataset organizado com splits
        """
        # Organiza por dificuldade
        by_difficulty = {'basic': [], 'intermediate': [], 'advanced': []}
        for sample in samples:
            by_difficulty[sample.difficulty].append(sample)
        
        # Balanceia se necessário
        if balance:
            min_count = min(len(v) for v in by_difficulty.values() if v)
            for diff in by_difficulty:
                if len(by_difficulty[diff]) > min_count:
                    by_difficulty[diff] = by_difficulty[diff][:min_count]
        
        # Junta tudo
        all_samples = []
        for diff in ['basic', 'intermediate', 'advanced']:
            all_samples.extend(by_difficulty[diff])
        
        # Shuffle
        import random
        random.shuffle(all_samples)
        
        # Split train/val/test (80/10/10)
        n = len(all_samples)
        train_end = int(n * 0.8)
        val_end = int(n * 0.9)
        
        dataset = {
            'train': [asdict(s) for s in all_samples[:train_end]],
            'validation': [asdict(s) for s in all_samples[train_end:val_end]],
            'test': [asdict(s) for s in all_samples[val_end:]],
            'metadata': {
                'total_samples': n,
                'train_samples': train_end,
                'val_samples': val_end - train_end,
                'test_samples': n - val_end,
                'by_difficulty': {k: len(v) for k, v in by_difficulty.items()},
                'created_at': datetime.now().isoformat()
            }
        }
        
        return dataset
    
    def save_dataset(self, dataset: Dict, name: str = 'dataset'):
        """Salva dataset em arquivo"""
        path = os.path.join(self.processed_dir, f'{name}.json')
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Dataset salvo: {path}")
        print(f"  - Train: {dataset['metadata']['train_samples']}")
        print(f"  - Validation: {dataset['metadata']['val_samples']}")
        print(f"  - Test: {dataset['metadata']['test_samples']}")
        
        return path
    
    def load_dataset(self, name: str = 'dataset') -> Dict:
        """Carrega dataset de arquivo"""
        path = os.path.join(self.processed_dir, f'{name}.json')
        
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def get_curriculum(self, dataset: Dict) -> List[Dict]:
        """
        Cria curriculum de treino (fácil → difícil)
        
        Returns:
            Lista de fases de treino
        """
        curriculum = []
        
        # Fase 1: Código básico
        basic_samples = [s for s in dataset['train'] if s['difficulty'] == 'basic']
        curriculum.append({
            'phase': 1,
            'name': 'Fundamentos',
            'difficulty': 'basic',
            'samples': basic_samples,
            'epochs': 5,
            'learning_rate': 0.001
        })
        
        # Fase 2: Código intermediário
        intermediate_samples = [s for s in dataset['train'] if s['difficulty'] in ['basic', 'intermediate']]
        curriculum.append({
            'phase': 2,
            'name': 'Intermediário',
            'difficulty': 'intermediate',
            'samples': intermediate_samples,
            'epochs': 10,
            'learning_rate': 0.0005
        })
        
        # Fase 3: Todo o dataset
        curriculum.append({
            'phase': 3,
            'name': 'Avançado',
            'difficulty': 'all',
            'samples': dataset['train'],
            'epochs': 15,
            'learning_rate': 0.0001
        })
        
        return curriculum
    
    def get_stats(self) -> Dict:
        """Retorna estatísticas do pipeline"""
        return self.stats
