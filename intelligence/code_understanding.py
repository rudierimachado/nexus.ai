"""
intelligence/code_understanding.py - COMPREENSÃO DE CÓDIGO
Sistema que analisa e entende código profundamente
"""

import re
import ast
from typing import Dict, List, Tuple, Set

class CodeUnderstanding:
    """
    Analisa e compreende código em múltiplos níveis:
    - Sintático (AST)
    - Semântico (fluxo, dependências)
    - Funcional (o que faz)
    - Qualidade (complexidade, patterns)
    """
    
    def __init__(self):
        self.language_parsers = {
            'python': self._parse_python,
            'javascript': self._parse_javascript,
            'generic': self._parse_generic
        }
        
        print("✓ Code Understanding inicializado")
    
    def analyze_code(self, code: str, language='python') -> Dict:
        """
        Análise completa de código
        
        Returns:
            {
                'structure': {...},  # Estrutura do código
                'complexity': {...},  # Métricas de complexidade
                'patterns': [...],  # Padrões identificados
                'suggestions': [...],  # Sugestões de melhoria
                'understanding': str  # Descrição do que o código faz
            }
        """
        analysis = {
            'language': language,
            'lines': len(code.split('\n')),
            'chars': len(code)
        }
        
        # Parse estrutural
        parser = self.language_parsers.get(language, self._parse_generic)
        structure = parser(code)
        analysis['structure'] = structure
        
        # Análise de complexidade
        analysis['complexity'] = self._analyze_complexity(code, structure)
        
        # Identifica padrões
        analysis['patterns'] = self._identify_patterns(code, structure)
        
        # Sugestões de melhoria
        analysis['suggestions'] = self._generate_suggestions(code, analysis)
        
        # Compreensão funcional
        analysis['understanding'] = self._understand_functionality(code, structure)
        
        return analysis
    
    def _parse_python(self, code: str) -> Dict:
        """Parse código Python usando AST"""
        try:
            tree = ast.parse(code)
            
            structure = {
                'functions': [],
                'classes': [],
                'imports': [],
                'variables': [],
                'calls': []
            }
            
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    structure['functions'].append({
                        'name': node.name,
                        'args': [arg.arg for arg in node.args.args],
                        'lineno': node.lineno,
                        'returns': self._extract_return_type(node)
                    })
                
                elif isinstance(node, ast.ClassDef):
                    structure['classes'].append({
                        'name': node.name,
                        'lineno': node.lineno,
                        'methods': [m.name for m in node.body if isinstance(m, ast.FunctionDef)]
                    })
                
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            structure['imports'].append(alias.name)
                    else:
                        structure['imports'].append(node.module)
                
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            structure['variables'].append(target.id)
                
                elif isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name):
                        structure['calls'].append(node.func.id)
            
            return structure
        
        except SyntaxError as e:
            return {'error': str(e), 'type': 'syntax_error'}
    
    def _parse_javascript(self, code: str) -> Dict:
        """Parse básico de JavaScript"""
        structure = {
            'functions': [],
            'classes': [],
            'imports': [],
            'variables': []
        }
        
        # Funções
        func_pattern = r'function\s+(\w+)\s*\('
        structure['functions'] = [{'name': m, 'lineno': 0} for m in re.findall(func_pattern, code)]
        
        # Arrow functions
        arrow_pattern = r'const\s+(\w+)\s*=\s*\([^)]*\)\s*=>'
        structure['functions'].extend([{'name': m, 'lineno': 0} for m in re.findall(arrow_pattern, code)])
        
        # Classes
        class_pattern = r'class\s+(\w+)'
        structure['classes'] = [{'name': m, 'lineno': 0} for m in re.findall(class_pattern, code)]
        
        # Imports
        import_pattern = r'import\s+.*from\s+[\'"](.+)[\'"]'
        structure['imports'] = re.findall(import_pattern, code)
        
        # Variables
        var_pattern = r'(?:const|let|var)\s+(\w+)'
        structure['variables'] = re.findall(var_pattern, code)
        
        return structure
    
    def _parse_generic(self, code: str) -> Dict:
        """Parse genérico para qualquer linguagem"""
        structure = {
            'functions': [],
            'blocks': 0,
            'loops': 0,
            'conditionals': 0
        }
        
        # Conta estruturas básicas
        structure['blocks'] = code.count('{') + code.count('begin')
        structure['loops'] = code.lower().count('for') + code.lower().count('while')
        structure['conditionals'] = code.lower().count('if')
        
        return structure
    
    def _extract_return_type(self, node: ast.FunctionDef) -> str:
        """Extrai tipo de retorno de função Python"""
        if node.returns:
            if isinstance(node.returns, ast.Name):
                return node.returns.id
            elif isinstance(node.returns, ast.Constant):
                return str(node.returns.value)
        return 'Unknown'
    
    def _analyze_complexity(self, code: str, structure: Dict) -> Dict:
        """
        Analisa complexidade do código
        - Ciclomática
        - Cognitiva
        - Aninhamento
        """
        complexity = {
            'cyclomatic': 1,  # Começa em 1
            'cognitive': 0,
            'max_nesting': 0,
            'lines_of_code': len([l for l in code.split('\n') if l.strip()])
        }
        
        # Complexidade ciclomática (aproximação)
        # +1 para cada: if, for, while, and, or, except
        keywords = ['if', 'for', 'while', 'and', 'or', 'except', 'case']
        for keyword in keywords:
            complexity['cyclomatic'] += code.lower().count(keyword)
        
        # Complexidade cognitiva (heurística)
        # Penaliza aninhamento
        lines = code.split('\n')
        nesting_level = 0
        max_nesting = 0
        
        for line in lines:
            # Conta indentação
            indent = len(line) - len(line.lstrip())
            nesting_level = indent // 4  # Assume 4 espaços
            max_nesting = max(max_nesting, nesting_level)
            
            # Incrementa complexidade cognitiva baseado em aninhamento
            if any(kw in line.lower() for kw in ['if', 'for', 'while']):
                complexity['cognitive'] += 1 + nesting_level
        
        complexity['max_nesting'] = max_nesting
        
        # Classifica complexidade
        if complexity['cyclomatic'] <= 5:
            complexity['rating'] = 'Simples'
        elif complexity['cyclomatic'] <= 10:
            complexity['rating'] = 'Moderada'
        elif complexity['cyclomatic'] <= 20:
            complexity['rating'] = 'Complexa'
        else:
            complexity['rating'] = 'Muito Complexa'
        
        return complexity
    
    def _identify_patterns(self, code: str, structure: Dict) -> List[Dict]:
        """Identifica padrões de código"""
        patterns = []
        code_lower = code.lower()
        
        # Design Patterns
        if 'class' in code_lower and '__init__' in code_lower:
            if 'instance' in code_lower or 'singleton' in code_lower:
                patterns.append({
                    'type': 'design_pattern',
                    'name': 'Singleton',
                    'confidence': 0.7
                })
        
        if 'factory' in code_lower or 'create_' in code_lower:
            patterns.append({
                'type': 'design_pattern',
                'name': 'Factory',
                'confidence': 0.6
            })
        
        # Code Smells
        if structure.get('complexity', {}).get('cyclomatic', 0) > 15:
            patterns.append({
                'type': 'code_smell',
                'name': 'Complexidade excessiva',
                'severity': 'high'
            })
        
        if len(structure.get('functions', [])) > 0:
            for func in structure['functions']:
                if len(func.get('args', [])) > 5:
                    patterns.append({
                        'type': 'code_smell',
                        'name': 'Muitos parâmetros',
                        'function': func['name'],
                        'severity': 'medium'
                    })
        
        # Idioms Python
        if '[' in code and 'for' in code and 'in' in code and ']' in code:
            patterns.append({
                'type': 'idiom',
                'name': 'List Comprehension',
                'language': 'Python'
            })
        
        if 'with' in code_lower and 'as' in code_lower:
            patterns.append({
                'type': 'idiom',
                'name': 'Context Manager',
                'language': 'Python'
            })
        
        if 'lambda' in code_lower:
            patterns.append({
                'type': 'idiom',
                'name': 'Lambda Function',
                'language': 'Python'
            })
        
        # Algoritmos comuns
        if 'sort' in code_lower or 'sorted' in code_lower:
            patterns.append({
                'type': 'algorithm',
                'name': 'Sorting'
            })
        
        if 'binary' in code_lower and 'search' in code_lower:
            patterns.append({
                'type': 'algorithm',
                'name': 'Binary Search'
            })
        
        return patterns
    
    def _generate_suggestions(self, code: str, analysis: Dict) -> List[str]:
        """Gera sugestões de melhoria"""
        suggestions = []
        
        complexity = analysis.get('complexity', {})
        structure = analysis.get('structure', {})
        
        # Complexidade
        if complexity.get('cyclomatic', 0) > 10:
            suggestions.append(
                "Considere dividir em funções menores para reduzir complexidade"
            )
        
        if complexity.get('max_nesting', 0) > 3:
            suggestions.append(
                "Aninhamento profundo detectado - considere extrair lógica para funções"
            )
        
        # Funções
        functions = structure.get('functions', [])
        if len(functions) == 0 and len(code.split('\n')) > 20:
            suggestions.append(
                "Código longo sem funções - considere modularizar"
            )
        
        # Documentação
        if 'def ' in code and '"""' not in code and "'''" not in code:
            suggestions.append(
                "Adicione docstrings para documentar funções"
            )
        
        # Type hints
        if 'def ' in code and '->' not in code and analysis.get('language') == 'python':
            suggestions.append(
                "Considere adicionar type hints para melhor clareza"
            )
        
        # Nomenclatura
        if structure.get('variables'):
            for var in structure['variables'][:5]:  # Checa primeiras 5
                if len(var) == 1 and var not in ['i', 'j', 'k', 'x', 'y']:
                    suggestions.append(
                        f"Variável '{var}' tem nome não descritivo - use nomes significativos"
                    )
                    break
        
        # Tratamento de erros
        if 'open(' in code and 'try' not in code.lower():
            suggestions.append(
                "Operações de arquivo sem try-except - adicione tratamento de erros"
            )
        
        return suggestions
    
    def _understand_functionality(self, code: str, structure: Dict) -> str:
        """Tenta entender o que o código faz"""
        understanding = []
        
        # Analisa funções
        functions = structure.get('functions', [])
        if functions:
            func_names = [f['name'] for f in functions]
            understanding.append(f"Define {len(functions)} função(ões): {', '.join(func_names[:3])}")
        
        # Analisa classes
        classes = structure.get('classes', [])
        if classes:
            class_names = [c['name'] for c in classes]
            understanding.append(f"Define {len(classes)} classe(s): {', '.join(class_names)}")
        
        # Analisa imports
        imports = structure.get('imports', [])
        if imports:
            understanding.append(f"Usa bibliotecas: {', '.join(imports[:3])}")
        
        # Analisa loops
        loop_count = code.lower().count('for') + code.lower().count('while')
        if loop_count > 0:
            understanding.append(f"Contém {loop_count} loop(s)")
        
        # Analisa I/O
        if 'print' in code.lower():
            understanding.append("Produz output")
        if 'input' in code.lower():
            understanding.append("Recebe input do usuário")
        if 'open' in code.lower() or 'file' in code.lower():
            understanding.append("Trabalha com arquivos")
        
        # Análise semântica básica por palavras-chave
        if 'sort' in code.lower() or 'sorted' in code.lower():
            understanding.append("Realiza ordenação")
        if 'search' in code.lower() or 'find' in code.lower():
            understanding.append("Implementa busca")
        if 'calculate' in code.lower() or 'compute' in code.lower():
            understanding.append("Faz cálculos")
        
        if not understanding:
            understanding.append("Código genérico")
        
        return ". ".join(understanding) + "."
    
    def compare_codes(self, code1: str, code2: str) -> Dict:
        """Compara dois códigos"""
        analysis1 = self.analyze_code(code1)
        analysis2 = self.analyze_code(code2)
        
        comparison = {
            'complexity_diff': analysis1['complexity']['cyclomatic'] - analysis2['complexity']['cyclomatic'],
            'lines_diff': analysis1['lines'] - analysis2['lines'],
            'similarity': self._calculate_similarity(code1, code2),
            'improvements': []
        }
        
        # Identifica melhorias
        if analysis2['complexity']['cyclomatic'] < analysis1['complexity']['cyclomatic']:
            comparison['improvements'].append("Código 2 é menos complexo")
        
        if len(analysis2['suggestions']) < len(analysis1['suggestions']):
            comparison['improvements'].append("Código 2 tem menos issues")
        
        return comparison
    
    def _calculate_similarity(self, code1: str, code2: str) -> float:
        """Calcula similaridade entre dois códigos"""
        # Simplificado: Jaccard similarity de tokens
        tokens1 = set(re.findall(r'\b\w+\b', code1.lower()))
        tokens2 = set(re.findall(r'\b\w+\b', code2.lower()))
        
        if not tokens1 or not tokens2:
            return 0.0
        
        intersection = len(tokens1 & tokens2)
        union = len(tokens1 | tokens2)
        
        return intersection / union if union > 0 else 0.0
    
    def extract_functions(self, code: str) -> List[Dict]:
        """Extrai todas as funções do código"""
        try:
            tree = ast.parse(code)
            functions = []
            
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    # Extrai código da função
                    func_lines = code.split('\n')[node.lineno-1:node.end_lineno]
                    func_code = '\n'.join(func_lines)
                    
                    functions.append({
                        'name': node.name,
                        'args': [arg.arg for arg in node.args.args],
                        'code': func_code,
                        'lineno': node.lineno,
                        'docstring': ast.get_docstring(node)
                    })
            
            return functions
        
        except:
            return []
    
    def suggest_refactoring(self, code: str) -> List[Dict]:
        """Sugere refatorações específicas"""
        refactorings = []
        analysis = self.analyze_code(code)
        
        # Extração de método
        if analysis['complexity']['cyclomatic'] > 10:
            refactorings.append({
                'type': 'extract_method',
                'reason': 'Função muito complexa',
                'suggestion': 'Extrair lógica em métodos separados'
            })
        
        # Simplificação de condicionais
        if code.count('if') > 5:
            refactorings.append({
                'type': 'simplify_conditionals',
                'reason': 'Muitos condicionais',
                'suggestion': 'Considere usar dicionário ou pattern matching'
            })
        
        # Remoção de duplicação
        lines = [l.strip() for l in code.split('\n') if l.strip()]
        duplicates = [l for l in lines if lines.count(l) > 1]
        if duplicates:
            refactorings.append({
                'type': 'remove_duplication',
                'reason': f'{len(set(duplicates))} linhas duplicadas',
                'suggestion': 'Extrair código repetido em função'
            })
        
        return refactorings