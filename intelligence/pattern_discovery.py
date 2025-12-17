"""
intelligence/pattern_discovery.py - DESCOBERTA DE PADRÕES
Sistema que aprende padrões automaticamente dos dados
"""

from collections import defaultdict, Counter
import re
from typing import List, Dict, Set

class PatternDiscovery:
    """
    Descobre padrões automaticamente em:
    - Código bem-sucedido
    - Soluções que funcionaram
    - Interações do usuário
    """
    
    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.discovered_patterns = {}
        
        print("✓ Pattern Discovery inicializado")
    
    def discover_from_feedback(self, min_occurrences=3):
        """
        Descobre padrões de casos bem-sucedidos
        """
        print("🔍 Descobrindo padrões...")
        
        # Pega feedback positivo
        positive_cases = self.vector_store.get_positive_feedback(limit=200)
        
        if not positive_cases:
            print("   Nenhum feedback positivo ainda")
            return
        
        # Agrupa por similaridade
        clusters = self._cluster_similar_cases(positive_cases)
        
        # Extrai padrões de cada cluster
        patterns_found = 0
        for cluster_id, cases in clusters.items():
            if len(cases) >= min_occurrences:
                pattern = self._extract_pattern_from_cluster(cases)
                if pattern:
                    self._save_pattern(pattern)
                    patterns_found += 1
        
        print(f"✓ {patterns_found} novos padrões descobertos")
    
    def _cluster_similar_cases(self, cases: List[dict]) -> Dict[str, List[dict]]:
        """Agrupa casos similares"""
        clusters = defaultdict(list)
        
        for case in cases:
            # Extrai características do caso
            features = self._extract_features(case['query'])
            cluster_key = '-'.join(sorted(features[:3]))  # Top 3 features
            clusters[cluster_key].append(case)
        
        return clusters
    
    def _extract_features(self, text: str) -> List[str]:
        """Extrai características de um texto"""
        features = []
        text_lower = text.lower()
        
        # Features: palavras-chave técnicas
        technical_terms = [
            'função', 'lista', 'loop', 'if', 'else', 'class', 'objeto',
            'array', 'string', 'número', 'ordenar', 'buscar', 'filtrar',
            'api', 'banco', 'arquivo', 'erro', 'teste'
        ]
        
        for term in technical_terms:
            if term in text_lower:
                features.append(term)
        
        # Features: estruturas de código mencionadas
        if 'for' in text_lower or 'while' in text_lower:
            features.append('loop_structure')
        
        if 'def' in text_lower or 'function' in text_lower:
            features.append('function_definition')
        
        if 'class' in text_lower:
            features.append('class_definition')
        
        return features
    
    def _extract_pattern_from_cluster(self, cases: List[dict]) -> Dict:
        """Extrai padrão comum de um cluster de casos"""
        if len(cases) < 2:
            return None
        
        # Analisa queries
        queries = [case['query'] for case in cases]
        responses = [case['response'] for case in cases]
        
        # Encontra palavras comuns
        common_query_words = self._find_common_words(queries, min_freq=0.5)
        common_response_patterns = self._find_code_patterns(responses)
        
        if not common_query_words:
            return None
        
        pattern = {
            'trigger_words': common_query_words,
            'code_patterns': common_response_patterns,
            'occurrences': len(cases),
            'examples': queries[:3],  # Salva 3 exemplos
            'template': self._create_template(responses)
        }
        
        return pattern
    
    def _find_common_words(self, texts: List[str], min_freq=0.5) -> List[str]:
        """Encontra palavras que aparecem em pelo menos min_freq dos textos"""
        word_count = defaultdict(int)
        total_texts = len(texts)
        
        for text in texts:
            words = set(re.findall(r'\b\w+\b', text.lower()))
            for word in words:
                word_count[word] += 1
        
        # Filtra stopwords
        stopwords = {'o', 'a', 'de', 'para', 'com', 'em', 'um', 'uma', 'que', 'e', 'do', 'da', 'como'}
        
        common = []
        for word, count in word_count.items():
            if count / total_texts >= min_freq and word not in stopwords and len(word) > 2:
                common.append(word)
        
        return common
    
    def _find_code_patterns(self, code_snippets: List[str]) -> List[str]:
        """Identifica padrões comuns em código"""
        patterns = []
        
        # Padrões estruturais
        structure_patterns = {
            'loop': r'\b(for|while)\b',
            'condition': r'\bif\b',
            'function': r'\bdef\b',
            'class': r'\bclass\b',
            'list_comp': r'\[.*for.*in.*\]',
            'dict_comp': r'\{.*for.*in.*\}',
        }
        
        for pattern_name, regex in structure_patterns.items():
            count = sum(1 for code in code_snippets if re.search(regex, code, re.IGNORECASE))
            if count / len(code_snippets) >= 0.5:  # Aparece em 50%+
                patterns.append(pattern_name)
        
        return patterns
    
    def _create_template(self, examples: List[str]) -> str:
        """Cria template generalizado de solução"""
        # Simplificado: pega estrutura mais comum
        if not examples:
            return ""
        
        # Identifica estrutura mais frequente
        structures = []
        for ex in examples:
            if 'def ' in ex:
                structures.append('function')
            elif 'class ' in ex:
                structures.append('class')
            elif 'for ' in ex or 'while ' in ex:
                structures.append('loop')
            else:
                structures.append('simple')
        
        most_common = Counter(structures).most_common(1)[0][0]
        
        templates = {
            'function': 'def solve_problem():\n    # implementação\n    return result',
            'class': 'class Solution:\n    def __init__(self):\n        pass',
            'loop': 'for item in collection:\n    # processar item',
            'simple': '# solução direta'
        }
        
        return templates.get(most_common, '')
    
    def _save_pattern(self, pattern: Dict):
        """Salva padrão descoberto no banco"""
        pattern_key = '_'.join(pattern['trigger_words'][:3])
        self.vector_store.add_pattern(pattern_key, pattern)
        self.discovered_patterns[pattern_key] = pattern
    
    def find_matching_pattern(self, query: str) -> Dict:
        """Encontra padrão que corresponde à query"""
        query_words = set(re.findall(r'\b\w+\b', query.lower()))
        
        best_match = None
        best_score = 0
        
        for pattern_key, pattern in self.discovered_patterns.items():
            # Calcula overlap de palavras
            trigger_words = set(pattern['trigger_words'])
            overlap = len(query_words & trigger_words)
            score = overlap / len(trigger_words) if trigger_words else 0
            
            if score > best_score and score > 0.3:  # Mínimo 30% match
                best_score = score
                best_match = pattern
        
        return best_match
    
    def discover_code_idioms(self, code_samples: List[str]) -> List[Dict]:
        """
        Descobre idiomas de programação comuns
        (padrões recorrentes de código)
        """
        idioms = []
        
        # Padrão: iteração com enumerate
        enum_pattern = r'for\s+(\w+),\s*(\w+)\s+in\s+enumerate\('
        if sum(1 for code in code_samples if re.search(enum_pattern, code)) >= 3:
            idioms.append({
                'name': 'enumerate_iteration',
                'pattern': 'for index, item in enumerate(collection):',
                'description': 'Iteração com índice usando enumerate'
            })
        
        # Padrão: list comprehension
        listcomp_pattern = r'\[.+for\s+\w+\s+in\s+.+\]'
        if sum(1 for code in code_samples if re.search(listcomp_pattern, code)) >= 3:
            idioms.append({
                'name': 'list_comprehension',
                'pattern': '[x for x in collection]',
                'description': 'List comprehension para transformações'
            })
        
        # Padrão: context manager
        with_pattern = r'\bwith\b.+\bas\b'
        if sum(1 for code in code_samples if re.search(with_pattern, code)) >= 3:
            idioms.append({
                'name': 'context_manager',
                'pattern': 'with open(file) as f:',
                'description': 'Context manager para recursos'
            })
        
        # Padrão: try-except
        try_pattern = r'\btry\b:.+\bexcept\b'
        if sum(1 for code in code_samples if re.search(try_pattern, code, re.DOTALL)) >= 3:
            idioms.append({
                'name': 'exception_handling',
                'pattern': 'try:\n    ...\nexcept Exception:',
                'description': 'Tratamento de exceções'
            })
        
        return idioms
    
    def analyze_success_patterns(self) -> Dict:
        """
        Analisa o que torna soluções bem-sucedidas
        """
        positive = self.vector_store.get_positive_feedback(limit=100)
        
        if not positive:
            return {'message': 'Dados insuficientes'}
        
        analysis = {
            'total_cases': len(positive),
            'common_features': [],
            'code_characteristics': [],
            'query_patterns': []
        }
        
        # Analisa características de queries bem-sucedidas
        queries = [case['query'] for case in positive]
        query_lengths = [len(q.split()) for q in queries]
        
        analysis['query_patterns'] = {
            'avg_length': sum(query_lengths) / len(query_lengths),
            'common_starts': self._find_common_starts(queries),
            'question_words': self._count_question_words(queries)
        }
        
        # Analisa código bem-sucedido
        responses = [case['response'] for case in positive]
        
        analysis['code_characteristics'] = {
            'avg_lines': sum(len(r.split('\n')) for r in responses) / len(responses),
            'common_patterns': self._find_code_patterns(responses),
            'idioms': self.discover_code_idioms(responses)
        }
        
        return analysis
    
    def _find_common_starts(self, texts: List[str]) -> List[str]:
        """Encontra inícios comuns de texto"""
        starts = [' '.join(text.split()[:3]).lower() for text in texts]
        counter = Counter(starts)
        return [start for start, count in counter.most_common(5) if count >= 2]
    
    def _count_question_words(self, queries: List[str]) -> Dict:
        """Conta palavras interrogativas"""
        question_words = ['como', 'que', 'qual', 'por que', 'quando', 'onde']
        counts = {}
        
        for word in question_words:
            counts[word] = sum(1 for q in queries if word in q.lower())
        
        return counts