"""
intelligence/reasoning.py - MOTOR DE RACIOCÍNIO
Sistema que permite o agente raciocinar sobre problemas
"""

import re
from typing import List, Dict, Tuple

class ReasoningEngine:
    """
    Motor de raciocínio simbólico + neural
    Permite decomposição de problemas e raciocínio passo-a-passo
    """
    
    def __init__(self, vector_store):
        self.vector_store = vector_store
        
        # Templates de raciocínio
        self.reasoning_templates = {
            'decomposition': [
                "Vou dividir isso em passos menores",
                "Primeiro preciso entender o que é necessário",
                "Vou resolver parte por parte"
            ],
            'analysis': [
                "Analisando o problema:",
                "O que eu sei:",
                "O que preciso descobrir:"
            ],
            'solution': [
                "Baseado nisso, a solução é:",
                "Portanto:",
                "Isso significa que:"
            ]
        }
        
        print("✓ Reasoning Engine inicializado")
    
    def reason(self, query: str, context: List[dict] = None) -> Dict:
        """
        Raciocina sobre uma query
        
        Returns:
            {
                'steps': [...],  # Passos do raciocínio
                'conclusion': str,  # Conclusão
                'confidence': float,  # Confiança
                'reasoning_type': str  # Tipo de raciocínio usado
            }
        """
        # Identifica tipo de problema
        problem_type = self._identify_problem_type(query)
        
        # Seleciona estratégia de raciocínio
        if problem_type == 'algorithmic':
            return self._algorithmic_reasoning(query, context)
        elif problem_type == 'debugging':
            return self._debugging_reasoning(query, context)
        elif problem_type == 'design':
            return self._design_reasoning(query, context)
        elif problem_type == 'explanation':
            return self._explanation_reasoning(query, context)
        else:
            return self._general_reasoning(query, context)
    
    def _identify_problem_type(self, query: str) -> str:
        """Identifica tipo de problema"""
        query_lower = query.lower()
        
        # Padrões de identificação
        if any(word in query_lower for word in ['algoritmo', 'ordenar', 'buscar', 'complexidade']):
            return 'algorithmic'
        
        if any(word in query_lower for word in ['erro', 'bug', 'não funciona', 'problema', 'debugar']):
            return 'debugging'
        
        if any(word in query_lower for word in ['arquitetura', 'design', 'estrutura', 'organizar']):
            return 'design'
        
        if any(word in query_lower for word in ['como', 'por que', 'explique', 'o que é']):
            return 'explanation'
        
        return 'general'
    
    def _algorithmic_reasoning(self, query: str, context: List[dict]) -> Dict:
        """Raciocínio para problemas algorítmicos"""
        steps = []
        
        # Passo 1: Entender entrada/saída
        steps.append({
            'type': 'analysis',
            'content': 'Analisando entrada e saída esperada'
        })
        
        # Passo 2: Identificar abordagens possíveis
        steps.append({
            'type': 'exploration',
            'content': 'Considerando diferentes abordagens (força bruta, dividir-e-conquistar, guloso, dinâmico)'
        })
        
        # Passo 3: Avaliar complexidade
        steps.append({
            'type': 'evaluation',
            'content': 'Avaliando complexidade de tempo e espaço de cada abordagem'
        })
        
        # Passo 4: Selecionar melhor solução
        steps.append({
            'type': 'selection',
            'content': 'Selecionando abordagem mais eficiente'
        })
        
        # Busca exemplos similares no banco
        similar_solutions = self._find_similar_solutions(query)
        
        conclusion = self._synthesize_algorithmic_solution(query, similar_solutions)
        
        return {
            'steps': steps,
            'conclusion': conclusion,
            'confidence': 0.8 if similar_solutions else 0.6,
            'reasoning_type': 'algorithmic',
            'similar_solutions': similar_solutions
        }
    
    def _debugging_reasoning(self, query: str, context: List[dict]) -> Dict:
        """Raciocínio para debugging"""
        steps = []
        
        # Passo 1: Identificar sintomas
        steps.append({
            'type': 'symptom_analysis',
            'content': 'Identificando sintomas do problema'
        })
        
        # Passo 2: Formar hipóteses
        possible_causes = self._generate_bug_hypotheses(query, context)
        steps.append({
            'type': 'hypothesis_generation',
            'content': f'Possíveis causas: {", ".join(possible_causes)}'
        })
        
        # Passo 3: Priorizar hipóteses
        steps.append({
            'type': 'prioritization',
            'content': 'Priorizando causas mais prováveis'
        })
        
        # Passo 4: Sugerir verificações
        checks = self._suggest_debugging_checks(query, possible_causes)
        steps.append({
            'type': 'verification',
            'content': f'Verificações sugeridas: {checks}'
        })
        
        conclusion = self._synthesize_debug_solution(query, possible_causes)
        
        return {
            'steps': steps,
            'conclusion': conclusion,
            'confidence': 0.75,
            'reasoning_type': 'debugging',
            'hypotheses': possible_causes
        }
    
    def _design_reasoning(self, query: str, context: List[dict]) -> Dict:
        """Raciocínio para design de sistemas"""
        steps = []
        
        # Passo 1: Requisitos
        steps.append({
            'type': 'requirements',
            'content': 'Identificando requisitos funcionais e não-funcionais'
        })
        
        # Passo 2: Padrões aplicáveis
        patterns = self._identify_design_patterns(query)
        steps.append({
            'type': 'patterns',
            'content': f'Padrões de design aplicáveis: {", ".join(patterns)}'
        })
        
        # Passo 3: Trade-offs
        steps.append({
            'type': 'tradeoffs',
            'content': 'Analisando trade-offs (performance vs simplicidade, escalabilidade vs custo)'
        })
        
        # Passo 4: Arquitetura proposta
        steps.append({
            'type': 'architecture',
            'content': 'Propondo arquitetura'
        })
        
        conclusion = self._synthesize_design_solution(query, patterns)
        
        return {
            'steps': steps,
            'conclusion': conclusion,
            'confidence': 0.7,
            'reasoning_type': 'design',
            'patterns': patterns
        }
    
    def _explanation_reasoning(self, query: str, context: List[dict]) -> Dict:
        """Raciocínio para explicações"""
        steps = []
        
        # Passo 1: Extrair conceito principal
        concept = self._extract_main_concept(query)
        steps.append({
            'type': 'concept_extraction',
            'content': f'Conceito principal: {concept}'
        })
        
        # Passo 2: Buscar conhecimento
        knowledge = self._retrieve_knowledge(concept)
        steps.append({
            'type': 'knowledge_retrieval',
            'content': 'Recuperando conhecimento relacionado'
        })
        
        # Passo 3: Estruturar explicação
        steps.append({
            'type': 'structure',
            'content': 'Estruturando explicação: definição → exemplos → analogias → aplicações'
        })
        
        conclusion = self._synthesize_explanation(concept, knowledge)
        
        return {
            'steps': steps,
            'conclusion': conclusion,
            'confidence': 0.85 if knowledge else 0.5,
            'reasoning_type': 'explanation',
            'concept': concept
        }
    
    def _general_reasoning(self, query: str, context: List[dict]) -> Dict:
        """Raciocínio geral"""
        steps = []
        
        # Decomposição do problema
        sub_problems = self._decompose_problem(query)
        steps.append({
            'type': 'decomposition',
            'content': f'Dividindo em: {", ".join(sub_problems)}'
        })
        
        # Resolução de cada sub-problema
        for sub in sub_problems:
            steps.append({
                'type': 'sub_solution',
                'content': f'Resolvendo: {sub}'
            })
        
        # Síntese
        steps.append({
            'type': 'synthesis',
            'content': 'Combinando soluções parciais'
        })
        
        conclusion = "Solução geral baseada na decomposição do problema"
        
        return {
            'steps': steps,
            'conclusion': conclusion,
            'confidence': 0.65,
            'reasoning_type': 'general'
        }
    
    def _find_similar_solutions(self, query: str) -> List[dict]:
        """Busca soluções similares no banco"""
        # Simula busca vetorial (seria com embeddings reais)
        keywords = self._extract_keywords(query)
        
        # Busca no banco de conhecimento
        # (simplificado - na prática usaria embeddings)
        return []
    
    def _generate_bug_hypotheses(self, query: str, context: List[dict]) -> List[str]:
        """Gera hipóteses sobre bugs"""
        hypotheses = []
        
        query_lower = query.lower()
        
        if 'null' in query_lower or 'none' in query_lower:
            hypotheses.append('NullPointerException / Valor None não tratado')
        
        if 'index' in query_lower or 'lista' in query_lower:
            hypotheses.append('IndexError / Acesso fora dos limites')
        
        if 'tipo' in query_lower or 'type' in query_lower:
            hypotheses.append('TypeError / Incompatibilidade de tipos')
        
        if 'memory' in query_lower or 'memória' in query_lower:
            hypotheses.append('Memory leak / Uso excessivo de memória')
        
        if 'loop' in query_lower or 'laço' in query_lower:
            hypotheses.append('Loop infinito / Condição de parada incorreta')
        
        if not hypotheses:
            hypotheses = [
                'Erro de lógica',
                'Condição de borda não tratada',
                'Race condition',
                'Estado inconsistente'
            ]
        
        return hypotheses
    
    def _suggest_debugging_checks(self, query: str, hypotheses: List[str]) -> str:
        """Sugere verificações para debugging"""
        checks = []
        
        for hypothesis in hypotheses:
            if 'Null' in hypothesis:
                checks.append('Adicionar verificação if value is not None')
            elif 'Index' in hypothesis:
                checks.append('Verificar len(lista) antes de acessar índices')
            elif 'Type' in hypothesis:
                checks.append('Usar type hints e verificar tipos')
            elif 'Memory' in hypothesis:
                checks.append('Usar profiler para identificar vazamentos')
            elif 'Loop' in hypothesis:
                checks.append('Adicionar contador/timeout no loop')
        
        return ' | '.join(checks) if checks else 'Adicionar prints/debugger para rastrear fluxo'
    
    def _identify_design_patterns(self, query: str) -> List[str]:
        """Identifica padrões de design aplicáveis"""
        patterns = []
        query_lower = query.lower()
        
        if 'factory' in query_lower or 'criar objetos' in query_lower:
            patterns.append('Factory Pattern')
        
        if 'observer' in query_lower or 'notificar' in query_lower:
            patterns.append('Observer Pattern')
        
        if 'singleton' in query_lower or 'instância única' in query_lower:
            patterns.append('Singleton Pattern')
        
        if 'strategy' in query_lower or 'algoritmo' in query_lower:
            patterns.append('Strategy Pattern')
        
        if 'decorator' in query_lower or 'adicionar comportamento' in query_lower:
            patterns.append('Decorator Pattern')
        
        if not patterns:
            patterns = ['MVC', 'Repository', 'Service Layer']
        
        return patterns
    
    def _extract_main_concept(self, query: str) -> str:
        """Extrai conceito principal da query"""
        # Remove palavras auxiliares
        stopwords = {'o', 'que', 'é', 'como', 'por', 'que', 'um', 'uma', 'de', 'do', 'da'}
        words = query.lower().split()
        content_words = [w for w in words if w not in stopwords and len(w) > 3]
        
        return content_words[0] if content_words else query.split()[0]
    
    def _retrieve_knowledge(self, concept: str) -> List[dict]:
        """Recupera conhecimento sobre conceito"""
        # Busca no banco de conhecimento
        return []  # Simplificado
    
    def _decompose_problem(self, query: str) -> List[str]:
        """Decompõe problema em sub-problemas"""
        # Heurística simples: quebra por conjunções
        sub_problems = []
        
        # Split por 'e', 'também', 'além de'
        parts = re.split(r'\s+e\s+|\s+também\s+|\s+além\s+de\s+', query, flags=re.IGNORECASE)
        
        for part in parts:
            if part.strip():
                sub_problems.append(part.strip())
        
        return sub_problems if len(sub_problems) > 1 else [query]
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extrai palavras-chave"""
        # Remove stopwords e pega palavras significativas
        stopwords = {'o', 'a', 'de', 'para', 'com', 'em', 'um', 'uma', 'que', 'e', 'do', 'da'}
        words = re.findall(r'\b\w+\b', text.lower())
        keywords = [w for w in words if w not in stopwords and len(w) > 3]
        return keywords
    
    def _synthesize_algorithmic_solution(self, query: str, similar: List[dict]) -> str:
        """Sintetiza solução algorítmica"""
        if similar:
            return f"Baseado em {len(similar)} soluções similares, sugiro abordagem otimizada"
        return "Sugiro começar com implementação simples e otimizar conforme necessário"
    
    def _synthesize_debug_solution(self, query: str, hypotheses: List[str]) -> str:
        """Sintetiza solução de debug"""
        return f"Verificar primeiramente: {hypotheses[0] if hypotheses else 'lógica do código'}"
    
    def _synthesize_design_solution(self, query: str, patterns: List[str]) -> str:
        """Sintetiza solução de design"""
        if patterns:
            return f"Recomendo aplicar {patterns[0]} para resolver este problema de design"
        return "Começar com design simples e refatorar conforme crescimento"
    
    def _synthesize_explanation(self, concept: str, knowledge: List[dict]) -> str:
        """Sintetiza explicação"""
        return f"{concept.capitalize()} é um conceito fundamental em programação"
    
    def chain_of_thought(self, query: str) -> str:
        """
        Chain-of-Thought reasoning
        Raciocínio explícito passo-a-passo
        """
        reasoning = self.reason(query)
        
        # Formata raciocínio em texto
        output = "🧠 Raciocínio:\n\n"
        
        for i, step in enumerate(reasoning['steps'], 1):
            output += f"Passo {i} ({step['type']}): {step['content']}\n"
        
        output += f"\n✓ Conclusão: {reasoning['conclusion']}\n"
        output += f"Confiança: {reasoning['confidence']:.0%}\n"
        
        return output