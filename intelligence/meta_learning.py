"""
intelligence/meta_learning.py - META-APRENDIZADO
Sistema que aprende a aprender melhor
"""

import time
from typing import Dict, List
from collections import deque

class MetaLearner:
    """
    Meta-Learning: o sistema aprende sobre seu próprio aprendizado
    - Quais estratégias funcionam melhor?
    - Quando usar cada tipo de raciocínio?
    - Como melhorar a taxa de acerto?
    """
    
    def __init__(self, vector_store):
        self.vector_store = vector_store
        
        # Histórico de desempenho
        self.performance_history = deque(maxlen=1000)
        
        # Estratégias e sua eficácia
        self.strategy_performance = {
            'algorithmic': {'success': 0, 'total': 0},
            'debugging': {'success': 0, 'total': 0},
            'design': {'success': 0, 'total': 0},
            'explanation': {'success': 0, 'total': 0},
            'general': {'success': 0, 'total': 0}
        }
        
        # Métricas ao longo do tempo
        self.metrics = {
            'accuracy_trend': [],
            'response_time_trend': [],
            'user_satisfaction_trend': []
        }
        
        print("✓ Meta-Learner inicializado")
    
    def record_interaction(self, query: str, response: str, strategy_used: str,
                          was_helpful: bool, response_time: float):
        """
        Registra interação para aprender com ela
        """
        interaction = {
            'timestamp': time.time(),
            'query': query,
            'response': response,
            'strategy': strategy_used,
            'helpful': was_helpful,
            'response_time': response_time
        }
        
        self.performance_history.append(interaction)
        
        # Atualiza performance da estratégia
        self.strategy_performance[strategy_used]['total'] += 1
        if was_helpful:
            self.strategy_performance[strategy_used]['success'] += 1
        
        # Atualiza tendências
        self._update_trends()
    
    def _update_trends(self):
        """Atualiza métricas de tendência"""
        if not self.performance_history:
            return
        
        # Últimas 50 interações
        recent = list(self.performance_history)[-50:]
        
        # Acurácia
        accuracy = sum(1 for i in recent if i['helpful']) / len(recent)
        self.metrics['accuracy_trend'].append(accuracy)
        
        # Tempo de resposta médio
        avg_time = sum(i['response_time'] for i in recent) / len(recent)
        self.metrics['response_time_trend'].append(avg_time)
        
        # Satisfação (proxy: acurácia)
        self.metrics['user_satisfaction_trend'].append(accuracy)
        
        # Mantém apenas últimas 100 medições
        for key in self.metrics:
            if len(self.metrics[key]) > 100:
                self.metrics[key] = self.metrics[key][-100:]
    
    def get_best_strategy(self, query: str) -> str:
        """
        Determina melhor estratégia para usar baseado em histórico
        """
        # Analisa tipo de query
        query_type = self._classify_query(query)
        
        # Pega performance de cada estratégia
        strategies = []
        for strategy, perf in self.strategy_performance.items():
            if perf['total'] > 0:
                success_rate = perf['success'] / perf['total']
                strategies.append((strategy, success_rate))
        
        if not strategies:
            return query_type  # Fallback para classificação da query
        
        # Retorna estratégia com melhor performance
        best_strategy = max(strategies, key=lambda x: x[1])[0]
        
        # Mas considera o tipo de query também
        # Se query é claramente de um tipo, use aquele tipo
        if self._is_confident_classification(query):
            return query_type
        
        return best_strategy
    
    def _classify_query(self, query: str) -> str:
        """Classifica tipo de query"""
        query_lower = query.lower()
        
        if any(w in query_lower for w in ['algoritmo', 'ordenar', 'complexidade']):
            return 'algorithmic'
        elif any(w in query_lower for w in ['erro', 'bug', 'não funciona']):
            return 'debugging'
        elif any(w in query_lower for w in ['arquitetura', 'design', 'padrão']):
            return 'design'
        elif any(w in query_lower for w in ['como', 'que é', 'explique']):
            return 'explanation'
        else:
            return 'general'
    
    def _is_confident_classification(self, query: str) -> bool:
        """Verifica se classificação é confiante"""
        query_lower = query.lower()
        
        # Keywords muito específicas
        strong_indicators = [
            'algoritmo de', 'complexidade', 'big-o',
            'erro:', 'exception', 'traceback',
            'design pattern', 'arquitetura de',
            'o que é', 'explique o conceito'
        ]
        
        return any(indicator in query_lower for indicator in strong_indicators)
    
    def analyze_learning_progress(self) -> Dict:
        """
        Analisa progresso do aprendizado
        """
        if len(self.performance_history) < 10:
            return {'message': 'Dados insuficientes'}
        
        recent = list(self.performance_history)[-100:]
        old = list(self.performance_history)[:100]
        
        # Compara performance antiga vs recente
        recent_accuracy = sum(1 for i in recent if i['helpful']) / len(recent)
        old_accuracy = sum(1 for i in old if i['helpful']) / len(old) if old else 0
        
        improvement = recent_accuracy - old_accuracy
        
        # Analisa por estratégia
        strategy_analysis = {}
        for strategy, perf in self.strategy_performance.items():
            if perf['total'] > 0:
                strategy_analysis[strategy] = {
                    'success_rate': perf['success'] / perf['total'],
                    'total_uses': perf['total']
                }
        
        return {
            'overall_accuracy': recent_accuracy,
            'improvement': improvement,
            'trend': 'improving' if improvement > 0 else 'declining' if improvement < 0 else 'stable',
            'strategies': strategy_analysis,
            'total_interactions': len(self.performance_history)
        }
    
    def suggest_improvements(self) -> List[str]:
        """
        Sugere melhorias baseado em análise meta
        """
        suggestions = []
        analysis = self.analyze_learning_progress()
        
        if analysis.get('overall_accuracy', 0) < 0.7:
            suggestions.append("Acurácia abaixo de 70% - coletar mais exemplos de treino")
        
        # Analisa estratégias
        if 'strategies' in analysis:
            for strategy, perf in analysis['strategies'].items():
                if perf['success_rate'] < 0.6 and perf['total_uses'] > 10:
                    suggestions.append(f"Estratégia '{strategy}' com baixa performance - revisar lógica")
        
        # Analisa tendências
        if len(self.metrics['accuracy_trend']) > 20:
            recent_trend = self.metrics['accuracy_trend'][-10:]
            if all(recent_trend[i] <= recent_trend[i-1] for i in range(1, len(recent_trend))):
                suggestions.append("Acurácia em declínio - possível overfitting ou mudança de padrão")
        
        # Tempo de resposta
        if len(self.metrics['response_time_trend']) > 10:
            avg_time = sum(self.metrics['response_time_trend'][-10:]) / 10
            if avg_time > 5.0:  # 5 segundos
                suggestions.append("Tempo de resposta alto - otimizar busca ou inferência")
        
        if not suggestions:
            suggestions.append("Sistema operando bem - continuar coletando dados")
        
        return suggestions
    
    def adaptive_confidence_threshold(self) -> float:
        """
        Ajusta threshold de confiança baseado em performance
        """
        if not self.performance_history:
            return 0.7  # Default
        
        recent = list(self.performance_history)[-50:]
        accuracy = sum(1 for i in recent if i['helpful']) / len(recent)
        
        # Se acurácia alta, pode ser mais confiante (threshold menor)
        # Se acurácia baixa, seja mais conservador (threshold maior)
        
        if accuracy > 0.85:
            return 0.6
        elif accuracy > 0.75:
            return 0.7
        elif accuracy > 0.65:
            return 0.75
        else:
            return 0.8
    
    def should_use_retrieval(self, query: str, confidence: float) -> bool:
        """
        Decide se deve buscar conhecimento externo ou confiar no modelo
        """
        threshold = self.adaptive_confidence_threshold()
        
        # Se confiança abaixo do threshold, busca conhecimento
        if confidence < threshold:
            return True
        
        # Se query muito específica, sempre busca
        if len(query.split()) > 15:  # Query longa e específica
            return True
        
        # Se performance recente baixa, busca mais
        if self.metrics['accuracy_trend'] and self.metrics['accuracy_trend'][-1] < 0.7:
            return True
        
        return False
    
    def get_performance_report(self) -> str:
        """Gera relatório de performance"""
        analysis = self.analyze_learning_progress()
        
        report = "📊 Relatório de Performance Meta-Learning\n"
        report += "=" * 50 + "\n\n"
        
        if 'overall_accuracy' in analysis:
            report += f"Acurácia Geral: {analysis['overall_accuracy']:.1%}\n"
            report += f"Tendência: {analysis['trend']}\n"
            report += f"Total de Interações: {analysis['total_interactions']}\n\n"
        
        if 'strategies' in analysis:
            report += "Performance por Estratégia:\n"
            for strategy, perf in analysis['strategies'].items():
                report += f"  {strategy}: {perf['success_rate']:.1%} ({perf['total_uses']} usos)\n"
            report += "\n"
        
        suggestions = self.suggest_improvements()
        report += "Sugestões de Melhoria:\n"
        for i, suggestion in enumerate(suggestions, 1):
            report += f"  {i}. {suggestion}\n"
        
        return report