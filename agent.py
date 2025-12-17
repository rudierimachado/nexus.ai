"""
agent.py - AGENTE PRINCIPAL
Orquestra todos os componentes do sistema
"""

import time
from typing import Dict, List, Optional
from core.tensor import Tensor
from model.transformer import TransformerLM
from model.tokenizer import BPETokenizer
from memory.vector_store import VectorStore
from intelligence.reasoning import ReasoningEngine
from intelligence.pattern_discovery import PatternDiscovery
from intelligence.meta_learning import MetaLearner
from intelligence.code_understanding import CodeUnderstanding

class CodeMindAgent:
    """
    Agente Principal - Inteligência Artificial para Programação
    
    Combina:
    - Modelo neural (Transformer)
    - Memória de longo prazo (Vector Store)
    - Raciocínio simbólico (Reasoning Engine)
    - Aprendizado contínuo (Meta-Learning)
    - Compreensão de código (Code Understanding)
    """
    
    def __init__(self, config: Dict):
        self.config = config
        
        print("\n🚀 Inicializando CodeMind Agent...")
        print("=" * 60)
        
        # Componentes principais
        self.tokenizer = None
        self.model = None
        self.vector_store = VectorStore(config.get('db_path', 'memory/codemind.db'))
        self.reasoning = ReasoningEngine(self.vector_store)
        self.pattern_discovery = PatternDiscovery(self.vector_store)
        self.meta_learner = MetaLearner(self.vector_store)
        self.code_understanding = CodeUnderstanding()
        
        # Estado
        self.training_mode = False
        self.conversation_history = []
        
        print("=" * 60)
        print("✓ CodeMind Agent pronto!\n")
    
    def load_model(self, model_path: str, tokenizer_path: str):
        """Carrega modelo e tokenizador"""
        print("📦 Carregando modelo...")
        
        # Tokenizer
        self.tokenizer = BPETokenizer(vocab_size=self.config['vocab_size'])
        self.tokenizer.load(tokenizer_path)
        
        # Model
        self.model = TransformerLM(self.config)
        self.model.load(model_path)
        self.model.eval()
        
        print("✓ Modelo carregado\n")
    
    def query(self, user_input: str, use_reasoning=True, use_retrieval=True) -> Dict:
        """
        Processa query do usuário
        
        Args:
            user_input: pergunta/comando do usuário
            use_reasoning: usar motor de raciocínio
            use_retrieval: buscar no banco de conhecimento
        
        Returns:
            {
                'response': str,
                'confidence': float,
                'reasoning_steps': [...],
                'sources': [...],
                'suggestions': [...]
            }
        """
        start_time = time.time()
        
        print(f"\n💭 Processando: {user_input[:80]}...")
        
        result = {
            'query': user_input,
            'response': '',
            'confidence': 0.0,
            'reasoning_steps': [],
            'sources': [],
            'suggestions': [],
            'time_taken': 0.0
        }
        
        # 1. ANÁLISE INICIAL
        query_analysis = self._analyze_query(user_input)
        result['query_type'] = query_analysis['type']
        
        # 2. RACIOCÍNIO (se habilitado)
        reasoning_result = None
        if use_reasoning:
            reasoning_result = self.reasoning.reason(user_input)
            result['reasoning_steps'] = reasoning_result['steps']
            result['confidence'] = reasoning_result['confidence']
        
        # 3. BUSCA NO CONHECIMENTO (se habilitado)
        context = []
        if use_retrieval:
            # Cria embedding da query (simplificado - deveria usar modelo de embedding)
            query_embedding = self._create_simple_embedding(user_input)
            
            # Busca conhecimento relevante
            similar = self.vector_store.search(query_embedding, top_k=3)
            
            for score, id, content, confidence in similar:
                context.append({
                    'content': content,
                    'score': score,
                    'id': id
                })
            
            result['sources'] = context
        
        # 4. VERIFICA PADRÕES CONHECIDOS
        pattern = self.pattern_discovery.find_matching_pattern(user_input)
        if pattern:
            print(f"   📊 Padrão identificado: {pattern['trigger_words'][:3]}")
            # Usa template do padrão
            if 'template' in pattern and pattern['template']:
                result['response'] = f"# Baseado em padrão aprendido:\n{pattern['template']}"
                result['confidence'] = 0.85
                result['pattern_used'] = True
                
                # Registra uso do padrão
                self.meta_learner.record_interaction(
                    user_input, result['response'], 'pattern', 
                    True, time.time() - start_time
                )
                
                result['time_taken'] = time.time() - start_time
                return result
        
        # 5. GERAÇÃO COM MODELO (se carregado)
        if self.model and self.tokenizer:
            # Prepara contexto
            context_text = ""
            if context:
                context_text = "\n".join([c['content'] for c in context[:2]])
                context_text = f"Contexto:\n{context_text}\n\n"
            
            # Prepara prompt
            prompt = f"{context_text}Pergunta: {user_input}\nResposta:"
            
            # Tokeniza
            prompt_ids = self.tokenizer.encode(prompt)
            
            # Gera resposta
            generated_ids = self.model.generate(
                prompt_ids,
                max_new_tokens=200,
                temperature=0.7,
                top_k=50
            )
            
            # Decodifica
            response = self.tokenizer.decode(generated_ids[len(prompt_ids):])
            result['response'] = response
            
            if not reasoning_result:
                result['confidence'] = 0.7
        
        else:
            # Fallback: usa raciocínio simbólico puro
            if reasoning_result:
                result['response'] = reasoning_result['conclusion']
            else:
                result['response'] = "Modelo não carregado. Carregue o modelo primeiro com agent.load_model()"
        
        # 6. ANÁLISE DE CÓDIGO (se houver código na resposta)
        if 'def ' in result['response'] or 'class ' in result['response']:
            code_analysis = self.code_understanding.analyze_code(result['response'])
            result['code_analysis'] = code_analysis
            result['suggestions'] = code_analysis.get('suggestions', [])
        
        # 7. META-LEARNING
        strategy_used = reasoning_result['reasoning_type'] if reasoning_result else 'direct'
        
        # Salva interação
        self.conversation_history.append({
            'query': user_input,
            'response': result['response'],
            'timestamp': time.time()
        })
        
        result['time_taken'] = time.time() - start_time
        print(f"✓ Resposta gerada em {result['time_taken']:.2f}s")
        
        return result
    
    def _analyze_query(self, query: str) -> Dict:
        """Analisa tipo e características da query"""
        query_lower = query.lower()
        
        analysis = {
            'type': 'general',
            'is_code_request': False,
            'is_explanation': False,
            'is_debugging': False,
            'language': None
        }
        
        # Detecta tipo
        if any(word in query_lower for word in ['crie', 'faça', 'gere', 'escreva', 'implemente']):
            analysis['type'] = 'code_generation'
            analysis['is_code_request'] = True
        
        elif any(word in query_lower for word in ['explique', 'o que é', 'como funciona']):
            analysis['type'] = 'explanation'
            analysis['is_explanation'] = True
        
        elif any(word in query_lower for word in ['erro', 'bug', 'problema', 'não funciona']):
            analysis['type'] = 'debugging'
            analysis['is_debugging'] = True
        
        elif any(word in query_lower for word in ['otimize', 'melhore', 'refatore']):
            analysis['type'] = 'optimization'
        
        # Detecta linguagem
        languages = ['python', 'javascript', 'java', 'c++', 'go', 'rust']
        for lang in languages:
            if lang in query_lower:
                analysis['language'] = lang
                break
        
        return analysis
    
    def _create_simple_embedding(self, text: str) -> List[float]:
        """
        Cria embedding simples (TF-IDF like)
        Em produção, usar modelo de embedding real
        """
        import math
        
        # Tokeniza
        words = text.lower().split()
        
        # Vocabulário fixo simplificado (384 dims)
        vocab_size = 384
        embedding = [0.0] * vocab_size
        
        # Hash cada palavra para uma dimensão
        for word in words:
            idx = hash(word) % vocab_size
            embedding[idx] += 1.0
        
        # Normaliza
        norm = math.sqrt(sum(x * x for x in embedding))
        if norm > 0:
            embedding = [x / norm for x in embedding]
        
        return embedding
    
    def feedback(self, helpful: bool, last_query_idx=-1):
        """
        Registra feedback do usuário
        
        Args:
            helpful: True se a resposta foi útil
            last_query_idx: índice da interação (-1 = última)
        """
        if not self.conversation_history:
            print("⚠️  Nenhuma conversa para dar feedback")
            return
        
        interaction = self.conversation_history[last_query_idx]
        
        # Salva no banco
        self.vector_store.add_feedback(
            interaction['query'],
            interaction['response'],
            helpful
        )
        
        # Atualiza confiança de fontes usadas
        # (simplificado - em produção, rastrear quais fontes foram usadas)
        
        # Meta-learning
        self.meta_learner.record_interaction(
            interaction['query'],
            interaction['response'],
            'general',
            helpful,
            0.0  # Tempo não rastreado no histórico
        )
        
        status = "👍 Positivo" if helpful else "👎 Negativo"
        print(f"✓ Feedback registrado: {status}")
        
        # Aprende com feedback acumulado
        if helpful and len(self.conversation_history) % 10 == 0:
            print("   🧠 Aprendendo com feedback acumulado...")
            self.pattern_discovery.discover_from_feedback()
    
    def add_knowledge(self, code: str, explanation: str, 
                     language: str = 'python', tags: List[str] = None):
        """
        Adiciona conhecimento ao sistema manualmente
        """
        # Adiciona ao banco
        knowledge_id = self.vector_store.add_knowledge(
            type='code_example',
            code=code,
            explanation=explanation,
            language=language,
            tags=tags
        )
        
        # Cria embedding e adiciona
        combined_text = f"{explanation} {code}"
        embedding = self._create_simple_embedding(combined_text)
        
        self.vector_store.add_embedding(
            content=code,
            vector=embedding,
            metadata={'explanation': explanation, 'language': language}
        )
        
        print(f"✓ Conhecimento adicionado (ID: {knowledge_id})")
    
    def analyze_code(self, code: str) -> Dict:
        """
        Analisa código fornecido
        """
        return self.code_understanding.analyze_code(code)
    
    def explain_code(self, code: str) -> str:
        """
        Explica o que um código faz
        """
        analysis = self.code_understanding.analyze_code(code)
        
        explanation = f"📊 Análise do Código:\n\n"
        explanation += f"Funcionalidade: {analysis['understanding']}\n\n"
        
        if analysis['structure']['functions']:
            explanation += f"Funções: {len(analysis['structure']['functions'])}\n"
            for func in analysis['structure']['functions'][:3]:
                explanation += f"  - {func['name']}({', '.join(func['args'])})\n"
        
        explanation += f"\nComplexidade: {analysis['complexity']['rating']}\n"
        explanation += f"Complexidade Ciclomática: {analysis['complexity']['cyclomatic']}\n"
        
        if analysis['suggestions']:
            explanation += f"\n💡 Sugestões:\n"
            for i, suggestion in enumerate(analysis['suggestions'][:3], 1):
                explanation += f"{i}. {suggestion}\n"
        
        return explanation
    
    def get_statistics(self) -> Dict:
        """Retorna estatísticas do sistema"""
        stats = self.vector_store.get_stats()
        
        meta_report = self.meta_learner.analyze_learning_progress()
        
        return {
            'database': stats,
            'meta_learning': meta_report,
            'conversations': len(self.conversation_history)
        }
    
    def generate_report(self) -> str:
        """Gera relatório completo do sistema"""
        stats = self.get_statistics()
        
        report = "\n" + "=" * 60 + "\n"
        report += "📊 RELATÓRIO CODEMIND\n"
        report += "=" * 60 + "\n\n"
        
        report += "💾 Banco de Conhecimento:\n"
        report += f"  - Embeddings: {stats['database']['embeddings']:,}\n"
        report += f"  - Conhecimento estruturado: {stats['database']['knowledge']:,}\n"
        report += f"  - Padrões descobertos: {stats['database']['patterns']:,}\n"
        report += f"  - Feedback positivo: {stats['database']['positive_feedback']:,}\n"
        report += f"  - Confiança média: {stats['database']['avg_confidence']:.1%}\n\n"
        
        if 'overall_accuracy' in stats['meta_learning']:
            report += "🧠 Meta-Learning:\n"
            report += f"  - Acurácia: {stats['meta_learning']['overall_accuracy']:.1%}\n"
            report += f"  - Tendência: {stats['meta_learning']['trend']}\n"
            report += f"  - Interações: {stats['meta_learning']['total_interactions']:,}\n\n"
        
        report += f"💬 Conversas: {stats['conversations']}\n"
        
        report += "\n" + self.meta_learner.get_performance_report()
        
        return report
    
    def save_state(self, path: str):
        """Salva estado completo do agente"""
        import pickle
        
        state = {
            'config': self.config,
            'conversation_history': self.conversation_history,
            'discovered_patterns': self.pattern_discovery.discovered_patterns,
        }
        
        with open(path, 'wb') as f:
            pickle.dump(state, f)
        
        print(f"✓ Estado salvo: {path}")
    
    def load_state(self, path: str):
        """Carrega estado do agente"""
        import pickle
        
        with open(path, 'rb') as f:
            state = pickle.load(f)
        
        self.config = state['config']
        self.conversation_history = state['conversation_history']
        self.pattern_discovery.discovered_patterns = state['discovered_patterns']
        
        print(f"✓ Estado carregado: {path}")