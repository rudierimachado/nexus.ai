"""
memory/vector_store.py - BANCO VETORIAL PRÓPRIO
Sistema de memória de longo prazo com busca semântica
"""

import sqlite3
import math
import pickle
from typing import List, Tuple

class VectorStore:
    """
    Banco de dados vetorial próprio
    SQLite + busca por similaridade cosseno
    """
    
    def __init__(self, db_path='memory/codemind.db'):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.cursor = self.conn.cursor()
        self._setup_tables()
        
        print(f"✓ Vector Store inicializado: {db_path}")
    
    def _setup_tables(self):
        """Cria estrutura do banco"""
        
        # Tabela principal de embeddings
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                vector BLOB NOT NULL,
                metadata TEXT,
                confidence REAL DEFAULT 0.5,
                usage_count INTEGER DEFAULT 0,
                success_rate REAL DEFAULT 0.0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_used TIMESTAMP
            )
        ''')
        
        # Tabela de conhecimento estruturado
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS knowledge (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                type TEXT NOT NULL,
                code TEXT,
                explanation TEXT,
                language TEXT,
                tags TEXT,
                confidence REAL DEFAULT 0.5,
                times_used INTEGER DEFAULT 0,
                success_rate REAL DEFAULT 0.0
            )
        ''')
        
        # Tabela de padrões descobertos
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS patterns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pattern_key TEXT UNIQUE,
                pattern_data TEXT,
                occurrences INTEGER DEFAULT 1,
                effectiveness REAL DEFAULT 0.5,
                last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Tabela de feedback/aprendizado
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT,
                response TEXT,
                was_helpful BOOLEAN,
                context TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Tabela de relacionamentos (grafo)
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS relationships (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_id INTEGER,
                target_id INTEGER,
                relation_type TEXT,
                strength REAL DEFAULT 0.5,
                FOREIGN KEY (source_id) REFERENCES knowledge(id),
                FOREIGN KEY (target_id) REFERENCES knowledge(id)
            )
        ''')
        
        # Índices para velocidade
        self.cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_confidence 
            ON embeddings(confidence DESC)
        ''')
        
        self.cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_usage 
            ON embeddings(usage_count DESC)
        ''')
        
        self.cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_patterns 
            ON patterns(effectiveness DESC, occurrences DESC)
        ''')
        
        self.conn.commit()
    
    def add_embedding(self, content: str, vector: list, metadata=None) -> int:
        """
        Adiciona embedding ao banco
        
        Returns:
            ID do embedding inserido
        """
        vector_blob = pickle.dumps(vector)
        metadata_str = str(metadata) if metadata else None
        
        self.cursor.execute('''
            INSERT INTO embeddings (content, vector, metadata)
            VALUES (?, ?, ?)
        ''', (content, vector_blob, metadata_str))
        
        self.conn.commit()
        return self.cursor.lastrowid
    
    def search(self, query_vector: list, top_k=5, min_confidence=0.0) -> List[Tuple]:
        """
        Busca por similaridade cosseno
        
        Returns:
            Lista de (similarity, id, content, confidence)
        """
        self.cursor.execute('''
            SELECT id, content, vector, confidence, usage_count
            FROM embeddings
            WHERE confidence >= ?
        ''', (min_confidence,))
        
        results = []
        for row in self.cursor.fetchall():
            id, content, vector_blob, confidence, usage_count = row
            vector = pickle.loads(vector_blob)
            
            # Similaridade cosseno
            similarity = self._cosine_similarity(query_vector, vector)
            
            # Pontuação combinada (similaridade + confiança + uso)
            score = similarity * 0.7 + confidence * 0.2 + min(usage_count / 100, 0.1)
            
            results.append((score, id, content, confidence))
        
        # Ordena e retorna top-k
        results.sort(reverse=True, key=lambda x: x[0])
        return results[:top_k]
    
    def _cosine_similarity(self, a: list, b: list) -> float:
        """Calcula similaridade cosseno"""
        if len(a) != len(b):
            return 0.0
        
        dot_product = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        
        return dot_product / (norm_a * norm_b)
    
    def add_knowledge(self, type: str, code: str, explanation: str, 
                     language: str = None, tags: list = None) -> int:
        """Adiciona conhecimento estruturado"""
        tags_str = ','.join(tags) if tags else None
        
        self.cursor.execute('''
            INSERT INTO knowledge (type, code, explanation, language, tags)
            VALUES (?, ?, ?, ?, ?)
        ''', (type, code, explanation, language, tags_str))
        
        self.conn.commit()
        return self.cursor.lastrowid
    
    def update_confidence(self, id: int, helpful: bool):
        """Atualiza confiança baseado em feedback"""
        delta = 0.05 if helpful else -0.03
        
        self.cursor.execute('''
            UPDATE embeddings
            SET confidence = CAST(MIN(MAX(confidence + ?, 0.0), 1.0) AS REAL),
                usage_count = usage_count + 1,
                success_rate = CASE 
                    WHEN ? THEN (success_rate * usage_count + 1.0) / (usage_count + 1)
                    ELSE (success_rate * usage_count) / (usage_count + 1)
                END,
                last_used = CURRENT_TIMESTAMP
            WHERE id = ?
        ''', (delta, helpful, id))
        
        self.conn.commit()
    
    def add_feedback(self, query: str, response: str, helpful: bool, context=None):
        """Registra feedback para aprendizado"""
        context_str = str(context) if context else None
        
        self.cursor.execute('''
            INSERT INTO feedback (query, response, was_helpful, context)
            VALUES (?, ?, ?, ?)
        ''', (query, response, helpful, context_str))
        
        self.conn.commit()
    
    def get_positive_feedback(self, limit=100) -> List[dict]:
        """Pega casos de sucesso para aprender padrões"""
        self.cursor.execute('''
            SELECT query, response, context
            FROM feedback
            WHERE was_helpful = 1
            ORDER BY timestamp DESC
            LIMIT ?
        ''', (limit,))
        
        results = []
        for row in self.cursor.fetchall():
            results.append({
                'query': row[0],
                'response': row[1],
                'context': row[2]
            })
        
        return results
    
    def add_pattern(self, pattern_key: str, pattern_data: dict):
        """Adiciona ou atualiza padrão descoberto"""
        pattern_json = str(pattern_data)
        
        self.cursor.execute('''
            INSERT INTO patterns (pattern_key, pattern_data, occurrences)
            VALUES (?, ?, 1)
            ON CONFLICT(pattern_key) DO UPDATE SET
                occurrences = occurrences + 1,
                last_seen = CURRENT_TIMESTAMP
        ''', (pattern_key, pattern_json))
        
        self.conn.commit()
    
    def get_patterns(self, min_occurrences=3, limit=50) -> List[dict]:
        """Retorna padrões mais relevantes"""
        self.cursor.execute('''
            SELECT pattern_key, pattern_data, occurrences, effectiveness
            FROM patterns
            WHERE occurrences >= ?
            ORDER BY effectiveness DESC, occurrences DESC
            LIMIT ?
        ''', (min_occurrences, limit))
        
        results = []
        for row in self.cursor.fetchall():
            results.append({
                'key': row[0],
                'data': eval(row[1]),  # Reconstrói dict
                'occurrences': row[2],
                'effectiveness': row[3]
            })
        
        return results
    
    def add_relationship(self, source_id: int, target_id: int, 
                        relation_type: str, strength=0.5):
        """Adiciona relação entre conhecimentos"""
        self.cursor.execute('''
            INSERT INTO relationships (source_id, target_id, relation_type, strength)
            VALUES (?, ?, ?, ?)
        ''', (source_id, target_id, relation_type, strength))
        
        self.conn.commit()
    
    def get_related(self, knowledge_id: int, limit=5) -> List[dict]:
        """Pega conhecimentos relacionados"""
        self.cursor.execute('''
            SELECT k.id, k.code, k.explanation, r.relation_type, r.strength
            FROM relationships r
            JOIN knowledge k ON r.target_id = k.id
            WHERE r.source_id = ?
            ORDER BY r.strength DESC
            LIMIT ?
        ''', (knowledge_id, limit))
        
        results = []
        for row in self.cursor.fetchall():
            results.append({
                'id': row[0],
                'code': row[1],
                'explanation': row[2],
                'relation': row[3],
                'strength': row[4]
            })
        
        return results
    
    def get_stats(self) -> dict:
        """Estatísticas do banco"""
        stats = {}
        
        self.cursor.execute('SELECT COUNT(*) FROM embeddings')
        stats['embeddings'] = self.cursor.fetchone()[0]
        
        self.cursor.execute('SELECT COUNT(*) FROM knowledge')
        stats['knowledge'] = self.cursor.fetchone()[0]
        
        self.cursor.execute('SELECT COUNT(*) FROM patterns')
        stats['patterns'] = self.cursor.fetchone()[0]
        
        self.cursor.execute('SELECT COUNT(*) FROM feedback WHERE was_helpful = 1')
        stats['positive_feedback'] = self.cursor.fetchone()[0]
        
        self.cursor.execute('SELECT AVG(confidence) FROM embeddings')
        stats['avg_confidence'] = self.cursor.fetchone()[0] or 0.0
        
        return stats
    
    def close(self):
        """Fecha conexão"""
        self.conn.close()