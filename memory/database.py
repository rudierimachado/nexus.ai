# memory/database.py - BANCO PRÓPRIO

import sqlite3
import pickle
import mmap

class VectorStore:
    """
    Sistema de vetores PRÓPRIO
    SQLite + mmap para velocidade
    """
    
    def __init__(self, db_path='memory.db'):
        self.conn = sqlite3.connect(db_path)
        self.cursor = self.conn.cursor()
        self._setup()
    
    def _setup(self):
        """Cria tabelas"""
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS embeddings (
                id INTEGER PRIMARY KEY,
                content TEXT,
                vector BLOB,
                metadata TEXT
            )
        ''')
        
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS knowledge (
                id INTEGER PRIMARY KEY,
                code TEXT,
                explanation TEXT,
                confidence REAL,
                uses INTEGER DEFAULT 0
            )
        ''')
        
        self.conn.commit()
    
    def add_embedding(self, content: str, vector: list):
        """Adiciona embedding"""
        vector_blob = pickle.dumps(vector)
        self.cursor.execute(
            'INSERT INTO embeddings (content, vector) VALUES (?, ?)',
            (content, vector_blob)
        )
        self.conn.commit()
    
    def search(self, query_vector: list, top_k=5):
        """Busca por similaridade (cosine)"""
        self.cursor.execute('SELECT id, content, vector FROM embeddings')
        
        results = []
        for row in self.cursor.fetchall():
            id, content, vector_blob = row
            vector = pickle.loads(vector_blob)
            
            # Similaridade cosseno
            similarity = self._cosine_similarity(query_vector, vector)
            results.append((similarity, content))
        
        # Top K
        results.sort(reverse=True)
        return results[:top_k]
    
    def _cosine_similarity(self, a, b):
        """Similaridade cosseno"""
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        return dot / (norm_a * norm_b + 1e-10)