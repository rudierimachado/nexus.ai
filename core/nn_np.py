"""
core/nn_np.py - CAMADAS NEURAIS OTIMIZADAS COM NUMPY
Implementação de alta performance para NexusAI
"""

import numpy as np
import math
from typing import List, Dict, Optional
from .tensor_np import TensorNP, randn, zeros, cross_entropy_loss, no_grad


class Module:
    """Classe base para módulos neurais"""
    
    def __init__(self):
        self._parameters = {}
        self._modules = {}
        self.training = True
    
    def parameters(self) -> List[TensorNP]:
        """Retorna todos os parâmetros treináveis"""
        params = list(self._parameters.values())
        for m in self._modules.values():
            params.extend(m.parameters())
        return params
    
    def train(self):
        """Modo treino"""
        self.training = True
        for m in self._modules.values():
            m.train()
    
    def eval(self):
        """Modo avaliação"""
        self.training = False
        for m in self._modules.values():
            m.eval()
    
    def zero_grad(self):
        """Zera gradientes de todos os parâmetros"""
        for p in self.parameters():
            p.zero_grad()
    
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class Linear(Module):
    """Camada Linear otimizada: y = xW^T + b"""
    
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Inicialização Xavier/Glorot
        std = math.sqrt(2.0 / (in_features + out_features))
        self.weight = TensorNP(
            np.random.randn(out_features, in_features).astype(np.float32) * std,
            requires_grad=True
        )
        self._parameters['weight'] = self.weight
        
        if bias:
            self.bias = TensorNP(np.zeros(out_features, dtype=np.float32), requires_grad=True)
            self._parameters['bias'] = self.bias
        else:
            self.bias = None
    
    def forward(self, x: TensorNP) -> TensorNP:
        # x @ W^T + b
        out = x @ self.weight.T
        if self.bias is not None:
            out = out + self.bias
        return out


class Embedding(Module):
    """Embedding layer otimizado"""
    
    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        
        # Inicialização normal
        self.weight = TensorNP(
            np.random.randn(vocab_size, embed_dim).astype(np.float32) * 0.02,
            requires_grad=True
        )
        self._parameters['weight'] = self.weight
    
    def forward(self, indices) -> TensorNP:
        """
        indices: lista ou array de índices
        retorna: (len(indices), embed_dim)
        """
        if isinstance(indices, TensorNP):
            indices = indices.data.astype(np.int64)
        else:
            indices = np.array(indices, dtype=np.int64)
        
        # Lookup direto (muito rápido com NumPy)
        embeddings = self.weight.data[indices]
        result = TensorNP(embeddings, requires_grad=self.weight.requires_grad)
        result._prev = {self.weight}
        result._indices = indices
        
        def _backward():
            if self.weight.requires_grad:
                if self.weight.grad is None:
                    self.weight.grad = np.zeros_like(self.weight.data)
                np.add.at(self.weight.grad, indices, result.grad)
        
        result._backward = _backward
        return result


class LayerNorm(Module):
    """Layer Normalization otimizado"""
    
    def __init__(self, normalized_shape: int, eps: float = 1e-5):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        
        self.gamma = TensorNP(np.ones(normalized_shape, dtype=np.float32), requires_grad=True)
        self.beta = TensorNP(np.zeros(normalized_shape, dtype=np.float32), requires_grad=True)
        
        self._parameters['gamma'] = self.gamma
        self._parameters['beta'] = self.beta
    
    def forward(self, x: TensorNP) -> TensorNP:
        return x.layer_norm(self.gamma, self.beta, self.eps)


class MultiHeadAttention(Module):
    """Multi-Head Self-Attention otimizado"""
    
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim deve ser divisível por num_heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.dropout_p = dropout
        
        # Projeções combinadas para Q, K, V (mais eficiente)
        self.qkv_proj = Linear(embed_dim, 3 * embed_dim)
        self.out_proj = Linear(embed_dim, embed_dim)
        
        self._modules['qkv_proj'] = self.qkv_proj
        self._modules['out_proj'] = self.out_proj
    
    def forward(self, x: TensorNP, mask: Optional[np.ndarray] = None) -> TensorNP:
        """
        x: (seq_len, embed_dim)
        mask: (seq_len, seq_len) - máscara causal
        """
        seq_len = x.shape[0]
        
        # Projeção QKV combinada
        qkv = self.qkv_proj(x)  # (seq_len, 3 * embed_dim)
        
        # Split em Q, K, V
        qkv_data = qkv.data.reshape(seq_len, 3, self.num_heads, self.head_dim)
        qkv_data = qkv_data.transpose(1, 2, 0, 3)  # (3, num_heads, seq_len, head_dim)
        q, k, v = qkv_data[0], qkv_data[1], qkv_data[2]
        
        # Attention scores: (num_heads, seq_len, seq_len)
        scores = np.matmul(q, k.transpose(0, 2, 1)) * self.scale
        
        # Máscara causal
        if mask is not None:
            scores = np.where(mask == 0, -1e9, scores)
        
        # Softmax
        scores_max = np.max(scores, axis=-1, keepdims=True)
        exp_scores = np.exp(scores - scores_max)
        attn_weights = exp_scores / (np.sum(exp_scores, axis=-1, keepdims=True) + 1e-8)
        
        # Dropout
        if self.training and self.dropout_p > 0:
            drop_mask = np.random.binomial(1, 1 - self.dropout_p, attn_weights.shape)
            attn_weights = attn_weights * drop_mask / (1 - self.dropout_p + 1e-8)
        
        # Apply attention: (num_heads, seq_len, head_dim)
        attended = np.matmul(attn_weights, v)
        
        # Reshape back: (seq_len, embed_dim)
        attended = attended.transpose(1, 0, 2).reshape(seq_len, self.embed_dim)
        
        # Projeção de saída
        out = TensorNP(attended, requires_grad=x.requires_grad)
        out = self.out_proj(out)
        
        return out


class FeedForward(Module):
    """Feed-Forward Network otimizado"""
    
    def __init__(self, embed_dim: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = Linear(embed_dim, ff_dim)
        self.fc2 = Linear(ff_dim, embed_dim)
        self.dropout_p = dropout
        
        self._modules['fc1'] = self.fc1
        self._modules['fc2'] = self.fc2
    
    def forward(self, x: TensorNP) -> TensorNP:
        # Expansão com GELU
        x = self.fc1(x)
        x = x.gelu()
        
        # Dropout
        if self.training and self.dropout_p > 0:
            drop_mask = np.random.binomial(1, 1 - self.dropout_p, x.shape)
            x = TensorNP(x.data * drop_mask / (1 - self.dropout_p + 1e-8), requires_grad=x.requires_grad)
        
        # Projeção de volta
        x = self.fc2(x)
        
        return x


class TransformerBlock(Module):
    """Bloco Transformer otimizado"""
    
    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        
        self.attention = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.ffn = FeedForward(embed_dim, ff_dim, dropout)
        self.ln1 = LayerNorm(embed_dim)
        self.ln2 = LayerNorm(embed_dim)
        self.dropout_p = dropout
        
        self._modules['attention'] = self.attention
        self._modules['ffn'] = self.ffn
        self._modules['ln1'] = self.ln1
        self._modules['ln2'] = self.ln2
    
    def forward(self, x: TensorNP, mask: Optional[np.ndarray] = None) -> TensorNP:
        # Pre-norm attention com residual
        normed = self.ln1(x)
        attended = self.attention(normed, mask)
        x = x + attended
        
        # Pre-norm FFN com residual
        normed = self.ln2(x)
        ffn_out = self.ffn(normed)
        x = x + ffn_out
        
        return x


class TransformerLM(Module):
    """
    NexusAI - Transformer Language Model Otimizado
    Modelo completo para geração de código
    """
    
    def __init__(self, config: Dict):
        super().__init__()
        
        self.vocab_size = config['vocab_size']
        self.embed_dim = config['embed_dim']
        self.num_heads = config['num_heads']
        self.num_layers = config['num_layers']
        self.max_seq_len = config['max_seq_len']
        self.ff_dim = config.get('ff_dim', 4 * self.embed_dim)
        self.dropout = config.get('dropout', 0.1)
        
        # Embeddings
        self.token_embedding = Embedding(self.vocab_size, self.embed_dim)
        self.position_embedding = Embedding(self.max_seq_len, self.embed_dim)
        
        # Transformer blocks
        self.blocks = []
        for i in range(self.num_layers):
            block = TransformerBlock(self.embed_dim, self.num_heads, self.ff_dim, self.dropout)
            self.blocks.append(block)
            self._modules[f'block_{i}'] = block
        
        # Output
        self.ln_final = LayerNorm(self.embed_dim)
        self.lm_head = Linear(self.embed_dim, self.vocab_size, bias=False)
        
        self._modules['token_embedding'] = self.token_embedding
        self._modules['position_embedding'] = self.position_embedding
        self._modules['ln_final'] = self.ln_final
        self._modules['lm_head'] = self.lm_head
        
        # Máscara causal pré-computada
        self._causal_mask = np.tril(np.ones((self.max_seq_len, self.max_seq_len)))
        
        # Info
        total_params = sum(p.data.size for p in self.parameters())
        print(f"✓ NexusAI Otimizado inicializado:")
        print(f"  - Vocabulário: {self.vocab_size:,} tokens")
        print(f"  - Embedding: {self.embed_dim} dims")
        print(f"  - Camadas: {self.num_layers}")
        print(f"  - Atenção: {self.num_heads} heads")
        print(f"  - Total parâmetros: {total_params:,}")
    
    def forward(self, input_ids, targets=None):
        """
        input_ids: lista de token ids
        targets: lista de target ids (para treino)
        """
        if isinstance(input_ids, list):
            input_ids = np.array(input_ids, dtype=np.int64)
        
        seq_len = len(input_ids)
        if seq_len > self.max_seq_len:
            input_ids = input_ids[:self.max_seq_len]
            seq_len = self.max_seq_len
        
        # Embeddings
        tok_emb = self.token_embedding(input_ids)  # (seq_len, embed_dim)
        pos_ids = np.arange(seq_len)
        pos_emb = self.position_embedding(pos_ids)  # (seq_len, embed_dim)
        
        x = tok_emb + pos_emb
        
        # Máscara causal
        mask = self._causal_mask[:seq_len, :seq_len]
        
        # Transformer blocks
        for block in self.blocks:
            x = block(x, mask)
        
        # Output
        x = self.ln_final(x)
        logits = self.lm_head(x)  # (seq_len, vocab_size)
        
        # Loss se targets fornecidos
        loss = None
        if targets is not None:
            if isinstance(targets, list):
                targets = np.array(targets, dtype=np.int64)
            loss = cross_entropy_loss(logits, targets)
        
        return logits, loss
    
    def generate(
        self,
        input_ids,
        max_new_tokens=50,
        temperature=0.8,
        top_k=40,
        return_stats: bool = False,
        eos_token_id: Optional[int] = None,
        bad_token_ids: Optional[List[int]] = None,
        repetition_penalty: float = 1.0,
        repetition_window: int = 128,
    ):
        """Gera tokens autoregressivamente"""
        was_training = bool(getattr(self, 'training', False))
        self.eval()
        
        if isinstance(input_ids, list):
            tokens = list(input_ids)
        else:
            tokens = input_ids.tolist()
        
        max_probs = []
        entropies = []

        with no_grad():
            for _ in range(max_new_tokens):
                # Trunca se muito longo
                context = tokens[-self.max_seq_len:]
                
                # Forward
                logits, _ = self.forward(context)
                
                # Pega logits do último token
                next_logits = logits.data[-1]  # (vocab_size,)

                try:
                    rp = float(repetition_penalty)
                except Exception:
                    rp = 1.0
                if rp and rp != 1.0:
                    try:
                        w = int(repetition_window)
                    except Exception:
                        w = 128
                    if w <= 0:
                        w = len(tokens)
                    recent = tokens[-min(len(tokens), w):]
                    for tid in set(recent):
                        if not isinstance(tid, int):
                            continue
                        if 0 <= tid < int(next_logits.shape[0]):
                            if next_logits[tid] > 0:
                                next_logits[tid] = next_logits[tid] / rp
                            else:
                                next_logits[tid] = next_logits[tid] * rp

                if bad_token_ids:
                    for tid in bad_token_ids:
                        try:
                            tid_i = int(tid)
                        except Exception:
                            continue
                        if 0 <= tid_i < int(next_logits.shape[0]):
                            next_logits[tid_i] = -1e9
                
                # Temperatura
                next_logits = next_logits / temperature
                
                # Top-k sampling
                if top_k > 0:
                    indices = np.argsort(next_logits)[-top_k:]
                    mask = np.ones_like(next_logits) * -1e9
                    mask[indices] = next_logits[indices]
                    next_logits = mask
                
                # Softmax
                exp_logits = np.exp(next_logits - np.max(next_logits))
                probs = exp_logits / (np.sum(exp_logits) + 1e-8)

                try:
                    pmax = float(np.max(probs))
                    max_probs.append(pmax)
                    ent = float(-np.sum(probs * np.log(probs + 1e-12)))
                    entropies.append(ent)
                except Exception:
                    pass
                
                # Sample
                next_token = np.random.choice(len(probs), p=probs)
                tokens.append(int(next_token))
                
                # Stop token (se houver)
                if eos_token_id is not None:
                    try:
                        if int(next_token) == int(eos_token_id):
                            break
                    except Exception:
                        pass

        if not return_stats:
            if was_training:
                self.train()
            return tokens

        stats = {
            'tokens_generated': int(max(0, len(tokens) - (len(input_ids) if isinstance(input_ids, list) else int(len(input_ids))))),
            'avg_max_prob': float(np.mean(max_probs)) if max_probs else 0.0,
            'avg_entropy': float(np.mean(entropies)) if entropies else 0.0,
        }
        if was_training:
            self.train()
        return tokens, stats
    
    def save(self, path: str):
        """Salva modelo"""
        import pickle
        state = {
            'config': {
                'vocab_size': self.vocab_size,
                'embed_dim': self.embed_dim,
                'num_heads': self.num_heads,
                'num_layers': self.num_layers,
                'max_seq_len': self.max_seq_len,
                'ff_dim': self.ff_dim,
                'dropout': self.dropout,
            },
            'parameters': {}
        }
        
        for name, param in self._parameters.items():
            state['parameters'][name] = param.data
        
        for mod_name, module in self._modules.items():
            for param_name, param in module._parameters.items():
                key = f"{mod_name}.{param_name}"
                state['parameters'][key] = param.data
        
        with open(path, 'wb') as f:
            pickle.dump(state, f)
        print(f"✓ Modelo salvo: {path}")
    
    def load(self, path: str):
        """Carrega modelo"""
        import pickle
        with open(path, 'rb') as f:
            state = pickle.load(f)
        
        for name, data in state['parameters'].items():
            parts = name.split('.')
            if len(parts) == 1:
                if name in self._parameters:
                    self._parameters[name].data = data
            else:
                mod_name, param_name = parts[0], '.'.join(parts[1:])
                if mod_name in self._modules:
                    if param_name in self._modules[mod_name]._parameters:
                        self._modules[mod_name]._parameters[param_name].data = data
        
        print(f"✓ Modelo carregado: {path}")
