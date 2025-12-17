"""
core/nn.py - CAMADAS NEURAIS
Implementação completa de camadas para Transformer
"""

import math
import random
from .tensor import Tensor, matmul
from .math_ops import relu, gelu, softmax, layer_norm, dropout

class Module:
    """Classe base para módulos neurais"""
    
    def __init__(self):
        self._parameters = {}
        self._modules = {}
        self.training = True
    
    def parameters(self):
        """Retorna todos os parâmetros"""
        params = []
        for p in self._parameters.values():
            params.append(p)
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
        """Zera gradientes"""
        for p in self.parameters():
            p.zero_grad()
    
    def save(self, path):
        """Salva parâmetros"""
        import pickle
        state = {}
        for name, param in self._parameters.items():
            state[name] = {
                'data': param.data,
                'shape': param.shape,
                'dtype': param.dtype
            }
        with open(path, 'wb') as f:
            pickle.dump(state, f)
    
    def load(self, path):
        """Carrega parâmetros"""
        import pickle
        with open(path, 'rb') as f:
            state = pickle.load(f)
        for name, param_state in state.items():
            param = Tensor(param_state['data'], requires_grad=True, dtype=param_state['dtype'])
            param.shape = param_state['shape']
            self._parameters[name] = param


class Linear(Module):
    """
    Camada Linear: y = xW^T + b
    """
    
    def __init__(self, in_features: int, out_features: int, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Inicialização Kaiming (melhor para ReLU/GELU)
        std = math.sqrt(2.0 / in_features)
        
        # Weight: (out_features, in_features)
        weight_data = []
        for _ in range(out_features * in_features):
            weight_data.append(random.gauss(0, std))
        
        self.weight = Tensor(weight_data, requires_grad=True)
        self.weight.shape = (out_features, in_features)
        self._parameters['weight'] = self.weight
        
        # Bias
        if bias:
            self.bias = Tensor([0.0] * out_features, requires_grad=True)
            self._parameters['bias'] = self.bias
        else:
            self.bias = None
    
    def forward(self, x: Tensor) -> Tensor:
        """Forward pass"""
        # x: (batch, in_features) ou (in_features,)
        # weight: (out_features, in_features)
        # output: (batch, out_features)
        
        out = x @ self.weight.transpose()
        
        if self.bias is not None:
            # Broadcast bias para cada linha do output
            if len(out.shape) == 2:
                # out: (batch, out_features), bias: (out_features,)
                result_data = []
                batch_size, out_features = out.shape
                for i in range(batch_size):
                    for j in range(out_features):
                        idx = i * out_features + j
                        result_data.append(out.data[idx] + self.bias.data[j])
                out = Tensor(result_data, requires_grad=True)
                out.shape = (batch_size, out_features)
            else:
                out = out + self.bias
        
        return out
    
    def __call__(self, x):
        return self.forward(x)


class Embedding(Module):
    """
    Embedding layer: converte índices em vetores densos
    """
    
    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        
        # Inicialização normal
        std = 0.02
        embed_data = []
        for _ in range(vocab_size * embed_dim):
            embed_data.append(random.gauss(0, std))
        
        self.weight = Tensor(embed_data, requires_grad=True)
        self.weight.shape = (vocab_size, embed_dim)
        self._parameters['weight'] = self.weight
    
    def forward(self, indices: list) -> Tensor:
        """
        indices: lista de índices [batch_size] ou [batch_size, seq_len]
        retorna: embeddings [batch_size, embed_dim] ou [batch_size, seq_len, embed_dim]
        """
        if isinstance(indices, int):
            indices = [indices]
        
        result_data = []
        for idx in indices:
            start = idx * self.embed_dim
            end = start + self.embed_dim
            result_data.extend(self.weight.data[start:end])
        
        out = Tensor(result_data, requires_grad=True)
        out.shape = (len(indices), self.embed_dim)
        return out
    
    def __call__(self, indices):
        return self.forward(indices)


class LayerNorm(Module):
    """
    Layer Normalization
    """
    
    def __init__(self, normalized_shape: int, eps=1e-5):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        
        # Parâmetros aprendíveis
        self.gamma = Tensor([1.0] * normalized_shape, requires_grad=True)
        self.beta = Tensor([0.0] * normalized_shape, requires_grad=True)
        
        self._parameters['gamma'] = self.gamma
        self._parameters['beta'] = self.beta
    
    def forward(self, x: Tensor) -> Tensor:
        """Normaliza última dimensão"""
        # Calcula média e desvio padrão
        n = len(x.data)
        mean = sum(x.data) / n
        
        variance = sum((val - mean) ** 2 for val in x.data) / n
        std = math.sqrt(variance + self.eps)
        
        # Normaliza
        result_data = []
        for i, val in enumerate(x.data):
            normalized = (val - mean) / std
            # Aplica gamma e beta
            idx = i % self.normalized_shape
            result_data.append(normalized * self.gamma.data[idx] + self.beta.data[idx])
        
        out = Tensor(result_data, requires_grad=True)
        out.shape = x.shape
        return out
    
    def __call__(self, x):
        return self.forward(x)


class MultiHeadAttention(Module):
    """
    Multi-Head Self-Attention
    Componente central do Transformer
    """
    
    def __init__(self, embed_dim: int, num_heads: int, dropout=0.1):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim deve ser divisível por num_heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout_p = dropout
        
        # Projeções Q, K, V
        self.q_proj = Linear(embed_dim, embed_dim)
        self.k_proj = Linear(embed_dim, embed_dim)
        self.v_proj = Linear(embed_dim, embed_dim)
        
        # Projeção de saída
        self.out_proj = Linear(embed_dim, embed_dim)
        
        # Registra módulos
        self._modules['q_proj'] = self.q_proj
        self._modules['k_proj'] = self.k_proj
        self._modules['v_proj'] = self.v_proj
        self._modules['out_proj'] = self.out_proj
    
    def forward(self, x: Tensor, mask=None) -> Tensor:
        """
        x: (seq_len, embed_dim)
        retorna: (seq_len, embed_dim)
        """
        seq_len, embed_dim = x.shape
        
        # Projeta para Q, K, V
        Q = self.q_proj(x)  # (seq_len, embed_dim)
        K = self.k_proj(x)
        V = self.v_proj(x)
        
        # Reshape para multi-head: (seq_len, num_heads, head_dim)
        # Simplificado: processa como matriz única
        
        # Attention scores: Q @ K^T / sqrt(head_dim)
        # (seq_len, embed_dim) @ (embed_dim, seq_len) = (seq_len, seq_len)
        scores = Q @ K.transpose()
        
        # Escala
        scale = math.sqrt(self.head_dim)
        scaled_scores_data = [s / scale for s in scores.data]
        scores = Tensor(scaled_scores_data, requires_grad=True)
        scores.shape = (seq_len, seq_len)
        
        # Aplica máscara se fornecida (para causal attention)
        if mask is not None:
            large_negative = -1e9
            masked_data = []
            for i in range(seq_len):
                for j in range(seq_len):
                    idx = i * seq_len + j
                    if mask[i][j] == 0:
                        masked_data.append(large_negative)
                    else:
                        masked_data.append(scores.data[idx])
            scores = Tensor(masked_data, requires_grad=True)
            scores.shape = (seq_len, seq_len)
        
        # Softmax por linha
        attention_weights = self._softmax_2d(scores)
        
        # Dropout
        if self.training:
            attention_weights = dropout(attention_weights, self.dropout_p, training=True)
        
        # Apply attention: (seq_len, seq_len) @ (seq_len, embed_dim) = (seq_len, embed_dim)
        attended = attention_weights @ V
        
        # Projeção final
        out = self.out_proj(attended)
        
        return out
    
    def _softmax_2d(self, x: Tensor) -> Tensor:
        """Aplica softmax por linha em matriz 2D"""
        rows, cols = x.shape
        result_data = []
        
        for i in range(rows):
            # Pega linha
            row_start = i * cols
            row_end = row_start + cols
            row_data = list(x.data[row_start:row_end])
            
            # Softmax da linha
            max_val = max(row_data)
            exp_row = [math.exp(val - max_val) for val in row_data]
            sum_exp = sum(exp_row)
            softmax_row = [val / sum_exp for val in exp_row]
            
            result_data.extend(softmax_row)
        
        out = Tensor(result_data, requires_grad=True)
        out.shape = x.shape
        return out
    
    def __call__(self, x, mask=None):
        return self.forward(x, mask)


class FeedForward(Module):
    """
    Feed-Forward Network (FFN)
    Usado em cada bloco Transformer
    """
    
    def __init__(self, embed_dim: int, ff_dim: int, dropout=0.1):
        super().__init__()
        self.fc1 = Linear(embed_dim, ff_dim)
        self.fc2 = Linear(ff_dim, embed_dim)
        self.dropout_p = dropout
        
        self._modules['fc1'] = self.fc1
        self._modules['fc2'] = self.fc2
    
    def forward(self, x: Tensor) -> Tensor:
        """
        x: (seq_len, embed_dim)
        """
        # Expansão com GELU
        x = self.fc1(x)
        x = gelu(x)
        
        # Dropout
        if self.training:
            x = dropout(x, self.dropout_p, training=True)
        
        # Projeção de volta
        x = self.fc2(x)
        
        # Dropout
        if self.training:
            x = dropout(x, self.dropout_p, training=True)
        
        return x
    
    def __call__(self, x):
        return self.forward(x)


class TransformerBlock(Module):
    """
    Bloco Transformer completo
    Attention + FFN + Residual + LayerNorm
    """
    
    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int, dropout=0.1):
        super().__init__()
        
        # Multi-head attention
        self.attention = MultiHeadAttention(embed_dim, num_heads, dropout)
        
        # Feed-forward
        self.ffn = FeedForward(embed_dim, ff_dim, dropout)
        
        # Layer norms
        self.ln1 = LayerNorm(embed_dim)
        self.ln2 = LayerNorm(embed_dim)
        
        self.dropout_p = dropout
        
        # Registra módulos
        self._modules['attention'] = self.attention
        self._modules['ffn'] = self.ffn
        self._modules['ln1'] = self.ln1
        self._modules['ln2'] = self.ln2
    
    def forward(self, x: Tensor, mask=None) -> Tensor:
        """
        x: (seq_len, embed_dim)
        """
        # Attention com residual
        # Pre-norm: norm antes da atenção (mais estável)
        normed = self.ln1(x)
        attended = self.attention(normed, mask)
        
        if self.training:
            attended = dropout(attended, self.dropout_p, training=True)
        
        x = x + attended  # Residual
        
        # FFN com residual
        normed = self.ln2(x)
        ffn_out = self.ffn(normed)
        
        x = x + ffn_out  # Residual
        
        return x
    
    def __call__(self, x, mask=None):
        return self.forward(x, mask)