"""
core/math_ops.py - OPERAÇÕES MATEMÁTICAS OTIMIZADAS
Funções de ativação, softmax, etc
"""

import math
import array
from .tensor import Tensor

def relu(x: Tensor) -> Tensor:
    """
    ReLU: max(0, x)
    """
    result_data = array.array(x.dtype)
    for val in x.data:
        result_data.append(max(0.0, val))
    
    out = Tensor(result_data, requires_grad=x.requires_grad, dtype=x.dtype)
    out.shape = x.shape
    
    if out.requires_grad:
        out._prev = [x]
        out._grad_fn = 'relu'
    
    return out


def gelu(x: Tensor) -> Tensor:
    """
    GELU: Gaussian Error Linear Unit
    Usado em Transformers modernos
    GELU(x) = x * Φ(x) onde Φ é CDF da normal
    Aproximação: 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
    """
    result_data = array.array(x.dtype)
    
    for val in x.data:
        # Aproximação de GELU
        inner = math.sqrt(2.0 / math.pi) * (val + 0.044715 * val ** 3)
        result_data.append(0.5 * val * (1.0 + math.tanh(inner)))
    
    out = Tensor(result_data, requires_grad=x.requires_grad, dtype=x.dtype)
    out.shape = x.shape
    return out


def softmax(x: Tensor, axis=-1) -> Tensor:
    """
    Softmax: exp(x_i) / sum(exp(x_j))
    Numericamente estável
    """
    # Encontra máximo para estabilidade numérica
    max_val = max(x.data)
    
    # exp(x - max)
    exp_data = array.array(x.dtype)
    for val in x.data:
        exp_data.append(math.exp(val - max_val))
    
    # Soma
    sum_exp = sum(exp_data)
    
    # Normaliza
    result_data = array.array(x.dtype)
    for val in exp_data:
        result_data.append(val / sum_exp)
    
    out = Tensor(result_data, requires_grad=x.requires_grad, dtype=x.dtype)
    out.shape = x.shape
    return out


def layer_norm(x: Tensor, eps=1e-5) -> Tensor:
    """
    Layer Normalization
    """
    # Média e variância
    mean_val = sum(x.data) / len(x.data)
    
    variance = 0.0
    for val in x.data:
        variance += (val - mean_val) ** 2
    variance /= len(x.data)
    
    std = math.sqrt(variance + eps)
    
    # Normaliza
    result_data = array.array(x.dtype)
    for val in x.data:
        result_data.append((val - mean_val) / std)
    
    out = Tensor(result_data, requires_grad=x.requires_grad, dtype=x.dtype)
    out.shape = x.shape
    return out


def dropout(x: Tensor, p=0.1, training=True) -> Tensor:
    """
    Dropout: zera elementos aleatoriamente
    """
    if not training or p == 0:
        return x
    
    import random
    
    result_data = array.array(x.dtype)
    scale = 1.0 / (1.0 - p)
    
    for val in x.data:
        if random.random() > p:
            result_data.append(val * scale)
        else:
            result_data.append(0.0)
    
    out = Tensor(result_data, requires_grad=x.requires_grad, dtype=x.dtype)
    out.shape = x.shape
    return out


def cross_entropy_loss(predictions: Tensor, targets: Tensor) -> Tensor:
    """
    Cross-entropy loss
    """
    loss = 0.0
    n = len(predictions.data)
    
    for i in range(n):
        # -log(p) onde p é a probabilidade da classe correta
        pred = max(predictions.data[i], 1e-10)  # Evita log(0)
        target = targets.data[i]
        loss -= target * math.log(pred)
    
    return Tensor([loss / n], requires_grad=predictions.requires_grad)


def embedding_lookup(embedding_table: Tensor, indices: list) -> Tensor:
    """
    Busca embeddings por índices
    """
    vocab_size, embed_dim = embedding_table.shape
    
    result_data = array.array(embedding_table.dtype)
    for idx in indices:
        start = idx * embed_dim
        end = start + embed_dim
        result_data.extend(embedding_table.data[start:end])
    
    out = Tensor(result_data, requires_grad=embedding_table.requires_grad, dtype=embedding_table.dtype)
    out.shape = (len(indices), embed_dim)
    return out