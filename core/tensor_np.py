"""
core/tensor_np.py - TENSOR OTIMIZADO COM NUMPY
Backend de alta performance para NexusAI
Usa NumPy + Multi-threading para máxima velocidade
"""

import os
import platform
from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple, Optional, Union
from contextlib import contextmanager

# Configura NumPy para usar todos os cores
_cpu_threads = str(os.cpu_count() or 4)
os.environ.setdefault('OMP_NUM_THREADS', _cpu_threads)
os.environ.setdefault('MKL_NUM_THREADS', _cpu_threads)
os.environ.setdefault('OPENBLAS_NUM_THREADS', _cpu_threads)
os.environ.setdefault('NUMEXPR_NUM_THREADS', _cpu_threads)

import numpy as np

# Detecta recursos do sistema
SYSTEM_INFO = {
    'cpu_count': os.cpu_count() or 4,
    'platform': platform.system(),
    'processor': platform.processor(),
}

print(f"🚀 NexusAI Backend Otimizado")
print(f"   CPU: {SYSTEM_INFO['processor']}")
print(f"   Cores: {SYSTEM_INFO['cpu_count']}")
print(f"   NumPy: {np.__version__}")


_GRAD_ENABLED = True


@contextmanager
def no_grad():
    global _GRAD_ENABLED
    prev = _GRAD_ENABLED
    _GRAD_ENABLED = False
    try:
        yield
    finally:
        _GRAD_ENABLED = prev


class TensorNP:
    """
    Tensor otimizado com NumPy
    - Operações vetorizadas (100x mais rápido)
    - Autograd para backpropagation
    - Suporte a broadcasting
    """
    
    def __init__(self, data, requires_grad=False, dtype=np.float32):
        if isinstance(data, np.ndarray):
            self.data = data.astype(dtype)
        elif isinstance(data, TensorNP):
            self.data = data.data.copy()
        else:
            self.data = np.array(data, dtype=dtype)
        
        self.requires_grad = bool(requires_grad) and bool(_GRAD_ENABLED)
        self.grad = None
        self._backward = lambda: None
        self._prev = set()
        self.shape = self.data.shape
        self.dtype = dtype
    
    @property
    def T(self):
        """Transposta"""
        return self.transpose()
    
    def transpose(self, *axes):
        """Transpõe o tensor"""
        if not axes:
            result = TensorNP(self.data.T, requires_grad=self.requires_grad)
        else:
            result = TensorNP(np.transpose(self.data, axes), requires_grad=self.requires_grad)
        return result
    
    def reshape(self, *shape):
        """Reshape do tensor"""
        result = TensorNP(self.data.reshape(shape), requires_grad=self.requires_grad)
        if not result.requires_grad:
            return result
        result._prev = {self}
        
        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                self.grad += result.grad.reshape(self.data.shape)
        
        result._backward = _backward
        return result
    
    def __repr__(self):
        return f"TensorNP(shape={self.shape}, dtype={self.dtype})"
    
    def __add__(self, other):
        other = other if isinstance(other, TensorNP) else TensorNP(other)
        result = TensorNP(self.data + other.data, requires_grad=self.requires_grad or other.requires_grad)
        if not result.requires_grad:
            return result
        result._prev = {self, other}
        
        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                grad = result.grad
                # Handle broadcasting
                if grad.shape != self.data.shape:
                    grad = _sum_to_shape(grad, self.data.shape)
                self.grad += grad
            if other.requires_grad:
                if other.grad is None:
                    other.grad = np.zeros_like(other.data)
                grad = result.grad
                if grad.shape != other.data.shape:
                    grad = _sum_to_shape(grad, other.data.shape)
                other.grad += grad
        
        result._backward = _backward
        return result
    
    def __radd__(self, other):
        return self.__add__(other)
    
    def __sub__(self, other):
        other = other if isinstance(other, TensorNP) else TensorNP(other)
        result = TensorNP(self.data - other.data, requires_grad=self.requires_grad or other.requires_grad)
        if not result.requires_grad:
            return result
        result._prev = {self, other}
        
        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                grad = result.grad
                if grad.shape != self.data.shape:
                    grad = _sum_to_shape(grad, self.data.shape)
                self.grad += grad
            if other.requires_grad:
                if other.grad is None:
                    other.grad = np.zeros_like(other.data)
                grad = -result.grad
                if grad.shape != other.data.shape:
                    grad = _sum_to_shape(grad, other.data.shape)
                other.grad += grad
        
        result._backward = _backward
        return result
    
    def __mul__(self, other):
        other = other if isinstance(other, TensorNP) else TensorNP(other)
        result = TensorNP(self.data * other.data, requires_grad=self.requires_grad or other.requires_grad)
        if not result.requires_grad:
            return result
        result._prev = {self, other}
        
        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                grad = result.grad * other.data
                if grad.shape != self.data.shape:
                    grad = _sum_to_shape(grad, self.data.shape)
                self.grad += grad
            if other.requires_grad:
                if other.grad is None:
                    other.grad = np.zeros_like(other.data)
                grad = result.grad * self.data
                if grad.shape != other.data.shape:
                    grad = _sum_to_shape(grad, other.data.shape)
                other.grad += grad
        
        result._backward = _backward
        return result
    
    def __rmul__(self, other):
        return self.__mul__(other)
    
    def __truediv__(self, other):
        other = other if isinstance(other, TensorNP) else TensorNP(other)
        result = TensorNP(self.data / (other.data + 1e-8), requires_grad=self.requires_grad or other.requires_grad)
        if not result.requires_grad:
            return result
        result._prev = {self, other}
        
        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                self.grad += result.grad / (other.data + 1e-8)
            if other.requires_grad:
                if other.grad is None:
                    other.grad = np.zeros_like(other.data)
                other.grad += -result.grad * self.data / ((other.data + 1e-8) ** 2)
        
        result._backward = _backward
        return result
    
    def __neg__(self):
        return self * -1
    
    def __matmul__(self, other):
        """Multiplicação de matrizes otimizada"""
        other = other if isinstance(other, TensorNP) else TensorNP(other)
        result = TensorNP(np.matmul(self.data, other.data), requires_grad=self.requires_grad or other.requires_grad)
        if not result.requires_grad:
            return result
        result._prev = {self, other}
        
        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                self.grad += np.matmul(result.grad, other.data.T)
            if other.requires_grad:
                if other.grad is None:
                    other.grad = np.zeros_like(other.data)
                other.grad += np.matmul(self.data.T, result.grad)
        
        result._backward = _backward
        return result
    
    def __getitem__(self, idx):
        result = TensorNP(self.data[idx], requires_grad=self.requires_grad)
        if not result.requires_grad:
            return result
        result._prev = {self}
        
        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                np.add.at(self.grad, idx, result.grad)
        
        result._backward = _backward
        return result
    
    def sum(self, axis=None, keepdims=False):
        result = TensorNP(np.sum(self.data, axis=axis, keepdims=keepdims), requires_grad=self.requires_grad)
        if not result.requires_grad:
            return result
        result._prev = {self}
        
        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                grad = result.grad
                if axis is not None and not keepdims:
                    grad = np.expand_dims(grad, axis)
                self.grad += np.broadcast_to(grad, self.data.shape)
        
        result._backward = _backward
        return result
    
    def mean(self, axis=None, keepdims=False):
        result = TensorNP(np.mean(self.data, axis=axis, keepdims=keepdims), requires_grad=self.requires_grad)
        if not result.requires_grad:
            return result
        result._prev = {self}
        
        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                n = self.data.size if axis is None else self.data.shape[axis]
                grad = result.grad / n
                if axis is not None and not keepdims:
                    grad = np.expand_dims(grad, axis)
                self.grad += np.broadcast_to(grad, self.data.shape)
        
        result._backward = _backward
        return result
    
    def exp(self):
        result = TensorNP(np.exp(np.clip(self.data, -88, 88)), requires_grad=self.requires_grad)
        if not result.requires_grad:
            return result
        result._prev = {self}
        
        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                self.grad += result.grad * result.data
        
        result._backward = _backward
        return result
    
    def log(self):
        result = TensorNP(np.log(self.data + 1e-8), requires_grad=self.requires_grad)
        if not result.requires_grad:
            return result
        result._prev = {self}
        
        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                self.grad += result.grad / (self.data + 1e-8)
        
        result._backward = _backward
        return result
    
    def sqrt(self):
        result = TensorNP(np.sqrt(self.data + 1e-8), requires_grad=self.requires_grad)
        if not result.requires_grad:
            return result
        result._prev = {self}
        
        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                self.grad += result.grad / (2 * result.data + 1e-8)
        
        result._backward = _backward
        return result
    
    def tanh(self):
        result = TensorNP(np.tanh(self.data), requires_grad=self.requires_grad)
        if not result.requires_grad:
            return result
        result._prev = {self}
        
        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                self.grad += result.grad * (1 - result.data ** 2)
        
        result._backward = _backward
        return result
    
    def relu(self):
        result = TensorNP(np.maximum(0, self.data), requires_grad=self.requires_grad)
        if not result.requires_grad:
            return result
        result._prev = {self}
        
        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                self.grad += result.grad * (self.data > 0).astype(self.dtype)
        
        result._backward = _backward
        return result
    
    def gelu(self):
        """GELU activation (usado em GPT)"""
        x = self.data
        cdf = 0.5 * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))
        result = TensorNP(x * cdf, requires_grad=self.requires_grad)
        if not result.requires_grad:
            return result
        result._prev = {self}
        
        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                # Aproximação do gradiente GELU
                sech2 = 1 - np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)) ** 2
                grad_gelu = cdf + x * sech2 * np.sqrt(2.0 / np.pi) * (1 + 3 * 0.044715 * x ** 2)
                self.grad += result.grad * grad_gelu
        
        result._backward = _backward
        return result
    
    def softmax(self, axis=-1):
        """Softmax estável numericamente"""
        x = self.data - np.max(self.data, axis=axis, keepdims=True)
        exp_x = np.exp(x)
        softmax_x = exp_x / (np.sum(exp_x, axis=axis, keepdims=True) + 1e-8)
        result = TensorNP(softmax_x, requires_grad=self.requires_grad)
        if not result.requires_grad:
            return result
        result._prev = {self}
        
        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                # Gradiente do softmax
                s = result.data
                grad = result.grad
                self.grad += s * (grad - np.sum(grad * s, axis=axis, keepdims=True))
        
        result._backward = _backward
        return result
    
    def layer_norm(self, gamma, beta, eps=1e-5):
        """Layer Normalization"""
        mean = np.mean(self.data, axis=-1, keepdims=True)
        var = np.var(self.data, axis=-1, keepdims=True)
        x_norm = (self.data - mean) / np.sqrt(var + eps)
        result_data = gamma.data * x_norm + beta.data
        result = TensorNP(result_data, requires_grad=self.requires_grad)
        if not result.requires_grad:
            return result
        result._prev = {self, gamma, beta}
        result._cache = (x_norm, mean, var, eps)
        
        def _backward():
            x_norm, mean, var, eps = result._cache
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                # Gradiente simplificado
                std = np.sqrt(var + eps)
                self.grad += result.grad * gamma.data / std
            if gamma.requires_grad:
                if gamma.grad is None:
                    gamma.grad = np.zeros_like(gamma.data)
                gamma.grad += np.sum(result.grad * x_norm, axis=tuple(range(len(result.grad.shape) - 1)))
            if beta.requires_grad:
                if beta.grad is None:
                    beta.grad = np.zeros_like(beta.data)
                beta.grad += np.sum(result.grad, axis=tuple(range(len(result.grad.shape) - 1)))
        
        result._backward = _backward
        return result
    
    def backward(self):
        """Backpropagation automático"""
        # Ordem topológica
        topo = []
        visited = set()
        
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        
        build_topo(self)
        
        # Gradiente inicial
        self.grad = np.ones_like(self.data)
        
        # Backprop
        for v in reversed(topo):
            v._backward()
    
    def zero_grad(self):
        self.grad = None
    
    def item(self):
        return float(self.data.flat[0])
    
    def numpy(self):
        return self.data.copy()
    
    def detach(self):
        return TensorNP(self.data.copy(), requires_grad=False)


def _sum_to_shape(grad, shape):
    """Soma gradiente para shape correto (broadcasting reverso)"""
    while len(grad.shape) > len(shape):
        grad = grad.sum(axis=0)
    for i, (g, s) in enumerate(zip(grad.shape, shape)):
        if s == 1 and g > 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad


# Funções auxiliares
def zeros(shape, requires_grad=False):
    return TensorNP(np.zeros(shape), requires_grad=requires_grad)

def ones(shape, requires_grad=False):
    return TensorNP(np.ones(shape), requires_grad=requires_grad)

def randn(shape, requires_grad=False):
    return TensorNP(np.random.randn(*shape).astype(np.float32), requires_grad=requires_grad)

def rand(shape, requires_grad=False):
    return TensorNP(np.random.rand(*shape).astype(np.float32), requires_grad=requires_grad)

def arange(start, stop=None, step=1):
    if stop is None:
        return TensorNP(np.arange(start))
    return TensorNP(np.arange(start, stop, step))

def stack(tensors, axis=0):
    data = np.stack([t.data for t in tensors], axis=axis)
    return TensorNP(data, requires_grad=any(t.requires_grad for t in tensors))

def cat(tensors, axis=0):
    data = np.concatenate([t.data for t in tensors], axis=axis)
    return TensorNP(data, requires_grad=any(t.requires_grad for t in tensors))

def cross_entropy_loss(logits, targets):
    """Cross-entropy loss otimizado"""
    # logits: (batch, vocab_size) ou (seq_len, vocab_size)
    # targets: (batch,) ou (seq_len,) - índices
    
    if isinstance(targets, TensorNP):
        targets = targets.data.astype(np.int64)
    else:
        targets = np.array(targets, dtype=np.int64)
    
    # Softmax estável
    logits_max = np.max(logits.data, axis=-1, keepdims=True)
    exp_logits = np.exp(logits.data - logits_max)
    probs = exp_logits / (np.sum(exp_logits, axis=-1, keepdims=True) + 1e-8)
    
    # Log probs dos targets
    batch_size = logits.data.shape[0]
    log_probs = np.log(probs[np.arange(batch_size), targets] + 1e-8)
    loss = -np.mean(log_probs)
    
    result = TensorNP(np.array([loss]), requires_grad=logits.requires_grad)
    result._prev = {logits}
    
    def _backward():
        if logits.requires_grad:
            if logits.grad is None:
                logits.grad = np.zeros_like(logits.data)
            grad = probs.copy()
            grad[np.arange(batch_size), targets] -= 1
            logits.grad += grad / batch_size
    
    result._backward = _backward
    return result
