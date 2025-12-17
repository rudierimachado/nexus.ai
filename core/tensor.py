"""
core/tensor.py - TENSOR ENGINE PRÓPRIO
Sistema de tensores com autograd automático
"""

import array
import math
from typing import List, Tuple, Optional, Union
import pickle

class Tensor:
    """
    Tensor com suporte a autograd
    Implementação própria - zero dependências
    """
    
    def __init__(self, data, requires_grad=False, dtype='d'):
        """
        Args:
            data: Lista Python ou array
            requires_grad: Se calcula gradientes
            dtype: 'd' = double, 'f' = float
        """
        # Converte para array tipado (mais eficiente)
        if isinstance(data, list):
            flat = self._flatten(data)
            self.data = array.array(dtype, flat)
            self.shape = self._infer_shape(data)
        elif isinstance(data, array.array):
            self.data = data
            self.shape = (len(data),)
        else:
            self.data = array.array(dtype, [data])
            self.shape = (1,)
        
        self.dtype = dtype
        self.requires_grad = requires_grad
        self.grad = None
        
        # Para autograd
        self._grad_fn = None
        self._prev = []
        
        if requires_grad:
            self.grad = Tensor.zeros(self.shape, dtype=dtype)
    
    def _flatten(self, data):
        """Achata lista multidimensional"""
        result = []
        def flatten_recursive(d):
            if isinstance(d, (list, tuple)):
                for item in d:
                    flatten_recursive(item)
            else:
                result.append(float(d))
        flatten_recursive(data)
        return result
    
    def _infer_shape(self, data):
        """Infere shape da estrutura"""
        if not isinstance(data, (list, tuple)):
            return (1,)
        
        shape = [len(data)]
        if data and isinstance(data[0], (list, tuple)):
            shape.extend(self._infer_shape(data[0]))
        return tuple(shape)
    
    @property
    def size(self):
        """Total de elementos"""
        result = 1
        for dim in self.shape:
            result *= dim
        return result
    
    def reshape(self, new_shape):
        """Muda shape mantendo dados"""
        new_size = 1
        for dim in new_shape:
            new_size *= dim
        
        assert new_size == self.size, f"Tamanho incompatível: {new_size} vs {self.size}"
        
        new_tensor = Tensor(self.data, self.requires_grad, self.dtype)
        new_tensor.shape = new_shape
        new_tensor.grad = self.grad
        new_tensor._grad_fn = self._grad_fn
        new_tensor._prev = self._prev
        return new_tensor
    
    def __repr__(self):
        """Representação string"""
        return f"Tensor(shape={self.shape}, data={list(self.data)[:10]}...)"
    
    def __len__(self):
        return self.shape[0] if self.shape else 0
    
    def __getitem__(self, idx):
        """Indexação"""
        if isinstance(idx, int):
            if len(self.shape) == 1:
                return self.data[idx]
            else:
                # Retorna linha
                row_size = self.size // self.shape[0]
                start = idx * row_size
                end = start + row_size
                return Tensor(self.data[start:end], self.requires_grad, self.dtype)
        return NotImplemented
    
    # ==================== OPERAÇÕES ====================
    
    def __add__(self, other):
        """Adição elemento-wise"""
        if isinstance(other, (int, float)):
            other = Tensor([other] * self.size, dtype=self.dtype)
        
        assert self.shape == other.shape, f"Shapes incompatíveis: {self.shape} vs {other.shape}"
        
        result_data = array.array(self.dtype)
        for i in range(self.size):
            result_data.append(self.data[i] + other.data[i])
        
        out = Tensor(result_data, requires_grad=self.requires_grad or other.requires_grad, dtype=self.dtype)
        out.shape = self.shape
        
        # Autograd
        if out.requires_grad:
            out._prev = [self, other]
            out._grad_fn = 'add'
        
        return out
    
    def __mul__(self, other):
        """Multiplicação elemento-wise"""
        if isinstance(other, (int, float)):
            result_data = array.array(self.dtype)
            for val in self.data:
                result_data.append(val * other)
            
            out = Tensor(result_data, requires_grad=self.requires_grad, dtype=self.dtype)
            out.shape = self.shape
            
            if out.requires_grad:
                out._prev = [self]
                out._grad_fn = ('scale', other)
            
            return out
        
        assert self.shape == other.shape
        
        result_data = array.array(self.dtype)
        for i in range(self.size):
            result_data.append(self.data[i] * other.data[i])
        
        out = Tensor(result_data, requires_grad=self.requires_grad or other.requires_grad, dtype=self.dtype)
        out.shape = self.shape
        
        if out.requires_grad:
            out._prev = [self, other]
            out._grad_fn = 'mul'
        
        return out
    
    def __matmul__(self, other):
        """Multiplicação de matrizes"""
        return matmul(self, other)
    
    def __sub__(self, other):
        """Subtração"""
        return self + (other * -1)
    
    def __truediv__(self, other):
        """Divisão"""
        if isinstance(other, (int, float)):
            return self * (1.0 / other)
        return NotImplemented
    
    def __pow__(self, power):
        """Potenciação"""
        result_data = array.array(self.dtype)
        for val in self.data:
            result_data.append(val ** power)
        
        out = Tensor(result_data, requires_grad=self.requires_grad, dtype=self.dtype)
        out.shape = self.shape
        
        if out.requires_grad:
            out._prev = [self]
            out._grad_fn = ('pow', power)
        
        return out
    
    def sum(self, axis=None):
        """Soma elementos"""
        if axis is None:
            total = sum(self.data)
            out = Tensor([total], requires_grad=self.requires_grad, dtype=self.dtype)
            
            if out.requires_grad:
                out._prev = [self]
                out._grad_fn = 'sum'
            
            return out
        return NotImplemented
    
    def mean(self):
        """Média dos elementos"""
        return self.sum() / self.size
    
    def transpose(self):
        """Transpõe matriz 2D"""
        assert len(self.shape) == 2, "Apenas para matrizes 2D"
        
        rows, cols = self.shape
        result_data = array.array(self.dtype, [0.0] * self.size)
        
        for i in range(rows):
            for j in range(cols):
                result_data[j * rows + i] = self.data[i * cols + j]
        
        out = Tensor(result_data, requires_grad=self.requires_grad, dtype=self.dtype)
        out.shape = (cols, rows)
        
        if out.requires_grad:
            out._prev = [self]
            out._grad_fn = 'transpose'
        
        return out
    
    # ==================== AUTOGRAD ====================
    
    def backward(self, gradient=None):
        """
        Backpropagation - calcula gradientes
        """
        if not self.requires_grad:
            return
        
        # Inicializa gradiente
        if gradient is None:
            gradient = Tensor.ones(self.shape, dtype=self.dtype)
        
        # Acumula gradiente
        if self.grad is None:
            self.grad = gradient
        else:
            self.grad = self.grad + gradient
        
        # Propaga para trás
        if self._grad_fn is None:
            return
        
        if self._grad_fn == 'add':
            # d/dx (x + y) = 1, d/dy (x + y) = 1
            self._prev[0].backward(gradient)
            self._prev[1].backward(gradient)
        
        elif self._grad_fn == 'mul':
            # d/dx (x * y) = y, d/dy (x * y) = x
            self._prev[0].backward(gradient * self._prev[1])
            self._prev[1].backward(gradient * self._prev[0])
        
        elif isinstance(self._grad_fn, tuple) and self._grad_fn[0] == 'scale':
            # d/dx (x * c) = c
            scalar = self._grad_fn[1]
            self._prev[0].backward(gradient * scalar)
        
        elif isinstance(self._grad_fn, tuple) and self._grad_fn[0] == 'pow':
            # d/dx (x^n) = n * x^(n-1)
            power = self._grad_fn[1]
            self._prev[0].backward(gradient * (power * (self._prev[0] ** (power - 1))))
        
        elif self._grad_fn == 'matmul':
            # Gradientes de multiplicação de matrizes
            a, b = self._prev
            a.backward(gradient @ b.transpose())
            b.backward(a.transpose() @ gradient)
        
        elif self._grad_fn == 'sum':
            # Gradiente se espalha igualmente
            self._prev[0].backward(gradient)
        
        elif self._grad_fn == 'transpose':
            # Gradiente transposto
            self._prev[0].backward(gradient.transpose())
        
        elif self._grad_fn == 'relu':
            # d/dx ReLU(x) = 1 se x > 0, senão 0
            mask = Tensor([1.0 if x > 0 else 0.0 for x in self._prev[0].data], dtype=self.dtype)
            mask.shape = self._prev[0].shape
            self._prev[0].backward(gradient * mask)
    
    def zero_grad(self):
        """Zera gradientes"""
        if self.grad is not None:
            self.grad = Tensor.zeros(self.shape, dtype=self.dtype)
    
    # ==================== UTILS ====================
    
    @staticmethod
    def zeros(shape, dtype='d'):
        """Cria tensor de zeros"""
        size = 1
        for dim in shape:
            size *= dim
        t = Tensor([0.0] * size, dtype=dtype)
        t.shape = shape
        return t
    
    @staticmethod
    def ones(shape, dtype='d'):
        """Cria tensor de uns"""
        size = 1
        for dim in shape:
            size *= dim
        t = Tensor([1.0] * size, dtype=dtype)
        t.shape = shape
        return t
    
    @staticmethod
    def randn(shape, dtype='d'):
        """Tensor com valores aleatórios (distribuição normal)"""
        import random
        size = 1
        for dim in shape:
            size *= dim
        
        # Box-Muller transform para normal distribution
        data = []
        for _ in range(size):
            u1 = random.random()
            u2 = random.random()
            z = math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
            data.append(z)
        
        t = Tensor(data, dtype=dtype)
        t.shape = shape
        return t
    
    def numpy(self):
        """Converte para lista Python"""
        if len(self.shape) == 1:
            return list(self.data)
        
        # Reconstruir estrutura multidimensional
        result = list(self.data)
        for dim in reversed(self.shape[1:]):
            result = [result[i:i+dim] for i in range(0, len(result), dim)]
        return result
    
    def item(self):
        """Retorna valor escalar"""
        assert self.size == 1, "Apenas para tensors de 1 elemento"
        return self.data[0]
    
    def save(self, path):
        """Salva tensor"""
        with open(path, 'wb') as f:
            pickle.dump({
                'data': self.data,
                'shape': self.shape,
                'dtype': self.dtype
            }, f)
    
    @staticmethod
    def load(path):
        """Carrega tensor"""
        with open(path, 'rb') as f:
            state = pickle.load(f)
        t = Tensor(state['data'], dtype=state['dtype'])
        t.shape = state['shape']
        return t


def matmul(a: Tensor, b: Tensor) -> Tensor:
    """
    Multiplicação de matrizes otimizada
    Suporta vetores e matrizes
    """
    # Shapes
    if len(a.shape) == 1:
        a = a.reshape((1, a.shape[0]))
    if len(b.shape) == 1:
        b = b.reshape((b.shape[0], 1))
    
    assert len(a.shape) == 2 and len(b.shape) == 2
    m, n = a.shape
    n2, p = b.shape
    assert n == n2, f"Dimensões incompatíveis: {a.shape} @ {b.shape}"
    
    # Multiplica
    result_data = array.array(a.dtype, [0.0] * (m * p))
    
    for i in range(m):
        for j in range(p):
            val = 0.0
            for k in range(n):
                val += a.data[i * n + k] * b.data[k * p + j]
            result_data[i * p + j] = val
    
    out = Tensor(result_data, requires_grad=a.requires_grad or b.requires_grad, dtype=a.dtype)
    out.shape = (m, p)
    
    if out.requires_grad:
        out._prev = [a, b]
        out._grad_fn = 'matmul'
    
    return out