"""
core/optimizer.py - OTIMIZADORES
Adam, SGD, etc
"""

import math
from .tensor import Tensor

class Optimizer:
    """Classe base para otimizadores"""
    
    def __init__(self, parameters, lr=0.001):
        self.parameters = parameters
        self.lr = lr
    
    def step(self):
        """Atualiza parâmetros"""
        raise NotImplementedError
    
    def zero_grad(self):
        """Zera gradientes"""
        for param in self.parameters:
            param.zero_grad()


class SGD(Optimizer):
    """
    Stochastic Gradient Descent
    """
    
    def __init__(self, parameters, lr=0.01, momentum=0.0):
        super().__init__(parameters, lr)
        self.momentum = momentum
        self.velocity = {}
        
        # Inicializa velocity
        for i, param in enumerate(self.parameters):
            self.velocity[i] = Tensor.zeros(param.shape, dtype=param.dtype)
    
    def step(self):
        """Atualiza parâmetros"""
        for i, param in enumerate(self.parameters):
            if param.grad is None:
                continue
            
            # Momentum
            if self.momentum > 0:
                v = self.velocity[i]
                # v = momentum * v + grad
                v_data = []
                for j in range(len(v.data)):
                    v_data.append(self.momentum * v.data[j] + param.grad.data[j])
                v.data = v_data
                
                # param = param - lr * v
                for j in range(len(param.data)):
                    param.data[j] -= self.lr * v.data[j]
            else:
                # Vanilla SGD: param = param - lr * grad
                for j in range(len(param.data)):
                    param.data[j] -= self.lr * param.grad.data[j]


class Adam(Optimizer):
    """
    Adam optimizer
    Adaptative moment estimation
    """
    
    def __init__(self, parameters, lr=0.001, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(parameters, lr)
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.t = 0
        
        # Momentos
        self.m = {}  # First moment (média)
        self.v = {}  # Second moment (variância)
        
        for i, param in enumerate(self.parameters):
            self.m[i] = Tensor.zeros(param.shape, dtype=param.dtype)
            self.v[i] = Tensor.zeros(param.shape, dtype=param.dtype)
    
    def step(self):
        """Atualiza parâmetros"""
        self.t += 1
        
        for i, param in enumerate(self.parameters):
            if param.grad is None:
                continue
            
            m = self.m[i]
            v = self.v[i]
            
            # Atualiza momentos
            for j in range(len(param.data)):
                g = param.grad.data[j]
                
                # m = beta1 * m + (1 - beta1) * g
                m.data[j] = self.beta1 * m.data[j] + (1 - self.beta1) * g
                
                # v = beta2 * v + (1 - beta2) * g^2
                v.data[j] = self.beta2 * v.data[j] + (1 - self.beta2) * (g ** 2)
            
            # Bias correction
            m_hat_data = [m_val / (1 - self.beta1 ** self.t) for m_val in m.data]
            v_hat_data = [v_val / (1 - self.beta2 ** self.t) for v_val in v.data]
            
            # Atualiza parâmetros
            for j in range(len(param.data)):
                param.data[j] -= self.lr * m_hat_data[j] / (math.sqrt(v_hat_data[j]) + self.eps)