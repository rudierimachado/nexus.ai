"""
core/optimizer_np.py - OTIMIZADORES COM NUMPY
Implementação otimizada de Adam e outros otimizadores
"""

import numpy as np
from typing import List
from .tensor_np import TensorNP


class Adam:
    """
    Adam optimizer otimizado
    Adaptive Moment Estimation - melhor otimizador para Transformers
    """
    
    def __init__(self, parameters: List[TensorNP], lr: float = 0.001, 
                 betas: tuple = (0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0):
        self.parameters = parameters
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        
        # Estados de momento
        self.m = [np.zeros_like(p.data) for p in parameters]
        self.v = [np.zeros_like(p.data) for p in parameters]
    
    def step(self):
        """Atualiza parâmetros"""
        self.t += 1
        
        for i, p in enumerate(self.parameters):
            if p.grad is None:
                continue
            
            grad = p.grad
            
            # Weight decay (L2 regularization)
            if self.weight_decay > 0:
                grad = grad + self.weight_decay * p.data
            
            # Atualiza momentos
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grad
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (grad ** 2)
            
            # Correção de bias
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            
            # Atualiza parâmetros
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
    
    def zero_grad(self):
        """Zera gradientes"""
        for p in self.parameters:
            p.zero_grad()


class AdamW:
    """
    AdamW - Adam com Weight Decay desacoplado
    Melhor para fine-tuning de modelos grandes
    """
    
    def __init__(self, parameters: List[TensorNP], lr: float = 0.001,
                 betas: tuple = (0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.01):
        self.parameters = parameters
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        
        self.m = [np.zeros_like(p.data) for p in parameters]
        self.v = [np.zeros_like(p.data) for p in parameters]
    
    def step(self):
        self.t += 1
        
        for i, p in enumerate(self.parameters):
            if p.grad is None:
                continue
            
            grad = p.grad
            
            # Atualiza momentos (sem weight decay no gradiente)
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grad
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (grad ** 2)
            
            # Correção de bias
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            
            # Atualiza parâmetros com weight decay desacoplado
            p.data -= self.lr * (m_hat / (np.sqrt(v_hat) + self.eps) + self.weight_decay * p.data)
    
    def zero_grad(self):
        for p in self.parameters:
            p.zero_grad()


class SGD:
    """SGD com momentum"""
    
    def __init__(self, parameters: List[TensorNP], lr: float = 0.01,
                 momentum: float = 0.9, weight_decay: float = 0.0):
        self.parameters = parameters
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        
        self.v = [np.zeros_like(p.data) for p in parameters]
    
    def step(self):
        for i, p in enumerate(self.parameters):
            if p.grad is None:
                continue
            
            grad = p.grad
            
            if self.weight_decay > 0:
                grad = grad + self.weight_decay * p.data
            
            self.v[i] = self.momentum * self.v[i] + grad
            p.data -= self.lr * self.v[i]
    
    def zero_grad(self):
        for p in self.parameters:
            p.zero_grad()


class CosineAnnealingLR:
    """Learning rate scheduler com cosine annealing"""
    
    def __init__(self, optimizer, T_max: int, eta_min: float = 0):
        self.optimizer = optimizer
        self.T_max = T_max
        self.eta_min = eta_min
        self.base_lr = optimizer.lr
        self.current_step = 0
    
    def step(self):
        self.current_step += 1
        progress = self.current_step / self.T_max
        self.optimizer.lr = self.eta_min + (self.base_lr - self.eta_min) * (1 + np.cos(np.pi * progress)) / 2
    
    def get_lr(self):
        return self.optimizer.lr


class WarmupCosineScheduler:
    """Warmup + Cosine Annealing (usado em GPT)"""
    
    def __init__(self, optimizer, warmup_steps: int, total_steps: int, min_lr: float = 1e-6):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        self.base_lr = optimizer.lr
        self.current_step = 0
    
    def step(self):
        self.current_step += 1
        
        if self.current_step < self.warmup_steps:
            # Warmup linear
            self.optimizer.lr = self.base_lr * self.current_step / self.warmup_steps
        else:
            # Cosine decay
            progress = (self.current_step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            self.optimizer.lr = self.min_lr + (self.base_lr - self.min_lr) * (1 + np.cos(np.pi * progress)) / 2
    
    def get_lr(self):
        return self.optimizer.lr
