"""
model/transformer.py - NEXUSAI TRANSFORMER
Modelo de linguagem NexusAI para programação
"""

import math
import random
from core.tensor import Tensor
from core.nn import Module, Embedding, TransformerBlock, LayerNorm, Linear
from core.math_ops import softmax

class TransformerLM(Module):
    """
    NexusAI - Transformer Language Model
    Modelo inteligente para programação
    """
    
    def __init__(self, config):
        super().__init__()
        
        self.vocab_size = config['vocab_size']
        self.embed_dim = config['embed_dim']
        self.num_layers = config['num_layers']
        self.num_heads = config['num_heads']
        self.ff_dim = config['ff_dim']
        self.max_seq_len = config['max_seq_len']
        self.dropout = config.get('dropout', 0.1)
        
        # Token embeddings
        self.token_embed = Embedding(self.vocab_size, self.embed_dim)
        
        # Positional embeddings (learned)
        pos_data = []
        std = 0.02
        for _ in range(self.max_seq_len * self.embed_dim):
            pos_data.append(random.gauss(0, std))
        
        self.pos_embed = Tensor(pos_data, requires_grad=True)
        self.pos_embed.shape = (self.max_seq_len, self.embed_dim)
        
        # Transformer blocks
        self.blocks = []
        for i in range(self.num_layers):
            block = TransformerBlock(
                self.embed_dim,
                self.num_heads,
                self.ff_dim,
                self.dropout
            )
            self.blocks.append(block)
            self._modules[f'block_{i}'] = block
        
        # Final layer norm
        self.ln_f = LayerNorm(self.embed_dim)
        
        # Output projection (language modeling head)
        self.lm_head = Linear(self.embed_dim, self.vocab_size, bias=False)
        
        # Tie weights (embedding e output compartilham pesos)
        self.lm_head.weight = self.token_embed.weight
        
        # Registra módulos
        self._modules['token_embed'] = self.token_embed
        self._parameters['pos_embed'] = self.pos_embed
        self._modules['ln_f'] = self.ln_f
        self._modules['lm_head'] = self.lm_head
        
        print(f"✓ NexusAI inicializado:")
        print(f"  - Vocabulário: {self.vocab_size:,} tokens")
        print(f"  - Embedding: {self.embed_dim} dims")
        print(f"  - Camadas: {self.num_layers}")
        print(f"  - Atenção: {self.num_heads} heads")
        print(f"  - Total parâmetros: {self.count_parameters():,}")
    
    def forward(self, input_ids: list, targets=None) -> tuple:
        """
        Forward pass
        
        Args:
            input_ids: lista de token IDs [seq_len]
            targets: lista de target IDs [seq_len] (para treino)
        
        Returns:
            logits: (seq_len, vocab_size)
            loss: scalar (se targets fornecido)
        """
        seq_len = len(input_ids)
        assert seq_len <= self.max_seq_len, f"Sequência muito longa: {seq_len} > {self.max_seq_len}"
        
        # Token embeddings
        x = self.token_embed(input_ids)  # (seq_len, embed_dim)
        
        # Adiciona positional embeddings
        pos_data = []
        for i in range(seq_len):
            for j in range(self.embed_dim):
                pos_data.append(self.pos_embed.data[i * self.embed_dim + j])
        
        pos = Tensor(pos_data, requires_grad=True)
        pos.shape = (seq_len, self.embed_dim)
        
        # Soma elemento a elemento (mesmo shape)
        result_data = []
        for i in range(len(x.data)):
            result_data.append(x.data[i] + pos.data[i])
        x = Tensor(result_data, requires_grad=True)
        x.shape = (seq_len, self.embed_dim)
        
        # Cria causal mask (triangular inferior)
        mask = []
        for i in range(seq_len):
            row = []
            for j in range(seq_len):
                row.append(1 if j <= i else 0)  # Pode ver tokens anteriores
            mask.append(row)
        
        # Passa pelos transformer blocks
        for block in self.blocks:
            x = block(x, mask=mask)
        
        # Final layer norm
        x = self.ln_f(x)
        
        # Language modeling head
        logits = self.lm_head(x)  # (seq_len, vocab_size)
        
        loss = None
        if targets is not None:
            # Calcula loss (cross-entropy)
            loss = self._compute_loss(logits, targets)
        
        return logits, loss
    
    def _compute_loss(self, logits: Tensor, targets: list) -> Tensor:
        """
        Calcula cross-entropy loss
        """
        seq_len = len(targets)
        vocab_size = self.vocab_size
        
        total_loss = 0.0
        
        for i in range(seq_len):
            # Pega logits para posição i
            logits_i = []
            for j in range(vocab_size):
                idx = i * vocab_size + j
                logits_i.append(logits.data[idx])
            
            # Softmax
            max_logit = max(logits_i)
            exp_logits = [math.exp(l - max_logit) for l in logits_i]
            sum_exp = sum(exp_logits)
            probs = [e / sum_exp for e in exp_logits]
            
            # Cross-entropy: -log(p[target])
            target_idx = targets[i]
            prob = max(probs[target_idx], 1e-10)  # Evita log(0)
            total_loss -= math.log(prob)
        
        avg_loss = total_loss / seq_len
        return Tensor([avg_loss], requires_grad=True)
    
    def generate(self, prompt_ids: list, max_new_tokens=50, temperature=0.8, top_k=50):
        """
        Geração autoregressiva
        
        Args:
            prompt_ids: lista de token IDs iniciais
            max_new_tokens: quantos tokens gerar
            temperature: controla aleatoriedade (maior = mais criativo)
            top_k: considera apenas top-k tokens
        
        Returns:
            lista de token IDs gerados
        """
        self.eval()  # Modo avaliação
        
        generated = prompt_ids.copy()
        
        for _ in range(max_new_tokens):
            # Pega contexto (últimos max_seq_len tokens)
            context = generated[-self.max_seq_len:]
            
            # Forward pass
            logits, _ = self.forward(context)
            
            # Pega logits da última posição
            last_pos = len(context) - 1
            last_logits = []
            for j in range(self.vocab_size):
                idx = last_pos * self.vocab_size + j
                last_logits.append(logits.data[idx])
            
            # Aplica temperature
            if temperature != 1.0:
                last_logits = [l / temperature for l in last_logits]
            
            # Top-k filtering
            if top_k > 0:
                # Pega índices dos top-k
                indexed_logits = list(enumerate(last_logits))
                indexed_logits.sort(key=lambda x: x[1], reverse=True)
                top_k_indices = [idx for idx, _ in indexed_logits[:top_k]]
                
                # Zera outros
                filtered_logits = [-1e10] * self.vocab_size
                for idx in top_k_indices:
                    filtered_logits[idx] = last_logits[idx]
                last_logits = filtered_logits
            
            # Softmax
            max_logit = max(last_logits)
            exp_logits = [math.exp(l - max_logit) for l in last_logits]
            sum_exp = sum(exp_logits)
            probs = [e / sum_exp for e in exp_logits]
            
            # Sample do token
            next_token = self._sample(probs)
            generated.append(next_token)
            
            # Para se gerar token de fim
            if next_token == 0:  # Assumindo 0 = EOS
                break
        
        return generated
    
    def _sample(self, probs: list) -> int:
        """Amostra um índice dada distribuição de probabilidade"""
        r = random.random()
        cumsum = 0.0
        for i, p in enumerate(probs):
            cumsum += p
            if r < cumsum:
                return i
        return len(probs) - 1
    
    def count_parameters(self) -> int:
        """Conta total de parâmetros"""
        total = 0
        for param in self.parameters():
            total += param.size
        return total
    
    def __call__(self, input_ids, targets=None):
        return self.forward(input_ids, targets)