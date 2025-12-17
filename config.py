"""
config.py - CONFIGURAÇÕES DO SISTEMA
Todas as configurações centralizadas
"""

import yaml
import os

# Configuração padrão
DEFAULT_CONFIG = {
    # Modelo
    'vocab_size': 32000,
    'embed_dim': 768,
    'num_layers': 12,
    'num_heads': 12,
    'ff_dim': 3072,  # 4 * embed_dim
    'max_seq_len': 1024,
    'dropout': 0.1,
    
    # Treino
    'batch_size': 8,
    'learning_rate': 0.0001,
    'optimizer': 'adam',
    'num_epochs': 10,
    'warmup_steps': 1000,
    'gradient_clip': 1.0,
    
    # Dados
    'data_path': 'data/code_dataset',
    'validation_split': 0.1,
    
    # Sistema
    'db_path': 'memory/codemind.db',
    'model_path': 'models/best_model.pt',
    'tokenizer_path': 'models/tokenizer.json',
    
    # Agente
    'use_reasoning': True,
    'use_retrieval': True,
    'max_context_length': 5,
    'confidence_threshold': 0.7,
    
    # Geração
    'temperature': 0.7,
    'top_k': 50,
    'max_new_tokens': 200,

    'chat_max_turns': 6,
    'chat_max_turns_training': 2,
    'chat_max_seq_len': 768,
    'chat_max_seq_len_training': 256,
    'chat_max_new_tokens': 220,
    'chat_max_new_tokens_training': 80,
    'chat_temperature': 0.55,
    'chat_temperature_training': 0.70,
    'chat_top_k': 35,
    'chat_top_k_training': 40,
    'chat_repetition_penalty': 1.12,
    'chat_repetition_window': 128,
    'chat_min_avg_max_prob': 0.12,
    'chat_max_avg_entropy': 7.5,
    'chat_block_smalltalk': True,
    'chat_smalltalk_min_chars': 12,
    'chat_require_code_or_keyword_while_training': True,
}

# Configurações para diferentes tamanhos de modelo
MODEL_CONFIGS = {
    # MODELO PADRÃO: Otimizado para VELOCIDADE + RACIOCÍNIO DE CÓDIGO
    # Balanceado para rodar rápido em CPU e ainda ter boa capacidade
    'code': {
        'embed_dim': 384,        # Dimensão otimizada para código
        'num_layers': 6,         # Suficiente para padrões de código
        'num_heads': 6,          # Multi-head para diferentes aspectos
        'ff_dim': 1536,          # 4x embed_dim
        'max_seq_len': 768,      # Bom para funções/classes
        'vocab_size': 16000,     # Vocabulário focado em código
        'dropout': 0.1,
        # Configs específicas para código
        'code_aware': True,      # Ativa features específicas de código
        'syntax_weight': 1.2,    # Peso extra para tokens de sintaxe
    },
    
    # Versão rápida para testes
    'fast': {
        'embed_dim': 256,
        'num_layers': 4,
        'num_heads': 4,
        'ff_dim': 1024,
        'max_seq_len': 512,
        'vocab_size': 8000,
        'dropout': 0.05,
    },
    
    # Versão balanceada (padrão anterior)
    'balanced': {
        'embed_dim': 512,
        'num_layers': 8,
        'num_heads': 8,
        'ff_dim': 2048,
        'max_seq_len': 1024,
        'vocab_size': 24000,
        'dropout': 0.1,
    },
    
    # Versão para máxima qualidade (mais lento)
    'quality': {
        'embed_dim': 768,
        'num_layers': 12,
        'num_heads': 12,
        'ff_dim': 3072,
        'max_seq_len': 1536,
        'vocab_size': 32000,
        'dropout': 0.1,
    },
    
    # Aliases para compatibilidade
    'tiny': {
        'embed_dim': 256,
        'num_layers': 4,
        'num_heads': 4,
        'ff_dim': 1024,
        'max_seq_len': 512
    },
    'small': {
        'embed_dim': 512,
        'num_layers': 6,
        'num_heads': 8,
        'ff_dim': 2048,
        'max_seq_len': 1024
    },
    'medium': {
        'embed_dim': 768,
        'num_layers': 12,
        'num_heads': 12,
        'ff_dim': 3072,
        'max_seq_len': 1024
    },
    'large': {
        'embed_dim': 1024,
        'num_layers': 24,
        'num_heads': 16,
        'ff_dim': 4096,
        'max_seq_len': 2048
    }
}

# MODELO PADRÃO RECOMENDADO
DEFAULT_MODEL_SIZE = 'code'

def get_config(size=None, custom_config=None):
    """
    Retorna configuração
    
    Args:
        size: 'code' (padrão), 'fast', 'balanced', 'quality', 
              ou aliases: 'tiny', 'small', 'medium', 'large'
        custom_config: dict com configurações customizadas
    
    Returns:
        dict com configuração completa
    """
    # Usa modelo 'code' como padrão (otimizado para programação)
    if size is None:
        size = DEFAULT_MODEL_SIZE
    config = DEFAULT_CONFIG.copy()
    
    # Aplica config do tamanho
    if size in MODEL_CONFIGS:
        config.update(MODEL_CONFIGS[size])
    
    # Aplica customizações
    if custom_config:
        config.update(custom_config)
    
    return config

def load_config_from_file(path: str):
    """Carrega config de arquivo YAML"""
    with open(path, 'r') as f:
        custom_config = yaml.safe_load(f)
    
    size = custom_config.pop('model_size', 'medium')
    return get_config(size, custom_config)

def save_config_to_file(config: dict, path: str):
    """Salva config em arquivo YAML"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    with open(path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"✓ Configuração salva: {path}")

def print_config(config: dict):
    """Imprime configuração formatada"""
    print("\n" + "="*60)
    print("⚙️  CONFIGURAÇÃO")
    print("="*60)
    
    sections = {
        'Modelo': ['vocab_size', 'embed_dim', 'num_layers', 'num_heads', 'max_seq_len'],
        'Treino': ['batch_size', 'learning_rate', 'optimizer', 'num_epochs'],
        'Caminhos': ['data_path', 'db_path', 'model_path', 'tokenizer_path']
    }
    
    for section, keys in sections.items():
        print(f"\n{section}:")
        for key in keys:
            if key in config:
                value = config[key]
                if isinstance(value, float):
                    print(f"  {key}: {value:.6f}")
                else:
                    print(f"  {key}: {value}")
    
    print("\n" + "="*60 + "\n")

# Exemplo de arquivo config.yaml
EXAMPLE_CONFIG_YAML = """
# CodeMind Configuration

model_size: medium  # tiny, small, medium, large

# Treino
num_epochs: 20
learning_rate: 0.0001
batch_size: 16

# Dados
data_path: data/my_code_dataset
validation_split: 0.1

# Geração
temperature: 0.7
top_k: 50
max_new_tokens: 200

# Agente
use_reasoning: true
use_retrieval: true
confidence_threshold: 0.7
"""

def create_example_config():
    """Cria arquivo de exemplo"""
    with open('config.example.yaml', 'w') as f:
        f.write(EXAMPLE_CONFIG_YAML)
    print("✓ config.example.yaml criado")