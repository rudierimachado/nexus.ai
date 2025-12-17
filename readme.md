# 🔥 CodeMind - AI Agent para Programação

Sistema de Inteligência Artificial completo para programação, construído 100% em Python puro.

## 🎯 Características

- **Modelo Neural Próprio**: Transformer completo implementado do zero
- **Zero Dependências Pesadas**: Apenas Python stdlib + regex + yaml
- **Memória Infinita**: Banco vetorial expansível (PostgreSQL/SQLite)
- **Aprendizado Contínuo**: Sistema que fica mais inteligente com uso
- **Raciocínio Simbólico**: Motor de raciocínio lógico
- **Meta-Learning**: Aprende sobre seu próprio aprendizado
- **Compreensão de Código**: Analisa e entende código profundamente

## 🏗️ Arquitetura
```
CodeMind
├── Core Engine (Python puro)
│   ├── Tensor operations
│   ├── Autograd automático
│   ├── Neural networks
│   └── Optimizers
├── Transformer Model
│   ├── Multi-head attention
│   ├── Feed-forward networks
│   └── BPE Tokenizer
├── Intelligence Layer
│   ├── Reasoning engine
│   ├── Pattern discovery
│   ├── Meta-learning
│   └── Code understanding
└── Memory System
    ├── Vector store
    ├── Knowledge graph
    └── Learning system
```

## 📦 Instalação
```bash
# Clone o repositório
git clone https://github.com/seu-usuario/codemind.git
cd codemind

# Instale dependências mínimas
pip install -r requirements.txt

# Crie diretórios
mkdir -p models memory data
```

## 🚀 Uso Rápido

### 1. Preparar Dados
```bash
# Coloque seu código em data/
python main.py prepare --data-path data/your_code
```

### 2. Treinar Modelo
```bash
# Treino básico
python main.py train --data-path data/your_code --epochs 10

# Treino com config customizada
python main.py train --config config.yaml
```

### 3. Usar Agente
```bash
# Modo interativo
python main.py agent

# Com modelo customizado
python main.py agent --model-path models/best_model.pt
```

## 💬 Exemplos de Uso
```python
# No modo agente interativo:

Você: Crie uma função para ordenar lista usando bubble sort

CodeMind: def bubble_sort(arr):
    n = len(arr)
    for i in range(n):
        for j in range(0, n-i-1):
            if arr[j] > arr[j+1]:
                arr[j], arr[j+1] = arr[j+1], arr[j]
    return arr

Você: /feedback sim

Você: Explique complexidade do bubble sort

CodeMind: O bubble sort tem complexidade O(n²) no pior caso...
```

## ⚙️ Configuração

Edite `config.yaml` ou use `get_config()`:
```yaml
model_size: medium  # tiny, small, medium, large

num_epochs: 20
learning_rate: 0.0001
batch_size: 16

temperature: 0.7
top_k: 50
```

## 📊 Tamanhos de Modelo

| Tamanho | Parâmetros | RAM   | Uso           |
|---------|------------|-------|---------------|
| tiny    | ~10M       | 2GB   | Testes        |
| small   | ~50M       | 4GB   | Dev           |
| medium  | ~125M      | 8GB   | Produção      |
| large   | ~350M      | 16GB  | Máx qualidade |

## 🧠 Como Funciona

1. **Treino**: Aprende padrões de código de um dataset
2. **Raciocínio**: Decompõe problemas e raciocina passo-a-passo
3. **Memória**: Armazena conhecimento em banco vetorial
4. **Aprendizado**: Melhora com feedback do usuário
5. **Meta-Learning**: Otimiza suas próprias estratégias

## 🎓 Componentes Principais

### Core (Python Puro)
- `tensor.py`: Sistema de tensores com autograd
- `nn.py`: Camadas neurais (Linear, Attention, etc)
- `optimizer.py`: Adam, SGD

### Model
- `transformer.py`: Modelo Transformer completo
- `tokenizer.py`: BPE tokenizer próprio

### Intelligence
- `reasoning.py`: Motor de raciocínio
- `pattern_discovery.py`: Descobre padrões
- `meta_learning.py`: Aprende a aprender
- `code_understanding.py`: Analisa código

### Memory
- `vector_store.py`: Banco vetorial
- Sistema de aprendizado contínuo

## 📈 Performance

- **Treino**: ~2-4 semanas (modelo medium, 1x GPU)
- **Inferência**: ~0.5-2s por resposta (CPU)
- **Memória**: Cresce linearmente com conhecimento

## 🔧 Desenvolvimento
```bash
# Adicionar conhecimento manualmente
agent.add_knowledge(
    code="def hello(): print('oi')",
    explanation="Função que cumprimenta",
    language="python",
    tags=["básico", "função"]
)

# Analisar código
analysis = agent.analyze_code(my_code)

# Ver estatísticas
print(agent.generate_report())
```

## 🤝 Contribuindo

1. Fork o projeto
2. Crie sua feature branch
3. Commit suas mudanças
4. Push para a branch
5. Abra um Pull Request

## 📝 Licença

MIT License - veja LICENSE

## 🙏 Créditos

Desenvolvido com ❤️ usando apenas Python stdlib

## 📧 Contato

[Seu Email/GitHub]

---

**CodeMind** - Inteligência Artificial que aprende, raciocina e evolui. 🚀
```

---

## 📄 ARQUIVO 18: .gitignore
```
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Models e dados
models/*.pt
models/*.json
data/
memory/*.db
*.pkl

# Logs
*.log
training_history.json
*.png

# IDE
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db

# Config local
config.local.yaml
agent_state.pkl