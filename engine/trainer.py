"""
trainer.py - SISTEMA DE TREINO
Treina o modelo Transformer do zero
"""

import os
import time
import json
from typing import List, Dict
from core.tensor import Tensor
from core.optimizer import Adam, SGD
from model.transformer import TransformerLM
from model.tokenizer import BPETokenizer

class Trainer:
    """
    Sistema completo de treinamento
    - Preparação de dados
    - Loop de treino
    - Validação
    - Checkpoints
    - Logs
    """
    
    def __init__(self, config: Dict):
        self.config = config
        
        # Modelo
        self.model = TransformerLM(config)
        
        # Otimizador
        lr = config.get('learning_rate', 0.0001)
        if config.get('optimizer', 'adam').lower() == 'adam':
            self.optimizer = Adam(self.model.parameters(), lr=lr)
        else:
            self.optimizer = SGD(self.model.parameters(), lr=lr)
        
        # Tokenizer
        self.tokenizer = BPETokenizer(vocab_size=config['vocab_size'])
        
        # Estado de treino
        self.epoch = 0
        self.step = 0
        self.best_loss = float('inf')
        self.training_history = {
            'train_losses': [],
            'val_losses': [],
            'learning_rates': []
        }
        
        print("✓ Trainer inicializado")
    
    def prepare_data(self, data_path: str, validation_split=0.1, train_tokenizer: bool = True, build_batches: bool = True):
        """
        Prepara dados de treino
        
        Args:
            data_path: caminho para arquivo de texto ou diretório
            validation_split: proporção para validação
            train_tokenizer: se True, treina tokenizador caso não exista
            build_batches: se False, apenas garante tokenizer (não tokeniza nem cria batches)
        """
        print(f"\n📁 Preparando dados de {data_path}...")
        
        # Carrega textos
        texts = self._load_texts(data_path)
        print(f"   Total de textos: {len(texts):,}")
        
        tokenizer_path = self.config.get('tokenizer_path', 'models/tokenizer.json')
        tokenizer_dir = os.path.dirname(tokenizer_path)
        if tokenizer_dir:
            os.makedirs(tokenizer_dir, exist_ok=True)

        if train_tokenizer:
            # SEMPRE treina tokenizer quando solicitado (ignora arquivo existente)
            print("   🔧 Treinando tokenizer do zero...")
            self.tokenizer = BPETokenizer(vocab_size=self.config['vocab_size'])
            self.tokenizer.train(texts, verbose=True)
            self.tokenizer.save(tokenizer_path)
            print(f"   ✓ Tokenizer treinado: {len(self.tokenizer.encoder):,} tokens")
        elif os.path.exists(tokenizer_path):
            print(f"   📥 Carregando tokenizer: {tokenizer_path}")
            self.tokenizer.load(tokenizer_path)

        if not self.tokenizer.encoder or len(self.tokenizer.encoder) < 100:
            raise RuntimeError(f"Tokenizer inválido (só {len(self.tokenizer.encoder)} tokens). Treine novamente.")

        if not build_batches:
            return
        
        # Tokeniza tudo
        print("   🔤 Tokenizando...")
        all_tokens = []
        for text in texts:
            tokens = self.tokenizer.encode(text)
            all_tokens.extend(tokens)
        
        print(f"   Total de tokens: {len(all_tokens):,}")
        
        # Split treino/validação
        split_idx = int(len(all_tokens) * (1 - validation_split))
        train_tokens = all_tokens[:split_idx]
        val_tokens = all_tokens[split_idx:]
        
        # Cria batches
        seq_len = self.config['max_seq_len']
        
        self.train_data = self._create_batches(train_tokens, seq_len)
        self.val_data = self._create_batches(val_tokens, seq_len)
        
        print(f"   ✓ Treino: {len(self.train_data):,} sequências")
        print(f"   ✓ Validação: {len(self.val_data):,} sequências")
    
    def _load_texts(self, path: str) -> List[str]:
        """Carrega textos de arquivo ou diretório"""
        texts = []
        
        if os.path.isfile(path):
            # Arquivo único
            with open(path, 'r', encoding='utf-8') as f:
                content = f.read()
                # Split por funções/classes
                texts = self._split_code(content)
        
        elif os.path.isdir(path):
            # Diretório - processa todos .py, .js, etc
            for root, dirs, files in os.walk(path):
                for file in files:
                    if file.endswith(('.py', '.js', '.java', '.cpp', '.go')):
                        filepath = os.path.join(root, file)
                        try:
                            with open(filepath, 'r', encoding='utf-8') as f:
                                content = f.read()
                                texts.extend(self._split_code(content))
                        except:
                            pass
        
        return texts
    
    def _split_code(self, code: str) -> List[str]:
        """Split código em chunks menores"""
        # Split por funções/classes
        chunks = []
        current_chunk = []
        indent_level = 0
        
        for line in code.split('\n'):
            stripped = line.lstrip()
            
            # Detecta início de função/classe
            if stripped.startswith(('def ', 'class ', 'function ', 'const ')):
                if current_chunk:
                    chunks.append('\n'.join(current_chunk))
                    current_chunk = []
            
            current_chunk.append(line)
            
            # Se chunk muito grande, quebra
            if len(current_chunk) > 50:
                chunks.append('\n'.join(current_chunk))
                current_chunk = []
        
        if current_chunk:
            chunks.append('\n'.join(current_chunk))
        
        # Se não conseguiu split, quebra por tamanho
        if not chunks:
            chunk_size = 500  # caracteres
            chunks = [code[i:i+chunk_size] for i in range(0, len(code), chunk_size)]
        
        return chunks
    
    def _create_batches(self, tokens: List[int], seq_len: int) -> List[Dict]:
        """Cria batches de (input, target)"""
        batches = []
        
        for i in range(0, len(tokens) - seq_len, seq_len):
            input_ids = tokens[i:i+seq_len]
            target_ids = tokens[i+1:i+seq_len+1]  # Shifted by 1
            
            if len(input_ids) == seq_len and len(target_ids) == seq_len:
                batches.append({
                    'input_ids': input_ids,
                    'target_ids': target_ids
                })
        
        return batches
    
    def train(self, num_epochs: int, save_dir='models', log_interval=10):
        """
        Loop principal de treino
        
        Args:
            num_epochs: número de épocas
            save_dir: onde salvar checkpoints
            log_interval: a cada quantos steps logar
        """
        print(f"\n🚀 Iniciando treino...")
        print(f"   Épocas: {num_epochs}")
        print(f"   Batches por época: {len(self.train_data):,}")
        print(f"   Total de steps: {num_epochs * len(self.train_data):,}\n")

        os.makedirs(save_dir, exist_ok=True)
        start_time = time.time()

        for epoch in range(num_epochs):
            self.epoch = epoch
            epoch_start = time.time()

            print(f"{'='*60}")
            print(f"ÉPOCA {epoch + 1}/{num_epochs}")
            print(f"{'='*60}")

            train_loss = self._train_epoch(log_interval)
            val_loss = self._validate()

            self.training_history['train_losses'].append(train_loss)
            self.training_history['val_losses'].append(val_loss)
            self.training_history['learning_rates'].append(self.optimizer.lr)

            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self._save_checkpoint(save_dir, 'best_model.pt')
                print(f"   💾 Melhor modelo salvo! (loss: {val_loss:.4f})")

            if (epoch + 1) % 5 == 0:
                self._save_checkpoint(save_dir, f'checkpoint_epoch_{epoch+1}.pt')

            epoch_time = time.time() - epoch_start
            print(f"   ⏱️  Tempo da época: {epoch_time:.2f}s")
            print()

        total_time = time.time() - start_time
        print(f"\n✓ Treino concluído em {total_time/60:.1f} minutos")

        self._save_checkpoint(save_dir, 'final_model.pt')
        self._save_history(save_dir)
        self._plot_curves(save_dir)

    def _train_epoch(self, log_interval: int) -> float:
        """Treina uma época"""
        self.model.train()

        total_loss = 0.0
        num_batches = len(self.train_data)

        if num_batches == 0:
            print("   ⚠️  Sem batches de treino (dataset pequeno ou max_seq_len alto)")
            return 0.0

        for i, batch in enumerate(self.train_data):
            step_start = time.time()

            logits, loss = self.model(batch['input_ids'], targets=batch['target_ids'])

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            self.step += 1

            if (i + 1) % log_interval == 0:
                avg_loss = total_loss / (i + 1)
                step_time = time.time() - step_start
                if step_time <= 0:
                    step_time = 1e-9
                steps_per_sec = 1.0 / step_time

                print(f"   Step {i+1}/{num_batches} | "
                      f"Loss: {loss.item():.4f} | "
                      f"Avg: {avg_loss:.4f} | "
                      f"{steps_per_sec:.2f} steps/s")

        return total_loss / num_batches

    def _validate(self) -> float:
        """Valida o modelo"""
        self.model.eval()

        total_loss = 0.0
        num_batches = min(len(self.val_data), 100)

        if num_batches == 0:
            print("   ⚠️  Sem batches de validação")
            return 0.0

        print(f"   🔍 Validando ({num_batches} batches)...")
        for i in range(num_batches):
            batch = self.val_data[i]
            logits, loss = self.model(batch['input_ids'], targets=batch['target_ids'])
            total_loss += loss.item()

        avg_loss = total_loss / num_batches
        print(f"   📊 Loss de validação: {avg_loss:.4f}")
        return avg_loss

    def _save_checkpoint(self, save_dir: str, filename: str):
        """Salva checkpoint"""
        checkpoint_path = os.path.join(save_dir, filename)

        self.model.save(checkpoint_path)

        state = {
            'epoch': self.epoch,
            'step': self.step,
            'best_loss': self.best_loss,
            'config': self.config,
            'training_history': self.training_history
        }

        state_path = checkpoint_path.replace('.pt', '_state.json')
        with open(state_path, 'w') as f:
            json.dump(state, f, indent=2)

    def _save_history(self, save_dir: str):
        """Salva histórico de treino"""
        history_path = os.path.join(save_dir, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.training_history, f, indent=2)
        print(f"   💾 Histórico salvo: {history_path}")

    def _plot_curves(self, save_dir: str):
        """Plota curvas de treino (se matplotlib disponível)"""
        try:
            import matplotlib.pyplot as plt

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

            ax1.plot(self.training_history['train_losses'], label='Train')
            ax1.plot(self.training_history['val_losses'], label='Validation')
            ax1.set_xlabel('Época')
            ax1.set_ylabel('Loss')
            ax1.set_title('Curvas de Loss')
            ax1.legend()
            ax1.grid(True)

            ax2.plot(self.training_history['learning_rates'])
            ax2.set_xlabel('Época')
            ax2.set_ylabel('Learning Rate')
            ax2.set_title('Learning Rate Schedule')
            ax2.grid(True)

            plt.tight_layout()
            plot_path = os.path.join(save_dir, 'training_curves.png')
            plt.savefig(plot_path)
            print(f"   📈 Gráficos salvos: {plot_path}")

        except ImportError:
            print("   ℹ️  Matplotlib não disponível - pule plotagem")

    def test_generation(self, prompt: str, max_tokens=100):
        """Testa geração com prompt"""
        print(f"\n🧪 Testando geração...")
        print(f"Prompt: {prompt}")

        self.model.eval()

        prompt_ids = self.tokenizer.encode(prompt)
        generated_ids = self.model.generate(
            prompt_ids,
            max_new_tokens=max_tokens,
            temperature=0.8,
            top_k=50
        )
        generated_text = self.tokenizer.decode(generated_ids)

        print(f"\nGerado:\n{generated_text}")
        print()