"""
engine/trainer_np.py - TRAINER OTIMIZADO COM NUMPY
Sistema de treino de alta performance para NexusAI
Usa todos os cores da CPU e operações vetorizadas
"""

import os
import time
import json
import hashlib

_cpu_threads = str(os.cpu_count() or 4)
os.environ.setdefault('OMP_NUM_THREADS', _cpu_threads)
os.environ.setdefault('MKL_NUM_THREADS', _cpu_threads)
os.environ.setdefault('OPENBLAS_NUM_THREADS', _cpu_threads)
os.environ.setdefault('NUMEXPR_NUM_THREADS', _cpu_threads)

import numpy as np
from typing import List, Dict, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

from core.nn_np import TransformerLM
from core.optimizer_np import AdamW, WarmupCosineScheduler
from model.tokenizer import BPETokenizer


class TrainerNP:
    """
    Trainer otimizado para NexusAI
    - Operações vetorizadas com NumPy
    - Multi-threading para preparação de dados
    - Batch processing eficiente
    - Gradient accumulation para batches maiores
    """
    
    def __init__(self, config: Dict):
        self.config = config
        
        # Modelo otimizado
        print("🧠 Inicializando NexusAI Otimizado...")
        self.model = TransformerLM(config)

        try:
            mp = self.config.get('model_path')
            if isinstance(mp, str) and mp and os.path.exists(mp):
                self.model.load(mp)
        except Exception:
            pass
        
        # Otimizador AdamW (melhor para Transformers)
        lr = config.get('learning_rate', 3e-4)
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=lr,
            betas=(0.9, 0.95),
            weight_decay=0.1
        )
        
        # Tokenizer
        self.tokenizer = BPETokenizer(vocab_size=config['vocab_size'])
        
        # Dados
        self.train_data = []
        self.val_data = []
        
        # Estado
        self.step = 0
        self.best_loss = float('inf')
        self.training_history = {
            'train_losses': [],
            'val_losses': [],
            'learning_rates': []
        }

        self._token_cache = {}
        self._token_cache_lock = threading.Lock()
        self._data_lock = threading.Lock()
        
        # Multi-threading
        cpu_count = os.cpu_count() or 4
        cfg_workers = config.get('num_workers', None)
        if cfg_workers is None:
            cfg_workers = config.get('io_workers', None)
        if cfg_workers is None:
            self.num_workers = max(2, min(8, cpu_count))
        else:
            try:
                self.num_workers = max(1, int(cfg_workers))
            except Exception:
                self.num_workers = max(2, min(8, cpu_count))
        print(f"✓ Trainer inicializado ({self.num_workers} workers)")
    
    def prepare_data(self, data_source, validation_split: float = 0.1,
                     train_tokenizer: bool = True, build_sequences: bool = True):
        """
        Prepara dados de treino com multi-threading
        """

        if isinstance(data_source, (list, tuple)):
            texts = [t for t in data_source if isinstance(t, str) and t.strip()]
            print(f"\n📁 Preparando dados (lista de textos)...")
        else:
            data_path = str(data_source)
            print(f"\n📁 Preparando dados de {data_path}...")
            texts = self._load_texts_parallel(data_path)
        
        print(f"   Total de textos: {len(texts):,}")
        
        if not texts:
            raise ValueError("Nenhum texto encontrado!")
        
        # Treina tokenizer
        tokenizer_path = self.config.get('tokenizer_path', 'models/tokenizer.json')
        os.makedirs(os.path.dirname(tokenizer_path), exist_ok=True)
        
        if train_tokenizer:
            print("   🔧 Treinando tokenizer do zero...")
            self.tokenizer = BPETokenizer(vocab_size=self.config['vocab_size'])
            self.tokenizer.train(texts, verbose=True)
            self.tokenizer.save(tokenizer_path)
            print(f"   ✓ Tokenizer: {len(self.tokenizer.encoder):,} tokens")
        elif os.path.exists(tokenizer_path):
            print(f"   📥 Carregando tokenizer...")
            self.tokenizer.load(tokenizer_path)
        
        if len(self.tokenizer.encoder) < 100:
            raise ValueError(f"Tokenizer inválido ({len(self.tokenizer.encoder)} tokens)")

        if not build_sequences:
            self.train_data = []
            self.val_data = []
            return
        
        # Tokeniza em paralelo
        print("   🔤 Tokenizando em paralelo...")
        all_tokens = self._tokenize_parallel(texts)
        print(f"   Total de tokens: {len(all_tokens):,}")
        
        # Cria sequências
        seq_len = self.config['max_seq_len']
        sequences = self._create_sequences(all_tokens, seq_len)
        
        # Split treino/validação
        np.random.shuffle(sequences)
        split_idx = int(len(sequences) * (1 - validation_split))
        
        self.train_data = sequences[:split_idx]
        self.val_data = sequences[split_idx:]
        
        print(f"   ✓ Treino: {len(self.train_data):,} sequências")
        print(f"   ✓ Validação: {len(self.val_data):,} sequências")
    
    def _load_texts_parallel(self, path: str) -> List[str]:
        """Carrega textos em paralelo"""
        texts = []
        
        if os.path.isfile(path):
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            texts = self._split_code(content)
        
        elif os.path.isdir(path):
            # Lista todos os arquivos
            files = []
            for root, _, filenames in os.walk(path):
                for filename in filenames:
                    if filename.endswith(('.py', '.js', '.java', '.cpp', '.go', '.ts', '.rs')):
                        files.append(os.path.join(root, filename))
            
            # Processa em paralelo
            def read_file(filepath):
                try:
                    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                        return self._split_code(f.read())
                except:
                    return []
            
            with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
                results = list(executor.map(read_file, files))
            
            for result in results:
                texts.extend(result)
        
        return texts
    
    def _split_code(self, code: str) -> List[str]:
        """Split código em chunks"""
        chunks = []
        current = []
        
        for line in code.split('\n'):
            stripped = line.lstrip()
            
            # Novo chunk em definições
            if stripped.startswith(('def ', 'class ', 'function ', 'async def ')):
                if current:
                    chunks.append('\n'.join(current))
                    current = []
            
            current.append(line)
            
            if len(current) > 50:
                chunks.append('\n'.join(current))
                current = []
        
        if current:
            chunks.append('\n'.join(current))
        
        return [c for c in chunks if len(c.strip()) > 20]
    
    def _tokenize_parallel(self, texts: List[str]) -> List[int]:
        """Tokeniza textos em paralelo"""
        all_tokens = []
        
        def tokenize_chunk(chunk_texts):
            tokens = []
            for text in chunk_texts:
                key = hashlib.md5(text.encode('utf-8', errors='ignore')).hexdigest()
                cached = None
                with self._token_cache_lock:
                    cached = self._token_cache.get(key)
                if cached is None:
                    enc = self.tokenizer.encode(text)
                    with self._token_cache_lock:
                        self._token_cache[key] = enc
                    tokens.extend(enc)
                else:
                    tokens.extend(cached)
            return tokens
        
        # Divide em chunks para workers
        chunk_size = max(1, len(texts) // self.num_workers)
        chunks = [texts[i:i+chunk_size] for i in range(0, len(texts), chunk_size)]
        
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            results = list(executor.map(tokenize_chunk, chunks))
        
        for result in results:
            all_tokens.extend(result)
        
        return all_tokens
    
    def _create_sequences(self, tokens: List[int], seq_len: int) -> List[Dict]:
        """Cria sequências de treino"""
        sequences = []
        
        for i in range(0, len(tokens) - seq_len - 1, seq_len // 2):  # 50% overlap
            input_ids = tokens[i:i+seq_len]
            target_ids = tokens[i+1:i+seq_len+1]
            
            if len(input_ids) == seq_len and len(target_ids) == seq_len:
                sequences.append({
                    'input_ids': np.array(input_ids, dtype=np.int64),
                    'target_ids': np.array(target_ids, dtype=np.int64)
                })
        
        return sequences

    def add_texts(self, texts: List[str], max_sequences: int = 0, validation_split: float = 0.1, max_val_sequences: int = 0) -> int:
        if not texts:
            return 0
        texts = [t for t in texts if isinstance(t, str) and t.strip()]
        if not texts:
            return 0
        seq_len = int(self.config.get('max_seq_len', 768))
        all_tokens = self._tokenize_parallel(texts)
        if not all_tokens:
            return 0
        sequences = self._create_sequences(all_tokens, seq_len)
        if not sequences:
            return 0

        try:
            vs = float(validation_split)
        except Exception:
            vs = 0.1
        if vs < 0.0:
            vs = 0.0
        if vs > 0.5:
            vs = 0.5

        try:
            np.random.shuffle(sequences)
        except Exception:
            pass

        split_idx = int(len(sequences) * (1 - vs))
        if split_idx < 1:
            split_idx = len(sequences)
        train_seqs = sequences[:split_idx]
        val_seqs = sequences[split_idx:]

        with self._data_lock:
            self.train_data.extend(train_seqs)
            if val_seqs:
                self.val_data.extend(val_seqs)
            if max_sequences and max_sequences > 0 and len(self.train_data) > max_sequences:
                overflow = len(self.train_data) - max_sequences
                if overflow > 0:
                    self.train_data = self.train_data[overflow:]
            if max_val_sequences and max_val_sequences > 0 and len(self.val_data) > max_val_sequences:
                overflow = len(self.val_data) - max_val_sequences
                if overflow > 0:
                    self.val_data = self.val_data[overflow:]
        return len(sequences)
    
    def train(self, num_steps: int = 1000, batch_size: int = 4,
              gradient_accumulation: int = 4, log_interval: int = 10,
              save_dir: str = 'models', callback=None, stream_provider=None,
              save_final: bool = True, save_history: bool = True, save_best: bool = True,
              pause_event=None):
        """
        Loop de treino otimizado
        
        Args:
            num_steps: número total de steps de otimização
            batch_size: tamanho do batch por step
            gradient_accumulation: acumula gradientes para batch efetivo maior
            log_interval: intervalo de log
            save_dir: diretório para salvar modelo
            callback: função chamada a cada step (para UI)
        """
        print(f"\n🚀 Iniciando treino otimizado...")
        print(f"   Steps: {num_steps:,}")
        print(f"   Batch size: {batch_size}")
        print(f"   Gradient accumulation: {gradient_accumulation}")
        print(f"   Batch efetivo: {batch_size * gradient_accumulation}")
        print(f"   Sequências de treino: {len(self.train_data):,}")
        
        os.makedirs(save_dir, exist_ok=True)
        
        # Scheduler
        warmup_steps = min(100, num_steps // 10)
        scheduler = WarmupCosineScheduler(self.optimizer, warmup_steps, num_steps)
        
        self.model.train()
        start_time = time.time()

        perf = {
            'stream_s': 0.0,
            'sample_s': 0.0,
            'fwbw_s': 0.0,
            'optim_s': 0.0,
        }
        
        running_loss = 0.0
        best_val_loss = float('inf')

        try:
            live_every = int(self.config.get('live_checkpoint_every_n_steps', 0) or 0)
        except Exception:
            live_every = 0
        live_filename = str(self.config.get('live_checkpoint_filename', 'live_model.pt') or 'live_model.pt')
        if live_every < 0:
            live_every = 0
        
        for step in range(1, num_steps + 1):
            self.step = step
            step_start = time.time()

            if pause_event is not None:
                try:
                    while pause_event.is_set():
                        time.sleep(0.02)
                except Exception:
                    pass

            if stream_provider is not None and (step % max(1, int(log_interval)) == 0):
                t_stream0 = time.time()
                try:
                    try:
                        new_texts = stream_provider(step)
                    except TypeError:
                        new_texts = stream_provider()
                except Exception:
                    new_texts = []
                if new_texts:
                    max_sequences = int(self.config.get('stream_max_sequences', 0))
                    try:
                        max_pull = int(self.config.get('stream_texts_per_pull', 8))
                    except Exception:
                        max_pull = 8
                    new_texts = list(new_texts)[:max(1, max_pull)]
                    try:
                        self.add_texts(new_texts, max_sequences=max_sequences)
                    except Exception:
                        pass
                perf['stream_s'] += float(time.time() - t_stream0)
            
            # Gradient accumulation
            accumulated_loss = 0.0
            self.optimizer.zero_grad()
            
            for _ in range(gradient_accumulation):
                # Sample batch aleatório
                t_samp0 = time.time()
                with self._data_lock:
                    train_n = len(self.train_data)
                if train_n < batch_size:
                    continue
                batch_indices = np.random.choice(train_n, batch_size, replace=False)

                with self._data_lock:
                    batch_samples = [self.train_data[int(i)] for i in batch_indices]
                perf['sample_s'] += float(time.time() - t_samp0)
                
                for sample in batch_samples:
                    t_fwbw0 = time.time()
                    logits, loss = self.model(sample['input_ids'], sample['target_ids'])
                    perf['fwbw_s'] += float(time.time() - t_fwbw0)
                    
                    if loss is not None:
                        # Escala loss para accumulation
                        loss_val = float(loss.data[0])
                        accumulated_loss += loss_val / gradient_accumulation
                        
                        # Backward
                        loss.backward()
            
            # Optimizer step
            t_opt0 = time.time()
            self.optimizer.step()
            scheduler.step()
            perf['optim_s'] += float(time.time() - t_opt0)
            
            running_loss += float(accumulated_loss)

            if live_every and (step % max(1, live_every) == 0):
                try:
                    self._save_checkpoint(save_dir, live_filename)
                except Exception:
                    pass
            
            # Log
            if step % log_interval == 0:
                avg_loss = float(running_loss / log_interval)
                step_time = time.time() - step_start
                lr = float(scheduler.get_lr())
                
                print(f"   Step {step}/{num_steps} | "
                      f"Loss: {avg_loss:.4f} | "
                      f"LR: {lr:.2e} | "
                      f"{1/step_time:.1f} steps/s")

                try:
                    ps = dict(perf)
                    total_perf = float(ps['stream_s'] + ps['sample_s'] + ps['fwbw_s'] + ps['optim_s'])
                    if total_perf > 0:
                        print(
                            f"      perf: fwbw={ps['fwbw_s']:.1f}s | opt={ps['optim_s']:.1f}s | "
                            f"sample={ps['sample_s']:.1f}s | stream={ps['stream_s']:.1f}s"
                        )
                except Exception:
                    ps = None
                
                self.training_history['train_losses'].append(avg_loss)
                self.training_history['learning_rates'].append(lr)

                running_loss = 0.0

                if callback:
                    try:
                        callback(step, num_steps, avg_loss, ps)
                    except TypeError:
                        callback(step, num_steps, avg_loss)

                perf = {'stream_s': 0.0, 'sample_s': 0.0, 'fwbw_s': 0.0, 'optim_s': 0.0}

            # Validação periódica
            if step % (max(1, int(log_interval)) * 10) == 0:
                val_loss = self._validate()
                self.training_history['val_losses'].append(val_loss)

                if save_best and val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self._save_checkpoint(save_dir, 'best_model.pt')
                    print(f"   💾 Melhor modelo salvo! (val_loss: {val_loss:.4f})")
        
        total_time = time.time() - start_time
        print(f"\n✓ Treino concluído em {total_time/60:.1f} minutos")
        
        # Salva modelo final
        if save_final:
            self._save_checkpoint(save_dir, 'nexusai.pt')
        if save_history:
            self._save_history(save_dir)
        
        return self.training_history
    
    def _validate(self, num_samples: int = 50) -> float:
        """Valida modelo"""
        if not getattr(self, 'val_data', None) or len(self.val_data) == 0:
            return 0.0
        self.model.eval()
        
        total_loss = 0.0
        num_samples = min(num_samples, len(self.val_data))
        
        if num_samples <= 0:
            self.model.train()
            return 0.0

        indices = np.random.choice(len(self.val_data), num_samples, replace=False)
        
        for idx in indices:
            sample = self.val_data[idx]
            logits, loss = self.model(sample['input_ids'], sample['target_ids'])
            if loss is not None:
                total_loss += float(loss.data[0])
        
        self.model.train()
        
        avg_loss = float(total_loss / num_samples) if num_samples > 0 else 0.0
        print(f"   📊 Validação: {avg_loss:.4f}")
        return avg_loss
    
    def _save_checkpoint(self, save_dir: str, filename: str):
        """Salva checkpoint"""
        path = os.path.join(save_dir, filename)
        self.model.save(path)

    def _json_safe(self, obj):
        if isinstance(obj, dict):
            return {k: self._json_safe(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self._json_safe(v) for v in obj]
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        return obj
    
    def _save_history(self, save_dir: str):
        """Salva histórico de treino"""
        path = os.path.join(save_dir, 'training_history.json')
        with open(path, 'w') as f:
            json.dump(self._json_safe(self.training_history), f, indent=2)
    
    def train_single_pass(self, callback=None):
        """
        Treino single-pass: processa todas as sequências uma vez
        Mais rápido para datasets pequenos
        """
        print(f"\n🚀 Treino single-pass...")
        print(f"   Sequências: {len(self.train_data):,}")
        
        self.model.train()
        start_time = time.time()
        
        total_loss = 0.0
        num_batches = len(self.train_data)
        
        for i, sample in enumerate(self.train_data):
            # Forward + Backward
            logits, loss = self.model(sample['input_ids'], sample['target_ids'])
            
            if loss is not None:
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                total_loss += float(loss.data[0])
            
            # Progress
            if (i + 1) % 100 == 0:
                avg_loss = total_loss / (i + 1)
                elapsed = time.time() - start_time
                speed = (i + 1) / elapsed
                print(f"   {i+1}/{num_batches} | Loss: {avg_loss:.4f} | {speed:.1f} seq/s")
                
                if callback:
                    callback(i + 1, num_batches, avg_loss)
        
        final_loss = total_loss / num_batches if num_batches > 0 else 0
        total_time = time.time() - start_time
        
        print(f"\n✓ Single-pass concluído em {total_time:.1f}s")
        print(f"   Loss final: {final_loss:.4f}")
        
        return final_loss
