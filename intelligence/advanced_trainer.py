"""
intelligence/advanced_trainer.py - SISTEMA DE TREINO AVANÇADO
Treino inteligente com curriculum learning, métricas em tempo real e auto-avaliação
"""

import os
import json
import time
import random
from typing import Dict, List, Callable, Optional
from dataclasses import dataclass, asdict
from datetime import datetime

@dataclass
class TrainingMetrics:
    """Métricas de treino em tempo real"""
    epoch: int
    step: int
    loss: float
    accuracy: float
    learning_rate: float
    samples_seen: int
    time_elapsed: float
    phase: str
    difficulty: str

class AdvancedTrainer:
    """
    Sistema de treino avançado com:
    - Curriculum Learning (fácil → difícil)
    - Early Stopping inteligente
    - Métricas em tempo real
    - Auto-avaliação durante treino
    - Checkpoints automáticos
    - Learning rate scheduling
    """
    
    def __init__(self, model, tokenizer, config: Dict):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        
        # Estado do treino
        self.current_phase = 0
        self.current_epoch = 0
        self.global_step = 0
        self.best_loss = float('inf')
        self.patience_counter = 0
        
        # Histórico
        self.history = {
            'losses': [],
            'accuracies': [],
            'learning_rates': [],
            'phases': [],
            'evaluations': []
        }
        
        # Callbacks para atualização em tempo real
        self.callbacks: List[Callable] = []
        
        # Configurações
        self.patience = config.get('patience', 5)
        self.min_delta = config.get('min_delta', 0.001)
        self.checkpoint_dir = config.get('checkpoint_dir', 'models/checkpoints')
        
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        print("✓ Advanced Trainer inicializado")
    
    def add_callback(self, callback: Callable):
        """Adiciona callback para métricas em tempo real"""
        self.callbacks.append(callback)
    
    def _notify_callbacks(self, metrics: TrainingMetrics):
        """Notifica todos os callbacks"""
        for callback in self.callbacks:
            try:
                callback(asdict(metrics))
            except:
                pass
    
    def train_with_curriculum(self, curriculum: List[Dict], 
                              evaluate_fn: Callable = None) -> Dict:
        """
        Treina usando curriculum learning
        
        Args:
            curriculum: Lista de fases de treino
            evaluate_fn: Função para avaliar modelo
        
        Returns:
            Histórico completo de treino
        """
        print("\n" + "="*60)
        print("🎓 TREINO COM CURRICULUM LEARNING")
        print("="*60)
        
        total_start = time.time()
        
        for phase_idx, phase in enumerate(curriculum):
            self.current_phase = phase_idx + 1
            
            print(f"\n{'='*60}")
            print(f"📚 FASE {self.current_phase}/{len(curriculum)}: {phase['name']}")
            print(f"   Dificuldade: {phase['difficulty']}")
            print(f"   Amostras: {len(phase['samples'])}")
            print(f"   Épocas: {phase['epochs']}")
            print(f"   Learning Rate: {phase['learning_rate']}")
            print("="*60)
            
            # Ajusta learning rate
            self._set_learning_rate(phase['learning_rate'])
            
            # Treina fase
            phase_result = self._train_phase(
                samples=phase['samples'],
                epochs=phase['epochs'],
                phase_name=phase['name'],
                difficulty=phase['difficulty']
            )
            
            # Avalia após fase
            if evaluate_fn:
                eval_result = evaluate_fn(self.model)
                self.history['evaluations'].append({
                    'phase': self.current_phase,
                    'result': eval_result,
                    'timestamp': datetime.now().isoformat()
                })
                print(f"\n📊 Avaliação pós-fase: {eval_result}")
            
            # Salva checkpoint da fase
            self._save_checkpoint(f'phase_{self.current_phase}')
            
            # Early stopping global
            if self.patience_counter >= self.patience:
                print(f"\n⚠️ Early stopping ativado na fase {self.current_phase}")
                break
        
        total_time = time.time() - total_start
        
        # Resultado final
        result = {
            'total_time': total_time,
            'phases_completed': self.current_phase,
            'total_steps': self.global_step,
            'best_loss': self.best_loss,
            'history': self.history
        }
        
        print(f"\n✅ Treino concluído em {total_time/60:.1f} minutos")
        
        return result
    
    def _train_phase(self, samples: List[Dict], epochs: int, 
                     phase_name: str, difficulty: str) -> Dict:
        """Treina uma fase do curriculum"""
        phase_start = time.time()
        phase_losses = []
        
        for epoch in range(epochs):
            self.current_epoch += 1
            epoch_start = time.time()
            
            # Shuffle amostras
            random.shuffle(samples)
            
            epoch_loss = 0.0
            num_batches = 0
            
            for i, sample in enumerate(samples):
                # Prepara dados
                code = sample['code']
                tokens = self.tokenizer.encode(code)
                
                if len(tokens) < 10:
                    continue
                
                # Limita tamanho
                max_len = self.config.get('max_seq_len', 512)
                if len(tokens) > max_len:
                    tokens = tokens[:max_len]
                
                # Forward + backward
                input_ids = tokens[:-1]
                target_ids = tokens[1:]
                
                try:
                    _, loss = self.model(input_ids, targets=target_ids)
                    
                    # Backward
                    loss.backward()
                    
                    # Update (simplificado - em produção usar optimizer)
                    self._optimizer_step()
                    
                    epoch_loss += loss.item()
                    num_batches += 1
                    self.global_step += 1
                    
                    # Notifica callbacks
                    if self.global_step % 10 == 0:
                        metrics = TrainingMetrics(
                            epoch=self.current_epoch,
                            step=self.global_step,
                            loss=loss.item(),
                            accuracy=0.0,  # Calculado separadamente
                            learning_rate=self.config.get('learning_rate', 0.001),
                            samples_seen=self.global_step,
                            time_elapsed=time.time() - phase_start,
                            phase=phase_name,
                            difficulty=difficulty
                        )
                        self._notify_callbacks(metrics)
                
                except Exception as e:
                    continue
            
            # Média da época
            if num_batches > 0:
                avg_loss = epoch_loss / num_batches
                phase_losses.append(avg_loss)
                self.history['losses'].append(avg_loss)
                self.history['phases'].append(phase_name)
                
                epoch_time = time.time() - epoch_start
                print(f"   Época {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Tempo: {epoch_time:.1f}s")
                
                # Early stopping check
                if avg_loss < self.best_loss - self.min_delta:
                    self.best_loss = avg_loss
                    self.patience_counter = 0
                    self._save_checkpoint('best')
                else:
                    self.patience_counter += 1
        
        return {
            'losses': phase_losses,
            'time': time.time() - phase_start
        }
    
    def _set_learning_rate(self, lr: float):
        """Ajusta learning rate"""
        self.config['learning_rate'] = lr
        # Em produção, ajustar no optimizer
    
    def _optimizer_step(self):
        """Passo do otimizador (simplificado)"""
        lr = self.config.get('learning_rate', 0.001)
        
        for param in self.model.parameters():
            if param.grad is not None:
                for i in range(len(param.data)):
                    param.data[i] -= lr * param.grad.data[i]
            param.zero_grad()
    
    def _save_checkpoint(self, name: str):
        """Salva checkpoint"""
        path = os.path.join(self.checkpoint_dir, f'{name}.pt')
        self.model.save(path)
        
        # Salva estado do trainer
        state = {
            'current_phase': self.current_phase,
            'current_epoch': self.current_epoch,
            'global_step': self.global_step,
            'best_loss': self.best_loss,
            'history': self.history,
            'config': self.config
        }
        
        state_path = os.path.join(self.checkpoint_dir, f'{name}_state.json')
        with open(state_path, 'w') as f:
            json.dump(state, f, indent=2)
    
    def load_checkpoint(self, name: str):
        """Carrega checkpoint"""
        path = os.path.join(self.checkpoint_dir, f'{name}.pt')
        self.model.load(path)
        
        state_path = os.path.join(self.checkpoint_dir, f'{name}_state.json')
        if os.path.exists(state_path):
            with open(state_path, 'r') as f:
                state = json.load(f)
            
            self.current_phase = state['current_phase']
            self.current_epoch = state['current_epoch']
            self.global_step = state['global_step']
            self.best_loss = state['best_loss']
            self.history = state['history']
    
    def get_training_status(self) -> Dict:
        """Retorna status atual do treino"""
        return {
            'phase': self.current_phase,
            'step': self.global_step,
            'best_loss': self.best_loss,
            'patience': f"{self.patience_counter}/{self.patience}",
            'history_length': len(self.history['losses'])
        }


class SelfPlayTrainer:
    """
    Treino por Self-Play: IA gera código → executa → aprende
    
    Similar ao AlphaGo, mas para código:
    1. Gera solução para problema
    2. Executa e verifica se funciona
    3. Usa resultado como reward
    4. Atualiza modelo
    """
    
    def __init__(self, model, tokenizer, executor, config: Dict):
        self.model = model
        self.tokenizer = tokenizer
        self.executor = executor
        self.config = config
        
        # Histórico de self-play
        self.play_history = []
        
        print("✓ Self-Play Trainer inicializado")
    
    def play_round(self, problem: Dict) -> Dict:
        """
        Uma rodada de self-play
        
        Args:
            problem: Problema para resolver
        
        Returns:
            Resultado da rodada
        """
        # 1. Gera solução
        prompt = f"# {problem['description']}\n{problem['template']}\n"
        prompt_tokens = self.tokenizer.encode(prompt)
        
        generated_tokens = self.model.generate(
            prompt_tokens,
            max_new_tokens=200,
            temperature=0.8
        )
        
        generated_code = self.tokenizer.decode(generated_tokens)
        
        # 2. Executa e avalia
        evaluation = self.executor.evaluate_solution(
            generated_code, 
            problem
        )
        
        # 3. Calcula reward
        reward = self._calculate_reward(evaluation)
        
        # 4. Registra
        result = {
            'problem_id': problem['id'],
            'generated_code': generated_code,
            'evaluation': evaluation,
            'reward': reward,
            'timestamp': datetime.now().isoformat()
        }
        
        self.play_history.append(result)
        
        return result
    
    def _calculate_reward(self, evaluation: Dict) -> float:
        """Calcula reward baseado na avaliação"""
        reward = 0.0
        
        # Reward por testes passados
        if evaluation['tests_total'] > 0:
            reward += evaluation['tests_passed'] / evaluation['tests_total']
        
        # Bonus por execução sem erro
        if evaluation['success']:
            reward += 0.2
        
        # Penalidade por tempo
        if evaluation['execution_time'] > 2.0:
            reward -= 0.1
        
        return max(0.0, min(1.0, reward))
    
    def train_episode(self, problems: List[Dict], num_rounds: int = 10) -> Dict:
        """
        Treina um episódio completo
        
        Args:
            problems: Lista de problemas
            num_rounds: Número de rodadas
        
        Returns:
            Estatísticas do episódio
        """
        episode_rewards = []
        episode_successes = 0
        
        for i in range(num_rounds):
            # Escolhe problema aleatório
            problem = random.choice(problems)
            
            # Joga rodada
            result = self.play_round(problem)
            
            episode_rewards.append(result['reward'])
            if result['evaluation']['success']:
                episode_successes += 1
            
            # Atualiza modelo se reward alto
            if result['reward'] > 0.5:
                self._reinforce(result)
            
            print(f"   Round {i+1}/{num_rounds} | "
                  f"Problem: {problem['id']} | "
                  f"Reward: {result['reward']:.2f}")
        
        return {
            'total_rounds': num_rounds,
            'avg_reward': sum(episode_rewards) / len(episode_rewards),
            'success_rate': episode_successes / num_rounds,
            'rewards': episode_rewards
        }
    
    def _reinforce(self, result: Dict):
        """
        Reforça comportamento bom (simplificado)
        Em produção, usar Policy Gradient ou PPO
        """
        # Tokeniza código bem sucedido
        code = result['generated_code']
        tokens = self.tokenizer.encode(code)
        
        if len(tokens) < 10:
            return
        
        # Treina modelo nesse exemplo (supervised)
        input_ids = tokens[:-1]
        target_ids = tokens[1:]
        
        try:
            _, loss = self.model(input_ids, targets=target_ids)
            loss.backward()
            
            # Update com learning rate proporcional ao reward
            lr = self.config.get('learning_rate', 0.001) * result['reward']
            
            for param in self.model.parameters():
                if param.grad is not None:
                    for i in range(len(param.data)):
                        param.data[i] -= lr * param.grad.data[i]
                param.zero_grad()
        except:
            pass
    
    def get_statistics(self) -> Dict:
        """Retorna estatísticas do self-play"""
        if not self.play_history:
            return {'total_plays': 0}
        
        rewards = [p['reward'] for p in self.play_history]
        successes = sum(1 for p in self.play_history if p['evaluation']['success'])
        
        return {
            'total_plays': len(self.play_history),
            'avg_reward': sum(rewards) / len(rewards),
            'max_reward': max(rewards),
            'success_rate': successes / len(self.play_history),
            'recent_rewards': rewards[-10:]
        }
