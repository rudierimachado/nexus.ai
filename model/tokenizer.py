"""
model/tokenizer.py - TOKENIZADOR BPE
Byte-Pair Encoding tokenizer próprio
"""

import json
import regex as re
from collections import defaultdict, Counter

class BPETokenizer:
    """
    Tokenizador BPE (Byte-Pair Encoding)
    Usado em GPT-2, GPT-3, etc
    """
    
    def __init__(self, vocab_size=32000):
        self.vocab_size = vocab_size
        self.encoder = {}  # token -> id
        self.decoder = {}  # id -> token
        self.bpe_ranks = {}
        
        # Tokens especiais
        self.pad_token = "<PAD>"
        self.eos_token = "<EOS>"
        self.bos_token = "<BOS>"
        self.unk_token = "<UNK>"
        
        self.special_tokens = {
            self.pad_token: 0,
            self.eos_token: 1,
            self.bos_token: 2,
            self.unk_token: 3
        }
        
        # Padrão para split (preserva palavras e pontuação)
        self.pattern = re.compile(
            r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
            re.IGNORECASE
        )
    
    def train(self, texts: list, verbose=True):
        """
        Treina tokenizador em corpus
        
        Args:
            texts: lista de strings
            verbose: mostra progresso
        """
        if verbose:
            print(f"🔧 Treinando tokenizador BPE...")
            print(f"   Vocabulário alvo: {self.vocab_size:,} tokens")
        
        word_freqs = Counter()
        for text in texts:
            words = self.pattern.findall(text)
            word_freqs.update(words)

        if verbose:
            print(f"   Palavras únicas: {len(word_freqs):,}")

        vocab = set(self.special_tokens.keys())
        for word in word_freqs:
            vocab.update(list(word))

        target = max(len(vocab), int(self.vocab_size))
        if target > len(vocab):
            for word, _freq in word_freqs.most_common():
                if word in vocab:
                    continue
                vocab.add(word)
                if len(vocab) >= target:
                    break

        self.bpe_ranks = {}
        vocab_list = sorted(list(vocab))
        self.encoder = {token: idx for idx, token in enumerate(vocab_list)}
        self.decoder = {idx: token for token, idx in self.encoder.items()}

        try:
            self.special_tokens = {
                self.pad_token: int(self.encoder.get(self.pad_token, self.special_tokens.get(self.pad_token, 0))),
                self.eos_token: int(self.encoder.get(self.eos_token, self.special_tokens.get(self.eos_token, 1))),
                self.bos_token: int(self.encoder.get(self.bos_token, self.special_tokens.get(self.bos_token, 2))),
                self.unk_token: int(self.encoder.get(self.unk_token, self.special_tokens.get(self.unk_token, 3))),
            }
        except Exception:
            pass
        
        if verbose:
            print(f"✓ Tokenizador treinado: {len(self.encoder):,} tokens")
    
    def _bpe(self, word: str) -> list:
        """Aplica BPE em uma palavra"""
        if word in self.encoder:
            return [word]
        
        word = list(word)
        
        while len(word) > 1:
            # Encontra par com menor rank
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
            pairs_with_ranks = []
            for pair in pairs:
                rank = self.bpe_ranks.get(pair, float('inf'))
                pairs_with_ranks.append((rank, pair))
            
            if not pairs_with_ranks or pairs_with_ranks[0][0] == float('inf'):
                break
            
            # Mescla par com menor rank
            _, (first, second) = min(pairs_with_ranks)
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
        
        return word
    
    def encode(self, text: str) -> list:
        """
        Converte texto em token IDs
        
        Args:
            text: string
        
        Returns:
            lista de token IDs
        """
        # Split em palavras
        words = self.pattern.findall(text)
        
        # Aplica BPE em cada palavra
        tokens = []
        for word in words:
            bpe_tokens = self._bpe(word)
            tokens.extend(bpe_tokens)
        
        # Converte para IDs
        ids = []
        for token in tokens:
            if token in self.encoder:
                ids.append(self.encoder[token])
            else:
                ids.append(self.encoder[self.unk_token])
        
        return ids
    
    def decode(self, ids: list) -> str:
        """
        Converte token IDs em texto
        
        Args:
            ids: lista de token IDs
        
        Returns:
            string
        """
        tokens = []
        for id in ids:
            if id in self.decoder:
                tokens.append(self.decoder[id])
            else:
                tokens.append(self.unk_token)
        
        return ''.join(tokens)
    
    def save(self, path: str):
        """Salva tokenizador"""
        state = {
            'encoder': self.encoder,
            'decoder': {str(k): v for k, v in self.decoder.items()},
            'bpe_ranks': {f"{k[0]}|{k[1]}": v for k, v in self.bpe_ranks.items()},
            'special_tokens': self.special_tokens
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
        print(f"✓ Tokenizador salvo: {path}")
    
    def load(self, path: str):
        with open(path, 'r', encoding='utf-8') as f:
            state = json.load(f)
        
        self.encoder = state['encoder']
        self.decoder = {int(k): v for k, v in state['decoder'].items()}
        self.bpe_ranks = {
            tuple(k.split('|')): v 
            for k, v in state['bpe_ranks'].items()
        }
        file_special = state.get('special_tokens') or {}
        try:
            self.special_tokens = {
                self.pad_token: int(self.encoder.get(self.pad_token, file_special.get(self.pad_token, 0))),
                self.eos_token: int(self.encoder.get(self.eos_token, file_special.get(self.eos_token, 1))),
                self.bos_token: int(self.encoder.get(self.bos_token, file_special.get(self.bos_token, 2))),
                self.unk_token: int(self.encoder.get(self.unk_token, file_special.get(self.unk_token, 3))),
            }
        except Exception:
            self.special_tokens = file_special
        self.vocab_size = len(self.encoder)
        
        print(f"✓ Tokenizador carregado: {self.vocab_size:,} tokens")