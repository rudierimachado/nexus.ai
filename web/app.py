"""
web/app.py - Interface Web para Auto-Treino do CodeMind
"""

import os
import sys
import json
import threading
import subprocess
import shutil
import queue
import time
import platform
import re
from datetime import datetime
from flask import Flask, render_template, request, jsonify, redirect, url_for

# Adiciona path do projeto
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _json_safe(obj):
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, set):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, 'tolist') and type(obj).__module__.startswith('numpy'):
        try:
            return obj.tolist()
        except Exception:
            pass
    if hasattr(obj, 'item') and callable(getattr(obj, 'item')) and type(obj).__module__.startswith('numpy'):
        try:
            return obj.item()
        except Exception:
            pass
    return obj


def _append_chat_feedback(text: str):
    try:
        if not isinstance(text, str) or not text.strip():
            return
        os.makedirs(os.path.join(DATA_DIR, 'training'), exist_ok=True)
        p = os.path.join(DATA_DIR, 'training', 'chat_feedback.txt')
        with open(p, 'a', encoding='utf-8') as f:
            f.write(text.strip())
            f.write('\n\n')
    except Exception:
        return


def _format_chat_example(system: str, recent: list, user_msg: str, assistant_msg: str) -> str:
    parts = ["<CHAT>", f"System: {system.strip()}"]
    if isinstance(recent, list):
        for turn in recent:
            if not isinstance(turn, dict):
                continue
            role = (turn.get('role') or '').strip().lower()
            content = (turn.get('content') or '').strip()
            if not content:
                continue
            if role == 'user':
                parts.append(f"User: {content}")
            elif role in ('assistant', 'ai'):
                parts.append(f"Assistant: {content}")
    parts.append(f"User: {user_msg.strip()}")
    parts.append(f"Assistant: {assistant_msg.strip()}")
    return "\n".join(parts) + "\n"


def _fmt_duration(seconds: float) -> str:
    try:
        s = max(0.0, float(seconds))
    except Exception:
        return "?"
    if s < 60:
        return f"{int(s)}s"
    m = int(s // 60)
    s2 = int(s - m * 60)
    if m < 60:
        return f"{m}m {s2}s"
    h = int(m // 60)
    m2 = int(m - h * 60)
    return f"{h}h {m2}m"


def _detect_hardware() -> dict:
    info = {
        'cpu_count': os.cpu_count() or 1,
        'platform': platform.system(),
        'processor': platform.processor(),
        'gpus': []
    }
    try:
        r = subprocess.run(
            [
                'nvidia-smi',
                '--query-gpu=name,memory.total,driver_version',
                '--format=csv,noheader'
            ],
            capture_output=True,
            text=True,
            timeout=2
        )
        if r.returncode == 0:
            lines = [ln.strip() for ln in (r.stdout or '').splitlines() if ln.strip()]
            for ln in lines:
                parts = [p.strip() for p in ln.split(',')]
                if not parts:
                    continue
                gpu = {
                    'name': parts[0] if len(parts) > 0 else ln,
                    'memory_total': parts[1] if len(parts) > 1 else None,
                    'driver_version': parts[2] if len(parts) > 2 else None
                }
                info['gpus'].append(gpu)
    except Exception:
        pass
    return info


# Runtime do self-training (apenas durante treino)
_SELFTRAIN_RUNTIME = {
    'active': False,
    'phase': None,
    'pipeline': None,
    'config': {},
    'updated_at': None
}
_SELFTRAIN_LOCK = threading.Lock()

from config import get_config
from engine.trainer import Trainer

_MODEL_CACHE = {
     'model': None,
     'tokenizer': None,
     'config_key': None,
     'model_path': None,
     'tokenizer_path': None,
     'model_mtime': None,
     'tokenizer_mtime': None
 }

_TRAIN_PAUSE_EVENT = threading.Event()

app = Flask(__name__)

# ============== MÉTRICAS E TESTES ==============

# Problemas de teste para avaliar capacidade da IA
TEST_PROBLEMS = [
    {
        'id': 1,
        'name': 'Hello World',
        'difficulty': 'básico',
        'category': 'sintaxe',
        'prompt': 'Crie uma função que retorna "Hello, World!"',
        'test_code': 'assert hello_world() == "Hello, World!"',
        'expected_keywords': ['def', 'return', 'Hello']
    },
    {
        'id': 2,
        'name': 'Soma de Lista',
        'difficulty': 'básico',
        'category': 'loops',
        'prompt': 'Crie uma função que soma todos os números de uma lista',
        'test_code': 'assert soma_lista([1,2,3,4,5]) == 15',
        'expected_keywords': ['def', 'for', 'return']
    },
    {
        'id': 3,
        'name': 'Fibonacci',
        'difficulty': 'intermediário',
        'category': 'recursão',
        'prompt': 'Crie uma função que retorna o n-ésimo número de Fibonacci',
        'test_code': 'assert fibonacci(10) == 55',
        'expected_keywords': ['def', 'return', 'if']
    },
    {
        'id': 4,
        'name': 'Palíndromo',
        'difficulty': 'intermediário',
        'category': 'strings',
        'prompt': 'Crie uma função que verifica se uma string é palíndromo',
        'test_code': 'assert is_palindrome("radar") == True',
        'expected_keywords': ['def', 'return', '==']
    },
    {
        'id': 5,
        'name': 'Bubble Sort',
        'difficulty': 'intermediário',
        'category': 'algoritmos',
        'prompt': 'Implemente o algoritmo bubble sort',
        'test_code': 'assert bubble_sort([3,1,4,1,5]) == [1,1,3,4,5]',
        'expected_keywords': ['def', 'for', 'if', 'swap']
    },
    {
        'id': 6,
        'name': 'Binary Search',
        'difficulty': 'avançado',
        'category': 'algoritmos',
        'prompt': 'Implemente busca binária em uma lista ordenada',
        'test_code': 'assert binary_search([1,2,3,4,5], 3) == 2',
        'expected_keywords': ['def', 'while', 'mid', 'return']
    },
    {
        'id': 7,
        'name': 'Classe Pilha',
        'difficulty': 'avançado',
        'category': 'estruturas',
        'prompt': 'Crie uma classe Stack com métodos push, pop e is_empty',
        'test_code': 's = Stack(); s.push(1); assert s.pop() == 1',
        'expected_keywords': ['class', 'def', 'self', 'push', 'pop']
    },
    {
        'id': 8,
        'name': 'API REST',
        'difficulty': 'avançado',
        'category': 'web',
        'prompt': 'Crie um endpoint Flask que retorna JSON com lista de usuários',
        'test_code': 'response.status_code == 200',
        'expected_keywords': ['@app.route', 'jsonify', 'return']
    }
]

app.secret_key = 'codemind-secret-key-2024'

# Estado global do treino
training_state = {
    'metrics': {
        'total_files': 0,
        'total_lines': 0,
        'total_tokens': 0,
        'total_size_mb': 0,
        'languages': {},
        'capability_score': 0,
        'last_test_score': 0
    },
    'is_training': False,
    'progress': 0,
    'phase': '',
    'current_loss': 0.0,
    'status': 'idle',
    'logs': [],
    'repositories': []
}

# Diretórios
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
REPOS_DIR = os.path.join(DATA_DIR, 'repos')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Cria diretórios
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(REPOS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Arquivo para persistir repositórios
REPOS_FILE = os.path.join(DATA_DIR, 'repositories.json')

# Histórico de testes
TEST_HISTORY_FILE = os.path.join(DATA_DIR, 'test_history.json')

def load_test_history():
    if os.path.exists(TEST_HISTORY_FILE):
        with open(TEST_HISTORY_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {'tests': [], 'scores': []}

def save_test_history(history):
    with open(TEST_HISTORY_FILE, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2, ensure_ascii=False)


def load_repositories():
    """Carrega lista de repositórios salvos"""
    if os.path.exists(REPOS_FILE):
        with open(REPOS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []


def save_repositories(repos):
    """Salva lista de repositórios"""
    with open(REPOS_FILE, 'w', encoding='utf-8') as f:
        json.dump(repos, f, indent=2, ensure_ascii=False)


def add_log(message):
    """Adiciona log com timestamp"""
    timestamp = datetime.now().strftime('%H:%M:%S')
    log_entry = f"[{timestamp}] {message}"
    training_state['logs'].append(log_entry)
    # Mantém apenas últimos 100 logs
    if len(training_state['logs']) > 100:
        training_state['logs'] = training_state['logs'][-100:]
    print(log_entry)


def _chat_brain_state_path() -> str:
    try:
        os.makedirs(os.path.join(DATA_DIR, 'training'), exist_ok=True)
    except Exception:
        pass
    return os.path.join(DATA_DIR, 'training', 'chat_brain_state.json')


def _load_chat_brain_state() -> dict:
    p = _chat_brain_state_path()
    if not os.path.exists(p):
        return {'summary': '', 'topics': [], 'last_updated_at': None}
    try:
        with open(p, 'r', encoding='utf-8') as f:
            st = json.load(f) or {}
        if not isinstance(st, dict):
            return {'summary': '', 'topics': [], 'last_updated_at': None}
        if 'summary' not in st:
            st['summary'] = ''
        if 'topics' not in st or not isinstance(st.get('topics'), list):
            st['topics'] = []
        try:
            st['topics'] = [t for t in (st.get('topics') or []) if isinstance(t, str) and _is_reasonable_topic(t)]
        except Exception:
            pass
        try:
            summary = (st.get('summary') or '').strip()
            if summary:
                lines = [ln.strip() for ln in summary.splitlines() if ln.strip()]
                kept = []
                for ln in lines:
                    a_part = ''
                    try:
                        if ' | A:' in ln:
                            a_part = ln.split(' | A:', 1)[1].strip()
                    except Exception:
                        a_part = ''
                    if a_part:
                        if _looks_like_gibberish_for_memory(a_part):
                            continue
                    else:
                        if _looks_like_gibberish_for_memory(ln):
                            continue
                    kept.append(ln)
                st['summary'] = "\n".join(kept)[-1800:]
        except Exception:
            pass
        return st
    except Exception:
        return {'summary': '', 'topics': [], 'last_updated_at': None}


def _save_chat_brain_state(state: dict) -> None:
    try:
        p = _chat_brain_state_path()
        state = dict(state or {})
        state['last_updated_at'] = datetime.now().isoformat()
        with open(p, 'w', encoding='utf-8') as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
    except Exception:
        return


def _is_reasonable_topic(w: str) -> bool:
    try:
        if not isinstance(w, str):
            return False
        w = w.strip()
        if not w:
            return False
        if len(w) < 3 or len(w) > 32:
            return False
        digits = sum(1 for c in w if c.isdigit())
        letters = sum(1 for c in w if c.isalpha())
        if digits >= 4:
            return False
        if digits > 0 and (digits / max(1, len(w))) > 0.25:
            return False
        if digits >= 2 and letters > 0 and len(w) >= 12:
            return False
        if re.search(r"[A-Za-zÀ-ÿ]{2,}\d{3,}", w):
            return False
        if re.search(r"\d{3,}[A-Za-zÀ-ÿ]{2,}", w):
            return False
        return True
    except Exception:
        return False


def _looks_like_gibberish_for_memory(text: str) -> bool:
    try:
        t = (text or '').strip()
        if not t:
            return False
        if '```' in t or 'def ' in t or 'class ' in t or 'traceback' in t.lower():
            return False
        if len(t) < 40:
            return False
        weird = re.findall(r"[A-Za-zÀ-ÿ]{2,}\d{3,}", t)
        if len(weird) >= 2:
            return True
        digits = sum(1 for c in t if c.isdigit())
        letters = sum(1 for c in t if c.isalpha())
        if digits >= 24 and digits > letters:
            return True
        words = re.findall(r"[A-Za-zÀ-ÿ]{3,}", t)
        if len(words) <= 2 and len(t) > 80:
            return True
        return False
    except Exception:
        return False


def _extract_topics(text: str, limit: int = 12) -> list:
    try:
        if not isinstance(text, str):
            return []
        t = text.lower()
        words = re.findall(r"[a-zA-ZÀ-ÿ0-9_+#]{3,}", t)
        stop = {
            'isso', 'aquele', 'aquela', 'para', 'com', 'sem', 'por', 'uma', 'uns', 'umas', 'você', 'vc',
            'que', 'como', 'qual', 'quais', 'onde', 'quando', 'porque', 'pois', 'tudo', 'bem', 'ola', 'olá',
            'oi', 'hello', 'hey', 'pra', 'pro', 'minha', 'meu', 'sua', 'seu', 'estou', 'está', 'ta', 'tá',
            'quer', 'quero', 'pode', 'posso', 'faz', 'fazer', 'sobre', 'apenas', 'só'
        }
        freq = {}
        for w in words:
            if w in stop:
                continue
            if len(w) > 32:
                continue
            if not _is_reasonable_topic(w):
                continue
            freq[w] = freq.get(w, 0) + 1
        top = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
        return [k for k, _ in top[:max(1, int(limit))]]
    except Exception:
        return []


def _update_chat_brain_memory(user_text: str, assistant_text: str = '') -> dict:
    st = _load_chat_brain_state()
    try:
        max_chars = 1800
        topics = list(st.get('topics') or [])
        assistant_ok = not _looks_like_gibberish_for_memory(assistant_text)
        new_topics = _extract_topics((user_text or '') + "\n" + ((assistant_text or '') if assistant_ok else ''), limit=16)
        for tp in new_topics:
            if tp not in topics:
                topics.append(tp)
        try:
            topics = [t for t in topics if _is_reasonable_topic(t)]
        except Exception:
            topics = topics
        topics = topics[-30:]

        snip_user = (user_text or '').strip().replace('\r', ' ')
        snip_ass = ((assistant_text or '') if assistant_ok else '').strip().replace('\r', ' ')
        if len(snip_user) > 300:
            snip_user = snip_user[:300] + '...'
        if len(snip_ass) > 300:
            snip_ass = snip_ass[:300] + '...'

        summary = (st.get('summary') or '').strip()
        add_line = ''
        if snip_user:
            add_line += f"U: {snip_user}"
        if snip_ass:
            add_line += (" | " if add_line else "") + f"A: {snip_ass}"
        if add_line:
            summary = (summary + "\n" + add_line).strip() if summary else add_line
        if len(summary) > max_chars:
            summary = summary[-max_chars:]

        st['topics'] = topics
        st['summary'] = summary
        _save_chat_brain_state(st)
    except Exception:
        pass
    return st


def _chat_brain_route(message: str) -> dict:
    msg = (message or '').strip()
    ml = msg.lower()

    meta_triggers = {
        'o que vc sabe', 'oq vc sabe', 'o que você sabe', 'oq você sabe',
        'o que voce sabe', 'oq voce sabe',
        'qual modelo', 'qual checkpoint', 'qual tokenizer', 'status', 'estado',
        'quanto aprendeu', 'o que aprendeu', 'foi treinado', 'treinou',
        'em que repo', 'quais repos', 'quais repositórios', 'que repos'
    }
    if any(t in ml for t in meta_triggers):
        repos = []
        try:
            repos = [r.get('name') for r in load_repositories() if isinstance(r, dict) and r.get('enabled', True) and r.get('name')]
        except Exception:
            repos = []

        live_model_path = os.path.join(MODELS_DIR, 'live_model.pt')
        nexus_model_path = os.path.join(MODELS_DIR, 'nexusai.pt')
        best_model_path = os.path.join(MODELS_DIR, 'best_model.pt')
        tokenizer_path = os.path.join(MODELS_DIR, 'tokenizer.json')

        model_path = None
        for p in (live_model_path, nexus_model_path, best_model_path):
            if os.path.exists(p):
                model_path = p
                break

        st = _load_chat_brain_state()
        topics = st.get('topics') or []
        summary = st.get('summary') or ''
        top_topics = ', '.join(topics[-10:]) if topics else '—'

        try:
            inc_state_path = os.path.join(DATA_DIR, 'training', 'incremental_state.json')
            inc = {}
            if os.path.exists(inc_state_path):
                with open(inc_state_path, 'r', encoding='utf-8') as f:
                    inc = json.load(f) or {}
            gs = int((inc or {}).get('global_step', 0) or 0)
        except Exception:
            gs = 0

        repo_txt = (', '.join(repos[:6]) + ('...' if len(repos) > 6 else '')) if repos else '—'
        resp = (
            f"Treino ativo: {bool(training_state.get('is_training'))}\n"
            f"Repos ativos: {repo_txt}\n"
            f"Checkpoint carregável: {os.path.basename(model_path) if model_path else '—'}\n"
            f"Tokenizer: {'ok' if os.path.exists(tokenizer_path) else '—'}\n"
            f"Global steps (aprox): {gs}\n"
            f"Tópicos recentes: {top_topics}\n"
            f"Memória curta: {summary[-500:] if summary else '—'}"
        )
        return {'handled': True, 'response': resp, 'source': 'brain'}

    return {'handled': False}


def _force_remove_dir(path):
    """Remove diretório forçadamente no Windows"""
    import shutil
    import stat
    
    def remove_readonly(func, path, excinfo):
        """Callback para remover arquivos readonly"""
        os.chmod(path, stat.S_IWRITE)
        func(path)
    
    try:
        shutil.rmtree(path, onerror=remove_readonly)
        return True
    except Exception as e:
        # Fallback: comando do sistema
        if os.name == 'nt':
            subprocess.run(['cmd', '/c', 'rmdir', '/s', '/q', path], capture_output=True, shell=True)
        else:
            subprocess.run(['rm', '-rf', path], capture_output=True)
        return not os.path.exists(path)


def clone_repository(repo_url):
    """Clona um repositório GitHub"""
    try:
        # Extrai nome do repo
        repo_name = repo_url.rstrip('/').split('/')[-1].replace('.git', '')
        repo_path = os.path.join(REPOS_DIR, repo_name)
        
        # Verifica se repo existe e tem arquivos (não só .git)
        needs_clone = False
        if os.path.exists(repo_path):
            # Verifica se tem arquivos além de .git
            contents = os.listdir(repo_path)
            has_files = any(f != '.git' for f in contents)
            if has_files:
                add_log(f"📁 Repositório {repo_name} já existe, atualizando...")
                subprocess.run(['git', 'pull'], cwd=repo_path, capture_output=True)
            else:
                add_log(f"⚠️ Repositório {repo_name} está vazio, re-clonando...")
                _force_remove_dir(repo_path)
                needs_clone = True
        else:
            needs_clone = True
        
        if needs_clone:
            # Garante que diretório não existe
            if os.path.exists(repo_path):
                _force_remove_dir(repo_path)
            
            add_log(f"📥 Clonando {repo_url}...")
            result = subprocess.run(
                ['git', 'clone', '--depth', '1', repo_url, repo_path],
                capture_output=True,
                text=True,
                timeout=300
            )
            if result.returncode != 0:
                add_log(f"❌ Erro ao clonar: {result.stderr}")
                return None
        
        add_log(f"✓ Repositório {repo_name} pronto")
        return repo_path
    except subprocess.TimeoutExpired:
        add_log(f"❌ Timeout ao clonar repositório (5 min)")
        return None
    except Exception as e:
        add_log(f"❌ Erro: {str(e)}")
        return None


def extract_code_files(repo_path, return_stats: bool = False):
    """Extrai arquivos de código do repositório"""
    code_extensions = {'.py', '.js', '.ts', '.java', '.c', '.cpp', '.h', '.cs', '.go', '.rs', '.rb'}
    code_files = []

    stats = {
        'seen': 0,
        'kept': 0,
        'skipped_dir': 0,
        'skipped_small': 0,
        'skipped_large': 0,
        'skipped_binary': 0,
        'skipped_noise': 0,
        'skipped_minified': 0,
    }

    skip_dirs = {
        '.git', 'node_modules', '__pycache__', 'venv', '.venv', 'dist', 'build',
        '.idea', '.vscode', '.pytest_cache', '.mypy_cache', '.tox', '.gradle',
        'vendor', 'third_party', 'extern', 'target', 'out', 'coverage',
        '.next', '.nuxt', '.svelte-kit', '.cache'
    }
    noise_files = {
        'package-lock.json', 'yarn.lock', 'pnpm-lock.yaml',
        'poetry.lock', 'pipfile.lock', 'go.sum', 'cargo.lock',
        'gemfile.lock', 'composer.lock'
    }

    max_bytes = 500_000

    for root, dirs, files in os.walk(repo_path):
        before = len(dirs)
        dirs[:] = [d for d in dirs if d not in skip_dirs and not d.startswith('.')]
        stats['skipped_dir'] += max(0, before - len(dirs))

        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext not in code_extensions:
                continue

            stats['seen'] += 1
            filepath = os.path.join(root, file)
            rel = os.path.relpath(filepath, repo_path).replace('\\', '/').lower()
            name_l = file.lower()

            if name_l in noise_files:
                stats['skipped_noise'] += 1
                continue
            if name_l.endswith('.map'):
                stats['skipped_noise'] += 1
                continue
            if '.min.' in name_l and ext in {'.js', '.ts'}:
                stats['skipped_minified'] += 1
                continue
            if any(seg in rel for seg in ['/dist/', '/build/', '/vendor/', '/third_party/', '/extern/', '/generated/']):
                stats['skipped_noise'] += 1
                continue

            try:
                size = os.path.getsize(filepath)
                if size > max_bytes:
                    stats['skipped_large'] += 1
                    continue
            except Exception:
                pass

            try:
                with open(filepath, 'rb') as bf:
                    head = bf.read(2048)
                if b'\x00' in head:
                    stats['skipped_binary'] += 1
                    continue
            except Exception:
                pass

            try:
                with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()

                if len(content) <= 100:
                    stats['skipped_small'] += 1
                    continue

                try:
                    lines = content.splitlines()
                    if lines:
                        max_line = max(len(ln) for ln in lines[:2000])
                        if max_line >= 1200 and len(content) >= 5000:
                            stats['skipped_minified'] += 1
                            continue
                except Exception:
                    pass

                score = 0.0
                if '/src/' in rel:
                    score += 3.0
                if '/lib/' in rel:
                    score += 2.0
                if '/include/' in rel:
                    score += 2.0
                if '/app/' in rel:
                    score += 1.5
                if '/test' in rel or '/tests' in rel:
                    score += 0.5
                if '/examples/' in rel or '/example/' in rel:
                    score -= 0.5

                code_files.append({
                    'path': filepath,
                    'content': content,
                    'extension': ext,
                    'quality_score': score
                })
                stats['kept'] += 1
            except Exception:
                continue

    try:
        code_files.sort(key=lambda d: float(d.get('quality_score', 0.0)), reverse=True)
    except Exception:
        pass

    if return_stats:
        return code_files, stats
    return code_files


def extract_documentation_files(repo_path, return_stats: bool = False):
    doc_extensions = {'.md', '.rst', '.txt'}
    doc_files = []

    stats = {
        'seen': 0,
        'kept': 0,
        'skipped_dir': 0,
        'skipped_small': 0,
        'skipped_large': 0,
        'skipped_binary': 0,
        'skipped_noise': 0,
    }

    skip_dirs = {
        '.git', 'node_modules', '__pycache__', 'venv', '.venv', 'dist', 'build',
        '.idea', '.vscode', '.pytest_cache', '.mypy_cache', '.tox', '.gradle',
        'vendor', 'third_party', 'extern', 'target', 'out', 'coverage',
        '.next', '.nuxt', '.svelte-kit', '.cache'
    }

    max_bytes = 300_000

    for root, dirs, files in os.walk(repo_path):
        before = len(dirs)
        dirs[:] = [d for d in dirs if d not in skip_dirs and not d.startswith('.')]
        stats['skipped_dir'] += max(0, before - len(dirs))

        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext in doc_extensions or file.lower() in {'readme', 'readme.md', 'readme.txt', 'readme.rst'}:
                stats['seen'] += 1
                filepath = os.path.join(root, file)
                try:
                    try:
                        size = os.path.getsize(filepath)
                        if size > max_bytes:
                            stats['skipped_large'] += 1
                            continue
                    except Exception:
                        pass

                    try:
                        with open(filepath, 'rb') as bf:
                            head = bf.read(2048)
                        if b'\x00' in head:
                            stats['skipped_binary'] += 1
                            continue
                    except Exception:
                        pass

                    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                        content = f.read()
                        if len(content) > 50:
                            if len(content) > 20000:
                                content = content[:20000]
                            doc_files.append({
                                'path': filepath,
                                'content': content,
                                'extension': ext or 'doc'
                            })
                            stats['kept'] += 1
                        else:
                            stats['skipped_small'] += 1
                except:
                    pass

    if return_stats:
        return doc_files, stats
    return doc_files


def _load_latest_ai_report():
    reports_dir = os.path.join(DATA_DIR, 'reports')
    if not os.path.exists(reports_dir):
        return None
    files = [
        f for f in os.listdir(reports_dir)
        if f.endswith('.json') and (f.startswith('ai_report_') or f.startswith('nexusai_report_'))
    ]
    if not files:
        return None
    files_with_mtime = []
    for f in files:
        try:
            p = os.path.join(reports_dir, f)
            files_with_mtime.append((os.path.getmtime(p), p))
        except Exception:
            continue
    if not files_with_mtime:
        return None
    files_with_mtime.sort(key=lambda t: t[0], reverse=True)
    path = files_with_mtime[0][1]
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except:
        return None


def _file_info(path: str):
    try:
        if not path or not os.path.exists(path):
            return {'exists': False}
        size_bytes = os.path.getsize(path)
        mtime = os.path.getmtime(path)
        return {
            'exists': True,
            'path': path,
            'size_bytes': int(size_bytes),
            'size_mb': round(size_bytes / (1024 * 1024), 3),
            'mtime': float(mtime)
        }
    except Exception as e:
        return {'exists': False, 'error': str(e)}


def _training_artifacts_summary():
    corpus_path = os.path.join(DATA_DIR, 'training', 'nexusai_corpus.txt')
    tokenizer_path = os.path.join(MODELS_DIR, 'tokenizer.json')
    history_path = os.path.join(MODELS_DIR, 'training_history.json')
    nexusai_path = os.path.join(MODELS_DIR, 'nexusai.pt')
    best_model_path = os.path.join(MODELS_DIR, 'best_model.pt')
    reports_dir = os.path.join(DATA_DIR, 'reports')

    reports = []
    latest_report = None
    if os.path.exists(reports_dir):
        try:
            for f in os.listdir(reports_dir):
                if not (f.endswith('.json') and (f.startswith('ai_report_') or f.startswith('nexusai_report_'))):
                    continue
                p = os.path.join(reports_dir, f)
                reports.append({
                    'name': f,
                    'path': p,
                    'mtime': float(os.path.getmtime(p)),
                    'size_bytes': int(os.path.getsize(p))
                })
            reports.sort(key=lambda r: r['mtime'], reverse=True)
            latest_report = reports[0] if reports else None
        except Exception:
            reports = []

    vocab_size = 0
    if os.path.exists(tokenizer_path):
        try:
            with open(tokenizer_path, 'r', encoding='utf-8') as f:
                tok = json.load(f)
            encoder = tok.get('encoder') or {}
            vocab_size = int(len(encoder))
        except Exception:
            vocab_size = 0

    history = None
    if os.path.exists(history_path):
        try:
            with open(history_path, 'r', encoding='utf-8') as f:
                history = json.load(f)
        except Exception:
            history = None

    train_steps = 0
    last_loss = 0.0
    if isinstance(history, dict):
        tl = history.get('train_losses') or []
        train_steps = int(len(tl))
        if tl:
            try:
                last_loss = float(tl[-1])
            except Exception:
                last_loss = 0.0

    enabled_repos = [r for r in load_repositories() if r.get('enabled', True)]

    return {
        'is_training': bool(training_state.get('is_training')),
        'status': training_state.get('status'),
        'phase': training_state.get('phase'),
        'progress': training_state.get('progress'),
        'enabled_repos': int(len(enabled_repos)),
        'artifacts': {
            'corpus': _file_info(corpus_path),
            'tokenizer': {**_file_info(tokenizer_path), 'vocab_size': vocab_size},
            'history': {**_file_info(history_path), 'train_steps': train_steps, 'last_loss': last_loss},
            'model_nexusai': _file_info(nexusai_path),
            'model_best': _file_info(best_model_path)
        },
        'reports': {
            'count': int(len(reports)),
            'latest': latest_report,
            'items': reports[:20]
        }
    }


def run_training(config):
    """Executa treino NexusAI OTIMIZADO - usa NumPy + multi-threading"""
    global training_state
    
    try:
        training_state['is_training'] = True
        training_state['status'] = 'preparing'
        training_state['progress'] = 0
        
        add_log("🚀 NexusAI OTIMIZADO - Iniciando análise e aprendizado...")

        hw = _detect_hardware()
        cpu_desc = (hw.get('processor') or '').strip()
        cpu_count = hw.get('cpu_count')
        add_log(f"🖥️ Hardware: CPU={cpu_desc or 'desconhecido'} | cores={cpu_count}")
        gpus = hw.get('gpus') or []
        if gpus:
            try:
                gpu_names = [g.get('name') for g in gpus if isinstance(g, dict) and g.get('name')]
                add_log(f"🧩 GPUs detectadas: {len(gpus)} | {', '.join(gpu_names) if gpu_names else 'NVIDIA'}")
            except Exception:
                add_log(f"🧩 GPUs detectadas: {len(gpus)}")
        else:
            add_log("🧩 GPUs detectadas: 0")
        add_log("ℹ️ Treino atual: backend NumPy/CPU (TrainerNP). GPU será usada apenas se o backend for migrado para CUDA.")
        
        repos = [r for r in load_repositories() if r.get('enabled', True)]
        repos = [r for r in repos if os.path.exists(os.path.join(REPOS_DIR, r['name']))]
        if not repos:
            add_log("❌ Nenhum repositório habilitado encontrado!")
            training_state['status'] = 'error'
            training_state['is_training'] = False
            return

        os.makedirs(os.path.join(DATA_DIR, 'training'), exist_ok=True)
        os.makedirs(os.path.join(DATA_DIR, 'reports'), exist_ok=True)

        training_state['status'] = 'training'

        add_log("🧠 Inicializando NexusAI Otimizado...")
        
        # Usa o novo trainer otimizado com NumPy
        from engine.trainer_np import TrainerNP
        trainer = TrainerNP(config)

        from intelligence.data_pipeline import DataPipeline
        pipeline = DataPipeline(
            DATA_DIR,
            enable_augmentation=bool(config.get('synthetic_data', True)),
            augmentation_ratio=float(config.get('synthetic_ratio', 0.15)),
            max_aug_per_sample=int(config.get('synthetic_max_per_sample', 2)),
            enable_bug_pairs=bool(config.get('synthetic_bug_pairs', False)),
            seed=int(config.get('synthetic_seed', 1337))
        )

        def _safe_int(v, default: int) -> int:
            try:
                return int(v)
            except Exception:
                return int(default)

        def _safe_float(v, default: float) -> float:
            try:
                return float(v)
            except Exception:
                return float(default)

        incremental_enabled = bool(config.get('incremental_enabled', False))
        micro_batch_files = max(1, _safe_int(config.get('incremental_micro_batch_files', 80), 80))
        steps_per_batch = max(1, _safe_int(config.get('incremental_steps_per_batch', 30), 30))
        incremental_val_split = _safe_float(config.get('incremental_validation_split', 0.1), 0.1)
        incremental_state_path = str(
            config.get('incremental_state_path') or os.path.join(DATA_DIR, 'training', 'incremental_state.json')
        )
        incremental_finalize_full = bool(config.get('incremental_finalize_full_curriculum', False))
        try:
            incremental_max_sequences = _safe_int(config.get('incremental_max_sequences', 120000), 120000)
        except Exception:
            incremental_max_sequences = 120000
        try:
            incremental_max_val_sequences = _safe_int(config.get('incremental_max_val_sequences', 20000), 20000)
        except Exception:
            incremental_max_val_sequences = 20000

        nl_warmup_enabled = bool(config.get('nl_warmup_enabled', True))
        nl_warmup_steps = max(0, _safe_int(config.get('nl_warmup_steps', 40), 40))
        nl_warmup_max_sequences = max(0, _safe_int(config.get('nl_warmup_max_sequences', 5000), 5000))

        def _ptbr_warmup_texts():
            system = (
                "Você é o CodeMind, um assistente de programação. "
                "Responda em português do Brasil, com clareza e objetividade. "
                "Não faça smalltalk. Se não houver contexto técnico, peça detalhes. "
                "Priorize exemplos e código curto quando fizer sentido."
            )
            pairs = [
                (
                    "Explique rapidamente o que é uma função pura e dê um exemplo em Python.",
                    "Uma função pura é aquela que, para as mesmas entradas, sempre retorna as mesmas saídas e não causa efeitos colaterais (não altera estado externo).\n\nExemplo em Python:\n```python\ndef soma(a, b):\n    return a + b\n```"
                ),
                (
                    "Qual a diferença entre lista e tupla em Python?",
                    "Lista (`list`) é mutável (você pode alterar, adicionar, remover itens). Tupla (`tuple`) é imutável (o conteúdo não muda).\n\nExemplo:\n```python\nl = [1, 2]; l.append(3)\nt = (1, 2)\n```"
                ),
                (
                    "Estou recebendo `TypeError: unsupported operand type(s)`; o que normalmente significa?",
                    "Geralmente significa que você tentou aplicar um operador (como `+`, `-`, `*`) em tipos incompatíveis (ex: string com int). Verifique os tipos das variáveis e faça conversão explícita (`int()`, `str()`) quando necessário."
                ),
                (
                    "Como debugar um erro em Python de forma rápida?",
                    "Passos rápidos: (1) leia o traceback de baixo para cima, (2) confirme os valores/tipos com `print()` ou `logging`, (3) isole o menor caso que reproduz, (4) se preciso use `breakpoint()` para inspecionar variáveis."
                ),
                (
                    "Dado um trecho de código, como você decide se precisa de mais contexto?",
                    "Eu peço mais contexto quando: falta entrada/saída esperada, faltam mensagens de erro, ou não sei ambiente/versões. Eu tento fazer 1-2 perguntas objetivas antes de assumir."
                ),
            ]
            out = []
            for u, a in pairs:
                try:
                    out.append(_format_chat_example(system, [], u, a))
                except Exception:
                    continue
            return out

        report = {
            'timestamp': datetime.now().isoformat(),
            'model_name': 'NexusAI',
            'config': {
                'vocab_size': config.get('vocab_size'),
                'embed_dim': config.get('embed_dim'),
                'num_layers': config.get('num_layers'),
                'num_heads': config.get('num_heads'),
                'max_seq_len': config.get('max_seq_len'),
                'learning_rate': config.get('learning_rate')
            },
            'repos': [],
            'global': {
                'languages': {},
                'skills': {},
                'docs': {'files': 0, 'chars': 0},
                'code': {'files': 0, 'lines': 0, 'chars': 0}
            },
            'benchmarks': None
        }

        train_losses = []
        total_repos = len(repos)

        # FASE 1: Analisar todos os repositórios
        add_log(f"📊 Fase 1: Analisando {total_repos} repositório(s)...")
        
        all_code_content = []
        all_doc_content = []
        repo_entries = []
        all_samples = []

        # Modo incremental: treina por micro-etapas (lotes de arquivos) e persiste progresso
        incremental_state = {}
        if incremental_enabled:
            try:
                if os.path.exists(incremental_state_path):
                    with open(incremental_state_path, 'r', encoding='utf-8') as sf:
                        incremental_state = json.load(sf) or {}
            except Exception:
                incremental_state = {}

        for repo_idx, repo in enumerate(repos):
            if training_state.get('status') == 'stopping':
                add_log("⏹ Treino interrompido pelo usuário")
                break

            repo_name = repo['name']
            repo_path = os.path.join(REPOS_DIR, repo_name)
            
            progress = int(((repo_idx + 1) / total_repos) * 30)  # 0-30%
            training_state['progress'] = progress
            
            add_log(f"🔍 Analisando: {repo_name}")

            code_files, code_stats = extract_code_files(repo_path, return_stats=True)
            doc_files, doc_stats = extract_documentation_files(repo_path, return_stats=True)

            try:
                max_code_files = int(config.get('repo_max_code_files', 0))
            except Exception:
                max_code_files = 0
            try:
                max_doc_files = int(config.get('repo_max_doc_files', 0))
            except Exception:
                max_doc_files = 0

            if max_code_files > 0 and len(code_files) > max_code_files:
                code_files = code_files[:max_code_files]

            if max_doc_files > 0 and len(doc_files) > max_doc_files:
                doc_files = doc_files[:max_doc_files]

            repo_lines = sum(f['content'].count('\n') + 1 for f in code_files)
            repo_code_chars = sum(len(f['content']) for f in code_files)
            repo_doc_chars = sum(len(f['content']) for f in doc_files)

            add_log(
                f"   📁 Código: {len(code_files)} mantidos (visto={int((code_stats or {}).get('seen', 0))}) | {repo_lines} linhas"
            )
            add_log(
                f"   📄 Docs: {len(doc_files)} mantidos (visto={int((doc_stats or {}).get('seen', 0))})"
            )
            if max_code_files > 0:
                add_log(f"   🎯 Limite código por repo: {max_code_files}")
            if max_doc_files > 0:
                add_log(f"   🎯 Limite docs por repo: {max_doc_files}")

            for f in code_files:
                ext = f.get('extension', '')
                report['global']['languages'][ext] = report['global']['languages'].get(ext, 0) + 1
                all_code_content.append(f['content'])
            
            for f in doc_files:
                all_doc_content.append(f['content'])

            report['global']['code']['files'] += len(code_files)
            report['global']['code']['lines'] += repo_lines
            report['global']['code']['chars'] += repo_code_chars
            report['global']['docs']['files'] += len(doc_files)
            report['global']['docs']['chars'] += repo_doc_chars

            # Analisa padrões e skills (full scan) OU incremental por lotes
            samples = []
            if incremental_enabled:
                tokenizer_path = config.get('tokenizer_path') or os.path.join(MODELS_DIR, 'tokenizer.json')
                repo_key = f"{repo_name}"
                repo_prog = {}
                try:
                    repo_prog = dict((incremental_state.get('repos') or {}).get(repo_key) or {})
                except Exception:
                    repo_prog = {}

                start_batch = max(0, _safe_int(repo_prog.get('batch_idx', 0), 0))

                try:
                    global_step = _safe_int(incremental_state.get('global_step', 0), 0)
                except Exception:
                    global_step = 0

                # Tokenizer: treina uma vez quando não existir
                if not os.path.exists(tokenizer_path):
                    add_log("🔤 (incremental) Treinando tokenizer inicial...")
                    # usa subset de textos do repo atual pra bootstrap
                    bootstrap_texts = []
                    try:
                        bootstrap_texts.extend([x.get('content') for x in code_files[:min(200, len(code_files))] if isinstance(x, dict) and x.get('content')])
                        bootstrap_texts.extend([x.get('content') for x in doc_files[:min(60, len(doc_files))] if isinstance(x, dict) and x.get('content')])
                    except Exception:
                        bootstrap_texts = []
                    trainer.prepare_data(bootstrap_texts, train_tokenizer=True, build_sequences=False)
                    trainer.tokenizer.save(tokenizer_path)

                # Se já existe, carrega
                try:
                    if os.path.exists(tokenizer_path):
                        trainer.tokenizer.load(tokenizer_path)
                except Exception:
                    pass

                warmup_done = False
                try:
                    warmup_done = bool(incremental_state.get('nl_warmup_done'))
                except Exception:
                    warmup_done = False

                if nl_warmup_enabled and not warmup_done:
                    warmup_texts = _ptbr_warmup_texts()
                    if warmup_texts:
                        add_log(f"🗣️ (warmup) PT-BR: {len(warmup_texts)} exemplos curtos")
                        try:
                            trainer.add_texts(
                                warmup_texts,
                                max_sequences=int(nl_warmup_max_sequences),
                                validation_split=float(0.0),
                                max_val_sequences=int(0)
                            )
                        except Exception:
                            pass
                        if nl_warmup_steps > 0:
                            try:
                                trainer.train(
                                    num_steps=int(nl_warmup_steps),
                                    batch_size=int(config.get('batch_size', 4)),
                                    gradient_accumulation=int(config.get('grad_accum', 2)),
                                    log_interval=max(5, int(min(nl_warmup_steps, 20))),
                                    save_dir=MODELS_DIR,
                                    callback=None,
                                    stream_provider=None,
                                    save_final=False,
                                    save_history=True,
                                    save_best=True,
                                    pause_event=_TRAIN_PAUSE_EVENT
                                )
                            except Exception:
                                pass
                        try:
                            incremental_state['nl_warmup_done'] = True
                            with open(incremental_state_path, 'w', encoding='utf-8') as sf:
                                json.dump(incremental_state, sf, indent=2, ensure_ascii=False)
                        except Exception:
                            pass

                # Lotes de arquivos (micro-etapas)
                total_files = len(code_files)
                batch_count = (total_files + micro_batch_files - 1) // micro_batch_files
                add_log(f"🧩 (incremental) {repo_name}: {total_files} arquivos em {batch_count} micro-etapas")

                for b in range(start_batch, batch_count):
                    if training_state.get('status') == 'stopping':
                        add_log("⏹ Treino interrompido pelo usuário")
                        break

                    b0 = b * micro_batch_files
                    b1 = min(total_files, (b + 1) * micro_batch_files)
                    batch_files = code_files[b0:b1]

                    batch_texts = []
                    try:
                        batch_texts = [x.get('content') for x in batch_files if isinstance(x, dict) and x.get('content')]
                    except Exception:
                        batch_texts = []

                    # Extrai samples incrementais a partir do conteúdo já carregado
                    for x in batch_files:
                        try:
                            ext = (x.get('extension') or '').lower()
                            lang_map = {
                                '.py': 'python', '.js': 'javascript', '.ts': 'typescript',
                                '.java': 'java', '.go': 'go', '.rs': 'rust', '.cpp': 'cpp', '.c': 'c'
                            }
                            language = lang_map.get(ext)
                            if not language:
                                continue
                            c = x.get('content')
                            src = x.get('path') or f"{repo_name}:{b}:{ext}"
                            file_samples = pipeline.process_file_content(c, src, language)
                            if file_samples:
                                samples.extend(file_samples)
                        except Exception:
                            continue

                    added = 0
                    try:
                        added = int(trainer.add_texts(
                            batch_texts,
                            max_sequences=int(incremental_max_sequences),
                            validation_split=float(incremental_val_split),
                            max_val_sequences=int(incremental_max_val_sequences)
                        ) or 0)
                    except Exception:
                        added = 0

                    add_log(f"   🔹 micro-etapa {b+1}/{batch_count}: arquivos {b0+1}-{b1} | +{added} seq")

                    # Treina um pouco por micro-etapa
                    try:
                        trainer.train(
                            num_steps=int(steps_per_batch),
                            batch_size=int(config.get('batch_size', 4)),
                            gradient_accumulation=int(config.get('grad_accum', 2)),
                            log_interval=max(5, int(min(steps_per_batch, 20))),
                            save_dir=MODELS_DIR,
                            callback=None,
                            stream_provider=None,
                            save_final=False,
                            save_history=True,
                            save_best=True,
                            pause_event=_TRAIN_PAUSE_EVENT
                        )
                    except Exception as te:
                        add_log(f"   ⚠️ Erro na micro-etapa (treino): {str(te)}")

                    global_step += int(steps_per_batch)
                    # Persiste progresso para retomar depois
                    try:
                        if 'repos' not in incremental_state or not isinstance(incremental_state.get('repos'), dict):
                            incremental_state['repos'] = {}
                        incremental_state['repos'][repo_key] = {
                            'batch_idx': int(b + 1),
                            'batch_count': int(batch_count),
                            'updated_at': datetime.now().isoformat(),
                        }
                        incremental_state['global_step'] = int(global_step)
                        with open(incremental_state_path, 'w', encoding='utf-8') as sf:
                            json.dump(incremental_state, sf, indent=2, ensure_ascii=False)
                    except Exception:
                        pass

                all_samples.extend(samples)
            else:
                samples = pipeline.process_repository(repo_path)
                all_samples.extend(samples)
            try:
                syn_count = sum(1 for s in samples if 'synthetic' in (getattr(s, 'tags', None) or []))
            except Exception:
                syn_count = 0
            if syn_count:
                add_log(f"   🧪 Sintéticos gerados: {syn_count:,}")
            repo_skills = {}
            repo_languages = {}
            for s in samples:
                repo_languages[s.language] = repo_languages.get(s.language, 0) + 1
                repo_skills[s.category] = repo_skills.get(s.category, 0) + 1
                report['global']['skills'][s.category] = report['global']['skills'].get(s.category, 0) + 1

            repo_entries.append({
                'name': repo_name,
                'url': repo.get('url'),
                'code_files': len(code_files),
                'doc_files': len(doc_files),
                'code_lines': repo_lines,
                'code_chars': repo_code_chars,
                'doc_chars': repo_doc_chars,
                'languages': repo_languages,
                'skills': repo_skills,
                'skipped': False
            })

        if not all_code_content:
            add_log("❌ Nenhum código encontrado nos repositórios!")
            training_state['status'] = 'error'
            training_state['is_training'] = False
            return

        if incremental_enabled and not incremental_finalize_full:
            try:
                trainer._save_checkpoint(MODELS_DIR, 'nexusai.pt')
            except Exception:
                pass
            add_log("✅ Treino incremental concluído (micro-etapas)")
            add_log(f"📦 Modelo (live): {os.path.join(MODELS_DIR, 'live_model.pt')}")
            add_log(f"📦 Modelo final: {os.path.join(MODELS_DIR, 'nexusai.pt')}")
            add_log(f"🧾 Estado resume: {incremental_state_path}")
            training_state['status'] = 'completed'
            training_state['progress'] = 100
            return

        # FASE 2: Preparar corpus de aprendizado
        add_log(f"📚 Fase 2: Preparando corpus de aprendizado...")
        training_state['progress'] = 35

        corpus_path = os.path.join(DATA_DIR, 'training', 'nexusai_corpus.txt')
        with open(corpus_path, 'w', encoding='utf-8') as f:
            for content in all_code_content:
                f.write(content)
                f.write('\n\n')
            for content in all_doc_content:
                f.write(content)
                f.write('\n\n')

            try:
                chat_fb = os.path.join(DATA_DIR, 'training', 'chat_feedback.txt')
                if os.path.exists(chat_fb):
                    with open(chat_fb, 'r', encoding='utf-8') as rf:
                        fb = rf.read()
                    if isinstance(fb, str) and fb.strip():
                        f.write(fb)
                        f.write('\n\n')
            except Exception:
                pass

        total_chars = report['global']['code']['chars'] + report['global']['docs']['chars']
        add_log(f"   📊 Corpus: {total_chars:,} caracteres")

        # FASE 3: Treinar tokenizer
        add_log(f"🔤 Fase 3: Treinando tokenizer...")
        training_state['progress'] = 40
        training_state['phase'] = 'tokenizer'

        trainer.prepare_data(corpus_path, train_tokenizer=True, build_sequences=False)

        final_tokenizer_path = config.get('tokenizer_path') or os.path.join(MODELS_DIR, 'tokenizer.json')
        trainer.tokenizer.save(final_tokenizer_path)
        add_log(f"   ✓ Tokenizer: {len(trainer.tokenizer.encoder):,} tokens")

        # FASE 4: Aprender do código (CURRICULUM LEARNING)
        add_log(f"🧠 Fase 4: NexusAI aprendendo (curriculum)...")
        training_state['progress'] = 50

        try:
            import random

            basic_texts = [s.code for s in all_samples if getattr(s, 'difficulty', None) == 'basic']
            intermediate_texts = [s.code for s in all_samples if getattr(s, 'difficulty', None) == 'intermediate']
            advanced_texts = [s.code for s in all_samples if getattr(s, 'difficulty', None) == 'advanced']

            add_log(f"   📚 Amostras: basic={len(basic_texts):,} | intermediate={len(intermediate_texts):,} | advanced={len(advanced_texts):,}")

            # Se não tiver amostras suficientes, fallback para corpus inteiro
            if (len(basic_texts) + len(intermediate_texts) + len(advanced_texts)) < 50:
                add_log("   ⚠️ Poucas amostras classificadas; usando corpus completo")
                basic_texts = all_code_content[:]
                intermediate_texts = []
                advanced_texts = []

            # Mix: mistura dificuldades + inclui docs para consolidar
            mix_texts = []
            if basic_texts:
                mix_texts.extend(random.sample(basic_texts, min(len(basic_texts), max(1, len(basic_texts)//4))))
            if intermediate_texts:
                mix_texts.extend(random.sample(intermediate_texts, min(len(intermediate_texts), max(1, len(intermediate_texts)//3))))
            if advanced_texts:
                mix_texts.extend(random.sample(advanced_texts, min(len(advanced_texts), max(1, len(advanced_texts)//2))))
            if all_doc_content:
                mix_texts.extend(all_doc_content)

            phases = [
                { 'name': 'basic', 'texts': basic_texts, 'ratio': 0.20 },
                { 'name': 'intermediate', 'texts': intermediate_texts, 'ratio': 0.30 },
                { 'name': 'advanced', 'texts': advanced_texts, 'ratio': 0.30 },
                { 'name': 'mix', 'texts': mix_texts, 'ratio': 0.20 },
            ]

            # Total de steps do currículo (rápido, mas completo)
            total_steps = int(config.get('curriculum_steps', 1200))
            if total_steps < 200:
                total_steps = 200

            planned_phase_steps = []
            for ph in phases:
                try:
                    ratio = float(ph.get('ratio', 0.25))
                except Exception:
                    ratio = 0.25
                if not (ph.get('texts') or []):
                    planned_phase_steps.append(0)
                else:
                    planned_phase_steps.append(max(50, int(total_steps * ratio)))

            curriculum_t0 = time.time()

            start_progress = 50
            end_progress = 80
            span = end_progress - start_progress
            progress_so_far = start_progress
            
            for phase_idx, ph in enumerate(phases):
                if training_state.get('status') == 'stopping':
                    add_log("⏹ Treino interrompido pelo usuário")
                    break

                phase_texts = [t for t in (ph.get('texts') or []) if isinstance(t, str) and t.strip()]
                max_texts = int(config.get('curriculum_max_texts', 4000))
                if max_texts > 0 and len(phase_texts) > max_texts:
                    random.seed(1337 + phase_idx)
                    phase_texts = random.sample(phase_texts, max_texts)
                if not phase_texts:
                    add_log(f"   ⚠️ Fase {ph['name']}: sem dados (pulando)")
                    continue

                training_state['phase'] = ph['name']
                add_log(f"   🧩 Fase {phase_idx+1}/4: {ph['name']} (texts={len(phase_texts):,})")

                stream_verify = bool(config.get('stream_verify', False))
                verify_workers = int(config.get('stream_verify_workers', 1))
                verify_prefill = int(config.get('stream_verify_prefill', 12))
                verify_timeout = float(config.get('stream_verify_timeout', 1.5))
                stream_queue_max = int(config.get('stream_queue_max', 64))

                verified_q = queue.Queue(maxsize=max(1, stream_queue_max))
                pending_q = queue.Queue(maxsize=max(1, stream_queue_max))
                stop_evt = threading.Event()

                selftrain_enabled = bool(config.get('selftrain_enabled', False))
                selftrain = None

                def _stream_provider():
                    out = []
                    try:
                        max_pull = int(config.get('stream_texts_per_pull', 4))
                    except Exception:
                        max_pull = 4
                    for _ in range(max(1, max_pull)):
                        try:
                            out.append(verified_q.get_nowait())
                        except Exception:
                            break
                    return out

                def _stream_provider_selftrain(step=None):
                    out = []
                    if stream_verify:
                        out.extend(_stream_provider())

                    if selftrain is not None:
                        try:
                            gen_n = int(config.get('selftrain_generate_per_pull', 1))
                        except Exception:
                            gen_n = 1
                        if gen_n > 0:
                            try:
                                selftrain.tick_generate(trainer.model, trainer.tokenizer, n=gen_n, step=step)
                            except Exception:
                                pass

                        try:
                            pull_n = int(config.get('selftrain_pull_per_pull', 2))
                        except Exception:
                            pull_n = 2
                        try:
                            out.extend(selftrain.pull_texts(max_n=max(1, pull_n)))
                        except Exception:
                            pass

                    return out

                verifier_threads = []
                if stream_verify and verify_workers > 0:
                    try:
                        from intelligence.code_executor import CodeExecutor
                        execer = CodeExecutor(timeout=verify_timeout)
                    except Exception:
                        execer = None

                    if execer is not None:
                        def _verifier_worker():
                            while not stop_evt.is_set():
                                try:
                                    item = pending_q.get(timeout=0.25)
                                except Exception:
                                    continue
                                try:
                                    r = execer.execute_isolated(item, tests='', timeout=verify_timeout)
                                    if r.success:
                                        try:
                                            verified_q.put(item, timeout=0.1)
                                        except Exception:
                                            pass
                                except Exception:
                                    pass

                        verify_workers = max(1, min(verify_workers, 2))
                        for _ in range(verify_workers):
                            t = threading.Thread(target=_verifier_worker)
                            t.daemon = True
                            t.start()
                            verifier_threads.append(t)

                        for t in phase_texts[:max(0, verify_prefill)]:
                            try:
                                pending_q.put(t, timeout=0.01)
                            except Exception:
                                break

                        def _pending_feeder(start_idx: int):
                            i = max(0, int(start_idx))
                            n = len(phase_texts)
                            while not stop_evt.is_set() and n > 0:
                                if i >= n:
                                    i = 0
                                try:
                                    pending_q.put(phase_texts[i], timeout=0.05)
                                except Exception:
                                    pass
                                i += 1
                                stop_evt.wait(0.05)

                        feeder = threading.Thread(target=_pending_feeder, args=(verify_prefill,))
                        feeder.daemon = True
                        feeder.start()

                trainer.prepare_data(phase_texts, train_tokenizer=False, build_sequences=True)
                if not getattr(trainer, 'train_data', None) or len(trainer.train_data) == 0:
                    add_log(f"   ⚠️ Fase {ph['name']}: sem sequências geradas (pulando)")
                    stop_evt.set()
                    if selftrain is not None:
                        try:
                            selftrain.stop()
                        except Exception:
                            pass
                    continue

                if selftrain_enabled:
                    try:
                        from intelligence.self_training import SelfTrainingPipeline
                        from intelligence.code_executor import CodeExecutor
                        execer3 = CodeExecutor(timeout=float(config.get('selftrain_test_timeout', 1.5)))
                        selftrain = SelfTrainingPipeline(phase_texts, execer3, config)

                        with _SELFTRAIN_LOCK:
                            _SELFTRAIN_RUNTIME['active'] = True
                            _SELFTRAIN_RUNTIME['phase'] = ph.get('name')
                            _SELFTRAIN_RUNTIME['pipeline'] = selftrain
                            _SELFTRAIN_RUNTIME['config'] = dict(config)
                            _SELFTRAIN_RUNTIME['updated_at'] = datetime.now().isoformat()
                    except Exception:
                        selftrain = None

                phase_steps = int(total_steps * float(ph.get('ratio', 0.25)))
                if phase_steps < 50:
                    phase_steps = 50
                phase_steps = min(phase_steps, len(trainer.train_data))

                if 0 <= phase_idx < len(planned_phase_steps):
                    planned_phase_steps[phase_idx] = int(phase_steps)
                planned_total_steps = int(sum([int(x) for x in planned_phase_steps if isinstance(x, (int, float))]))

                try:
                    training_state['eta'] = {
                        'planned_total_steps': int(planned_total_steps),
                        'phase_steps': int(phase_steps),
                        'phase_idx': int(phase_idx),
                        'phase_name': ph.get('name')
                    }
                except Exception:
                    pass

                phase_start = progress_so_far
                phase_span = max(1, int(span * float(ph.get('ratio', 0.25))))
                phase_t0 = time.time()
                last_eta_log = {'t': 0.0}
                
                def make_phase_callback(p_start, p_span, p_name, p_idx, p_total_steps, p_phase_steps):
                    def _cb(step, total, loss, perf=None):
                        try:
                            training_state['current_loss'] = float(loss)
                        except Exception:
                            training_state['current_loss'] = loss
                        if isinstance(perf, dict) and perf:
                            try:
                                training_state['perf'] = {
                                    'fwbw_s': float(perf.get('fwbw_s', 0.0)),
                                    'optim_s': float(perf.get('optim_s', 0.0)),
                                    'sample_s': float(perf.get('sample_s', 0.0)),
                                    'stream_s': float(perf.get('stream_s', 0.0))
                                }
                            except Exception:
                                training_state['perf'] = perf
                        if total and total > 0:
                            training_state['progress'] = p_start + int((step / total) * p_span)
                        training_state['phase'] = p_name

                        try:
                            now = time.time()
                            phase_elapsed = max(1e-6, now - phase_t0)
                            sps_phase = float(step) / phase_elapsed if step > 0 else 0.0
                            eta_phase = (float(total - step) / sps_phase) if (sps_phase > 1e-6 and total and total > step) else 0.0

                            done_before = 0
                            try:
                                for i in range(0, int(p_idx)):
                                    done_before += int(planned_phase_steps[i])
                            except Exception:
                                done_before = 0

                            total_done = int(done_before) + int(step)
                            total_elapsed = max(1e-6, now - curriculum_t0)
                            sps_total = float(total_done) / total_elapsed if total_done > 0 else 0.0
                            remaining_total_steps = max(0, int(p_total_steps) - int(total_done))
                            eta_total = (float(remaining_total_steps) / sps_total) if sps_total > 1e-6 else 0.0

                            training_state['eta'] = {
                                'phase': p_name,
                                'phase_idx': int(p_idx) + 1,
                                'phase_steps': int(p_phase_steps),
                                'phase_step': int(step),
                                'phase_sps': float(sps_phase),
                                'eta_phase_s': float(eta_phase),
                                'planned_total_steps': int(p_total_steps),
                                'total_step': int(total_done),
                                'total_sps': float(sps_total),
                                'eta_total_s': float(eta_total)
                            }

                            if (now - float(last_eta_log.get('t', 0.0))) > 25.0 or int(step) == int(total):
                                last_eta_log['t'] = float(now)
                                if eta_phase > 0 or eta_total > 0:
                                    perf_txt = ""
                                    try:
                                        pperf = training_state.get('perf') if isinstance(training_state.get('perf'), dict) else None
                                        if pperf:
                                            perf_txt = (
                                                f" | perf fwbw={float(pperf.get('fwbw_s', 0.0)):.1f}s"
                                                f" opt={float(pperf.get('optim_s', 0.0)):.1f}s"
                                                f" samp={float(pperf.get('sample_s', 0.0)):.1f}s"
                                                f" stream={float(pperf.get('stream_s', 0.0)):.1f}s"
                                            )
                                    except Exception:
                                        perf_txt = ""
                                    add_log(
                                        f"   ⏱ ETA {p_name}: {_fmt_duration(eta_phase)} | total: {_fmt_duration(eta_total)} | "
                                        f"vel={sps_phase:.2f} steps/s{perf_txt}"
                                    )
                        except Exception:
                            pass
                    return _cb

                cb = make_phase_callback(phase_start, phase_span, ph['name'], phase_idx, planned_total_steps, phase_steps)

                trainer.train(
                    num_steps=phase_steps,
                    batch_size=int(config.get('batch_size', 4)),
                    gradient_accumulation=int(config.get('grad_accum', 2)),
                    log_interval=max(10, int(phase_steps // 10)),
                    save_dir=MODELS_DIR,
                    callback=cb,
                    stream_provider=_stream_provider_selftrain if (stream_verify or selftrain is not None) else None,
                    pause_event=_TRAIN_PAUSE_EVENT
                )

                if selftrain is not None:
                    try:
                        selftrain.stop()
                    except Exception:
                        pass

                with _SELFTRAIN_LOCK:
                    if _SELFTRAIN_RUNTIME.get('pipeline') is selftrain:
                        _SELFTRAIN_RUNTIME['active'] = False
                        _SELFTRAIN_RUNTIME['pipeline'] = None
                        _SELFTRAIN_RUNTIME['phase'] = None
                        _SELFTRAIN_RUNTIME['updated_at'] = datetime.now().isoformat()

                stop_evt.set()

                final_loss = trainer.training_history['train_losses'][-1] if trainer.training_history['train_losses'] else 0
                train_losses.append(final_loss)
                training_state['current_loss'] = final_loss
                add_log(f"   📉 Fase {ph['name']} finalizada | loss={final_loss:.4f}")

                progress_so_far = min(end_progress, phase_start + phase_span)

        except Exception as ex:
            add_log(f"   ⚠️ Erro no curriculum learning: {str(ex)}")
            import traceback
            traceback.print_exc()

        training_state['progress'] = 80

        # FASE 5: Salvar modelo
        add_log(f"💾 Fase 5: Salvando NexusAI...")
        
        final_model_path = config.get('model_path') or os.path.join(MODELS_DIR, 'nexusai.pt')
        trainer.model.save(final_model_path)
        trainer.tokenizer.save(final_tokenizer_path)

        training_state['progress'] = 90

        # FASE 6: Benchmark
        add_log(f"🧪 Fase 6: Testando conhecimento...")
        try:
            bench = _run_benchmark_internal(final_model_path, final_tokenizer_path)
            report['benchmarks'] = bench
            add_log(f"   📊 Score: {bench['score']}% ({bench['passed']}/{bench['total']} testes)")
        except Exception as ex:
            add_log(f"   ⚠️ Erro no benchmark: {str(ex)}")
            report['benchmarks'] = None

        # Salvar relatório
        report['repos'] = repo_entries
        report_name = datetime.now().strftime('nexusai_report_%Y%m%d_%H%M%S.json')
        report_path = os.path.join(DATA_DIR, 'reports', report_name)
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        with _SELFTRAIN_LOCK:
            _SELFTRAIN_RUNTIME['active'] = False
            _SELFTRAIN_RUNTIME['pipeline'] = None
            _SELFTRAIN_RUNTIME['phase'] = None
            _SELFTRAIN_RUNTIME['updated_at'] = datetime.now().isoformat()

        # Histórico
        history_path = os.path.join(BASE_DIR, 'training_history.json')
        try:
            with open(history_path, 'w', encoding='utf-8') as f:
                json.dump({'train_losses': train_losses}, f, indent=2, ensure_ascii=False)
        except:
            pass

        add_log("✅ NexusAI treinado com sucesso!")
        add_log(f"📦 Modelo: {final_model_path}")
        add_log(f"🧾 Relatório: {report_path}")
        add_log(f"📊 Aprendeu: {report['global']['code']['files']} arquivos | {report['global']['code']['lines']} linhas")

        training_state['status'] = 'completed'
        training_state['progress'] = 100
        
    except Exception as e:
        add_log(f"❌ Erro no treino: {str(e)}")
        training_state['status'] = 'error'
    finally:
        training_state['is_training'] = False


def _run_benchmark_internal(model_path: str, tokenizer_path: str):
    # Usa modelo otimizado
    from core.nn_np import TransformerLM
    from model.tokenizer import BPETokenizer

    results = []
    passed = 0

    config = get_config('code')
    model = TransformerLM(config)
    model.load(model_path)
    model.eval()

    tokenizer = BPETokenizer(vocab_size=config['vocab_size'])
    tokenizer.load(tokenizer_path)

    for problem in TEST_PROBLEMS:
        try:
            prompt = f"# {problem['prompt']}\n"
            tokens = tokenizer.encode(prompt)
            generated = model.generate(tokens, max_new_tokens=120, temperature=0.7)
            response = tokenizer.decode(generated)

            score = 0
            keywords_found = []
            for kw in problem['expected_keywords']:
                if kw.lower() in response.lower():
                    score += 1
                    keywords_found.append(kw)

            keyword_score = (score / len(problem['expected_keywords'])) * 100
            test_passed = keyword_score >= 50
            if test_passed:
                passed += 1

            results.append({
                'id': problem['id'],
                'name': problem['name'],
                'difficulty': problem['difficulty'],
                'passed': test_passed,
                'score': round(keyword_score, 1),
                'keywords_found': keywords_found,
            })
        except Exception as e:
            results.append({
                'id': problem['id'],
                'name': problem['name'],
                'difficulty': problem['difficulty'],
                'passed': False,
                'score': 0,
                'error': str(e)
            })

    final_score = round((passed / len(TEST_PROBLEMS)) * 100, 1)
    return {
        'score': final_score,
        'passed': passed,
        'total': len(TEST_PROBLEMS),
        'results': results
    }


# ============== ROTAS ==============

@app.route('/')
def index():
    """Página principal"""
    repos = load_repositories()
    return render_template('index.html', 
                         repositories=repos,
                         training_state=training_state)


@app.route('/add_repo', methods=['POST'])
def add_repo():
    """Adiciona novo repositório"""
    repo_url = request.form.get('repo_url', '').strip()
    
    if not repo_url:
        return jsonify({'error': 'URL vazia'}), 400
    
    # Valida URL
    if not ('github.com' in repo_url or 'gitlab.com' in repo_url or 'bitbucket.org' in repo_url):
        return jsonify({'error': 'URL deve ser de GitHub, GitLab ou Bitbucket'}), 400
    
    # Extrai nome
    repo_name = repo_url.rstrip('/').split('/')[-1].replace('.git', '')
    
    # Carrega repos existentes
    repos = load_repositories()
    
    # Verifica duplicata
    if any(r['url'] == repo_url for r in repos):
        return jsonify({'error': 'Repositório já adicionado'}), 400
    
    # Clona repositório
    repo_path = clone_repository(repo_url)
    
    if repo_path:
        # Conta arquivos
        files = extract_code_files(repo_path)
        
        # Adiciona à lista
        repos.append({
            'name': repo_name,
            'url': repo_url,
            'path': repo_path,
            'files_count': len(files),
            'added_at': datetime.now().isoformat(),
            'enabled': True
        })
        save_repositories(repos)
        
        return jsonify({'success': True, 'message': f'Repositório {repo_name} adicionado com {len(files)} arquivos'})
    else:
        return jsonify({'error': 'Falha ao clonar repositório'}), 500


@app.route('/remove_repo/<repo_name>', methods=['POST'])
def remove_repo(repo_name):
    """Remove repositório"""
    repos = load_repositories()
    repos = [r for r in repos if r['name'] != repo_name]
    save_repositories(repos)
    
    # Remove pasta
    repo_path = os.path.join(REPOS_DIR, repo_name)
    if os.path.exists(repo_path):
        shutil.rmtree(repo_path, ignore_errors=True)
    
    return jsonify({'success': True})


@app.route('/toggle_repo/<repo_name>', methods=['POST'])
def toggle_repo(repo_name):
    """Ativa/desativa repositório"""
    repos = load_repositories()
    for r in repos:
        if r['name'] == repo_name:
            r['enabled'] = not r.get('enabled', True)
            break
    save_repositories(repos)
    return jsonify({'success': True})


@app.route('/start_training', methods=['POST'])
def start_training():
    """Inicia treino"""
    if training_state['is_training']:
        return jsonify({'error': 'Treino já em andamento'}), 400
    
    model_size = 'code'
    
    config = get_config(model_size)
    live_model_path = os.path.join(MODELS_DIR, 'live_model.pt')
    config['model_path'] = live_model_path if os.path.exists(live_model_path) else os.path.join(MODELS_DIR, 'best_model.pt')
    config['tokenizer_path'] = os.path.join(MODELS_DIR, 'tokenizer.json')

    config.setdefault('synthetic_data', True)
    config.setdefault('synthetic_ratio', 0.15)
    config.setdefault('synthetic_max_per_sample', 2)
    config.setdefault('synthetic_bug_pairs', False)
    config.setdefault('synthetic_seed', 1337)

    config.setdefault('stream_verify', False)
    config.setdefault('stream_verify_workers', 1)
    config.setdefault('stream_verify_timeout', 1.5)
    config.setdefault('stream_verify_prefill', 12)
    config.setdefault('stream_texts_per_pull', 4)
    config.setdefault('stream_queue_max', 64)
    config.setdefault('stream_max_sequences', 0)

    config.setdefault('selftrain_enabled', True)
    config.setdefault('selftrain_seed', 1337)
    config.setdefault('selftrain_corpus_max', 2000)
    config.setdefault('selftrain_queue_max', 128)
    config.setdefault('selftrain_validate_queue_max', 128)
    config.setdefault('selftrain_validate_workers', 1)
    config.setdefault('selftrain_generate_per_pull', 1)
    config.setdefault('selftrain_pull_per_pull', 2)
    config.setdefault('selftrain_delay_steps', 50)
    config.setdefault('selftrain_every_n_steps', 10)

    config.setdefault('selftrain_confidence_threshold', 0.85)
    config.setdefault('selftrain_confidence_start', 0.92)
    config.setdefault('selftrain_confidence_min', 0.78)
    config.setdefault('selftrain_confidence_warmup_steps', 600)
    config.setdefault('selftrain_temperature', 0.7)
    config.setdefault('selftrain_top_k', 40)
    config.setdefault('selftrain_max_new_tokens', 220)
    config.setdefault('selftrain_test_timeout', 1.5)
    config.setdefault('selftrain_code_timeout', 1.5)
    config.setdefault('selftrain_explain_max_chars', 1200)
    config.setdefault('selftrain_completion_max_chars', 2000)

    config.setdefault('repo_max_code_files', 0)
    config.setdefault('repo_max_doc_files', 80)

    config.setdefault('live_checkpoint_every_n_steps', 10)
    config.setdefault('live_checkpoint_filename', 'live_model.pt')

    config.setdefault('incremental_enabled', True)
    config.setdefault('incremental_micro_batch_files', 10)
    config.setdefault('incremental_steps_per_batch', 10)
    config.setdefault('incremental_validation_split', 0.1)
    config.setdefault('incremental_state_path', os.path.join(DATA_DIR, 'training', 'incremental_state.json'))
    config.setdefault('incremental_finalize_full_curriculum', False)

    config.setdefault('nl_warmup_enabled', True)
    config.setdefault('nl_warmup_steps', 40)
    config.setdefault('nl_warmup_max_sequences', 5000)
    
    # Inicia em thread separada
    thread = threading.Thread(target=run_training, args=(config,))
    thread.daemon = True
    thread.start()
    
    return jsonify({'success': True, 'message': 'Treino iniciado'})


@app.route('/stop_training', methods=['POST'])
def stop_training():
    """Para treino (sinaliza para parar)"""
    training_state['status'] = 'stopping'
    return jsonify({'success': True})


@app.route('/training_status')
def training_status():
    """Retorna status do treino (para polling AJAX)"""
    return jsonify(_json_safe(training_state))


@app.route('/clear_logs', methods=['POST'])
def clear_logs():
    """Limpa logs"""
    training_state['logs'] = []
    return jsonify({'success': True})


@app.route('/self_training')
def self_training_page():
    return render_template('self_training.html')


@app.route('/api/selftrain_status')
def api_selftrain_status():
    with _SELFTRAIN_LOCK:
        active = bool(_SELFTRAIN_RUNTIME.get('active'))
        phase = _SELFTRAIN_RUNTIME.get('phase')
        pipeline = _SELFTRAIN_RUNTIME.get('pipeline')
        cfg = dict(_SELFTRAIN_RUNTIME.get('config') or {})
        updated_at = _SELFTRAIN_RUNTIME.get('updated_at')

    if not active or pipeline is None:
        return jsonify({'enabled': False, 'phase': phase, 'updated_at': updated_at, 'stats': {}, 'queues': {}, 'config': {}, 'full_config': cfg})

    try:
        st = pipeline.get_status()
    except Exception:
        st = {'enabled': True, 'stats': {}, 'queues': {}, 'config': {}, 'full_config': cfg}

    st['phase'] = phase
    st['updated_at'] = updated_at
    st['full_config'] = cfg
    return jsonify(_json_safe(st))


@app.route('/api/selftrain_config', methods=['POST'])
def api_selftrain_config():
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict) or not data:
        return jsonify({'success': False, 'error': 'Payload vazio'}), 400

    allowed = {
        'selftrain_delay_steps',
        'selftrain_every_n_steps',
        'selftrain_confidence_start',
        'selftrain_confidence_min',
        'selftrain_confidence_warmup_steps',
        'selftrain_validate_workers',
        'selftrain_generate_per_pull',
        'selftrain_pull_per_pull',
    }
    patch = {k: v for k, v in data.items() if isinstance(k, str) and k in allowed}
    if not patch:
        return jsonify({'success': False, 'error': 'Nenhuma chave suportada'}), 400

    with _SELFTRAIN_LOCK:
        pipeline = _SELFTRAIN_RUNTIME.get('pipeline')
        if pipeline is None:
            return jsonify({'success': False, 'error': 'Self-training não está ativo no momento'}), 400
        try:
            _SELFTRAIN_RUNTIME['config'].update(dict(patch))
        except Exception:
            pass
        _SELFTRAIN_RUNTIME['updated_at'] = datetime.now().isoformat()

    try:
        pipeline.update_config(patch)
    except Exception:
        return jsonify({'success': False, 'error': 'Falha ao aplicar config'}), 500

    return jsonify({'success': True})


@app.route('/api/training_artifacts')
def api_training_artifacts():
    return jsonify(_json_safe(_training_artifacts_summary()))


@app.route('/api/training_artifacts/delete', methods=['POST'])
def api_delete_training_artifacts():
    if training_state.get('is_training'):
        return jsonify({'success': False, 'error': 'Treino em andamento. Pare o treino antes de excluir.'}), 400

    data = request.get_json(silent=True) or {}
    targets = data.get('targets')
    if not isinstance(targets, list) or not targets:
        return jsonify({'success': False, 'error': 'Nenhum alvo selecionado'}), 400

    deleted = []
    errors = []

    paths = {
        'corpus': os.path.join(DATA_DIR, 'training', 'nexusai_corpus.txt'),
        'tokenizer': os.path.join(MODELS_DIR, 'tokenizer.json'),
        'history': os.path.join(MODELS_DIR, 'training_history.json'),
        'model_nexusai': os.path.join(MODELS_DIR, 'nexusai.pt'),
        'model_best': os.path.join(MODELS_DIR, 'best_model.pt')
    }

    if 'reports' in targets:
        reports_dir = os.path.join(DATA_DIR, 'reports')
        if os.path.exists(reports_dir):
            try:
                for f in os.listdir(reports_dir):
                    if not (f.endswith('.json') and (f.startswith('ai_report_') or f.startswith('nexusai_report_'))):
                        continue
                    p = os.path.join(reports_dir, f)
                    try:
                        os.remove(p)
                        deleted.append(p)
                    except Exception as e:
                        errors.append(f"{p}: {str(e)}")
            except Exception as e:
                errors.append(str(e))

    for key in targets:
        if key == 'reports':
            continue
        p = paths.get(key)
        if not p:
            continue
        if os.path.exists(p):
            try:
                os.remove(p)
                deleted.append(p)
            except Exception as e:
                errors.append(f"{p}: {str(e)}")

    return jsonify({'success': True, 'deleted': deleted, 'errors': errors, 'summary': _json_safe(_training_artifacts_summary())})


@app.route('/api/training_artifacts/retrain', methods=['POST'])
def api_retrain():
    if training_state.get('is_training'):
        return jsonify({'success': False, 'error': 'Treino já em andamento'}), 400

    model_size = 'code'
    config = get_config(model_size)
    config['model_path'] = os.path.join(MODELS_DIR, 'best_model.pt')
    config['tokenizer_path'] = os.path.join(MODELS_DIR, 'tokenizer.json')

    config.setdefault('synthetic_data', True)
    config.setdefault('synthetic_ratio', 0.15)
    config.setdefault('synthetic_max_per_sample', 2)
    config.setdefault('synthetic_bug_pairs', False)
    config.setdefault('synthetic_seed', 1337)

    config.setdefault('stream_verify', False)
    config.setdefault('stream_verify_workers', 1)
    config.setdefault('stream_verify_timeout', 1.5)
    config.setdefault('stream_verify_prefill', 12)
    config.setdefault('stream_texts_per_pull', 4)
    config.setdefault('stream_queue_max', 64)
    config.setdefault('stream_max_sequences', 0)

    config.setdefault('selftrain_enabled', True)
    config.setdefault('selftrain_seed', 1337)
    config.setdefault('selftrain_corpus_max', 2000)
    config.setdefault('selftrain_queue_max', 128)
    config.setdefault('selftrain_validate_queue_max', 128)
    config.setdefault('selftrain_validate_workers', 1)
    config.setdefault('selftrain_generate_per_pull', 1)
    config.setdefault('selftrain_pull_per_pull', 2)

    config.setdefault('selftrain_delay_steps', 50)
    config.setdefault('selftrain_every_n_steps', 10)

    config.setdefault('selftrain_confidence_threshold', 0.85)
    config.setdefault('selftrain_confidence_start', 0.92)
    config.setdefault('selftrain_confidence_min', 0.78)
    config.setdefault('selftrain_confidence_warmup_steps', 600)
    config.setdefault('selftrain_temperature', 0.7)
    config.setdefault('selftrain_top_k', 40)
    config.setdefault('selftrain_max_new_tokens', 220)
    config.setdefault('selftrain_test_timeout', 1.5)
    config.setdefault('selftrain_code_timeout', 1.5)
    config.setdefault('selftrain_explain_max_chars', 1200)
    config.setdefault('selftrain_completion_max_chars', 2000)

    thread = threading.Thread(target=run_training, args=(config,))
    thread.daemon = True
    thread.start()

    return jsonify({'success': True, 'message': 'Treino iniciado', 'summary': _json_safe(_training_artifacts_summary())})


@app.route('/metrics')
def get_metrics():
    """Retorna métricas atuais em JSON"""
    return jsonify(calculate_metrics())


def calculate_metrics():
    """Calcula métricas dos dados e modelo"""
    metrics = {
        'data': {
            'total_repos': 0,
            'total_files': 0,
            'total_lines': 0,
            'total_size_mb': 0,
            'languages': {},
            'by_repo': []
        },
        'model': {
            'exists': False,
            'size_mb': 0,
            'parameters': 0,
            'vocab_size': 0,
            'last_loss': 0
        },
        'capability': {
            'score': 0,
            'level': 'Não treinado',
            'tests_passed': 0,
            'tests_total': len(TEST_PROBLEMS)
        }
    }
    
    # Métricas de dados
    repos = load_repositories()
    metrics['data']['total_repos'] = len(repos)
    
    for repo in repos:
        repo_path = os.path.join(REPOS_DIR, repo['name'])
        if os.path.exists(repo_path):
            files = extract_code_files(repo_path)
            repo_lines = 0
            repo_size = 0
            
            for f in files:
                lines = f['content'].count('\n') + 1
                size = len(f['content'].encode('utf-8'))
                repo_lines += lines
                repo_size += size
                
                ext = f['extension']
                if ext not in metrics['data']['languages']:
                    metrics['data']['languages'][ext] = {'files': 0, 'lines': 0}
                metrics['data']['languages'][ext]['files'] += 1
                metrics['data']['languages'][ext]['lines'] += lines
            
            metrics['data']['total_files'] += len(files)
            metrics['data']['total_lines'] += repo_lines
            metrics['data']['total_size_mb'] += repo_size / (1024 * 1024)
            
            metrics['data']['by_repo'].append({
                'name': repo['name'],
                'files': len(files),
                'lines': repo_lines,
                'size_mb': round(repo_size / (1024 * 1024), 2)
            })
    
    metrics['data']['total_size_mb'] = round(metrics['data']['total_size_mb'], 2)
    
    # Métricas do modelo
    model_path = os.path.join(MODELS_DIR, 'best_model.pt')
    if os.path.exists(model_path):
        metrics['model']['exists'] = True
        metrics['model']['size_mb'] = round(os.path.getsize(model_path) / (1024 * 1024), 2)
        
        # Carrega histórico de treino se existir
        history_path = os.path.join(MODELS_DIR, 'training_history.json')
        if os.path.exists(history_path):
            with open(history_path, 'r') as f:
                history = json.load(f)
                if history.get('train_losses'):
                    metrics['model']['last_loss'] = round(history['train_losses'][-1], 4)
    
    # Capacidade baseada em testes
    test_history = load_test_history()
    if test_history['scores']:
        last_score = test_history['scores'][-1]
        metrics['capability']['score'] = last_score['score']
        metrics['capability']['tests_passed'] = last_score['passed']
        
        # Determina nível
        score = last_score['score']
        if score >= 90:
            metrics['capability']['level'] = 'Expert'
        elif score >= 70:
            metrics['capability']['level'] = 'Avançado'
        elif score >= 50:
            metrics['capability']['level'] = 'Intermediário'
        elif score >= 25:
            metrics['capability']['level'] = 'Básico'
        else:
            metrics['capability']['level'] = 'Iniciante'
    
    return metrics


@app.route('/run_tests', methods=['POST'])
def run_tests():
    """Executa testes de capacidade da IA"""
    results = []
    passed = 0
    
    # Verifica se modelo existe
    live_model_path = os.path.join(MODELS_DIR, 'live_model.pt')
    model_path = live_model_path if os.path.exists(live_model_path) else os.path.join(MODELS_DIR, 'best_model.pt')
    tokenizer_path = os.path.join(MODELS_DIR, 'tokenizer.json')
    
    if not os.path.exists(model_path) or not os.path.exists(tokenizer_path):
        return jsonify({
            'error': 'Modelo não encontrado. Treine primeiro!',
            'results': [],
            'score': 0
        })
    
    try:
        # Carrega modelo
        from model.transformer import TransformerLM
        from model.tokenizer import BPETokenizer
        
        config = get_config('code')
        model = TransformerLM(config)
        model.load(model_path)
        model.eval()
        
        tokenizer = BPETokenizer(vocab_size=config['vocab_size'])
        tokenizer.load(tokenizer_path)
        
        # Executa cada teste
        for problem in TEST_PROBLEMS:
            try:
                # Gera resposta
                prompt = f"# {problem['prompt']}\n"
                tokens = tokenizer.encode(prompt)
                
                # Gera código (simplificado)
                generated = model.generate(
                    tokens,
                    max_new_tokens=100,
                    temperature=0.7
                )
                response = tokenizer.decode(generated)
                
                # Avalia resposta
                score = 0
                keywords_found = []
                for kw in problem['expected_keywords']:
                    if kw.lower() in response.lower():
                        score += 1
                        keywords_found.append(kw)
                
                keyword_score = (score / len(problem['expected_keywords'])) * 100
                test_passed = keyword_score >= 50
                
                if test_passed:
                    passed += 1
                
                results.append({
                    'id': problem['id'],
                    'name': problem['name'],
                    'difficulty': problem['difficulty'],
                    'passed': test_passed,
                    'score': round(keyword_score, 1),
                    'keywords_found': keywords_found,
                    'response_preview': response[:200] + '...' if len(response) > 200 else response
                })
                
            except Exception as e:
                results.append({
                    'id': problem['id'],
                    'name': problem['name'],
                    'difficulty': problem['difficulty'],
                    'passed': False,
                    'score': 0,
                    'error': str(e)
                })
        
        # Calcula score final
        final_score = round((passed / len(TEST_PROBLEMS)) * 100, 1)
        
        # Salva no histórico
        history = load_test_history()
        history['tests'].append({
            'timestamp': datetime.now().isoformat(),
            'results': results
        })
        history['scores'].append({
            'timestamp': datetime.now().isoformat(),
            'score': final_score,
            'passed': passed,
            'total': len(TEST_PROBLEMS)
        })
        save_test_history(history)
        
        return jsonify({
            'success': True,
            'results': results,
            'score': final_score,
            'passed': passed,
            'total': len(TEST_PROBLEMS)
        })
        
    except Exception as e:
        return jsonify({
            'error': f'Erro ao executar testes: {str(e)}',
            'results': [],
            'score': 0
        })


@app.route('/test_prompt', methods=['POST'])
def test_prompt():
    """Testa um prompt específico com a IA"""
    prompt = request.form.get('prompt', '')
    
    if not prompt:
        return jsonify({'error': 'Prompt vazio'}), 400
    
    live_model_path = os.path.join(MODELS_DIR, 'live_model.pt')
    model_path = live_model_path if os.path.exists(live_model_path) else os.path.join(MODELS_DIR, 'nexusai.pt')
    # Fallback para modelo antigo
    if not os.path.exists(model_path):
        model_path = os.path.join(MODELS_DIR, 'best_model.pt')
    tokenizer_path = os.path.join(MODELS_DIR, 'tokenizer.json')
    
    if not os.path.exists(model_path):
        return jsonify({'error': 'NexusAI não encontrado. Execute o treino primeiro.'}), 400
    
    if not os.path.exists(tokenizer_path):
        return jsonify({'error': 'Tokenizer não encontrado. Execute o treino primeiro.'}), 400
    
    try:
        # Usa modelo otimizado
        from core.nn_np import TransformerLM
        from model.tokenizer import BPETokenizer
        
        config = get_config('code')
        
        tokenizer = BPETokenizer(vocab_size=config['vocab_size'])
        tokenizer.load(tokenizer_path)
        
        # Verifica se tokenizer foi treinado corretamente
        if len(tokenizer.encoder) < 100:
            return jsonify({
                'error': f'Tokenizer não treinado corretamente (só {len(tokenizer.encoder)} tokens). Re-treine com repositórios válidos.'
            }), 400
        
        model = TransformerLM(config)
        model.load(model_path)
        model.eval()
        
        tokens = tokenizer.encode(prompt)
        
        # Trunca se exceder max_seq_len
        max_seq = config.get('max_seq_len', 768)
        if len(tokens) > max_seq - 50:
            tokens = tokens[-(max_seq - 50):]
        
        generated = model.generate(tokens, max_new_tokens=150, temperature=0.7)
        response = tokenizer.decode(generated)
        
        return jsonify({
            'response': response,
            'source': 'model',
            'tokens_generated': int(max(0, len(generated) - len(tokens)))
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Erro na geração: {str(e)}'}), 500


# ============== PLAYGROUND API ==============


@app.route('/chat')
def chat():
    """Página de chat"""
    return render_template('chat.html')


@app.route('/api/chat', methods=['POST'])
def api_chat():
    """Chat para testar IA em modo agente"""
    data = request.get_json() or {}
    message = (data.get('message') or '').strip()
    history = data.get('history') or []
    learn = data.get('learn', True)

    if not message:
        return jsonify({'error': 'Mensagem vazia'}), 400

    try:
        base_cfg = get_config('code')
    except Exception:
        base_cfg = {}
    try:
        block_smalltalk = bool((base_cfg or {}).get('chat_block_smalltalk', True))
    except Exception:
        block_smalltalk = True
    try:
        smalltalk_min_chars = int((base_cfg or {}).get('chat_smalltalk_min_chars', 12))
    except Exception:
        smalltalk_min_chars = 12
    try:
        require_kw_training = bool((base_cfg or {}).get('chat_require_code_or_keyword_while_training', True))
    except Exception:
        require_kw_training = True

    msg_l = message.strip().lower()
    fb_up = {'bom', 'boa', 'ótimo', 'otimo', 'show', 'valeu', 'obrigado', 'obrigada', '👍', '+1', 'top'}
    fb_down = {'ruim', 'péssimo', 'pessimo', 'não', 'nao', '👎', '-1'}
    if msg_l in fb_up or msg_l in fb_down:
        rating = 'up' if msg_l in fb_up else 'down'
        last_user = ''
        last_assistant = ''
        try:
            if isinstance(history, list):
                for turn in reversed(history):
                    if not isinstance(turn, dict):
                        continue
                    role = (turn.get('role') or '').strip().lower()
                    content = (turn.get('content') or '').strip()
                    if not content:
                        continue
                    if role == 'assistant' and not last_assistant:
                        last_assistant = content
                        continue
                    if role == 'user' and last_assistant and not last_user:
                        last_user = content
                        break
        except Exception:
            last_user = ''
            last_assistant = ''

        if last_user and last_assistant:
            try:
                os.makedirs(os.path.join(DATA_DIR, 'training'), exist_ok=True)
            except Exception:
                pass
            system = (
                "Você é o CodeMind, um assistente de programação experiente e humano. "
                "Responda em português do Brasil, com clareza e objetividade. "
                "Quando fizer sentido, explique rapidamente o raciocínio e depois mostre o código. "
                "Se houver ambiguidade, faça 1-2 perguntas antes de assumir. "
                "Evite texto desnecessário; foque em resolver o que o usuário pediu."
            )
            example = _format_chat_example(system, [], last_user, last_assistant)
            good_path = os.path.join(DATA_DIR, 'training', 'chat_feedback_good.txt')
            bad_path = os.path.join(DATA_DIR, 'training', 'chat_feedback_bad.txt')
            target = good_path if rating == 'up' else bad_path
            try:
                with open(target, 'a', encoding='utf-8') as f:
                    f.write(example)
                    f.write('\n')
            except Exception:
                pass

            injected = False
            if rating == 'up':
                _append_chat_feedback(example)
                try:
                    with _SELFTRAIN_LOCK:
                        p = _SELFTRAIN_RUNTIME.get('pipeline')
                        active = bool(_SELFTRAIN_RUNTIME.get('active')) and p is not None
                    if active:
                        try:
                            p.submit_texts([example])
                            injected = True
                        except Exception:
                            injected = False
                except Exception:
                    injected = False

            _update_chat_brain_memory(message, f"feedback={rating} injected={injected}")
            resp = (
                'Fechado. Registrei seu feedback.\n\n'
                'Se quiser, me diga agora o que você quer programar (ou cole o código/erro).'
            )
            return jsonify({'response': resp, 'source': 'policy', 'learned': False, 'selftrain_active': bool(injected)})

        resp = (
            'Entendi. Se você quiser avaliar, mande junto a última pergunta e a última resposta, '
            'ou use os botões de 👍/👎 no chat.\n\n'
            'Agora me diga o que você quer programar.'
        )
        return jsonify({'response': resp, 'source': 'policy', 'learned': False, 'selftrain_active': False})

    brain = _chat_brain_route(message)
    if isinstance(brain, dict) and brain.get('handled'):
        _update_chat_brain_memory(message, str(brain.get('response') or ''))
        return jsonify({'response': brain.get('response', ''), 'source': brain.get('source', 'brain'), 'learned': False, 'selftrain_active': False})

    msg_l = message.strip().lower()
    vague_tokens = {'algo', 'isso', 'aquilo', 'qualquer coisa', 'coisa', 'um pouco'}
    try:
        msg_words = [w for w in re.split(r"\s+", msg_l) if w]
    except Exception:
        msg_words = []
    has_explain_verb = ('explique' in msg_l) or msg_l.startswith('me explique') or msg_l.startswith('explica')
    is_vague_explain = False
    try:
        # Ex: "me explique algo" / "explique isso" (sem tópico)
        if has_explain_verb and len(msg_words) <= 4 and any(t in msg_l for t in vague_tokens):
            is_vague_explain = True
    except Exception:
        is_vague_explain = False
    smalltalk_tokens = {
        'oi', 'ola', 'olá', 'eai', 'e aí', 'hey', 'hi', 'hello', 'bom dia', 'boa tarde', 'boa noite',
        'tudo bem', 'blz', 'beleza', 'kk', 'kkkk', 'valeu', 'obrigado', 'obrigada'
    }
    prog_keywords = {
        'python', 'java', 'javascript', 'typescript', 'c++', 'cpp', 'c#', 'go', 'rust',
        'erro', 'bug', 'exception', 'traceback', 'stack', 'função', 'funcao', 'classe', 'class',
        'algoritmo', 'sort', 'search', 'complexidade', 'big o', 'api', 'flask', 'sql', 'regex',
        'teste', 'unit', 'pytest', 'docker', 'git'
    }
    is_smalltalk = (
        (len(msg_l) < max(1, int(smalltalk_min_chars)) and (' ' not in msg_l or msg_l in smalltalk_tokens))
        or msg_l in smalltalk_tokens
    )
    has_code_hint = ('`' in message) or ('def ' in msg_l) or ('class ' in msg_l) or ('{' in message and '}' in message)
    has_keyword = any(k in msg_l for k in prog_keywords)
    is_training_now = bool(training_state.get('is_training'))
    needs_kw = bool(is_training_now and require_kw_training and not (has_code_hint or has_keyword))
    if block_smalltalk and (is_smalltalk or is_vague_explain or needs_kw):
        repos = []
        try:
            repos = [r.get('name') for r in load_repositories() if isinstance(r, dict) and r.get('enabled', True) and r.get('name')]
        except Exception:
            repos = []
        repo_txt = (', '.join(repos[:5]) + ('...' if len(repos) > 5 else '')) if repos else 'repositórios de código'

        if is_smalltalk:
            resp = (
                'Oi! Eu sou o CodeMind. Posso te ajudar com programação.\n\n'
                'Me diga o que você quer fazer, por exemplo:\n'
                '- "crie uma função que faz X"\n'
                '- "corrija este erro" (cole o traceback)\n'
                '- "explique quicksort"\n'
                '- "gere um exemplo de API Flask"\n\n'
                f'Treinando agora em: {repo_txt}.'
            )
            return jsonify({'response': resp, 'source': 'policy', 'learned': False, 'selftrain_active': False})

        if is_vague_explain:
            resp = (
                'Consigo explicar sim — mas qual tema exatamente?\n\n'
                'Me diga 1 destes itens para eu acertar na resposta:\n'
                '- Linguagem (Python/JS/etc)\n'
                '- O tópico (ex: listas vs tuplas, quicksort, regex)\n'
                '- Um trecho de código/erro\n\n'
                f'Treinando agora em: {repo_txt}.'
            )
            return jsonify({'response': resp, 'source': 'policy', 'learned': False, 'selftrain_active': False})

        if needs_kw:
            resp = (
                'Estou treinando agora e sua mensagem ficou sem contexto técnico.\n\n'
                'Para eu responder bem, envie uma pergunta de programação com pelo menos um destes:\n'
                '- Linguagem\n'
                '- Objetivo (explicar/gerar/depurar)\n'
                '- Trecho de código ou mensagem de erro\n\n'
                f'Treinando agora em: {repo_txt}.'
            )
            return jsonify({'response': resp, 'source': 'policy', 'learned': False, 'selftrain_active': False})

        return jsonify({
            'response': (
                'Me diga o que você quer programar. Ex: "crie uma função que faz X" ou "corrija este código".\n'
                f'Treinando agora em: {repo_txt}.'
            ),
            'source': 'policy',
            'learned': False,
            'selftrain_active': False
        })

    live_model_path = os.path.join(MODELS_DIR, 'live_model.pt')
    nexus_model_path = os.path.join(MODELS_DIR, 'nexusai.pt')
    best_model_path = os.path.join(MODELS_DIR, 'best_model.pt')

    model_path = None
    for p in (live_model_path, nexus_model_path, best_model_path):
        if os.path.exists(p):
            model_path = p
            break
    tokenizer_path = os.path.join(MODELS_DIR, 'tokenizer.json')

    missing = []
    if not model_path:
        missing.append('model (live_model.pt / nexusai.pt / best_model.pt)')
    if not os.path.exists(tokenizer_path):
        missing.append('tokenizer.json')
    if missing:
        return jsonify({
            'response': 'NexusAI ainda não treinado (faltando: ' + ', '.join(missing) + '). Inicie o treino primeiro.',
            'source': 'fallback'
        })

    _TRAIN_PAUSE_EVENT.set()
    try:
        # Usa modelo otimizado
        from core.nn_np import TransformerLM
        from model.tokenizer import BPETokenizer

        config_key = 'code'
        config = get_config(config_key)

        model = None
        tokenizer = None
        try:
            model_mtime = float(os.path.getmtime(model_path))
        except Exception:
            model_mtime = None
        try:
            tokenizer_mtime = float(os.path.getmtime(tokenizer_path))
        except Exception:
            tokenizer_mtime = None
        if (
            _MODEL_CACHE['model'] is not None and
            _MODEL_CACHE['tokenizer'] is not None and
            _MODEL_CACHE['config_key'] == config_key and
            _MODEL_CACHE['model_path'] == model_path and
            _MODEL_CACHE['tokenizer_path'] == tokenizer_path and
            _MODEL_CACHE.get('model_mtime') == model_mtime and
            _MODEL_CACHE.get('tokenizer_mtime') == tokenizer_mtime
        ):
            model = _MODEL_CACHE['model']
            tokenizer = _MODEL_CACHE['tokenizer']
        else:
            tokenizer = BPETokenizer(vocab_size=config['vocab_size'])
            tokenizer.load(tokenizer_path)

            # Verifica se tokenizer foi treinado corretamente
            if len(tokenizer.encoder) < 100:
                return jsonify({
                    'response': f'Tokenizer não treinado corretamente (só {len(tokenizer.encoder)} tokens). Re-treine com repositórios válidos.',
                    'source': 'error'
                })

            model = TransformerLM(config)
            model.load(model_path)
            model.eval()

            _MODEL_CACHE['model'] = model
            _MODEL_CACHE['tokenizer'] = tokenizer
            _MODEL_CACHE['config_key'] = config_key
            _MODEL_CACHE['model_path'] = model_path
            _MODEL_CACHE['tokenizer_path'] = tokenizer_path
            _MODEL_CACHE['model_mtime'] = model_mtime
            _MODEL_CACHE['tokenizer_mtime'] = tokenizer_mtime

        is_training_now = bool(training_state.get('is_training'))
        try:
            max_turns_idle = int(config.get('chat_max_turns', 6))
        except Exception:
            max_turns_idle = 6
        try:
            max_turns_train = int(config.get('chat_max_turns_training', 2))
        except Exception:
            max_turns_train = 2
        max_turns = max(1, max_turns_train if is_training_now else max_turns_idle)
        recent = history[-max_turns:] if isinstance(history, list) else []

        mem = _load_chat_brain_state()
        mem_summary = (mem.get('summary') or '').strip()
        mem_topics = mem.get('topics') or []
        mem_topics_txt = ', '.join(mem_topics[-10:]) if mem_topics else ''

        system = (
            "Você é o CodeMind, um assistente de programação experiente e humano. "
            "Responda em português do Brasil, com clareza e objetividade. "
            "Quando fizer sentido, explique rapidamente o raciocínio e depois mostre o código. "
            "Se houver ambiguidade, faça 1-2 perguntas antes de assumir. "
            "Evite texto desnecessário; foque em resolver o que o usuário pediu."
        )
        if mem_topics_txt or mem_summary:
            system = system + "\n" + "Memória recente (resumo curto, pode estar incompleta):" + "\n"
            if mem_topics_txt:
                system = system + f"Tópicos: {mem_topics_txt}\n"
            if mem_summary:
                system = system + (mem_summary[-900:])

        prompt_parts = ["<CHAT>", f"System: {system}"]
        for turn in recent:
            role = (turn.get('role') or '').lower()
            content = (turn.get('content') or '').strip()
            if not content:
                continue
            if role == 'user':
                prompt_parts.append(f"User: {content}")
            else:
                prompt_parts.append(f"Assistant: {content}")

        prompt_parts.append(f"User: {message}")
        prompt_parts.append("Assistant:")
        full_prompt = "\n".join(prompt_parts) + "\n"

        prompt_ids = tokenizer.encode(full_prompt)

        # Trunca se exceder max_seq_len (modo rápido durante treino)
        base_max_seq = int(config.get('max_seq_len', 768) or 768)
        try:
            cap_idle = int(config.get('chat_max_seq_len', min(base_max_seq, 768)))
        except Exception:
            cap_idle = min(base_max_seq, 768)
        try:
            cap_train = int(config.get('chat_max_seq_len_training', 256))
        except Exception:
            cap_train = 256
        max_seq = max(128, min(base_max_seq, cap_train if is_training_now else cap_idle))
        if len(prompt_ids) > max_seq - 50:
            prompt_ids = prompt_ids[-(max_seq - 50):]

        try:
            max_new_idle = int(config.get('chat_max_new_tokens', 220))
        except Exception:
            max_new_idle = 220
        try:
            max_new_train = int(config.get('chat_max_new_tokens_training', 80))
        except Exception:
            max_new_train = 80
        max_new = max(16, max_new_train if is_training_now else max_new_idle)

        # Parâmetros de geração (tornam o chat menos aleatório)
        try:
            temp_idle = float(config.get('chat_temperature', config.get('temperature', 0.7)))
        except Exception:
            temp_idle = 0.7
        try:
            temp_train = float(config.get('chat_temperature_training', 0.7))
        except Exception:
            temp_train = 0.7
        temperature = float(temp_train if is_training_now else temp_idle)

        try:
            top_k_idle = int(config.get('chat_top_k', config.get('top_k', 50)))
        except Exception:
            top_k_idle = 50
        try:
            top_k_train = int(config.get('chat_top_k_training', 40))
        except Exception:
            top_k_train = 40
        top_k = int(top_k_train if is_training_now else top_k_idle)

        try:
            repetition_penalty = float(config.get('chat_repetition_penalty', 1.12))
        except Exception:
            repetition_penalty = 1.12
        try:
            repetition_window = int(config.get('chat_repetition_window', 128))
        except Exception:
            repetition_window = 128

        # EOS e tokens a evitar
        eos_token_id = None
        bad_token_ids = []
        try:
            eos_token_id = int(tokenizer.special_tokens.get(tokenizer.eos_token, 1))
        except Exception:
            eos_token_id = 1
        try:
            bad_token_ids.append(int(tokenizer.special_tokens.get(tokenizer.pad_token, 0)))
        except Exception:
            pass
        try:
            bad_token_ids.append(int(tokenizer.special_tokens.get(tokenizer.bos_token, 2)))
        except Exception:
            pass

        # Gera + coleta stats para heurística de qualidade
        out = model.generate(
            prompt_ids,
            max_new_tokens=max_new,
            temperature=temperature,
            top_k=top_k,
            return_stats=True,
            eos_token_id=eos_token_id,
            bad_token_ids=bad_token_ids,
            repetition_penalty=repetition_penalty,
            repetition_window=repetition_window
        )
        if isinstance(out, tuple) and len(out) == 2:
            generated_ids, gen_stats = out
        else:
            generated_ids, gen_stats = out, {'avg_max_prob': 0.0, 'avg_entropy': 0.0}

        completion = tokenizer.decode(generated_ids[len(prompt_ids):]).strip()

        try:
            eos_txt = str(getattr(tokenizer, 'eos_token', '<EOS>'))
            if eos_txt and eos_txt in completion:
                completion = completion.split(eos_txt, 1)[0].strip()
        except Exception:
            pass

        if completion.lower().startswith('assistant:'):
            completion = completion.split(':', 1)[1].strip()
        if '\nUser:' in completion:
            completion = completion.split('\nUser:', 1)[0].strip()
        if '\nSystem:' in completion:
            completion = completion.split('\nSystem:', 1)[0].strip()

        def _looks_like_gibberish(text: str) -> bool:
            try:
                t = (text or '').strip()
                if not t:
                    return True
                if len(t) >= 60:
                    letters = sum(1 for c in t if c.isalpha())
                    digits = sum(1 for c in t if c.isdigit())
                    spaces = sum(1 for c in t if c.isspace())
                    punct = len(t) - letters - digits - spaces
                    # Poucas letras (muito número/símbolo) -> lixo
                    if letters / max(1, len(t)) < 0.45:
                        return True
                    # Muitos dígitos/símbolos -> lixo
                    if (digits + punct) / max(1, len(t)) > 0.35:
                        return True
                # Repetição de "palavra" suspeita
                words = re.findall(r"[A-Za-zÀ-ÿ]{3,}", t)
                if len(words) >= 8:
                    uniq = len(set(w.lower() for w in words))
                    if uniq / max(1, len(words)) < 0.35:
                        return True
                return False
            except Exception:
                return False

        if bool(training_state.get('is_training')) and _looks_like_gibberish(completion):
            completion = (
                'Ainda estou no começo do aprendizado e sua pergunta ficou muito aberta. '
                'Me diga o tópico exato (ex: "quicksort", "listas vs tuplas", "erro TypeError") '
                'ou cole o código/erro que eu analiso.'
            )

        # Heurística de baixa confiança: quando o modelo está muito incerto, peça mais contexto
        try:
            low_conf = float(gen_stats.get('avg_max_prob', 0.0)) < float(config.get('chat_min_avg_max_prob', 0.12))
        except Exception:
            low_conf = False
        try:
            high_ent = float(gen_stats.get('avg_entropy', 0.0)) > float(config.get('chat_max_avg_entropy', 7.5))
        except Exception:
            high_ent = False
        if (low_conf or high_ent) and len(message) < 120:
            completion = (
                'Sua pergunta ficou meio aberta pra eu responder com precisão. '
                'Me diga: linguagem (Python/JS/etc), objetivo (explicar/gerar/depurar) '
                'e, se tiver, cole o trecho de código ou o erro.'
            )

        _update_chat_brain_memory(message, completion)

        recent2 = recent
        try:
            recent2 = list(recent) if isinstance(recent, list) else []
        except Exception:
            recent2 = []
        learned = False
        selftrain_active = False
        allow_learn = bool(learn)
        try:
            if _looks_like_gibberish_for_memory(completion):
                allow_learn = False
        except Exception:
            pass
        try:
            if low_conf or high_ent:
                allow_learn = False
        except Exception:
            pass
        if allow_learn:
            example = _format_chat_example(system, recent2, message, completion)
            _append_chat_feedback(example)
            try:
                with _SELFTRAIN_LOCK:
                    p = _SELFTRAIN_RUNTIME.get('pipeline')
                    selftrain_active = bool(_SELFTRAIN_RUNTIME.get('active')) and p is not None
                if selftrain_active:
                    try:
                        p.submit_texts([example])
                        learned = True
                    except Exception:
                        learned = False
            except Exception:
                pass

        return jsonify({'response': completion, 'source': 'model', 'learned': learned, 'selftrain_active': selftrain_active})

    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        try:
            _TRAIN_PAUSE_EVENT.clear()
        except Exception:
            pass


@app.route('/api/chat_brain_reset', methods=['POST'])
def api_chat_brain_reset():
    try:
        p = _chat_brain_state_path()
        try:
            if os.path.exists(p):
                os.remove(p)
        except Exception:
            pass
        _save_chat_brain_state({'summary': '', 'topics': []})
        return jsonify({'success': True})
    except Exception:
        return jsonify({'success': False}), 500


@app.route('/api/chat_feedback', methods=['POST'])
def api_chat_feedback():
    data = request.get_json(silent=True) or {}
    rating = (data.get('rating') or '').strip().lower()
    user = (data.get('user') or '').strip()
    assistant = (data.get('assistant') or '').strip()

    if rating not in {'up', 'down'}:
        return jsonify({'success': False, 'error': 'rating inválido'}), 400
    if not user or not assistant:
        return jsonify({'success': False, 'error': 'payload vazio'}), 400

    try:
        os.makedirs(os.path.join(DATA_DIR, 'training'), exist_ok=True)
    except Exception:
        pass

    system = (
        "Você é o CodeMind, um assistente de programação experiente e humano. "
        "Responda em português do Brasil, com clareza e objetividade. "
        "Quando fizer sentido, explique rapidamente o raciocínio e depois mostre o código. "
        "Se houver ambiguidade, faça 1-2 perguntas antes de assumir. "
        "Evite texto desnecessário; foque em resolver o que o usuário pediu."
    )
    example = _format_chat_example(system, [], user, assistant)

    good_path = os.path.join(DATA_DIR, 'training', 'chat_feedback_good.txt')
    bad_path = os.path.join(DATA_DIR, 'training', 'chat_feedback_bad.txt')

    target = good_path if rating == 'up' else bad_path
    try:
        with open(target, 'a', encoding='utf-8') as f:
            f.write(example)
            f.write('\n')
    except Exception:
        return jsonify({'success': False, 'error': 'falha ao salvar'}), 500

    injected = False
    if rating == 'up':
        _append_chat_feedback(example)
        try:
            with _SELFTRAIN_LOCK:
                p = _SELFTRAIN_RUNTIME.get('pipeline')
                active = bool(_SELFTRAIN_RUNTIME.get('active')) and p is not None
            if active:
                try:
                    p.submit_texts([example])
                    injected = True
                except Exception:
                    injected = False
        except Exception:
            injected = False

    return jsonify({'success': True, 'injected': injected})


@app.route('/api/problems')
def api_problems():
    """Retorna lista de problemas"""
    from intelligence.code_executor import ProblemGenerator
    generator = ProblemGenerator()
    return jsonify(generator.get_all_problems())


@app.route('/api/repositories')
def api_repositories():
    repos = load_repositories()
    out = []
    for i, r in enumerate(repos if isinstance(repos, list) else []):
        if not isinstance(r, dict):
            continue
        name = r.get('name')
        url = r.get('url')
        enabled = bool(r.get('enabled', True))
        repo_path = os.path.join(REPOS_DIR, name) if name else None
        exists = bool(repo_path and os.path.exists(repo_path))
        out.append({
            'order': int(i),
            'name': name,
            'url': url,
            'enabled': enabled,
            'exists': exists,
            'path': repo_path
        })
    training_sequence = [x for x in out if x.get('enabled') and x.get('exists')]
    return jsonify({'repositories': out, 'training_sequence': training_sequence})


@app.route('/api/execute', methods=['POST'])
def api_execute():
    """Executa código e retorna resultado"""
    from intelligence.code_executor import CodeExecutor, ProblemGenerator
    
    data = request.get_json()
    code = data.get('code', '')
    problem_id = data.get('problem_id')
    
    executor = CodeExecutor(timeout=5.0)
    
    # Pega casos de teste do problema
    test_cases = []
    if problem_id:
        generator = ProblemGenerator()
        problem = generator.get_problem(problem_id)
        if problem:
            test_cases = problem.get('test_cases', [])
    
    result = executor.execute(code, test_cases)
    
    return jsonify({
        'success': result.success,
        'output': result.output,
        'error': result.error,
        'tests_passed': result.tests_passed,
        'tests_total': result.tests_total,
        'execution_time': result.execution_time
    })


@app.route('/api/submit', methods=['POST'])
def api_submit():
    """Submete solução para avaliação"""
    from intelligence.code_executor import CodeExecutor, ProblemGenerator
    
    data = request.get_json()
    code = data.get('code', '')
    problem_id = data.get('problem_id')
    
    if not problem_id:
        return jsonify({'error': 'Problem ID required'}), 400
    
    generator = ProblemGenerator()
    problem = generator.get_problem(problem_id)
    
    if not problem:
        return jsonify({'error': 'Problem not found'}), 404
    
    executor = CodeExecutor(timeout=5.0)
    evaluation = executor.evaluate_solution(code, problem)
    
    return jsonify(evaluation)


@app.route('/api/generate', methods=['POST'])
def api_generate():
    """Gera código usando a IA"""
    data = request.get_json()
    problem_id = data.get('problem_id')
    prompt = data.get('prompt', '')

    _TRAIN_PAUSE_EVENT.set()

    live_model_path = os.path.join(MODELS_DIR, 'live_model.pt')
    nexus_model_path = os.path.join(MODELS_DIR, 'nexusai.pt')
    best_model_path = os.path.join(MODELS_DIR, 'best_model.pt')

    model_path = None
    for p in (live_model_path, nexus_model_path, best_model_path):
        if os.path.exists(p):
            model_path = p
            break
    tokenizer_path = os.path.join(MODELS_DIR, 'tokenizer.json')
    
    # Se modelo não existe, retorna template
    if not model_path or not os.path.exists(tokenizer_path):
        missing = []
        if not model_path:
            missing.append('model (live_model.pt / nexusai.pt / best_model.pt)')
        if not os.path.exists(tokenizer_path):
            missing.append('tokenizer.json')

        if missing:
            try:
                _TRAIN_PAUSE_EVENT.clear()
            except Exception:
                pass
            return jsonify({'error': 'Modelo não treinado (faltando: ' + ', '.join(missing) + ')'}), 400

        # fallback antigo
        model_path = best_model_path

    if not os.path.exists(model_path):
        from intelligence.code_executor import ProblemGenerator
        generator = ProblemGenerator()
        problem = generator.get_problem(problem_id)
        
        if problem:
            # Gera solução exemplo (fallback)
            solutions = {
                'hello_world': 'def hello_world():\n    return "Hello, World!"',
                'soma': 'def soma(a, b):\n    return a + b',
                'par_impar': 'def is_par(n):\n    return n % 2 == 0',
                'fibonacci': 'def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)',
                'palindromo': 'def is_palindrome(s):\n    return s == s[::-1]',
                'fatorial': 'def fatorial(n):\n    if n <= 1:\n        return 1\n    return n * fatorial(n-1)',
                'bubble_sort': 'def bubble_sort(arr):\n    n = len(arr)\n    for i in range(n):\n        for j in range(0, n-i-1):\n            if arr[j] > arr[j+1]:\n                arr[j], arr[j+1] = arr[j+1], arr[j]\n    return arr',
                'binary_search': 'def binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while left <= right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            left = mid + 1\n        else:\n            right = mid - 1\n    return -1',
                'two_sum': 'def two_sum(nums, target):\n    seen = {}\n    for i, num in enumerate(nums):\n        complement = target - num\n        if complement in seen:\n            return [seen[complement], i]\n        seen[num] = i\n    return []'
            }
            
            code = solutions.get(problem_id, problem.get('template', '# Código aqui'))
            try:
                _TRAIN_PAUSE_EVENT.clear()
            except Exception:
                pass
            return jsonify({'code': code, 'source': 'fallback'})
        
        try:
            _TRAIN_PAUSE_EVENT.clear()
        except Exception:
            pass
        return jsonify({'error': 'Modelo não treinado e problema não encontrado'}), 400
    
    try:
        from core.nn_np import TransformerLM
        from model.tokenizer import BPETokenizer
        from intelligence.code_executor import CodeExecutor, ProblemGenerator

        config_key = 'code'
        config = get_config(config_key)

        model = None
        tokenizer = None
        try:
            model_mtime = float(os.path.getmtime(model_path))
        except Exception:
            model_mtime = None
        try:
            tokenizer_mtime = float(os.path.getmtime(tokenizer_path))
        except Exception:
            tokenizer_mtime = None
        if (
            _MODEL_CACHE['model'] is not None and
            _MODEL_CACHE['tokenizer'] is not None and
            _MODEL_CACHE['config_key'] == config_key and
            _MODEL_CACHE['model_path'] == model_path and
            _MODEL_CACHE['tokenizer_path'] == tokenizer_path and
            _MODEL_CACHE.get('model_mtime') == model_mtime and
            _MODEL_CACHE.get('tokenizer_mtime') == tokenizer_mtime
        ):
            model = _MODEL_CACHE['model']
            tokenizer = _MODEL_CACHE['tokenizer']
        else:
            model = TransformerLM(config)
            model.load(model_path)
            model.eval()

            tokenizer = BPETokenizer(vocab_size=config['vocab_size'])
            tokenizer.load(tokenizer_path)

            _MODEL_CACHE['model'] = model
            _MODEL_CACHE['tokenizer'] = tokenizer
            _MODEL_CACHE['config_key'] = config_key
            _MODEL_CACHE['model_path'] = model_path
            _MODEL_CACHE['tokenizer_path'] = tokenizer_path

        generator = ProblemGenerator()
        problem = generator.get_problem(problem_id) if problem_id else None
        executor = CodeExecutor(timeout=5.0)

        def _extract_candidate_code(text: str) -> str:
            if '```' in text:
                parts = text.split('```')
                if len(parts) >= 3:
                    return parts[1].strip().lstrip('python').strip()
            return text.strip()

        def _generate_once(user_prompt: str, max_new_tokens: int = 220) -> str:
            prompt_ids = tokenizer.encode(user_prompt)
            generated_ids = model.generate(prompt_ids, max_new_tokens=max_new_tokens, temperature=0.7)
            completion = tokenizer.decode(generated_ids[len(prompt_ids):])
            return _extract_candidate_code(completion)

        base_prompt = prompt
        if problem:
            base_prompt = f"Problema: {problem['description']}\nGere apenas o código Python da solução.\n"

        candidate = _generate_once(base_prompt)

        evaluation = None
        if problem:
            evaluation = executor.evaluate_solution(candidate, problem)
            if not evaluation.get('success') or evaluation.get('tests_total', 0) == 0 or evaluation.get('tests_passed', 0) != evaluation.get('tests_total', 0):
                attempts = 2
                last_error = evaluation.get('error', '')
                for _ in range(attempts):
                    fix_prompt = (
                        f"Problema: {problem['description']}\n"
                        f"Seu código atual falhou. Corrija.\n"
                        f"Erro/feedback:\n{last_error[:800]}\n"
                        f"Código atual:\n{candidate}\n\n"
                        f"Gere apenas o código Python corrigido."
                    )
                    candidate = _generate_once(fix_prompt)
                    evaluation = executor.evaluate_solution(candidate, problem)
                    if evaluation.get('tests_total', 0) > 0 and evaluation.get('tests_passed', 0) == evaluation.get('tests_total', 0) and evaluation.get('success'):
                        break
                    last_error = evaluation.get('error', '')

        response = {
            'code': candidate,
            'source': 'model',
        }

        if evaluation is not None:
            response['evaluation'] = {
                'success': evaluation.get('success', False),
                'score': evaluation.get('score', 0.0),
                'tests_passed': evaluation.get('tests_passed', 0),
                'tests_total': evaluation.get('tests_total', 0),
                'execution_time': evaluation.get('execution_time', 0.0),
                'feedback': evaluation.get('feedback', ''),
                'error': evaluation.get('error', '')
            }

        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        try:
            _TRAIN_PAUSE_EVENT.clear()
        except Exception:
            pass


@app.route('/api/feedback', methods=['POST'])
def api_feedback():
    """Registra feedback sobre resposta da IA"""
    data = request.get_json()
    problem_id = data.get('problem_id')
    helpful = data.get('helpful', False)
    
    # Salva feedback
    feedback_file = os.path.join(DATA_DIR, 'ai_feedback.json')
    
    feedback_data = []
    if os.path.exists(feedback_file):
        with open(feedback_file, 'r') as f:
            feedback_data = json.load(f)
    
    feedback_data.append({
        'problem_id': problem_id,
        'helpful': helpful,
        'timestamp': datetime.now().isoformat()
    })
    
    with open(feedback_file, 'w') as f:
        json.dump(feedback_data, f, indent=2)
    
    return jsonify({'success': True})


# ============== ADVANCED TRAINING API ==============

@app.route('/api/prepare_dataset', methods=['POST'])
def api_prepare_dataset():
    """Prepara dataset de treino a partir dos repositórios"""
    from intelligence.data_pipeline import DataPipeline
    
    pipeline = DataPipeline(DATA_DIR)
    
    # Processa todos os repositórios
    all_samples = []
    repos = load_repositories()
    
    for repo in repos:
        if repo.get('enabled', True):
            repo_path = os.path.join(REPOS_DIR, repo['name'])
            if os.path.exists(repo_path):
                add_log(f"📂 Processando {repo['name']}...")
                samples = pipeline.process_repository(repo_path)
                all_samples.extend(samples)
                add_log(f"   → {len(samples)} amostras extraídas")
    
    if not all_samples:
        return jsonify({'error': 'Nenhuma amostra encontrada'}), 400
    
    # Cria dataset
    dataset = pipeline.create_training_dataset(all_samples, balance=True)
    
    # Salva
    dataset_path = pipeline.save_dataset(dataset, 'codemind_dataset')
    
    # Cria curriculum
    curriculum = pipeline.get_curriculum(dataset)
    
    return jsonify({
        'success': True,
        'dataset_path': dataset_path,
        'stats': pipeline.get_stats(),
        'metadata': dataset['metadata'],
        'curriculum_phases': len(curriculum)
    })


@app.route('/api/training_advanced', methods=['POST'])
def api_training_advanced():
    """Inicia treino avançado com curriculum"""
    # Similar ao start_training mas usa AdvancedTrainer
    if training_state['is_training']:
        return jsonify({'error': 'Treino já em andamento'}), 400
    
    data = request.get_json() or {}
    model_size = 'code'
    use_curriculum = data.get('use_curriculum', True)
    
    config = get_config(model_size)
    config['model_path'] = os.path.join(MODELS_DIR, 'best_model.pt')
    config['tokenizer_path'] = os.path.join(MODELS_DIR, 'tokenizer.json')
    
    def run_advanced_training():
        global training_state
        try:
            training_state['is_training'] = True
            training_state['status'] = 'preparing'
            
            from intelligence.data_pipeline import DataPipeline
            from intelligence.advanced_trainer import AdvancedTrainer
            from model.transformer import TransformerLM
            from model.tokenizer import BPETokenizer
            
            add_log("🚀 Iniciando treino avançado...")
            
            # Carrega dataset
            pipeline = DataPipeline(DATA_DIR)
            dataset_path = os.path.join(pipeline.processed_dir, 'codemind_dataset.json')
            
            if not os.path.exists(dataset_path):
                add_log("📦 Preparando dataset primeiro...")
                # Prepara dataset
                all_samples = []
                repos = load_repositories()
                for repo in repos:
                    if repo.get('enabled', True):
                        repo_path = os.path.join(REPOS_DIR, repo['name'])
                        if os.path.exists(repo_path):
                            samples = pipeline.process_repository(repo_path)
                            all_samples.extend(samples)
                
                if not all_samples:
                    add_log("❌ Nenhum dado encontrado!")
                    training_state['status'] = 'error'
                    return
                
                dataset = pipeline.create_training_dataset(all_samples)
                pipeline.save_dataset(dataset)
            
            dataset = pipeline.load_dataset('codemind_dataset')
            add_log(f"📊 Dataset carregado: {dataset['metadata']['total_samples']} amostras")
            
            # Cria modelo e tokenizer
            add_log("🧠 Inicializando modelo...")
            model = TransformerLM(config)
            tokenizer = BPETokenizer(vocab_size=config['vocab_size'])
            
            # Treina tokenizer se necessário
            tokenizer_path = os.path.join(MODELS_DIR, 'tokenizer.json')
            if os.path.exists(tokenizer_path):
                tokenizer.load(tokenizer_path)
            else:
                texts = [s['code'] for s in dataset['train']]
                tokenizer.train(texts)
                tokenizer.save(tokenizer_path)
            
            # Cria trainer avançado
            trainer = AdvancedTrainer(model, tokenizer, config)
            
            # Callback para atualizar estado
            def update_callback(metrics):
                try:
                    training_state['current_loss'] = float(metrics['loss'])
                except Exception:
                    training_state['current_loss'] = metrics['loss']
                training_state['progress'] = int((metrics['step'] / (len(dataset['train']) * 30)) * 100)
                add_log(f"Step {metrics['step']} | Loss: {metrics['loss']:.4f}")
            
            trainer.add_callback(update_callback)
            
            training_state['status'] = 'training'
            
            if use_curriculum:
                curriculum = pipeline.get_curriculum(dataset)
                add_log(f"📚 Usando curriculum com {len(curriculum)} fases")
                result = trainer.train_with_curriculum(curriculum)
            else:
                # Treino direto
                curriculum = [{
                    'name': 'Full Training',
                    'difficulty': 'all',
                    'samples': dataset['train'],
                    'epochs': config.get('num_epochs', 10),
                    'learning_rate': config.get('learning_rate', 0.001)
                }]
                result = trainer.train_with_curriculum(curriculum)
            
            # Salva modelo final
            model.save(os.path.join(MODELS_DIR, 'best_model.pt'))
            add_log("✅ Treino concluído!")
            
            training_state['status'] = 'completed'
            training_state['progress'] = 100
            
        except Exception as e:
            add_log(f"❌ Erro: {str(e)}")
            training_state['status'] = 'error'
        finally:
            training_state['is_training'] = False
    
    thread = threading.Thread(target=run_advanced_training)
    thread.daemon = True
    thread.start()
    
    return jsonify({'success': True, 'message': 'Treino avançado iniciado'})


if __name__ == '__main__':
    print("\n" + "="*60)
    print("🔥 CodeMind Web - Interface de Auto-Treino")
    print("="*60)
    print(f"\n📂 Diretório de dados: {DATA_DIR}")
    print(f"📦 Diretório de modelos: {MODELS_DIR}")
    print("\n🌐 Acesse: http://localhost:5000")
    print("   - /           → Gerenciar repositórios")
    print("   - /dashboard  → Métricas e testes")
    print("   - /playground → Testar IA em tempo real")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
