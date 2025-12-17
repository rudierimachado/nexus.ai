"""
main.py - ENTRY POINT PRINCIPAL
Interface de linha de comando para o CodeMind
"""

import argparse
import sys
import os
from config import get_config, load_config_from_file, print_config
from engine.trainer import Trainer

def train_mode(args):
    """Modo de treino"""
    print("\n🔥 MODO TREINO")
    
    # Carrega config
    if args.config:
        config = load_config_from_file(args.config)
    else:
        config = get_config(args.model_size)
    
    # Override com argumentos
    if args.data_path:
        config['data_path'] = args.data_path
    if args.epochs:
        config['num_epochs'] = args.epochs
    if args.lr:
        config['learning_rate'] = args.lr
    
    print_config(config)
    
    # Cria trainer
    trainer = Trainer(config)
    
    # Prepara dados
    trainer.prepare_data(config['data_path'])
    
    # Treina
    trainer.train(
        num_epochs=config['num_epochs'],
        save_dir='models',
        log_interval=args.log_interval
    )
    
    # Testa geração
    if args.test_prompt:
        trainer.test_generation(args.test_prompt)

def agent_mode(args):
    """Modo agente (chat interativo) - DESABILITADO"""
    print("\n🚫 Chat no terminal desabilitado")
    print("Use apenas a interface Web:")
    print("  python main.py web")
    print("Depois acesse: http://localhost:5000/chat")
    sys.exit(1)

def web_mode(args):
    """Inicia a interface Web (Flask)"""
    from web.app import app

    host = getattr(args, 'host', '0.0.0.0')
    port = getattr(args, 'port', 5000)
    debug = bool(getattr(args, 'debug', False))

    print("\n🔥 Iniciando CodeMind Web...")
    print(f"🌐 Acesse: http://localhost:{port}")
    print("   - /chat → Conversar")
    app.run(debug=debug, host=host, port=port)

def print_help():
    """Imprime ajuda"""
    help_text = """
📖 AJUDA - CodeMind Agent

COMANDOS:
  /help              Mostra esta ajuda
  /stats             Estatísticas do sistema
  /analyze           Analisa código (cola código interativamente)
  /feedback [sim/não] Dá feedback sobre última resposta
  /save              Salva estado atual
  /exit              Sai do programa

EXEMPLOS DE USO:
  "Crie uma função para ordenar uma lista"
  "Explique o que é recursão"
  "Como corrigir erro de index out of range?"
  "Otimize este código: [código]"
  
DICAS:
  - Seja específico nas perguntas
  - Use feedback para melhorar o sistema
  - O agente aprende com cada interação
  - Salve o estado regularmente
"""
    print(help_text)

def prepare_data_mode(args):
    """Modo de preparação de dados"""
    print("\n📦 MODO PREPARAÇÃO DE DADOS")
    
    from model.tokenizer import BPETokenizer
    
    # Carrega config
    config = get_config(args.model_size)
    
    # Cria tokenizer
    tokenizer = BPETokenizer(vocab_size=config['vocab_size'])
    
    # Carrega textos
    print(f"Carregando dados de {args.data_path}...")
    
    texts = []
    if os.path.isdir(args.data_path):
        for root, dirs, files in os.walk(args.data_path):
            for file in files:
                if file.endswith(('.py', '.txt')):
                    filepath = os.path.join(root, file)
                    try:
                        with open(filepath, 'r', encoding='utf-8') as f:
                            texts.append(f.read())
                    except:
                        pass
    else:
        with open(args.data_path, 'r', encoding='utf-8') as f:
            texts.append(f.read())
    
    print(f"Total de textos: {len(texts):,}")
    
    # Treina tokenizer
    tokenizer.train(texts, verbose=True)
    
    # Salva
    os.makedirs('models', exist_ok=True)
    tokenizer.save('models/tokenizer.json')
    
    print("\n✓ Tokenizer treinado e salvo em models/tokenizer.json")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description='CodeMind - AI Agent para Programação',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  # Treinar modelo
  python main.py train --data-path data/code --epochs 10
  
  # Iniciar interface Web (chat)
  python main.py web
  
  # Preparar dados
  python main.py prepare --data-path data/raw_code
  
  # Usar config customizada
  python main.py train --config config.yaml
"""
    )
    
    subparsers = parser.add_subparsers(dest='mode', help='Modo de operação')
    
    # Train mode
    train_parser = subparsers.add_parser('train', help='Treinar modelo')
    train_parser.add_argument('--data-path', type=str, help='Caminho para dados')
    train_parser.add_argument('--config', type=str, help='Arquivo de configuração')
    train_parser.add_argument('--model-size', type=str, default='medium',
                             choices=['tiny', 'small', 'medium', 'large'],
                             help='Tamanho do modelo')
    train_parser.add_argument('--epochs', type=int, help='Número de épocas')
    train_parser.add_argument('--lr', type=float, help='Learning rate')
    train_parser.add_argument('--log-interval', type=int, default=10,
                             help='Intervalo de log')
    train_parser.add_argument('--test-prompt', type=str,
                             help='Prompt para testar geração após treino')
    
    # Agent mode
    agent_parser = subparsers.add_parser('agent', help='(DESABILITADO) Chat interativo via terminal')
    agent_parser.add_argument('--debug', action='store_true', help='Modo debug')

    # Web mode
    web_parser = subparsers.add_parser('web', help='Iniciar interface Web (Flask)')
    web_parser.add_argument('--host', type=str, default='0.0.0.0', help='Host para bind (default: 0.0.0.0)')
    web_parser.add_argument('--port', type=int, default=5000, help='Porta (default: 5000)')
    web_parser.add_argument('--debug', action='store_true', help='Debug (default: desligado)')
    
    # Prepare mode
    prepare_parser = subparsers.add_parser('prepare', help='Preparar dados')
    prepare_parser.add_argument('--data-path', type=str, required=True,
                               help='Caminho para dados brutos')
    prepare_parser.add_argument('--model-size', type=str, default='medium')
    
    args = parser.parse_args()
    
    if not args.mode:
        parser.print_help()
        sys.exit(1)
    
    # Cria diretórios necessários
    os.makedirs('models', exist_ok=True)
    os.makedirs('memory', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    
    # Executa modo
    if args.mode == 'train':
        train_mode(args)
    elif args.mode == 'agent':
        agent_mode(args)
    elif args.mode == 'web':
        web_mode(args)
    elif args.mode == 'prepare':
        prepare_data_mode(args)

if __name__ == '__main__':
    main()