"""
Скрипт генерации текста с помощью обученной LLM
"""

import argparse
import torch

from config import Config
from tokenizer import Tokenizer
from model import GPT


def load_model(model_path: str, tokenizer_path: str, device: str):
    """Загрузить обученную модель и токенизатор"""
    
    # Загружаем токенизатор
    tokenizer = Tokenizer()
    tokenizer.load(tokenizer_path)
    
    # Загружаем checkpoint
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    # Восстанавливаем конфигурацию
    config = Config()
    saved_config = checkpoint.get('config', {})
    for key, value in saved_config.items():
        if hasattr(config, key):
            setattr(config, key, value)
    
    # Создаём модель
    vocab_size = checkpoint.get('vocab_size', tokenizer.vocab_size)
    model = GPT(config, vocab_size=vocab_size).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, tokenizer, config


def generate(
    model: GPT,
    tokenizer: Tokenizer,
    prompt: str,
    max_tokens: int = 100,
    temperature: float = 1.0,
    top_k: int = None,
    device: str = "cpu"
) -> str:
    """Сгенерировать текст на основе prompt"""
    
    # Кодируем prompt
    tokens = tokenizer.encode(prompt)
    idx = torch.tensor([tokens], dtype=torch.long, device=device)
    
    # Генерируем
    output = model.generate(idx, max_tokens, temperature=temperature, top_k=top_k)
    
    # Декодируем
    generated = tokenizer.decode(output[0].tolist())
    
    return generated


def main():
    parser = argparse.ArgumentParser(description="Генерация текста с LLM")
    parser.add_argument("--prompt", type=str, default="", help="Начальный текст")
    parser.add_argument("--max_tokens", type=int, default=200, help="Максимум токенов")
    parser.add_argument("--temperature", type=float, default=0.8, help="Temperature (0.1-2.0)")
    parser.add_argument("--top_k", type=int, default=40, help="Top-k sampling")
    parser.add_argument("--model", type=str, default="model.pt", help="Путь к модели")
    parser.add_argument("--tokenizer", type=str, default="tokenizer.json", help="Путь к токенизатору")
    parser.add_argument("--interactive", action="store_true", help="Интерактивный режим")
    args = parser.parse_args()
    
    # Устройство
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Устройство: {device}")
    
    # Загружаем модель
    print("Загрузка модели...")
    try:
        model, tokenizer, config = load_model(args.model, args.tokenizer, device)
    except FileNotFoundError:
        print(f"Ошибка: файл модели '{args.model}' не найден.")
        print("Сначала обучите модель: python train.py")
        return
    
    if args.interactive:
        # Интерактивный режим
        print("\n=== Интерактивный режим ===")
        print("Введите текст для генерации (или 'exit' для выхода)")
        print(f"Параметры: temperature={args.temperature}, top_k={args.top_k}, max_tokens={args.max_tokens}")
        print("-" * 50)
        
        while True:
            try:
                prompt = input("\n> ")
                if prompt.lower() == 'exit':
                    break
                
                result = generate(
                    model, tokenizer, prompt,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    device=device
                )
                print(f"\n{result}")
                
            except KeyboardInterrupt:
                break
        
        print("\nДо свидания!")
    
    else:
        # Одноразовая генерация
        if not args.prompt:
            args.prompt = " "  # Пустой prompt для генерации с нуля
        
        print(f"\nPrompt: '{args.prompt}'")
        print("-" * 50)
        
        result = generate(
            model, tokenizer, args.prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            device=device
        )
        print(result)


if __name__ == "__main__":
    main()
