"""
Скрипт обучения LLM
Поддерживает загрузку текстов из .txt и .pdf файлов
Оптимизировано для GPU: Mixed Precision + Gradient Accumulation
"""

import os
import argparse
import torch
from pathlib import Path

from config import Config
from tokenizer import Tokenizer
from model import GPT

# Попытка импорта PyMuPDF для PDF
try:
    import fitz  # PyMuPDF
    HAS_PYMUPDF = True
except ImportError:
    HAS_PYMUPDF = False
    print("PyMuPDF не установлен. PDF файлы будут пропущены.")
    print("Установите: pip install PyMuPDF")


def load_text_file(path: str) -> str:
    """Загрузить текстовый файл"""
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()


def load_pdf_file(path: str) -> str:
    """Извлечь текст из PDF файла"""
    if not HAS_PYMUPDF:
        return ""
    
    text = []
    doc = fitz.open(path)
    for page in doc:
        text.append(page.get_text())
    doc.close()
    return '\n'.join(text)


def load_all_texts(data_dir: str) -> str:
    """Загрузить все тексты из директории"""
    texts = []
    data_path = Path(data_dir)
    
    if not data_path.exists():
        raise FileNotFoundError(f"Директория не найдена: {data_dir}")
    
    # Загружаем .txt файлы
    for txt_file in data_path.glob("*.txt"):
        print(f"Загружаю: {txt_file.name}")
        texts.append(load_text_file(str(txt_file)))
    
    # Загружаем .pdf файлы
    for pdf_file in data_path.glob("*.pdf"):
        print(f"Загружаю PDF: {pdf_file.name}")
        texts.append(load_pdf_file(str(pdf_file)))
    
    if not texts:
        raise ValueError(f"Нет файлов .txt или .pdf в {data_dir}")
    
    combined = '\n\n'.join(texts)
    print(f"Всего загружено: {len(combined):,} символов")
    return combined


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str):
    """Создать случайный батч для обучения"""
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)


def train(config: Config, epochs: int = None, accumulation_steps: int = 4):
    """
    Основной цикл обучения с оптимизациями:
    - Mixed Precision (FP16) для экономии памяти
    - Gradient Accumulation для большего эффективного батча
    """
    
    # Определяем устройство
    if config.device == "cuda" and not torch.cuda.is_available():
        print("CUDA недоступна, использую CPU")
        device = "cpu"
    else:
        device = config.device
    print(f"Устройство: {device}")
    
    # Mixed Precision - только для CUDA
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler('cuda') if use_amp else None
    print(f"Mixed Precision (FP16): {'Включено' if use_amp else 'Выключено'}")
    print(f"Gradient Accumulation: {accumulation_steps} шагов")
    print(f"Эффективный batch size: {config.batch_size * accumulation_steps}")
    
    # Загружаем тексты
    print("\n=== Загрузка данных ===")
    text = load_all_texts(config.data_dir)
    
    # Создаём токенизатор
    print("\n=== Создание токенизатора ===")
    tokenizer = Tokenizer(text)
    tokenizer.save(config.tokenizer_path)
    
    # Кодируем текст
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    print(f"Данные: {len(data):,} токенов")
    
    # Создаём модель
    print("\n=== Создание модели ===")
    model = GPT(config, vocab_size=tokenizer.vocab_size).to(device)
    
    # Оптимизатор
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    
    # Количество эпох
    num_epochs = epochs if epochs else config.epochs
    
    # Обучение
    print(f"\n=== Обучение ({num_epochs} эпох) ===")
    model.train()
    
    for epoch in range(num_epochs):
        total_loss = 0.0
        
        for micro_step in range(accumulation_steps):
            # Получаем батч
            x, y = get_batch(data, config.block_size, config.batch_size, device)
            
            # Forward pass с Mixed Precision
            if use_amp:
                with torch.amp.autocast('cuda'):
                    logits, loss = model(x, y)
                    loss = loss / accumulation_steps  # Нормализуем loss
                
                # Backward pass с scaler
                scaler.scale(loss).backward()
            else:
                logits, loss = model(x, y)
                loss = loss / accumulation_steps
                loss.backward()
            
            total_loss += loss.item()
        
        # Обновляем веса после накопления градиентов
        if use_amp:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        
        optimizer.zero_grad()
        
        # Логирование
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Эпоха {epoch+1}/{num_epochs} | Loss: {total_loss:.4f}")
    
    # Сохраняем модель
    print(f"\n=== Сохранение модели ===")
    torch.save({
        'model_state_dict': model.state_dict(),
        'vocab_size': tokenizer.vocab_size,
        'config': {
            'block_size': config.block_size,
            'n_embd': config.n_embd,
            'n_head': config.n_head,
            'n_layer': config.n_layer,
            'dropout': config.dropout,
        }
    }, config.model_path)
    print(f"Модель сохранена: {config.model_path}")
    
    return model, tokenizer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Обучение LLM")
    parser.add_argument("--epochs", type=int, default=None, help="Количество эпох")
    parser.add_argument("--data", type=str, default="data", help="Путь к данным")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--batch", type=int, default=None, help="Размер батча")
    parser.add_argument("--accum", type=int, default=4, help="Gradient accumulation steps")
    args = parser.parse_args()
    
    config = Config()
    if args.data:
        config.data_dir = args.data
    if args.lr:
        config.learning_rate = args.lr
    if args.batch:
        config.batch_size = args.batch
    
    train(config, epochs=args.epochs, accumulation_steps=args.accum)
