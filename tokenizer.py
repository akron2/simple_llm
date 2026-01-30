"""
Простой character-level токенизатор
"""

import json
from typing import List


class Tokenizer:
    """
    Посимвольный токенизатор.
    Каждый уникальный символ получает свой индекс.
    """
    
    def __init__(self, text: str = None):
        self.char_to_idx = {}
        self.idx_to_char = {}
        self.vocab_size = 0
        
        if text:
            self.build_vocab(text)
    
    def build_vocab(self, text: str):
        """Построить словарь из текста"""
        chars = sorted(set(text))
        self.char_to_idx = {ch: i for i, ch in enumerate(chars)}
        self.idx_to_char = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)
        print(f"Словарь построен: {self.vocab_size} символов")
    
    def encode(self, text: str) -> List[int]:
        """Преобразовать текст в список индексов"""
        return [self.char_to_idx.get(ch, 0) for ch in text]
    
    def decode(self, indices: List[int]) -> str:
        """Преобразовать список индексов в текст"""
        return ''.join(self.idx_to_char.get(i, '') for i in indices)
    
    def save(self, path: str):
        """Сохранить токенизатор в файл"""
        data = {
            'char_to_idx': self.char_to_idx,
            'idx_to_char': {str(k): v for k, v in self.idx_to_char.items()},
            'vocab_size': self.vocab_size
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"Токенизатор сохранён: {path}")
    
    def load(self, path: str):
        """Загрузить токенизатор из файла"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.char_to_idx = data['char_to_idx']
        self.idx_to_char = {int(k): v for k, v in data['idx_to_char'].items()}
        self.vocab_size = data['vocab_size']
        print(f"Токенизатор загружен: {self.vocab_size} символов")
        return self


if __name__ == "__main__":
    # Тест токенизатора
    text = "Привет, мир! Hello, world!"
    tokenizer = Tokenizer(text)
    
    encoded = tokenizer.encode("Привет")
    print(f"Encoded 'Привет': {encoded}")
    
    decoded = tokenizer.decode(encoded)
    print(f"Decoded back: {decoded}")
