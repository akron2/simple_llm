"""
Конфигурация модели LLM
"""

class Config:
    # === Архитектура ===
    block_size = 512      # Размер контекста (символов)
    n_embd = 256          # Размерность эмбеддингов  
    n_head = 8            # Количество голов внимания
    n_layer = 8           # Количество слоёв трансформера
    dropout = 0.1         # Dropout для регуляризации
    
    # === Обучение ===
    learning_rate = 3e-4  # Скорость обучения
    epochs = 100          # Количество эпох
    batch_size = 32       # Размер батча
    
    # === Пути ===
    data_dir = "data"
    model_path = "model.pt"
    tokenizer_path = "tokenizer.json"
    
    # === Устройство ===
    device = "cuda"
