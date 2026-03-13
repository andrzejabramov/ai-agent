#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
extractor.py - Преобразует чаты в векторы и сохраняет в ChromaDB
"""

import json
import os
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions
import sys

# ============================================================
# ЧАСТЬ 1: НАСТРОЙКИ
# ============================================================

# Пути к папкам
BASE_DIR = Path(__file__).parent.absolute()
DATA_DIR = BASE_DIR / "data"
DB_DIR = BASE_DIR / "chroma_db"

# Создаем папки, если их нет
DATA_DIR.mkdir(exist_ok=True)
DB_DIR.mkdir(exist_ok=True)

print(f"📁 База знаний будет сохранена в: {DB_DIR}")
print(f"📁 Данные для обработки ищем в: {DATA_DIR}")

# ============================================================
# ЧАСТЬ 2: ПОДКЛЮЧЕНИЕ К БАЗЕ ДАННЫХ
# ============================================================

def init_database():
    """Инициализирует подключение к ChromaDB"""
    
    # Создаем клиент ChromaDB (локальная БД)
    client = chromadb.PersistentClient(path=str(DB_DIR))
    
    # Создаем функцию для превращения текста в векторы
    # Используем встроенную модель от Chroma (работает без интернета)
    embedding_func = embedding_functions.DefaultEmbeddingFunction()
    
    # Создаем или получаем коллекцию для наших чатов
    collection = client.get_or_create_collection(
        name="architecture_chats",
        embedding_function=embedding_func,
        metadata={"description": "Наши чаты об архитектуре проекта"}
    )
    
    print(f"✅ Подключились к базе данных. Коллекция: 'architecture_chats'")
    print(f"   Текущее количество записей: {collection.count()}")
    
    return collection

# ============================================================
# ЧАСТЬ 3: ЧТЕНИЕ И РАЗБОР ЧАТОВ
# ============================================================

def load_chat_file(file_path):
    """Загружает один файл с чатом и возвращает список сообщений"""
    
    print(f"📖 Читаем файл: {file_path}")
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            messages = json.load(f)
        
        print(f"   Найдено сообщений: {len(messages)}")
        return messages
    
    except json.JSONDecodeError as e:
        print(f"❌ Ошибка в JSON файле {file_path}: {e}")
        return []
    except Exception as e:
        print(f"❌ Ошибка при чтении {file_path}: {e}")
        return []

def split_into_chunks(messages, chunk_size=5):
    """
    Разбивает сообщения на небольшие группы (чанки)
    chunk_size = сколько сообщений объединять в один документ
    """
    chunks = []
    
    for i in range(0, len(messages), chunk_size):
        chunk_messages = messages[i:i + chunk_size]
        
        # Собираем текст из группы сообщений
        chunk_text = ""
        for msg in chunk_messages:
            role = msg.get('role', 'unknown')
            content = msg.get('content', '')
            timestamp = msg.get('timestamp', '')
            
            chunk_text += f"[{role} в {timestamp}]: {content}\n\n"
        
        # Метаданные для этого чанка (чтобы потом легче искать)
        metadata = {
            "start_index": i,
            "end_index": min(i + chunk_size, len(messages)),
            "message_count": len(chunk_messages),
            "first_timestamp": chunk_messages[0].get('timestamp', ''),
            "last_timestamp": chunk_messages[-1].get('timestamp', ''),
            "source_file": str(file_path.name) if 'file_path' in locals() else "unknown"
        }
        
        chunks.append({
            "text": chunk_text,
            "metadata": metadata
        })
    
    return chunks

# ============================================================
# ЧАСТЬ 4: СОХРАНЕНИЕ В БАЗУ ЗНАНИЙ
# ============================================================

def save_to_database(collection, chunks, source_file):
    """Сохраняет чанки в векторную базу данных"""
    
    if not chunks:
        print("⚠️  Нет данных для сохранения")
        return
    
    print(f"💾 Сохраняем {len(chunks)} чанков в базу...")
    
    # Подготавливаем данные для ChromaDB
    ids = []
    documents = []
    metadatas = []
    
    for i, chunk in enumerate(chunks):
        # Уникальный ID для каждого чанка
        chunk_id = f"{source_file.stem}_chunk_{i}_{chunk['metadata']['start_index']}"
        
        ids.append(chunk_id)
        documents.append(chunk["text"])
        metadatas.append(chunk["metadata"])
    
    # Сохраняем в базу
    try:
        collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas
        )
        print(f"✅ Успешно сохранено {len(chunks)} чанков")
    except Exception as e:
        print(f"❌ Ошибка при сохранении: {e}")

# ============================================================
# ЧАСТЬ 5: ГЛАВНАЯ ФУНКЦИЯ
# ============================================================

def main():
    """Главная функция программы"""
    
    print("\n" + "="*50)
    print("🚀 НАЧИНАЕМ ОБРАБОТКУ ЧАТОВ")
    print("="*50 + "\n")
    
    # 1. Подключаемся к базе
    collection = init_database()
    
    # 2. Ищем все JSON файлы в папке data
    json_files = list(DATA_DIR.glob("*.json"))
    
    if not json_files:
        print(f"❌ В папке {DATA_DIR} нет JSON файлов!")
        print("   Положите туда ваши экспортированные чаты.")
        return
    
    print(f"\n📂 Найдено файлов для обработки: {len(json_files)}")
    
    # 3. Обрабатываем каждый файл
    total_chunks = 0
    
    for file_path in json_files:
        print(f"\n--- Обработка файла: {file_path.name} ---")
        
        # Загружаем сообщения
        messages = load_chat_file(file_path)
        if not messages:
            continue
        
        # Разбиваем на чанки
        chunks = split_into_chunks(messages, chunk_size=3)  # по 3 сообщения в группе
        
        # Сохраняем в базу
        save_to_database(collection, chunks, file_path)
        
        total_chunks += len(chunks)
    
    # 4. Итоги
    print("\n" + "="*50)
    print(f"🎉 ОБРАБОТКА ЗАВЕРШЕНА!")
    print(f"   Всего обработано чанков: {total_chunks}")
    print(f"   Всего записей в базе: {collection.count()}")
    print("="*50 + "\n")

# ============================================================
# ЗАПУСК
# ============================================================

if __name__ == "__main__":
    main()