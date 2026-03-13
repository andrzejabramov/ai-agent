#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
check_db.py - Проверяет содержимое базы знаний
"""

import chromadb
from pathlib import Path

DB_DIR = Path(__file__).parent / "chroma_db"

print(f"🔍 Проверяем базу данных в: {DB_DIR}")

# Подключаемся
client = chromadb.PersistentClient(path=str(DB_DIR))

# Посмотрим все коллекции
collections = client.list_collections()
print(f"📚 Найденные коллекции: {[col.name for col in collections]}")

if "architecture_chats" in [col.name for col in collections]:
    collection = client.get_collection("architecture_chats")
    
    # Получаем всю информацию
    count = collection.count()
    print(f"📊 Всего записей в базе: {count}")
    
    if count > 0:
        # Покажем первые 3 записи
        results = collection.get(limit=3)
        
        print("\n📝 Первые записи в базе:")
        for i, (doc, meta) in enumerate(zip(results['documents'], results['metadatas'])):
            print(f"\n--- Запись {i+1} ---")
            print(f"Метаданные: {meta}")
            print(f"Текст (первые 200 символов): {doc[:200]}...")
    else:
        print("❌ База пуста!")
else:
    print("❌ Коллекция 'architecture_chats' не найдена!")
