#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
rag_client.py - Клиент для поиска в базе знаний (ChromaDB)
"""

import chromadb
from pathlib import Path
from typing import List, Dict, Any, Optional
import os

class KnowledgeBase:
    """Класс для работы с базой знаний на основе ChromaDB"""
    
    def __init__(self, db_path: str = None):
        """
        Инициализация подключения к базе знаний
        
        Параметры:
            db_path: путь к папке с базой данных ChromaDB
                    если None - ищет в стандартном месте
        """
        
        # Определяем путь к базе данных
        if db_path is None:
            # Поднимаемся на уровень выше в knowledge_base/chroma_db
            current_dir = Path(__file__).parent.absolute()
            self.db_path = current_dir.parent / "knowledge_base" / "chroma_db"
        else:
            self.db_path = Path(db_path)
        
        print(f"📚 Подключаемся к базе знаний: {self.db_path}")
        
        # Проверяем, существует ли папка с базой
        if not self.db_path.exists():
            print(f"⚠️  Папка с базой не найдена: {self.db_path}")
            print(f"   Сначала запустите extractor.py в папке knowledge_base/")
            self.collection = None
            return
        
        try:
            # Подключаемся к ChromaDB
            self.client = chromadb.PersistentClient(path=str(self.db_path))
            
            # Получаем список всех коллекций
            collections = self.client.list_collections()
            print(f"   Найденные коллекции: {[col.name for col in collections]}")
            
            # Пытаемся получить коллекцию с чатами
            try:
                self.collection = self.client.get_collection("architecture_chats")
                count = self.collection.count()
                print(f"✅ Подключено к коллекции 'architecture_chats'. Записей в базе: {count}")
                
                # Покажем пример первых записей для отладки
                if count > 0:
                    sample = self.collection.get(limit=1)
                    print(f"   Пример записи: {sample['documents'][0][:100]}...")
                
            except ValueError:
                print(f"❌ Коллекция 'architecture_chats' не найдена в базе")
                print(f"   Доступные коллекции: {[col.name for col in collections]}")
                self.collection = None
                
        except Exception as e:
            print(f"❌ Ошибка при подключении к ChromaDB: {e}")
            self.collection = None
    
    def search(self, query: str, n_results: int = 3) -> List[Dict[str, Any]]:
        """
        Ищет похожие фрагменты в базе знаний
        
        Параметры:
            query: текст запроса
            n_results: сколько результатов вернуть (по умолчанию 3)
        
        Возвращает:
            Список словарей с найденными фрагментами, каждый содержит:
            - text: текст фрагмента
            - metadata: метаданные (источник, дата и т.д.)
            - relevance_score: оценка релевантности (0-1)
            - rank: место в рейтинге
        """
        if not self.collection:
            print("⚠️  База знаний не подключена, поиск невозможен")
            return []
        
        try:
            print(f"   🔍 Поиск: '{query[:50]}...'")
            
            # Выполняем поиск
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results
            )
            
            # Преобразуем результат в удобный формат
            documents = []
            
            # Проверяем, есть ли результаты
            if not results['documents'] or not results['documents'][0]:
                print("   ⚠️ Ничего не найдено")
                return []
            
            # Обрабатываем каждый найденный документ
            for i, (doc, metadata, distance) in enumerate(zip(
                results['documents'][0],
                results['metadatas'][0],
                results['distances'][0] if results['distances'] else [0] * len(results['documents'][0])
            )):
                # ChromaDB возвращает distance (расстояние), чем меньше - тем лучше
                # Преобразуем в relevance score (0-1, чем больше - тем лучше)
                relevance = 1.0 / (1.0 + distance) if distance else 0.5
                
                documents.append({
                    'text': doc,
                    'metadata': metadata or {},
                    'relevance_score': round(relevance, 3),
                    'rank': i + 1,
                    'distance': round(distance, 3) if distance else None
                })
                
                print(f"      Найден фрагмент {i+1} (релевантность: {relevance:.3f})")
            
            return documents
            
        except Exception as e:
            print(f"❌ Ошибка при поиске в базе знаний: {e}")
            return []
    
    def search_by_topic(self, topic: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """
        Ищет фрагменты по конкретной теме (используя метаданные)
        
        Параметры:
            topic: тема для поиска
            n_results: сколько результатов вернуть
        """
        if not self.collection:
            return []
        
        try:
            # Ищем с фильтром по метаданным
            results = self.collection.query(
                query_texts=[topic],
                n_results=n_results,
                where={"topic": topic} if topic else None
            )
            
            documents = []
            if results['documents'] and results['documents'][0]:
                for i, (doc, metadata) in enumerate(zip(
                    results['documents'][0],
                    results['metadatas'][0]
                )):
                    documents.append({
                        'text': doc,
                        'metadata': metadata,
                        'rank': i + 1
                    })
            
            return documents
            
        except Exception as e:
            print(f"❌ Ошибка при поиске по теме: {e}")
            return []
    
    def get_stats(self) -> Dict[str, Any]:
        """Возвращает статистику базы знаний"""
        if not self.collection:
            return {
                "connected": False,
                "error": "База знаний не подключена"
            }
        
        try:
            count = self.collection.count()
            
            # Получаем несколько записей для анализа метаданных
            sample = self.collection.get(limit=5)
            
            # Собираем уникальные темы из метаданных
            topics = set()
            sources = set()
            for metadata in sample['metadatas']:
                if metadata:
                    if 'topic' in metadata:
                        topics.add(metadata['topic'])
                    if 'source_file' in metadata:
                        sources.add(metadata['source_file'])
            
            return {
                "connected": True,
                "total_records": count,
                "sample_topics": list(topics)[:5],
                "sources": list(sources),
                "path": str(self.db_path)
            }
            
        except Exception as e:
            return {
                "connected": False,
                "error": str(e)
            }
    
    def add_document(self, text: str, metadata: Dict[str, Any] = None):
        """
        Добавляет новый документ в базу знаний (на будущее)
        """
        if not self.collection:
            print("❌ База не подключена")
            return False
        
        try:
            import uuid
            doc_id = str(uuid.uuid4())
            
            self.collection.add(
                ids=[doc_id],
                documents=[text],
                metadatas=[metadata or {}]
            )
            
            print(f"✅ Документ добавлен с ID: {doc_id}")
            return True
            
        except Exception as e:
            print(f"❌ Ошибка при добавлении документа: {e}")
            return False


# Тестирование при прямом запуске
if __name__ == "__main__":
    print("🔍 Тестирование клиента базы знаний...")
    print("=" * 50)
    
    # Создаем экземпляр
    kb = KnowledgeBase()
    
    if kb.collection:
        # Получаем статистику
        stats = kb.get_stats()
        print(f"\n📊 Статистика базы:")
        print(f"   Всего записей: {stats['total_records']}")
        print(f"   Источники: {stats.get('sources', [])}")
        
        # Тестовый поиск
        if stats['total_records'] > 0:
            print(f"\n🔍 Тестовый поиск по слову 'авторизация':")
            results = kb.search("авторизация", n_results=2)
            
            for i, r in enumerate(results):
                print(f"\n--- Результат {i+1} (релевантность: {r['relevance_score']}) ---")
                print(f"Текст: {r['text'][:200]}...")
                print(f"Метаданные: {r['metadata']}")
    else:
        print("\n❌ Не удалось подключиться к базе знаний")
        print("\n💡 Решение:")
        print("1. Перейдите в папку knowledge_base:")
        print("   cd ~/ai_agent_project/knowledge_base")
        print("2. Запустите extractor.py:")
        print("   python extractor.py")
        print("3. Затем вернитесь и запустите этот тест снова")
    
    print("\n" + "=" * 50)