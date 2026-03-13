#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
agent_server.py - ACP-совместимый сервер AI-агента с мульти-провайдерной поддержкой
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import uvicorn
import os
import uuid
from dotenv import load_dotenv

# Импортируем наши модули
from rag_client import KnowledgeBase
from multi_provider import MultiProviderClient  # Новый мульти-провайдер

# Загружаем переменные окружения
load_dotenv()

# ============================================================
# МОДЕЛИ ДАННЫХ (соответствуют протоколу ACP)
# ============================================================

class InitializeRequest(BaseModel):
    """Запрос на инициализацию агента"""
    protocol_version: str
    client_info: Dict[str, Any]

class InitializeResponse(BaseModel):
    """Ответ с информацией об агенте"""
    protocol_version: str
    agent_info: Dict[str, Any]
    capabilities: Dict[str, Any]

class SessionRequest(BaseModel):
    """Запрос на создание сессии"""
    working_directory: str
    environment: Optional[Dict[str, Any]] = {}

class PromptRequest(BaseModel):
    """Запрос с сообщением пользователя"""
    session_id: str
    messages: List[Dict[str, str]]

class PromptResponse(BaseModel):
    """Ответ агента"""
    session_id: str
    messages: List[Dict[str, str]]
    stop_reason: str

# ============================================================
# СОЗДАНИЕ ПРИЛОЖЕНИЯ
# ============================================================

app = FastAPI(title="Architecture Agent with Multi-Provider")

# Хранилище сессий (в памяти, для простоты)
sessions = {}

# Глобальные переменные для компонентов
knowledge_base = None
multi_provider = None

@app.on_event("startup")
async def startup_event():
    """Выполняется при запуске сервера"""
    print("\n" + "="*50)
    print("🤖 ЗАПУСК AI-АГЕНТА С МУЛЬТИ-ПРОВАЙДЕРОМ")
    print("="*50)
    
    # Подключаемся к базе знаний
    global knowledge_base
    knowledge_base = KnowledgeBase()
    
    # Инициализируем мульти-провайдер
    global multi_provider
    strategy = os.getenv('PROVIDER_STRATEGY', 'adaptive')
    multi_provider = MultiProviderClient(strategy=strategy)
    
    print("\n✅ Агент готов к работе!")
    print("="*50 + "\n")

# ============================================================
# ACP-ЭНДПОИНТЫ
# ============================================================

@app.post("/acp/initialize")
async def initialize(req: InitializeRequest):
    """
    Эндпоинт 1: Инициализация агента
    VS Code вызывает этот метод при первом подключении
    """
    print(f"\n🔌 Получен запрос на инициализацию")
    print(f"   Протокол: {req.protocol_version}")
    print(f"   Клиент: {req.client_info}")
    
    return InitializeResponse(
        protocol_version="0.1.0",
        agent_info={
            "name": "architecture-assistant",
            "version": "2.0.0",  # Новая версия с мульти-провайдером
            "description": "Помощник по архитектуре проекта с мульти-провайдерной поддержкой",
            "author": "Your Team",
            "providers": [p['name'] for p in multi_provider.sorted_providers],
            "strategy": multi_provider.strategy
        },
        capabilities={
            "streaming": False,
            "tools": ["rag_search", "multi_provider"],
            "context_length": 10000
        }
    )

@app.post("/acp/session")
async def create_session(req: SessionRequest):
    """
    Эндпоинт 2: Создание новой сессии
    """
    session_id = str(uuid.uuid4())
    
    sessions[session_id] = {
        "working_directory": req.working_directory,
        "environment": req.environment,
        "history": [],
        "created_at": str(uuid.uuid4())
    }
    
    print(f"\n🆕 Создана новая сессия: {session_id}")
    print(f"   Рабочая папка: {req.working_directory}")
    
    return {"session_id": session_id}

@app.post("/acp/prompt")
async def handle_prompt(req: PromptRequest):
    """
    Эндпоинт 3: Обработка сообщения пользователя
    Использует мульти-провайдер для генерации ответа
    """
    print(f"\n💬 Получен запрос от пользователя")
    print(f"   Сессия: {req.session_id}")
    
    # Проверяем, существует ли сессия
    session = sessions.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Сессия не найдена")
    
    # Получаем последнее сообщение пользователя
    last_message = req.messages[-1]["content"] if req.messages else ""
    print(f"   Сообщение: {last_message[:100]}...")
    
    # ШАГ 1: Ищем в базе знаний похожие фрагменты
    print(f"   🔍 Поиск в базе знаний...")
    relevant_chunks = knowledge_base.search(last_message, n_results=3)
    print(f"      Найдено фрагментов: {len(relevant_chunks)}")
    
    # Формируем контекст из найденных фрагментов
    context_text = ""
    if relevant_chunks:
        context_text = "Вот релевантные фрагменты из истории проекта:\n\n"
        for i, chunk in enumerate(relevant_chunks):
            context_text += f"--- Фрагмент {i+1} ---\n"
            context_text += chunk['text']
            context_text += "\n"
    
    # ШАГ 2: Генерируем ответ через мульти-провайдер
    print(f"   🤔 Генерация ответа через мульти-провайдер (стратегия: {multi_provider.strategy})...")
    
    try:
        response_text = await multi_provider.generate(
            prompt=last_message,
            context=context_text
        )
        print(f"      ✅ Ответ получен, длина: {len(response_text)} символов")
        
        # Сохраняем в историю
        session["history"].append({
            "user": last_message,
            "assistant": response_text,
            "timestamp": str(uuid.uuid4()),
            "provider": getattr(multi_provider, 'current_provider', 'unknown')
        })
        
        # Формируем ответ для VS Code
        return PromptResponse(
            session_id=req.session_id,
            messages=[
                {"role": "assistant", "content": response_text}
            ],
            stop_reason="end_turn"
        )
        
    except Exception as e:
        error_msg = f"❌ Ошибка при генерации ответа: {e}"
        print(error_msg)
        
        # Возвращаем дружелюбное сообщение об ошибке
        return PromptResponse(
            session_id=req.session_id,
            messages=[
                {"role": "assistant", "content": f"Извините, возникла техническая ошибка. Пожалуйста, попробуйте позже.\n\nДетали: {str(e)}"}
            ],
            stop_reason="error"
        )

@app.get("/acp/status")
async def get_status():
    """
    Эндпоинт для проверки статуса и статистики
    """
    kb_stats = knowledge_base.get_stats() if knowledge_base else {"error": "not initialized"}
    
    provider_stats = {}
    if multi_provider:
        provider_stats = {
            'current_provider': multi_provider.current_provider,
            'strategy': multi_provider.strategy,
            'available_providers': [p['name'] for p in multi_provider.sorted_providers],
            'stats': multi_provider.stats
        }
    
    return {
        "status": "running",
        "knowledge_base": kb_stats,
        "providers": provider_stats,
        "active_sessions": len(sessions)
    }

# ============================================================
# ЗАПУСК СЕРВЕРА
# ============================================================

if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", 8001))
    
    print(f"🚀 Запуск сервера на {host}:{port}")
    uvicorn.run(app, host=host, port=port)