#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
multi_provider.py - Клиент для работы с несколькими провайдерами AI
Поддерживает OpenRouter, Yandex Cloud, VseGPT, GenAPI
"""

import os
import asyncio
import aiohttp
import time
from datetime import datetime
from typing import Dict, Any, Optional, List
from dotenv import load_dotenv
import openai
from tenacity import retry, stop_after_attempt, wait_exponential

# Загружаем переменные окружения
load_dotenv()

class MultiProviderClient:
    """
    Клиент для работы с несколькими провайдерами AI.
    Поддерживает стратегии: fallback, parallel, smart, adaptive
    """
    
    def __init__(self, strategy: str = None):
        """
        Инициализация мульти-провайдерного клиента
        
        Параметры:
            strategy: стратегия работы (fallback, parallel, smart, adaptive)
                     если None - берется из .env
        """
        
        # Загружаем стратегию из .env или используем переданную
        self.strategy = strategy or os.getenv('PROVIDER_STRATEGY', 'adaptive')
        
        # Инициализируем провайдеров
        self.providers = self._init_providers()
        
        # Сортируем по приоритету для fallback стратегии
        self.sorted_providers = sorted(
            [p for p in self.providers.values() if p['enabled']],
            key=lambda x: x['priority']
        )
        
        # Для round-robin
        self.current_provider_index = 0
        
        # Статистика для adaptive стратегии
        self.stats = {
            name: {
                'success': 0,
                'fail': 0,
                'avg_time': 0,
                'last_check': None,
                'total_time': 0
            } for name in self.providers.keys()
        }
        
        # Текущий провайдер для adaptive стратегии
        if self.sorted_providers:
            self.current_provider = self.sorted_providers[0]['name']
        else:
            self.current_provider = None
            
        print(f"🤖 MultiProvider инициализирован со стратегией: {self.strategy}")
        print(f"   Доступные провайдеры: {[p['name'] for p in self.sorted_providers]}")
    
    def _init_providers(self) -> Dict[str, Dict]:
        """Инициализирует конфигурацию провайдеров из .env"""
        
        providers = {}
        
        # OpenRouter
        if os.getenv('OPENROUTER_ENABLED', 'true').lower() == 'true':
            providers['openrouter'] = {
                'name': 'openrouter',
                'type': 'openai_compatible',
                'base_url': os.getenv('OPENROUTER_BASE_URL'),
                'api_key': os.getenv('OPENROUTER_API_KEY'),
                'model': os.getenv('OPENROUTER_MODEL', 'qwen/qwen-3-coder:free'),
                'timeout': int(os.getenv('OPENROUTER_TIMEOUT', 10)),
                'priority': int(os.getenv('OPENROUTER_PRIORITY', 1)),
                'enabled': True,
                'headers': {
                    'Authorization': f"Bearer {os.getenv('OPENROUTER_API_KEY')}",
                    'Content-Type': 'application/json'
                }
            }
        
        # Yandex Cloud
        if os.getenv('YANDEX_ENABLED', 'true').lower() == 'true':
            providers['yandex'] = {
                'name': 'yandex',
                'type': 'yandex',
                'base_url': os.getenv('YANDEX_BASE_URL', 'https://llm.api.cloud.yandex.net'),
                'api_key': os.getenv('YANDEX_API_KEY'),
                'folder_id': os.getenv('YANDEX_FOLDER_ID'),
                'model': os.getenv('YANDEX_MODEL', 'yandexgpt'),
                'timeout': int(os.getenv('YANDEX_TIMEOUT', 15)),
                'priority': int(os.getenv('YANDEX_PRIORITY', 2)),
                'enabled': True,
                'headers': {
                    'Authorization': f"Api-Key {os.getenv('YANDEX_API_KEY')}",
                    'Content-Type': 'application/json'
                }
            }
        
        # VseGPT
        if os.getenv('VSEGPT_ENABLED', 'false').lower() == 'true':
            providers['vsegpt'] = {
                'name': 'vsegpt',
                'type': 'openai_compatible',
                'base_url': os.getenv('VSEGPT_BASE_URL'),
                'api_key': os.getenv('VSEGPT_API_KEY'),
                'model': os.getenv('VSEGPT_MODEL', 'openai/gpt-4o'),
                'timeout': int(os.getenv('VSEGPT_TIMEOUT', 10)),
                'priority': int(os.getenv('VSEGPT_PRIORITY', 3)),
                'enabled': True,
                'headers': {
                    'Authorization': f"Bearer {os.getenv('VSEGPT_API_KEY')}",
                    'Content-Type': 'application/json'
                }
            }
        
        # GenAPI
        if os.getenv('GENAPI_ENABLED', 'false').lower() == 'true':
            providers['genapi'] = {
                'name': 'genapi',
                'type': 'openai_compatible',
                'base_url': os.getenv('GENAPI_BASE_URL'),
                'api_key': os.getenv('GENAPI_API_KEY'),
                'model': os.getenv('GENAPI_MODEL', 'gpt-4'),
                'timeout': int(os.getenv('GENAPI_TIMEOUT', 10)),
                'priority': int(os.getenv('GENAPI_PRIORITY', 4)),
                'enabled': True,
                'headers': {
                    'Authorization': f"Bearer {os.getenv('GENAPI_API_KEY')}",
                    'Content-Type': 'application/json'
                }
            }
        
        return providers
    
    async def _query_openai_compatible(self, provider: Dict, prompt: str, context: str = None) -> str:
        """
        Запрос к OpenAI-совместимому провайдеру (асинхронно через aiohttp)
        """
        url = f"{provider['base_url']}/chat/completions"
        
        messages = []
        if context:
            messages.append({"role": "system", "content": f"Контекст из истории проекта:\n{context}"})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": provider['model'],
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": 1000
        }

        headers = {
            "Authorization": f"Bearer {provider['api_key']}",
            "Content-Type": "application/json"
        }

        async with aiohttp.ClientSession() as session:
            async with session.post(
                url, 
                headers=headers, 
                json=payload, 
                timeout=aiohttp.ClientTimeout(total=provider['timeout'])
            ) as resp:
                if resp.status == 200:
                    result = await resp.json()
                    return result['choices'][0]['message']['content']
                else:
                    error_text = await resp.text()
                    raise Exception(f"API Error {resp.status}: {error_text}")
    
    async def _query_yandex(self, provider: Dict, prompt: str, context: str = None) -> str:
        """
        Запрос к Yandex Cloud API
        """
        url = f"{provider['base_url']}/foundationModels/v1/completion"
        
        # Формируем промпт с контекстом
        full_prompt = prompt
        if context:
            full_prompt = f"Контекст из истории проекта:\n{context}\n\nВопрос: {prompt}"
        
        payload = {
            'modelUri': f"gpt://{provider['folder_id']}/{provider['model']}",
            'completionOptions': {
                'temperature': 0.7,
                'maxTokens': 1000
            },
            'messages': [
                {
                    'role': 'user',
                    'text': full_prompt
                }
            ]
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(
                url,
                headers=provider['headers'],
                json=payload,
                timeout=provider['timeout']
            ) as resp:
                if resp.status == 200:
                    result = await resp.json()
                    # Парсим ответ Yandex
                    if 'result' in result and 'alternatives' in result['result']:
                        return result['result']['alternatives'][0]['message']['text']
                    else:
                        raise Exception(f"Неожиданный формат ответа Yandex: {result}")
                else:
                    error_text = await resp.text()
                    raise Exception(f"Yandex API error {resp.status}: {error_text}")
    
    async def query_provider(self, provider_name: str, prompt: str, context: str = None) -> str:
        """
        Отправляет запрос конкретному провайдеру
        """
        provider = self.providers.get(provider_name)
        if not provider or not provider['enabled']:
            raise Exception(f"Провайдер {provider_name} не доступен")
        
        start_time = time.time()
        
        try:
            if provider['type'] == 'openai_compatible':
                response = await self._query_openai_compatible(provider, prompt, context)
            elif provider['type'] == 'yandex':
                response = await self._query_yandex(provider, prompt, context)
            else:
                raise Exception(f"Неизвестный тип провайдера: {provider['type']}")
            
            # Обновляем статистику
            elapsed = time.time() - start_time
            self._update_stats(provider_name, True, elapsed)
            
            return response
            
        except Exception as e:
            self._update_stats(provider_name, False)
            raise e
    
    def _update_stats(self, provider: str, success: bool, response_time: float = None):
        """Обновляет статистику по провайдеру"""
        
        if provider not in self.stats:
            return
        
        if success and response_time:
            self.stats[provider]['success'] += 1
            self.stats[provider]['total_time'] += response_time
            self.stats[provider]['avg_time'] = (
                self.stats[provider]['total_time'] / self.stats[provider]['success']
            )
        else:
            self.stats[provider]['fail'] += 1
        
        self.stats[provider]['last_check'] = datetime.now()
    
    async def generate_fallback(self, prompt: str, context: str = None, max_retries: int = 3) -> str:
        """
        Стратегия 1: Fallback - пробует провайдеров по очереди
        """
        last_error = None
        
        for attempt in range(max_retries):
            # Берем следующего провайдера по кругу
            provider = self.sorted_providers[self.current_provider_index]
            self.current_provider_index = (self.current_provider_index + 1) % len(self.sorted_providers)
            
            print(f"🔄 Попытка {attempt+1}: пробуем {provider['name']}...")
            
            try:
                response = await self.query_provider(provider['name'], prompt, context)
                print(f"✅ Успех от {provider['name']}")
                return response
                
            except Exception as e:
                print(f"❌ {provider['name']} не ответил: {e}")
                last_error = e
                continue
        
        # Если все попытки исчерпаны
        raise Exception(f"Все провайдеры недоступны после {max_retries} попыток. Последняя ошибка: {last_error}")
    
    async def generate_parallel(self, prompt: str, context: str = None) -> Dict:
        """
        Стратегия 2: Parallel - опрашивает всех провайдеров параллельно,
        возвращает первый успешный ответ
        """
        
        async def query_with_timeout(provider):
            try:
                start = time.time()
                response = await self.query_provider(provider['name'], prompt, context)
                elapsed = time.time() - start
                
                return {
                    'provider': provider['name'],
                    'response': response,
                    'time': elapsed,
                    'success': True
                }
            except Exception as e:
                return {
                    'provider': provider['name'],
                    'error': str(e),
                    'success': False
                }
        
        # Запускаем все запросы параллельно
        tasks = [query_with_timeout(p) for p in self.sorted_providers]
        results = await asyncio.gather(*tasks)
        
        # Сортируем успешные по времени
        successful = [r for r in results if r['success']]
        successful.sort(key=lambda x: x['time'])
        
        if successful:
            print(f"🏆 Самый быстрый: {successful[0]['provider']} за {successful[0]['time']:.2f}с")
            return successful[0]
        else:
            errors = [r['error'] for r in results if not r['success']]
            raise Exception(f"Все провайдеры упали: {errors}")
    
    def _select_smart_provider(self, query: str) -> str:
        """
        Стратегия 3: Smart - выбирает провайдера на основе эвристик
        """
        scores = {}
        
        for provider in self.sorted_providers:
            score = 0
            name = provider['name']
            
            # Учитываем историю успешности
            if name in self.stats:
                total = self.stats[name]['success'] + self.stats[name]['fail']
                if total > 0:
                    success_rate = self.stats[name]['success'] / total
                    score += success_rate * 50  # 50% веса
            
            # Учитываем скорость
            if name in self.stats and self.stats[name]['avg_time'] > 0:
                speed_score = 10 / self.stats[name]['avg_time']  # чем быстрее, тем лучше
                score += min(speed_score, 30)  # максимум 30% веса
            
            # Учитываем приоритет из конфига
            score += (10 - provider['priority']) * 2  # 20% веса
            
            # Специализация для кода
            if 'code' in query.lower() or 'функция' in query.lower():
                if name == 'openrouter' and 'coder' in provider['model']:
                    score += 20
            
            scores[name] = score
        
        best = max(scores, key=scores.get)
        print(f"🎯 Smart выбор: {best} (score: {scores[best]:.1f})")
        
        return best
    
    async def generate_smart(self, prompt: str, context: str = None) -> str:
        """
        Стратегия 3: Smart - выбирает провайдера на основе эвристик
        """
        provider_name = self._select_smart_provider(prompt)
        return await self.query_provider(provider_name, prompt, context)
    
    def _rebalance_adaptive(self):
        """
        Стратегия 4: Adaptive - пересчитывает рейтинг и переключает провайдера
        """
        scores = {}
        
        for provider in self.sorted_providers:
            name = provider['name']
            stat = self.stats.get(name, {'success': 0, 'fail': 0, 'avg_time': 0})
            
            total = stat['success'] + stat['fail']
            if total > 0:
                success_rate = stat['success'] / total
                speed_score = 1.0 / (stat['avg_time'] + 0.1) if stat['avg_time'] > 0 else 1.0
                
                # Учитываем свежесть данных
                if stat['last_check']:
                    seconds_since = (datetime.now() - stat['last_check']).seconds
                    recency = 1.0 if seconds_since < 300 else 0.5
                else:
                    recency = 0.5
                
                scores[name] = success_rate * 0.5 + speed_score * 0.3 + recency * 0.2
        
        if scores:
            best = max(scores, key=scores.get)
            if best != self.current_provider:
                current_score = scores.get(self.current_provider, 0)
                best_score = scores[best]
                
                # Переключаем только если разница значительная
                if best_score > current_score * 1.2:
                    print(f"🔄 Adaptive: переключаемся с {self.current_provider} на {best} "
                          f"(было {current_score:.2f}, стало {best_score:.2f})")
                    self.current_provider = best
    
    async def generate_adaptive(self, prompt: str, context: str = None) -> str:
        """
        Стратегия 4: Adaptive - использует текущего провайдера,
        но переключается при ошибках
        """
        max_retries = int(os.getenv('MAX_RETRIES', 3))
        
        for attempt in range(max_retries):
            try:
                # Пробуем текущего провайдера
                print(f"🔄 Adaptive: пробуем {self.current_provider} (попытка {attempt+1})")
                response = await self.query_provider(self.current_provider, prompt, context)
                
                # После успеха пересчитываем рейтинг
                self._rebalance_adaptive()
                
                return response
                
            except Exception as e:
                print(f"❌ {self.current_provider} ошибка: {e}")
                
                # Обновляем статистику
                self._update_stats(self.current_provider, False)
                
                # Пересчитываем рейтинг и выбираем нового провайдера
                self._rebalance_adaptive()
                
                # Если все провайдеры перепробовали, пробуем fallback
                if attempt == max_retries - 1:
                    return await self.generate_fallback(prompt, context)
    
    async def generate(self, prompt: str, context: str = None) -> str:
        """
        Основной метод генерации, использует выбранную стратегию
        """
        print(f"\n🤖 Используем стратегию: {self.strategy}")
        
        if self.strategy == 'fallback':
            return await self.generate_fallback(prompt, context)
        elif self.strategy == 'parallel':
            result = await self.generate_parallel(prompt, context)
            return result['response']
        elif self.strategy == 'smart':
            return await self.generate_smart(prompt, context)
        elif self.strategy == 'adaptive':
            return await self.generate_adaptive(prompt, context)
        else:
            print(f"⚠️ Неизвестная стратегия {self.strategy}, используем fallback")
            return await self.generate_fallback(prompt, context)


# Для тестирования
if __name__ == "__main__":
    import asyncio
    
    async def test():
        client = MultiProviderClient(strategy='adaptive')
        
        # Тестовый запрос
        response = await client.generate(
            "Что такое FastAPI и для чего он используется?",
            context="Ранее мы обсуждали веб-фреймворки на Python"
        )
        
        print(f"\nОтвет: {response[:200]}...")
    
    asyncio.run(test())