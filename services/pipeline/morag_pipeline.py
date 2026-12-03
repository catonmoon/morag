"""
title: Morag Agent RAG
description: Агентский RAG с function calling и Knowledge Map
version: 0.1.0
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from typing import Any, Coroutine, Dict, Generator, Iterator, List, TypeVar, Union

import httpx
from pydantic import BaseModel
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Filter
from markdown_it import MarkdownIt

# Импорт из installed morag-пакета (ставится через services/pipeline/Dockerfile).
# Файл специально назван morag_pipeline.py (не morag.py) чтобы избежать коллизии с
# пакетом в sys.modules — OWUI регистрирует файл по filename как имя модуля.
from morag.config import ADMIN_HEADER, Config, load_config, sparse_enabled
from morag.llm.client import GenerationParams, LLMClient
from morag.indexing.embedder import HttpEmbedder, HttpGteSparseEmbedder
from morag.retrieval import (
    FindSectionConfig,
    HybridSearcher,
    LLMReranker,
    find_section,
)
from morag.retrieval.tools import REGISTRY, build_tool_schema
from morag import shortid
from morag.access import (
    OPEN,
    AccessRefused,
    RequestContext,
    RightsOwner,
    access_conditions,
    describe_scope,
    parse_asker,
    scope_conditions,
    visible,
)
from morag.retrieval.prompt import build_system_prompt
from morag.retrieval.tools.core import CORE_EXECUTION_METHODOLOGY

logger = logging.getLogger(__name__)

_T = TypeVar('_T')

# Сколько находок помнить на чанк. Один и тот же фрагмент агент находит разными
# запросами; первые несколько говорят всё, остальное — вес в каждом citation-кадре.
_MAX_PROVENANCE = 4


# ── Config ↔ Valves merge helpers ─────────────────────────────────────────────
# Источник истины — config.yml (читается в __init__). OWUI Valves остаются как
# OVERRIDE: значение Valve != sentinel (пусто/0/None) → перебивает config.
# Sentinel-defaults в Valves позволяют свежим установкам сразу унаследовать config.

def _str_or(valve: str, cfg: str | None, default: str = '') -> str:
    if valve and valve.strip():
        return valve.strip()
    return cfg if cfg is not None else default


def _int_or(valve: int, cfg: int | None, default: int = 0) -> int:
    if valve:                                        # 0 = sentinel (use config)
        return valve
    return cfg if cfg is not None else default


def _float_or(valve: float, cfg: float | None, default: float = 0.0) -> float:
    if valve:                                        # 0.0 = sentinel
        return valve
    return cfg if cfg is not None else default


def _bool_or(valve: bool | None, cfg: bool | None, default: bool = True) -> bool:
    if valve is not None:                            # None = sentinel
        return valve
    return cfg if cfg is not None else default


def _try_load_config() -> Config | None:
    """Прочитать config.yml + overlay. None если не нашли/не валиден.

    Pipeline должен загружаться даже на свежей установке без config — тогда
    он работает в env-only mode. Все обязательные поля должны быть заданы
    через Valves либо env-vars.
    """
    cfg_path = os.getenv('MORAG_CONFIG_PATH', '/app/conf/config.yml')
    if not os.path.exists(cfg_path):
        logger.info('Config file not found at %s — env-only mode', cfg_path)
        return None
    try:
        return load_config(cfg_path)
    except Exception as exc:
        logger.warning('Failed to load config %s: %s — env-only mode', cfg_path, exc)
        return None


# Схемы тулов (core search/find_section/get_doc + lookup/catalog) живут в
# пакете morag.retrieval.tools — по модулю на тип (ToolSpec). Здесь только
# сборка инстансов из config.retrieval.tools (см. Pipeline.__init__).

# Системный промпт собирается из именованных секций в morag.retrieval.prompt
# (build_system_prompt / build_prompt_sections — единый источник для pipeline-сборки
# и console-превью с подсветкой настраиваемых частей). Дефолты роли/стиля — в
# morag.config; методика тулов и find_section-политики — в morag.retrieval.tools.core.


def _init_valves_from_env() -> dict:
    """Bootstrap-инициализация Valves из env. Существующие OWUI-инсталляции
    могли указывать значения через docker-compose env (легаси-режим). Эти env
    становятся initial-значениями Valves; OWUI потом override'ит из своей DB.

    Default '' / 0 / None — sentinel «брать из config».
    """
    def _e(name: str) -> str:
        return os.getenv(name, '').strip()

    def _ei(name: str) -> int:
        v = _e(name)
        return int(v) if v.isdigit() or (v.startswith('-') and v[1:].isdigit()) else 0

    def _ef(name: str) -> float:
        v = _e(name)
        try:
            return float(v) if v else 0.0
        except ValueError:
            return 0.0

    def _eb(name: str) -> bool | None:
        v = _e(name).lower()
        if v in ('true', '1', 'yes', 'on'):
            return True
        if v in ('false', '0', 'no', 'off'):
            return False
        return None

    return {
        'QDRANT_URL': _e('QDRANT_URL'),
        'QDRANT_COLLECTION': _e('QDRANT_COLLECTION'),
        'QDRANT_DOCS_COLLECTION': _e('QDRANT_DOCS_COLLECTION'),
        'QDRANT_KNOWLEDGE_MAP_COLLECTION': _e('QDRANT_KNOWLEDGE_MAP_COLLECTION'),
        'SPARSE_EMBED_URL': _e('SPARSE_EMBED_URL'),
        'DENSE_EMBED_URL': _e('DENSE_EMBED_URL'),
        'DENSE_EMBED_API_KEY': _e('DENSE_EMBED_API_KEY'),
        'DENSE_EMBEDDER_MODEL': _e('DENSE_EMBEDDER_MODEL'),
        'DENSE_DIM': _ei('DENSE_DIM'),
        'QUERY_TEMPLATE': _e('QUERY_TEMPLATE'),
        'LLM_URL': _e('LLM_URL'),
        'LLM_MODEL': _e('LLM_MODEL'),
        'LLM_API_KEY': _e('LLM_API_KEY'),
        'LLM_TEMPERATURE': _ef('LLM_TEMPERATURE'),
        'LLM_MAX_TOKENS': _ei('LLM_MAX_TOKENS'),
        'LLM_ANSWER_MAX_TOKENS': _ei('LLM_ANSWER_MAX_TOKENS'),
        'RERANK_LLM_URL': _e('RERANK_LLM_URL'),
        'RERANK_LLM_MODEL': _e('RERANK_LLM_MODEL'),
        'RERANK_LLM_API_KEY': _e('RERANK_LLM_API_KEY'),
        'RERANK_MAX_TOKENS': _ei('RERANK_MAX_TOKENS'),
        'SEARCH_LIMIT': _ei('SEARCH_LIMIT'),
        'UNIQUE_DOCS_CAP': _ei('UNIQUE_DOCS_CAP'),
        'SECTIONS_LIMIT': _ei('SECTIONS_LIMIT'),
        'FIND_SECTION_DOC_POOL': _ei('FIND_SECTION_DOC_POOL'),
        'FIND_SECTION_DESCENT_THRESHOLD': _ef('FIND_SECTION_DESCENT_THRESHOLD'),
        'FIND_SECTION_TOP_DOCS': _ei('FIND_SECTION_TOP_DOCS'),
        'FIND_SECTION_CHUNK_PEEK_LIMIT': _ei('FIND_SECTION_CHUNK_PEEK_LIMIT'),
        'FIND_SECTION_CHUNK_PEEK_DOCS': _ei('FIND_SECTION_CHUNK_PEEK_DOCS'),
        'MAX_ITERATIONS': _ei('MAX_ITERATIONS'),
        'ENABLE_THINKING': _eb('ENABLE_THINKING'),
        'RERANK_ENABLE_THINKING': _eb('RERANK_ENABLE_THINKING'),
        'ENABLE_DIVERSITY_NUDGE': _eb('ENABLE_DIVERSITY_NUDGE'),
        'HTTP_TIMEOUT': _ei('HTTP_TIMEOUT'),
        'ADMIN_INSTRUCTIONS': _e('ADMIN_INSTRUCTIONS'),
    }


def _resolve_section_overrides(v: 'Pipeline.Valves', prompts) -> dict:
    """Посекционные оверрайды промпта: config.prompts.section_overrides как база,
    Valve ADMIN_INSTRUCTIONS (если непустой) перебивает секцию admin.

    Valve отдаёт raw-текст инструкций — оборачиваем заголовком ADMIN_HEADER, чтобы
    получился полный текст секции admin. Пустой Valve → секция из config/дефолта.
    """
    ov = dict(getattr(prompts, 'section_overrides', {}) or {}) if prompts else {}
    valve_admin = (getattr(v, 'ADMIN_INSTRUCTIONS', '') or '').strip()
    if valve_admin:
        ov['admin'] = ADMIN_HEADER + valve_admin
    return ov


def _resolve_settings(v: 'Pipeline.Valves', cfg: Config | None) -> dict:
    """Merge Valves + config → плоский dict с финальными значениями.

    Приоритет: Valve (если != sentinel) → config → hardcoded fallback.
    """
    retr = cfg.retrieval if cfg else None
    idx = cfg.indexing if cfg else None
    qdrant_cfg = cfg.qdrant if cfg else None
    dense = idx.dense_embedder if (idx and idx.dense_embedder) else None
    sparse = idx.sparse_embedder if idx else None
    km = idx.knowledge_map if idx else None
    agent_role = retr.agent if retr else None
    rerank_role = retr.reranker if retr else None
    search = retr.search if retr else None
    find_sec = search.find_section if search else None
    features = retr.features if retr else None
    prompts = retr.prompts if retr else None
    access_cfg = getattr(retr, 'access', None) if retr else None
    # getattr — back-compat: старый morag.config (на деплоях, которые ещё не
    # обновили src/morag/config.py) не знает поле glossary.
    # Единый список тулов. Legacy-блоки glossary/catalog уже мигрированы в tools
    # Pydantic-валидатором RetrievalConfig; getattr — back-compat со старым
    # morag.config без поля tools.
    tools_cfg = list(getattr(retr, 'tools', []) or []) if retr else []
    # find_section-политика: запись тула в tools (required) перебивает
    # search.require_find_section (legacy-ручка).
    _fs_entry = next((t for t in tools_cfg if t.type == 'find_section'), None)
    _fs_required = (
        _fs_entry.required if (_fs_entry is not None and _fs_entry.required is not None)
        else (getattr(search, 'require_find_section', True) if search else True)
    )

    # Резолв agent LLM-инстанса из llms-pool
    agent_llm = cfg.llm_by_name(agent_role.llm) if (agent_role and cfg) else None
    rerank_llm = cfg.llm_by_name(rerank_role.llm) if (rerank_role and cfg) else None

    # Default fallback для Qdrant URL: docker-compose hostname
    qdrant_url_cfg = (
        f'http://{qdrant_cfg.host}:{qdrant_cfg.port}' if qdrant_cfg else None
    )

    s = {
        'qdrant_url': _str_or(v.QDRANT_URL, qdrant_url_cfg, default='http://qdrant:6333'),
        'chunks_collection': _str_or(
            v.QDRANT_COLLECTION,
            qdrant_cfg.collection_chunks if qdrant_cfg else None,
            default='chunks',
        ),
        'docs_collection': _str_or(
            v.QDRANT_DOCS_COLLECTION,
            qdrant_cfg.collection_docs if qdrant_cfg else None,
            default='docs',
        ),
        'knowledge_map_collection': _str_or(
            v.QDRANT_KNOWLEDGE_MAP_COLLECTION,
            km.collection if km else None,
            default='knowledge_map',
        ),
        # ⚠️ `knowledge_map.enabled: false` обязан выключать Карту и В ОТВЕТАХ, не только при
        # индексации: иначе процесс, которому карта не нужна (режим «одна запись»), читает её из
        # коллекции и кладёт в системный промпт — замерено 15.09: 111k токенов из 120k окна, и
        # автозагрузке записи не оставалось места (влезал 1 чанк из 84).
        'knowledge_map_enabled': bool(getattr(km, 'enabled', True)) if km else True,

        'sparse_url': _str_or(
            v.SPARSE_EMBED_URL, sparse.base_url if sparse else None,
            default='http://embedder-gte:8081',
        ),
        'dense_url': _str_or(v.DENSE_EMBED_URL, dense.base_url if dense else None),
        'dense_api_key': _str_or(v.DENSE_EMBED_API_KEY, dense.api_key if dense else None),
        'dense_model': _str_or(v.DENSE_EMBEDDER_MODEL, dense.model if dense else None),
        'dense_dim': _int_or(v.DENSE_DIM, dense.dim if dense else None),
        'query_template': _str_or(
            v.QUERY_TEMPLATE,
            (dense.query_template if dense else None),
            default=(
                'Instruct: Given a user question, retrieve passages that answer '
                'the question\nQuery:{text}'
            ),
        ),

        'agent_url': _str_or(v.LLM_URL, agent_llm.base_url if agent_llm else None),
        'agent_model': _str_or(v.LLM_MODEL, agent_llm.model if agent_llm else None),
        'agent_api_key': _str_or(v.LLM_API_KEY, agent_llm.api_key if agent_llm else None),
        'agent_context_window': agent_llm.context_window if agent_llm else 0,
        'agent_temperature': _float_or(
            v.LLM_TEMPERATURE,
            agent_role.temperature if agent_role else None,
            default=0.3,
        ),
        # Анти-петельные параметры для Qwen3 9B (см. QwenLM Issue #145).
        # Не выносим в Valves — это не пользовательский настройка, а тех-параметр.
        'agent_top_p': agent_role.top_p if agent_role else 1.0,
        'agent_top_k': agent_role.top_k if agent_role else 0,
        'agent_presence_penalty': agent_role.presence_penalty if agent_role else 0.0,
        'agent_max_tokens': _int_or(
            v.LLM_MAX_TOKENS,
            agent_role.max_tokens if agent_role else None,
            default=4096,
        ),
        'agent_answer_max_tokens': _int_or(v.LLM_ANSWER_MAX_TOKENS, None, default=0),
        # bool|None: None = НЕ слать reasoning-флаги (xAI compat). Значение из
        # valve приоритетнее; при отсутствии — из config; иначе None (default).
        'agent_enable_thinking': (
            v.ENABLE_THINKING if v.ENABLE_THINKING is not None
            else (agent_role.enable_thinking if agent_role else None)
        ),

        # Reranker — fallback на agent (через config OR через valves) если не задан отдельно.
        # Цепочка: RERANK Valve → reranker config → agent Valve → agent config.
        'rerank_url': _str_or(
            v.RERANK_LLM_URL,
            rerank_llm.base_url if rerank_llm else None,
        ) or _str_or(v.LLM_URL, agent_llm.base_url if agent_llm else None),
        'rerank_model': _str_or(
            v.RERANK_LLM_MODEL,
            rerank_llm.model if rerank_llm else None,
        ) or _str_or(v.LLM_MODEL, agent_llm.model if agent_llm else None),
        'rerank_api_key': _str_or(
            v.RERANK_LLM_API_KEY,
            rerank_llm.api_key if rerank_llm else None,
        ) or _str_or(v.LLM_API_KEY, agent_llm.api_key if agent_llm else None),
        'rerank_context_window': (
            (rerank_llm.context_window if rerank_llm else 0)
            or (agent_llm.context_window if agent_llm else 0)
        ),
        'rerank_max_tokens': _int_or(
            v.RERANK_MAX_TOKENS,
            rerank_role.max_tokens if rerank_role else None,
            default=100,
        ),
        # rerank по умолчанию thinking=False (быстрее, structured output);
        # None допустим если юзер явно хочет «не слать флаги».
        'rerank_enable_thinking': (
            v.RERANK_ENABLE_THINKING if v.RERANK_ENABLE_THINKING is not None
            else (rerank_role.enable_thinking if rerank_role else False)
        ),

        'search_limit': _int_or(v.SEARCH_LIMIT, search.limit if search else None, default=100),
        # Поля payload, по которым агент сужает search (см. RetrievalSearchFilterConfig).
        'search_filters': [f.model_dump() for f in search.filters] if search else [],
        'hnsw_ef': _int_or(v.HNSW_EF, search.hnsw_ef if search else None, default=0),
        'search_rerank_max_tokens': search.rerank_max_tokens if search else 0,
        'get_doc_rerank_batch_max_tokens': (
            search.get_doc.rerank_batch_max_tokens if (search and search.get_doc) else 0
        ),
        # source_name → role и source_name → kind snapshot для role-aware фильтрации
        # в HybridSearcher (см. RetrievalSearchConfig + _SourceBase.role).
        'source_roles': cfg.source_roles_map() if cfg else {},
        'source_kinds': cfg.source_kinds_map() if cfg else {},
        'unique_docs_cap': _int_or(
            v.UNIQUE_DOCS_CAP, search.unique_docs_cap if search else None, default=10,
        ),
        'sections_limit': _int_or(
            v.SECTIONS_LIMIT, search.sections_limit if search else None, default=5,
        ),
        'find_section_doc_pool': _int_or(
            v.FIND_SECTION_DOC_POOL,
            find_sec.doc_pool if find_sec else None, default=20,
        ),
        'find_section_descent_threshold': _float_or(
            v.FIND_SECTION_DESCENT_THRESHOLD,
            find_sec.descent_threshold if find_sec else None, default=0.5,
        ),
        'find_section_top_docs': _int_or(
            v.FIND_SECTION_TOP_DOCS,
            find_sec.top_docs if find_sec else None, default=3,
        ),
        'find_section_chunk_peek_limit': _int_or(
            v.FIND_SECTION_CHUNK_PEEK_LIMIT,
            find_sec.chunk_peek_limit if find_sec else None, default=10,
        ),
        'find_section_chunk_peek_docs': _int_or(
            v.FIND_SECTION_CHUNK_PEEK_DOCS,
            find_sec.chunk_peek_docs if find_sec else None, default=3,
        ),
        'max_iterations': _int_or(
            v.MAX_ITERATIONS, search.max_iterations if search else None, default=9,
        ),
        'require_find_section': _fs_required,
        'enable_diversity_nudge': _bool_or(
            v.ENABLE_DIVERSITY_NUDGE,
            features.enable_diversity_nudge if features else None,
            default=True,
        ),
        # Посекундные цитаты (config-only, по умолчанию off). Момент-уровень цитат
        # для чанков со start_sec (аудио); документные корпуса не затрагиваются.
        'timestamp_citations': bool(
            getattr(features, 'timestamp_citations', False)) if features else False,
        # Nudge «поиск перед ответом» (config-only, off): ход без единого tool-вызова
        # не финалится сразу — одноразовый впрыск требования сделать search.
        'require_search_before_answer': bool(
            getattr(features, 'require_search_before_answer', False)) if features else False,
        # Показ `doc_id` агенту (config-only, off). Без него схема get_doc требует
        # идентификатор, которого в выдаче моментов нет, и агент его выдумывает.
        'doc_ids_in_results': str(
            getattr(features, 'doc_ids_in_results', 'grouped') or 'grouped') if features else 'grouped',
        # Поле чанка из аннотаций (ADR-0027, config-only): строки в ветке момента, у реранкера,
        # нога RRF по одноимённому вектору. None — ничего не меняется.
        'annotation_field': (getattr(features, 'annotation_field', None) or None) if features else None,
        'annotation_label': str(
            getattr(features, 'annotation_label', 'Аннотации') or 'Аннотации') if features else 'Аннотации',
        'annotation_leg': bool(getattr(features, 'annotation_leg', False)) if features else False,
        # Нога `keywords` (GTE на запросе): `indexing.sparse_embedder.enabled`, env MORAG_SPARSE_GTE.
        'sparse_query': sparse_enabled(sparse),

        'http_timeout': _int_or(
            v.HTTP_TIMEOUT, retr.http_timeout if retr else None, default=300,
        ),
        # Посекционные оверрайды системного промпта (id секции → текст). Источник —
        # config.prompts.section_overrides; Valve ADMIN_INSTRUCTIONS (если задан)
        # перебивает секцию admin (raw-текст оборачивается заголовком). Отсутствие
        # ключа = дефолт секции (build_system_prompt подставит сам).
        'section_overrides': _resolve_section_overrides(v, prompts),
        # Тумблер «проверка полноты»: блок в промпте + рантайм diversity-nudge.
        # config-only (Valve нет): для юристов/подкаста ставится false.
        'completeness_check': (
            getattr(prompts, 'completeness_check', True) if prompts else True
        ),
        # Оверрайд финальной инструкции (_stream_final). Пусто → зашитый документный
        # стандарт байт-в-байт; задано → заменяет обёртку (cite_block добавляется после).
        'final_instructions': (
            getattr(prompts, 'final_instructions', '') if prompts else ''
        ),
        # Подсказка при автозагрузке ссылок из вопроса (`_auto_fetch_note`). Пусто → дефолт.
        'auto_fetch_note': (
            getattr(prompts, 'auto_fetch_note', '') if prompts else ''
        ),

        # Инстансы агентских тулов (model_dump — handler'ы/билдеры работают с dict).
        'tools': [t.model_dump() for t in tools_cfg],

        # ADR-0034: доступ на ретриве. Секреты — из окружения по имени переменной, не из конфига.
        # ADR-0036: какие инструменты можно звать напрямую, без агента. Пусто — никакие.
        'direct_tools': list(getattr(retr, 'direct_tools', []) or []) if retr else [],

        'access_enabled': bool(access_cfg.enabled) if access_cfg else False,
        'access_key': os.getenv(access_cfg.key_env, '') if access_cfg and access_cfg.key_env else '',
        'access_owner_url': access_cfg.provider.url if access_cfg else '',
        'access_owner_key': (
            os.getenv(access_cfg.provider.key_env, '')
            if access_cfg and access_cfg.provider.key_env else ''
        ),
        'access_owner_ttl': access_cfg.provider.ttl if access_cfg else 300,
        'access_owner_timeout': access_cfg.provider.timeout if access_cfg else 10.0,
    }
    return s


# Подсказка при автозагрузке ссылок из вопроса (см. `Pipeline._auto_fetch_note`). Дефолт написан
# под документные корпуса, где загруженная страница — отправная точка для поиска вокруг неё.
_AUTO_FETCH_NOTE = (
    'СИСТЕМА (не от пользователя): из вопроса распознаны ссылки — '
    'соответствующие страницы ЗАГРУЖЕНЫ целиком ниже. Это ОТПРАВНАЯ ТОЧКА, '
    'а НЕ готовый ответ. Учти их содержимое И по умолчанию ДОИЩИ в базе '
    'контекст вокруг них (связанные задачи/страницы, стандарты, предысторию, '
    'смежные решения) — это почти всегда обогащает и проверяет ответ. '
    'Пропусти поиск ТОЛЬКО если вопрос — буквальный пересказ загруженного '
    '(что это / какой статус). Для анализа, ревью, декомпозиции, вопросов '
    '«как аналитик», сравнений — поиск по базе ОБЯЗАТЕЛЕН.'
)


class Pipeline:
    """OWUI Pipelines class. Конфигурация source-of-truth — `config.yml` в
    bind-mount'е `/app/conf/`. Pipeline читает его в `__init__` и **hot-reload'ит**
    при изменении на диске (mtime config.yml + config.local.yml) — пересобирает
    config-производное состояние без рестарта контейнера (см. _maybe_reload /
    _build_from_config).

    Valves остаются как override-механизм для админа через OWUI UI: пустые/
    нулевые значения = «использовать config», непустые = override этого поля.
    """

    class Valves(BaseModel):
        # Все sentinel-default ('' / 0 / 0.0 / None) — означают «брать из config».
        # OWUI юзер вписывает реальное значение → перебивает config-сторону.
        QDRANT_URL: str = ''
        QDRANT_COLLECTION: str = ''
        QDRANT_DOCS_COLLECTION: str = ''
        QDRANT_KNOWLEDGE_MAP_COLLECTION: str = ''

        SPARSE_EMBED_URL: str = ''
        DENSE_EMBED_URL: str = ''           # OpenAI-compat endpoint, ОБЯЗАТЕЛЬНО с /v1
        DENSE_EMBED_API_KEY: str = ''       # api_key для dense-embedder (если требует auth)
        DENSE_EMBEDDER_MODEL: str = ''
        DENSE_DIM: int = 0
        QUERY_TEMPLATE: str = ''

        # Agent LLM (function calling)
        LLM_URL: str = ''
        LLM_MODEL: str = ''
        LLM_API_KEY: str = ''
        LLM_TEMPERATURE: float = 0.0
        LLM_MAX_TOKENS: int = 0
        LLM_ANSWER_MAX_TOKENS: int = 0

        # Reranker LLM (по умолчанию — тот же что agent, override через Valves)
        RERANK_LLM_URL: str = ''
        RERANK_LLM_MODEL: str = ''
        RERANK_LLM_API_KEY: str = ''
        RERANK_MAX_TOKENS: int = 0

        # Search params
        SEARCH_LIMIT: int = 0
        HNSW_EF: int = 0                    # HNSW search-time ef (0 = Qdrant default)
        UNIQUE_DOCS_CAP: int = 0            # hard cap на уникальные документы (0 = config / без лимита)
        SECTIONS_LIMIT: int = 0
        FIND_SECTION_DOC_POOL: int = 0
        FIND_SECTION_DESCENT_THRESHOLD: float = 0.0
        FIND_SECTION_TOP_DOCS: int = 0
        FIND_SECTION_CHUNK_PEEK_LIMIT: int = 0       # chunk-level peek (ADR-0013)
        FIND_SECTION_CHUNK_PEEK_DOCS: int = 0
        MAX_ITERATIONS: int = 0
        ENABLE_THINKING: bool | None = None       # None = config; True/False = override agent thinking
        RERANK_ENABLE_THINKING: bool | None = None
        ENABLE_DIVERSITY_NUDGE: bool | None = None
        HTTP_TIMEOUT: int = 0
        ADMIN_INSTRUCTIONS: str = ''

    def __init__(self):
        # OWUI идентифицирует pipeline по self.id (а имя модели берёт из self.name).
        # Если их нет — fallback на имя файла. Чтобы локализовать различия между
        # деплоями в одну env-переменную (вместо переименования файла билд-таймом),
        # читаем PIPELINE_NAME из env. Каждый деплой ставит свой `PIPELINE_NAME`
        # в `docker-compose.yml` — Dockerfile/код остаются общими.
        self.id = os.getenv('PIPELINE_NAME', 'morag')
        self.name = self.id

        # 0. Опц. DEBUG-логирование — для диагностики retrieval/find_section
        # через `docker compose logs pipelines`. Включается env MORAG_LOG_LEVEL=DEBUG.
        log_level = (os.getenv('MORAG_LOG_LEVEL') or '').upper()
        if log_level in ('DEBUG', 'INFO', 'WARNING', 'ERROR'):
            for name in ('morag_pipeline', 'morag.retrieval'):
                logging.getLogger(name).setLevel(log_level)

        # 1. Valves из env (back-compat) — задаются ОДИН раз. Hot-reload их НЕ
        #    трогает: OWUI может править Valves через admin UI, перезатирать из env нельзя.
        self.valves = self.Valves(**_init_valves_from_env())

        # 2. Persistent event loop — pipe() синхронный, async-вызовы через self._run().
        # OWUI Pipelines может обрабатывать запросы параллельно (worker thread per request).
        # Persistent self._loop ОДИН на инстанс Pipeline, и run_until_complete не выносит
        # повторный заход пока loop ещё работает (бывший баг «this event loop is already
        # running»). Lock сериализует доступ — N запросов выстраиваются в очередь.
        # Цена: при двух параллельных вопросах второй ждёт первого. Допустимо: пайплайн
        # тяжёлый (LLM-вызовы), параллель в пределах одного инстанса не выигрывает.
        # ВАЖНО: hot-reload (_build_from_config) этот loop НЕ пересоздаёт — к нему
        # привязаны async-клиенты (AsyncOpenAI/httpx биндятся к running loop).
        import threading
        self._loop = asyncio.new_event_loop()
        self._loop_lock = threading.Lock()

        # 3. Hot-reload config-производного состояния без рестарта контейнера.
        #    Следим за mtime config.yml + config.local.yml (overlay пишет Console UI);
        #    при правке пересобираем настройки/LLM-клиенты/searcher/тулы. Детали —
        #    _maybe_reload (дёргается в начале pipe()) и _build_from_config.
        #    Мотивация: в retrieval.agent много тюнинг-ручек, рестарт после каждой правки неудобен.
        self._cfg_path = os.getenv('MORAG_CONFIG_PATH', '/app/conf/config.yml')
        self._reload_lock = threading.Lock()
        self._config: Config | None = None  # реальное значение ставит _build_from_config
        self._build_from_config()
        self._cfg_mtime = self._config_mtime()

    def _config_mtime(self) -> float:
        """max(mtime) основного конфига и overlay `config.local.yml`. 0.0 если файлов нет.
        По нему _maybe_reload решает, изменился ли конфиг на диске."""
        from pathlib import Path
        mt = 0.0
        for p in (self._cfg_path, str(Path(self._cfg_path).with_name('config.local.yml'))):
            try:
                mt = max(mt, os.path.getmtime(p))
            except OSError:
                pass
        return mt

    def _maybe_reload(self) -> None:
        """Если config.yml/overlay изменились на диске — пересобрать config-производное
        состояние без рестарта. Дёргается в начале pipe(): дешёвый stat на каждый запрос,
        реальная пересборка только по факту правки (Console «Сохранить» → новый mtime).
        Fail-soft: битый/частичный конфиг → остаёмся на прежнем состоянии + лог."""
        mtime = self._config_mtime()
        if mtime <= self._cfg_mtime:
            return
        with self._reload_lock:
            if mtime <= self._cfg_mtime:  # другой worker-тред успел перезагрузить
                return
            try:
                self._build_from_config()
                logger.info('Config changed on disk — pipeline hot-reloaded')
            except Exception as exc:  # noqa: BLE001 — fail-soft, остаёмся на прежнем
                logger.error('Config hot-reload failed, keeping previous state: %s', exc)
            # mtime бампаем в любом случае: успех — синхронизировались; ошибка — не долбим
            # битый конфиг каждый запрос (юзер пересохранит → новый mtime → ретрай).
            self._cfg_mtime = mtime

    def _build_from_config(self) -> None:
        """Собрать (или пересобрать) всё config-производное состояние: resolved settings,
        LLM-клиенты (agent/rerank), embedders, qdrant, searcher, рерэнкеры, тулы.
        Строим в ЛОКАЛЬНЫХ переменных и присваиваем self.* в конце — атомарный свап,
        чтобы сбой посреди пересборки не оставил инстанс полусобранным. Persistent
        event loop и valves НЕ трогаем (см. __init__)."""
        cfg = _try_load_config()
        # Не «понижаем» рабочий пайплайн до env-only из-за битого/частичного чтения:
        # если раньше был валидный конфиг, а сейчас None — это сбой чтения, оставляем старое.
        if cfg is None and self._config is not None:
            raise RuntimeError('config reload вернул None — оставляю прежнее состояние')

        s = _resolve_settings(self.valves, cfg)

        # LLMClient: agent (tool calls + final stream) и reranker.
        #   enable_thinking=None — НЕ слать reasoning-флаги (xAI Grok реджектит unknown
        #   body fields). True/False — слать явные. Пустой agent_url после резолва →
        #   pipeline жив, но при первом вызове отвечает понятной ошибкой (см. pipe()).
        llm_agent = LLMClient(
            base_url=s['agent_url'] or 'http://invalid', model=s['agent_model'] or 'invalid',
            api_key=s['agent_api_key'] or 'invalid',
            timeout=s['http_timeout'], max_retries=3,
            enable_thinking=s['agent_enable_thinking'],
            context_window=s.get('agent_context_window') or 32768,
        )
        llm_rerank = LLMClient(
            base_url=s['rerank_url'] or 'http://invalid', model=s['rerank_model'] or 'invalid',
            api_key=s['rerank_api_key'] or 'invalid',
            timeout=s['http_timeout'], max_retries=3,
            enable_thinking=s['rerank_enable_thinking'],
            context_window=s.get('rerank_context_window') or 32768,
        )

        # Embedders: те же async-классы что в indexing — гарантия совпадения
        # query_template для dense-канала.
        dense_embedder = HttpEmbedder(
            base_url=s['dense_url'], model=s['dense_model'], dim=s['dense_dim'],
            api_key=s['dense_api_key'],
            query_template=s['query_template'], timeout=s['http_timeout'],
        )
        sparse_embedder = HttpGteSparseEmbedder(
            base_url=s['sparse_url'], timeout=s['http_timeout'],
        )
        qdrant = AsyncQdrantClient(url=s['qdrant_url'], timeout=s['http_timeout'])
        searcher = HybridSearcher(
            qdrant=qdrant,
            dense_embedder=dense_embedder, sparse_embedder=sparse_embedder,
            chunks_collection=s['chunks_collection'],
            docs_collection=s['docs_collection'],
            knowledge_map_collection=s['knowledge_map_collection'],
            hnsw_ef=s['hnsw_ef'],
            source_roles=s['source_roles'],
            source_kinds=s['source_kinds'],
            annotation_field=s.get('annotation_field'),
            annotation_leg=s.get('annotation_leg', False),
            sparse_query=s.get('sparse_query', False),
        )
        # Реранкеры (search и get_doc) — оба на rerank-LLM + TiktokenCounter.
        # Бюджет input'а считается по `llm.context_window`.
        from morag.indexing.token_counter import TiktokenCounter
        from morag.retrieval import DocReranker
        reranker = LLMReranker(
            llm_rerank,
            token_counter=TiktokenCounter(),
            max_tokens=s['rerank_max_tokens'] or 100,
            enable_thinking=s['rerank_enable_thinking'],
            max_input_tokens=s.get('search_rerank_max_tokens', 0),
            annotation_field=s.get('annotation_field'),
            annotation_label=s.get('annotation_label', ''),
        )
        doc_reranker = DocReranker(
            llm_rerank,
            token_counter=TiktokenCounter(),
            max_tokens=s['rerank_max_tokens'] or 200,
            enable_thinking=s['rerank_enable_thinking'],
            max_input_tokens=s.get('get_doc_rerank_batch_max_tokens', 0),
        )
        # DocRepository — для get_doc tool (читает full doc metadata).
        from morag.storage.repository import DocRepository
        doc_repo = DocRepository(qdrant, s['docs_collection'])
        find_section_config = FindSectionConfig(
            sections_limit=s['sections_limit'],
            doc_pool=s['find_section_doc_pool'],
            descent_threshold=s['find_section_descent_threshold'],
            top_docs=s['find_section_top_docs'],
            chunk_peek_limit=s['find_section_chunk_peek_limit'],
            chunk_peek_docs=s['find_section_chunk_peek_docs'],
        )
        tools, tool_instances = self._build_tools(s)
        # ADR-0034: доступ включён — перечень значений фильтров только из открытых всем документов.
        searcher._access_enabled = bool(s.get('access_enabled'))
        rights_owner = RightsOwner(
            s['access_owner_url'], key=s.get('access_owner_key', ''),
            ttl=s.get('access_owner_ttl', 300), timeout=s.get('access_owner_timeout', 10.0),
        ) if s.get('access_enabled') and s.get('access_owner_url') else None

        # Атомарный свап: всё собрано без исключений — присваиваем self.* разом.
        # NB: присваивания поатрибутны, поэтому теоретически параллельный pipe()
        # может на микросекунду увидеть микс старых/новых объектов. Допустимо: тяжёлая
        # async-работа сериализована _loop_lock, окно — присваивания атрибутов, эффект
        # самозалечивается следующим запросом.
        self._config = cfg
        self._s = s
        self._llm_agent = llm_agent
        self._llm_rerank = llm_rerank
        self._dense_embedder = dense_embedder
        self._sparse_embedder = sparse_embedder
        self._qdrant = qdrant
        self._searcher = searcher
        self._reranker = reranker
        self._doc_reranker = doc_reranker
        self._doc_repo = doc_repo
        self._find_section_config = find_section_config
        self._tools = tools
        self._tool_instances = tool_instances
        self._rights_owner = rights_owner
        logger.info(
            'Pipeline (re)built from config: agent=%s/%s, rerank=%s/%s, qdrant=%s, '
            'config_loaded=%s, tools=%s',
            s['agent_url'], s['agent_model'],
            s['rerank_url'], s['rerank_model'], s['qdrant_url'],
            cfg is not None,
            ','.join(t['function']['name'] for t in tools),
        )

    def _build_tools(self, s: dict) -> tuple[list[dict], dict[str, tuple]]:
        """Tool-list из config.retrieval.tools через реестр типов morag.retrieval.tools.
        Core (search/find_section/get_doc) — всегда; optional (lookup/catalog/...) — по
        enabled + полноте параметров. tool_instances: имя функции → (ToolSpec, cfg-dict
        инстанса); cfg идёт в handler/status/prompt, поэтому у каждого инстанса СВОИ параметры."""
        tools: list[dict] = []
        tool_instances: dict[str, tuple] = {}
        core_overrides = {
            t['type']: t for t in s['tools']
            if t['type'] in ('search', 'find_section', 'get_doc')
        }
        for ctype in ('search', 'find_section', 'get_doc'):
            spec = REGISTRY[ctype]
            cfg = dict(core_overrides.get(ctype) or {'type': ctype})
            if ctype == 'find_section':
                cfg['required'] = s['require_find_section']
            tool = build_tool_schema(spec, cfg)
            tool['function']['name'] = spec.default_name  # core: имя фиксировано
            tools.append(tool)
            tool_instances[spec.default_name] = (spec, cfg)
        for t in s['tools']:
            spec = REGISTRY.get(t['type'])
            if spec is None:
                logger.warning('Unknown tool type %r in retrieval.tools — skipped', t['type'])
                continue
            if spec.core or not t.get('enabled', True):
                continue
            if t['type'] == 'lookup' and not t.get('doc_ids'):
                logger.warning('lookup tool %r без doc_ids — skipped', t.get('name') or 'lookup')
                continue
            if t['type'] == 'catalog' and not t.get('fields'):
                logger.warning('catalog tool без fields — skipped')
                continue
            tool = build_tool_schema(spec, t)
            name = tool['function']['name']
            tools.append(tool)
            tool_instances[name] = (spec, t)
        return tools, tool_instances

    @staticmethod
    def _tool_methodology(core_override: str, tool_instances: dict[str, tuple]) -> str:
        """Текст секции методики: core (оверрайд из конфига либо дефолт) + секции тулов."""
        core = core_override or CORE_EXECUTION_METHODOLOGY
        return core + ''.join(spec.prompt_section(cfg) for _n, (spec, cfg) in tool_instances.items())

    def _run(self, coro: Coroutine[Any, Any, _T]) -> _T:
        """Выполнить async-корутину в нашем persistent event loop. Sync-обёртка для pipe().

        Lock сериализует параллельные вызовы (OWUI worker threads): пока loop
        работает над одной корутиной — следующая ждёт. Без него вторая получит
        `RuntimeError: this event loop is already running`.
        """
        with self._loop_lock:
            return self._loop.run_until_complete(coro)

    def pipe(
        self,
        user_message: str,
        model_id: str,
        messages: List[Dict],
        body: Dict,
    ) -> Union[str, Generator, Iterator]:
        # 0. Пропустить служебные запросы Open WebUI (title, tags)
        last_content = (messages[-1].get('content', '') if messages else '').strip()
        if last_content.startswith('### Task:'):
            return

        # 0.1 Hot-reload: если config.yml/overlay изменились на диске — пересобрать
        # настройки/клиенты/тулы без рестарта (правки retrieval.agent применяются сразу).
        self._maybe_reload()

        # 0.2 Прямой вызов инструмента (ADR-0036): без агента, промпта и истории — до проверки
        # agent LLM, потому что она ему не нужна. Поля нет — ветка не существует.
        if (body or {}).get('direct_tool') is not None:
            yield self._direct_tool(body)
            return

        # 0.5 Sanity-check agent LLM. Если конфиг неполный (нет retrieval.agent
        # и Valves пусты) — отвечаем понятным сообщением вместо HTTP-падения.
        if not self._s.get('agent_url') or not self._s.get('agent_model'):
            yield (
                '⚠️ Pipeline не сконфигурирован. Зайдите в Console UI '
                '(http://localhost:8000) → Retrieval → выберите agent.llm и '
                'reranker.llm из пула, нажмите «Сохранить retrieval-настройки» — '
                'настройки подхватятся автоматически, рестарт не нужен.'
            )
            return

        # 0.6 «Кто спрашивает» (ADR-0034). Модель этого поля не видит — его читает только код:
        # контекст едет явным параметром до инструментов и поисковых вызовов. Подпись не сошлась —
        # отказ, а не тихое понижение прав: неверный секрет — поломка вызывающего.
        try:
            ctx = self._request_context(body)
        except AccessRefused as exc:
            logger.warning('[access] request refused: %s', exc)
            yield '⚠️ Запрос отклонён: не подтверждено, кто спрашивает.'
            return
        if ctx.active:
            logger.info('[access] asker=%s principals=%d scope=%s',
                        ctx.asker or '-', len(ctx.principals or ()), ctx.scope or {})

        # 1. Подтянуть карту документации — только если она включена конфигом.
        knowledge_map = self._fetch_knowledge_map() if self._s.get('knowledge_map_enabled', True) else ''

        # 2. Собрать system prompt из именованных секций (morag.retrieval.prompt —
        #    единый источник; console показывает ту же структуру в превью).
        #    Методика тулов = core-методика + prompt_section optional-тулов (обычно '').
        #    Оверрайд секции `tool_methodology` из конфига заменяет ТОЛЬКО core-методику:
        #    секции optional-тулов (напр. подсказка `sections`) дописываются после неё всегда —
        #    иначе на деплое с правленой методикой тул молча теряет свою строку в промпте.
        overrides = dict(self._s['section_overrides'])
        tool_methodology = self._tool_methodology(overrides.pop('tool_methodology', ''),
                                                  self._tool_instances)
        system_content = build_system_prompt(
            section_overrides=overrides,
            require_find_section=self._s['require_find_section'],
            tool_methodology=tool_methodology,
            completeness_check=self._s['completeness_check'],
            knowledge_map=knowledge_map or '',
        )

        # 3. Собрать историю для LLM (только user/assistant из Open WebUI)
        agent_messages: list[dict] = [{'role': 'system', 'content': system_content}]
        for m in messages:
            if m['role'] in ('user', 'assistant'):
                content = m.get('content', '').strip()
                if content:
                    agent_messages.append({'role': m['role'], 'content': content})

        # 4. Agent loop
        all_chunks: dict[str, dict] = {}  # chunk_id → chunk (дедупликация)
        tool_call_count = 0
        search_count = 0
        catalog_used = False
        # Подпись последнего УДАЧНОГО вызова — против зацикливания на повторе (см. ниже).
        last_ok_call: tuple[str, str] | None = None
        last_ok_call_id = ''      # его tool_call_id — чтобы узнать, не урезали ли его результат
        searched_section_ids: set[str] = set()
        diversity_nudge_sent = False
        zero_search_nudge_sent = False  # nudge «поиск перед ответом» — одноразовый
        glossary_nudge_sent = False  # после первого lookup_glossary инжектим
        # напоминание формата «Полное название (АББР)» для последующих
        # find_section/search. Vision LLM плохо держит длинные правила в
        # хвосте system prompt — runtime-нудж рядом с результатом глоссария
        # сильно лучше следуется.
        # Аккумулируем `query` из всех tool-вызовов (find_section / search / get_doc).
        # Используются для подсветки совпадающих предложений в citation-чанках —
        # «что искали», а не «что написал агент в ответе».
        agent_queries: list[str] = []
        # Сквозная нумерация документов per-pipe-call. Каждый tool-выдача форматирует
        # `[N] Документ:` используя глобальный N — повторный документ из второго
        # search получит тот же номер что в первом. Решает проблему конфликтующих
        # цитат при многошаговом ретривале (ранее каждый tool_result начинал с [1]).
        self._doc_numbering: dict[str, int] = {}
        # Мета единицы цитирования (ключ → {label,url,doc_id[,start_sec]}). Ключ = doc_id
        # (документ) или f'{doc_id}#{sec}' (аудио-момент). Наполняется вместе с _doc_numbering.
        self._cite_units: dict[str, dict] = {}
        # title'ы live-fetched доков (auto-fetch): doc_id → человекочитаемый title. Не в
        # индексе → _get_doc_title берёт имя отсюда, иначе цитата/статус = doc_id. Per-pipe().
        self._live_titles: dict[str, str] = {}
        # retrieval-результаты (search + get_doc) для RRF-бюджета контекста: на запись
        # {tool_call_id, chunks(ранжированные)}. _budget_agent_context фьюзит их по RRF,
        # дедупит и держит под agent_context_window целыми чанками. Сброс per-pipe().
        self._retrieval_entries: list[dict] = []
        # tool_call_id результатов, которые бюджет контекста урезал (см. `_budget_agent_context`).
        self._shrunk_tool_calls: set[str] = set()

        logger.info('=' * 70)
        logger.info('[agent] query: %r', last_content[:200])

        # 4.0 Авто-fetch ссылок из вопроса — ДЕТЕРМИНИРОВАННО, до агентского цикла.
        #     Требование: любая ссылка на источник из конфига ОБЯЗАТЕЛЬНО загружается и
        #     учитывается — раньше это решал агент-тул и при temp уводило (то качал, то
        #     искал id в базе), теперь детерминированно тут. Контент PINNED (в
        #     _retrieval_entries не кладём); чанки → в all_chunks для цитат. Не загруженное
        #     в контекст — честно в статус (#2).
        auto_refs = self._extract_refs(last_content)
        if auto_refs:
            logger.info('[auto-fetch] refs from question: %s', auto_refs)
            yield self._emit_status(
                '📑', f'в вопросе ссылки ({len(auto_refs)}) — загружаю страницы целиком', False)
            fr = self._fetch_refs(auto_refs, budget=self._auto_fetch_budget(agent_messages),
                                  ctx=ctx)
            if fr['chunks']:
                for c in fr['chunks']:
                    all_chunks[c['chunk_id']] = c
                agent_messages.append({
                    'role': 'user',
                    'content': (
                        self._auto_fetch_note() + '\n\n'
                        + self._render_chunks_block(fr['chunks'], header='', with_context=False)
                    ),
                })
                names = list(dict.fromkeys(
                    (c.get('title') or self._get_doc_title(c['doc_id'])) for c in fr['chunks']))
                preview = ', '.join(f'"{n}"' for n in names[:2])
                if len(names) > 2:
                    preview += f' и ещё {len(names) - 2}'
                yield self._emit_status(
                    '→',
                    f'загружено {_plural(len(names), "документ", "документа", "документов")}: {preview}',
                    False,
                )
                # Честно: загружено, но из ИНДЕКСА (live-fetch не отдал) → может быть не свежим.
                if fr['from_index']:
                    yield self._emit_status(
                        'ℹ️', 'из индекса (live-fetch не отдал, версия может быть не самой '
                        'свежей): ' + ', '.join(fr['from_index']), False)
            # Требование #2: честно про не загруженное в контекст.
            if fr.get('partial'):
                yield self._emit_status(
                    'ℹ️', 'загружено не целиком (не влезает в окно вместе с историей): '
                    + ', '.join(fr['partial']), False)
            if fr['not_fit']:
                yield self._emit_status(
                    '⚠️', 'не поместились в контекст: ' + ', '.join(fr['not_fit']), False)
            if fr['not_indexed']:
                yield self._emit_status(
                    '⚠️',
                    'не удалось загрузить (нет в индексе и live-fetch не отдал): '
                    f'{len(fr["not_indexed"])}',
                    False,
                )

        for iteration in range(self._s['max_iterations']):
            # Удержать накопленные retrieval-результаты в окне агента (RRF-фьюз +
            # дедуп + вытеснение целыми чанками). Перед каждым LLM-вызовом → и
            # финальный ответ (идёт после) получает уже забюджетированный контекст.
            self._budget_agent_context(agent_messages)
            # Вызов LLM с tools
            response = self._llm_call_with_tools(agent_messages)
            message = response['choices'][0]['message']
            finish_reason = response['choices'][0].get('finish_reason', '')

            tool_calls = message.get('tool_calls') or []
            logger.info(
                '[agent] iter=%d finish_reason=%s tool_calls=%d',
                iteration + 1, finish_reason, len(tool_calls),
            )

            # Если LLM решил ответить (не вызвал tool)
            if finish_reason != 'tool_calls' or not message.get('tool_calls'):
                # Nudge «поиск перед ответом»: агент финалит ход БЕЗ единого
                # tool-вызова (типовой провал follow-up вопросов: отвечает из
                # истории диалога → ноль источников → мёртвые [N]). Одноразово
                # требуем сделать search; механика как diversity-nudge.
                if (
                    self._s['require_search_before_answer']
                    and not zero_search_nudge_sent
                    and tool_call_count == 0
                ):
                    zero_search_nudge_sent = True
                    agent_messages.append(message)
                    agent_messages.append({'role': 'user', 'content': (
                        'Ты не сделал ни одного вызова инструментов по этому вопросу. '
                        'История диалога — НЕ источник: цитировать [N] можно только то, '
                        'что инструменты вернули в ЭТОМ ходе. Сделай хотя бы один search '
                        'по сути вопроса — короткий follow-up разверни контекстом '
                        'предыдущих реплик («а что насчёт X?» → ищи X по теме прошлого '
                        'вопроса). Если вопрос про состав/даты/перечни — вызови catalog. '
                        'После этого отвечай.'
                    )})
                    yield self._emit_status(
                        '🔎', 'Ответ без поиска — сначала ищу подтверждение в базе', False,
                    )
                    continue

                # Diversity check: все чанки из ≤1 документа после ≥2 search →
                # инжектим nudge и продолжаем цикл вместо ответа
                unique_docs = {c['doc_id'] for c in all_chunks.values()}
                if (
                    self._s['completeness_check']  # мастер-тумблер (с ним же блок в промпте)
                    and self._s['enable_diversity_nudge']
                    and not diversity_nudge_sent
                    and search_count >= 2
                    and len(unique_docs) <= 1
                    and all_chunks
                ):
                    diversity_nudge_sent = True
                    nudge = self._build_diversity_nudge(
                        searched_section_ids, knowledge_map,
                    )
                    agent_messages.append(message)
                    agent_messages.append({'role': 'user', 'content': nudge})
                    yield self._emit_status(
                        '🔄', 'Расширяю поиск — результаты только из одного документа', False,
                    )
                    continue

                doc_count = len(unique_docs)
                if doc_count == 0 and catalog_used:
                    summary = 'Ответ по каталогу корпуса'
                else:
                    summary = (
                        f'Найдено {_plural(doc_count, "документ", "документа", "документов")} '
                        f'за {_plural(tool_call_count, "шаг", "шага", "шагов")}'
                    )
                yield self._emit_status('✅', summary, True)
                logger.info(
                    '[agent] DONE: %d unique docs, %d tool calls, %d iters; by source_type=%s',
                    doc_count, tool_call_count, iteration + 1,
                    _count_by(list(all_chunks.values()), 'source_type'),
                )
                # Citations с подсветкой совпавших предложений (источник —
                # сами поисковые запросы агента: «что искали»). Эмитим до
                # стрима ответа — юрист видит источники сразу, пока ответ
                # формируется. Запросы агента короткие, но n-грамм + стемминг
                # позволяют находить релевантные предложения в чанках.
                yield from self._emit_grouped_sources(
                    _highlight_chunks(all_chunks, ' '.join(agent_queries)),
                )
                agent_messages.append(message)
                yield from self._stream_final(agent_messages)
                return

            # LLM вызвал tools — обработать
            agent_messages.append(message)

            for tool_call in message['tool_calls']:
                tool_call_count += 1
                fn_name = tool_call['function']['name']
                fn_args = json.loads(tool_call['function']['arguments'])
                call_id = tool_call['id']

                logger.info(
                    '[agent] tool_call #%d: %s args=%s',
                    tool_call_count, fn_name,
                    json.dumps(fn_args, ensure_ascii=False)[:200],
                )

                inst = self._tool_instances.get(fn_name)
                inst_type = inst[0].type if inst else ''
                if fn_name == 'search':
                    search_count += 1
                    for sid in (fn_args.get('section_ids') or []):
                        searched_section_ids.add(sid)
                elif inst_type == 'catalog':
                    catalog_used = True

                # Аккумулируем query для подсветки в citation-чанках.
                query = fn_args.get('query')
                if isinstance(query, str) and query.strip():
                    agent_queries.append(query)

                # Выполнение + статус (формат и иконка — из ToolSpec инстанса)
                if inst is not None and inst[0].status is not None:
                    status_text = inst[0].status(inst[1], fn_args, self._get_doc_title)
                    icon = inst[0].icon
                else:
                    status_text = _format_tool_status(fn_name, fn_args)
                    icon = '🛠️'
                yield self._emit_status(icon, status_text, False)

                # ⚠️ Повтор ТОГО ЖЕ вызова с теми же аргументами исполнять незачем: результат
                # дословно лежит строкой выше в этом же диалоге. Замерено 10.09: агент позвал
                # `catalog args={}` ДЕСЯТЬ раз подряд, сжёг весь лимит итераций и ответил по
                # одним названиям из каталога, без единой цитаты. Инструмент без аргументов
                # особенно уязвим: повторять его буквально нечем иначе.
                # ⓘ Сравнивается только с ПРЕДЫДУЩИМ вызовом и только с удачным: ветка
                # транзиентного сбоя ниже сама просит агента повторить вызов, и запрещать
                # этот повтор нельзя.
                repeat_sig = _call_signature(fn_name, fn_args)
                if repeat_sig == last_ok_call and last_ok_call_id not in self._shrunk_tool_calls:
                    logger.info('[agent] repeated call to %s with same args — answered inline',
                                fn_name)
                    yield self._emit_status('↺', f'{fn_name}: повтор того же вызова', False)
                    agent_messages.append({
                        'role': 'tool', 'tool_call_id': call_id,
                        'content': _repeat_note(fn_name),
                    })
                    continue
                try:
                    result, chunks = self._execute_tool(fn_name, fn_args, ctx)
                    last_ok_call, last_ok_call_id = repeat_sig, call_id
                except Exception as exc:  # noqa: BLE001 — транзиентные сбои провайдеров
                    # Ошибка тула НЕ должна убивать pipe()-генератор: обрыв посреди
                    # SSE OWUI показывает как TransferEncodingError. Отдаём ошибку
                    # агенту текстом — он повторит вызов (сбой обычно транзиентный,
                    # напр. пустой embeddings-ответ OpenRouter) или сменит ход.
                    logger.warning('[tool] %s failed: %s', fn_name, exc, exc_info=True)
                    last_ok_call = None  # сбой — повтор разрешён, о нём просит текст ниже
                    yield self._emit_status('⚠️', f'{fn_name}: временный сбой, продолжаю', False)
                    result, chunks = (
                        f'Инструмент {fn_name} временно недоступен '
                        f'({type(exc).__name__}: {exc}). Повтори этот вызов ещё раз '
                        '(сбой обычно кратковременный) или используй другой инструмент.',
                        [],
                    )

                # Обновить статус с результатами
                doc_names = list(dict.fromkeys(
                    self._get_doc_title(c['doc_id'])
                    for c in chunks
                ))
                if doc_names:
                    preview = ', '.join(f'"{n}"' for n in doc_names[:2])
                    if len(doc_names) > 2:
                        preview += f' и ещё {len(doc_names) - 2}'
                    yield self._emit_status('→', f'{_plural(len(doc_names), "документ", "документа", "документов")}: {preview}', False)
                elif inst_type == 'catalog' and result:
                    yield self._emit_status('→', result.split('.', 1)[0], False)

                # Собрать чанки, запомнив, КАК каждый нашёлся.
                #
                # Провенанс — единственное, чем можно объяснить читателю, почему
                # фрагмент попал в ответ: сам чанк об этом молчит, а подсветка
                # <mark> склеивает все запросы агента и различить их не даёт.
                # Чанк, найденный несколькими запросами, копит записи — это и
                # есть сигнал «ядро темы», а не случайное попадание.
                for rank, c in enumerate(chunks, 1):
                    found = {'tool': fn_name, 'step': tool_call_count, 'rank': rank}
                    if isinstance(query, str) and query.strip():
                        found['query'] = query.strip()
                    prev = all_chunks.get(c['chunk_id']) or {}
                    trail = list(prev.get('found_by') or [])
                    if len(trail) < _MAX_PROVENANCE:
                        trail.append(found)
                    c['found_by'] = trail
                    all_chunks[c['chunk_id']] = c

                # Добавить tool result в историю
                agent_messages.append({
                    'role': 'tool',
                    'tool_call_id': call_id,
                    'content': result,
                })
                # search / get_doc отдают релевантные чанки → в RRF-пул для бюджета
                # контекста (дедуп + вытеснение целыми чанками на следующей итерации).
                if inst_type in ('search', 'get_doc') and chunks:
                    self._retrieval_entries.append({'tool_call_id': call_id, 'chunks': chunks})

                # После первого abbreviations-lookup'а (глоссарий) инжектим
                # напоминание о формате «Полное название (АББР)» — sysprompt не
                # выдерживает (Vision LLM игнорирует правило в хвосте). Свежий
                # user-message рядом с tool_result LLM держит охотнее.
                if (inst_type == 'lookup'
                        and inst[1].get('trigger') == 'abbreviations'
                        and not glossary_nudge_sent):
                    glossary_nudge_sent = True
                    agent_messages.append({
                        'role': 'user',
                        'content': (
                            '⚠️ Напоминание: теперь сформулируй find_section и search '
                            'с ПОЛНЫМИ названиями терминов из глоссария И их '
                            'аббревиатурами в формате «Полное название (АББР)». '
                            'В документации термин встречается и так, и так — '
                            'без обеих форм поиск пропустит половину упоминаний.'
                        ),
                    })

        # Лимит итераций — принудить ответ без tools
        yield self._emit_status('⚠️', f'Лимит итераций ({self._s["max_iterations"]}), генерирую ответ', False)
        doc_count = len({c['doc_id'] for c in all_chunks.values()})
        yield self._emit_status('✅', f'Найдено {_plural(doc_count, "документ", "документа", "документов")}', True)
        yield from self._emit_grouped_sources(
            _highlight_chunks(all_chunks, ' '.join(agent_queries)),
        )
        yield from self._stream_final(agent_messages)

    # ── Diversity nudge ────────────────────────────────────────────────────────

    @staticmethod
    def _parse_top_sections(knowledge_map: str) -> list[tuple[str, str]]:
        """Извлечь разделы верхнего уровня (##) из Knowledge Map.

        Returns list of (section_id, title).
        """
        import re
        sections = []
        for match in re.finditer(r'^##\s+(.+?)\s*\(id:\s*([^)]+)\)', knowledge_map, re.MULTILINE):
            title, section_id = match.group(1).strip(), match.group(2).strip()
            sections.append((section_id, title))
        return sections

    def _build_diversity_nudge(
        self, searched_section_ids: set[str], knowledge_map: str,
    ) -> str:
        """Построить сообщение-nudge для расширения поиска."""
        all_sections = self._parse_top_sections(knowledge_map)
        unsearched = [
            (sid, title) for sid, title in all_sections
            if sid not in searched_section_ids
        ]

        msg = (
            '⚠️ ВСЕ найденные результаты из ОДНОГО документа. '
            'Этого недостаточно для полного ответа.\n\n'
            'Сделай дополнительный search() в ДРУГИХ разделах, '
            'которые ты ещё НЕ проверял. '
            'Попробуй search() БЕЗ section_ids (по всей базе) '
            'или в одном из этих разделов:\n'
        )
        if unsearched:
            for sid, title in unsearched:
                msg += f'- {title} (id: {sid})\n'
        else:
            msg += '(все верхнеуровневые разделы проверены — попробуй поиск без section_ids)\n'

        msg += (
            '\nИщи с ДРУГОЙ формулировкой запроса. '
            'Информация по вопросу может быть в неожиданном месте.'
        )
        return msg

    def _cite_register(self, key: str, meta: dict) -> int:
        """Сквозной номер [N] единице цитирования (документ или аудио-момент) для
        текущего pipe()-вызова. Назначает 1, 2, 3, ... по порядку первого появления
        ключа в любом tool-результате; повторный ключ получает тот же номер. Решает
        конфликтующие цитаты при многошаговом ретривале (ранее каждый tool_result с [1])."""
        n = self._doc_numbering.get(key)
        if n is not None:
            return n
        n = len(self._doc_numbering) + 1
        self._doc_numbering[key] = n
        self._cite_units[key] = meta
        return n

    def _global_doc_id(self, doc_id: str) -> int:
        """Документ-уровневая единица цитирования (docs/jira/confluence) — `[N] Документ:`.
        label=None → таблица/цитата берут человекочитаемый title через _get_doc_title."""
        return self._cite_register(doc_id, {'doc_id': doc_id, 'label': None, 'url': None})

    def _citation_unit(self, chunk: dict) -> tuple[str, dict]:
        """Единица цитирования чанка → (ключ, meta). При включённом `timestamp_citations`
        и наличии `start_sec` — отдельный МОМЕНТ (ключ `{doc_id}#{sec}`, метка
        «Выпуск · MM:SS · Спикер», deep-link `url#t=sec`); иначе — ДОКУМЕНТ (прежнее
        поведение). Документные корпуса не затрагиваются (нет start_sec / флаг off)."""
        doc_id = chunk['doc_id']
        doc_url = chunk.get('url')
        start_sec = chunk.get('start_sec')
        if self._s.get('timestamp_citations') and start_sec is not None:
            title = chunk.get('title') or self._get_doc_title(doc_id)
            spk = ', '.join(chunk.get('speakers') or [])
            label = f'{title} · {_fmt_mmss(start_sec)}' + (f' · {spk}' if spk else '')
            url = f'{doc_url}#t={int(start_sec)}' if doc_url else None
            return f'{doc_id}#{int(start_sec)}', {
                'doc_id': doc_id, 'label': label, 'url': url, 'start_sec': start_sec,
            }
        return doc_id, {'doc_id': doc_id, 'label': None, 'url': doc_url}

    def _ids_offered_hint(self) -> str:
        """Перечень идентификаторов, УЖЕ отданных агенту в этом ходе, — для отказа get_doc.

        Берётся из `_cite_units` (то, что реально напечатано в tool-результатах этого `pipe()`),
        поэтому подсказка не может позвать в документ, которого агент не видел. Пусто, пока
        ретрив ничего не вернул: тогда отказ остаётся прежним текстом.
        """
        seen = list(dict.fromkeys(
            self._code_of((m or {}).get('doc_id') or key)
            for key, m in self._cite_units.items()))
        if not seen:
            return ''
        shown = seen[:_IDS_HINT_CAP]
        tail = f'\n… и ещё {len(seen) - len(shown)}' if len(seen) > len(shown) else ''
        return ('\nИдентификаторы, которые уже были в выдаче этого хода (скопируй один из них '
                'дословно):\n' + '\n'.join(shown) + tail)

    def _cite_label(self, key: str) -> str:
        """Человекочитаемая метка единицы [N]: сохранённая (аудио-момент) либо title дока."""
        m = self._cite_units.get(key) or {}
        return m.get('label') or self._get_doc_title(m.get('doc_id') or key)

    # ── Короткие коды документов (ADR-0025) ───────────────────────────────────

    def _short_maps(self) -> tuple[dict[str, str], dict[str, str]]:
        """`(код → doc_id, doc_id → код)`. Кэш живёт в searcher, здесь только мост sync↔async."""
        return self._run(self._searcher.fetch_short_id_maps())

    def _code_of(self, doc_id: str) -> str:
        """Код документа для ПЕЧАТИ агенту. Нет в таблице (live-fetch, свежий документ) — выводим
        из `doc_id` чистой функцией: показать длинный id значило бы вернуть ровно ту форму, ради
        ухода от которой всё и делается."""
        _, doc_to_short = self._short_maps()
        code = doc_to_short.get(doc_id)
        if code:
            return code
        return shortid.make(doc_id, structural=shortid.is_structural_doc_id(doc_id))

    def _resolve_id_arg(self, ref: str, *, want: str) -> tuple[str | None, str | None]:
        """Аргумент агента → `(doc_id, причина отказа)`. Принимает и код, и длинный `doc_id`.

        ⚠️ Имя `_resolve_ref` уже занято — там разбор ССЫЛОК ИЗ ВОПРОСА человека (URL, page id).
        Разные вещи с похожими названиями: то — про то, что человек вставил в текст, это — про то,
        что агент передал в аргументе. Ловилось: одноимённый метод молча затенял чужой.

        Отказы РАЗНЫЕ, и это главное: агенту на них нужно разное действие, а сегодня он видит одно
        «не найдено» и отвечает на него повтором того же испорченного идентификатора (замерено —
        четыре раза подряд).

        `want` — какого типа объект ждёт параметр: 'doc' (get_doc, search.doc_ids) или
        'section' (search.section_ids). Несовпадение типа — тоже отдельный отказ: раньше раздел,
        переданный в `doc_ids`, давал пустой фильтр и обвинение агенту в выдумывании.
        """
        ref = (ref or '').strip()
        if not ref:
            return None, 'пустой идентификатор'
        parsed = shortid.parse(ref)
        if parsed is None:
            if shortid.looks_like_code(ref):
                return None, (
                    f'Код {ref} испорчен при переписывании — контрольный знак не сошёлся. '
                    'Скопируй код из выдачи дословно.'
                )
            return ref, None   # не код по форме → длинный doc_id, прежнее поведение
        kind, _ = parsed
        short_to_doc, _ = self._short_maps()
        doc_id = short_to_doc.get(ref)
        if doc_id is None:
            return None, (
                f'Код {ref} составлен верно, но такого документа в корпусе нет. '
                'Значит его не было и в выдаче — найди его через search.'
            )
        if want == 'doc' and kind == shortid.SECTION:
            return None, (
                f'{ref} — это РАЗДЕЛ, а не документ. Разделы передаются в '
                'search(section_ids=[…]), где разворачиваются во все свои записи.'
            )
        if want == 'section' and kind == shortid.DOC:
            # Обратное сочетание безвредно: документ в section_ids просто сужает поиск до него
            # самого (потомков у него нет). Ошибкой не считаем и молчим.
            return doc_id, None
        return doc_id, None

    def _normalize_tool_ids(self, name: str, args: dict) -> tuple[dict, list[str]]:
        """Развернуть коды в `doc_id` ДО вызова инструмента. Возвращает `(аргументы, отказы)`.

        ⚠️⚠️ Разворот обязан случиться здесь, а не внутри инструмента: `get_descendant_doc_ids`
        кладёт переданный `section_id` в результат СТРОКОЙ, без всякой проверки, — нерезолвнутый
        код прошёл бы там за валидный `doc_id`, отфильтровал бы выдачу в ноль, и агент получил бы
        обвинение «идентификаторы не собираются по аналогии» на код, который мы сами напечатали.
        """
        args = dict(args)
        notes: list[str] = []
        if name == 'get_doc' and args.get('doc_id'):
            raw = str(args['doc_id'])
            doc_id, note = self._resolve_id_arg(raw, want='doc')
            self._log_id_arg(name, 'doc_id', raw, doc_id, note)
            if note:
                notes.append(note)
            args['doc_id'] = doc_id or args['doc_id']
        if args.get('section_id'):   # тул `sections`: код раздела → doc_id узла Карты
            raw = str(args['section_id'])
            doc_id, note = self._resolve_id_arg(raw, want='section')
            self._log_id_arg(name, 'section_id', raw, doc_id, note)
            if note:
                notes.append(note)
            args['section_id'] = doc_id or args['section_id']
        for key, want in (('doc_ids', 'doc'), ('section_ids', 'section')):
            refs = args.get(key)
            if not isinstance(refs, list):
                continue
            resolved: list[str] = []
            for ref in refs:
                doc_id, note = self._resolve_id_arg(str(ref), want=want)
                self._log_id_arg(name, key, str(ref), doc_id, note)
                if note:
                    notes.append(note)
                elif doc_id:
                    resolved.append(doc_id)
            args[key] = resolved
        return args, notes

    @staticmethod
    def _log_id_arg(tool: str, param: str, raw: str, doc_id: str | None, note: str | None) -> None:
        """Что агент передал в идентификаторе и чем это кончилось.

        Единственное место, где видно СЫРОЙ аргумент модели. Без него доля испорченных кодов
        считается сверкой с корпусом руками, а разбор чужого случая невозможен: в остальных логах
        идентификатор уже развёрнут.
        """
        if note:
            logger.info('[ids] %s.%s=%r REFUSED: %s', tool, param, raw, note.split('.')[0])
        elif doc_id == raw:
            logger.info('[ids] %s.%s=%r (long id, passed through)', tool, param, raw)
        else:
            logger.info('[ids] %s.%s=%r resolved to %s', tool, param, raw, doc_id)

    # ── Tool execution ────────────────────────────────────────────────────────

    def _execute_tool(self, name: str, args: dict,
                      ctx: RequestContext = OPEN) -> tuple[str, list[dict]]:
        """Выполнить tool, вернуть (текстовый результат для LLM, список чанков).

        `ctx` — кто спрашивает (ADR-0034): едет до каждого инструмента и поискового вызова."""
        args, notes = self._normalize_tool_ids(name, args)
        # Идентификатор не развернулся: для get_doc это и есть весь результат (звать инструмент
        # незачем), для search — сужение потеряло часть скоупа, но искать по остальному надо.
        if notes and name == 'get_doc':
            return '\n'.join(notes) + self._ids_offered_hint(), []
        if name == 'search':
            text, chunks = self._tool_search(
                args['query'], args.get('limit'),
                args.get('section_ids'), args.get('doc_ids'),
                filters=args.get('filters'), ctx=ctx,
            )
            return ('\n'.join([*notes, '', text]) if notes else text), chunks
        elif name == 'find_section':
            return self._tool_find_section(args['query'], ctx)
        elif name == 'get_doc':
            return self._tool_get_doc(args['doc_id'], args['query'], ctx)
        # Инстанс-тулы из реестра (lookup/catalog/…) — handler из ToolSpec,
        # cfg инстанса передаётся в handler (у каждого lookup — свои doc_ids).
        inst = self._tool_instances.get(name)
        if inst is not None and inst[0].handler is not None:
            spec, cfg = inst
            text, chunks = spec.handler(self, cfg, args, ctx)
            return ('\n'.join([*notes, '', text]) if notes else text), chunks
        return f'Неизвестный инструмент: {name}', []

    # ── Прямой вызов инструмента (ADR-0036) ───────────────────────────────────

    # Что умеет прямой вызов. Не «любой инструмент агента»: инструменты агента печатают блок
    # `[N] Документ:` и ведут сквозную нумерацию цитат В СОСТОЯНИИ ЗАПРОСА (`_doc_numbering`), а
    # оно живёт на общем объекте — прямой вызов, пришедший посреди чужого ответа, сдвинул бы
    # тому номера ссылок. Поэтому сюда попадает только то, что отдаёт данные без этого состояния.
    DIRECT_TOOLS = ('search',)

    def _direct_tool(self, body: dict) -> str:
        """`body['direct_tool'] = {name, args}` → JSON-строка `{ok, tool, text, chunks}`.

        Тот же поиск и тот же `ctx` («кто спрашивает», ADR-0034), что у агента: прямой вызов не
        видит ничего сверх того, что увидел бы агент этого же человека. Ответ — всегда JSON,
        включая отказы: вызывающий — программа. `text` — пояснения (снятые фильтры, причина
        пустой выдачи), `chunks` — найденное как данные, с полными `doc_id`.

        `search`: `query` (обязателен), `limit`, `doc_ids`, `section_ids`, `filters` — как у
        инструмента агента, но идентификаторы только полные (короткие коды ADR-0025 — язык
        разговора с моделью, здесь её нет).

        LLM-реранкер по умолчанию ВЫКЛЮЧЕН, `rerank: true` — включить. Реранкер — модель агента
        движка; у прямого вызова читатель — внешний агент, обычно сильнее её, и вето слабой модели
        над находками для сильной — не фильтр, а потеря (замер 03.12: внутри записи реранкер отсёк
        всё там, где ответ был; плюс секунды на каждый поиск). Порядок — гибридного поиска.
        """
        def out(**kw) -> str:
            return json.dumps(kw, ensure_ascii=False, default=str)

        raw = body.get('direct_tool')
        name = str(raw.get('name') or '') if isinstance(raw, dict) else ''
        args = raw.get('args') if isinstance(raw, dict) else None
        if not name or not isinstance(args, dict):
            return out(ok=False, tool=name, error='direct_tool: нужны name и args')
        if name not in self.DIRECT_TOOLS or name not in (self._s.get('direct_tools') or []):
            return out(ok=False, tool=name, error=f'direct_tool: «{name}» не разрешён')
        query = str(args.get('query') or '').strip()
        if not query:
            return out(ok=False, tool=name, error='direct_tool: пустой query')
        try:
            ctx = self._request_context(body)
        except AccessRefused as exc:
            logger.warning('[access] direct_tool refused: %s', exc)
            return out(ok=False, tool=name, error='не подтверждено, кто спрашивает')
        logger.info('[direct] tool=%s asker=%s q=%r', name, ctx.asker or '-', query[:100])
        rerank = args.get('rerank') is True
        text, chunks = self._tool_search(
            query, args.get('limit'), args.get('section_ids'), args.get('doc_ids'),
            filters=args.get('filters'), ctx=ctx, render=False, rerank=rerank)
        return out(ok=True, tool=name, text=text, chunks=chunks)

    # ── Доступ (ADR-0034) ─────────────────────────────────────────────────────

    def _request_context(self, body: dict | None) -> RequestContext:
        return parse_asker(
            body,
            enabled=bool(self._s.get('access_enabled')),
            secret=self._s.get('access_key', ''),
            scope_fields=self._filter_fields().keys(),
            owner=getattr(self, '_rights_owner', None),
        )

    def _required(self, ctx: RequestContext) -> list:
        """Обязательные условия поиска этого запроса: доступ + фильтры, выбранные человеком.
        В условие доступа идут только принципалы, встречающиеся в метках индекса."""
        if not ctx.active:
            return []
        labels = self._run(self._searcher.label_values())
        return access_conditions(ctx.principals, labels) + scope_conditions(ctx.scope)

    def _live_allowed(self, ctx: RequestContext, doc_ids) -> set[str]:
        """Живая проверка у хозяина прав перед выдачей агенту. Копия прав в индексе может
        отставать (документ закрыли час назад) — хозяин нет. Без хозяина — все (метки индекса уже
        отфильтровали поиск)."""
        ids = {d for d in doc_ids if d}
        owner = getattr(self, '_rights_owner', None)
        if not ctx.active or owner is None or not ids:
            return ids
        allowed = owner.check(ctx.asker, ids)
        if allowed != ids:
            logger.info('[access] live check dropped %d of %d docs', len(ids - allowed), len(ids))
        return allowed

    def _doc_allowed(self, ctx: RequestContext, doc) -> bool:
        """Точечная выдача (документ по id): метка в индексе И живая проверка."""
        if doc is None:
            return False
        if not ctx.active:
            return True
        return visible(doc.payload, ctx.principals) and bool(self._live_allowed(ctx, [doc.id]))

    def _tool_lookup(self, doc_ids: list[str], query: str,
                     ctx: RequestContext = OPEN) -> tuple[str, list[dict]]:
        """`lookup`-тип: `_tool_get_doc` для каждого doc_id инстанса, мерджим
        результаты. Для одного doc_id — тождественно `_tool_get_doc`."""
        if not doc_ids:
            return 'Справочный инструмент не настроен (нет страниц).', []
        if len(doc_ids) == 1:
            return self._tool_get_doc(doc_ids[0], query, ctx)
        # Multi-doc: rerank каждый документ независимо, склеиваем top'ы.
        text_parts: list[str] = []
        all_chunks: list[dict] = []
        for did in doc_ids:
            text, chunks = self._tool_get_doc(did, query, ctx)
            if chunks:
                text_parts.append(text)
                all_chunks.extend(chunks)
        if not all_chunks:
            return (
                f'В справочных страницах ({len(doc_ids)} док.) нет релевантного '
                f'для запроса «{query}». Попробуй переформулировать.'
            ), []
        return '\n\n---\n\n'.join(text_parts), all_chunks

    def _tool_catalog(self, fields: list[str], ctx: RequestContext = OPEN) -> tuple[str, list[dict]]:
        """`catalog`-тип: полный структурный каталог документов корпуса. Агент сам
        считает агрегации по таблице — закрывает дыру RAG на «перечисли / сколько /
        где не было / самый частый». Чанков не возвращает (цитировать нечего).
        Доменный контекст (кто ведущие vs гости) живёт в ОПИСАНИИ тула, не в шапке."""
        rows = self._run(self._fetch_catalog_rows(fields, self._required(ctx)))
        ids = [r.pop('_id', '') for r in rows]
        if ctx.active and rows:
            allowed = self._live_allowed(ctx, ids)
            rows = [r for r, did in zip(rows, ids) if did in allowed]
        if not rows:
            return 'Каталог пуст (нет документов с метаданными).', []

        # Сортировка по конфигурируемым полям (в их порядке): числа — численно,
        # строки — лексикографически, None — в конец. Без доменных допущений.
        def _norm(v: Any) -> tuple:
            if v is None:
                return (2, 0, '')
            if isinstance(v, (int, float)):
                return (0, v, '')
            return (1, 0, str(v))

        rows.sort(key=lambda r: tuple(_norm(r.get(f)) for f in fields))

        def _fmt(field: str, v: Any) -> str:
            if v is None:
                return ''
            if isinstance(v, list):
                return ', '.join(str(x) for x in v)
            if field == 'date' and isinstance(v, str):
                return v[:10]  # ISO timestamp → YYYY-MM-DD
            return str(v)

        lines = [' | '.join(fields), ' | '.join('---' for _ in fields)]
        for r in rows:
            lines.append(' | '.join(_fmt(f, r.get(f)) for f in fields))
        head = f'Каталог корпуса — {len(rows)} записей.'
        return head + '\n\n' + '\n'.join(lines), []

    def _tool_sections(self, section_id: str, ctx: RequestContext = OPEN, *,
                       live: bool = False) -> tuple[str, list[dict]]:
        """`sections`-тип: описания разделов по запросу — узлы Карты знаний по одному.

        Без аргумента — перечень верхнеуровневых разделов (`brief` корней в порядке Карты);
        с `section_id` (уже развёрнут в doc_id в `_normalize_tool_ids`) — полный текст узла.
        Паритет с Картой в промпте: что в ней не напечатано, того тул не знает — никаких походов
        в docs-коллекцию. Карта строится из открытых всем документов (ADR-0034), поэтому `ctx`
        здесь ничего не фильтрует. Чанков нет — цитировать нечего."""
        nodes = self._run(self._searcher.fetch_km_nodes())
        if not nodes:
            return ('Описаний разделов нет: Карта знаний не построена. '
                    'Ищи через find_section/search.'), []
        if not section_id:
            top = min(int(n.get('depth', 1)) for n in nodes.values())
            roots = [n for n in nodes.values() if int(n.get('depth', 1)) == top]
            head = (f'Верхнеуровневые разделы базы знаний — {len(roots)}. '
                    'Подробнее о разделе и его подразделах: sections(section_id).')
            return head + '\n\n' + '\n\n'.join(
                (n.get('brief') or n['map_text']).strip() for n in roots), []
        node = nodes.get(section_id)
        if node is not None:
            logger.info('[sections] %s node chars=%d', self._code_of(section_id), len(node['map_text']))
            return node['map_text'].strip(), []
        code = self._code_of(section_id)
        if live:
            text = self._describe_doc_live(section_id, ctx)
            if text:
                logger.info('[sections] %s live chars=%d', code, len(text))
                return text, []
        logger.info('[sections] %s missing', code)
        return (f'Раздел {code} в Карте знаний не описан. '
                f'Ищи в нём напрямую: search(section_ids=[{code!r}]) или find_section.'), []

    def _describe_doc_live(self, doc_id: str, ctx: RequestContext) -> str:
        """Описание раздела/документа из docs-коллекции (режим `live` тула `sections`):
        заголовок + doc_summary + перечень детей «- Заголовок (код)». Детей не описываем —
        агент раскроет нужного тем же тулом (иначе у «Требований» с 183 детьми вышла бы простыня).
        ADR-0034: сам документ и каждый ребёнок проходят проверку доступа, как в get_doc."""
        tree, _ = self._run(self._searcher.build_doc_tree())
        children = list(tree.get(doc_id, []))
        briefs = self._run(self._searcher.fetch_doc_briefs([doc_id, *children]))
        own = briefs.get(doc_id)
        if own is None:
            return ''
        if ctx.active:
            allowed = self._live_allowed(ctx, [d for d in briefs if visible(briefs[d], ctx.principals)])
            if doc_id not in allowed:
                return ''
            children = [c for c in children if c in allowed]
        title = own.get('title') or self._get_doc_title(doc_id)
        parts = [f'## {title} ({self._code_of(doc_id)})', '']
        summary = (own.get('doc_summary') or '').strip()
        parts.append(summary or '(описания нет)')
        kids = [c for c in children if c in briefs]
        if kids:
            parts += ['', f'Подразделы ({len(kids)}) — раскрыть: sections(код); искать в них: search(section_ids=[код]):']
            parts += [f"- {briefs[c].get('title') or c} ({self._code_of(c)})" for c in kids]
        else:
            parts += ['', f'Подразделов нет — это страница-документ: читай get_doc({self._code_of(doc_id)!r}).']
        return '\n'.join(parts)

    async def _fetch_catalog_rows(self, fields: list[str], required: list | None = None) -> list[dict]:
        """Скан docs-коллекции → по строке (выбранные поля) на каждый
        НЕструктурный документ. Структурные folder-узлы пропускаем.

        with_payload — ТОЛЬКО нужные поля (+structural): полный payload включает
        text документа, на большом корпусе это сотни МБ на один вызов каталога."""
        rows: list[dict] = []
        offset = None
        while True:
            pts, offset = await self._qdrant.scroll(
                collection_name=self._s['docs_collection'],
                limit=256, offset=offset,
                # ADR-0034: доступ и фильтры человека — условием скролла, как у поиска.
                scroll_filter=Filter(must=required) if required else None,
                with_payload=[*fields, 'structural', 'id'], with_vectors=False,
            )
            for p in pts:
                pl = p.payload or {}
                if pl.get('structural'):
                    continue
                rows.append({**{f: pl.get(f) for f in fields}, '_id': pl.get('id', '')})
            if offset is None:
                break
        return rows

    def _tool_search(
        self,
        query: str,
        limit: int | None = None,
        section_ids: list[str] | None = None,
        doc_ids: list[str] | None = None,
        filters: dict | None = None,
        ctx: RequestContext = OPEN,
        render: bool = True,
        rerank: bool = True,
    ) -> tuple[str, list[dict]]:
        """`render=False` (прямой вызов, ADR-0036) — без блока `[N] Документ:`: текст несёт только
        пояснения (фильтры, пустая выдача), а нумерация цитат запроса-агента не трогается.
        `rerank=False` — без LLM-реранкера (прямой вызов по умолчанию)."""
        limit = min(limit or self._s['search_limit'], self._s['search_limit'])
        filters, filter_notes = self._check_filters(filters)
        # scope_active = есть какие-то фильтры от агента → не отрезаем supplementary
        # (descendants раздела естественно тянут привязанные тикеты).
        scope_active = bool(section_ids or doc_ids or filters)
        # Сужение агента (section_ids → раздел с потомками, doc_ids → точечно) уезжает в Qdrant
        # ТЕМ ЖЕ фильтром, что и `filters` (ADR-0028). ⚠️ До этого оно было пост-фильтром по
        # безфильтровому top-N: чанки нужного документа обязаны были сами попасть в общую
        # выборку, иначе сужение молча снималось и агент получал выдачу по всему корпусу — на
        # вопросе «про одну запись» это давало ответ из шести чужих документов. Индекс по
        # `doc_id` у коллекции чанков есть с рождения (каскадное удаление), цена нулевая.
        allowed_doc_ids: set[str] = set()
        if section_ids:
            allowed_doc_ids |= self._get_descendant_doc_ids(section_ids)
        if doc_ids:
            allowed_doc_ids |= set(doc_ids)
        query_filters = dict(filters)
        if allowed_doc_ids:
            query_filters['doc_id'] = sorted(allowed_doc_ids)
        logger.info(
            '[search] q=%r scope=%s section_ids=%d doc_ids=%d allowed_doc_ids=%d filters=%s limit=%d',
            query[:100], scope_active, len(section_ids or []), len(doc_ids or []),
            len(allowed_doc_ids), filters or {}, limit,
        )
        # `required` — только когда он есть: без доступа вызов `_search` остаётся прежним.
        required = self._required(ctx)
        chunks = self._search(query, limit, scope_active=scope_active, filters=query_filters,
                              **({'required': required} if required else {}))
        # ADR-0034: живая проверка у хозяина прав — копия прав в индексе могла отстать.
        if ctx.active and chunks:
            allowed = self._live_allowed(ctx, {c['doc_id'] for c in chunks})
            chunks = [c for c in chunks if c['doc_id'] in allowed]
        logger.info(
            '[search] retrieved %d chunks; by source_type=%s',
            len(chunks), _count_by(chunks, 'source_type'),
        )
        applied = '; '.join(f'{k}: {", ".join(v)}' for k, v in (filters or {}).items())
        # Фильтры, выбранные человеком на сайте: агент обязан видеть, что поиск ограничен НЕ им,
        # и не может его снять — за пределы выбранного не выходим.
        chosen = describe_scope(ctx.scope)
        if not chunks and chosen:
            return (f'Искал только в выбранном пользователем ({chosen}) — там ничего не нашлось. '
                    'Искать за пределами выбранного нельзя: так и ответь и предложи снять '
                    'ограничение на странице.'), []
        if not chunks:
            if allowed_doc_ids:
                # Фильтр по документу отдаёт ВСЕ его чанки, ранжированные запросом, — пусто
                # значит, таких документов в корпусе нет (обычно id собран по аналогии). К
                # поиску по всему корпусу НЕ откатываемся: агент не узнал бы, что его сужение
                # выброшено, и промах проявлялся бы не отказом, а ответом из чужих документов.
                return ('Сужение не дало ничего: ни один из переданных section_ids/doc_ids не '
                        'нашёлся в корпусе. Идентификаторы не собираются по аналогии: бери их из '
                        'выдачи find_section, search или каталога. Нужен поиск по всему корпусу — '
                        'позови search без section_ids/doc_ids.'), []
            if filters:
                return ('\n'.join([*filter_notes, f'Поиск с фильтром ({applied}) не дал результатов. '
                                  'Попробуй другую формулировку или сними фильтр.']).strip(), [])
            return 'Поиск не дал результатов. Попробуй другую формулировку.', []

        # LLM reranker — отфильтровать нерелевантные чанки. ⓘ Отката «на нефильтрованный
        # набор» больше нет: сужение применено в базе, другого набора не существует.
        rerank_in = len(chunks)
        reranked = self._rerank(query, chunks) if rerank else chunks
        logger.info(
            '[search] rerank: %d → %d (dropped %d, scoped=%s)',
            rerank_in, len(reranked), rerank_in - len(reranked), bool(allowed_doc_ids),
        )
        if not reranked:
            tail = f' Фильтр был: {applied} — возможно, стоит его снять.' if applied else ''
            return ('Поиск дал результаты, но ни один не оказался релевантным. '
                    'Попробуй другую формулировку.' + tail), []
        chunks = reranked

        # Группировка по документу для LLM — в порядке прихода из reranker
        # (LLM возвращает номера в порядке релевантности). Затем hard cap на
        # число уникальных документов: отсекаем хвост маложелательных.
        by_doc: dict[str, list[dict]] = {}
        for c in chunks:
            by_doc.setdefault(c['doc_id'], []).append(c)
        cap = self._s['unique_docs_cap']
        unique_pre_cap = len(by_doc)
        if cap > 0 and len(by_doc) > cap:
            kept_doc_ids = list(by_doc.keys())[:cap]
            by_doc = {did: by_doc[did] for did in kept_doc_ids}
            chunks = [c for c in chunks if c['doc_id'] in by_doc]
        logger.info(
            '[search] final: %d chunks, %d unique docs (cap=%d, pre=%d); by source_type=%s',
            len(chunks), len(by_doc), cap, unique_pre_cap,
            _count_by(chunks, 'source_type'),
        )
        if logger.isEnabledFor(logging.DEBUG):
            for i, (did, dcs) in enumerate(by_doc.items(), 1):
                logger.debug(
                    '[search]   [%d] %s (chunks=%d, source_type=%s, top_score=%.3f)',
                    i, did, len(dcs), dcs[0].get('source_type'), max(c['score'] for c in dcs),
                )

        block = self._render_chunks_block(chunks) if render else ''
        # Агент обязан ВИДЕТЬ, что фильтр применён (и какой): иначе он не отличит «в этой
        # категории про это не говорили» от «не нашлось вообще» — и не поймёт, почему выдача
        # уже, чем ожидал. Замечания о снятых фильтрах — тем же блоком, сверху.
        head = [*filter_notes]
        if chosen:
            head.append(f'Искал в выбранном пользователем: {chosen}.')
        if applied:
            head.append(f'Фильтр: {applied}.')
        if head:
            block = ('\n'.join(head) + '\n\n' + block).rstrip()
        return block, chunks

    # ── search filters ────────────────────────────────────────────────────────

    def _filter_fields(self) -> dict[str, dict]:
        return {f['field']: f for f in self._s.get('search_filters') or []}

    def _filter_values(self) -> dict[str, list[str]]:
        """Допустимые значения enum-полей — из коллекции документов, кэш searcher'а по TTL."""
        fields = [name for name, f in self._filter_fields().items() if f.get('enum', True)]
        if not fields:
            return {}
        try:
            return self._run(self._searcher.filter_values(fields))
        except Exception as exc:  # noqa: BLE001 — без значений инструмент остаётся строкой
            logger.warning('[search] filter values unavailable: %s', exc)
            return {}

    def _tools_for_request(self) -> list[dict]:
        """Схема инструментов для ЭТОГО запроса: у `search` параметр `filters` со свежими
        значениями. Без настроенных фильтров — схема как есть."""
        fields = self._filter_fields()
        if not fields:
            return self._tools
        values = self._filter_values()
        props: dict[str, dict] = {}
        for name, f in fields.items():
            item: dict = {'type': 'string'}
            vals = values.get(name) or []
            if f.get('enum', True) and vals and len(vals) <= int(f.get('max_values') or 60):
                item['enum'] = vals
            desc = f.get('description') or f'Значения поля «{name}»'
            if vals and 'enum' not in item:
                desc += f'. Примеры: {", ".join(vals[:8])}'
            props[name] = {'type': 'array', 'items': item, 'description': desc}
        filters_param = {
            'type': 'object',
            'description': (
                'Опционально: сузить поиск по полям записи — ТОЛЬКО когда поле названо в вопросе '
                '(год, раздел, категория, тема). Несколько значений одного поля — ИЛИ, разные поля — И. '
                'Без фильтра ищется весь корпус.'
            ),
            'properties': props,
            'additionalProperties': False,
        }
        out = []
        for tool in self._tools:
            if tool['function']['name'] != 'search':
                out.append(tool)
                continue
            tool = json.loads(json.dumps(tool))  # копия: шаблон параметров общий на реестр
            tool['function']['parameters']['properties']['filters'] = filters_param
            out.append(tool)
        return out

    def _check_filters(self, filters: dict | None) -> tuple[dict[str, list[str]], list[str]]:
        """Аргумент агента → чистый фильтр и замечания: незнакомое поле или значение снимается
        по-человечески («нет такого значения; есть: …»), остальной поиск идёт. Значение
        сверяется без учёта регистра — модель пишет как в вопросе, а не как в схеме."""
        fields = self._filter_fields()
        if not filters or not isinstance(filters, dict) or not fields:
            return {}, []
        known = self._filter_values()
        clean: dict[str, list[str]] = {}
        notes: list[str] = []
        for name, raw in filters.items():
            if name not in fields:
                notes.append(f'Фильтр «{name}» не поддерживается; доступны: {", ".join(fields)}.')
                continue
            wanted = [str(v).strip() for v in (raw if isinstance(raw, list) else [raw]) if str(v).strip()]
            if not wanted:
                continue
            allowed = known.get(name) or []
            if allowed:
                by_key = {v.lower(): v for v in allowed}
                good = [by_key[w.lower()] for w in wanted if w.lower() in by_key]
                bad = [w for w in wanted if w.lower() not in by_key]
                if bad:
                    notes.append(
                        f'У поля «{name}» нет значений: {", ".join(bad)}. Есть: {", ".join(allowed[:40])}'
                        + (' …' if len(allowed) > 40 else '') + '.'
                    )
                wanted = good
            if wanted:
                clean[name] = list(dict.fromkeys(wanted))
        return clean, notes

    def _auto_fetch_note(self) -> str:
        """Что сказать агенту о страницах, загруженных из ссылок в вопросе.

        Дефолт велит «доискать в базе вокруг» — верно для документного корпуса, где ссылка
        задаёт отправную точку. Корпус, где загруженный документ И ЕСТЬ предмет вопроса
        (вопрос про одну запись, режим «пересказать это»), пишет своё в
        `retrieval.prompts.auto_fetch_note` — иначе агент, выполняя дефолт, уходит в корпус за
        «контекстом вокруг» и приносит ответ из чужих документов. Пусто → дефолт байт в байт.
        """
        return (self._s.get('auto_fetch_note') or '').strip() or _AUTO_FETCH_NOTE

    def _render_chunks_block(self, chunks: list[dict], header: str | None = None,
                             with_context: bool = True) -> str:
        """Рендер retrieval-результата из чанков: группировка по документу,
        блок `[N] Документ:` + путь/мета + (контекст+текст) каждого чанка. Единый
        формат для search/get_doc/авто-fetch и для пере-рендера при бюджет-проходе.
        `header=None` → «Найдено N документов/фрагментов:»; явный header (в т.ч. '') перебивает.
        Аудио-момент (timestamp_citations + start_sec) → `[N] Выпуск · MM:SS · Спикер`.
        `[N]` стабильна (`_cite_register`). Строки не режутся.

        `with_context=False` — без строк `Контекст:`. Справка к чанку объясняет фрагмент,
        ВЫРВАННЫЙ из документа (search/get_doc); при чтении документа ЦЕЛИКОМ по порядку она
        только повторяет соседний текст другими словами. Замерено 15.09 на записи в 84 чанка:
        речь 22k токенов, справки 16k, экран 18k — справки съедали треть окна."""
        units: dict[str, dict] = {}   # ключ → {'meta':..., 'chunks':[...]}
        order_keys: list[str] = []
        for c in chunks:
            key, meta = self._citation_unit(c)
            if key not in units:
                units[key] = {'meta': meta, 'chunks': []}
                order_keys.append(key)
            units[key]['chunks'].append(c)
        # Показ идентификаторов агенту: 'grouped' (умолчание) | 'inline' | 'none'.
        mode = str(self._s.get('doc_ids_in_results') or 'grouped')
        # ⚠️ Порядок ПЕЧАТИ вычисляем ДО раздачи номеров. `grouped` печатает моменты по
        # документам, а `_cite_register` нумерует в порядке обхода — разойдясь, они дают блок
        # с номерами вразнобой («[1] [2] [3] [4] [6] [8] [5]…»), где номер под моментом уже
        # ничего не значит для читающей его модели. Стабильность номера между ходами при этом
        # сохраняется: она держится на ключе в `_cite_register`, а не на порядке обхода.
        order_keys = _print_order(order_keys, units, mode)
        parts = []
        has_moment = False
        docs_seen: dict[str, str] = {}      # doc_id → title, в порядке первого появления
        moment_text: dict[str, str] = {}    # ключ момента → его отрендеренный кусок (для grouped)
        for key in order_keys:
            meta = units[key]['meta']
            cs = units[key]['chunks']
            n = self._cite_register(key, meta)
            if meta.get('start_sec') is not None:
                # Аудио-момент: одна пронумерованная реплика «Выпуск · MM:SS · Спикер».
                has_moment = True
                doc_id = meta.get('doc_id') or key
                if doc_id not in docs_seen:
                    docs_seen[doc_id] = cs[0].get('title') or self._get_doc_title(doc_id)
                lines = [_moment_head(n, meta['label'], self._code_of(doc_id), mode)]
                ann_field = self._s.get('annotation_field')
                for c in cs:
                    if with_context and c.get('context'):
                        lines.append(f'Контекст: {c["context"]}')
                    # ADR-0027: экран (и указания докладчика на него) — ПЕРЕД речью: сцена, потом
                    # слова; род и время в подписи, чтобы агент не выдавал окно программы за тезис.
                    if ann_field and c.get(ann_field):
                        lines += [_annotation_line(self._s.get('annotation_label', ''), it)
                                  for it in c[ann_field]]
                    lines.append(c.get('text', ''))
                block = '\n'.join(lines)
                moment_text[key] = block
                parts.append(block)
                continue
            # Документ (прежнее поведение): [N] Документ: title + путь/мета + чанки.
            cs = sorted(cs, key=lambda x: x.get('order', 0))
            path = cs[0].get('path')
            path_display = ' | '.join(path) if path else key
            # title из чанка (live-fetch доки не в индексе → _get_doc_title их не знает)
            title = cs[0].get('title') or self._get_doc_title(key)
            lines = [f'[{n}] Документ: {title}', f'Путь: {path_display}']
            updated_at = cs[0].get('updated_at', '')
            if updated_at:
                lines.append(f'Обновлён: {updated_at}')
            url = cs[0].get('url')
            if url:
                lines.append(f'URL: {url}')
            lines.append('')
            for c in cs:
                if with_context and c.get('context'):
                    lines.append(f'Контекст: {c["context"]}')
                lines.append(c.get('text', ''))
                lines.append('')
            parts.append('\n'.join(lines))
        # `grouped`: моменты уже идут по документам (`_print_order`), осталось надеть шапки.
        # Только когда блок целиком из моментов: смешанную выдачу (моменты + документы)
        # перестраивать нельзя, там порядок несёт релевантность.
        if mode == 'grouped' and has_moment and len(moment_text) == len(order_keys):
            parts = []
            for doc_id, keys in _group_by_doc(order_keys, units):
                title = docs_seen.get(doc_id) or ''
                # ⚠️ Идентификатор ОТДЕЛЬНОЙ строкой с ключом, а не в скобках после заголовка.
                # Замерено на живом прогоне: из формы «Документ: Заголовок (id: …)» модель
                # копировала в get_doc ВСЮ строку целиком — заголовок вместе со скобкой, — и
                # документ не находился. Форма «ключ: значение» на своей строке повторяет то,
                # как выводится «Путь:» в документной ветке, и не склеивается.
                code = self._code_of(doc_id)
                head = f'Документ: {title}\nid: {code}' if title else f'id: {code}'
                parts.append('\n\n'.join([head, *[moment_text[k] for k in keys]]))
        if header is None:
            if has_moment:
                header = f'Найдено {_plural(len(order_keys), "фрагмент", "фрагмента", "фрагментов")}:'
            else:
                header = f'Найдено {_plural(len(order_keys), "документ", "документа", "документов")}:'
        prefix = (header + '\n\n') if header else ''
        body = prefix + '\n\n---\n\n'.join(parts)
        return body

    # ── Section-level retrieval (find_section) ────────────────────────────────

    def _tool_find_section(self, query: str, ctx: RequestContext = OPEN) -> tuple[str, list[dict]]:
        """Найти релевантные РАЗДЕЛЫ документации для запроса.

        Вся retrieval-логика (RRF по docs + vote counting + adaptive descent +
        top-K safety + enrichment) живёт в `morag.retrieval.find_section`.
        Pipeline только форматирует SectionResult как markdown для LLM-агента.
        """
        logger.info('[find_section] q=%r', query[:100])
        required = self._required(ctx)
        result = self._run(find_section(query, self._searcher, self._find_section_config,
                                        **({'required': required} if required else {})))
        if ctx.active:
            # Живая проверка документов выдачи (разделы-папки — без содержимого, им не нужна).
            doc_ids = {e.section_id for e in result.refined if e.kind == 'doc'}
            doc_ids |= {d.doc_id for d in result.extra_docs}
            allowed = self._live_allowed(ctx, doc_ids)
            result.refined = [e for e in result.refined if e.kind != 'doc' or e.section_id in allowed]
            result.extra_docs = [d for d in result.extra_docs if d.doc_id in allowed]
            result.doc_ids = [d for d in result.doc_ids if d in allowed]
        if result.error == 'no_docs':
            logger.info('[find_section] no_docs')
            return 'Не удалось найти релевантные документы для определения разделов.', []
        if result.error == 'no_sections' or not (result.refined or result.extra_docs):
            logger.info('[find_section] no_sections')
            return (
                'Не удалось определить разделы для запроса. '
                'Используй обычный search() без section_ids.'
            ), []
        logger.info(
            '[find_section] sections=%d extras=%d → section_ids=%s doc_ids=%s',
            len(result.section_ids), len(result.extra_docs),
            result.section_ids[:5], result.doc_ids[:5],
        )
        if logger.isEnabledFor(logging.DEBUG):
            for e in result.refined:
                logger.debug(
                    '[find_section]   refined: kind=%s id=%s votes=%d title=%r',
                    e.kind, e.section_id, e.votes, e.title[:60],
                )
            for d in result.extra_docs:
                logger.debug(
                    '[find_section]   extra:   id=%s score=%.3f title=%r',
                    d.doc_id, d.score, d.title[:60],
                )

        lines = [f'Релевантные разделы (топ-{len(result.refined)}):']
        for i, e in enumerate(result.refined, 1):
            type_label = 'раздел рекурсивно' if e.kind == 'section' else 'страница точечно'
            lines.append(
                f'[{i}] {e.title} ({type_label}, id={self._code_of(e.section_id)}, '
                f'{e.votes} dom doc(s))'
            )
            if e.summary:
                snippet = (e.summary[:300] + '…') if len(e.summary) > 300 else e.summary
                lines.append(f'    {snippet}')

        if result.extra_docs:
            lines.append('')
            lines.append('Дополнительно — топ-документы по прямому score (страховка):')
            for i, d in enumerate(result.extra_docs, 1):
                lines.append(
                    f'[T{i}] {d.title} (страница точечно, id={self._code_of(d.doc_id)}, '
                    f'score={d.score:.3f})'
                )
                if d.summary:
                    snippet = (d.summary[:300] + '…') if len(d.summary) > 300 else d.summary
                    lines.append(f'    {snippet}')

        lines.append('')
        call_parts = ['search(query="..."']
        if result.section_ids:
            codes = [self._code_of(s) for s in result.section_ids]
            call_parts.append(f'section_ids={json.dumps(codes, ensure_ascii=False)}')
        if result.doc_ids:
            codes = [self._code_of(d) for d in result.doc_ids]
            call_parts.append(f'doc_ids={json.dumps(codes, ensure_ascii=False)}')
        lines.append('Готово к использованию: ' + ', '.join(call_parts) + ')')
        return '\n'.join(lines), []

    # ── Get-doc (один документ с rerank по чанкам) ────────────────────────────

    def _count_tokens(self, text: str) -> int:
        tc = getattr(self, '_token_counter', None)
        if tc is None:
            from morag.indexing.token_counter import TiktokenCounter
            tc = self._token_counter = TiktokenCounter()
        return tc.count(text or '')

    def _budget_agent_context(self, agent_messages: list[dict]) -> None:
        """Удержать накопленные retrieval-результаты (search + get_doc) в окне агента.

        RRF-фьюз чанков по всем поискам (`score = Σ 1/(K+rank)`), дедуп по `chunk_id`
        (чанк владеется ПЕРВЫМ поиском, где появился — текст показывается один раз),
        набор ЦЕЛЫМИ чанками по убыванию fused-score под бюджет, пере-рендер
        retrieval tool-сообщений из выживших. Строки НЕ режутся (как reranker._fit_to_budget).
        Свежесть как фактор — отложена (TODO «избирательная свежесть»)."""
        entries = self._retrieval_entries
        if not entries:
            return
        ctx = self._s.get('agent_context_window') or 32768
        output_reserve = max(
            self._s.get('agent_max_tokens') or 0,
            self._s.get('agent_answer_max_tokens') or 0,
            4096,
        )
        safety = 3000  # citation-таблица + финальная инструкция + chat-overhead

        # 1) RRF-пул + ownership (первый поиск владеет чанком — дедуп)
        K = 60
        pool: dict[str, dict] = {}
        for ei, entry in enumerate(entries):
            for rank, c in enumerate(entry['chunks']):
                cid = c.get('chunk_id') or f'_nocid:{ei}:{rank}'
                p = pool.get(cid)
                if p is None:
                    p = pool[cid] = {'chunk': c, 'score': 0.0, 'owner': ei}
                p['score'] += 1.0 / (K + rank)

        # 2) бюджет на retrieval-контент = окно − (не-retrieval сообщения) − ответ − safety
        entry_ids = {e['tool_call_id'] for e in entries}
        nonretrieval = sum(
            self._count_tokens(m.get('content') or '')
            for m in agent_messages
            if not (m.get('role') == 'tool' and m.get('tool_call_id') in entry_ids)
        )
        budget = ctx - nonretrieval - output_reserve - safety

        # 3) набор целыми чанками по убыванию fused-score
        survivors: dict[int, list[dict]] = {}
        used = 0
        for p in sorted(pool.values(), key=lambda x: x['score'], reverse=True):
            c = p['chunk']
            # +60 — шапка единицы («[N] метка», разделители). При `inline` к шапке
            # добавляется идентификатор документа: длинный prefixed id с двоеточиями и
            # дефисами токенизируется дробно, поэтому закладываем ещё 20. Без этого
            # расчёт занижен на каждой единице, а единиц в аудио-выдаче десятки.
            overhead = 60 + (20 if self._s.get('doc_ids_in_results') == 'inline' else 0)
            cost = self._count_tokens(
                (c.get('context') or '') + '\n' + (c.get('text') or '')) + overhead
            if survivors and used + cost > budget:
                continue  # целый чанк не лезет — пропускаем (но ≥1 чанк всегда оставляем)
            survivors.setdefault(p['owner'], []).append(c)
            used += cost

        # 4) пере-рендер каждого retrieval tool-сообщения из выживших owned-чанков
        id_to_msg = {
            m.get('tool_call_id'): m for m in agent_messages if m.get('role') == 'tool'
        }
        dropped = 0
        # ⚠️ Что осталось в диалоге ХОТЬ ГДЕ-ТО. Дедуп между сообщениями — не потеря: чанк
        # показывается один раз, под первым поиском, где встретился. Потеря — это вытеснение по
        # бюджету, когда чанка не осталось нигде.
        kept_chunk_ids = {
            c.get('chunk_id') for surv in survivors.values() for c in surv
        }
        for ei, entry in enumerate(entries):
            msg = id_to_msg.get(entry['tool_call_id'])
            if msg is None:
                continue
            surv = survivors.get(ei, [])
            dropped += len(entry['chunks']) - len(surv)
            if any(c.get('chunk_id') not in kept_chunk_ids for c in entry['chunks']):
                # ⚠️ Помечаем результаты, у которых часть чанков ВЫТЕСНЕНА из диалога. Это нужно
                # гейту против зацикливания: он отказывает в повторе словами «результат выше в
                # диалоге», а после вытеснения выше лежит неполный блок — отказ стал бы враньём.
                # Повтор такого вызова законен: агент возвращает то, что у него забрали.
                self._shrunk_tool_calls.add(entry['tool_call_id'])
            if surv:
                msg['content'] = self._render_chunks_block(surv)
            else:
                msg['content'] = (
                    # ⚠️ Формулировка намеренно не «нерелевантные»: бюджет о релевантности не
                    # судит вовсе. Он наследует порядок, выданный реранкером в момент поиска, и
                    # складывает позиции по RRF. Сказать агенту «нерелевантно» значило бы приписать
                    # решение тому, кто его не принимал.
                    '(фрагменты этого поиска не поместились в контекст: по сумме мест в выдачах '
                    'они оказались ниже других — см. остальные результаты поиска)'
                )
        if dropped:
            # ⚠️ `dropped` суммирует потери ПО СООБЩЕНИЯМ и включает дедуп между ними (чанк
            # принадлежит первому поиску, где встретился). Поэтому «kept = pool − dropped» врало и
            # уходило в минус — замерено −15 и −16 на живом прогоне. Считаем выживших напрямую.
            kept = sum(len(v) for v in survivors.values())
            logger.info(
                '[ctx-budget] pool=%d chunks, kept=%d, dropped=%d incl. cross-message dedup '
                '(budget=%d, used=%d tokens)',
                len(pool), kept, dropped, budget, used,
            )

    def _tool_get_doc(self, doc_id: str, query: str,
                      ctx: RequestContext = OPEN) -> tuple[str, list[dict]]:
        """Получить релевантные фрагменты одного документа.

        Алгоритм:
        1. Подтянуть метаданные документа (title, path, url).
        2. Lite-чанки документа: только {order, text}, без context/path.
        3. DocReranker батчами выбирает релевантные order'ы.
        4. Полные чанки этих order'ов из БД.
        5. Форматирование как обычный search-результат для агента.
        """
        # Оба идентификатора: код — то, что видел и передал агент, длинный id — то, что
        # ищется в базе. По одному длинному непонятно, что именно пришло от модели.
        logger.info(
            '[get_doc] code=%s doc_id=%s q=%r', self._code_of(doc_id), doc_id, query[:80],
        )
        # 1. Метаданные документа
        doc = self._run(self._doc_repo.get_by_id(doc_id))
        # ADR-0034: закрытое неотличимо от несуществующего — тот же отказ.
        if doc is not None and not self._doc_allowed(ctx, doc):
            logger.info('[get_doc] %s — closed for asker, answered as missing', doc_id)
            doc = None
        if doc is None:
            # ⚠️ Говорим не только «нет», но и ЧТО ДЕЛАТЬ. Замерено на живом корпусе: получив
            # голое «не найден», агент звал тот же несуществующий id трижды подряд, переставляя
            # в нём слова, — он пытался угадать документ, которого не было в выдаче, и подсказки
            # к восстановлению у него не было.
            # ⚠️⚠️ Одного объяснения мало. Замерено 10.09 после того, как id появился в выдаче
            # search: агент перестал ВЫДУМЫВАТЬ идентификаторы, но начал их ИСКАЖАТЬ при
            # переписывании — из длинного транслитерированного пути выпадают буквы, — и на
            # отказ звал тот же испорченный id четыре раза подряд. Он не знает, что опечатался.
            # Поэтому перечисляем идентификаторы, КОТОРЫЕ УЖЕ БЫЛИ ОТДАНЫ в этом ходе: это не
            # догадка по похожести (её мы намеренно не делаем), а эхо собственной выдачи.
            return (
                f'Документ {self._code_of(doc_id)} не найден. Идентификаторы не собираются по аналогии из '
                'заголовка или пути и не пишутся по памяти: бери их из выдачи find_section либо '
                'из строки «id:» в результатах search и копируй дословно, целиком.'
                + self._ids_offered_hint() +
                '\nЕсли нужного документа в выдаче не было — сделай search по его теме.'
            ), []

        # 2. Lite-чанки (без context, в порядке order)
        lite = self._run(self._searcher.fetch_doc_chunks_lite(doc_id))
        if not lite:
            return f'У документа {self._code_of(doc_id)} нет проиндексированных чанков.', []
        logger.info('[get_doc] lite chunks=%d', len(lite))

        # 3. DocReranker
        useful_orders = self._run(
            self._doc_reranker.rerank(query, doc.path, lite),
        )
        if not useful_orders:
            return (
                f'Документ найден ({doc.title or self._code_of(doc_id)}), '
                f'но ни один из {len(lite)} фрагментов не релевантен запросу. '
                'Попробуй другой документ или search() без doc_ids.'
            ), []
        logger.info('[get_doc] reranker kept orders=%d/%d', len(useful_orders), len(lite))

        # 4. Полные чанки для выбранных order'ов
        full_chunks = self._run(
            self._searcher.fetch_chunks_by_orders(doc_id, useful_orders),
        )

        # 5. Формат как search-результат (с глобальной нумерацией документов)
        code = self._code_of(doc_id)
        # ⚠️⚠️ При включённых моментах рендерим ТЕМ ЖЕ блоком, что и search. Иначе нумерация
        # расходится с цитатами: этот метод регистрировал ДОКУМЕНТНЫЙ ключ и печатал «[N] Документ:»
        # с фрагментами «[order=…]», а события цитат ключуют те же чанки как МОМЕНТЫ — номера у них
        # не оказывалось, `citation_number` уходил пустым, и клиент нумеровал карточки сам. То есть
        # номер, который агент видел, карточки не имел, а карточки получали номера, которых агент
        # не видел. Замерено на живых прогонах (ADR-0025).
        # ⓘ Документные корпуса не затронуты: ветка ниже прежняя, гарантия ADR-0015 держится на
        # том же флаге.
        moments = (
            bool(self._s.get('timestamp_citations'))
            and bool(full_chunks)
            and all(c.get('start_sec') is not None for c in full_chunks)
        )
        if moments:
            return self._render_chunks_block(
                full_chunks,
                header=f'Релевантных фрагментов: {len(full_chunks)} из {len(lite)}',
            ), full_chunks
        n = self._global_doc_id(doc_id)
        path_display = ' | '.join(doc.path) if doc.path else code
        lines = [f'[{n}] Документ: {doc.title or code} (id: {code})',
                 f'Путь: {path_display}']
        if doc.updated_at:
            lines.append(f'Обновлён: {doc.updated_at.isoformat()}')
        if doc.url:
            lines.append(f'URL: {doc.url}')
        lines.append(f'Релевантных фрагментов: {len(full_chunks)} из {len(lite)}')
        lines.append('')
        for c in full_chunks:
            order = c.get('order', 0)
            context = c.get('context', '')
            lines.append(f'[order={order}]')
            if context:
                lines.append(f'Контекст: {context}')
            lines.append(c.get('text', ''))
            lines.append('')
        return '\n'.join(lines), full_chunks

    def _source_host_map(self) -> dict:
        """host (из `url` источника) → (kind, name) для confluence/jira источников.
        Резолв URL → инстанс по хосту (надёжнее угадывания имени; multi-instance-safe)."""
        from urllib.parse import urlparse
        out: dict[str, tuple[str, str]] = {}
        for s in (self._config.sources if self._config else []):
            kind = getattr(s, 'kind', '')
            url = getattr(s, 'url', None)
            if kind in ('confluence', 'jira') and url:
                host = urlparse(url if '://' in url else 'https://' + url).netloc
                if host:
                    out[host] = (kind, getattr(s, 'name', ''))
        return out

    def _resolve_ref(self, ref: str) -> str | None:
        """Ссылка/ID → `doc_id` (`kind:name:external_id`) или None если не наш/не распознан.

        Поддержка: готовый doc_id; полный URL (хост матчится против `url` источников
        конфига → инстанс, pageId из query/пути); голый числовой ID (только при ровно
        одном confluence-источнике — иначе неоднозначно)."""
        ref = (ref or '').strip()
        if not ref:
            return None
        parts = ref.split(':')
        if len(parts) >= 3 and parts[0] in ('confluence', 'jira', 'local'):
            return ref  # уже doc_id
        if '/' in ref or '://' in ref:
            from urllib.parse import urlparse
            u = urlparse(ref if '://' in ref else 'https://' + ref)
            inst = self._source_host_map().get(u.netloc)
            if inst is None:
                return None  # не наш хост
            kind, name = inst
            if kind == 'jira':
                # Jira-ключ (PROJ-123), не числовой pageId
                m = re.search(r'/browse/([A-Z][A-Z0-9]+-\d+)', ref) or re.search(r'([A-Z][A-Z0-9]+-\d+)', ref)
            else:
                m = re.search(r'pageId=(\d+)', ref) or re.search(r'/(\d{4,})(?:[/?#]|$)', ref)
            if not m:
                return None
            return f'{kind}:{name}:{m.group(1)}'
        if ref.isdigit():
            confs = [s for s in (self._config.sources if self._config else [])
                     if getattr(s, 'kind', '') == 'confluence']
            if len(confs) == 1:
                return f'confluence:{getattr(confs[0], "name", "")}:{ref}'
        return None

    def _fetch_page_live(self, kind: str, name: str, external_id: str) -> dict | None:
        """Live-fetch непроиндексированной страницы через control-plane индексера:
        `POST /control/fetch-page` → markdown. Graceful None если индексер недоступен /
        страница не найдена. URL из env `MORAG_INDEXER_URL` (как у консоли)."""
        base = os.getenv('MORAG_INDEXER_URL', 'http://morag-indexer:9090').rstrip('/')
        try:
            r = httpx.post(
                base + '/control/fetch-page',
                json={'kind': kind, 'name': name, 'external_id': external_id},
                timeout=float(self._s.get('http_timeout') or 120),
            )
        except Exception as e:  # noqa: BLE001 — индексер недоступен → graceful
            logger.warning('[auto-fetch] live-fetch %s:%s:%s — connection error: %s',
                           kind, name, external_id, e)
            return None
        if r.status_code != 200:
            logger.info('[auto-fetch] live-fetch %s:%s:%s → HTTP %d',
                        kind, name, external_id, r.status_code)
            return None
        try:
            return r.json()
        except Exception:  # noqa: BLE001
            return None

    _REF_RE = re.compile(r'https?://[^\s<>"\')\]]+')
    _DOCID_RE = re.compile(r'\b(?:confluence|jira|local):[a-z0-9_-]+:[^\s<>"\')\]]+')
    # Идентификатор В КАВЫЧКАХ может содержать пробелы: у локального источника id — это путь
    # файла, а каталоги называют по-человечески («Python 2023»). Голый регэксп выше обрывает
    # такой id на пробеле, и автозагрузка молча грузит несуществующий документ — замерено на
    # корпусе расшифровок: у 72 записей курсов из 190 автозагрузка не срабатывала вовсе.
    _DOCID_QUOTED_RE = re.compile(r'["«]((?:confluence|jira|local):[a-z0-9_-]+:[^"«»<>]+)["»]')

    def _extract_refs(self, text: str) -> list[str]:
        """Вычленить из текста вопроса ссылки/doc_id, КОТОРЫЕ резолвятся в источник
        из конфига (требование #1: качаем только наши источники). Уникальные, в
        порядке появления. Не-наши URL и произвольные числа игнорируются молча."""
        if not text:
            return []
        # Кавычечная форма — первой: голый регэксп на том же тексте даст ОБРУБОК до пробела, и
        # его надо узнать как префикс уже найденного, а не грузить как второй документ.
        cands = (self._DOCID_QUOTED_RE.findall(text) + self._REF_RE.findall(text)
                 + self._DOCID_RE.findall(text))
        out: list[str] = []
        seen: set[str] = set()
        for c in cands:
            c = c.rstrip('.,;')  # хвостовая пунктуация предложения
            if c in seen or any(full != c and full.startswith(c) for full in seen):
                continue
            if self._resolve_ref(c) is not None:  # только источники из конфига
                seen.add(c)
                out.append(c)
        return out

    def _auto_fetch_budget(self, agent_messages: list[dict]) -> int:
        """Сколько токенов автозагрузка может занять в окне агента.

        ⚠️ Раньше — 60 % окна вслепую. Но окно делят ещё системный промпт (у корпуса с картой —
        4-7k), ИСТОРИЯ диалога и резерв на ответ, и на втором вопросе разговора о длинной записи
        промпт выходил за окно: vLLM отвечал 400 «maximum context length», агент отдавал
        «связь с LLM сорвалась» (замерено 15.09 на записи в 78k токенов: первый вопрос проходил,
        второй с историей — нет). Считаем от свободного места; потолок 60 % оставлен как
        верхняя граница — документ не должен вытеснять всё остальное и на пустой истории.
        """
        ctx = self._s.get('agent_context_window') or 32768
        taken = sum(self._count_tokens(m.get('content') or '') for m in agent_messages)
        output_reserve = max(self._s.get('agent_max_tokens') or 0, 4096)
        safety = 3000  # таблица цитат, финальная инструкция, служебные обёртки
        free = ctx - taken - output_reserve - safety
        budget = max(0, min(int(ctx * 0.6), free))
        logger.info('[auto-fetch] budget=%d (window=%d, taken=%d in %d msgs, reserve=%d, safety=%d)',
                    budget, ctx, taken, len(agent_messages), output_reserve, safety)
        return budget

    def _fetch_refs(self, refs: list[str] | str, budget: int | None = None,
                    ctx: RequestContext = OPEN) -> dict:
        """Резолв + загрузка набора ссылок ЦЕЛИКОМ (по URL/ID, только config-источники).
        Движок авто-fetch ссылок из вопроса (детерминированно в `pipe()`) — возвращает
        структурно, чтобы вызыватель сам оформил статус/контекст:
          {chunks, loaded:[title], not_resolved:[ref], not_indexed:[ref], not_fit:[title]}.
        В индексе → все чанки дока по order; нет в индексе → live-fetch через индексер
        (Фаза 2). Кап ≈ 60% окна агента; не влезшие документы — в `not_fit`."""
        # grok иногда шлёт массив как JSON-СТРОКУ ("[\"url\", ...]") или одну ссылку
        # строкой/через перенос — нормализуем в list[str], иначе итерируем по символам.
        if isinstance(refs, str):
            try:
                parsed = json.loads(refs)
                refs = parsed if isinstance(parsed, list) else [refs]
            except Exception:  # noqa: BLE001
                refs = [r.strip() for r in re.split(r'[\s,]+', refs) if r.strip()]
        refs = [str(r).strip() for r in (refs or []) if str(r).strip()]
        read_budget = budget if budget is not None else int((self._s.get('agent_context_window') or 32768) * 0.6)
        fitted_chunks: list[dict] = []
        loaded: list[str] = []
        not_resolved: list[str] = []
        not_indexed: list[str] = []
        not_fit: list[str] = []
        partial: list[str] = []  # загружен не целиком — обрезан по чанкам под бюджет
        from_index: list[str] = []  # live-fetch не отдал → отдали индекс (может быть не свежим)
        used = 0
        for ref in refs:
            doc_id = self._resolve_ref(ref)
            if doc_id is None:
                not_resolved.append(ref)
                continue
            # СНАЧАЛА live-fetch — явная ссылка должна быть максимально СВЕЖЕЙ (индексная
            # версия устаревает: cron индексит редко). Индекс — только fallback ниже.
            kind, name, ext = (doc_id.split(':', 2) + ['', '', ''])[:3]
            # ADR-0034: у живой загрузки нет метки доступа — при включённом доступе не зовём.
            live = None if ctx.active else self._fetch_page_live(kind, name, ext)
            if live and live.get('text'):
                title = live.get('title') or doc_id
                self._live_titles[doc_id] = title  # цитаты/статус берут имя отсюда
                chunks = [{
                    'doc_id': doc_id, 'order': 0, 'text': live['text'],
                    'chunk_id': f'live:{doc_id}', 'title': title, 'path': [title],
                    'updated_at': live.get('updated_at') or '', 'context': '',
                    'url': live.get('url'),
                }]
            else:
                # live-fetch не отдал (индексер рестартует / API моргнул) → FALLBACK на
                # индекс, если страница там есть: не свежая, но лучше «не удалось».
                doc = self._run(self._doc_repo.get_by_id(doc_id))
                if doc is None or not self._doc_allowed(ctx, doc):
                    not_indexed.append(ref)  # закрытое — как несуществующее
                    continue
                lite = self._run(self._searcher.fetch_doc_chunks_lite(doc_id))
                orders = [c['order'] for c in lite]
                chunks = (self._run(self._searcher.fetch_chunks_by_orders(doc_id, orders))
                          if orders else [])
                title = self._get_doc_title(doc_id) or doc_id
                from_index.append(title)
            if not chunks:
                not_indexed.append(ref)
                continue
            cost = self._count_tokens(self._render_chunks_block(chunks, header='', with_context=False))
            if used + cost > read_budget:
                # Целиком не лезет. Первый документ — режем по чанкам ДО бюджета, а не выбрасываем:
                # вопрос про одну запись без самой записи — это ответ из ничего. Хвост агент дочитает
                # search'ем внутри документа; в статус уходит «загружено не целиком».
                if fitted_chunks:
                    not_fit.append(title)
                    continue
                kept: list[dict] = []
                for c in chunks:
                    one = self._count_tokens(self._render_chunks_block([c], header='', with_context=False))
                    if kept and used + one > read_budget:
                        break
                    kept.append(c)
                    used += one
                fitted_chunks.extend(kept)
                loaded.append(f'{title} (не целиком: {len(kept)} фрагментов из {len(chunks)})')
                partial.append(title)
                continue
            fitted_chunks.extend(chunks)
            used += cost
            loaded.append(title)
        return {
            'chunks': fitted_chunks, 'loaded': loaded, 'not_resolved': not_resolved,
            'not_indexed': not_indexed, 'not_fit': not_fit, 'from_index': from_index,
            'partial': partial,
        }

    # ── Reranker ──────────────────────────────────────────────────────────────

    def _rerank(self, query: str, chunks: list[dict]) -> list[dict]:
        """Тонкая обёртка над LLMReranker (sync↔async через self._run)."""
        return self._run(self._reranker.rerank(query, chunks))

    # ── LLM calls ─────────────────────────────────────────────────────────────

    def _llm_call_with_tools(self, messages: list[dict]) -> dict:
        """LLM call с function-calling tools. Non-streaming, retry/429 в SDK.

        enable_thinking=False всегда (default клиента) — для агентского цикла
        (search/find_section decisions) thinking не нужен.
        """
        return self._run(self._llm_agent.complete_with_tools(
            messages,
            tools=self._tools_for_request(),
            params=GenerationParams(
                temperature=self._s['agent_temperature'],
                top_p=self._s['agent_top_p'],
                top_k=self._s['agent_top_k'],
                presence_penalty=self._s['agent_presence_penalty'],
            ),
            max_tokens=self._s['agent_max_tokens'],
        ))

    def _stream_final(self, messages: list[dict]) -> Generator:
        """Streaming финального ответа через LLMClient (AsyncOpenAI).

        SDK сам ретраит connect-errors и 429/5xx через `max_retries`.
        Mid-stream обрыв (после установления соединения) не ретраится — LLM
        generation не идемпотентна. На такой обрыв выдаём graceful-сообщение.

        Sync↔async мост: `pipe()` синхронный (OWUI Pipelines требование),
        async-итератор stream_complete преобразуем пошагово через
        `self._loop.run_until_complete(agen.__anext__())`.
        """
        # Явная таблица [N] → документ для цитирования. _doc_numbering сбрасывается
        # per-pipe() (только документы ЭТОГО вопроса), поэтому агенту не нужно
        # вспоминать номера из прошлых ходов — он видит точное соответствие здесь.
        # Это убирает и ложные цитаты, и трение в reasoning (раньше инструкция была
        # самопротиворечива: «[N] с ЭТОГО хода» при отсутствии tool-вызовов на финале).
        sources = sorted(self._doc_numbering.items(), key=lambda kv: kv[1])
        citation_table = '\n'.join(f'[{n}] {self._cite_label(key)}' for key, n in sources)
        if citation_table and self._s.get('timestamp_citations'):
            cite_block = (
                'Источники, найденные по этому вопросу (выпуск · тайм-код · спикер) — '
                'цитируй ТОЛЬКО по этим номерам:\n'
                f'{citation_table}\n'
                '- Вставляй номер источника в формате [N], беря N из списка выше — это '
                'конкретный момент записи, откуда взято. Несколько — перечисляй подряд: [1][3]. '
                'НЕ придумывай номера и не ссылайся на источники не из этого списка.\n'
            )
        elif citation_table:
            cite_block = (
                'Документы, найденные по этому вопросу — цитируй ТОЛЬКО по этим номерам:\n'
                f'{citation_table}\n'
                '- Вставляй номер документа-источника в формате [N], беря N из списка выше — '
                'это документ, откуда взят факт. Несколько источников — перечисляй подряд: [1][3]. '
                'НЕ придумывай номера и не ссылайся на документы не из этого списка.\n'
            )
        else:
            # Источников в этом ходе нет (ответ из истории диалога / без ретрива) —
            # явно запрещаем номера-сноски: UI рендерит [N] в чипы только при
            # citation-событиях этого хода, иначе агент мимикрирует под прошлые
            # ходы и вставляет мёртвые [1][2] плоским текстом.
            cite_block = (
                'В этом ходе инструменты не вернули источников — НЕ вставляй '
                'номера-сноски [N] в ответ.\n'
            )
        # Оверрайд финальной инструкции (retrieval.prompts.final_instructions):
        # доменные требования к финальному ответу (напр. связный пересказ обсуждения
        # для аудио-корпуса) вместо зашитого документного стандарта. cite_block —
        # кодогенерируемый (номера рантаймовые), добавляется после текста оверрайда.
        final_override = self._s.get('final_instructions') or ''
        if final_override:
            final_content = final_override.rstrip('\n') + (
                '\n\n' + cite_block if cite_block else ''
            )
        else:
            final_content = (
                'Теперь дай финальный ответ на основе всей собранной информации. '
                'Не вызывай инструменты, отвечай текстом. '
                'ВАЖНО: ответ должен быть коротким — не более 3-5 абзацев. '
                'Не пересказывай всё найденное, выдели только главное.\n'
                + cite_block +
                '- Структурируй ответ максимально: заголовки, подзаголовки, нумерованные и маркированные списки, '
                'таблицы. Разбивай информацию на логические блоки. Избегай сплошного текста.'
            )
        final_messages = messages + [{'role': 'user', 'content': final_content}]
        max_tokens = self._s['agent_answer_max_tokens'] if self._s['agent_answer_max_tokens'] > 0 else None
        agen = self._llm_agent.stream_complete(
            final_messages,
            params=GenerationParams(
                temperature=self._s['agent_temperature'],
                top_p=self._s['agent_top_p'],
                top_k=self._s['agent_top_k'],
                presence_penalty=self._s['agent_presence_penalty'],
            ),
            max_tokens=max_tokens,
        )
        in_thinking = False
        try:
            while True:
                try:
                    with self._loop_lock:
                        chunk = self._loop.run_until_complete(agen.__anext__())
                except StopAsyncIteration:
                    break
                kind = chunk['kind']
                text = chunk['text']
                if kind == 'reasoning':
                    if not in_thinking:
                        yield '<think>'
                        in_thinking = True
                    yield text
                else:  # content
                    if in_thinking:
                        yield '</think>'
                        in_thinking = False
                    yield text
        except Exception as exc:
            logger.warning('stream_final failed: %s', exc, exc_info=True)
            if in_thinking:
                yield '</think>'
                in_thinking = False
            yield f'\n\n⚠️ Связь с LLM сорвалась, ответ может быть неполным. Попробуйте повторить запрос.\n\n_Техническая деталь: {type(exc).__name__}: {exc}_'
            return
        if in_thinking:
            yield '</think>'

    # ── Qdrant + retrieval — тонкие sync-обёртки над HybridSearcher ──────────

    def _search(self, text: str, limit: int, scope_active: bool = False,
                filters: dict[str, list[str]] | None = None,
                required: list | None = None) -> list[dict]:
        extra = {'required': required} if required else {}
        return self._run(self._searcher.search_chunks(
            text, limit, scope_active=scope_active, filters=filters or None, **extra))

    def _fetch_doc_summaries(self, doc_ids: list[str]) -> dict[str, str]:
        return self._run(self._searcher.fetch_doc_summaries(doc_ids))

    def _get_indexed_doc_ids(self) -> set[str]:
        return self._run(self._searcher.get_indexed_doc_ids())

    def _get_descendant_doc_ids(self, section_ids: list[str]) -> set[str]:
        return self._run(self._searcher.get_descendant_doc_ids(section_ids))

    def _fetch_knowledge_map(self) -> str:
        return self._run(self._searcher.fetch_knowledge_map())

    def _fetch_cluster_membership(self) -> dict[str, list[str]]:
        return self._run(self._searcher.fetch_cluster_membership())

    def _get_doc_title(self, doc_id: str) -> str:
        # ⚠️ Сюда приходит и КОД: статус пользователю строится из СЫРЫХ аргументов модели, до их
        # разворота («глубокое чтение документа: …»). Без этой строки посетитель видел бы в статусе
        # `D7QK2MV` вместо названия доклада — служебный идентификатор вместо человеческого текста.
        if shortid.parse(doc_id) is not None:
            short_to_doc, _ = self._short_maps()
            doc_id = short_to_doc.get(doc_id, doc_id)
        # live-fetched доки (auto-fetch) не в индексе — searcher вернёт doc_id; их
        # человекочитаемый title кладётся в _live_titles при загрузке.
        live = getattr(self, '_live_titles', {}).get(doc_id)
        if live:
            return live
        return self._run(self._searcher.get_doc_title(doc_id))

    # ── Citations ─────────────────────────────────────────────────────────────

    def _emit_grouped_sources(self, all_chunks: dict[str, dict]) -> Generator:
        """Emit citation-события по единицам цитирования. Документ → один citation на
        чанк под общим `source.name` (OWUI склеивает в одну карточку — прежнее поведение,
        до N чанков). Аудио-момент → отдельная карточка: уникальный `source.name` =
        «Выпуск · MM:SS · Спикер» + deep-link `#t=СЕК`, OWUI НЕ склеивает.

        Один citation event на один чанк — SSE-строка маленькая (~2KB), не упирается
        в aiohttp/HTTP-chunked лимиты."""
        units: dict[str, list[dict]] = {}
        metas: dict[str, dict] = {}
        for chunk in all_chunks.values():
            key, meta = self._citation_unit(chunk)
            units.setdefault(key, []).append(chunk)
            metas[key] = meta

        def _sort_key(k: str):
            # Момент — по номеру [N] (порядок релевантности); документ — по path (как раньше).
            if metas[k].get('start_sec') is not None:
                return (self._doc_numbering.get(k, 10**9), '')
            cs = units[k]
            path = cs[0]['path'][0] if cs[0].get('path') else k
            return (10**9, path)

        for key in sorted(units, key=_sort_key):
            meta = metas[key]
            cs = units[key]
            n = self._doc_numbering.get(key)
            if meta.get('start_sec') is not None:
                # Аудио-момент: одна карточка, source.name=label (уникальна → без склейки).
                # base-url отдаём как есть — `#t=СЕК` строит _emit_source_multi по start_sec.
                cs.sort(key=lambda c: c.get('order', 0))
                yield self._emit_source_multi(
                    meta['label'], cs[:1], cs[0].get('url'),
                    source_id=key, number=n,
                )
                continue
            # Документ (прежнее поведение): до N чанков под одной карточкой.
            cs.sort(key=lambda c: c['order'])
            doc_name = self._get_doc_title(key)
            url = cs[0].get('url')
            for c in cs[:_CITATION_MAX_CHUNKS]:
                yield self._emit_source_multi(
                    doc_name, [c], url, source_id=key, number=n,
                )

    # ── Open WebUI events ─────────────────────────────────────────────────────

    @staticmethod
    def _emit_status(emoji: str, text: str, done: bool = False) -> dict[str, Any]:
        return {
            'event': {
                'type': 'status',
                'data': {'description': f'{emoji} {text}', 'done': done},
            }
        }

    @staticmethod
    def _emit_source_multi(
        name: str, chunks: list[dict], url: str | None = None,
        source_id: str | None = None, number: int | None = None,
    ) -> dict[str, Any]:
        """Citation для документа с несколькими чанками — каждый чанк отдельный
        элемент `data.document` (без склеивания и принудительной обрезки).
        OWUI рендерит массив как развёрнутый список под одной карточкой источника.

        Каждый чанк рендерится как HTML с встроенным CSS и отдаётся с
        `metadata.html: true`. OWUI кладёт такой документ в sandboxed iframe
        через `srcdoc` — это даёт полную изоляцию от темы UI: чёрный текст
        на белом фоне читается одинаково в любой OWUI-теме."""
        documents: list[str] = []
        metadata_list: list[dict[str, Any]] = []
        first_chunk_url: str | None = None
        for c in chunks:
            text = c.get('text', '')
            # Аудио-чанки: deep-link на секунду в оригинале (Media Fragments `#t=СЕК`)
            # + видимая метка [MM:SS]. Ветвимся по наличию start_sec, не по source_type.
            chunk_url = url
            start_sec = c.get('start_sec')
            if start_sec is not None:
                label = _fmt_mmss(start_sec)
                text = f'[{label}] {text}'
                if url:
                    chunk_url = f'{url}#t={int(start_sec)}'
            if first_chunk_url is None:
                first_chunk_url = chunk_url
            documents.append(_render_chunk_html(text))
            meta: dict[str, Any] = {
                'source': source_id or name, 'name': name,
                'html': True,
            }
            if chunk_url:
                meta['url'] = chunk_url
            if number is not None:
                meta['citation_number'] = number
            if 'order' in c:
                meta['order'] = c['order']
            # Как этот чанк нашёлся: запрос агента, инструмент, шаг, место в
            # выдаче. Поле ДОПОЛНИТЕЛЬНОЕ — OWUI читает известные ключи и
            # незнакомые пропускает, поэтому его карточка источников не меняется.
            # Клиент, который умеет больше, может показать «нашлось по запросу…».
            if c.get('found_by'):
                meta['found_by'] = c['found_by']
            metadata_list.append(meta)
        source: dict[str, Any] = {'name': name}
        # source.url — то, что OWUI открывает при клике по карточке. Для аудио-момента
        # это deep-link первого чанка (`#t=СЕК`); для документа chunk_url == url —
        # поведение прежнее байт-в-байт.
        if first_chunk_url or url:
            source['url'] = first_chunk_url or url
        return {
            'event': {
                'type': 'citation',
                'data': {
                    'document': documents,
                    'metadata': metadata_list,
                    'source': source,
                },
            }
        }


# Markdown→HTML рендерер для citation-чанков. CommonMark + GFM-таблицы.
# html=True — пропускаем inline-HTML, в частности `<mark>` теги, которые мы
# добавляем для подсветки совпадающих с ответом предложений. Content наш
# собственный (легальные документы из lex.uz), не пользовательский.
_MD = MarkdownIt('commonmark', {'breaks': True, 'html': True}).enable('table')


# Подсветка слов из поисковых запросов агента ─────────────────────────────────

_WORD_RE = re.compile(r'[A-Za-zА-Яа-яЁё0-9]+', re.UNICODE)
_CYR_RE = re.compile(r'[А-Яа-яЁё]')

# Snowball Russian/English — без внешних данных, в nltk встроено.
try:
    from nltk.stem.snowball import SnowballStemmer
    _STEMMER_RU = SnowballStemmer('russian')
    _STEMMER_EN = SnowballStemmer('english')
except ImportError:
    _STEMMER_RU = None
    _STEMMER_EN = None


def _stem(word: str) -> str:
    """Стем — RU для кириллических, EN для латиницы; без nltk → как есть."""
    if not _STEMMER_RU:
        return word
    if _CYR_RE.search(word):
        return _STEMMER_RU.stem(word)
    return _STEMMER_EN.stem(word)


_MIN_HIGHLIGHT_STEM_LEN = 3  # короче 3 символов стем — мусор, не подсвечиваем

# Стоп-слова, которые сами по себе не должны давать совпадение (всегда есть в ответах).
_STOPWORDS = frozenset({
    'и', 'в', 'на', 'с', 'по', 'из', 'для', 'не', 'а', 'но', 'или', 'что', 'как',
    'это', 'тот', 'этот', 'который', 'если', 'при', 'до', 'от', 'к', 'у', 'о', 'об',
    'же', 'ли', 'бы', 'то', 'так', 'там', 'тут', 'был', 'была', 'было', 'быть',
    'is', 'and', 'or', 'the', 'a', 'an', 'of', 'to', 'in', 'on', 'at', 'for', 'with',
})


def _query_stems(queries: str) -> set[str]:
    """Извлечь стемы характерных слов из строки запросов агента.
    Стоп-слова и слова со стемом короче _MIN_HIGHLIGHT_STEM_LEN отбрасываем."""
    stems: set[str] = set()
    for w in _WORD_RE.findall(queries.lower()):
        if w in _STOPWORDS:
            continue
        s = _stem(w)
        if len(s) >= _MIN_HIGHLIGHT_STEM_LEN:
            stems.add(s)
    return stems


def _build_highlight_re(stems: set[str]) -> re.Pattern | None:
    """Регекс матчит любое слово в тексте, чей стем-префикс есть в `stems`.
    `\\bSTEM[A-Za-zА-Яа-яЁё]*\\b` для каждого стема, через альтернацию."""
    if not stems:
        return None
    # Sort by length desc — более длинные стемы первыми, чтобы regex выбирал
    # более специфичный match (alternation matches left-to-right в Python re).
    alt = '|'.join(re.escape(s) for s in sorted(stems, key=len, reverse=True))
    # Lookahead/behind для границ слова, совместимое с Unicode/кириллицей:
    # перед и после стема не должно быть буквы/цифры.
    return re.compile(
        r'(?<![A-Za-zА-Яа-яЁё0-9])(' + alt + r')([A-Za-zА-Яа-яЁё]*)',
        re.IGNORECASE | re.UNICODE,
    )


# Не подсвечиваем внутри HTML-тегов (`<td>`, `<a href="…">`) — иначе ломаем
# сам тег. Разрезаем текст по тегам, обрабатываем только text-части.
_HTML_TAG_RE = re.compile(r'<[^>]+>')


def _highlight_chunks(all_chunks: dict[str, dict], queries: str) -> dict[str, dict]:
    """Обернуть в <mark> каждое появление слова, чей стем встречается в
    запросах агента. Работает на уровне слов (а не предложений) — как в
    поисковом snippet'е. Стемминг ловит склонения: запрос «Ольга Давыдова»
    подсветит «Ольгу», «Давыдовой», и т.д.

    Слова короче 3 символов (после стемминга) и стоп-слова не подсвечиваются.
    HTML-теги (`<td>` и т.п.) пропускаются, чтобы не ломать markup.
    """
    pattern = _build_highlight_re(_query_stems(queries))
    if pattern is None:
        return all_chunks
    def wrap(text: str) -> str:
        # Разрезаем по тегам — внутри тегов не трогаем; в text-частях подсвечиваем.
        out: list[str] = []
        last = 0
        for m in _HTML_TAG_RE.finditer(text):
            out.append(pattern.sub(
                lambda w: f'<mark>{w.group(0)}</mark>',
                text[last:m.start()],
            ))
            out.append(m.group(0))  # сам тег — как есть
            last = m.end()
        out.append(pattern.sub(
            lambda w: f'<mark>{w.group(0)}</mark>',
            text[last:],
        ))
        return ''.join(out)
    return {
        cid: {**c, 'text': wrap(c.get('text', ''))}
        for cid, c in all_chunks.items()
    }


# Минимальный CSS: повторяется в КАЖДОМ chunk-HTML (т.к. metadata.html=true
# рендерит каждый в свой iframe srcdoc). Большой CSS × 24 чанка = одна
# SSE-строка >60KB → aiohttp/OWUI падает «Chunk too big». Тут компромисс:
# читаемость + theme-lock на белом фоне с минимальной разметкой.
_CHUNK_HTML_CSS = (
    'body{background:#fff;color:#1a1a1a;margin:0;padding:10px;'
    'font:14px/1.5 system-ui,-apple-system,sans-serif}'
    'h1,h2,h3,h4{margin:.5em 0 .2em;color:#000}'
    'h1{font-size:1.25em}h2{font-size:1.15em}h3{font-size:1.05em}'
    'p{margin:.3em 0}ul,ol{margin:.3em 0;padding-left:1.4em}'
    'table{border-collapse:collapse;width:100%}'
    'td,th{border:1px solid #ccc;padding:3px 6px}'
    'th{background:#eee}'
    'code{background:#f0f0f0;padding:1px 3px;font:.9em monospace}'
    'mark{background:#fff3a0}a{color:#0a58ca}'
)


# Хард-лимит OWUI/aiohttp на ОДНУ SSE-строку (одно событие) = 131072 байта (128 KiB):
# при превышении readuntil кидает «Chunk too big» (измерено эмпирически, aiohttp 3.12 —
# OWUI читает upstream построчно `async for line in res`). Один citation event = ОДИН
# чанк (см. _emit_grouped_sources), поэтому весь бюджет — одному чанку. Кириллица в
# JSON-SSE эскейпится в \uXXXX = 6 байт/символ → бюджет ≈19K кир. символов.
# Чанк показываем ПОЛНОСТЬЮ; режем ТОЛЬКО при реальном превышении бюджета (раньше был
# фикс 800 — абсурдно мало при one-event-per-chunk). Агенту полный текст идёт через tool_result.
_CITATION_MAX_SSE_BYTES = 120_000  # запас ~11KB под JSON-обёртку события + metadata
_CITATION_MAX_CHUNKS = 5  # макс citation-events (=чанков) на документ — топ по релевантности


def _sse_byte_cost(s: str) -> int:
    """Сколько байт строка займёт в JSON-SSE (ensure_ascii): не-ASCII → \\uXXXX (6 байт)."""
    return sum(1 if ord(c) < 128 else 6 for c in s)


def _truncate_to_sse_budget(text: str, budget: int) -> str:
    """Урезать text так, чтобы его JSON-SSE-вес (см. _sse_byte_cost) не превысил budget байт."""
    acc = 0
    for i, ch in enumerate(text):
        acc += 1 if ord(ch) < 128 else 6
        if acc > budget:
            return text[:i].rstrip()
    return text


# ── Идентификаторы документов в выдаче агенту ────────────────────────────────
# Схема `get_doc` требует «ID документа из результатов find_section/search», но при
# `timestamp_citations` выдача состоит из моментов и идентификатора не содержит. Агенту нечего
# подставить — и он его выдумывает (замерено: 57% вызовов get_doc в несуществующий документ).
# Размещение выбирается замером, поэтому вариантов три, и все они — чистые функции: на этот
# блок в репозитории не было ни одного теста, а без тестируемости замер не воспроизвести.

def _call_signature(name: str, args: dict) -> tuple[str, str]:
    """Подпись вызова инструмента для сравнения «это тот же вызов».

    `sort_keys` обязателен: модель перечисляет аргументы в произвольном порядке, и без него
    `{"query": …, "limit": …}` и `{"limit": …, "query": …}` считались бы разными вызовами —
    то есть гейт против зацикливания молча пропускал бы половину повторов.
    """
    return name, json.dumps(args, sort_keys=True, ensure_ascii=False)


def _repeat_note(name: str) -> str:
    """Ответ на повторный вызов: где взять результат и что делать вместо повтора."""
    return (
        f'Этот вызов {name} уже был сделан с теми же аргументами — его результат выше в этом '
        'диалоге, дословно. Повтор ничего не добавит: возьми ответ оттуда, смени аргументы или '
        'инструмент, либо отвечай по уже собранному.'
    )


# Потолок перечня в отказе get_doc: `unique_docs_cap` у нас 10, столько же документов и в
# выдаче. Двадцать — с запасом на многошаговый ретрив и заведомо дешевле лишнего хода агента.
_IDS_HINT_CAP = 20


def _moment_head(n: int, label: str, doc_id: str, mode: str) -> str:
    """Строка-шапка момента. `inline` дописывает идентификатор прямо к ней."""
    head = f'[{n}] {label}'
    return f'{head} · id: {doc_id}' if mode == 'inline' else head


def _group_by_doc(order_keys: list[str], units: dict[str, dict]) -> list[tuple[str, list[str]]]:
    """Ключи моментов, сгруппированные по документу, с сохранением порядка релевантности.

    Документ появляется там, где встретился его первый (самый релевантный) момент, — иначе
    группировка переставила бы выдачу и похоронила лучший фрагмент в середине.
    """
    out: dict[str, list[str]] = {}
    for key in order_keys:
        doc_id = (units[key]['meta'] or {}).get('doc_id') or key
        out.setdefault(doc_id, []).append(key)
    return list(out.items())


def _print_order(order_keys: list[str], units: dict[str, dict], mode: str) -> list[str]:
    """Порядок, в котором единицы попадут в блок, — он же порядок раздачи номеров `[N]`.

    При `grouped` моменты печатаются по документам, значит и нумеровать надо так же. Порядок по
    существу не меняется: документ встаёт туда, где его самый релевантный момент (`_group_by_doc`).
    Смешанный блок (моменты + документы) и остальные режимы не трогаем.
    """
    moments = [k for k in order_keys if (units[k]['meta'] or {}).get('start_sec') is not None]
    if mode != 'grouped' or not moments or len(moments) != len(order_keys):
        return order_keys
    return [k for _, keys in _group_by_doc(order_keys, units) for k in keys]


def _annotation_line(label: str, item: dict) -> str:
    """Строка элемента поля аннотаций в ветке момента (ADR-0027). Чистая функция — тестируется
    без клиентов, как и остальные помощники рендера.

    Экран: `На экране (8:18, Слайд 4 «Пирамида»): текст`; указание докладчика (`kind: ref`):
    `На экране · указание (9:18, «вот здесь»): что там было`. Подпись элемента — `label` из
    сайдкара (корпус знает, как назвать), иначе `sub`; время — из `t0`/`at`, если есть."""
    kind = item.get('kind')
    when = item.get('at') if kind == 'ref' else item.get('t0')
    head = [] if when is None else [_fmt_mmss(float(when))]
    if kind == 'ref':
        if item.get('quote'):
            head.append(f'«{item["quote"]}»')
        text = str(item.get('text') or '').strip()
        return f'{label} · указание ({", ".join(head)}): {text}' if head else f'{label} · указание: {text}'
    what = item.get('label') or item.get('sub') or ''
    if item.get('title'):
        what = f'{what} «{item["title"]}»'.strip()
    if what:
        head.append(what)
    text = str(item.get('text') or '').strip().replace('\n', ' ')
    return f'{label} ({", ".join(head)}): {text}' if head else f'{label}: {text}'


def _fmt_mmss(seconds: float) -> str:
    """Секунды → `M:SS` или `H:MM:SS` для подписи цитаты."""
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f'{h}:{m:02d}:{sec:02d}' if h else f'{m}:{sec:02d}'


def _wrap_chunk_html(body: str) -> str:
    """HTML-тело → standalone-документ с встроенным CSS (белый фон, чёрный текст)."""
    return (
        '<!DOCTYPE html>'
        '<html lang="ru"><head><meta charset="utf-8">'
        f'<style>{_CHUNK_HTML_CSS}</style></head>'
        f'<body>{body}</body></html>'
    )


def _render_chunk_html(chunk_text: str) -> str:
    """Markdown-чанк → standalone HTML с встроенным CSS под белый фон.

    OWUI отдаёт `metadata.html: true` контент в sandboxed iframe (`srcdoc`),
    поэтому наши стили не конфликтуют с темой OWUI. Цвета фиксированные —
    чёрный текст на белом фоне в любой теме (требование юристов).

    Чанк показывается ПОЛНОСТЬЮ. Режется ТОЛЬКО если итоговый HTML по SSE-весу
    превышает `_CITATION_MAX_SSE_BYTES` — иначе одна SSE-строка перевалит хард-лимит
    aiohttp 128 KiB и OWUI упадёт с «Chunk too big» (один event = один чанк).
    Редкий путь: подавляющее большинство чанков мельче бюджета и идут как есть.
    """
    text = chunk_text or ''
    html = _wrap_chunk_html(_MD.render(text))
    if _sse_byte_cost(html) > _CITATION_MAX_SSE_BYTES:
        # урезаем ИСХОДНЫЙ текст под бюджет (с запасом на markdown-разметку + обёртку)
        # и пере-рендерим. Запас 8KB покрывает CSS-обёртку, теги (в т.ч. таблицы) и JSON-escape.
        text = _truncate_to_sse_budget(text, _CITATION_MAX_SSE_BYTES - 8000)
        text += '\n\n_…[обрезано для отображения]_'
        html = _wrap_chunk_html(_MD.render(text))
    return html


def _count_by(items: list[dict], key: str) -> dict[str, int]:
    """Группировка списка dict'ов по значению поля. Для logging-сводок."""
    counts: dict[str, int] = {}
    for it in items:
        k = it.get(key) or '?'
        counts[k] = counts.get(k, 0) + 1
    return counts


def _plural(n: int, one: str, few: str, many: str) -> str:
    """Склонение существительного по числу (русский язык)."""
    if 11 <= n % 100 <= 19:
        return f'{n} {many}'
    mod = n % 10
    if mod == 1:
        return f'{n} {one}'
    if 2 <= mod <= 4:
        return f'{n} {few}'
    return f'{n} {many}'


def _format_tool_status(fn_name: str, fn_args: dict) -> str:
    """Fallback-статус для тула без `ToolSpec.status` (статусы известных типов
    живут в morag.retrieval.tools)."""
    return f'{fn_name}({json.dumps(fn_args, ensure_ascii=False)})'


