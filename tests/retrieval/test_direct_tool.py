"""ADR-0036: прямой вызов инструмента — тот же поиск и тот же доступ, что у агента, без агента.

Стенд — из главного теста доступа (`test_access_leak`): настоящий `Pipeline` и `HybridSearcher`
поверх Qdrant в памяти, закрытый документ с маркером. Прямой путь обязан видеть ровно то же.
"""
from __future__ import annotations

import json

import pytest

from tests.retrieval.test_access_leak import CLOSED_ID, MARK, OPEN_ID, STALE_ID, p  # noqa: F401


def _direct(p, args, asker=None, key='k', name='search'):
    body = {'direct_tool': {'name': name, 'args': args}}
    if asker:
        body['asker'] = {'id': asker, 'key': key}
    return json.loads(p._direct_tool(body))


def test_direct_search_returns_chunks_as_data(p):
    p._s['direct_tools'] = ['search']
    got = _direct(p, {'query': 'очереди kafka'}, asker='ldap:author')
    assert got['ok'] and got['tool'] == 'search'
    assert {c['doc_id'] for c in got['chunks']} == {OPEN_ID, CLOSED_ID, STALE_ID}
    assert all(c['text'] for c in got['chunks'])
    assert '[1]' not in got['text'] and p._doc_numbering == {}   # нумерация запроса не тронута


@pytest.mark.parametrize('asker', [None, 'ldap:stranger'])
def test_direct_search_sees_no_more_than_the_agent(p, asker):
    p._s['direct_tools'] = ['search']
    got = _direct(p, {'query': 'очереди kafka'}, asker=asker)
    assert {c['doc_id'] for c in got['chunks']} == {OPEN_ID}
    scoped = _direct(p, {'query': 'очереди', 'doc_ids': [CLOSED_ID, STALE_ID]}, asker=asker)
    assert scoped['ok'] and not scoped['chunks'] and MARK not in str(scoped)


def test_direct_search_filters_and_limit(p):
    p._s['direct_tools'] = ['search']
    got = _direct(p, {'query': 'очереди', 'filters': {'category': ['Очереди']}, 'limit': 1},
                  asker='ldap:author')
    assert len(got['chunks']) == 1 and got['text'] == 'Фильтр: category: Очереди.'


def test_direct_tool_is_off_unless_listed(p):
    assert _direct(p, {'query': 'очереди'}) == {
        'ok': False, 'tool': 'search', 'error': 'direct_tool: «search» не разрешён'}
    p._s['direct_tools'] = ['search', 'catalog']
    assert not _direct(p, {}, name='catalog')['ok']        # в конфиге есть, прямым путём — нет
    assert not _direct(p, {'query': ' '})['ok']
    assert 'name' in _direct(p, 'nope')['error']


def test_direct_tool_refuses_a_bad_signature(p):
    p._s['direct_tools'] = ['search']
    got = _direct(p, {'query': 'очереди'}, asker='ldap:author', key='wrong')
    assert got == {'ok': False, 'tool': 'search', 'error': 'не подтверждено, кто спрашивает'}


def test_direct_search_skips_the_reranker_unless_asked(p):
    p._s['direct_tools'] = ['search']
    calls = []
    p._rerank = lambda query, cs: calls.append(query) or []   # реранкер, который отсекает всё
    got = _direct(p, {'query': 'очереди'})                       # по умолчанию — без реранка
    assert not calls and {c['doc_id'] for c in got['chunks']} == {OPEN_ID}
    got = _direct(p, {'query': 'очереди', 'doc_ids': [OPEN_ID], 'rerank': False})
    assert not calls and got['chunks']
    got = _direct(p, {'query': 'очереди', 'rerank': True})       # явно попросили — реранк есть
    assert calls == ['очереди'] and not got['chunks']
    calls.clear()
    p._tool_search('очереди')                                     # агент движка — как прежде
    assert calls == ['очереди']


def test_pipe_answers_direct_tool_without_the_agent(p):
    p._s['direct_tools'] = ['search']
    p._maybe_reload = lambda: None
    out = list(p.pipe('', 'm', [{'role': 'user', 'content': 'x'}],
                      {'direct_tool': {'name': 'search', 'args': {'query': 'очереди kafka'}}}))
    assert len(out) == 1 and json.loads(out[0])['chunks']
