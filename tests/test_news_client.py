from __future__ import annotations

import httpx
import pytest
import respx

from pmscanner.clients.news import GDELT_BASE_URL, GDELTNewsSource


@pytest.fixture
async def news():
    async with httpx.AsyncClient() as client:
        yield GDELTNewsSource(client=client)


@respx.mock
async def test_search_parses_articles(news):
    respx.get(GDELT_BASE_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "articles": [
                    {
                        "title": "Some headline",
                        "url": "https://example.com/a",
                        "seendate": "20260701T120000Z",
                        "domain": "example.com",
                    }
                ]
            },
        )
    )
    items = await news.search("bitcoin price", start_ts=0, end_ts=10_000_000_000, max_records=5)
    assert len(items) == 1
    assert items[0].title == "Some headline"
    assert items[0].url == "https://example.com/a"
    assert items[0].source == "example.com"
    assert items[0].ts > 0


@respx.mock
async def test_search_empty_articles(news):
    respx.get(GDELT_BASE_URL).mock(return_value=httpx.Response(200, json={"articles": []}))
    items = await news.search("nothing found query", start_ts=0, end_ts=1, max_records=5)
    assert items == []


@respx.mock
async def test_search_malformed_json_returns_empty(news):
    respx.get(GDELT_BASE_URL).mock(return_value=httpx.Response(200, content=b"not json"))
    items = await news.search("query", start_ts=0, end_ts=1, max_records=5)
    assert items == []


@respx.mock
async def test_search_retries_on_429_then_succeeds(news, monkeypatch):
    sleep_calls = []

    async def fake_sleep(seconds):
        sleep_calls.append(seconds)

    monkeypatch.setattr("pmscanner.clients.news.asyncio.sleep", fake_sleep)

    route = respx.get(GDELT_BASE_URL).mock(
        side_effect=[
            httpx.Response(429, content=b"rate limited"),
            httpx.Response(200, json={"articles": []}),
        ]
    )
    items = await news.search("query", start_ts=0, end_ts=1, max_records=5)
    assert items == []
    assert route.call_count == 2
    assert len(sleep_calls) == 1


@respx.mock
async def test_search_gives_up_after_retries_exhausted(news, monkeypatch):
    async def fake_sleep(seconds):
        pass

    monkeypatch.setattr("pmscanner.clients.news.asyncio.sleep", fake_sleep)
    monkeypatch.setattr("pmscanner.clients.news.GDELT_MAX_429_RETRIES", 2)

    route = respx.get(GDELT_BASE_URL).mock(return_value=httpx.Response(429, content=b"rate limited"))
    with pytest.raises(httpx.HTTPStatusError):
        await news.search("query", start_ts=0, end_ts=1, max_records=5)
    assert route.call_count == 3  # initial + 2 retries
