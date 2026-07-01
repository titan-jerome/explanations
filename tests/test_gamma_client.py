from __future__ import annotations

from datetime import datetime, timezone

import httpx
import pytest
import respx

from pmscanner.clients.gamma import GAMMA_BASE_URL, GammaClient, parse_iso_to_unix_ts


@pytest.fixture
async def gamma():
    async with httpx.AsyncClient(base_url=GAMMA_BASE_URL) as client:
        yield GammaClient(client=client)


@respx.mock
async def test_get_events_by_tag_single_page(gamma):
    route = respx.get(f"{GAMMA_BASE_URL}/events").mock(
        return_value=httpx.Response(200, json=[{"id": "1", "title": "Event 1", "markets": []}])
    )
    events = await gamma.get_events_by_tag("politics", limit=100)
    assert len(events) == 1
    assert events[0]["id"] == "1"
    assert route.called
    request = route.calls[0].request
    assert "tag_slug=politics" in str(request.url)
    assert "closed=false" in str(request.url)


@respx.mock
async def test_get_events_by_tag_stops_pagination_on_short_page(gamma):
    # limit=2; first page has 2 (full), so it should fetch a second page; second
    # page has 1 (< limit) so it should stop there without a third request.
    page1 = [{"id": "1"}, {"id": "2"}]
    page2 = [{"id": "3"}]

    route = respx.get(f"{GAMMA_BASE_URL}/events").mock(
        side_effect=[httpx.Response(200, json=page1), httpx.Response(200, json=page2)]
    )
    events = await gamma.get_events_by_tag("crypto", limit=2, max_pages=5)
    assert [e["id"] for e in events] == ["1", "2", "3"]
    assert route.call_count == 2


@respx.mock
async def test_get_events_by_tag_respects_max_pages(gamma):
    full_page = [{"id": str(i)} for i in range(2)]
    route = respx.get(f"{GAMMA_BASE_URL}/events").mock(return_value=httpx.Response(200, json=full_page))
    events = await gamma.get_events_by_tag("politics", limit=2, max_pages=3)
    assert route.call_count == 3
    assert len(events) == 6


@respx.mock
async def test_get_markets_by_ids_empty_list_short_circuits(gamma):
    route = respx.get(f"{GAMMA_BASE_URL}/markets")
    result = await gamma.get_markets_by_ids([])
    assert result == []
    assert not route.called


@respx.mock
async def test_get_markets_by_ids_sends_repeated_id_params(gamma):
    route = respx.get(f"{GAMMA_BASE_URL}/markets").mock(
        return_value=httpx.Response(200, json=[{"id": "a"}, {"id": "b"}])
    )
    result = await gamma.get_markets_by_ids(["a", "b"])
    assert len(result) == 2
    request = route.calls[0].request
    params = httpx.QueryParams(request.url.query)
    assert params.get_list("id") == ["a", "b"]


@respx.mock
async def test_get_comments_stops_pagination_before_window(gamma):
    now = datetime(2026, 7, 1, tzinfo=timezone.utc)
    recent = [{"id": "c3", "createdAt": "2026-07-01T00:00:00Z"}]
    older = [{"id": "c2", "createdAt": "2026-06-01T00:00:00Z"}, {"id": "c1", "createdAt": "2026-05-01T00:00:00Z"}]

    route = respx.get(f"{GAMMA_BASE_URL}/comments").mock(
        side_effect=[
            httpx.Response(200, json=recent),
            httpx.Response(200, json=older),
        ]
    )
    stop_before = datetime(2026, 6, 15, tzinfo=timezone.utc)
    comments = await gamma.get_comments("event1", limit=1, max_pages=5, stop_before=stop_before)
    assert [c["id"] for c in comments] == ["c3", "c2", "c1"]
    # Should stop after the page containing an entry older than stop_before.
    assert route.call_count == 2


def test_parse_iso_to_unix_ts():
    ts = parse_iso_to_unix_ts("2026-07-01T18:40:39.900957Z")
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    assert dt.year == 2026 and dt.month == 7 and dt.day == 1
