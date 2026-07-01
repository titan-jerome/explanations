from __future__ import annotations

import time

import httpx
import pytest

from pmscanner.clients.news import NewsItem, NewsSource
from pmscanner.config import Config, load_config
from pmscanner.evidence import extract_keywords, gather_comments, gather_evidence, gather_news
from pmscanner.models import Market, Move


def test_extract_keywords_strips_stopwords_and_punctuation():
    q = "Will Shimelis Abdisa be the next Prime Minister of Ethiopia?"
    assert extract_keywords(q) == "Shimelis Abdisa Prime Minister Ethiopia"


def test_extract_keywords_caps_at_max_terms():
    q = "Will the price of Bitcoin be above fifty four thousand dollars on July second"
    result = extract_keywords(q, max_terms=3)
    assert len(result.split()) == 3


def test_extract_keywords_falls_back_to_full_question_if_all_stopwords():
    q = "Will it be"
    assert extract_keywords(q) == "Will it be"


@pytest.fixture
def config(tmp_path) -> Config:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        """
database:
  path: "test.db"
watchlist:
  tags: ["politics"]
  min_volume_24hr: 1000
  min_liquidity: 500
  discovery_interval_seconds: 300
pricing:
  poll_interval_seconds: 60
move_detection:
  zscore_window_minutes: 180
  zscore_threshold: 3.0
  abs_delta: 0.08
  abs_delta_window_minutes: 60
  stabilize_minutes: 10
  cooldown_minutes: 30
evidence:
  news:
    lookback_hours: 2
    lookforward_hours: 2
    max_records: 20
  comments:
    lookback_hours: 6
    lookforward_hours: 2
    max_records: 30
synthesis:
  anthropic_model: "claude-opus-4-8"
  max_retries: 2
  max_tokens: 1024
evidence_concurrency: 4
"""
    )
    return load_config(cfg_path)


def _market() -> Market:
    return Market(
        id="m1", question="Will X happen?", tags=["politics"], clob_token_id="tok1",
        event_id="e1", volume_24hr=1000, liquidity=500, created_at=time.time(),
    )


def _move() -> Move:
    now = time.time()
    return Move(market_id="m1", start_ts=now - 3600, end_ts=now, price_before=0.5, price_after=0.6, magnitude=0.1, trigger_rule="abs_delta")


class FakeNewsSource(NewsSource):
    def __init__(self, items):
        self.items = items
        self.calls = []

    async def search(self, query, start_ts, end_ts, max_records):
        self.calls.append((query, start_ts, end_ts, max_records))
        return self.items


class FakeGammaClient:
    def __init__(self, comments):
        self.comments = comments
        self.calls = []

    async def get_comments(self, event_id, limit=40, max_pages=5, stop_before=None):
        self.calls.append((event_id, stop_before))
        return self.comments


async def test_gather_news_maps_items_to_evidence(config):
    market = _market()
    move = _move()
    fake = FakeNewsSource([NewsItem(title="Headline", url="http://x", ts=move.start_ts + 10, source="example.com")])
    evidence = await gather_news(fake, market, move, config)
    assert len(evidence) == 1
    assert evidence[0].source_type == "news"
    assert evidence[0].text == "Headline"
    assert evidence[0].source_url == "http://x"
    # window should be [start_ts - lookback_hours*3600, end_ts + lookforward_hours*3600]
    query, start_ts, end_ts, max_records = fake.calls[0]
    assert query == "X happen"
    assert start_ts == pytest.approx(move.start_ts - 2 * 3600)
    assert end_ts == pytest.approx(move.end_ts + 2 * 3600)
    assert max_records == 20


async def test_gather_news_handles_http_error_gracefully(config):
    class FailingNewsSource(NewsSource):
        async def search(self, query, start_ts, end_ts, max_records):
            raise httpx.ConnectError("boom")

    evidence = await gather_news(FailingNewsSource(), _market(), _move(), config)
    assert evidence == []


async def test_gather_comments_filters_by_window_and_maps_fields(config):
    move = _move()
    market = _market()
    in_window_ts = move.start_ts + 60
    out_of_window_ts = move.start_ts - 100000
    from datetime import datetime, timezone

    def iso(ts):
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")

    comments = [
        {"createdAt": iso(in_window_ts), "body": "in window"},
        {"createdAt": iso(out_of_window_ts), "body": "too old"},
        {"createdAt": iso(in_window_ts), "body": "   "},  # blank, should be skipped
    ]
    fake_gamma = FakeGammaClient(comments)
    evidence = await gather_comments(fake_gamma, market, move, config)
    assert len(evidence) == 1
    assert evidence[0].text == "in window"
    assert evidence[0].source_type == "comment"


async def test_gather_comments_no_event_id_returns_empty(config):
    market = Market(id="m1", question="Q", tags=[], clob_token_id="tok", event_id=None, volume_24hr=0, liquidity=0, created_at=time.time())
    fake_gamma = FakeGammaClient([])
    evidence = await gather_comments(fake_gamma, market, _move(), config)
    assert evidence == []
    assert fake_gamma.calls == []


async def test_gather_evidence_combines_news_and_comments(config):
    market = _market()
    move = _move()
    news_source = FakeNewsSource([NewsItem(title="H", url="u", ts=move.start_ts, source="s")])

    from datetime import datetime, timezone

    def iso(ts):
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")

    fake_gamma = FakeGammaClient([{"createdAt": iso(move.start_ts), "body": "a comment"}])

    evidence = await gather_evidence(fake_gamma, news_source, market, move, config)
    assert len(evidence) == 2
    assert {e.source_type for e in evidence} == {"news", "comment"}
