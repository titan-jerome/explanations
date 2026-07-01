from __future__ import annotations

import time

import httpx
import pytest

from pmscanner.clients.clob import ClobClient
from pmscanner.db import Database
from pmscanner.models import Market
from pmscanner.pricing import poll_prices


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "test.db")
    d.upsert_market(
        Market(id="m1", question="Q1", tags=[], clob_token_id="tok1", event_id="e1", volume_24hr=0, liquidity=0, created_at=time.time())
    )
    d.upsert_market(
        Market(id="m2", question="Q2", tags=[], clob_token_id="tok2", event_id="e2", volume_24hr=0, liquidity=0, created_at=time.time())
    )
    return d


class FakeClobClient:
    def __init__(self, prices: dict[str, float], errors: set[str] = frozenset()):
        self.prices = prices
        self.errors = errors

    async def get_midpoint(self, token_id: str) -> float:
        if token_id in self.errors:
            raise httpx.ConnectError("boom")
        return self.prices[token_id]


async def test_poll_prices_inserts_ticks_for_all_markets(db):
    clob = FakeClobClient({"tok1": 0.4, "tok2": 0.6})
    count = await poll_prices(clob, db)
    assert count == 2
    assert db.get_ticks_since("m1", 0)[0].price == 0.4
    assert db.get_ticks_since("m2", 0)[0].price == 0.6


async def test_poll_prices_skips_failed_market_without_raising(db):
    clob = FakeClobClient({"tok1": 0.4, "tok2": 0.6}, errors={"tok2"})
    count = await poll_prices(clob, db)
    assert count == 1
    assert len(db.get_ticks_since("m1", 0)) == 1
    assert len(db.get_ticks_since("m2", 0)) == 0
