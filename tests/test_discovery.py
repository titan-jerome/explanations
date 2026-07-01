from __future__ import annotations

import json

import httpx
import pytest
import respx

from pmscanner.clients.gamma import GAMMA_BASE_URL, GammaClient
from pmscanner.config import load_config
from pmscanner.db import Database
from pmscanner.discovery import discover_markets


@pytest.fixture
def config(tmp_path):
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


@pytest.fixture
def db(tmp_path):
    return Database(tmp_path / "test.db")


def _event(markets):
    return {"id": "e1", "tags": [{"slug": "politics"}], "markets": markets}


def _market_json(id, question, volume24hr, liquidity, closed=False, active=True):
    return {
        "id": id,
        "question": question,
        "volume24hr": volume24hr,
        "liquidityNum": liquidity,
        "clobTokenIds": json.dumps(["tok-yes", "tok-no"]),
        "closed": closed,
        "active": active,
        "createdAt": "2026-01-01T00:00:00Z",
    }


@respx.mock
async def test_discover_markets_qualifies_markets_above_floor(config, db):
    events_route = respx.get(f"{GAMMA_BASE_URL}/events").mock(
        return_value=httpx.Response(
            200,
            json=[
                _event(
                    [
                        _market_json("m1", "Will A happen?", 5000, 2000),
                        _market_json("m2", "Will B happen?", 100, 50),  # below floor
                    ]
                )
            ],
        )
    )
    async with httpx.AsyncClient(base_url=GAMMA_BASE_URL) as client:
        gamma = GammaClient(client=client)
        result = await discover_markets(config, gamma, db)

    assert result["qualifying"] == 1
    active = db.get_active_markets()
    assert len(active) == 1
    assert active[0].id == "m1"
    assert active[0].clob_token_id == "tok-yes"
    assert events_route.called


@respx.mock
async def test_discover_markets_deactivates_closed_market(config, db):
    # First cycle: m1 qualifies.
    respx.get(f"{GAMMA_BASE_URL}/events").mock(
        return_value=httpx.Response(200, json=[_event([_market_json("m1", "Will A happen?", 5000, 2000)])])
    )
    async with httpx.AsyncClient(base_url=GAMMA_BASE_URL) as client:
        gamma = GammaClient(client=client)
        await discover_markets(config, gamma, db)
    assert len(db.get_active_markets()) == 1

    # Second cycle: events endpoint returns nothing (market fell off the tag list),
    # and the stale-market recheck reports it closed.
    respx.get(f"{GAMMA_BASE_URL}/events").mock(return_value=httpx.Response(200, json=[]))
    respx.get(f"{GAMMA_BASE_URL}/markets").mock(
        return_value=httpx.Response(200, json=[_market_json("m1", "Will A happen?", 5000, 2000, closed=True)])
    )
    async with httpx.AsyncClient(base_url=GAMMA_BASE_URL) as client:
        gamma = GammaClient(client=client)
        result = await discover_markets(config, gamma, db)

    assert result["deactivated"] == 1
    assert db.get_active_markets() == []
