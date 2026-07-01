from __future__ import annotations

import asyncio
import json
import logging
import time

from pmscanner.clients.gamma import GammaClient, parse_iso_to_unix_ts
from pmscanner.config import Config
from pmscanner.db import Database
from pmscanner.models import Market

logger = logging.getLogger(__name__)


def _market_from_gamma(mk: dict, event: dict) -> Market | None:
    clob_token_ids = json.loads(mk.get("clobTokenIds") or "[]")
    if not clob_token_ids:
        return None
    created_at_raw = mk.get("createdAt")
    created_at = parse_iso_to_unix_ts(created_at_raw) if created_at_raw else time.time()
    return Market(
        id=str(mk["id"]),
        question=mk["question"],
        tags=[t["slug"] for t in event.get("tags", [])],
        clob_token_id=clob_token_ids[0],
        event_id=str(event["id"]),
        volume_24hr=float(mk.get("volume24hr") or 0),
        liquidity=float(mk.get("liquidityNum") if mk.get("liquidityNum") is not None else mk.get("liquidity") or 0),
        created_at=created_at,
        active=True,
    )


async def discover_markets(config: Config, gamma: GammaClient, db: Database) -> dict:
    """Poll Gamma for markets matching the watchlist tags/floor, upsert qualifying
    markets, and deactivate previously-tracked markets that Gamma now reports as
    closed/resolved/archived."""
    qualifying_ids: set[str] = set()

    for tag in config.watchlist.tags:
        events = await gamma.get_events_by_tag(tag, closed=False)
        for event in events:
            for mk in event.get("markets", []):
                if mk.get("closed") or not mk.get("active"):
                    continue
                volume_24hr = float(mk.get("volume24hr") or 0)
                liquidity = float(
                    mk.get("liquidityNum") if mk.get("liquidityNum") is not None else mk.get("liquidity") or 0
                )
                if volume_24hr < config.watchlist.min_volume_24hr:
                    continue
                if liquidity < config.watchlist.min_liquidity:
                    continue
                market = _market_from_gamma(mk, event)
                if market is None:
                    continue
                await asyncio.to_thread(db.upsert_market, market)
                qualifying_ids.add(market.id)

    active_markets = await asyncio.to_thread(db.get_active_markets)
    stale = [m for m in active_markets if m.id not in qualifying_ids]
    deactivated = 0
    if stale:
        fresh = await gamma.get_markets_by_ids([m.id for m in stale])
        fresh_by_id = {str(mk["id"]): mk for mk in fresh}
        for m in stale:
            mk = fresh_by_id.get(m.id)
            if mk is None or mk.get("closed") or not mk.get("active"):
                await asyncio.to_thread(db.deactivate_market, m.id)
                deactivated += 1

    logger.info(
        "discovery: %d markets qualifying, %d deactivated (of %d stale checked)",
        len(qualifying_ids),
        deactivated,
        len(stale),
    )
    return {"qualifying": len(qualifying_ids), "deactivated": deactivated}
