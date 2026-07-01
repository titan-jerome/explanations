from __future__ import annotations

import asyncio
import logging

import httpx

from pmscanner.clients.clob import ClobClient
from pmscanner.db import Database, now_ts
from pmscanner.models import PriceTick

logger = logging.getLogger(__name__)


async def poll_prices(clob: ClobClient, db: Database) -> int:
    """Poll CLOB midpoint for every active watched market and append a tick."""
    markets = await asyncio.to_thread(db.get_active_markets)
    ts = now_ts()
    count = 0

    async def poll_one(market_id: str, token_id: str) -> None:
        nonlocal count
        try:
            price = await clob.get_midpoint(token_id)
        except httpx.HTTPError as exc:
            logger.warning("price poll failed for market %s: %s", market_id, exc)
            return
        await asyncio.to_thread(db.insert_price_tick, PriceTick(market_id=market_id, ts=ts, price=price))
        count += 1

    await asyncio.gather(*(poll_one(m.id, m.clob_token_id) for m in markets))
    return count
