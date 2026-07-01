from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone

import httpx

GDELT_BASE_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
GDELT_MIN_INTERVAL_SECONDS = 5.0  # GDELT enforces one request per 5s per client
GDELT_MAX_429_RETRIES = 2


@dataclass
class NewsItem:
    title: str
    url: str
    ts: float  # unix seconds
    source: str | None = None


class NewsSource(ABC):
    """Abstraction over a timestamped news search backend, so GDELT can be
    swapped for a paid API later without touching evidence.py."""

    @abstractmethod
    async def search(self, query: str, start_ts: float, end_ts: float, max_records: int) -> list[NewsItem]:
        ...


class GDELTNewsSource(NewsSource):
    def __init__(self, client: httpx.AsyncClient | None = None):
        self._client = client or httpx.AsyncClient(timeout=20.0)
        self._owns_client = client is None
        self._lock = asyncio.Lock()
        self._last_request_monotonic: float | None = None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _throttle(self) -> None:
        async with self._lock:
            now = time.monotonic()
            if self._last_request_monotonic is not None:
                elapsed = now - self._last_request_monotonic
                if elapsed < GDELT_MIN_INTERVAL_SECONDS:
                    await asyncio.sleep(GDELT_MIN_INTERVAL_SECONDS - elapsed)
            self._last_request_monotonic = time.monotonic()

    async def search(self, query: str, start_ts: float, end_ts: float, max_records: int = 20) -> list[NewsItem]:
        await self._throttle()
        params = {
            "query": query,
            "mode": "artlist",
            "format": "json",
            "maxrecords": max_records,
            "sort": "datedesc",
            "startdatetime": _to_gdelt_dt(start_ts),
            "enddatetime": _to_gdelt_dt(end_ts),
        }
        retries_left = GDELT_MAX_429_RETRIES
        while True:
            resp = await self._client.get(GDELT_BASE_URL, params=params)
            if resp.status_code == 429 and retries_left > 0:
                retries_left -= 1
                # The backoff sleep itself re-establishes spacing before the next
                # attempt, so this bypasses _throttle() rather than stacking with it.
                await asyncio.sleep(GDELT_MIN_INTERVAL_SECONDS)
                continue
            break
        resp.raise_for_status()
        try:
            data = resp.json()
        except ValueError:
            return []
        items = []
        for a in data.get("articles", []):
            seendate = a.get("seendate")
            items.append(
                NewsItem(
                    title=a.get("title", ""),
                    url=a.get("url", ""),
                    ts=_from_gdelt_dt(seendate) if seendate else end_ts,
                    source=a.get("domain"),
                )
            )
        return items


def _to_gdelt_dt(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y%m%d%H%M%S")


def _from_gdelt_dt(s: str) -> float:
    return datetime.strptime(s, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).timestamp()
