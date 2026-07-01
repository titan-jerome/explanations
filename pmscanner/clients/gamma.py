from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import httpx

GAMMA_BASE_URL = "https://gamma-api.polymarket.com"


class GammaClient:
    """Thin async client for Polymarket's Gamma API (public read endpoints only)."""

    def __init__(self, client: httpx.AsyncClient | None = None):
        self._client = client or httpx.AsyncClient(base_url=GAMMA_BASE_URL, timeout=20.0)
        self._owns_client = client is None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def get_events_by_tag(
        self,
        tag_slug: str,
        closed: bool = False,
        limit: int = 100,
        max_pages: int = 5,
    ) -> list[dict[str, Any]]:
        """Fetch events (with embedded markets) for a tag slug, paginated."""
        events: list[dict[str, Any]] = []
        offset = 0
        for _ in range(max_pages):
            resp = await self._client.get(
                "/events",
                params={
                    "tag_slug": tag_slug,
                    "closed": str(closed).lower(),
                    "limit": limit,
                    "offset": offset,
                    "order": "volume24hr",
                    "ascending": "false",
                },
            )
            resp.raise_for_status()
            page = resp.json()
            if not page:
                break
            events.extend(page)
            if len(page) < limit:
                break
            offset += limit
        return events

    async def get_markets_by_ids(self, market_ids: list[str]) -> list[dict[str, Any]]:
        """Batch-lookup markets by id, used to re-check status of already-tracked markets."""
        if not market_ids:
            return []
        resp = await self._client.get(
            "/markets", params=[("id", mid) for mid in market_ids]
        )
        resp.raise_for_status()
        return resp.json()

    async def get_comments(
        self,
        event_id: str,
        limit: int = 40,
        max_pages: int = 5,
        stop_before: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch comments for an event, newest first, paginated.

        If `stop_before` is given, stops paginating once a page's comments are
        entirely older than that timestamp (comments are ordered newest-first).
        """
        comments: list[dict[str, Any]] = []
        offset = 0
        for _ in range(max_pages):
            resp = await self._client.get(
                "/comments",
                params={
                    "parent_entity_type": "Event",
                    "parent_entity_id": event_id,
                    "limit": limit,
                    "offset": offset,
                    "order": "createdAt",
                    "ascending": "false",
                },
            )
            resp.raise_for_status()
            page = resp.json()
            if not page:
                break
            comments.extend(page)
            if stop_before is not None:
                oldest_in_page = _parse_iso(page[-1]["createdAt"])
                if oldest_in_page < stop_before:
                    break
            if len(page) < limit:
                break
            offset += limit
        return comments


def _parse_iso(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)


def parse_iso_to_unix_ts(ts: str) -> float:
    return _parse_iso(ts).timestamp()
