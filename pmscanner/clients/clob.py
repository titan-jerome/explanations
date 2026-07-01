from __future__ import annotations

import httpx

CLOB_BASE_URL = "https://clob.polymarket.com"


class ClobClient:
    """Thin async client for Polymarket's CLOB API (public read endpoints only)."""

    def __init__(self, client: httpx.AsyncClient | None = None):
        self._client = client or httpx.AsyncClient(base_url=CLOB_BASE_URL, timeout=20.0)
        self._owns_client = client is None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def get_midpoint(self, token_id: str) -> float:
        resp = await self._client.get("/midpoint", params={"token_id": token_id})
        resp.raise_for_status()
        return float(resp.json()["mid"])

    async def get_last_trade_price(self, token_id: str) -> float:
        resp = await self._client.get("/last-trade-price", params={"token_id": token_id})
        resp.raise_for_status()
        return float(resp.json()["price"])

    async def get_spread(self, token_id: str) -> float:
        resp = await self._client.get("/spread", params={"token_id": token_id})
        resp.raise_for_status()
        return float(resp.json()["spread"])

    async def get_price_history(
        self, token_id: str, interval: str = "1d", fidelity: int = 10
    ) -> list[tuple[float, float]]:
        """Returns a list of (unix_ts, price) tuples, oldest first."""
        resp = await self._client.get(
            "/prices-history",
            params={"market": token_id, "interval": interval, "fidelity": fidelity},
        )
        resp.raise_for_status()
        history = resp.json().get("history", [])
        return [(float(point["t"]), float(point["p"])) for point in history]
