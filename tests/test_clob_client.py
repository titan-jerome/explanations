from __future__ import annotations

import httpx
import pytest
import respx

from pmscanner.clients.clob import CLOB_BASE_URL, ClobClient


@pytest.fixture
async def clob():
    async with httpx.AsyncClient(base_url=CLOB_BASE_URL) as client:
        yield ClobClient(client=client)


@respx.mock
async def test_get_midpoint(clob):
    respx.get(f"{CLOB_BASE_URL}/midpoint").mock(return_value=httpx.Response(200, json={"mid": "0.5250"}))
    mid = await clob.get_midpoint("tok1")
    assert mid == 0.525


@respx.mock
async def test_get_last_trade_price(clob):
    respx.get(f"{CLOB_BASE_URL}/last-trade-price").mock(
        return_value=httpx.Response(200, json={"price": "0.12", "side": "BUY"})
    )
    price = await clob.get_last_trade_price("tok1")
    assert price == 0.12


@respx.mock
async def test_get_spread(clob):
    respx.get(f"{CLOB_BASE_URL}/spread").mock(return_value=httpx.Response(200, json={"spread": "0.003"}))
    spread = await clob.get_spread("tok1")
    assert spread == 0.003


@respx.mock
async def test_get_price_history_parses_points(clob):
    respx.get(f"{CLOB_BASE_URL}/prices-history").mock(
        return_value=httpx.Response(
            200, json={"history": [{"t": 1000, "p": 0.5}, {"t": 1060, "p": 0.51}]}
        )
    )
    history = await clob.get_price_history("tok1", interval="1d", fidelity=10)
    assert history == [(1000.0, 0.5), (1060.0, 0.51)]


@respx.mock
async def test_get_price_history_empty(clob):
    respx.get(f"{CLOB_BASE_URL}/prices-history").mock(return_value=httpx.Response(200, json={"history": []}))
    history = await clob.get_price_history("tok1")
    assert history == []


@respx.mock
async def test_midpoint_raises_on_404(clob):
    respx.get(f"{CLOB_BASE_URL}/midpoint").mock(return_value=httpx.Response(404, json={"error": "not found"}))
    with pytest.raises(httpx.HTTPStatusError):
        await clob.get_midpoint("bogus-token")
