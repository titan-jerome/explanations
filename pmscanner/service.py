from __future__ import annotations

import asyncio
import logging

from rich.console import Console

from pmscanner.clients.anthropic_client import AnthropicSynthesisClient
from pmscanner.clients.clob import ClobClient
from pmscanner.clients.gamma import GammaClient
from pmscanner.clients.news import GDELTNewsSource
from pmscanner.config import Config
from pmscanner.db import Database
from pmscanner.detection import MoveDetector
from pmscanner.discovery import discover_markets
from pmscanner.evidence import gather_evidence
from pmscanner.models import Market, Move
from pmscanner.pricing import poll_prices
from pmscanner.synthesis import synthesize_move

logger = logging.getLogger(__name__)
console = Console()

# How far back to load ticks for the detector: needs to cover the longer of the
# two rule windows, plus stabilize/cooldown so a burst's full history is visible.
_TICK_HISTORY_SAFETY_FACTOR = 2


class Service:
    def __init__(self, config: Config):
        self.config = config
        self.db = Database(config.database.path)
        self.gamma = GammaClient()
        self.clob = ClobClient()
        self.news = GDELTNewsSource()
        self.anthropic_client = (
            AnthropicSynthesisClient(
                api_key=config.anthropic_api_key,
                model=config.synthesis.anthropic_model,
                max_tokens=config.synthesis.max_tokens,
                max_retries=config.synthesis.max_retries,
            )
            if config.anthropic_api_key
            else None
        )
        self.detector = MoveDetector(config.move_detection)
        self.evidence_semaphore = asyncio.Semaphore(config.evidence_concurrency)
        self._background_tasks: set[asyncio.Task] = set()

    async def aclose(self) -> None:
        await self.gamma.aclose()
        await self.clob.aclose()
        await self.news.aclose()

    async def discovery_loop(self) -> None:
        while True:
            try:
                result = await discover_markets(self.config, self.gamma, self.db)
                logger.info("discovery cycle: %s", result)
            except Exception:
                logger.exception("discovery cycle failed")
            await asyncio.sleep(self.config.watchlist.discovery_interval_seconds)

    async def pricing_loop(self) -> None:
        while True:
            try:
                count = await poll_prices(self.clob, self.db)
                logger.info("polled prices for %d market(s)", count)
                await self._run_detection()
            except Exception:
                logger.exception("pricing cycle failed")
            await asyncio.sleep(self.config.pricing.poll_interval_seconds)

    async def _run_detection(self) -> None:
        cfg = self.config.move_detection
        history_seconds = (
            max(cfg.zscore_window_minutes, cfg.abs_delta_window_minutes) * 60 * _TICK_HISTORY_SAFETY_FACTOR
        )
        markets = await asyncio.to_thread(self.db.get_active_markets)
        for market in markets:
            ticks = await asyncio.to_thread(self.db.get_ticks_since, market.id, 0)
            if not ticks:
                continue
            now = ticks[-1].ts
            ticks = [t for t in ticks if t.ts >= now - history_seconds]
            move = self.detector.process(market.id, ticks)
            if move is None:
                continue
            move_id = await asyncio.to_thread(self.db.insert_move, move)
            console.print(
                f"[bold yellow]MOVE[/bold yellow] {market.question!r}: "
                f"{move.price_before:.4f} -> {move.price_after:.4f} "
                f"({move.trigger_rule}, magnitude={move.magnitude:.4f})"
            )
            task = asyncio.create_task(self._handle_move(market, move, move_id))
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)

    async def _handle_move(self, market: Market, move: Move, move_id: int) -> None:
        async with self.evidence_semaphore:
            try:
                evidence_list = await gather_evidence(self.gamma, self.news, market, move, self.config)
                for e in evidence_list:
                    e.move_id = move_id
                    await asyncio.to_thread(self.db.insert_evidence, e)

                if self.anthropic_client is None:
                    logger.warning(
                        "ANTHROPIC_API_KEY not set; skipping synthesis for move %d (%d evidence items collected)",
                        move_id,
                        len(evidence_list),
                    )
                    return

                synthesis = await synthesize_move(self.anthropic_client, market, move, move_id, evidence_list)
                await asyncio.to_thread(self.db.upsert_synthesis, synthesis)
                console.print(
                    f"[bold green]SYNTHESIS[/bold green] move {move_id}: "
                    f"{synthesis.catalyst} (confidence={synthesis.confidence})"
                )
            except Exception:
                logger.exception("evidence/synthesis failed for move %d", move_id)

    async def run_forever(self) -> None:
        try:
            await asyncio.gather(self.discovery_loop(), self.pricing_loop())
        finally:
            await self.aclose()
