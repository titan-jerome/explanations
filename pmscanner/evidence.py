from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timezone

import httpx

from pmscanner.clients.gamma import GammaClient, parse_iso_to_unix_ts
from pmscanner.clients.news import NewsSource
from pmscanner.config import Config
from pmscanner.models import Evidence, Market, Move

logger = logging.getLogger(__name__)

_STOPWORDS = {
    "a", "an", "the", "will", "be", "is", "are", "was", "were", "by", "on", "in",
    "of", "to", "for", "before", "after", "next", "who", "what", "which", "when",
    "or", "and", "than", "at", "as", "it", "this", "that", "these", "those",
    "there", "here", "with", "from", "if", "no", "yes", "does", "do", "did",
    "has", "have", "had", "not", "out", "can", "could", "would", "should", "win",
}


def extract_keywords(question: str, max_terms: int = 6) -> str:
    """Crude keyword extraction for GDELT search: strip punctuation/stopwords,
    keep the first `max_terms` remaining significant words in original order."""
    words = re.findall(r"[A-Za-z0-9']+", question)
    keywords = [w for w in words if w.lower() not in _STOPWORDS]
    return " ".join(keywords[:max_terms]) or question


async def gather_news(news_source: NewsSource, market: Market, move: Move, config: Config) -> list[Evidence]:
    cfg = config.evidence.news
    start_ts = move.start_ts - cfg.lookback_hours * 3600
    end_ts = move.end_ts + cfg.lookforward_hours * 3600
    query = extract_keywords(market.question)
    try:
        items = await news_source.search(query, start_ts, end_ts, max_records=cfg.max_records)
    except httpx.HTTPError as exc:
        logger.warning("news search failed for market %s: %s", market.id, exc)
        return []
    return [
        Evidence(move_id=0, source_type="news", text=item.title, ts=item.ts, source_url=item.url)
        for item in items
    ]


async def gather_comments(gamma: GammaClient, market: Market, move: Move, config: Config) -> list[Evidence]:
    cfg = config.evidence.comments
    if not market.event_id:
        return []
    start_ts = move.start_ts - cfg.lookback_hours * 3600
    end_ts = move.end_ts + cfg.lookforward_hours * 3600
    stop_before = datetime.fromtimestamp(start_ts, tz=timezone.utc)
    try:
        raw_comments = await gamma.get_comments(market.event_id, stop_before=stop_before)
    except httpx.HTTPError as exc:
        logger.warning("comment fetch failed for market %s: %s", market.id, exc)
        return []

    evidence = []
    for c in raw_comments:
        ts = parse_iso_to_unix_ts(c["createdAt"])
        if not (start_ts <= ts <= end_ts):
            continue
        body = (c.get("body") or "").strip()
        if not body:
            continue
        evidence.append(Evidence(move_id=0, source_type="comment", text=body, ts=ts, source_url=None))
        if len(evidence) >= cfg.max_records:
            break
    return evidence


async def gather_evidence(
    gamma: GammaClient, news_source: NewsSource, market: Market, move: Move, config: Config
) -> list[Evidence]:
    """Runs news and comment gathering concurrently; each is independent and
    swappable (a different NewsSource, or a mocked GammaClient in tests)."""
    news_evidence, comment_evidence = await asyncio.gather(
        gather_news(news_source, market, move, config),
        gather_comments(gamma, market, move, config),
    )
    return news_evidence + comment_evidence
