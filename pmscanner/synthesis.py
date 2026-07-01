from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

from pmscanner.clients.anthropic_client import AnthropicSynthesisClient, SynthesisResult
from pmscanner.db import now_ts
from pmscanner.models import Evidence, Market, Move, Synthesis

logger = logging.getLogger(__name__)

NO_EVIDENCE_CATALYST = (
    "No news or community discussion found in the time window around this move. "
    "Unable to identify a likely catalyst."
)


def _fmt_ts(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def build_prompt(market: Market, move: Move, evidence: list[Evidence]) -> str:
    news = [e for e in evidence if e.source_type == "news"]
    comments = [e for e in evidence if e.source_type == "comment"]

    lines = [
        "A Polymarket prediction market experienced a notable price move. "
        "Analyze the evidence below and explain the likely catalyst.",
        "",
        f"Market question: {market.question}",
        f"Move window: {_fmt_ts(move.start_ts)} to {_fmt_ts(move.end_ts)}",
        f"Price before: {move.price_before:.4f}  Price after: {move.price_after:.4f}  "
        f"Magnitude: {move.magnitude:.4f}",
        f"Trigger rule: {move.trigger_rule}",
        "",
        f"News items ({len(news)}):",
    ]
    if news:
        for n in news:
            lines.append(f"- [{_fmt_ts(n.ts)}] {n.text} ({n.source_url})")
    else:
        lines.append("(none found)")

    lines.append("")
    lines.append(f"Community comments ({len(comments)}):")
    if comments:
        for c in comments:
            lines.append(f"- [{_fmt_ts(c.ts)}] {c.text}")
    else:
        lines.append("(none found)")

    lines.append("")
    lines.append(
        "If there is no news and no comment evidence, do not guess or fabricate a catalyst — "
        "say so explicitly with confidence \"low\"."
    )
    return "\n".join(lines)


def _no_evidence_synthesis(move_id: int) -> Synthesis:
    result = SynthesisResult(
        likely_catalyst=NO_EVIDENCE_CATALYST,
        confidence="low",
        supporting_evidence=[],
        bull_case="Insufficient evidence to assess.",
        bear_case="Insufficient evidence to assess.",
        unresolved_disagreement=None,
    )
    return _to_synthesis(move_id, result)


def _to_synthesis(move_id: int, result: SynthesisResult) -> Synthesis:
    return Synthesis(
        move_id=move_id,
        catalyst=result.likely_catalyst,
        confidence=result.confidence,
        bull_case=result.bull_case,
        bear_case=result.bear_case,
        disagreement=result.unresolved_disagreement,
        raw_json=json.dumps(result.model_dump()),
        created_at=now_ts(),
        supporting_evidence=result.supporting_evidence,
    )


async def synthesize_move(
    client: AnthropicSynthesisClient,
    market: Market,
    move: Move,
    move_id: int,
    evidence: list[Evidence],
) -> Synthesis:
    if not evidence:
        logger.info("no evidence found for move %d on market %s; skipping model call", move_id, market.id)
        return _no_evidence_synthesis(move_id)

    prompt = build_prompt(market, move, evidence)
    result = await client.synthesize(prompt)
    return _to_synthesis(move_id, result)
