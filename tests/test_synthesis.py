from __future__ import annotations

import time

import pytest

from pmscanner.clients.anthropic_client import SynthesisResult
from pmscanner.models import Evidence, Market, Move
from pmscanner.synthesis import NO_EVIDENCE_CATALYST, build_prompt, synthesize_move


def _market() -> Market:
    return Market(
        id="m1", question="Will X happen?", tags=["politics"], clob_token_id="tok1",
        event_id="e1", volume_24hr=1000, liquidity=500, created_at=time.time(),
    )


def _move() -> Move:
    now = time.time()
    return Move(market_id="m1", start_ts=now - 3600, end_ts=now, price_before=0.5, price_after=0.65, magnitude=0.15, trigger_rule="abs_delta")


class FakeSynthesisClient:
    def __init__(self, result: SynthesisResult):
        self.result = result
        self.prompts = []

    async def synthesize(self, prompt: str) -> SynthesisResult:
        self.prompts.append(prompt)
        return self.result


async def test_synthesize_move_no_evidence_short_circuits_without_calling_client():
    move = _move()
    synthesis = await synthesize_move(client=None, market=_market(), move=move, move_id=1, evidence=[])
    assert synthesis.catalyst == NO_EVIDENCE_CATALYST
    assert synthesis.confidence == "low"
    assert synthesis.supporting_evidence == []
    assert synthesis.disagreement is None


async def test_synthesize_move_calls_client_with_evidence():
    move = _move()
    evidence = [Evidence(move_id=0, source_type="news", text="Some article", ts=move.start_ts, source_url="http://x")]
    result = SynthesisResult(
        likely_catalyst="Breaking news caused the move",
        confidence="high",
        supporting_evidence=["Some article"],
        bull_case="bulls think X",
        bear_case="bears think Y",
        unresolved_disagreement="whether it will last",
    )
    fake_client = FakeSynthesisClient(result)
    synthesis = await synthesize_move(fake_client, _market(), move, move_id=42, evidence=evidence)

    assert synthesis.move_id == 42
    assert synthesis.catalyst == "Breaking news caused the move"
    assert synthesis.confidence == "high"
    assert synthesis.disagreement == "whether it will last"
    assert synthesis.supporting_evidence == ["Some article"]
    assert len(fake_client.prompts) == 1
    assert "Some article" in fake_client.prompts[0]
    assert "Will X happen?" in fake_client.prompts[0]


def test_build_prompt_includes_no_evidence_notice_when_empty():
    prompt = build_prompt(_market(), _move(), evidence=[])
    assert "(none found)" in prompt
    assert "do not guess or fabricate" in prompt


def test_build_prompt_separates_news_and_comments():
    move = _move()
    evidence = [
        Evidence(move_id=0, source_type="news", text="a headline", ts=move.start_ts, source_url="http://a"),
        Evidence(move_id=0, source_type="comment", text="a comment", ts=move.start_ts),
    ]
    prompt = build_prompt(_market(), move, evidence)
    assert "a headline" in prompt
    assert "a comment" in prompt
    assert "News items (1)" in prompt
    assert "Community comments (1)" in prompt
