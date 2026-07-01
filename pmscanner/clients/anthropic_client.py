from __future__ import annotations

import logging
from typing import Literal

import anthropic
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class SynthesisResult(BaseModel):
    likely_catalyst: str
    confidence: Literal["high", "medium", "low"]
    supporting_evidence: list[str]
    bull_case: str
    bear_case: str
    unresolved_disagreement: str | None


class AnthropicSynthesisClient:
    def __init__(self, api_key: str, model: str, max_tokens: int, max_retries: int = 2):
        self._client = anthropic.AsyncAnthropic(api_key=api_key)
        self.model = model
        self.max_tokens = max_tokens
        self.max_retries = max_retries

    async def synthesize(self, prompt: str) -> SynthesisResult:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = await self._client.messages.parse(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    messages=[{"role": "user", "content": prompt}],
                    output_format=SynthesisResult,
                )
                return response.parsed_output
            except Exception as exc:  # malformed/refused output, transient API error
                last_exc = exc
                logger.warning("synthesis attempt %d/%d failed: %s", attempt + 1, self.max_retries + 1, exc)
        raise RuntimeError(f"synthesis failed after {self.max_retries + 1} attempts") from last_exc
