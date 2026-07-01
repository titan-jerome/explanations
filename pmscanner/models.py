from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Market:
    id: str
    question: str
    tags: list[str]
    clob_token_id: str
    event_id: str | None
    volume_24hr: float
    liquidity: float
    created_at: float
    active: bool = True


@dataclass
class PriceTick:
    market_id: str
    ts: float
    price: float


@dataclass
class Move:
    market_id: str
    start_ts: float
    end_ts: float
    price_before: float
    price_after: float
    magnitude: float
    trigger_rule: str
    id: int | None = None


@dataclass
class Evidence:
    move_id: int
    source_type: str  # "news" | "comment"
    text: str
    ts: float
    source_url: str | None = None
    id: int | None = None


@dataclass
class Synthesis:
    move_id: int
    catalyst: str
    confidence: str  # "high" | "medium" | "low"
    bull_case: str
    bear_case: str
    disagreement: str | None
    raw_json: str
    created_at: float
    supporting_evidence: list[str] = field(default_factory=list)
