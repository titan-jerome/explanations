from __future__ import annotations

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class DatabaseConfig(BaseModel):
    path: str = "pmscanner.db"


class WatchlistConfig(BaseModel):
    tags: list[str]
    min_volume_24hr: float
    min_liquidity: float
    discovery_interval_seconds: int


class PricingConfig(BaseModel):
    poll_interval_seconds: int


class MoveDetectionConfig(BaseModel):
    zscore_window_minutes: int
    zscore_threshold: float
    abs_delta: float
    abs_delta_window_minutes: int
    stabilize_minutes: int
    cooldown_minutes: int


class NewsEvidenceConfig(BaseModel):
    lookback_hours: float
    lookforward_hours: float
    max_records: int


class CommentsEvidenceConfig(BaseModel):
    lookback_hours: float
    lookforward_hours: float
    max_records: int


class EvidenceConfig(BaseModel):
    news: NewsEvidenceConfig
    comments: CommentsEvidenceConfig


class SynthesisConfig(BaseModel):
    anthropic_model: str
    max_retries: int
    max_tokens: int


class Config(BaseModel):
    database: DatabaseConfig
    watchlist: WatchlistConfig
    pricing: PricingConfig
    move_detection: MoveDetectionConfig
    evidence: EvidenceConfig
    synthesis: SynthesisConfig
    evidence_concurrency: int = Field(default=4)

    anthropic_api_key: str | None = None


def load_config(path: str | Path = "config.yaml") -> Config:
    load_dotenv()
    path = Path(path)
    with path.open("r") as f:
        raw = yaml.safe_load(f)
    raw["anthropic_api_key"] = os.environ.get("ANTHROPIC_API_KEY")
    return Config.model_validate(raw)
