from __future__ import annotations

import statistics
from dataclasses import dataclass

from pmscanner.config import MoveDetectionConfig
from pmscanner.models import Move, PriceTick


def abs_delta_fires(
    ticks: list[PriceTick], window_seconds: float, threshold: float, now: float
) -> tuple[bool, float | None, float | None]:
    """Compares the current (last) price to the earliest price within the trailing
    window. Fires if the absolute difference meets or exceeds `threshold`.
    Returns (fired, reference_ts, reference_price)."""
    if not ticks:
        return False, None, None
    current = ticks[-1]
    window_start = now - window_seconds
    in_window = [t for t in ticks if t.ts >= window_start]
    if not in_window:
        return False, None, None
    reference = in_window[0]
    fired = abs(current.price - reference.price) >= threshold
    return fired, reference.ts, reference.price


def zscore_fires(ticks: list[PriceTick], window_seconds: float, threshold: float, now: float) -> bool:
    """Computes the z-score of the current (last) price against the mean/stdev of
    prior ticks within the trailing window (excluding the current tick itself)."""
    if not ticks:
        return False
    current = ticks[-1]
    window_start = now - window_seconds
    baseline = [t.price for t in ticks[:-1] if t.ts >= window_start]
    if len(baseline) < 2:
        return False
    mean = statistics.mean(baseline)
    stdev = statistics.pstdev(baseline)
    if stdev == 0:
        return False
    z = abs(current.price - mean) / stdev
    return z >= threshold


@dataclass
class _MarketState:
    phase: str = "idle"  # idle | active | cooldown
    move_start_ts: float | None = None
    price_before: float | None = None
    last_trigger_ts: float | None = None
    last_trigger_price: float | None = None
    trigger_rule: str | None = None
    cooldown_until: float | None = None


class MoveDetector:
    """Stateful, per-market move detector. Feed it the full known tick history for
    a market (ascending by ts) on every poll cycle via `process`; it returns a
    completed `Move` once a burst of triggering ticks stabilizes for
    `stabilize_minutes`, or None otherwise. Pure in-memory state, no I/O."""

    def __init__(self, config: MoveDetectionConfig):
        self.config = config
        self._state: dict[str, _MarketState] = {}

    def process(self, market_id: str, ticks: list[PriceTick]) -> Move | None:
        if not ticks:
            return None
        now = ticks[-1].ts
        current_price = ticks[-1].price
        state = self._state.setdefault(market_id, _MarketState())

        if state.phase == "cooldown":
            if now >= state.cooldown_until:
                state.phase = "idle"
            else:
                return None

        abs_window_seconds = self.config.abs_delta_window_minutes * 60
        zscore_window_seconds = self.config.zscore_window_minutes * 60

        abs_fired, abs_ref_ts, abs_ref_price = abs_delta_fires(
            ticks, abs_window_seconds, self.config.abs_delta, now
        )
        z_fired = zscore_fires(ticks, zscore_window_seconds, self.config.zscore_threshold, now)
        fired = abs_fired or z_fired
        rule_name = "abs_delta" if abs_fired else ("zscore" if z_fired else None)

        if state.phase == "idle":
            if fired:
                state.phase = "active"
                state.move_start_ts = abs_ref_ts if abs_fired else now
                state.price_before = abs_ref_price if abs_fired else current_price
                state.last_trigger_ts = now
                state.last_trigger_price = current_price
                state.trigger_rule = rule_name
            return None

        # phase == "active"
        if fired:
            state.last_trigger_ts = now
            state.last_trigger_price = current_price
            return None

        quiet_for = now - state.last_trigger_ts
        if quiet_for >= self.config.stabilize_minutes * 60:
            move = Move(
                market_id=market_id,
                start_ts=state.move_start_ts,
                end_ts=state.last_trigger_ts,
                price_before=state.price_before,
                price_after=state.last_trigger_price,
                magnitude=abs(state.last_trigger_price - state.price_before),
                trigger_rule=state.trigger_rule,
            )
            state.phase = "cooldown"
            state.cooldown_until = now + self.config.cooldown_minutes * 60
            return move
        return None
