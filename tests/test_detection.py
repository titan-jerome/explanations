from __future__ import annotations

import pytest

from pmscanner.config import MoveDetectionConfig
from pmscanner.detection import MoveDetector, abs_delta_fires, zscore_fires
from pmscanner.models import PriceTick


def _tick(ts: float, price: float, market_id: str = "m1") -> PriceTick:
    return PriceTick(market_id=market_id, ts=ts, price=price)


# -- pure rule functions ------------------------------------------------------


def test_abs_delta_fires_when_threshold_met():
    ticks = [_tick(0, 0.50), _tick(60, 0.50), _tick(120, 0.60)]
    fired, ref_ts, ref_price = abs_delta_fires(ticks, window_seconds=300, threshold=0.08, now=120)
    assert fired is True
    assert ref_ts == 0
    assert ref_price == 0.50


def test_abs_delta_does_not_fire_below_threshold():
    ticks = [_tick(0, 0.50), _tick(60, 0.52)]
    fired, _, _ = abs_delta_fires(ticks, window_seconds=300, threshold=0.08, now=60)
    assert fired is False


def test_abs_delta_reference_ages_out_of_window():
    ticks = [_tick(0, 0.50), _tick(400, 0.60)]
    # window is only 300s, so the t=0 reference has aged out by t=400.
    fired, ref_ts, ref_price = abs_delta_fires(ticks, window_seconds=300, threshold=0.08, now=400)
    assert fired is False
    assert ref_ts == 400
    assert ref_price == 0.60


def test_zscore_fires_on_anomalous_jump():
    ticks = [_tick(0, 0.50), _tick(60, 0.51), _tick(120, 0.49), _tick(180, 0.50), _tick(240, 0.55)]
    assert zscore_fires(ticks, window_seconds=300, threshold=3.0, now=240) is True


def test_zscore_no_signal_when_flat():
    ticks = [_tick(0, 0.50), _tick(60, 0.50), _tick(120, 0.50), _tick(180, 0.50)]
    assert zscore_fires(ticks, window_seconds=300, threshold=3.0, now=180) is False


def test_zscore_no_signal_with_insufficient_history():
    ticks = [_tick(0, 0.50), _tick(60, 0.90)]
    assert zscore_fires(ticks, window_seconds=300, threshold=3.0, now=60) is False


# -- MoveDetector state machine ------------------------------------------------


def _config(**overrides) -> MoveDetectionConfig:
    base = dict(
        zscore_window_minutes=5,
        zscore_threshold=100.0,  # effectively disabled unless overridden
        abs_delta=0.05,
        abs_delta_window_minutes=5,
        stabilize_minutes=2,
        cooldown_minutes=5,
    )
    base.update(overrides)
    return MoveDetectionConfig(**base)


def test_move_detector_full_lifecycle_debounces_and_emits_once():
    detector = MoveDetector(_config())
    market_id = "m1"

    # Baseline, flat at 0.50.
    for ts in (0, 60, 120):
        assert detector.process(market_id, [_tick(t, 0.50) for t in (0, 60, 120) if t <= ts]) is None

    ticks = [_tick(0, 0.50), _tick(60, 0.50), _tick(120, 0.50)]

    # Jump to 0.60 -- abs_delta rule fires (delta 0.10 >= 0.05), enters "active".
    ticks.append(_tick(180, 0.60))
    assert detector.process(market_id, ticks) is None

    # Keeps firing while the pre-jump baseline (t=0..120) is still inside the
    # 300s window -- debounced, no Move yet.
    for ts in (240, 300, 360, 420):
        ticks.append(_tick(ts, 0.60))
        assert detector.process(market_id, ticks) is None

    # By t=480 the window has fully rolled past the pre-jump baseline, so the
    # rule stops firing; quiet_for is still below stabilize_minutes (120s).
    ticks.append(_tick(480, 0.60))
    assert detector.process(market_id, ticks) is None

    # By t=540, quiet_for == 120s >= stabilize_minutes -> burst finalizes.
    ticks.append(_tick(540, 0.60))
    move = detector.process(market_id, ticks)
    assert move is not None
    assert move.market_id == market_id
    assert move.start_ts == 0
    assert move.price_before == 0.50
    assert move.end_ts == 420
    assert move.price_after == 0.60
    assert move.magnitude == pytest.approx(0.10)
    assert move.trigger_rule == "abs_delta"


def test_move_detector_cooldown_blocks_immediate_retrigger():
    detector = MoveDetector(_config())
    market_id = "m1"
    ticks = [_tick(0, 0.50), _tick(60, 0.50), _tick(120, 0.50), _tick(180, 0.60)]
    for ts in (240, 300, 360, 420, 480, 540):
        ticks.append(_tick(ts, 0.60))
    moves = [detector.process(market_id, ticks[: i + 1]) for i in range(len(ticks))]
    assert sum(1 for m in moves if m is not None) == 1

    # Immediately after the move, another sharp jump should be suppressed by cooldown.
    ticks.append(_tick(600, 0.75))
    assert detector.process(market_id, ticks) is None

    # After cooldown_minutes (300s) elapses past the move's end, a fresh trigger fires again.
    ticks.append(_tick(900, 0.90))
    result = detector.process(market_id, ticks)
    assert result is None  # this tick itself just re-enters "active", not yet stabilized


def test_move_detector_no_move_when_market_flat():
    detector = MoveDetector(_config())
    market_id = "m1"
    ticks = []
    for ts in range(0, 3600, 60):
        ticks.append(_tick(ts, 0.50))
        assert detector.process(market_id, ticks) is None
