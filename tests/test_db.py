from __future__ import annotations

import json
import time

import pytest

from pmscanner.db import Database
from pmscanner.models import Evidence, Market, Move, PriceTick, Synthesis


@pytest.fixture
def db(tmp_path):
    return Database(tmp_path / "test.db")


def _market(id="m1", **overrides) -> Market:
    base = dict(
        id=id,
        question="Will X happen?",
        tags=["politics"],
        clob_token_id="tok1",
        event_id="e1",
        volume_24hr=1000.0,
        liquidity=500.0,
        created_at=time.time(),
    )
    base.update(overrides)
    return Market(**base)


def test_upsert_and_get_market(db):
    db.upsert_market(_market())
    m = db.get_market("m1")
    assert m.question == "Will X happen?"
    assert m.tags == ["politics"]
    assert m.active is True


def test_upsert_market_updates_existing(db):
    db.upsert_market(_market())
    db.upsert_market(_market(question="Updated question?", volume_24hr=2000.0))
    m = db.get_market("m1")
    assert m.question == "Updated question?"
    assert m.volume_24hr == 2000.0


def test_deactivate_market_excludes_from_active_list(db):
    db.upsert_market(_market(id="m1"))
    db.upsert_market(_market(id="m2"))
    db.deactivate_market("m1")
    active = db.get_active_markets()
    assert {m.id for m in active} == {"m2"}


def test_price_ticks_insert_and_query(db):
    db.upsert_market(_market())
    now = time.time()
    db.insert_price_tick(PriceTick(market_id="m1", ts=now - 100, price=0.4))
    db.insert_price_tick(PriceTick(market_id="m1", ts=now, price=0.5))
    ticks = db.get_ticks_since("m1", since_ts=now - 50)
    assert len(ticks) == 1
    assert ticks[0].price == 0.5


def test_price_tick_duplicate_ts_ignored(db):
    db.upsert_market(_market())
    now = time.time()
    db.insert_price_tick(PriceTick(market_id="m1", ts=now, price=0.4))
    db.insert_price_tick(PriceTick(market_id="m1", ts=now, price=0.9))  # same (market_id, ts) -> ignored
    ticks = db.get_ticks_since("m1", since_ts=0)
    assert len(ticks) == 1
    assert ticks[0].price == 0.4


def test_move_insert_and_get(db):
    db.upsert_market(_market())
    move = Move(
        market_id="m1", start_ts=1.0, end_ts=2.0, price_before=0.4, price_after=0.6,
        magnitude=0.2, trigger_rule="abs_delta",
    )
    move_id = db.insert_move(move)
    fetched = db.get_move(move_id)
    assert fetched.magnitude == 0.2
    assert fetched.trigger_rule == "abs_delta"


def test_get_recent_moves_filters_by_market_and_time(db):
    db.upsert_market(_market(id="m1"))
    db.upsert_market(_market(id="m2"))
    db.insert_move(Move(market_id="m1", start_ts=100, end_ts=110, price_before=0.1, price_after=0.2, magnitude=0.1, trigger_rule="abs_delta"))
    db.insert_move(Move(market_id="m2", start_ts=200, end_ts=210, price_before=0.3, price_after=0.4, magnitude=0.1, trigger_rule="zscore"))

    only_m1 = db.get_recent_moves(market_id="m1")
    assert len(only_m1) == 1
    assert only_m1[0].market_id == "m1"

    since_150 = db.get_recent_moves(since_ts=150)
    assert len(since_150) == 1
    assert since_150[0].market_id == "m2"


def test_evidence_insert_and_get(db):
    db.upsert_market(_market())
    move_id = db.insert_move(Move(market_id="m1", start_ts=1, end_ts=2, price_before=0.1, price_after=0.2, magnitude=0.1, trigger_rule="abs_delta"))
    db.insert_evidence(Evidence(move_id=move_id, source_type="news", text="article text", ts=1.5, source_url="http://x"))
    db.insert_evidence(Evidence(move_id=move_id, source_type="comment", text="comment text", ts=1.6))
    ev = db.get_evidence_for_move(move_id)
    assert len(ev) == 2
    assert {e.source_type for e in ev} == {"news", "comment"}


def test_synthesis_upsert_and_recent_query(db):
    db.upsert_market(_market())
    move_id = db.insert_move(Move(market_id="m1", start_ts=1, end_ts=2, price_before=0.1, price_after=0.2, magnitude=0.1, trigger_rule="abs_delta"))
    synthesis = Synthesis(
        move_id=move_id,
        catalyst="test catalyst",
        confidence="high",
        bull_case="bull",
        bear_case="bear",
        disagreement=None,
        raw_json=json.dumps({"supporting_evidence": ["a", "b"]}),
        created_at=time.time(),
    )
    db.upsert_synthesis(synthesis)

    fetched = db.get_synthesis_for_move(move_id)
    assert fetched.catalyst == "test catalyst"
    assert fetched.supporting_evidence == ["a", "b"]

    recent = db.get_recent_syntheses(limit=10)
    assert len(recent) == 1
    move, synth = recent[0]
    assert move.market_id == "m1"
    assert synth.confidence == "high"


def test_synthesis_upsert_overwrites(db):
    db.upsert_market(_market())
    move_id = db.insert_move(Move(market_id="m1", start_ts=1, end_ts=2, price_before=0.1, price_after=0.2, magnitude=0.1, trigger_rule="abs_delta"))
    db.upsert_synthesis(Synthesis(move_id=move_id, catalyst="v1", confidence="low", bull_case="b", bear_case="b", disagreement=None, raw_json="{}", created_at=1))
    db.upsert_synthesis(Synthesis(move_id=move_id, catalyst="v2", confidence="high", bull_case="b", bear_case="b", disagreement=None, raw_json="{}", created_at=2))
    fetched = db.get_synthesis_for_move(move_id)
    assert fetched.catalyst == "v2"
    assert fetched.confidence == "high"


def test_recent_syntheses_confidence_filter(db):
    db.upsert_market(_market())
    m1 = db.insert_move(Move(market_id="m1", start_ts=1, end_ts=2, price_before=0.1, price_after=0.2, magnitude=0.1, trigger_rule="abs_delta"))
    m2 = db.insert_move(Move(market_id="m1", start_ts=3, end_ts=4, price_before=0.1, price_after=0.2, magnitude=0.1, trigger_rule="abs_delta"))
    db.upsert_synthesis(Synthesis(move_id=m1, catalyst="c1", confidence="low", bull_case="b", bear_case="b", disagreement=None, raw_json="{}", created_at=1))
    db.upsert_synthesis(Synthesis(move_id=m2, catalyst="c2", confidence="high", bull_case="b", bear_case="b", disagreement=None, raw_json="{}", created_at=2))

    high_only = db.get_recent_syntheses(confidence="high")
    assert len(high_only) == 1
    assert high_only[0][1].catalyst == "c2"
