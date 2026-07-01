from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from pmscanner.models import Evidence, Market, Move, PriceTick, Synthesis

SCHEMA = """
CREATE TABLE IF NOT EXISTS markets (
    id TEXT PRIMARY KEY,
    question TEXT NOT NULL,
    tags TEXT NOT NULL,
    clob_token_id TEXT NOT NULL,
    event_id TEXT,
    volume_24hr REAL NOT NULL DEFAULT 0,
    liquidity REAL NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    active INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS price_ticks (
    market_id TEXT NOT NULL,
    ts REAL NOT NULL,
    price REAL NOT NULL,
    PRIMARY KEY (market_id, ts)
);
CREATE INDEX IF NOT EXISTS idx_price_ticks_market_ts ON price_ticks (market_id, ts);

CREATE TABLE IF NOT EXISTS moves (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    market_id TEXT NOT NULL,
    start_ts REAL NOT NULL,
    end_ts REAL NOT NULL,
    price_before REAL NOT NULL,
    price_after REAL NOT NULL,
    magnitude REAL NOT NULL,
    trigger_rule TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_moves_market ON moves (market_id);

CREATE TABLE IF NOT EXISTS evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    move_id INTEGER NOT NULL,
    source_type TEXT NOT NULL,
    source_url TEXT,
    text TEXT NOT NULL,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_evidence_move ON evidence (move_id);

CREATE TABLE IF NOT EXISTS syntheses (
    move_id INTEGER UNIQUE NOT NULL,
    catalyst TEXT NOT NULL,
    confidence TEXT NOT NULL,
    bull_case TEXT NOT NULL,
    bear_case TEXT NOT NULL,
    disagreement TEXT,
    raw_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
"""


class Database:
    def __init__(self, path: str | Path):
        self.path = str(path)
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.path, timeout=30)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # -- markets --------------------------------------------------------

    def upsert_market(self, market: Market) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO markets (id, question, tags, clob_token_id, event_id,
                                      volume_24hr, liquidity, created_at, active)
                VALUES (:id, :question, :tags, :clob_token_id, :event_id,
                        :volume_24hr, :liquidity, :created_at, :active)
                ON CONFLICT(id) DO UPDATE SET
                    question=excluded.question,
                    tags=excluded.tags,
                    clob_token_id=excluded.clob_token_id,
                    event_id=excluded.event_id,
                    volume_24hr=excluded.volume_24hr,
                    liquidity=excluded.liquidity,
                    active=excluded.active
                """,
                {
                    "id": market.id,
                    "question": market.question,
                    "tags": json.dumps(market.tags),
                    "clob_token_id": market.clob_token_id,
                    "event_id": market.event_id,
                    "volume_24hr": market.volume_24hr,
                    "liquidity": market.liquidity,
                    "created_at": market.created_at,
                    "active": int(market.active),
                },
            )

    def deactivate_market(self, market_id: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE markets SET active = 0 WHERE id = ?", (market_id,))

    def get_active_markets(self) -> list[Market]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM markets WHERE active = 1").fetchall()
        return [_row_to_market(r) for r in rows]

    def get_market(self, market_id: str) -> Market | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM markets WHERE id = ?", (market_id,)).fetchone()
        return _row_to_market(row) if row else None

    # -- price ticks ------------------------------------------------------

    def insert_price_tick(self, tick: PriceTick) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO price_ticks (market_id, ts, price) VALUES (?, ?, ?)",
                (tick.market_id, tick.ts, tick.price),
            )

    def get_ticks_since(self, market_id: str, since_ts: float) -> list[PriceTick]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM price_ticks WHERE market_id = ? AND ts >= ? ORDER BY ts ASC",
                (market_id, since_ts),
            ).fetchall()
        return [PriceTick(market_id=r["market_id"], ts=r["ts"], price=r["price"]) for r in rows]

    # -- moves ------------------------------------------------------------

    def insert_move(self, move: Move) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO moves (market_id, start_ts, end_ts, price_before, price_after,
                                    magnitude, trigger_rule)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    move.market_id,
                    move.start_ts,
                    move.end_ts,
                    move.price_before,
                    move.price_after,
                    move.magnitude,
                    move.trigger_rule,
                ),
            )
            return cur.lastrowid

    def get_move(self, move_id: int) -> Move | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM moves WHERE id = ?", (move_id,)).fetchone()
        return _row_to_move(row) if row else None

    def get_recent_moves(
        self,
        since_ts: float | None = None,
        market_id: str | None = None,
        limit: int = 20,
    ) -> list[Move]:
        query = "SELECT * FROM moves WHERE 1=1"
        params: list = []
        if since_ts is not None:
            query += " AND start_ts >= ?"
            params.append(since_ts)
        if market_id is not None:
            query += " AND market_id = ?"
            params.append(market_id)
        query += " ORDER BY start_ts DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [_row_to_move(r) for r in rows]

    # -- evidence -----------------------------------------------------------

    def insert_evidence(self, evidence: Evidence) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO evidence (move_id, source_type, source_url, text, ts)
                VALUES (?, ?, ?, ?, ?)
                """,
                (evidence.move_id, evidence.source_type, evidence.source_url, evidence.text, evidence.ts),
            )
            return cur.lastrowid

    def get_evidence_for_move(self, move_id: int) -> list[Evidence]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM evidence WHERE move_id = ? ORDER BY ts ASC", (move_id,)
            ).fetchall()
        return [
            Evidence(
                id=r["id"],
                move_id=r["move_id"],
                source_type=r["source_type"],
                source_url=r["source_url"],
                text=r["text"],
                ts=r["ts"],
            )
            for r in rows
        ]

    # -- syntheses ------------------------------------------------------------

    def upsert_synthesis(self, synthesis: Synthesis) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO syntheses (move_id, catalyst, confidence, bull_case, bear_case,
                                        disagreement, raw_json, created_at)
                VALUES (:move_id, :catalyst, :confidence, :bull_case, :bear_case,
                        :disagreement, :raw_json, :created_at)
                ON CONFLICT(move_id) DO UPDATE SET
                    catalyst=excluded.catalyst,
                    confidence=excluded.confidence,
                    bull_case=excluded.bull_case,
                    bear_case=excluded.bear_case,
                    disagreement=excluded.disagreement,
                    raw_json=excluded.raw_json,
                    created_at=excluded.created_at
                """,
                {
                    "move_id": synthesis.move_id,
                    "catalyst": synthesis.catalyst,
                    "confidence": synthesis.confidence,
                    "bull_case": synthesis.bull_case,
                    "bear_case": synthesis.bear_case,
                    "disagreement": synthesis.disagreement,
                    "raw_json": synthesis.raw_json,
                    "created_at": synthesis.created_at,
                },
            )

    def get_synthesis_for_move(self, move_id: int) -> Synthesis | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM syntheses WHERE move_id = ?", (move_id,)).fetchone()
        return _row_to_synthesis(row) if row else None

    def get_recent_syntheses(
        self,
        since_ts: float | None = None,
        market_id: str | None = None,
        confidence: str | None = None,
        limit: int = 20,
    ) -> list[tuple[Move, Synthesis]]:
        query = """
            SELECT m.*, s.catalyst, s.confidence, s.bull_case, s.bear_case,
                   s.disagreement, s.raw_json, s.created_at as synth_created_at
            FROM moves m
            JOIN syntheses s ON s.move_id = m.id
            WHERE 1=1
        """
        params: list = []
        if since_ts is not None:
            query += " AND m.start_ts >= ?"
            params.append(since_ts)
        if market_id is not None:
            query += " AND m.market_id = ?"
            params.append(market_id)
        if confidence is not None:
            query += " AND s.confidence = ?"
            params.append(confidence)
        query += " ORDER BY m.start_ts DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        results = []
        for r in rows:
            move = _row_to_move(r)
            synthesis = Synthesis(
                move_id=r["id"],
                catalyst=r["catalyst"],
                confidence=r["confidence"],
                bull_case=r["bull_case"],
                bear_case=r["bear_case"],
                disagreement=r["disagreement"],
                raw_json=r["raw_json"],
                created_at=r["synth_created_at"],
                supporting_evidence=json.loads(r["raw_json"]).get("supporting_evidence", []),
            )
            results.append((move, synthesis))
        return results


def _row_to_market(row: sqlite3.Row) -> Market:
    return Market(
        id=row["id"],
        question=row["question"],
        tags=json.loads(row["tags"]),
        clob_token_id=row["clob_token_id"],
        event_id=row["event_id"],
        volume_24hr=row["volume_24hr"],
        liquidity=row["liquidity"],
        created_at=row["created_at"],
        active=bool(row["active"]),
    )


def _row_to_move(row: sqlite3.Row) -> Move:
    return Move(
        id=row["id"],
        market_id=row["market_id"],
        start_ts=row["start_ts"],
        end_ts=row["end_ts"],
        price_before=row["price_before"],
        price_after=row["price_after"],
        magnitude=row["magnitude"],
        trigger_rule=row["trigger_rule"],
    )


def _row_to_synthesis(row: sqlite3.Row) -> Synthesis:
    raw = json.loads(row["raw_json"])
    return Synthesis(
        move_id=row["move_id"],
        catalyst=row["catalyst"],
        confidence=row["confidence"],
        bull_case=row["bull_case"],
        bear_case=row["bear_case"],
        disagreement=row["disagreement"],
        raw_json=row["raw_json"],
        created_at=row["created_at"],
        supporting_evidence=raw.get("supporting_evidence", []),
    )


def now_ts() -> float:
    return time.time()
