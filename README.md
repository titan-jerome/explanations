# pmscanner — Prediction Market Reasoning Scanner

A continuously-running research/monitoring tool that watches Polymarket markets,
detects meaningful price moves, and synthesizes a short explanation of *why* a
move likely happened by combining time-aligned news (GDELT) with mined
narratives from Polymarket's own comment threads.

This is **not a trading bot**: it never places orders, tracks positions, or
signs wallet transactions. Every API it calls is a public, unauthenticated
read endpoint.

## Pipeline

1. **Discovery** — polls Gamma `/events` for markets under configured tag(s)
   that clear a volume/liquidity floor; tracks them in SQLite; drops
   closed/resolved markets.
2. **Pricing** — polls CLOB midpoint for every watched market on a short
   interval; appends to a per-market price time series.
3. **Detection** — a debounced state machine flags a move when either an
   absolute-delta rule or a rolling z-score rule fires, and finalizes it once
   price stabilizes for a configurable quiet period.
4. **Evidence** — on a detected move, concurrently queries GDELT for
   time-windowed news and Gamma for time-windowed event comments.
5. **Synthesis** — sends the move + evidence to the Anthropic API for a
   structured `{likely_catalyst, confidence, supporting_evidence, bull_case,
   bear_case, unresolved_disagreement}` JSON verdict. If no news and no
   comments were found, it says so explicitly rather than guessing.
6. **Reporting** — a terminal `report` command filters and prints past events.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

cp config.example.yaml config.yaml   # tune watchlist tags, thresholds, windows
cp .env.example .env                 # set ANTHROPIC_API_KEY
```

All tunables (watchlist tags, volume/liquidity floor, poll intervals, move
thresholds, evidence windows, Anthropic model/limits) live in `config.yaml` —
nothing is hardcoded in code. `ANTHROPIC_API_KEY` comes from `.env` /
environment. Without a key set, the scanner still discovers markets, polls
prices, detects moves, and gathers evidence — it just skips the synthesis
call and logs a warning, rather than failing.

## CLI

```bash
pmscanner init-db          # create the SQLite schema
pmscanner discover-once    # one discovery cycle against Gamma (prints active markets)
pmscanner poll-once        # one price poll cycle against CLOB
pmscanner detect [--market ID]  # replay stored ticks through the move detector (dry run)
pmscanner run              # run the continuous service (discovery + pricing + detection + evidence + synthesis)
pmscanner report [--since-hours N] [--market ID] [--confidence high|medium|low] [--limit N]
```

`--config path/to/config.yaml` works on every subcommand (defaults to
`./config.yaml`).

## Data model (SQLite)

- `markets(id, question, tags, clob_token_id, event_id, volume_24hr, liquidity, created_at, active)`
  — `clob_token_id` and `event_id` are operationally required beyond the base
  spec: the former to poll CLOB prices, the latter because Gamma comments are
  keyed by event, not market.
- `price_ticks(market_id, ts, price)`
- `moves(id, market_id, start_ts, end_ts, price_before, price_after, magnitude, trigger_rule)`
- `evidence(id, move_id, source_type["news"|"comment"], source_url, text, ts)`
- `syntheses(move_id, catalyst, confidence, bull_case, bear_case, disagreement, raw_json, created_at)`

## Testing

```bash
.venv/bin/pytest
```

The offline suite (54 tests) covers the pure move-detection state machine
against hand-computed synthetic tick sequences, DB CRUD against a temp
SQLite file, and the Gamma/CLOB/GDELT clients + evidence/synthesis pipeline
against mocked HTTP (`respx`) and a fake Anthropic client — no network or API
key required.

The pipeline has also been exercised live end-to-end during development:
real Gamma discovery (68 markets across politics/crypto tags), real CLOB
price polling, real GDELT news search, real Gamma comment mining (including
graceful handling of GDELT's shared-IP rate limiting), and the
no-`ANTHROPIC_API_KEY` skip path. Live synthesis itself (an actual Anthropic
API call) was not smoke-tested in the build environment because no API key
was available there — set `ANTHROPIC_API_KEY` and run `pmscanner run` against
a real detected move to exercise that last leg.

## Non-goals

No order placement, no wallet/position tracking, no "smart money" analysis,
no web dashboard. No endpoint requiring an API key or wallet signature is
ever called.

## Known limitation

The absolute-delta rule's "still moving" check reuses the same trailing
window as its trigger check, so a single sharp jump can take up to
`abs_delta_window_minutes + stabilize_minutes` to finalize into a `moves`
row (bounded by, not equal to, that sum — see `pmscanner/detection.py`).
Shrink `abs_delta_window_minutes` in `config.yaml` for faster resolution at
the cost of more false triggers.
