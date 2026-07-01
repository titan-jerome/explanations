from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import datetime, timezone

from rich.console import Console
from rich.table import Table

from pmscanner.clients.clob import ClobClient
from pmscanner.clients.gamma import GammaClient
from pmscanner.config import Config, load_config
from pmscanner.db import Database, now_ts
from pmscanner.detection import MoveDetector
from pmscanner.discovery import discover_markets
from pmscanner.pricing import poll_prices
from pmscanner.service import Service

console = Console()


def _setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)


def cmd_init_db(args: argparse.Namespace, config: Config) -> None:
    Database(config.database.path)
    console.print(f"[green]Initialized database at {config.database.path}[/green]")


def cmd_discover_once(args: argparse.Namespace, config: Config) -> None:
    async def run() -> None:
        db = Database(config.database.path)
        gamma = GammaClient()
        try:
            result = await discover_markets(config, gamma, db)
        finally:
            await gamma.aclose()
        console.print(f"[green]Discovery complete:[/green] {result}")
        markets = db.get_active_markets()
        table = Table(title=f"Active markets ({len(markets)})")
        table.add_column("id")
        table.add_column("question")
        table.add_column("vol24h", justify="right")
        table.add_column("liquidity", justify="right")
        for m in markets[:25]:
            table.add_row(m.id, m.question, f"{m.volume_24hr:,.0f}", f"{m.liquidity:,.0f}")
        console.print(table)

    asyncio.run(run())


def cmd_poll_once(args: argparse.Namespace, config: Config) -> None:
    async def run() -> None:
        db = Database(config.database.path)
        clob = ClobClient()
        try:
            count = await poll_prices(clob, db)
        finally:
            await clob.aclose()
        console.print(f"[green]Polled prices for {count} market(s).[/green]")

    asyncio.run(run())


def cmd_detect(args: argparse.Namespace, config: Config) -> None:
    db = Database(config.database.path)
    markets = [db.get_market(args.market)] if args.market else db.get_active_markets()
    markets = [m for m in markets if m is not None]
    detector = MoveDetector(config.move_detection)
    total_moves = 0
    for market in markets:
        ticks = db.get_ticks_since(market.id, since_ts=0)
        if not ticks:
            continue
        # Replay tick-by-tick so the debounce state machine sees each poll in order.
        for i in range(len(ticks)):
            move = detector.process(market.id, ticks[: i + 1])
            if move is not None:
                total_moves += 1
                console.print(
                    f"[yellow]MOVE[/yellow] {market.question!r} "
                    f"{move.price_before:.3f} -> {move.price_after:.3f} "
                    f"({move.trigger_rule}, magnitude={move.magnitude:.3f})"
                )
    if total_moves == 0:
        console.print("[dim]No moves detected in stored tick history.[/dim]")


def cmd_run(args: argparse.Namespace, config: Config) -> None:
    if not config.anthropic_api_key:
        console.print(
            "[yellow]Warning: ANTHROPIC_API_KEY not set. Moves will be detected and evidence "
            "gathered, but synthesis will be skipped.[/yellow]"
        )

    async def run() -> None:
        service = Service(config)
        console.print("[green]Starting pmscanner service (discovery + pricing + detection loops)...[/green]")
        try:
            await service.run_forever()
        except asyncio.CancelledError:
            pass

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        console.print("\n[dim]Stopped.[/dim]")


def cmd_report(args: argparse.Namespace, config: Config) -> None:
    db = Database(config.database.path)
    since_ts = now_ts() - args.since_hours * 3600
    rows = db.get_recent_syntheses(
        since_ts=since_ts, market_id=args.market, confidence=args.confidence, limit=args.limit
    )
    if not rows:
        console.print("[dim]No synthesized events match the given filters.[/dim]")
        return

    for move, synthesis in rows:
        market = db.get_market(move.market_id)
        question = market.question if market else move.market_id
        start = datetime.fromtimestamp(move.start_ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        console.print(
            f"\n[bold]{start}[/bold]  [cyan]{question}[/cyan]  "
            f"({move.price_before:.3f} -> {move.price_after:.3f}, {move.trigger_rule})"
        )
        console.print(f"  [bold]Confidence:[/bold] {synthesis.confidence}")
        console.print(f"  [bold]Catalyst:[/bold] {synthesis.catalyst}")
        console.print(f"  [bold]Bull case:[/bold] {synthesis.bull_case}")
        console.print(f"  [bold]Bear case:[/bold] {synthesis.bear_case}")
        if synthesis.disagreement:
            console.print(f"  [bold]Unresolved disagreement:[/bold] {synthesis.disagreement}")
        if synthesis.supporting_evidence:
            console.print("  [bold]Supporting evidence:[/bold]")
            for item in synthesis.supporting_evidence:
                console.print(f"    - {item}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pmscanner", description="Prediction market reasoning scanner")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="Initialize the SQLite database").set_defaults(func=cmd_init_db)
    sub.add_parser("discover-once", help="Run one discovery cycle against Gamma").set_defaults(
        func=cmd_discover_once
    )
    sub.add_parser("poll-once", help="Run one price poll cycle against CLOB").set_defaults(func=cmd_poll_once)

    detect_parser = sub.add_parser("detect", help="Replay stored ticks through the move detector")
    detect_parser.add_argument("--market", help="Limit to a single market id")
    detect_parser.set_defaults(func=cmd_detect)

    sub.add_parser("run", help="Run the continuous scanner service").set_defaults(func=cmd_run)

    report_parser = sub.add_parser("report", help="Print recent flagged events and their syntheses")
    report_parser.add_argument("--since-hours", type=float, default=168.0, help="Only show events from the last N hours (default 168 = 7 days)")
    report_parser.add_argument("--market", help="Limit to a single market id")
    report_parser.add_argument("--confidence", choices=["high", "medium", "low"], help="Limit to a confidence level")
    report_parser.add_argument("--limit", type=int, default=20, help="Max number of events to show")
    report_parser.set_defaults(func=cmd_report)

    return parser


def main() -> None:
    _setup_logging()
    parser = build_parser()
    args = parser.parse_args()
    config = load_config(args.config)
    args.func(args, config)


if __name__ == "__main__":
    main()
