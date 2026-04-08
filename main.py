"""
main.py
--------
Entry point of the Bitget AI Scalping Agent.

Orchestrates the full data -> technical -> strategy -> risk -> execution pipeline
inside a tight real-time loop.  Each iteration targets < 200 ms.

Usage:
    python main.py
"""

from __future__ import annotations

import signal
import sys
import time

from core.config import Config
from core.logger import get_logger
from core.executor import Executor
from agents.data_agent import DataAgent
from agents.technical_agent import TechnicalAgent
from agents.strategy_agent import StrategyAgent
from agents.risk_agent import RiskAgent
from agents.scanner_agent import ScannerAgent
from services.telegram_bot import TelegramBot
from utils.helpers import elapsed_ms, now_utc

logger = get_logger("main")

# ── Graceful shutdown ──────────────────────────────────────────────────────────
_running = True


def _handle_signal(sig, frame) -> None:       # noqa: ANN001
    global _running
    logger.info("Shutdown signal received (%s) -- stopping gracefully...", sig)
    _running = False


signal.signal(signal.SIGINT, _handle_signal)
signal.signal(signal.SIGTERM, _handle_signal)


# ── Main loop ─────────────────────────────────────────────────────────────────

def run() -> None:
    """Initialise agents and enter the trading loop."""

    logger.info("=" * 60)
    logger.info("  Bitget AI Scalping Agent  |  mode=%s", Config.TRADE_MODE.upper())
    logger.info("  Symbol=%-10s  TF=%-4s  Interval=%ds",
                Config.SYMBOL, Config.TIMEFRAME, Config.LOOP_INTERVAL_SECONDS)
    logger.info("=" * 60)

    # Validate config before anything else
    Config.validate()

    # Instantiate agents (each owns its own state / connections)
    data_agent      = DataAgent()
    technical_agent = TechnicalAgent()
    strategy_agent  = StrategyAgent()
    risk_agent      = RiskAgent()
    scanner_agent   = ScannerAgent()
    executor        = Executor()

    # ── Telegram Bot ──────────────────────────────────────────────────────────
    telegram = TelegramBot()
    telegram.executor = executor
    telegram.risk_agent = risk_agent
    telegram.scanner = scanner_agent
    telegram.start()

    iteration = 0

    while _running:
        iteration += 1
        loop_start = time.perf_counter()

        logger.info("-- Cycle #%d | %s --", iteration, now_utc())

        try:
            # ── 1. Fetch market data ──────────────────────────────────────────
            market_data = data_agent.fetch()
            if market_data is None:
                logger.warning("No market data -- skipping cycle")
                _sleep(Config.LOOP_INTERVAL_SECONDS)
                continue

            current_price: float = market_data["price"]

            # ── 1b. Check existing position exits ────────────────────────────
            closed = executor.check_exits(current_price)
            for pos in closed:
                risk_agent.record_trade_close(pos.pnl or 0.0)
                telegram.notify_trade_close(pos)

            # ── 2. Technical analysis ─────────────────────────────────────────
            technical = technical_agent.analyse(market_data)
            if technical is None:
                logger.warning("Technical analysis failed -- skipping cycle")
                _sleep(Config.LOOP_INTERVAL_SECONDS)
                continue

            # ── Update Telegram state ─────────────────────────────────────────
            telegram.update_state(
                technical=technical,
                market_data=market_data,
                iteration=iteration,
            )

            # ── 3. Strategy decision ──────────────────────────────────────────
            proposal = strategy_agent.decide(technical, market_data)
            if proposal is None:
                logger.warning("Strategy agent returned None -- skipping cycle")
                _sleep(Config.LOOP_INTERVAL_SECONDS)
                continue

            # Notify Telegram of non-HOLD signals
            telegram.notify_signal(
                proposal.get("action", "HOLD"), technical, market_data
            )

            # ── 4. Risk validation ────────────────────────────────────────────
            risk_result = risk_agent.validate(proposal)

            if not risk_result["approved"]:
                logger.info(
                    "Trade BLOCKED by RiskAgent | reason=%s", risk_result["reason"]
                )
                telegram.notify_risk_block(risk_result["reason"])
                _log_cycle_summary(technical, proposal, risk_result, loop_start)
                _sleep(Config.LOOP_INTERVAL_SECONDS)
                continue

            # ── 5. Execute trade ──────────────────────────────────────────────
            position = executor.execute(proposal)
            if position:
                risk_agent.record_trade_open()
                telegram.notify_trade_open(position)

            _log_cycle_summary(technical, proposal, risk_result, loop_start)

        except Exception as exc:
            logger.exception("Unhandled error in main loop: %s", exc)
            telegram.notify_error(str(exc))

        _sleep(Config.LOOP_INTERVAL_SECONDS)

    # ── Cleanup ───────────────────────────────────────────────────────────────
    telegram.stop()
    logger.info("Agent stopped cleanly. Open positions: %d", executor.open_count)


# ── Utility ───────────────────────────────────────────────────────────────────

def _sleep(seconds: int) -> None:
    """Interruptible sleep -- checks _running flag every 0.5 s."""
    global _running
    deadline = time.monotonic() + seconds
    while _running and time.monotonic() < deadline:
        time.sleep(0.5)


def _log_cycle_summary(
    technical: dict,
    proposal: dict,
    risk: dict,
    loop_start: float,
) -> None:
    ms = elapsed_ms(loop_start)
    logger.info(
        "Cycle summary | signal=%s action=%s approved=%s | RSI=%.2f | "
        "EMA_f=%.4f EMA_s=%.4f | %.1f ms",
        technical.get("signal"),
        proposal.get("action"),
        risk.get("approved"),
        technical.get("rsi", 0),
        technical.get("ema_fast", 0),
        technical.get("ema_slow", 0),
        ms,
    )
    if ms > 200:
        logger.warning("Cycle exceeded 200 ms target: %.1f ms", ms)


if __name__ == "__main__":
    run()
