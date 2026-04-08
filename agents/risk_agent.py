"""
agents/risk_agent.py
---------------------
Stateful risk guardian. Evaluates every trade proposal against hard-coded
risk rules before the executor ever touches the order book.

Rules enforced:
  1. Max risk per trade  — 1 % of account equity
  2. Max daily loss      — 5 % cumulative
  3. Max open trades     — 3 simultaneous positions
"""

from __future__ import annotations

from datetime import date
from typing import Optional

from core.config import Config
from core.logger import get_logger

logger = get_logger("risk_agent")


class RiskAgent:
    """
    In-process risk manager.  State is lightweight and reset daily.
    """

    def __init__(self) -> None:
        self._open_trades: int = 0
        self._daily_loss: float = 0.0      # cumulative PnL today (negative = loss)
        self._last_reset: date = date.today()

        logger.info(
            "RiskAgent initialised — max_risk/trade=%.1f%% | max_daily_loss=%.1f%% | max_open=%d",
            Config.MAX_RISK_PER_TRADE * 100,
            Config.MAX_DAILY_LOSS * 100,
            Config.MAX_OPEN_TRADES,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def validate(self, proposal: dict, account_balance: float = 1000.0) -> dict:
        """
        Validate a trade proposal against current risk state.

        Args:
            proposal:        dict from ``StrategyAgent.decide()``.
            account_balance: current USDT balance (default placeholder).

        Returns:
            {"approved": bool, "reason": str}
        """
        self._maybe_reset_daily()

        action = proposal.get("action", "HOLD")

        # HOLD never needs risk approval
        if action == "HOLD":
            return {"approved": False, "reason": "HOLD — no trade to evaluate"}

        # ── Rule 1: Max open trades ───────────────────────────────────────────
        if self._open_trades >= Config.MAX_OPEN_TRADES:
            reason = (
                f"Max open trades reached ({self._open_trades}/{Config.MAX_OPEN_TRADES})"
            )
            logger.warning("Risk REJECT | %s", reason)
            return {"approved": False, "reason": reason}

        # ── Rule 2: Max daily loss ────────────────────────────────────────────
        if abs(self._daily_loss) >= Config.MAX_DAILY_LOSS * account_balance:
            reason = (
                f"Daily loss limit hit — loss={self._daily_loss:.2f} "
                f"limit={Config.MAX_DAILY_LOSS * account_balance:.2f}"
            )
            logger.warning("Risk REJECT | %s", reason)
            return {"approved": False, "reason": reason}

        # ── Rule 3: Max risk per trade ────────────────────────────────────────
        entry = proposal.get("entry", 0.0)
        stop_loss = proposal.get("stop_loss", 0.0)

        if entry == 0:
            return {"approved": False, "reason": "Invalid entry price (0)"}

        risk_per_unit = abs(entry - stop_loss)
        max_loss_usd = Config.MAX_RISK_PER_TRADE * account_balance

        # Minimum viable position size check (quantity must be ≥ 1 unit here)
        if risk_per_unit > max_loss_usd:
            reason = (
                f"Risk per unit ({risk_per_unit:.4f}) exceeds "
                f"max allowed ({max_loss_usd:.2f} USDT)"
            )
            logger.warning("Risk REJECT | %s", reason)
            return {"approved": False, "reason": reason}

        logger.info(
            "Risk APPROVED | action=%s | open_trades=%d | daily_loss=%.2f",
            action, self._open_trades, self._daily_loss,
        )
        return {"approved": True, "reason": "All risk checks passed"}

    def record_trade_open(self) -> None:
        """Call when a trade is actually opened."""
        self._open_trades += 1
        logger.debug("Open trade count: %d", self._open_trades)

    def record_trade_close(self, pnl: float) -> None:
        """Call when a trade closes, passing realised PnL (negative = loss)."""
        self._open_trades = max(0, self._open_trades - 1)
        if pnl < 0:
            self._daily_loss += abs(pnl)
        logger.info(
            "Trade closed | PnL=%.4f | cumulative_daily_loss=%.4f | open_trades=%d",
            pnl, self._daily_loss, self._open_trades,
        )

    # ── Internals ─────────────────────────────────────────────────────────────

    def _maybe_reset_daily(self) -> None:
        """Reset daily counters at UTC midnight."""
        today = date.today()
        if today != self._last_reset:
            logger.info(
                "New trading day — resetting daily loss (was %.4f)", self._daily_loss
            )
            self._daily_loss = 0.0
            self._last_reset = today
