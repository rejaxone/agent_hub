"""
core/executor.py
-----------------
Trade executor supporting two modes:
  • paper  — logs the order without touching the exchange
  • live   — places market orders via ccxt on Bitget futures

Position tracking and PnL calculation are handled here so that risk_agent
can be updated accurately after every close.
"""

from __future__ import annotations

import time
from typing import Optional

import ccxt

from core.config import Config
from core.logger import get_logger
from utils.helpers import now_utc, round_price

logger = get_logger("executor")


class Position:
    """Lightweight record of an open position."""

    def __init__(
        self,
        symbol: str,
        side: str,
        entry: float,
        stop_loss: float,
        take_profit: float,
        quantity: float,
        opened_at: str,
    ) -> None:
        self.symbol = symbol
        self.side = side            # "BUY" | "SELL"
        self.entry = entry
        self.stop_loss = stop_loss
        self.take_profit = take_profit
        self.quantity = quantity
        self.opened_at = opened_at
        self.closed_at: Optional[str] = None
        self.exit_price: Optional[float] = None
        self.pnl: Optional[float] = None

    def close(self, exit_price: float) -> float:
        """Mark position closed and return realised PnL."""
        self.exit_price = exit_price
        self.closed_at = now_utc()
        multiplier = 1 if self.side == "BUY" else -1
        self.pnl = multiplier * (exit_price - self.entry) * self.quantity
        return self.pnl

    def __repr__(self) -> str:
        return (
            f"<Position {self.side} {self.symbol} qty={self.quantity} "
            f"entry={self.entry} sl={self.stop_loss} tp={self.take_profit}>"
        )


class Executor:
    """
    Handles order placement (paper or live) and tracks open positions.
    """

    def __init__(self) -> None:
        self._mode: str = Config.TRADE_MODE
        self._positions: list[Position] = []
        self._exchange: Optional[ccxt.Exchange] = None

        if self._mode == "live":
            self._exchange = self._build_exchange()
            self._set_leverage()

        logger.info("Executor initialised — mode=%s", self._mode.upper())

    # ── Public API ────────────────────────────────────────────────────────────

    def execute(self, proposal: dict) -> Optional[Position]:
        """
        Execute a trade proposal.

        Returns the newly created ``Position`` on success, or None if skipped.
        """
        action = proposal.get("action")
        if action not in ("BUY", "SELL"):
            return None

        symbol = proposal.get("symbol", Config.SYMBOL)
        entry = proposal["entry"]
        stop_loss = proposal["stop_loss"]
        take_profit = proposal["take_profit"]

        # If a custom quantity or usdt amount is requested, we use it. Otherwise use risk logic.
        quantity = proposal.get("quantity")
        if quantity is None:
            quantity = self._calc_quantity(entry)

        position = Position(
            symbol=symbol,
            side=action,
            entry=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            quantity=quantity,
            opened_at=now_utc(),
        )

        if self._mode == "paper":
            self._paper_open(position)
        else:
            self._live_open(position)

        self._positions.append(position)
        return position

    def check_exits(self, current_price: float) -> list[Position]:
        """
        Check all open positions against current price.
        Close any that have hit SL or TP and return closed positions.
        """
        closed: list[Position] = []
        still_open: list[Position] = []

        for pos in self._positions:
            hit_tp = (pos.side == "BUY" and current_price >= pos.take_profit) or \
                     (pos.side == "SELL" and current_price <= pos.take_profit)
            hit_sl = (pos.side == "BUY" and current_price <= pos.stop_loss) or \
                     (pos.side == "SELL" and current_price >= pos.stop_loss)

            if hit_tp or hit_sl:
                reason = "TP" if hit_tp else "SL"
                pnl = pos.close(current_price)
                logger.info(
                    "Position CLOSED [%s] | %s %s | entry=%.4f exit=%.4f | PnL=%.4f",
                    reason, pos.side, pos.symbol, pos.entry, current_price, pnl,
                )
                closed.append(pos)
            else:
                still_open.append(pos)

        self._positions = still_open
        return closed

    @property
    def open_count(self) -> int:
        return len(self._positions)

    # ── Paper trading ────────────────────────────────────────────────────────

    def _paper_open(self, pos: Position) -> None:
        logger.info(
            "[PAPER] OPEN %s %s | qty=%.6f | entry=%.4f | SL=%.4f | TP=%.4f",
            pos.side, pos.symbol, pos.quantity, pos.entry, pos.stop_loss, pos.take_profit,
        )

    # ── Live trading ─────────────────────────────────────────────────────────

    def _live_open(self, pos: Position) -> None:
        if self._exchange is None:
            logger.error("Exchange not initialised for live trading")
            return
        try:
            # First ensure leverage is set for this symbol
            self._set_leverage(pos.symbol)

            ccxt_side = "buy" if pos.side == "BUY" else "sell"
            
            # Bitget specific parameters for SL and TP
            params = {
                "stopLossPrice": pos.stop_loss,
                "takeProfitPrice": pos.take_profit,
            }
            
            order = self._exchange.create_market_order(
                pos.symbol, ccxt_side, pos.quantity, params=params
            )
            logger.info(
                "[LIVE] ORDER PLACED | %s | %s id=%s | qty=%.6f",
                pos.symbol, ccxt_side.upper(), order.get("id"), pos.quantity,
            )
        except ccxt.BaseError as exc:
            logger.error("Failed to place live order for %s: %s", pos.symbol, exc)

    def _build_exchange(self) -> ccxt.Exchange:
        exchange = ccxt.bitget({
            "apiKey":   Config.API_KEY,
            "secret":   Config.SECRET_KEY,
            "password": Config.PASSPHRASE,
            "options":  {"defaultType": "swap"},
            "enableRateLimit": True,
        })
        exchange.session.verify = False  # By-pass SSL to avoid timeout issues on some VPNs!
        exchange.load_markets()
        return exchange

    def _set_leverage(self, symbol: Optional[str] = None) -> None:
        """Set the required leverage on the exchange."""
        if not self._exchange:
            return
        target_symbol = symbol or Config.SYMBOL
        try:
            # Bitget uses set_leverage endpoint
            self._exchange.set_leverage(Config.LEVERAGE, target_symbol)
            logger.info("Live trading leverage set to %dx for %s", Config.LEVERAGE, target_symbol)
        except ccxt.BaseError as exc:
            logger.warning("Failed to set leverage automatically for %s: %s", target_symbol, exc)

    def fetch_balance(self) -> dict:
        """Fetch real account balance from Bitget."""
        if self._mode != "live" or not self._exchange:
            return {"error": "Bot is in PAPER mode or exchange not initialised."}
            
        try:
            balance = self._exchange.fetch_balance()
            usdt_bal = balance.get("USDT", {})
            return {
                "free": usdt_bal.get("free", 0.0),
                "used": usdt_bal.get("used", 0.0),
                "total": usdt_bal.get("total", 0.0),
            }
        except ccxt.BaseError as exc:
            logger.error("Failed to fetch balance: %s", exc)
            return {"error": str(exc)}

    # ── Position sizing ──────────────────────────────────────────────────────

    def _calc_quantity(self, price: float, balance: float = 1000.0) -> float:
        """
        Simple fixed-risk position sizing.
        quantity = (balance * risk_pct) / price  (clamped min 0.001)
        """
        if price <= 0:
            return 0.001
        raw = (balance * Config.MAX_RISK_PER_TRADE) / price
        return max(round(raw, 6), 0.001)
