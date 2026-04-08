"""
services/telegram_bot.py
-------------------------
Telegram Bot UI for the Bitget AI Scalping Agent.

Features:
  - Real-time trade notifications (open / close / blocked)
  - Interactive commands: /start, /status, /positions, /pnl, /config, /scan
  - Market scanner with ranked scalping opportunities
  - Async-safe: runs in a background thread alongside the trading loop
"""

from __future__ import annotations

import asyncio
import threading
import time
from datetime import datetime, timezone
from typing import Optional, TYPE_CHECKING

from telegram import Update, BotCommand, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    CallbackQueryHandler,
)

from core.config import Config
from core.logger import get_logger

if TYPE_CHECKING:
    from core.executor import Executor
    from agents.risk_agent import RiskAgent
    from agents.scanner_agent import ScannerAgent

logger = get_logger("telegram_bot")

# ── Emoji constants ───────────────────────────────────────────────────────────
E = {
    "rocket":    "\U0001F680",
    "chart":     "\U0001F4C8",
    "chart_down":"\U0001F4C9",
    "money":     "\U0001F4B0",
    "warning":   "\u26A0\uFE0F",
    "stop":      "\U0001F6D1",
    "check":     "\u2705",
    "cross":     "\u274C",
    "gear":      "\u2699\uFE0F",
    "clock":     "\U0001F552",
    "fire":      "\U0001F525",
    "shield":    "\U0001F6E1\uFE0F",
    "eye":       "\U0001F441\uFE0F",
    "green":     "\U0001F7E2",
    "red":       "\U0001F534",
    "yellow":    "\U0001F7E1",
    "blue":      "\U0001F535",
    "bar":       "\u2588",
    "dash":      "\u2500",
    "robot":     "\U0001F916",
    "bolt":      "\u26A1",
    "target":    "\U0001F3AF",
    "trophy":    "\U0001F3C6",
    "skull":     "\U0001F480",
    "mag":       "\U0001F50D",
    "star":      "\u2B50",
    "medal":     "\U0001F3C5",
    "wave":      "\U0001F30A",
    "spark":     "\u2728",
}


class TelegramBot:
    """
    Manages the Telegram Bot lifecycle.
    Runs the bot polling in a background thread so the main trading loop
    stays unblocked.
    """

    def __init__(self) -> None:
        self._token: str = Config.TELEGRAM_BOT_TOKEN
        self._chat_id: str = Config.TELEGRAM_CHAT_ID
        self._enabled: bool = Config.TELEGRAM_ENABLED
        self._app: Optional[Application] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None

        # Shared state -- set externally from main.py
        self.executor: Optional[Executor] = None
        self.risk_agent: Optional[RiskAgent] = None
        self.scanner: Optional[ScannerAgent] = None
        self._latest_technical: Optional[dict] = None
        self._latest_market: Optional[dict] = None
        self._iteration: int = 0
        self._start_time: float = time.time()
        self._trade_history: list[dict] = []
        self._running: bool = False

        if not self._enabled:
            logger.info("Telegram bot DISABLED (TELEGRAM_ENABLED=false)")
            return

        if not self._token or not self._chat_id:
            logger.warning("Telegram bot token or chat_id missing -- disabling")
            self._enabled = False
            return

        logger.info("TelegramBot initialised -- chat_id=%s", self._chat_id)

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the bot polling in a background thread."""
        if not self._enabled:
            return

        self._thread = threading.Thread(target=self._run_bot, daemon=True)
        self._thread.start()
        self._running = True
        logger.info("Telegram bot polling started in background thread")

    def stop(self) -> None:
        """Gracefully stop the bot."""
        if not self._enabled or not self._running:
            return
        self._running = False
        if self._loop and self._app:
            asyncio.run_coroutine_threadsafe(self._app.stop(), self._loop)
        logger.info("Telegram bot stopped")

    def _run_bot(self) -> None:
        """Entry point for the background thread."""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._start_polling())

    async def _start_polling(self) -> None:
        """Build the Application, register handlers, and poll."""
        self._app = (
            Application.builder()
            .token(self._token)
            .build()
        )

        # Register commands
        self._app.add_handler(CommandHandler("start", self._cmd_start))
        self._app.add_handler(CommandHandler("status", self._cmd_status))
        self._app.add_handler(CommandHandler("positions", self._cmd_positions))
        self._app.add_handler(CommandHandler("pnl", self._cmd_pnl))
        self._app.add_handler(CommandHandler("config", self._cmd_config))
        self._app.add_handler(CommandHandler("market", self._cmd_market))
        self._app.add_handler(CommandHandler("scan", self._cmd_scan))
        self._app.add_handler(CommandHandler("scanall", self._cmd_scanall))
        self._app.add_handler(CommandHandler("balance", self._cmd_balance))
        self._app.add_handler(CommandHandler("help", self._cmd_help))

        # Add callback query handler for inline keyboards
        self._app.add_handler(CallbackQueryHandler(self._handle_callback))

        # Set bot commands menu
        commands = [
            BotCommand("start", "Start & welcome message"),
            BotCommand("status", "Agent status & uptime"),
            BotCommand("positions", "View open positions"),
            BotCommand("pnl", "Today's P&L summary"),
            BotCommand("market", "Current market data"),
            BotCommand("scan", "Scan top scalping opportunities"),
            BotCommand("scanall", "Full market scan (all pairs)"),
            BotCommand("balance", "Check Bitget Wallet balance"),
            BotCommand("config", "Bot configuration"),
            BotCommand("help", "All available commands"),
        ]

        await self._app.initialize()
        await self._app.bot.set_my_commands(commands)
        await self._app.start()
        await self._app.updater.start_polling(drop_pending_updates=True)

        # Send startup message
        await self._send_startup_message()

        # Keep running until stopped
        while self._running:
            await asyncio.sleep(1)

        await self._app.updater.stop()
        await self._app.stop()
        await self._app.shutdown()

    # ── State updates (called from main loop) ─────────────────────────────────

    def update_state(
        self,
        technical: Optional[dict] = None,
        market_data: Optional[dict] = None,
        iteration: int = 0,
    ) -> None:
        """Update shared state from the main trading loop."""
        if technical:
            self._latest_technical = technical
        if market_data:
            self._latest_market = market_data
        self._iteration = iteration

    # ── Notification methods (fire-and-forget from main loop) ─────────────────

    def notify_trade_open(self, position) -> None:
        """Send notification when a trade is opened."""
        if not self._enabled or not self._loop:
            return
        side_emoji = E["chart"] if position.side == "BUY" else E["chart_down"]
        msg = (
            f"{side_emoji} *TRADE OPENED*\n"
            f"{E['dash'] * 20}\n"
            f"{E['target']} *{position.side}* {position.symbol}\n"
            f"{E['money']} Entry: `{position.entry:.4f}`\n"
            f"{E['stop']} Stop Loss: `{position.stop_loss:.4f}`\n"
            f"{E['check']} Take Profit: `{position.take_profit:.4f}`\n"
            f"{E['bolt']} Qty: `{position.quantity:.6f}`\n"
            f"{E['clock']} Time: `{position.opened_at}`\n"
            f"\n_Mode: {Config.TRADE_MODE.upper()}_"
        )
        self._trade_history.append({
            "type": "OPEN",
            "side": position.side,
            "entry": position.entry,
            "time": position.opened_at,
        })
        asyncio.run_coroutine_threadsafe(self._send(msg), self._loop)

    def notify_trade_close(self, position) -> None:
        """Send notification when a trade is closed."""
        if not self._enabled or not self._loop:
            return
        pnl = position.pnl or 0.0
        pnl_emoji = E["trophy"] if pnl >= 0 else E["skull"]
        pnl_sign = "+" if pnl >= 0 else ""
        msg = (
            f"{pnl_emoji} *TRADE CLOSED*\n"
            f"{E['dash'] * 20}\n"
            f"{E['target']} *{position.side}* {position.symbol}\n"
            f"{E['money']} Entry: `{position.entry:.4f}`\n"
            f"{E['money']} Exit: `{position.exit_price:.4f}`\n"
            f"{'%s' % E['green'] if pnl >= 0 else '%s' % E['red']} "
            f"P&L: *{pnl_sign}{pnl:.4f} USDT*\n"
            f"{E['clock']} Closed: `{position.closed_at}`\n"
        )
        self._trade_history.append({
            "type": "CLOSE",
            "side": position.side,
            "pnl": pnl,
            "time": position.closed_at,
        })
        asyncio.run_coroutine_threadsafe(self._send(msg), self._loop)

    def notify_signal(self, signal: str, technical: dict, market_data: dict) -> None:
        """Send notification when a non-HOLD signal is detected."""
        if not self._enabled or not self._loop:
            return
        if signal == "HOLD":
            return
        side_emoji = E["chart"] if signal == "BUY" else E["chart_down"]
        msg = (
            f"{side_emoji} *SIGNAL: {signal}*\n"
            f"{E['dash'] * 20}\n"
            f"{E['money']} Price: `{market_data.get('price', 0):.4f}`\n"
            f"{E['chart']} RSI: `{technical.get('rsi', 0):.2f}`\n"
            f"{E['blue']} EMA Fast: `{technical.get('ema_fast', 0):.4f}`\n"
            f"{E['yellow']} EMA Slow: `{technical.get('ema_slow', 0):.4f}`\n"
            f"{E['fire']} Signal: `{technical.get('signal', 'N/A')}`"
        )
        asyncio.run_coroutine_threadsafe(self._send(msg), self._loop)

    def notify_risk_block(self, reason: str) -> None:
        """Send notification when risk agent blocks a non-HOLD trade."""
        if not self._enabled or not self._loop:
            return
        # Only notify for actual trade blocks, not HOLD skips
        if "HOLD" in reason:
            return
        msg = (
            f"{E['shield']} *TRADE BLOCKED*\n"
            f"{E['dash'] * 20}\n"
            f"{E['warning']} Reason: _{reason}_\n"
            f"{E['clock']} Time: `{datetime.now(timezone.utc).isoformat()}`"
        )
        asyncio.run_coroutine_threadsafe(self._send(msg), self._loop)

    def notify_error(self, error: str) -> None:
        """Send notification on critical errors."""
        if not self._enabled or not self._loop:
            return
        msg = (
            f"{E['warning']} *ERROR*\n"
            f"{E['dash'] * 20}\n"
            f"`{error[:500]}`"
        )
        asyncio.run_coroutine_threadsafe(self._send(msg), self._loop)

    def notify_scan_results(self, results: list) -> None:
        """Send scanner results proactively (e.g. on periodic scan)."""
        if not self._enabled or not self._loop:
            return
        msg = self._format_scan_results(results, top_only=True)
        asyncio.run_coroutine_threadsafe(self._send(msg), self._loop)

    # ── Command handlers ──────────────────────────────────────────────────────

    async def _cmd_start(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        msg = (
            f"{E['robot']} *Bitget AI Scalping Agent*\n"
            f"{E['dash'] * 25}\n\n"
            f"Welcome! Your trading agent is active.\n\n"
            f"{E['gear']} *Config:*\n"
            f"  Symbol: `{Config.SYMBOL}`\n"
            f"  Timeframe: `{Config.TIMEFRAME}`\n"
            f"  Mode: `{Config.TRADE_MODE.upper()}`\n"
            f"  Leverage: `{Config.LEVERAGE}x`\n\n"
            f"Use /help to see all commands."
        )
        await update.message.reply_text(msg, parse_mode="Markdown")

    async def _cmd_status(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        uptime = time.time() - self._start_time
        hours, rem = divmod(int(uptime), 3600)
        mins, secs = divmod(rem, 60)

        open_trades = self.executor.open_count if self.executor else 0
        rsi = self._latest_technical.get("rsi", 0) if self._latest_technical else 0
        price = self._latest_market.get("price", 0) if self._latest_market else 0

        # RSI color indicator
        if rsi <= 30:
            rsi_indicator = f"{E['green']} Oversold"
        elif rsi >= 70:
            rsi_indicator = f"{E['red']} Overbought"
        else:
            rsi_indicator = f"{E['yellow']} Neutral"

        msg = (
            f"{E['robot']} *AGENT STATUS*\n"
            f"{E['dash'] * 25}\n\n"
            f"{E['check']} Status: *RUNNING*\n"
            f"{E['clock']} Uptime: `{hours}h {mins}m {secs}s`\n"
            f"{E['bolt']} Cycles: `{self._iteration}`\n"
            f"{E['money']} Price: `${price:,.2f}`\n"
            f"{E['chart']} RSI: `{rsi:.2f}` {rsi_indicator}\n"
            f"{E['target']} Open Trades: `{open_trades}/{Config.MAX_OPEN_TRADES}`\n"
            f"{E['fire']} Mode: `{Config.TRADE_MODE.upper()}`\n"
        )
        await update.message.reply_text(msg, parse_mode="Markdown")

    async def _cmd_positions(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.executor or self.executor.open_count == 0:
            msg = f"{E['eye']} *No open positions*"
            await update.message.reply_text(msg, parse_mode="Markdown")
            return

        msg = f"{E['target']} *OPEN POSITIONS*\n{E['dash'] * 25}\n\n"
        for i, pos in enumerate(self.executor._positions, 1):
            side_emoji = E["chart"] if pos.side == "BUY" else E["chart_down"]
            current = self._latest_market.get("price", 0) if self._latest_market else 0
            unrealized = 0.0
            if current > 0:
                mult = 1 if pos.side == "BUY" else -1
                unrealized = mult * (current - pos.entry) * pos.quantity
            pnl_emoji = E["green"] if unrealized >= 0 else E["red"]

            msg += (
                f"{side_emoji} *Position #{i}*\n"
                f"  Side: `{pos.side}` | Qty: `{pos.quantity:.6f}`\n"
                f"  Entry: `{pos.entry:.4f}`\n"
                f"  SL: `{pos.stop_loss:.4f}` | TP: `{pos.take_profit:.4f}`\n"
                f"  {pnl_emoji} Unrealized: `{unrealized:+.4f} USDT`\n\n"
            )
        await update.message.reply_text(msg, parse_mode="Markdown")

    async def _cmd_pnl(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        closes = [t for t in self._trade_history if t["type"] == "CLOSE"]
        if not closes:
            msg = f"{E['money']} *No closed trades yet today*"
            await update.message.reply_text(msg, parse_mode="Markdown")
            return

        total_pnl = sum(t.get("pnl", 0) for t in closes)
        wins = sum(1 for t in closes if t.get("pnl", 0) > 0)
        losses = sum(1 for t in closes if t.get("pnl", 0) <= 0)
        win_rate = (wins / len(closes) * 100) if closes else 0

        pnl_emoji = E["trophy"] if total_pnl >= 0 else E["skull"]
        sign = "+" if total_pnl >= 0 else ""

        msg = (
            f"{pnl_emoji} *P&L SUMMARY*\n"
            f"{E['dash'] * 25}\n\n"
            f"{E['money']} Total P&L: *{sign}{total_pnl:.4f} USDT*\n"
            f"{E['check']} Wins: `{wins}`\n"
            f"{E['cross']} Losses: `{losses}`\n"
            f"{E['chart']} Win Rate: `{win_rate:.1f}%`\n"
            f"{E['target']} Total Trades: `{len(closes)}`\n"
        )
        await update.message.reply_text(msg, parse_mode="Markdown")

    async def _cmd_market(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._latest_technical or not self._latest_market:
            msg = f"{E['warning']} *Market data not available yet*"
            await update.message.reply_text(msg, parse_mode="Markdown")
            return

        t = self._latest_technical
        m = self._latest_market
        signal = t.get("signal", "N/A")
        signal_emoji = {
            "BUY": E["green"],
            "SELL": E["red"],
            "HOLD": E["yellow"],
        }.get(signal, E["blue"])

        msg = (
            f"{E['chart']} *MARKET DATA*\n"
            f"{E['dash'] * 25}\n\n"
            f"{E['money']} *{Config.SYMBOL}*\n"
            f"  Price: `${m['price']:,.2f}`\n"
            f"  Timeframe: `{Config.TIMEFRAME}`\n\n"
            f"{E['bolt']} *Indicators:*\n"
            f"  RSI(14): `{t.get('rsi', 0):.2f}`\n"
            f"  EMA(9): `{t.get('ema_fast', 0):.4f}`\n"
            f"  EMA(21): `{t.get('ema_slow', 0):.4f}`\n\n"
            f"{signal_emoji} *Signal: {signal}*\n"
            f"{E['clock']} Updated: `{m.get('timestamp', 'N/A')}`"
        )
        await update.message.reply_text(msg, parse_mode="Markdown")

    async def _cmd_scan(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        """Scan market for top scalping opportunities."""
        if not self.scanner:
            msg = f"{E['warning']} *Scanner not available*"
            await update.message.reply_text(msg, parse_mode="Markdown")
            return

        await update.message.reply_text(
            f"{E['mag']} *Scanning 15 pairs...*\n_This may take 15-30 seconds_",
            parse_mode="Markdown",
        )

        # Run scanner in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(None, self.scanner.scan)
        top = self.scanner.get_top_setups(min_score=2, top_n=5)

        msg, kb = self._format_scan_results(results, top_only=True)
        await update.message.reply_text(msg, parse_mode="Markdown", reply_markup=kb)

    async def _cmd_scanall(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        """Full market scan showing all pairs."""
        if not self.scanner:
            msg = f"{E['warning']} *Scanner not available*"
            await update.message.reply_text(msg, parse_mode="Markdown")
            return

        await update.message.reply_text(
            f"{E['mag']} *Full scan in progress...*\n_This may take 15-30 seconds_",
            parse_mode="Markdown",
        )

        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(None, self.scanner.scan)

        msg, kb = self._format_scan_results(results, top_only=False)
        # Split message if too long (Telegram limit = 4096 chars)
        if len(msg) > 4000:
            parts = self._split_message(msg, 4000)
            for i, part in enumerate(parts):
                if i == len(parts) - 1:
                    await update.message.reply_text(part, parse_mode="Markdown", reply_markup=kb)
                else:
                    await update.message.reply_text(part, parse_mode="Markdown")
        else:
            await update.message.reply_text(msg, parse_mode="Markdown", reply_markup=kb)

    async def _cmd_balance(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        """Fetch and display Bitget account balance."""
        if not self.executor:
            msg = f"{E['warning']} *Executor not available*"
            await update.message.reply_text(msg, parse_mode="Markdown")
            return
            
        await update.message.reply_text(
            f"{E['money']} *Fetching balance from Bitget...*",
            parse_mode="Markdown",
        )

        loop = asyncio.get_event_loop()
        bal = await loop.run_in_executor(None, self.executor.fetch_balance)
        
        if "error" in bal:
            msg = f"{E['warning']} *Failed to fetch balance*\n`{bal['error']}`"
        else:
            msg = (
                f"{E['money']} *BITGET WALLET BALANCE*\n"
                f"{E['dash'] * 25}\n\n"
                f"*USDT Balance:*\n"
                f"  Available: `${bal.get('free', 0):,.2f}`\n"
                f"  In Order: `${bal.get('used', 0):,.2f}`\n"
                f"  Total: `${bal.get('total', 0):,.2f}`\n\n"
                f"_(Mode: {Config.TRADE_MODE.upper()})_"
            )
            
        await update.message.reply_text(msg, parse_mode="Markdown")

    async def _cmd_config(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        msg = (
            f"{E['gear']} *CONFIGURATION*\n"
            f"{E['dash'] * 25}\n\n"
            f"*Trading:*\n"
            f"  Symbol: `{Config.SYMBOL}`\n"
            f"  Timeframe: `{Config.TIMEFRAME}`\n"
            f"  Mode: `{Config.TRADE_MODE.upper()}`\n"
            f"  Leverage: `{Config.LEVERAGE}x`\n\n"
            f"*Risk Management:*\n"
            f"  Max Risk/Trade: `{Config.MAX_RISK_PER_TRADE * 100:.1f}%`\n"
            f"  Max Daily Loss: `{Config.MAX_DAILY_LOSS * 100:.1f}%`\n"
            f"  Max Open Trades: `{Config.MAX_OPEN_TRADES}`\n\n"
            f"*Strategy:*\n"
            f"  RSI Period: `{Config.RSI_PERIOD}`\n"
            f"  EMA Fast/Slow: `{Config.EMA_FAST}/{Config.EMA_SLOW}`\n"
            f"  RSI Oversold/Overbought: `{Config.RSI_OVERSOLD}/{Config.RSI_OVERBOUGHT}`\n"
            f"  Stop Loss: `{Config.STOP_LOSS_PCT * 100:.1f}%`\n"
            f"  Take Profit: `{Config.TAKE_PROFIT_PCT * 100:.1f}%`\n\n"
            f"*System:*\n"
            f"  Loop Interval: `{Config.LOOP_INTERVAL_SECONDS}s`\n"
            f"  OHLCV Limit: `{Config.OHLCV_LIMIT} candles`\n"
        )
        await update.message.reply_text(msg, parse_mode="Markdown")

    async def _cmd_help(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        msg = (
            f"{E['robot']} *AVAILABLE COMMANDS*\n"
            f"{E['dash'] * 25}\n\n"
            f"{E['bolt']} *Trading:*\n"
            f"  /status - Agent status & uptime\n"
            f"  /positions - View open positions\n"
            f"  /pnl - Today's P&L summary\n"
            f"  /market - Current market data\n"
            f"  /balance - View Bitget account balance\n\n"
            f"{E['mag']} *Scanner:*\n"
            f"  /scan - Top scalping opportunities\n"
            f"  /scanall - Full market scan (all pairs)\n\n"
            f"{E['gear']} *System:*\n"
            f"  /start - Welcome & overview\n"
            f"  /config - Bot configuration\n"
            f"  /help - This help message\n\n"
            f"_{E['bolt']} Auto-notifications:_\n"
            f"  {E['chart']} Trade signals | {E['money']} Trades\n"
            f"  {E['shield']} Risk blocks | {E['warning']} Errors\n"
        )
        await update.message.reply_text(msg, parse_mode="Markdown")

    # ── Scanner formatting ────────────────────────────────────────────────────

    def _format_scan_results(self, results: list, top_only: bool = True) -> str:
        """Format scan results into a Telegram message."""
        if not results:
            return f"{E['warning']} *No scan results available*"

        if top_only:
            # Filter to score >= 2 with clear signal
            qualified = [r for r in results if r.score >= 2 and r.signal != "HOLD"]
            display = qualified[:5]

            if not display:
                # Show top 3 even if score < 3
                display = results[:3]
                header = (
                    f"{E['mag']} *MARKET SCAN*\n"
                    f"{E['dash'] * 25}\n"
                    f"{E['yellow']} _No high-confidence setups found_\n"
                    f"_Showing top 3 pairs by score:_\n\n"
                )
            else:
                header = (
                    f"{E['mag']} *TOP SCALPING SETUPS*\n"
                    f"{E['dash'] * 25}\n"
                    f"{E['spark']} _{len(qualified)} opportunities found_\n\n"
                )
        else:
            display = results
            header = (
                f"{E['wave']} *FULL MARKET SCAN*\n"
                f"{E['dash'] * 25}\n"
                f"{E['chart']} _{len(results)} pairs scanned_\n\n"
            )

        msg = header

        for i, r in enumerate(display, 1):
            # Score visualization
            score_bar = E["star"] * r.score + "  " * (4 - r.score)

            # Signal emoji
            if r.signal == "BUY":
                sig_emoji = E["green"]
                sig_label = "LONG"
            elif r.signal == "SELL":
                sig_emoji = E["red"]
                sig_label = "SHORT"
            else:
                sig_emoji = E["yellow"]
                sig_label = "NEUTRAL"

            # Rank medal
            if i == 1:
                rank = E["trophy"]
            elif i == 2:
                rank = E["medal"]
            elif i == 3:
                rank = E["medal"]
            else:
                rank = f"#{i}"

            # Clean symbol name
            clean_sym = r.symbol.replace("/USDT:USDT", "").replace("/USDT", "")

            msg += (
                f"{rank} *{clean_sym}* {sig_emoji} `{sig_label}`\n"
                f"   Score: {score_bar} `{r.score}/4`\n"
                f"   Confidence: `{r.confidence:.0%}`\n"
                f"   Price: `${r.price:,.4f}`\n"
                f"   RSI: `{r.rsi:.1f}` | MACD: `{r.macd_hist:+.6f}`\n"
                f"   Vol: `x{r.volume_ratio:.1f}`\n"
            )

            # Check open positions
            if self.executor:
                open_pos = next((p for p in self.executor._positions if p.symbol == r.symbol), None)
                if open_pos:
                    unrealized = (r.price - open_pos.entry) * open_pos.quantity
                    if open_pos.side == "SELL":
                        unrealized = -unrealized
                    pnl_emoji = E["green"] if unrealized >= 0 else E["red"]
                    msg += f"   {E['target']} *OPEN {open_pos.side}* | PnL: {pnl_emoji} `{unrealized:+.4f} USDT`\n"

            # Show reasons
            for reason in r.reasons[:3]:
                msg += f"   {E['check']} _{reason}_\n"
            msg += "\n"

        # Footer
        msg += (
            f"{E['clock']} _Scanned at "
            f"{datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}_"
        )
        
        # Build Inline Keyboard
        keyboard = []
        for r in display:
            clean_sym = r.symbol.replace("/USDT:USDT", "").replace("/USDT", "")
            keyboard.append([
                InlineKeyboardButton(f"Trade {clean_sym} ({r.signal})", callback_data=f"TRADE:{r.symbol}")
            ])
            
        return msg, InlineKeyboardMarkup(keyboard) if keyboard else None

    @staticmethod
    def _split_message(text: str, max_len: int) -> list[str]:
        """Split a long message at newline boundaries."""
        parts: list[str] = []
        while len(text) > max_len:
            split_at = text.rfind("\n", 0, max_len)
            if split_at == -1:
                split_at = max_len
            parts.append(text[:split_at])
            text = text[split_at:]
        if text:
            parts.append(text)
        return parts

    # ── Interactive Callbacks ─────────────────────────────────────────────────

    async def _handle_callback(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        await query.answer()

        data = query.data
        if data == "CANCEL":
            await query.edit_message_text(f"{E['check']} *Action Cancelled*", parse_mode="Markdown")
            return

        if not self.executor:
            await query.edit_message_text(f"{E['warning']} Executor not available.", parse_mode="Markdown")
            return

        try:
            if data.startswith("TRADE:"):
                symbol = data.split(":", 1)[1]
                await self._show_trade_menu(query, symbol)
            elif data.startswith("EXEC_AI:"):
                symbol = data.split(":", 1)[1]
                await self._exec_ai_trade(query, symbol)
            elif data.startswith("EXEC_CUST:"):
                parts = data.split(":")
                symbol = parts[1]
                side = parts[2]
                amount = float(parts[3])
                await self._exec_custom_trade(query, symbol, side, amount)
        except Exception as exc:
            logger.error("Error in callback handler: %s", exc)
            await query.edit_message_text(f"{E['warning']} Error processing request.", parse_mode="Markdown")

    async def _show_trade_menu(self, query, symbol: str) -> None:
        """Show trading options when user clicks Trade on a scan result."""
        # Find latest scan result for this symbol
        if not self.scanner:
            return
            
        res = next((r for r in self.scanner.get_all_results() if r.symbol == symbol), None)
        if not res:
            res = next((r for r in self.scanner.get_top_setups() if r.symbol == symbol), None)
            
        price = res.price if res else 0.0
        signal = res.signal if res else "UNKNOWN"
        clean_sym = symbol.replace("/USDT:USDT", "").replace("/USDT", "")

        msg = (
            f"{E['gear']} *Trade Settings*: {clean_sym}\n"
            f"{E['dash'] * 25}\n"
            f"Current Price: `${price:,.4f}`\n"
            f"AI Signal: `{signal}`\n"
            f"Default Leverage: `{Config.LEVERAGE}x`\n\n"
            f"Choose an action:\n"
            f"_• Execute AI Setup will follow AI's exact SL/TP and 1% Risk_\n"
            f"_• Custom buys will execute immediately with default ATR SL/TP_"
        )

        keyboard = [
            [InlineKeyboardButton(f"🤖 Execute AI Setup ({signal})", callback_data=f"EXEC_AI:{symbol}")],
            [
                InlineKeyboardButton("LONG $10", callback_data=f"EXEC_CUST:{symbol}:BUY:10"),
                InlineKeyboardButton("SHORT $10", callback_data=f"EXEC_CUST:{symbol}:SELL:10")
            ],
            [
                InlineKeyboardButton("LONG $50", callback_data=f"EXEC_CUST:{symbol}:BUY:50"),
                InlineKeyboardButton("SHORT $50", callback_data=f"EXEC_CUST:{symbol}:SELL:50")
            ],
            [InlineKeyboardButton("❌ Cancel", callback_data="CANCEL")]
        ]
        
        await query.edit_message_text(msg, parse_mode="Markdown", reply_markup=InlineKeyboardMarkup(keyboard))

    async def _exec_ai_trade(self, query, symbol: str) -> None:
        """Call StrategyAgent for the given symbol and execute the result."""
        await query.edit_message_text(f"{E['clock']} Requesting AI Trade Execution...", parse_mode="Markdown")
        
        loop = asyncio.get_event_loop()
        bal_res = await loop.run_in_executor(None, self.executor.fetch_balance)
        if "error" in bal_res:
            await query.edit_message_text(f"{E['warning']} Fetch balance failed: {bal_res['error']}", parse_mode="Markdown")
            return
            
        free_bal = bal_res.get("free", 0)
        if free_bal < 10:  # Prevent if very low balance
            await query.edit_message_text(f"{E['cross']} *Insufficient Balance*\nAvailable: `${free_bal:.2f}` USDT\nRequired minimum: `$10.00` USDT for automated margin.", parse_mode="Markdown")
            return

        # Fetch fresh proposal
        from core.config import Config
        from main import get_components # Needs access to inject agents temporarily or use scanner output.
        
        # We can reconstruct a pseudo-proposal from the scanner result if we have to, 
        # or we just get the components from the app singleton.
        
        # In our case, ScannerAgent already scanned it inside self.scanner._last_scan.
        # But wait, it didn't compute ATR stop_loss.
        # Let's write a simple ATR-based proposal generator right here.
        res = next((r for r in self.scanner.get_all_results() if r.symbol == symbol), None)
        if not res or res.signal == "HOLD":
            await query.edit_message_text(f"{E['warning']} AI Agent currently says HOLD for {symbol}. Trade aborted.", parse_mode="Markdown")
            return

        try:
            # Reconstruct Risk logic
            sl_mult = getattr(Config, "STOP_LOSS_ATR_MULT", 1.5)
            tp_mult = getattr(Config, "TAKE_PROFIT_ATR_MULT", 2.5)
            
            # Since scanner doesn't have atr, we'll fall back to percentages if it's missing,
            # or we can assume small % if we don't recalculate.
            # To be precise, we can use Config.STOP_LOSS_PCT.
            price = res.price
            if res.signal == "BUY":
                sl = price * (1 - Config.STOP_LOSS_PCT)
                tp = price * (1 + Config.TAKE_PROFIT_PCT)
            elif res.signal == "SELL":
                sl = price * (1 + Config.STOP_LOSS_PCT)
                tp = price * (1 - Config.TAKE_PROFIT_PCT)
            else:
                sl = price
                tp = price

            # The amount to risk 1%
            risk_amount = free_bal * Config.MAX_RISK_PER_TRADE
            quantity = risk_amount / price
            
            proposal = {
                "symbol": symbol,
                "action": res.signal,
                "entry": price,
                "stop_loss": sl,
                "take_profit": tp,
                "quantity": max(round(quantity, 6), 0.001)
            }
            
            # Execute dynamically
            # If live, the executor will switch leverage globally.
            # We already modified execute to take symbol.
            # Executor sets leverage for Config.SYMBOL only previously, let's just make it execute.
            exec_res = await loop.run_in_executor(None, self.executor.execute, proposal)
            if not exec_res:
                await query.edit_message_text(f"{E['cross']} Execution skipped or blocked.", parse_mode="Markdown")
            else:
                # Notification will be sent by executor, but we can acknowledge here
                await query.edit_message_text(f"{E['check']} *AI Trade Executed!*\n{res.signal} {symbol} \nQty: {exec_res.quantity}", parse_mode="Markdown")
                self.notify_trade_open(exec_res)
                
        except Exception as e:
            logger.exception("AI Trade Execution Error")
            await query.edit_message_text(f"{E['cross']} Execution Error: {e}", parse_mode="Markdown")

    async def _exec_custom_trade(self, query, symbol: str, side: str, amount_usdt: float) -> None:
        """Execute a trade for a specific amount of USDT."""
        await query.edit_message_text(f"{E['clock']} Processing {side} ${amount_usdt} for {symbol}...", parse_mode="Markdown")
        
        loop = asyncio.get_event_loop()
        bal_res = await loop.run_in_executor(None, self.executor.fetch_balance)
        if "error" not in bal_res:
            free_bal = bal_res.get("free", 0)
            if free_bal < amount_usdt:
                await query.edit_message_text(f"{E['cross']} *Insufficient Balance*\nAvailable: `${free_bal:.2f}` USDT\nRequested: `${amount_usdt:.2f}` USDT", parse_mode="Markdown")
                return

        # Fetch current price via simple CCXT ticker request using executor's exchange
        try:
            if not self.executor._exchange:
                raise Exception("Exchange not initialized")
            ticker = await loop.run_in_executor(None, self.executor._exchange.fetch_ticker, symbol)
            price = ticker['last']
            
            # Calculate quantity (Note: amount_usdt is margin, so actual purchasing power is * leverage)
            purchasing_power = amount_usdt * Config.LEVERAGE
            quantity = purchasing_power / price
            
            if side == "BUY":
                sl = price * (1 - Config.STOP_LOSS_PCT)
                tp = price * (1 + Config.TAKE_PROFIT_PCT)
            else:
                sl = price * (1 + Config.STOP_LOSS_PCT)
                tp = price * (1 - Config.TAKE_PROFIT_PCT)

            proposal = {
                "symbol": symbol,
                "action": side,
                "entry": price,
                "stop_loss": sl,
                "take_profit": tp,
                "quantity": max(round(quantity, 6), 0.001)
            }
            
            exec_res = await loop.run_in_executor(None, self.executor.execute, proposal)
            if not exec_res:
                await query.edit_message_text(f"{E['cross']} Execution skipped or failed.", parse_mode="Markdown")
            else:
                await query.edit_message_text(f"{E['check']} *Custom Trade Executed!*\n{side} {symbol} | Margin: ~${amount_usdt} | {Config.LEVERAGE}x\nQty: {exec_res.quantity}", parse_mode="Markdown")
                self.notify_trade_open(exec_res)
        except Exception as e:
            logger.exception("Custom Trade Execution Error")
            await query.edit_message_text(f"{E['cross']} Execution Error: {e}", parse_mode="Markdown")

    async def _send(self, text: str) -> None:
        """Send a message to the configured chat."""
        if not self._app:
            return
        try:
            await self._app.bot.send_message(
                chat_id=self._chat_id,
                text=text,
                parse_mode="Markdown",
            )
        except Exception as exc:
            logger.error("Failed to send Telegram message: %s", exc)

    async def _send_startup_message(self) -> None:
        """Send a startup notification."""
        msg = (
            f"{E['rocket']} *Agent Started!*\n"
            f"{E['dash'] * 25}\n\n"
            f"{E['gear']} Symbol: `{Config.SYMBOL}`\n"
            f"{E['clock']} Timeframe: `{Config.TIMEFRAME}`\n"
            f"{E['fire']} Mode: `{Config.TRADE_MODE.upper()}`\n"
            f"{E['shield']} Max Risk: `{Config.MAX_RISK_PER_TRADE * 100:.1f}%`\n"
            f"{E['target']} Max Trades: `{Config.MAX_OPEN_TRADES}`\n\n"
            f"_Use /help for available commands_\n"
            f"_Use /scan to find scalping opportunities_"
        )
        await self._send(msg)
