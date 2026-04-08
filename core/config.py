"""
core/config.py
--------------
Centralised configuration loaded from environment variables.
All other modules import from here — no secrets ever hardcoded.
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # ── Bitget credentials ────────────────────────────────────────────────────
    API_KEY: str = os.getenv("BITGET_API_KEY", "")
    SECRET_KEY: str = os.getenv("BITGET_SECRET_KEY", "")
    PASSPHRASE: str = os.getenv("BITGET_PASSPHRASE", "")

    # ── Market ────────────────────────────────────────────────────────────────
    SYMBOL: str = os.getenv("SYMBOL", "BTC/USDT:USDT")
    TIMEFRAME: str = os.getenv("TIMEFRAME", "5m")
    LEVERAGE: int = int(os.getenv("LEVERAGE", "20"))

    # ── Trade mode ────────────────────────────────────────────────────────────
    TRADE_MODE: str = os.getenv("TRADE_MODE", "paper")  # "paper" | "live"

    # ── Risk management ───────────────────────────────────────────────────────
    MAX_RISK_PER_TRADE: float = float(os.getenv("MAX_RISK_PER_TRADE", "0.01"))
    MAX_DAILY_LOSS: float = float(os.getenv("MAX_DAILY_LOSS", "0.05"))
    MAX_OPEN_TRADES: int = int(os.getenv("MAX_OPEN_TRADES", "3"))

    # ── Strategy parameters ───────────────────────────────────────────────────
    RSI_PERIOD: int = 14
    EMA_FAST: int = 9
    EMA_SLOW: int = 20
    RSI_OVERSOLD: float = 35.0
    RSI_OVERBOUGHT: float = 65.0

    # ── Execution loop ────────────────────────────────────────────────────────
    LOOP_INTERVAL_SECONDS: int = int(os.getenv("LOOP_INTERVAL_SECONDS", "3"))
    OHLCV_LIMIT: int = 350  # candles fetched per cycle

    # ── Stop-loss / take-profit ───────────────────────────────────────────────
    STOP_LOSS_PCT: float = 0.005   # Legacy pct SL
    TAKE_PROFIT_PCT: float = 0.010  # Legacy pct TP
    STOP_LOSS_ATR_MULT: float = 1.5
    TAKE_PROFIT_ATR_MULT: float = 2.5

    # ── Multi-Timeframe SnR Strategy ──────────────────────────────────────────
    SNR_ENABLED: bool = True
    MACRO_TIMEFRAMES: list[str] = ["1h", "4h"]
    MICRO_TIMEFRAMES: list[str] = ["15m", "30m"]
    SNR_LEFT_BARS: int = 5
    SNR_RIGHT_BARS: int = 5
    MIN_DISTANCE_MACRO_PCT: float = 0.005  # 0.5%

    # ── Telegram Bot ─────────────────────────────────────────────────────────
    TELEGRAM_BOT_TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN", "")
    TELEGRAM_CHAT_ID: str = os.getenv("TELEGRAM_CHAT_ID", "")
    TELEGRAM_ENABLED: bool = os.getenv("TELEGRAM_ENABLED", "false").lower() == "true"

    @classmethod
    def validate(cls) -> None:
        """Raise immediately if critical config is missing."""
        if cls.TRADE_MODE == "live":
            missing = [k for k in ("API_KEY", "SECRET_KEY", "PASSPHRASE")
                       if not getattr(cls, k)]
            if missing:
                raise EnvironmentError(
                    f"Live mode requires env vars: {missing}"
                )
