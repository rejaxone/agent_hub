"""
agents/data_agent.py
---------------------
Fetches real-time OHLCV data from Bitget via ccxt.
Sole responsibility: return clean, typed market data — no indicators, no logic.
"""

from __future__ import annotations

import time
from typing import Optional

import ccxt
import pandas as pd

from core.config import Config
from core.logger import get_logger
from utils.helpers import ms_to_dt, now_utc

logger = get_logger("data_agent")

# Column order returned by ccxt OHLCV
_OHLCV_COLS = ["timestamp", "open", "high", "low", "close", "volume"]


class DataAgent:
    """
    Connects to Bitget (via ccxt), fetches OHLCV candles, and returns a
    structured dict that the rest of the pipeline consumes.
    """

    def __init__(self) -> None:
        self._exchange = self._build_exchange()
        logger.info("DataAgent initialised — symbol=%s tf=%s",
                    Config.SYMBOL, Config.TIMEFRAME)

    # ── Construction ──────────────────────────────────────────────────────────

    def _build_exchange(self) -> ccxt.Exchange:
        """Instantiate the ccxt Bitget connector (no API key needed for public)."""
        params: dict = {
            "apiKey":     Config.API_KEY or None,
            "secret":     Config.SECRET_KEY or None,
            "password":   Config.PASSPHRASE or None,
            "options": {
                "defaultType": "swap",  # perpetual futures
            },
            "enableRateLimit": True,
        }
        exchange = ccxt.bitget(params)
        exchange.session.verify = False          # bypass SSL inspection
        exchange.load_markets()
        return exchange

    # ── Public API ────────────────────────────────────────────────────────────

    def fetch(self, limit: int = Config.OHLCV_LIMIT) -> Optional[dict]:
        """
        Fetch OHLCV candles and the current mark price.

        Returns:
            {
                "price":     float  — latest close price,
                "ohlcv":     list   — raw candle list (newest last),
                "df":        pd.DataFrame,
                "timestamp": str    — UTC string of latest candle,
            }
            or None on error.
        """
        try:
            start = time.perf_counter()
            raw: list = self._exchange.fetch_ohlcv(
                Config.SYMBOL,
                timeframe=Config.TIMEFRAME,
                limit=limit,
            )
            elapsed = (time.perf_counter() - start) * 1_000

            if not raw:
                logger.warning("Empty OHLCV response from exchange")
                return None

            df = pd.DataFrame(raw, columns=_OHLCV_COLS)
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
            df[["open", "high", "low", "close", "volume"]] = df[
                ["open", "high", "low", "close", "volume"]
            ].astype(float)

            latest = df.iloc[-1]
            price = float(latest["close"])
            ts_str = ms_to_dt(int(raw[-1][0]))

            # Fetch Multi-Timeframe SNR Data if enabled
            multi_df = {}
            if getattr(Config, "SNR_ENABLED", False):
                timeframes = getattr(Config, "MACRO_TIMEFRAMES", []) + getattr(Config, "MICRO_TIMEFRAMES", [])
                for tf in timeframes:
                    try:
                        # 100 limit is plenty for catching recent local SnR fractals
                        raw_tf = self._exchange.fetch_ohlcv(
                            Config.SYMBOL,
                            timeframe=tf,
                            limit=100,
                        )
                        if raw_tf:
                            df_tf = pd.DataFrame(raw_tf, columns=_OHLCV_COLS)
                            df_tf["timestamp"] = pd.to_datetime(df_tf["timestamp"], unit="ms", utc=True)
                            df_tf[["open", "high", "low", "close", "volume"]] = df_tf[
                                ["open", "high", "low", "close", "volume"]
                            ].astype(float)
                            multi_df[tf] = df_tf
                    except Exception as e:
                        logger.debug("Failed to fetch %s SNR timeframe: %s", tf, e)

            logger.debug(
                "Fetched %d candles | price=%.4f | %.1f ms", len(raw), price, elapsed
            )

            return {
                "price":     price,
                "ohlcv":     raw,
                "df":        df,
                "multi_df":  multi_df,
                "timestamp": ts_str,
            }

        except ccxt.NetworkError as exc:
            logger.error("Network error in DataAgent: %s", exc)
        except ccxt.ExchangeError as exc:
            logger.error("Exchange error in DataAgent: %s", exc)
        except Exception as exc:
            logger.exception("Unexpected error in DataAgent: %s", exc)

        return None
