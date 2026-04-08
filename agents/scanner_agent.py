"""
agents/scanner_agent.py
------------------------
Multi-pair market scanner that identifies high-probability scalping
opportunities across multiple trading pairs on Bitget.

Scoring system (0-4):
  +1  EMA trend alignment
  +1  RSI signal (oversold/overbought zones)
  +1  MACD confirmation (histogram agrees with direction)
  +1  Volume strength (volume spike above average)

Only setups with score >= 3 are reported.
"""

from __future__ import annotations

import time
from typing import Optional

import ccxt
import pandas as pd

from core.config import Config
from core.logger import get_logger
from utils.indicators import scanner_enrich, detect_crossover

logger = get_logger("scanner")

# Column order returned by ccxt OHLCV
_OHLCV_COLS = ["timestamp", "open", "high", "low", "close", "volume"]

# Default pairs to scan (USDT perpetual futures)
DEFAULT_SCAN_PAIRS: list[str] = [
    "BTC/USDT:USDT",
    "ETH/USDT:USDT",
    "SOL/USDT:USDT",
    "XRP/USDT:USDT",
    "DOGE/USDT:USDT",
    "ADA/USDT:USDT",
    "AVAX/USDT:USDT",
    "LINK/USDT:USDT",
    "DOT/USDT:USDT",
    "MATIC/USDT:USDT",
    "ARB/USDT:USDT",
    "OP/USDT:USDT",
    "SUI/USDT:USDT",
    "PEPE/USDT:USDT",
    "WIF/USDT:USDT",
]


class ScanResult:
    """Represents the analysis result for a single trading pair."""

    def __init__(
        self,
        symbol: str,
        price: float,
        rsi: float,
        ema_fast: float,
        ema_slow: float,
        macd: float,
        macd_signal: float,
        macd_hist: float,
        volume: float,
        volume_avg: float,
        volume_ratio: float,
        crossover: str,
    ) -> None:
        self.symbol = symbol
        self.price = price
        self.rsi = rsi
        self.ema_fast = ema_fast
        self.ema_slow = ema_slow
        self.macd = macd
        self.macd_signal = macd_signal
        self.macd_hist = macd_hist
        self.volume = volume
        self.volume_avg = volume_avg
        self.volume_ratio = volume_ratio
        self.crossover = crossover

        # Computed by score()
        self.score: int = 0
        self.signal: str = "HOLD"
        self.confidence: float = 0.0
        self.reasons: list[str] = []

        self._compute_score()

    def _compute_score(self) -> None:
        """Apply the 4-factor scoring system."""
        score = 0
        reasons: list[str] = []
        buy_points = 0
        sell_points = 0

        # ── 1. EMA Trend (1 point) ───────────────────────────────────────────
        if self.ema_fast > self.ema_slow:
            score += 1
            buy_points += 1
            reasons.append("EMA9 > EMA21 (bullish trend)")
        elif self.ema_fast < self.ema_slow:
            score += 1
            sell_points += 1
            reasons.append("EMA9 < EMA21 (bearish trend)")

        # ── 2. RSI Signal (1 point) ──────────────────────────────────────────
        if self.rsi <= 35:
            score += 1
            buy_points += 1
            reasons.append(f"RSI={self.rsi:.1f} (oversold zone)")
        elif self.rsi >= 65:
            score += 1
            sell_points += 1
            reasons.append(f"RSI={self.rsi:.1f} (overbought zone)")
        elif self.rsi <= 45 and self.ema_fast > self.ema_slow:
            score += 1
            buy_points += 1
            reasons.append(f"RSI={self.rsi:.1f} (low + bullish EMA)")
        elif self.rsi >= 55 and self.ema_fast < self.ema_slow:
            score += 1
            sell_points += 1
            reasons.append(f"RSI={self.rsi:.1f} (high + bearish EMA)")

        # ── 3. MACD Confirmation (1 point) ───────────────────────────────────
        if self.macd_hist > 0 and self.macd > self.macd_signal:
            score += 1
            buy_points += 1
            reasons.append("MACD bullish (histogram +)")
        elif self.macd_hist < 0 and self.macd < self.macd_signal:
            score += 1
            sell_points += 1
            reasons.append("MACD bearish (histogram -)")

        # ── 4. Volume Strength (1 point) ─────────────────────────────────────
        if self.volume_ratio >= 1.3:
            score += 1
            reasons.append(f"Volume spike x{self.volume_ratio:.1f}")
        elif self.volume_ratio >= 1.0:
            # Partial credit for decent volume
            reasons.append(f"Volume normal x{self.volume_ratio:.1f}")

        self.score = score

        # Determine direction
        if buy_points > sell_points and score >= 2:
            self.signal = "BUY"
        elif sell_points > buy_points and score >= 2:
            self.signal = "SELL"
        else:
            self.signal = "HOLD"

        # Confidence = score / max_score, adjusted by directional clarity
        direction_strength = abs(buy_points - sell_points) / max(buy_points + sell_points, 1)
        self.confidence = round((score / 4) * 0.7 + direction_strength * 0.3, 2)
        self.reasons = reasons

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "price": self.price,
            "score": self.score,
            "signal": self.signal,
            "confidence": self.confidence,
            "reasons": self.reasons,
            "rsi": self.rsi,
            "ema_fast": self.ema_fast,
            "ema_slow": self.ema_slow,
            "macd": self.macd,
            "macd_signal": self.macd_signal,
            "macd_hist": self.macd_hist,
            "volume": self.volume,
            "volume_avg": self.volume_avg,
            "volume_ratio": self.volume_ratio,
            "crossover": self.crossover,
        }


class ScannerAgent:
    """
    Scans multiple trading pairs, calculates technical indicators,
    scores each pair, and returns ranked scalping opportunities.
    """

    def __init__(self, pairs: Optional[list[str]] = None) -> None:
        self._pairs = pairs or DEFAULT_SCAN_PAIRS
        self._exchange = self._build_exchange()
        self._last_scan: list[ScanResult] = []
        logger.info(
            "ScannerAgent initialised -- scanning %d pairs", len(self._pairs)
        )

    def _build_exchange(self) -> ccxt.Exchange:
        """Build ccxt exchange for public data fetching."""
        params: dict = {
            "apiKey": Config.API_KEY or None,
            "secret": Config.SECRET_KEY or None,
            "password": Config.PASSPHRASE or None,
            "options": {"defaultType": "swap"},
            "enableRateLimit": True,
        }
        exchange = ccxt.bitget(params)
        exchange.session.verify = False  # bypass SSL inspection
        exchange.load_markets()
        return exchange

    def scan(self, timeframe: str = "1m", limit: int = 100) -> list[ScanResult]:
        """
        Scan all configured pairs and return scored results.

        Args:
            timeframe: Candle timeframe (default "1m" for scalping).
            limit:     Number of candles to fetch per pair.

        Returns:
            List of ScanResult sorted by score desc, then confidence desc.
        """
        start = time.perf_counter()
        results: list[ScanResult] = []

        for symbol in self._pairs:
            try:
                result = self._analyse_pair(symbol, timeframe, limit)
                if result:
                    results.append(result)
            except Exception as exc:
                logger.warning("Failed to scan %s: %s", symbol, exc)

        # Sort by score (desc), then confidence (desc)
        results.sort(key=lambda r: (r.score, r.confidence), reverse=True)
        self._last_scan = results

        elapsed = (time.perf_counter() - start) * 1000
        logger.info(
            "Scan complete -- %d/%d pairs | %.1f ms",
            len(results), len(self._pairs), elapsed,
        )

        return results

    def get_top_setups(self, min_score: int = 3, top_n: int = 5) -> list[ScanResult]:
        """Filter results to only high-probability setups."""
        qualified = [
            r for r in self._last_scan
            if r.score >= min_score and r.signal != "HOLD"
        ]
        return qualified[:top_n]

    def get_all_results(self) -> list[ScanResult]:
        """Return all results from the last scan."""
        return self._last_scan

    def _analyse_pair(
        self, symbol: str, timeframe: str, limit: int
    ) -> Optional[ScanResult]:
        """Fetch OHLCV and compute indicators for a single pair."""
        try:
            raw = self._exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
            if not raw or len(raw) < 30:
                return None

            df = pd.DataFrame(raw, columns=_OHLCV_COLS)
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
            for c in ["open", "high", "low", "close", "volume"]:
                df[c] = df[c].astype(float)

            enriched = scanner_enrich(df)
            if enriched.empty:
                return None

            latest = enriched.iloc[-1]
            crossover = detect_crossover(enriched)

            return ScanResult(
                symbol=symbol,
                price=float(latest["close"]),
                rsi=round(float(latest["rsi"]), 2),
                ema_fast=round(float(latest["ema_fast"]), 6),
                ema_slow=round(float(latest["ema_slow"]), 6),
                macd=round(float(latest["macd"]), 6),
                macd_signal=round(float(latest["macd_signal"]), 6),
                macd_hist=round(float(latest["macd_hist"]), 6),
                volume=float(latest["volume"]),
                volume_avg=round(float(latest["volume_avg"]), 2),
                volume_ratio=round(float(latest["volume_ratio"]), 2),
                crossover=crossover,
            )

        except ccxt.NetworkError as exc:
            logger.debug("Network error scanning %s: %s", symbol, exc)
        except ccxt.ExchangeError as exc:
            logger.debug("Exchange error scanning %s: %s", symbol, exc)
        except Exception as exc:
            logger.debug("Error scanning %s: %s", symbol, exc)

        return None
