"""
agents/technical_agent.py
--------------------------
Consumes raw market data, computes elite technical indicators, and emits a
full technical map for the StrategyAgent. Pure computation -- no side effects.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from core.config import Config
from core.config import Config
from core.logger import get_logger
from utils.indicators import elite_enrich, detect_crossover, extract_fractal_levels

logger = get_logger("technical_agent")


class TechnicalAgent:
    """
    Runs elite indicator calculations on the OHLCV DataFrame supplied by DataAgent
    and produces a comprehensive typed technical dictionary.
    """

    def __init__(self) -> None:
        logger.info(
            "TechnicalAgent initialised -- Elite Scalping Indicators Enabled"
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def analyse(self, market_data: dict) -> Optional[dict]:
        """
        Compute extended indicators.

        Args:
            market_data: dict returned by ``DataAgent.fetch()``.

        Returns:
            dict with full technical landscape or None on error.
        """
        try:
            df: pd.DataFrame = market_data["df"]

            enriched = elite_enrich(
                df,
                rsi_period=Config.RSI_PERIOD,
                ema_fast=Config.EMA_FAST,
                ema_slow=Config.EMA_SLOW,
                macd_fast=12,
                macd_slow=26,
                macd_signal=9,
                volume_window=20,
                atr_period=14,
                bb_period=20,
            )

            if enriched.empty:
                logger.warning("Enriched DataFrame is empty -- not enough candles?")
                return None

            latest = enriched.iloc[-1]
            
            rsi: float = round(float(latest["rsi"]), 2)
            ema_fast: float = round(float(latest["ema_fast"]), 6)
            ema_slow: float = round(float(latest["ema_slow"]), 6)
            macd_hist: float = round(float(latest["macd_hist"]), 6)
            
            atr: float = round(float(latest["atr"]), 6)
            bb_upper: float = round(float(latest["bb_upper"]), 6)
            bb_lower: float = round(float(latest["bb_lower"]), 6)
            
            vwap: float = round(float(latest["vwap"]), 6)
            
            volume: float = float(latest["volume"])
            volume_avg: float = float(latest["volume_avg"])
            volume_ratio: float = round(float(latest["volume_ratio"]), 2)

            crossover = detect_crossover(enriched)
            
            # --- Multi-timeframe SNR Extraction ---
            macro_supports = []
            macro_resistances = []
            micro_supports = []
            micro_resistances = []
            
            if getattr(Config, "SNR_ENABLED", False) and "multi_df" in market_data:
                multi_df = market_data["multi_df"]
                left_bars = getattr(Config, "SNR_LEFT_BARS", 5)
                right_bars = getattr(Config, "SNR_RIGHT_BARS", 5)
                
                for tf in getattr(Config, "MACRO_TIMEFRAMES", []):
                    if tf in multi_df:
                        res = extract_fractal_levels(multi_df[tf], left_bars, right_bars)
                        macro_supports.extend(res["supports"])
                        macro_resistances.extend(res["resistances"])
                        
                for tf in getattr(Config, "MICRO_TIMEFRAMES", []):
                    if tf in multi_df:
                        res = extract_fractal_levels(multi_df[tf], left_bars, right_bars)
                        micro_supports.extend(res["supports"])
                        micro_resistances.extend(res["resistances"])

            # Simplified base signal placeholder for downstream backwards compat
            # Real decision making moved strictly to StrategyAgent
            signal = "HOLD"

            return {
                "rsi": rsi,
                "ema_fast": ema_fast,
                "ema_slow": ema_slow,
                "macd_hist": macd_hist,
                "atr": atr,
                "bb_upper": bb_upper,
                "bb_lower": bb_lower,
                "vwap": vwap,
                "volume": volume,
                "volume_avg": volume_avg,
                "volume_ratio": volume_ratio,
                "crossover": crossover,
                "macro_supports": sorted(list(set(macro_supports))),
                "macro_resistances": sorted(list(set(macro_resistances))),
                "micro_supports": sorted(list(set(micro_supports))),
                "micro_resistances": sorted(list(set(micro_resistances))),
                "signal": signal,
            }

        except KeyError as exc:
            logger.error("Missing key in market_data: %s", exc)
        except Exception as exc:
            logger.exception("Unexpected error in TechnicalAgent: %s", exc)

        return None
