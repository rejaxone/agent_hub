"""
agents/strategy_agent.py
-------------------------
Translates elite technical signals into a full actionable trade proposal including
dynamic entry price, stop-loss, and take-profit levels using ATR.
No external calls -- pure decision logic.
"""

from __future__ import annotations

from typing import Optional

from core.config import Config
from core.logger import get_logger
from utils.helpers import round_price

logger = get_logger("strategy_agent")


class StrategyAgent:
    """
    Receives the complex technical signal and current price, then evaluates
    the strict elite 6-step entry conditions to return a trade 
    proposal or a HOLD/NO TRADE decision with dynamically calculated risk levels.
    """

    def __init__(self) -> None:
        logger.info(
            "StrategyAgent initialised -- Elite Scalping Rules Active (SL=%.1fx ATR, TP=%.1fx ATR)",
            Config.STOP_LOSS_ATR_MULT,
            Config.TAKE_PROFIT_ATR_MULT,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def decide(self, technical: dict, market_data: dict) -> Optional[dict]:
        """
        Generate a strict trade proposal from a technical analysis dict.

        Args:
            technical:   dict from ``TechnicalAgent.analyse()``.
            market_data: dict from ``DataAgent.fetch()``.

        Returns:
            {
                "action":      str   -- "BUY" | "SELL" | "HOLD",
                "entry":       float -- proposed entry price,
                "stop_loss":   float,
                "take_profit": float,
                "rsi":         float,
                "ema_fast":    float,
                "ema_slow":    float,
                "reason":      list[str],
                "confidence":  float
            }
        """
        try:
            price: float = market_data["price"]
            
            vwap = technical["vwap"]
            atr = technical["atr"]
            ema_fast = technical["ema_fast"]
            ema_slow = technical["ema_slow"]
            macd_hist = technical["macd_hist"]
            rsi = technical["rsi"]
            bb_upper = technical["bb_upper"]
            bb_lower = technical["bb_lower"]
            volume_ratio = technical.get("volume_ratio", 1.0)
            
            # --- Condition Checkings ---
            reasons = []
            signal = "HOLD"
            confidence = 0.0
            
            # 1. Volatility Filter (ATR)
            # Minimum volatility required: ATR must be at least 0.1% of price
            if atr < (price * 0.001):
                return self._hold(price, technical, ["ATR < minimum threshold -> market is too quiet"])
                
            # 2. Volume Surge Confirmation
            if volume_ratio < 1.5:
                # Not enough volume surge to confirm a breakout/reversal
                return self._hold(price, technical, ["No volume surge (ratio < 1.5) -> reject trade"])
                
            # 3. Trend Alignment & Directional Bias
            if price > vwap:
                # LONG Conditions
                reasons.append("Price above VWAP (LONG Bias)")
                
                if ema_fast <= ema_slow:
                    return self._hold(price, technical, ["EMA 9 not > EMA 20 crossover for LONG"])
                if macd_hist <= 0:
                    return self._hold(price, technical, ["MACD histogram not positive"])
                    
                # Relaxed RSI rule for live scalability, but keeping < 45 to represent 'oversold/cooling'
                if rsi > 45:
                    return self._hold(price, technical, [f"RSI {rsi} > 45 -> not enough momentum/oversold for LONG setup"])
                    
                if price > ((bb_upper + bb_lower) / 2): # Should ideally be near lower band or bursting
                    # Acceptable if bursting, but let's confirm
                    pass

                # Multi-Timeframe SNR Filter: Do not buy near macro resistance
                if getattr(Config, "SNR_ENABLED", False):
                    macro_resistances = technical.get("macro_resistances", [])
                    res_above = [r for r in macro_resistances if r > price]
                    if res_above:
                        nearest_res = min(res_above)
                        dist_pct = (nearest_res - price) / price
                        if dist_pct < getattr(Config, "MIN_DISTANCE_MACRO_PCT", 0.005):
                            return self._hold(price, technical, [
                                f"Blocked by SnR: Nearest macro resistance at {nearest_res:.2f} is {dist_pct:.2%} away (threshold: {getattr(Config, 'MIN_DISTANCE_MACRO_PCT', 0.005):.2%})"
                            ])

                signal = "BUY"
                confidence = 0.85
                reasons.append("All elite conditions met for LONG")
                
            elif price < vwap:
                # SHORT Conditions
                reasons.append("Price below VWAP (SHORT Bias)")
                
                if ema_fast >= ema_slow:
                    return self._hold(price, technical, ["EMA 9 not < EMA 20 crossover for SHORT"])
                if macd_hist >= 0:
                    return self._hold(price, technical, ["MACD histogram not negative"])
                    
                if rsi < 55:
                    return self._hold(price, technical, [f"RSI {rsi} < 55 -> not overbought/frothy enough for SHORT setup"])

                # Multi-Timeframe SNR Filter: Do not sell near macro support
                if getattr(Config, "SNR_ENABLED", False):
                    macro_supports = technical.get("macro_supports", [])
                    sup_below = [s for s in macro_supports if s < price]
                    if sup_below:
                        nearest_sup = max(sup_below)
                        # Distance formula for drop space
                        dist_pct = (price - nearest_sup) / price
                        if dist_pct < getattr(Config, "MIN_DISTANCE_MACRO_PCT", 0.005):
                            return self._hold(price, technical, [
                                f"Blocked by SnR: Nearest macro support at {nearest_sup:.2f} is {dist_pct:.2%} away (threshold: {getattr(Config, 'MIN_DISTANCE_MACRO_PCT', 0.005):.2%})"
                            ])

                signal = "SELL"
                confidence = 0.85
                reasons.append("All elite conditions met for SHORT")
                
            else:
                return self._hold(price, technical, ["Price too close to VWAP -> low edge"])

            # 4. Risk / Stop Loss & Take Profit logic
            stop_loss, take_profit = self._levels(signal, price, atr)
            
            # Check Risk Reward ratio
            risk = abs(price - stop_loss)
            reward = abs(take_profit - price)
            if risk == 0 or (reward / risk) < 1.5:
                return self._hold(price, technical, ["Risk/Reward < 1:1.5 -> reject trade"])

            proposal = {
                "action":      signal,
                "entry":       round_price(price, 4),
                "stop_loss":   round_price(stop_loss, 4),
                "take_profit": round_price(take_profit, 4),
                "rsi":         technical["rsi"],
                "ema_fast":    technical["ema_fast"],
                "ema_slow":    technical["ema_slow"],
                "reason":      reasons,
                "confidence":  confidence
            }

            logger.info(
                "Proposal | %s @ %.4f | SL=%.4f | TP=%.4f | RSI=%.2f | CV=%.2f",
                signal, price, stop_loss, take_profit, rsi, confidence
            )

            return proposal

        except KeyError as exc:
            logger.error("Missing key in technical/market data: %s", exc)
        except Exception as exc:
            logger.exception("Unexpected error in StrategyAgent: %s", exc)

        return None

    # ── Private helpers ───────────────────────────────────────────────────────
    
    def _hold(self, price: float, technical: dict, reasons: list[str]) -> dict:
        return {
            "action":      "HOLD",
            "entry":       round_price(price, 4),
            "stop_loss":   round_price(price, 4),
            "take_profit": round_price(price, 4),
            "rsi":         technical.get("rsi", 0),
            "ema_fast":    technical.get("ema_fast", 0),
            "ema_slow":    technical.get("ema_slow", 0),
            "reason":      reasons,
            "confidence":  0.0
        }

    def _levels(self, action: str, price: float, atr: float) -> tuple[float, float]:
        """
        Compute dynamic stop-loss and take-profit based on ATR.
        
        Using:
        SL = price +/- (ATR * 1.5)
        TP = price +/- (ATR * 2.5)
        """
        sl_mult = getattr(Config, "STOP_LOSS_ATR_MULT", 1.5)
        tp_mult = getattr(Config, "TAKE_PROFIT_ATR_MULT", 2.5)

        if action == "BUY":
            stop_loss = price - (atr * sl_mult)
            take_profit = price + (atr * tp_mult)
        elif action == "SELL":
            stop_loss = price + (atr * sl_mult)
            take_profit = price - (atr * tp_mult)
        else:
            stop_loss = price
            take_profit = price

        return stop_loss, take_profit
