"""
utils/indicators.py
--------------------
Pure-function technical indicator calculations built on top of pandas + ta.
All functions are stateless and accept a DataFrame, returning enriched copies.
This is the single source of truth for indicator logic -- no duplication.
"""

import pandas as pd
import numpy as np
import ta
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator, MACD
from ta.volatility import AverageTrueRange, BollingerBands
from ta.volume import VolumeWeightedAveragePrice


def add_rsi(df: pd.DataFrame, period: int = 14, col: str = "close") -> pd.DataFrame:
    """
    Append RSI column to dataframe.

    Args:
        df:     OHLCV DataFrame (must contain `col`).
        period: Look-back window.
        col:    Price column to compute RSI on.

    Returns:
        DataFrame with new column ``rsi``.
    """
    df = df.copy()
    rsi = RSIIndicator(close=df[col], window=period)
    df["rsi"] = rsi.rsi()
    return df


def add_ema(
    df: pd.DataFrame,
    fast: int = 9,
    slow: int = 21,
    col: str = "close",
) -> pd.DataFrame:
    """
    Append EMA fast & slow columns to dataframe.

    Returns:
        DataFrame with columns ``ema_fast`` and ``ema_slow``.
    """
    df = df.copy()
    df["ema_fast"] = EMAIndicator(close=df[col], window=fast).ema_indicator()
    df["ema_slow"] = EMAIndicator(close=df[col], window=slow).ema_indicator()
    return df


def add_macd(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
    col: str = "close",
) -> pd.DataFrame:
    """
    Append MACD, MACD signal, and MACD histogram columns.

    Returns:
        DataFrame with columns ``macd``, ``macd_signal``, ``macd_hist``.
    """
    df = df.copy()
    macd = MACD(close=df[col], window_fast=fast, window_slow=slow, window_sign=signal)
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_hist"] = macd.macd_diff()
    return df


def add_volume_metrics(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """
    Add volume moving average and volume ratio for spike detection.

    Returns:
        DataFrame with ``volume_avg`` and ``volume_ratio`` columns.
    """
    df = df.copy()
    df["volume_avg"] = df["volume"].rolling(window=window).mean()
    df["volume_ratio"] = df["volume"] / df["volume_avg"]
    return df


def detect_crossover(df: pd.DataFrame) -> str:
    """
    Detect the most recent EMA crossover direction.

    Returns:
        "BULLISH"  -- fast crossed above slow on the last candle
        "BEARISH"  -- fast crossed below slow on the last candle
        "NONE"     -- no crossover
    """
    if len(df) < 2:
        return "NONE"

    prev = df.iloc[-2]
    curr = df.iloc[-1]

    was_below = prev["ema_fast"] <= prev["ema_slow"]
    now_above = curr["ema_fast"] > curr["ema_slow"]
    if was_below and now_above:
        return "BULLISH"

    was_above = prev["ema_fast"] >= prev["ema_slow"]
    now_below = curr["ema_fast"] < curr["ema_slow"]
    if was_above and now_below:
        return "BEARISH"

    return "NONE"


def enrich(
    df: pd.DataFrame,
    rsi_period: int = 14,
    ema_fast: int = 9,
    ema_slow: int = 21,
) -> pd.DataFrame:
    """
    One-shot enrichment: add RSI + EMA fast/slow to a raw OHLCV DataFrame.
    Drop leading NaN rows that arise from indicator warm-up.

    Returns:
        Enriched DataFrame without NaN rows.
    """
    df = add_rsi(df, period=rsi_period)
    df = add_ema(df, fast=ema_fast, slow=ema_slow)
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def scanner_enrich(
    df: pd.DataFrame,
    rsi_period: int = 14,
    ema_fast: int = 9,
    ema_slow: int = 21,
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal: int = 9,
    volume_window: int = 20,
) -> pd.DataFrame:
    """
    Full enrichment for the market scanner: RSI + EMA + MACD + Volume metrics.
    Drop leading NaN rows.

    Returns:
        Enriched DataFrame without NaN rows.
    """
    df = add_rsi(df, period=rsi_period)
    df = add_ema(df, fast=ema_fast, slow=ema_slow)
    df = add_macd(df, fast=macd_fast, slow=macd_slow, signal=macd_signal)
    df = add_volume_metrics(df, window=volume_window)
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def add_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    df = df.copy()
    atr = AverageTrueRange(high=df["high"], low=df["low"], close=df["close"], window=period)
    df["atr"] = atr.average_true_range()
    return df

def add_bollinger_bands(df: pd.DataFrame, period: int = 20, dev: float = 2.0, col: str = "close") -> pd.DataFrame:
    df = df.copy()
    bb = BollingerBands(close=df[col], window=period, window_dev=dev)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_lower"] = bb.bollinger_lband()
    return df

def add_vwap(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # ta's VWAP is windowed by default based on window parameter unless we just use cumsum manually,
    # but the ta library's VolumeWeightedAveragePrice implements anchored vwap based on the window.
    # For daily anchored VWAP on 5m candles, window would be 24*60/5 = 288.
    vwap = VolumeWeightedAveragePrice(
        high=df["high"], low=df["low"], close=df["close"], volume=df["volume"], window=288
    )
    df["vwap"] = vwap.volume_weighted_average_price()
    return df

def elite_enrich(
    df: pd.DataFrame,
    rsi_period: int = 14,
    ema_fast: int = 9,
    ema_slow: int = 20,
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal: int = 9,
    volume_window: int = 20,
    atr_period: int = 14,
    bb_period: int = 20,
) -> pd.DataFrame:
    """
    Enrich DataFrame with elite scalping indicators:
    RSI, EMA (9/20), MACD, Volume Metrics, ATR, Bollinger Bands, and VWAP.
    """
    df = add_rsi(df, period=rsi_period)
    df = add_ema(df, fast=ema_fast, slow=ema_slow)
    df = add_macd(df, fast=macd_fast, slow=macd_slow, signal=macd_signal)
    df = add_volume_metrics(df, window=volume_window)
    df = add_atr(df, period=atr_period)
    df = add_bollinger_bands(df, period=bb_period)
    df = add_vwap(df)
    
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

def extract_fractal_levels(df: pd.DataFrame, left_bars: int = 5, right_bars: int = 5) -> dict:
    """
    Extracts support and resistance levels using the Swing Fractal method.
    Returns a dict with 'supports' (list of prices) and 'resistances' (list of prices).
    """
    highs = []
    lows = []
    
    # We must have enough data for at least one full window
    if len(df) < left_bars + right_bars + 1:
        return {"supports": [], "resistances": []}
        
    for i in range(left_bars, len(df) - right_bars):
        window_highs = df['high'].iloc[i - left_bars : i + right_bars + 1]
        window_lows = df['low'].iloc[i - left_bars : i + right_bars + 1]
        
        # Check if i is a swing high (strict or non-strict max, we use == max)
        if df['high'].iloc[i] == window_highs.max():
            highs.append(float(df['high'].iloc[i]))
            
        # Check if i is a swing low
        if df['low'].iloc[i] == window_lows.min():
            lows.append(float(df['low'].iloc[i]))
            
    # Deduplicate and sort
    return {
        "supports": sorted(list(set(lows))),
        "resistances": sorted(list(set(highs)))
    }

