"""
utils/helpers.py
----------------
Lightweight utility functions shared across all agents.
"""

import time
from datetime import datetime, timezone
from typing import Any


def now_utc() -> str:
    """Return current UTC timestamp as ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def round_price(value: float, decimals: int = 2) -> float:
    """Round a price to the required decimal precision."""
    return round(value, decimals)


def pct_change(old: float, new: float) -> float:
    """Return percentage change from old → new."""
    if old == 0:
        return 0.0
    return (new - old) / old


def clamp(value: float, lo: float, hi: float) -> float:
    """Clamp a value between lo and hi."""
    return max(lo, min(value, hi))


def ms_to_dt(ms_timestamp: int) -> str:
    """Convert millisecond timestamp to human-readable UTC string."""
    return datetime.fromtimestamp(ms_timestamp / 1000, tz=timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )


def elapsed_ms(start: float) -> float:
    """Return elapsed milliseconds since `start` (time.perf_counter())."""
    return (time.perf_counter() - start) * 1_000


def safe_get(d: dict, *keys: str, default: Any = None) -> Any:
    """Safely traverse a nested dict without raising KeyError."""
    for key in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(key, default)
    return d
