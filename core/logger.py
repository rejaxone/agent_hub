"""
core/logger.py
--------------
System-wide structured logger with coloured console output and rotating
file handler. Import `get_logger(__name__)` in every module.
"""

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)-22s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# ── ANSI colour codes ──────────────────────────────────────────────────────────
COLOURS = {
    "DEBUG":    "\033[94m",   # blue
    "INFO":     "\033[92m",   # green
    "WARNING":  "\033[93m",   # yellow
    "ERROR":    "\033[91m",   # red
    "CRITICAL": "\033[95m",   # magenta
    "RESET":    "\033[0m",
}


class ColouredFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        colour = COLOURS.get(record.levelname, COLOURS["RESET"])
        reset = COLOURS["RESET"]
        record.levelname = f"{colour}{record.levelname}{reset}"
        return super().format(record)


def get_logger(name: str) -> logging.Logger:
    """Return a named logger; idempotent — safe to call multiple times."""
    logger = logging.getLogger(name)

    if logger.handlers:          # already initialised
        return logger

    logger.setLevel(logging.DEBUG)

    # ── Console handler (coloured) ─────────────────────────────────────────────
    # Force UTF-8 on Windows to avoid cp1252 UnicodeEncodeError
    import io
    utf8_stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    ch = logging.StreamHandler(utf8_stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(ColouredFormatter(LOG_FORMAT, datefmt=DATE_FORMAT))

    # ── Rotating file handler (plain text) ────────────────────────────────────
    fh = RotatingFileHandler(
        LOG_DIR / "agent_hub.log",
        maxBytes=5 * 1024 * 1024,   # 5 MB
        backupCount=5,
        encoding="utf-8",
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))

    # ── Trade-specific file handler ────────────────────────────────────────────
    th = RotatingFileHandler(
        LOG_DIR / "trades.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=10,
        encoding="utf-8",
    )
    th.setLevel(logging.INFO)
    th.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))

    logger.addHandler(ch)
    logger.addHandler(fh)
    logger.addHandler(th)
    logger.propagate = False

    return logger
