"""
src/utils/logging.py

Structured logging for the SWE agent pipeline.
Uses rich for coloured console output with timestamps.
"""

import logging
import time
from typing import Optional
from rich.console import Console
from rich.logging import RichHandler

console = Console()

_loggers = {}


def setup_logger(name: str = "swe-agent", level: int = logging.INFO) -> logging.Logger:
    """
    Create or retrieve a named logger with rich formatting.

    Returns the same logger instance if called multiple times with the same name,
    preventing duplicate handlers.
    """
    if name in _loggers:
        return _loggers[name]

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid adding duplicate handlers on reimport
    if not logger.handlers:
        handler = RichHandler(
            console=console,
            show_time=True,
            show_path=False,
            markup=True,
            rich_tracebacks=True,
        )
        handler.setLevel(level)
        fmt = logging.Formatter("%(message)s", datefmt="[%X]")
        handler.setFormatter(fmt)
        logger.addHandler(handler)

    _loggers[name] = logger
    return logger


def log_step(logger: logging.Logger, step: str, message: str, **kwargs):
    """
    Log a structured pipeline step.

    Args:
        logger  : logger instance
        step    : pipeline step name (e.g. 'localize', 'generate', 'validate')
        message : human-readable description
        **kwargs: additional key-value pairs to log
    """
    extra = " | ".join(f"{k}={v}" for k, v in kwargs.items())
    if extra:
        logger.info(f"[bold cyan][{step.upper()}][/bold cyan] {message} | {extra}")
    else:
        logger.info(f"[bold cyan][{step.upper()}][/bold cyan] {message}")


class Timer:
    """Simple context manager for timing pipeline steps."""

    def __init__(self, name: str, logger: Optional[logging.Logger] = None):
        self.name = name
        self.logger = logger
        self.elapsed = 0.0

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self.start
        if self.logger:
            self.logger.info(
                f"[bold green][TIMER][/bold green] {self.name}: {self.elapsed:.2f}s"
            )
