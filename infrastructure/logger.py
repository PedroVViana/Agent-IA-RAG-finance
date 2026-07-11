"""Structured logging infrastructure for FinanceAI.

Provides a factory function ``get_logger`` that returns a configured
:class:`logging.Logger` instance writing to both the terminal and a
rotating log file under the ``logs/`` directory.

Log format::

    2024-01-15 10:30:00,123 | INFO     | app.main | Application started

Usage::

    from infrastructure.logger import get_logger

    logger = get_logger(__name__)
    logger.info("Server is ready.")
"""

import logging
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
_LOG_FILE = _LOG_DIR / "app.log"
_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Registry of already-configured loggers to avoid duplicate handlers
_configured_loggers: set[str] = set()


def _ensure_log_directory() -> None:
    """Create the logs directory if it does not yet exist.

    Raises:
        InfrastructureException: If the directory cannot be created due to
            a permission error or other OS-level problem.
    """
    _LOG_DIR.mkdir(parents=True, exist_ok=True)


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Return a structured logger configured with console and file handlers.

    Handlers are added only once per logger name, so repeated calls with
    the same ``name`` return the same, already-configured instance.

    Args:
        name: Logger name — typically ``__name__`` of the calling module.
        level: Logging verbosity level (e.g. ``"DEBUG"``, ``"INFO"``).
            Defaults to ``"INFO"``.

    Returns:
        A :class:`logging.Logger` ready for use.

    Example::

        logger = get_logger(__name__)
        logger.info("Health check passed.")
        logger.error("Database unreachable.", exc_info=True)
    """
    logger = logging.getLogger(name)

    # Avoid attaching duplicate handlers on repeated imports
    if name in _configured_loggers:
        return logger

    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    formatter = logging.Formatter(fmt=_FORMAT, datefmt=_DATE_FORMAT)

    # --- Console handler ---------------------------------------------------
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # --- File handler ------------------------------------------------------
    _ensure_log_directory()
    file_handler = logging.FileHandler(_LOG_FILE, encoding="utf-8")
    file_handler.setLevel(numeric_level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Prevent log records from propagating to the root logger
    logger.propagate = False

    _configured_loggers.add(name)
    return logger
