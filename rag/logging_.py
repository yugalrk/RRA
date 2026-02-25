"""Logging configuration for the RAG application."""

import sys
from pathlib import Path
from typing import Optional

from loguru import logger

from rag.config import get_settings


def setup_logging(log_level: Optional[str] = None, log_file: Optional[Path] = None) -> None:
    """Configure logging for the application.

    Args:
        log_level: The log level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        log_file: Optional path to a log file.
    """
    settings = get_settings()

    # Use provided values or fall back to settings
    level = log_level or settings.log_level
    file_path = log_file or settings.log_file

    # Remove default logger
    logger.remove()

    # Add console logger
    logger.add(
        sys.stdout,
        level=level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        colorize=True,
    )

    # Add file logger if specified
    if file_path:
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        logger.add(
            file_path,
            level=level,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            rotation="10 MB",
            retention="7 days",
            compression="zip",
        )

    # Set global log level
    logger.level(level)

    logger.info(f"Logging configured with level: {level}")


def get_logger(name: str):
    """Get a logger with the specified name.

    Args:
        name: The name of the logger.

    Returns:
        A configured logger instance.
    """
    return logger.bind(name=name)
