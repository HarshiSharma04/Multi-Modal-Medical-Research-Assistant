"""
Centralized logging configuration using Loguru.
Provides structured logging with rotation and different log levels.
"""

import sys
from pathlib import Path
from loguru import logger
from src.config.settings import settings


def setup_logger():
    """Configure logger with file and console output."""
    
    # Remove default handler
    logger.remove()
    
    # Create logs directory
    log_path = Path(settings.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Console handler with color
    logger.add(
        sys.stdout,
        colorize=True,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=settings.log_level,
    )
    
    # File handler with rotation
    logger.add(
        settings.log_file,
        rotation="100 MB",
        retention="30 days",
        compression="zip",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level=settings.log_level,
    )
    
    # Error file handler
    logger.add(
        settings.logs_dir / "error.log",
        rotation="50 MB",
        retention="60 days",
        compression="zip",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level="ERROR",
    )
    
    return logger


# Initialize logger
log = setup_logger()