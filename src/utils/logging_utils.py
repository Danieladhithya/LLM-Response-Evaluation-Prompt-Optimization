"""Logging utilities."""

import logging
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    format_string: Optional[str] = None
) -> None:
    """
    Setup logging configuration.
    
    Args:
        level: Logging level ('DEBUG', 'INFO', 'WARNING', 'ERROR')
        log_file: Optional file path for logging
        format_string: Optional custom format string
    """
    if format_string is None:
        format_string = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    handlers = [logging.StreamHandler(sys.stdout)]
    
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=format_string,
        handlers=handlers
    )


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance.
    
    Args:
        name: Logger name
        
    Returns:
        Logger instance
    """
    return logging.getLogger(name)


class PerformanceLogger:
    """Logger for performance metrics."""
    
    def __init__(self, name: str = "performance"):
        """Initialize performance logger."""
        self.logger = get_logger(name)
        self.start_times = {}
    
    def start(self, operation: str) -> None:
        """Start timing an operation."""
        self.start_times[operation] = datetime.now()
        self.logger.debug(f"Started: {operation}")
    
    def end(self, operation: str) -> float:
        """
        End timing an operation.
        
        Returns:
            Duration in seconds
        """
        if operation not in self.start_times:
            self.logger.warning(f"No start time found for: {operation}")
            return 0.0
        
        duration = (datetime.now() - self.start_times[operation]).total_seconds()
        self.logger.info(f"Completed: {operation} ({duration:.2f}s)")
        
        del self.start_times[operation]
        return duration
