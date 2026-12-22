import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from threading import Lock

_lock = Lock()


def get_logger() -> logging.Logger:
    """Configure the shared application logger once, on first use."""
    logger = logging.getLogger("waterpump")
    with _lock:
        if logger.handlers:
            return logger

        directory = Path("logs")
        directory.mkdir(exist_ok=True)
        file_handler = RotatingFileHandler(
            directory / "waterpump.log",
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        formatter = logging.Formatter(
            "%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s"
        )
        logger.setLevel(logging.INFO)
        logger.propagate = False
        for handler in (logging.StreamHandler(), file_handler):
            handler.setFormatter(formatter)
            logger.addHandler(handler)
    return logger
