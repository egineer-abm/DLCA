import logging
from pathlib import Path


def setup_logger(
    name: str = "assistant",
    log_file: str = "assistant.log",
    level: int = logging.INFO,
) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Return early if handlers already exist so log lines do not repeat.
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Use utf-8 so Windows does not fail on emojis or special characters.
    file_handler = logging.FileHandler(Path(log_file), encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


# Mini-exercises:
# 1. Add a console handler without duplicating messages.
# 2. Design a redaction step for user text before persistent logging.
